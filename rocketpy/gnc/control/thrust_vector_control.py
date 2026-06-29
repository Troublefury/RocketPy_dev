"""Thrust Vector Control (TVC) system.

Implements gimbal-based engine deflection for pitch and yaw control,
similar to systems used on Electron's Rutherford engines.
"""

import numpy as np

from rocketpy.gnc.control.pid import PIDController


class ThrustVectorController:
    """Thrust Vector Control system using engine gimbaling.

    Controls rocket attitude by deflecting the engine nozzle, generating
    a moment about the vehicle center of mass. Supports single or
    multi-engine configurations.

    Parameters
    ----------
    max_gimbal_angle : float
        Maximum gimbal deflection [deg]. Default is 5.0.
    gimbal_rate_limit : float
        Maximum gimbal rate [deg/s]. Default is 20.0.
    moment_arm : float
        Distance from gimbal pivot to vehicle CG [m]. Default is 2.0.
    pitch_gains : dict, optional
        PID gains for pitch axis {kp, ki, kd}.
    yaw_gains : dict, optional
        PID gains for yaw axis {kp, ki, kd}.
    roll_gains : dict, optional
        PID gains for roll axis (if differential TVC available).
    num_engines : int
        Number of gimbaled engines. Default is 1.
    actuator_bandwidth : float
        Actuator bandwidth [Hz]. Default is 20.
    """

    def __init__(
        self,
        max_gimbal_angle=5.0,
        gimbal_rate_limit=20.0,
        moment_arm=2.0,
        pitch_gains=None,
        yaw_gains=None,
        roll_gains=None,
        num_engines=1,
        actuator_bandwidth=20.0,
    ):
        self.max_gimbal_angle = max_gimbal_angle
        self.gimbal_rate_limit = gimbal_rate_limit
        self.moment_arm = moment_arm
        self.num_engines = num_engines
        self.actuator_bandwidth = actuator_bandwidth

        # Default gains
        default_gains = {"kp": 2.0, "ki": 0.5, "kd": 0.8}
        pitch_gains = pitch_gains or default_gains
        yaw_gains = yaw_gains or default_gains
        roll_gains = roll_gains or {"kp": 1.0, "ki": 0.2, "kd": 0.3}

        max_gimbal_rad = np.radians(max_gimbal_angle)

        # PID controllers for each axis
        self.pitch_pid = PIDController(
            kp=pitch_gains["kp"],
            ki=pitch_gains["ki"],
            kd=pitch_gains["kd"],
            output_min=-max_gimbal_rad,
            output_max=max_gimbal_rad,
            rate_limit=np.radians(gimbal_rate_limit),
            name="TVC_Pitch",
        )

        self.yaw_pid = PIDController(
            kp=yaw_gains["kp"],
            ki=yaw_gains["ki"],
            kd=yaw_gains["kd"],
            output_min=-max_gimbal_rad,
            output_max=max_gimbal_rad,
            rate_limit=np.radians(gimbal_rate_limit),
            name="TVC_Yaw",
        )

        self.roll_pid = PIDController(
            kp=roll_gains["kp"],
            ki=roll_gains["ki"],
            kd=roll_gains["kd"],
            output_min=-max_gimbal_rad,
            output_max=max_gimbal_rad,
            name="TVC_Roll",
        )

        # State
        self._gimbal_pitch = 0.0  # Current gimbal angle [rad]
        self._gimbal_yaw = 0.0
        self._enabled = False
        self._last_time = None

    @property
    def gimbal_angles(self):
        """Current gimbal angles [pitch, yaw] in degrees."""
        return np.degrees(np.array([self._gimbal_pitch, self._gimbal_yaw]))

    @property
    def enabled(self):
        """Whether TVC is enabled."""
        return self._enabled

    def enable(self):
        """Enable TVC system."""
        self._enabled = True

    def disable(self):
        """Disable TVC system and center gimbals."""
        self._enabled = False
        self._gimbal_pitch = 0.0
        self._gimbal_yaw = 0.0

    def update(self, attitude_error, angular_rates, timestamp):
        """Compute gimbal commands from attitude error.

        Parameters
        ----------
        attitude_error : array_like
            Attitude error [pitch_err, yaw_err, roll_err] in radians.
        angular_rates : array_like
            Body angular rates [p, q, r] in rad/s.
        timestamp : float
            Current time [s].

        Returns
        -------
        dict
            Gimbal commands with deflection angles and resulting moment.
        """
        if not self._enabled:
            return {
                "gimbal_pitch": 0.0,
                "gimbal_yaw": 0.0,
                "moment": np.zeros(3),
                "enabled": False,
            }

        attitude_error = np.asarray(attitude_error, dtype=np.float64)
        angular_rates = np.asarray(angular_rates, dtype=np.float64)

        # Compute gimbal commands using PIDs
        # Error is the difference between commanded and actual attitude
        pitch_cmd = self.pitch_pid.update(0.0, -attitude_error[0], timestamp)
        yaw_cmd = self.yaw_pid.update(0.0, -attitude_error[1], timestamp)

        # Apply actuator dynamics (first-order lag)
        if self._last_time is not None:
            dt = timestamp - self._last_time
            alpha = min(1.0, 2 * np.pi * self.actuator_bandwidth * dt)
            self._gimbal_pitch += alpha * (pitch_cmd - self._gimbal_pitch)
            self._gimbal_yaw += alpha * (yaw_cmd - self._gimbal_yaw)
        else:
            self._gimbal_pitch = pitch_cmd
            self._gimbal_yaw = yaw_cmd

        self._last_time = timestamp

        # Clamp to mechanical limits
        max_rad = np.radians(self.max_gimbal_angle)
        self._gimbal_pitch = np.clip(self._gimbal_pitch, -max_rad, max_rad)
        self._gimbal_yaw = np.clip(self._gimbal_yaw, -max_rad, max_rad)

        # Compute resulting control moment
        # Moment = thrust * moment_arm * sin(gimbal_angle) ≈ T * L * angle
        moment = np.array([
            0.0,  # Roll (not controlled by single-engine TVC)
            self._gimbal_pitch * self.moment_arm,  # Pitch moment
            self._gimbal_yaw * self.moment_arm,    # Yaw moment
        ])

        return {
            "gimbal_pitch": float(np.degrees(self._gimbal_pitch)),
            "gimbal_yaw": float(np.degrees(self._gimbal_yaw)),
            "moment": moment,
            "enabled": True,
        }

    def reset(self):
        """Reset TVC to neutral position."""
        self._gimbal_pitch = 0.0
        self._gimbal_yaw = 0.0
        self.pitch_pid.reset()
        self.yaw_pid.reset()
        self.roll_pid.reset()
        self._last_time = None

    def get_thrust_direction(self, nominal_direction):
        """Get actual thrust direction accounting for gimbal deflection.

        Parameters
        ----------
        nominal_direction : array_like
            Nominal thrust direction (unit vector) without TVC.

        Returns
        -------
        ndarray
            Actual thrust direction with TVC deflection applied.
        """
        nominal_direction = np.asarray(nominal_direction, dtype=np.float64)

        # Rotate nominal direction by gimbal angles
        # Small angle approximation for TVC deflections
        cos_p = np.cos(self._gimbal_pitch)
        sin_p = np.sin(self._gimbal_pitch)
        cos_y = np.cos(self._gimbal_yaw)
        sin_y = np.sin(self._gimbal_yaw)

        # Rotation matrices for pitch and yaw deflection
        actual = np.array([
            nominal_direction[0] * cos_y + nominal_direction[2] * sin_y,
            nominal_direction[1] * cos_p - nominal_direction[2] * sin_p,
            -nominal_direction[0] * sin_y + nominal_direction[1] * sin_p
            + nominal_direction[2] * cos_p * cos_y,
        ])

        norm = np.linalg.norm(actual)
        if norm > 1e-10:
            actual /= norm
        return actual
