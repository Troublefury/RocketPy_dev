"""High-level attitude controller coordinating TVC and RCS.

Manages the complete attitude control loop from guidance commands
to actuator outputs, with automatic mode selection and fault handling.
"""

import numpy as np

from rocketpy.gnc.control.reaction_control import ReactionControlSystem
from rocketpy.gnc.control.thrust_vector_control import ThrustVectorController


class AttitudeController:
    """Unified attitude controller managing TVC and RCS subsystems.

    Coordinates between Thrust Vector Control (primary, during powered
    flight) and Reaction Control System (secondary, during coast and
    for roll control).

    Parameters
    ----------
    tvc_config : dict, optional
        TVC configuration parameters.
    rcs_config : dict, optional
        RCS configuration parameters.
    control_rate : float
        Control loop rate [Hz]. Default is 100.
    mode : str
        Initial control mode: "tvc", "rcs", or "combined". Default is "combined".
    """

    MODE_TVC = "tvc"
    MODE_RCS = "rcs"
    MODE_COMBINED = "combined"
    MODE_OFF = "off"

    def __init__(
        self,
        tvc_config=None,
        rcs_config=None,
        control_rate=100.0,
        mode="combined",
    ):
        self.control_rate = control_rate
        self._mode = mode

        # Initialize subsystems
        tvc_config = tvc_config or {}
        rcs_config = rcs_config or {}

        self.tvc = ThrustVectorController(**tvc_config)
        self.rcs = ReactionControlSystem(**rcs_config)

        # State
        self._commanded_attitude = np.array([1.0, 0.0, 0.0, 0.0])  # quaternion
        self._commanded_rates = np.zeros(3)
        self._last_time = None
        self._total_torque = np.zeros(3)

    @property
    def mode(self):
        """Current control mode."""
        return self._mode

    @property
    def total_torque(self):
        """Total control torque from all actuators [Nm]."""
        return self._total_torque.copy()

    def set_mode(self, mode):
        """Set attitude control mode.

        Parameters
        ----------
        mode : str
            One of "tvc", "rcs", "combined", "off".
        """
        valid_modes = (self.MODE_TVC, self.MODE_RCS, self.MODE_COMBINED, self.MODE_OFF)
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {valid_modes}")

        self._mode = mode

        if mode == self.MODE_TVC:
            self.tvc.enable()
            self.rcs.disable()
        elif mode == self.MODE_RCS:
            self.tvc.disable()
            self.rcs.enable()
        elif mode == self.MODE_COMBINED:
            self.tvc.enable()
            self.rcs.enable()
        else:
            self.tvc.disable()
            self.rcs.disable()

    def set_attitude_command(self, quaternion):
        """Set target attitude quaternion.

        Parameters
        ----------
        quaternion : array_like
            Target attitude [q0, q1, q2, q3].
        """
        self._commanded_attitude = np.asarray(quaternion, dtype=np.float64)
        norm = np.linalg.norm(self._commanded_attitude)
        if norm > 1e-10:
            self._commanded_attitude /= norm

    def set_rate_command(self, rates):
        """Set target angular rates.

        Parameters
        ----------
        rates : array_like
            Target body rates [p, q, r] in rad/s.
        """
        self._commanded_rates = np.asarray(rates, dtype=np.float64)

    def update(self, current_attitude, angular_rates, timestamp, thrust_active=True):
        """Run attitude control loop.

        Parameters
        ----------
        current_attitude : array_like
            Current attitude quaternion [q0, q1, q2, q3].
        angular_rates : array_like
            Current body angular rates [p, q, r] in rad/s.
        timestamp : float
            Current time [s].
        thrust_active : bool
            Whether main engines are firing (TVC only effective with thrust).

        Returns
        -------
        dict
            Control outputs including torques and actuator states.
        """
        if self._mode == self.MODE_OFF:
            self._total_torque = np.zeros(3)
            return {"torque": np.zeros(3), "mode": self.MODE_OFF}

        current_attitude = np.asarray(current_attitude, dtype=np.float64)
        angular_rates = np.asarray(angular_rates, dtype=np.float64)

        # Compute attitude error (quaternion error)
        attitude_error = self._compute_attitude_error(
            current_attitude, self._commanded_attitude
        )

        # Rate error
        rate_error = angular_rates - self._commanded_rates

        # Combined error for controllers [roll, pitch, yaw]
        error_signal = attitude_error + 0.0  # copy

        self._total_torque = np.zeros(3)
        tvc_output = None
        rcs_output = None

        # TVC control (pitch and yaw, only during powered flight)
        if self._mode in (self.MODE_TVC, self.MODE_COMBINED) and thrust_active:
            tvc_output = self.tvc.update(error_signal, angular_rates, timestamp)
            self._total_torque += tvc_output["moment"]

        # RCS control (all axes, or roll-only during TVC)
        if self._mode in (self.MODE_RCS, self.MODE_COMBINED):
            if self._mode == self.MODE_COMBINED and thrust_active:
                # Only use RCS for roll when TVC handles pitch/yaw
                rcs_error = np.array([error_signal[0], 0.0, 0.0])
                rcs_rates = np.array([angular_rates[0], 0.0, 0.0])
            else:
                rcs_error = error_signal
                rcs_rates = angular_rates

            rcs_output = self.rcs.update(rcs_error, rcs_rates, timestamp)
            self._total_torque += rcs_output["torque"]

        self._last_time = timestamp

        return {
            "torque": self._total_torque.copy(),
            "attitude_error": attitude_error,
            "rate_error": rate_error,
            "mode": self._mode,
            "tvc": tvc_output,
            "rcs": rcs_output,
        }

    def get_thrust_direction(self, nominal_direction):
        """Get actual thrust direction with TVC deflection.

        Parameters
        ----------
        nominal_direction : array_like
            Nominal thrust direction from guidance.

        Returns
        -------
        ndarray
            Actual thrust direction including TVC deflection.
        """
        if self._mode in (self.MODE_TVC, self.MODE_COMBINED):
            return self.tvc.get_thrust_direction(nominal_direction)
        return np.asarray(nominal_direction, dtype=np.float64)

    @staticmethod
    def _compute_attitude_error(current_q, target_q):
        """Compute attitude error as Euler angles from quaternion error.

        Parameters
        ----------
        current_q : ndarray
            Current attitude quaternion [q0, q1, q2, q3].
        target_q : ndarray
            Target attitude quaternion [q0, q1, q2, q3].

        Returns
        -------
        ndarray
            Attitude error [roll, pitch, yaw] in radians.
        """
        # Error quaternion: q_error = q_target * q_current^-1
        q_inv = np.array([current_q[0], -current_q[1], -current_q[2], -current_q[3]])
        q_error = np.array([
            target_q[0]*q_inv[0] - target_q[1]*q_inv[1] - target_q[2]*q_inv[2] - target_q[3]*q_inv[3],
            target_q[0]*q_inv[1] + target_q[1]*q_inv[0] + target_q[2]*q_inv[3] - target_q[3]*q_inv[2],
            target_q[0]*q_inv[2] - target_q[1]*q_inv[3] + target_q[2]*q_inv[0] + target_q[3]*q_inv[1],
            target_q[0]*q_inv[3] + target_q[1]*q_inv[2] - target_q[2]*q_inv[1] + target_q[3]*q_inv[0],
        ])

        # Ensure shortest path
        if q_error[0] < 0:
            q_error = -q_error

        # Small angle approximation: error ≈ 2 * vector part
        return 2.0 * q_error[1:4]
