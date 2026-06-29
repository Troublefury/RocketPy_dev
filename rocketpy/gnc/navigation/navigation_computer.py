"""Top-level navigation computer integrating all navigation subsystems.

Provides a high-level interface for the flight computer to obtain
navigation solutions, manage sensor inputs, and monitor health.
"""

import numpy as np

from rocketpy.gnc.navigation.ekf import ExtendedKalmanFilter
from rocketpy.gnc.navigation.sensor_fusion import SensorFusion


class NavigationComputer:
    """High-level navigation computer for rocket GNC.

    Manages the complete navigation pipeline from raw sensor data
    to filtered state estimates. Provides health monitoring and
    fault-tolerant operation.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary with keys:
        - imu_rate: IMU update rate [Hz] (default: 400)
        - gnss_rate: GNSS update rate [Hz] (default: 10)
        - baro_rate: Barometer update rate [Hz] (default: 50)
        - process_noise_accel: Accel noise density [m/s^2/sqrt(Hz)]
        - process_noise_gyro: Gyro noise density [rad/s/sqrt(Hz)]
        - gnss_position_std: GNSS position noise [m]
        - gnss_velocity_std: GNSS velocity noise [m/s]
        - baro_altitude_std: Baro altitude noise [m]
    """

    # Navigation states
    STATE_INITIALIZING = "INITIALIZING"
    STATE_ALIGNING = "ALIGNING"
    STATE_NAVIGATING = "NAVIGATING"
    STATE_DEGRADED = "DEGRADED"
    STATE_FAULT = "FAULT"

    def __init__(self, config=None):
        config = config or {}

        # Build EKF with configuration
        ekf = ExtendedKalmanFilter(
            process_noise_accel=config.get("process_noise_accel", 0.1),
            process_noise_gyro=config.get("process_noise_gyro", 0.01),
            process_noise_accel_bias=config.get("process_noise_accel_bias", 1e-4),
            process_noise_gyro_bias=config.get("process_noise_gyro_bias", 1e-5),
        )

        # Build sensor fusion
        self.fusion = SensorFusion(
            ekf=ekf,
            imu_rate=config.get("imu_rate", 400.0),
            gnss_rate=config.get("gnss_rate", 10.0),
            baro_rate=config.get("baro_rate", 50.0),
            gnss_position_std=config.get("gnss_position_std", 2.5),
            gnss_velocity_std=config.get("gnss_velocity_std", 0.1),
            baro_altitude_std=config.get("baro_altitude_std", 1.0),
        )

        self._state = self.STATE_INITIALIZING
        self._alignment_samples = 0
        self._alignment_threshold = config.get("alignment_samples", 200)
        self._alignment_accels = []
        self._current_time = 0.0

        # Navigation output
        self._nav_solution = None
        self._solution_valid = False

    @property
    def state(self):
        """Current navigation computer state."""
        return self._state

    @property
    def solution_valid(self):
        """Whether the current navigation solution is valid."""
        return self._solution_valid

    @property
    def nav_solution(self):
        """Latest navigation solution dictionary."""
        return self._nav_solution

    def initialize(self, position=None, velocity=None, attitude=None):
        """Initialize navigation with known state.

        Parameters
        ----------
        position : array_like, optional
            Initial position in NED [m].
        velocity : array_like, optional
            Initial velocity in NED [m/s].
        attitude : array_like, optional
            Initial attitude quaternion [q0, q1, q2, q3].
        """
        self.fusion.reset(position=position, velocity=velocity, attitude=attitude)
        self._state = self.STATE_NAVIGATING
        self._solution_valid = True

    def process_imu(self, accel, gyro, timestamp):
        """Process IMU data and return navigation solution.

        During alignment phase, accumulates samples to estimate initial
        attitude from gravity. Once aligned, performs full navigation.

        Parameters
        ----------
        accel : array_like
            Accelerometer reading [m/s^2] (3,).
        gyro : array_like
            Gyroscope reading [rad/s] (3,).
        timestamp : float
            Timestamp [s].

        Returns
        -------
        dict or None
            Navigation solution if available, None during alignment.
        """
        self._current_time = timestamp

        if self._state == self.STATE_INITIALIZING:
            return self._run_alignment(accel, gyro, timestamp)

        self._nav_solution = self.fusion.process_imu(accel, gyro, timestamp)
        self._update_health_status()
        return self._nav_solution

    def process_gnss(self, position, velocity=None, timestamp=None):
        """Process GNSS measurement.

        Parameters
        ----------
        position : array_like
            GNSS position in NED [m] (3,).
        velocity : array_like, optional
            GNSS velocity in NED [m/s] (3,).
        timestamp : float, optional
            Timestamp [s].
        """
        if self._state in (self.STATE_INITIALIZING, self.STATE_FAULT):
            return

        accepted = self.fusion.process_gnss(position, velocity, timestamp)
        if not accepted:
            self._check_degradation()

    def process_barometer(self, altitude, timestamp=None):
        """Process barometer measurement.

        Parameters
        ----------
        altitude : float
            Barometric altitude [m].
        timestamp : float, optional
            Timestamp [s].
        """
        if self._state in (self.STATE_INITIALIZING, self.STATE_FAULT):
            return

        self.fusion.process_barometer(altitude, timestamp)

    def get_position(self):
        """Get current position estimate in NED [m]."""
        if self._nav_solution is None:
            return np.zeros(3)
        return self._nav_solution["position_ned"]

    def get_velocity(self):
        """Get current velocity estimate in NED [m/s]."""
        if self._nav_solution is None:
            return np.zeros(3)
        return self._nav_solution["velocity_ned"]

    def get_attitude(self):
        """Get current attitude quaternion [q0, q1, q2, q3]."""
        if self._nav_solution is None:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return self._nav_solution["attitude_quaternion"]

    def get_altitude(self):
        """Get current altitude above reference [m] (positive up)."""
        pos = self.get_position()
        return -pos[2]  # NED: z is negative upward

    def get_speed(self):
        """Get current speed magnitude [m/s]."""
        return float(np.linalg.norm(self.get_velocity()))

    def _run_alignment(self, accel, gyro, timestamp):
        """Run static alignment to estimate initial attitude from gravity."""
        self._alignment_accels.append(np.asarray(accel, dtype=np.float64))
        self._alignment_samples += 1

        if self._alignment_samples >= self._alignment_threshold:
            # Estimate gravity direction from averaged accelerometer
            mean_accel = np.mean(self._alignment_accels, axis=0)
            gravity_body = mean_accel / np.linalg.norm(mean_accel)

            # Compute initial attitude (aligning body z with gravity)
            attitude = self._gravity_to_quaternion(gravity_body)
            self.initialize(attitude=attitude)
            self._state = self.STATE_NAVIGATING
            return self.fusion.process_imu(accel, gyro, timestamp)

        return None

    def _update_health_status(self):
        """Update navigation state based on fusion health."""
        if not self.fusion.is_healthy:
            if self._state == self.STATE_NAVIGATING:
                self._state = self.STATE_DEGRADED
                self._solution_valid = True  # Still valid but degraded
        else:
            if self._state == self.STATE_DEGRADED:
                self._state = self.STATE_NAVIGATING
            self._solution_valid = True

        self.fusion.check_gnss_timeout(self._current_time)

    def _check_degradation(self):
        """Check if measurement rejections indicate degradation."""
        if self.fusion.measurement_rejection_rate > 0.5:
            self._state = self.STATE_DEGRADED

    @staticmethod
    def _gravity_to_quaternion(gravity_body):
        """Compute quaternion aligning body frame with NED from gravity vector.

        Assumes the rocket is stationary and gravity is the dominant force.
        """
        # In NED, gravity points along +z (downward)
        g_ned = np.array([0.0, 0.0, 1.0])
        g_body = gravity_body / np.linalg.norm(gravity_body)

        # Rotation axis
        axis = np.cross(g_body, g_ned)
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-10:
            # Already aligned
            return np.array([1.0, 0.0, 0.0, 0.0])

        axis /= axis_norm
        angle = np.arccos(np.clip(np.dot(g_body, g_ned), -1.0, 1.0))

        q = np.array([
            np.cos(angle / 2),
            axis[0] * np.sin(angle / 2),
            axis[1] * np.sin(angle / 2),
            axis[2] * np.sin(angle / 2),
        ])
        return q / np.linalg.norm(q)
