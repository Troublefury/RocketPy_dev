"""Multi-sensor fusion engine for rocket navigation.

Fuses IMU (accelerometer + gyroscope), GNSS, and barometer data
with configurable update rates and fault detection.
"""

import numpy as np

from rocketpy.gnc.navigation.ekf import ExtendedKalmanFilter


class SensorFusion:
    """Fuses multiple sensor sources into a unified navigation solution.

    Handles asynchronous sensor updates at different rates, performs
    sensor health monitoring, and provides a consolidated state estimate.

    Parameters
    ----------
    ekf : ExtendedKalmanFilter
        The underlying EKF instance for state estimation.
    imu_rate : float
        IMU update rate [Hz]. Default is 400.
    gnss_rate : float
        GNSS update rate [Hz]. Default is 10.
    baro_rate : float
        Barometer update rate [Hz]. Default is 50.
    gnss_position_std : float
        GNSS position measurement noise [m]. Default is 2.5.
    gnss_velocity_std : float
        GNSS velocity measurement noise [m/s]. Default is 0.1.
    baro_altitude_std : float
        Barometer altitude measurement noise [m]. Default is 1.0.
    innovation_gate : float
        Chi-squared gate threshold for measurement rejection (3-sigma default).
    """

    def __init__(
        self,
        ekf=None,
        imu_rate=400.0,
        gnss_rate=10.0,
        baro_rate=50.0,
        gnss_position_std=2.5,
        gnss_velocity_std=0.1,
        baro_altitude_std=1.0,
        innovation_gate=9.0,
    ):
        self.ekf = ekf if ekf is not None else ExtendedKalmanFilter()
        self.imu_rate = imu_rate
        self.gnss_rate = gnss_rate
        self.baro_rate = baro_rate
        self.gnss_position_std = gnss_position_std
        self.gnss_velocity_std = gnss_velocity_std
        self.baro_altitude_std = baro_altitude_std
        self.innovation_gate = innovation_gate

        # Timing
        self._last_imu_time = None
        self._last_gnss_time = None
        self._last_baro_time = None

        # Health monitoring
        self._gnss_healthy = True
        self._baro_healthy = True
        self._imu_healthy = True
        self._gnss_timeout = 2.0  # seconds
        self._rejected_measurements = 0
        self._total_measurements = 0

    @property
    def is_healthy(self):
        """Whether the navigation solution is healthy."""
        return self._imu_healthy and (self._gnss_healthy or self._baro_healthy)

    @property
    def measurement_rejection_rate(self):
        """Fraction of measurements rejected by innovation gate."""
        if self._total_measurements == 0:
            return 0.0
        return self._rejected_measurements / self._total_measurements

    def process_imu(self, accel, gyro, timestamp):
        """Process IMU measurement (high-rate prediction step).

        Parameters
        ----------
        accel : array_like
            Accelerometer reading in body frame [m/s^2] (3,).
        gyro : array_like
            Gyroscope reading in body frame [rad/s] (3,).
        timestamp : float
            Measurement timestamp [s].

        Returns
        -------
        dict
            Navigation solution with position, velocity, attitude.
        """
        accel = np.asarray(accel, dtype=np.float64)
        gyro = np.asarray(gyro, dtype=np.float64)

        # Sanity check on IMU data
        if np.any(np.isnan(accel)) or np.any(np.isnan(gyro)):
            self._imu_healthy = False
            return self._get_nav_solution()

        if np.linalg.norm(accel) > 500.0:  # > 50g, likely fault
            self._imu_healthy = False
            return self._get_nav_solution()

        self._imu_healthy = True
        self._last_imu_time = timestamp
        self.ekf.predict(accel, gyro, timestamp)

        return self._get_nav_solution()

    def process_gnss(self, position, velocity=None, timestamp=None):
        """Process GNSS measurement (low-rate correction step).

        Parameters
        ----------
        position : array_like
            GNSS position in NED frame [m] (3,).
        velocity : array_like, optional
            GNSS velocity in NED frame [m/s] (3,).
        timestamp : float, optional
            Measurement timestamp [s].

        Returns
        -------
        bool
            True if measurement was accepted, False if rejected.
        """
        position = np.asarray(position, dtype=np.float64)
        self._total_measurements += 1

        # Innovation gate check
        innovation = position - self.ekf.position
        innovation_cov = self.ekf.P[0:3, 0:3] + np.eye(3) * self.gnss_position_std**2
        mahalanobis_sq = innovation @ np.linalg.inv(innovation_cov) @ innovation

        if mahalanobis_sq > self.innovation_gate:
            self._rejected_measurements += 1
            return False

        self.ekf.update_gnss(
            position, velocity,
            pos_std=self.gnss_position_std,
            vel_std=self.gnss_velocity_std,
        )

        self._last_gnss_time = timestamp
        self._gnss_healthy = True
        return True

    def process_barometer(self, altitude, timestamp=None):
        """Process barometric altitude measurement.

        Parameters
        ----------
        altitude : float
            Barometric altitude above reference [m].
        timestamp : float, optional
            Measurement timestamp [s].

        Returns
        -------
        bool
            True if measurement was accepted, False if rejected.
        """
        self._total_measurements += 1

        # Innovation gate check on altitude
        predicted_alt = -self.ekf.state[2]  # NED z is negative up
        innovation = altitude - predicted_alt
        innovation_var = self.ekf.P[2, 2] + self.baro_altitude_std**2

        if (innovation**2 / innovation_var) > self.innovation_gate:
            self._rejected_measurements += 1
            return False

        self.ekf.update_barometer(altitude, alt_std=self.baro_altitude_std)
        self._last_baro_time = timestamp
        self._baro_healthy = True
        return True

    def check_gnss_timeout(self, current_time):
        """Check if GNSS has timed out (no updates within threshold).

        Parameters
        ----------
        current_time : float
            Current time [s].
        """
        if self._last_gnss_time is not None:
            if (current_time - self._last_gnss_time) > self._gnss_timeout:
                self._gnss_healthy = False

    def _get_nav_solution(self):
        """Package current navigation solution as a dictionary."""
        return {
            "position_ned": self.ekf.position,
            "velocity_ned": self.ekf.velocity,
            "attitude_quaternion": self.ekf.attitude_quaternion,
            "gyro_bias": self.ekf.gyro_bias,
            "accel_bias": self.ekf.accel_bias,
            "position_uncertainty": self.ekf.position_uncertainty,
            "velocity_uncertainty": self.ekf.velocity_uncertainty,
            "healthy": self.is_healthy,
        }

    def reset(self, position=None, velocity=None, attitude=None):
        """Reset the navigation filter state.

        Parameters
        ----------
        position : array_like, optional
            New position in NED [m].
        velocity : array_like, optional
            New velocity in NED [m/s].
        attitude : array_like, optional
            New attitude quaternion [q0, q1, q2, q3].
        """
        self.ekf = ExtendedKalmanFilter(
            process_noise_accel=self.ekf.sigma_accel,
            process_noise_gyro=self.ekf.sigma_gyro,
            process_noise_accel_bias=self.ekf.sigma_accel_bias,
            process_noise_gyro_bias=self.ekf.sigma_gyro_bias,
            initial_position=position,
            initial_velocity=velocity,
            initial_attitude=attitude,
        )
        self._last_imu_time = None
        self._last_gnss_time = None
        self._last_baro_time = None
        self._rejected_measurements = 0
        self._total_measurements = 0
