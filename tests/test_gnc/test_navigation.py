"""Tests for the Navigation subsystem (EKF, SensorFusion, NavigationComputer)."""

import numpy as np
import pytest

from rocketpy.gnc.navigation import (
    ExtendedKalmanFilter,
    NavigationComputer,
    SensorFusion,
)


class TestExtendedKalmanFilter:
    """Tests for the 15-state Extended Kalman Filter."""

    def test_initialization_defaults(self):
        """EKF initializes with correct default state."""
        ekf = ExtendedKalmanFilter()
        assert np.allclose(ekf.position, [0, 0, 0])
        assert np.allclose(ekf.velocity, [0, 0, 0])
        assert np.allclose(ekf.attitude_quaternion, [1, 0, 0, 0])
        assert np.allclose(ekf.gyro_bias, [0, 0, 0])
        assert np.allclose(ekf.accel_bias, [0, 0, 0])

    def test_initialization_custom(self):
        """EKF initializes with custom state."""
        ekf = ExtendedKalmanFilter(
            initial_position=[100, 200, -50],
            initial_velocity=[10, 5, -3],
        )
        assert np.allclose(ekf.position, [100, 200, -50])
        assert np.allclose(ekf.velocity, [10, 5, -3])

    def test_predict_propagates_state(self):
        """Prediction step propagates position from velocity."""
        ekf = ExtendedKalmanFilter(initial_velocity=[10, 0, 0])

        # Simulate 1 second with no acceleration (just gravity)
        accel = np.array([0, 0, -9.80665])  # Body frame, upright
        gyro = np.array([0, 0, 0])

        # First call initializes time
        ekf.predict(accel, gyro, 0.0)
        # Second call actually propagates
        ekf.predict(accel, gyro, 1.0)

        # Position should have moved roughly 10m in x
        assert ekf.position[0] > 5.0  # Moved forward

    def test_predict_covariance_grows(self):
        """Prediction increases state uncertainty."""
        ekf = ExtendedKalmanFilter()
        initial_trace = np.trace(ekf.P)

        accel = np.array([0, 0, -9.80665])
        gyro = np.array([0, 0, 0])

        ekf.predict(accel, gyro, 0.0)
        ekf.predict(accel, gyro, 0.1)

        assert np.trace(ekf.P) > initial_trace

    def test_gnss_update_reduces_uncertainty(self):
        """GNSS measurement update reduces position uncertainty."""
        ekf = ExtendedKalmanFilter()

        # Run a prediction
        accel = np.array([0, 0, -9.80665])
        gyro = np.array([0, 0, 0])
        ekf.predict(accel, gyro, 0.0)
        ekf.predict(accel, gyro, 0.1)

        pre_update_uncertainty = ekf.position_uncertainty.copy()

        # GNSS update at origin
        ekf.update_gnss(np.array([0.0, 0.0, 0.0]))

        post_update_uncertainty = ekf.position_uncertainty
        assert np.all(post_update_uncertainty <= pre_update_uncertainty)

    def test_barometer_update(self):
        """Barometric altitude update corrects vertical estimate."""
        ekf = ExtendedKalmanFilter(initial_position=[0, 0, -100])  # 100m up

        accel = np.array([0, 0, -9.80665])
        gyro = np.array([0, 0, 0])
        ekf.predict(accel, gyro, 0.0)
        ekf.predict(accel, gyro, 0.1)

        # Barometer says 100m altitude
        ekf.update_barometer(100.0, alt_std=1.0)

        # Altitude should be close to 100m
        altitude = -ekf.position[2]
        assert abs(altitude - 100.0) < 15.0  # Within 15m

    def test_quaternion_remains_normalized(self):
        """Quaternion stays normalized through predict/update cycles."""
        ekf = ExtendedKalmanFilter()

        accel = np.array([0.5, 0.2, -9.8])
        gyro = np.array([0.1, 0.05, 0.02])

        ekf.predict(accel, gyro, 0.0)
        for t in np.arange(0.01, 1.0, 0.01):
            ekf.predict(accel, gyro, t)

        q_norm = np.linalg.norm(ekf.attitude_quaternion)
        assert abs(q_norm - 1.0) < 1e-10


class TestSensorFusion:
    """Tests for multi-sensor fusion."""

    def test_imu_processing(self):
        """Sensor fusion processes IMU data and returns nav solution."""
        fusion = SensorFusion()
        result = fusion.process_imu(
            accel=np.array([0, 0, -9.80665]),
            gyro=np.array([0, 0, 0]),
            timestamp=0.0,
        )
        assert "position_ned" in result
        assert "velocity_ned" in result
        assert "attitude_quaternion" in result
        assert result["healthy"]

    def test_gnss_acceptance(self):
        """GNSS measurement within gate is accepted."""
        fusion = SensorFusion()

        # Initialize with IMU
        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.0)
        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.01)

        # GNSS at a reasonable position
        accepted = fusion.process_gnss(np.array([0.0, 0.0, 0.0]))
        assert accepted

    def test_gnss_rejection(self):
        """GNSS measurement outside innovation gate is rejected."""
        fusion = SensorFusion(innovation_gate=1.0)

        # Initialize
        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.0)
        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.01)

        # GNSS very far away (should be rejected)
        accepted = fusion.process_gnss(np.array([10000.0, 10000.0, 10000.0]))
        assert not accepted

    def test_health_monitoring(self):
        """Health degrades with bad IMU data."""
        fusion = SensorFusion()

        # NaN accelerometer data
        fusion.process_imu(
            accel=np.array([np.nan, 0, 0]),
            gyro=np.zeros(3),
            timestamp=0.0,
        )
        assert not fusion._imu_healthy

    def test_measurement_rejection_rate(self):
        """Measurement rejection rate is tracked correctly."""
        fusion = SensorFusion(innovation_gate=0.001)  # Very tight gate

        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.0)
        fusion.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.01)

        # All measurements should be rejected with tight gate
        fusion.process_gnss(np.array([1.0, 0.0, 0.0]))
        fusion.process_gnss(np.array([2.0, 0.0, 0.0]))

        assert fusion.measurement_rejection_rate > 0


class TestNavigationComputer:
    """Tests for the high-level NavigationComputer."""

    def test_initialization(self):
        """NavComputer starts in INITIALIZING state."""
        nav = NavigationComputer()
        assert nav.state == NavigationComputer.STATE_INITIALIZING

    def test_explicit_initialization(self):
        """Explicit initialization transitions to NAVIGATING."""
        nav = NavigationComputer()
        nav.initialize(position=np.zeros(3))
        assert nav.state == NavigationComputer.STATE_NAVIGATING
        assert nav.solution_valid

    def test_static_alignment(self):
        """Static alignment computes initial attitude from gravity."""
        nav = NavigationComputer(config={"alignment_samples": 10})

        # Feed accelerometer data pointing down (gravity in body frame)
        for i in range(15):
            nav.process_imu(
                accel=np.array([0, 0, 9.80665]),  # Gravity in body z
                gyro=np.zeros(3),
                timestamp=i * 0.01,
            )

        # Should have transitioned to NAVIGATING
        assert nav.state == NavigationComputer.STATE_NAVIGATING

    def test_get_altitude(self):
        """Altitude accessor works correctly."""
        nav = NavigationComputer()
        nav.initialize(position=np.array([0, 0, -500]))  # 500m up in NED
        # Process one IMU sample to generate solution
        nav.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.0)
        assert nav.get_altitude() > 400  # Should be ~500m

    def test_get_speed(self):
        """Speed accessor returns magnitude."""
        nav = NavigationComputer()
        nav.initialize(velocity=np.array([100, 0, 0]))
        nav.process_imu(np.array([0, 0, -9.80665]), np.zeros(3), 0.0)
        assert nav.get_speed() > 90  # Should be ~100m/s
