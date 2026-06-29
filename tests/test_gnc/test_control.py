"""Tests for the Control subsystem."""

import numpy as np
import pytest

from rocketpy.gnc.control import (
    AttitudeController,
    PIDController,
    ReactionControlSystem,
    ThrustVectorController,
)


class TestPIDController:
    """Tests for the PID controller."""

    def test_proportional_response(self):
        """P-only controller produces proportional output."""
        pid = PIDController(kp=2.0, ki=0.0, kd=0.0)
        output = pid.update(setpoint=10.0, measurement=5.0, timestamp=0.0)
        # First call returns 0 (initialization)
        assert output == 0.0

        output = pid.update(setpoint=10.0, measurement=5.0, timestamp=0.1)
        assert abs(output - 1.0) < 0.01  # kp * error = 2 * 5, clamped to 1.0

    def test_integral_accumulation(self):
        """I term accumulates over time."""
        pid = PIDController(kp=0.0, ki=1.0, kd=0.0, output_max=100.0)
        pid.update(1.0, 0.0, 0.0)

        # Accumulate error over time
        pid.update(1.0, 0.0, 1.0)  # error=1 for 1s
        pid.update(1.0, 0.0, 2.0)  # error=1 for 1s more
        output = pid.update(1.0, 0.0, 3.0)

        assert output > 2.0  # Should have accumulated ~3.0

    def test_output_clamping(self):
        """Output is clamped to min/max bounds."""
        pid = PIDController(kp=100.0, output_min=-0.5, output_max=0.5)
        pid.update(10.0, 0.0, 0.0)
        output = pid.update(10.0, 0.0, 0.1)
        assert output == 0.5  # Clamped to max

    def test_reset(self):
        """Reset clears internal state."""
        pid = PIDController(kp=1.0, ki=1.0)
        pid.update(10.0, 0.0, 0.0)
        pid.update(10.0, 0.0, 1.0)

        pid.reset()
        assert pid.integral == 0.0

    def test_gain_update(self):
        """Gains can be updated dynamically."""
        pid = PIDController(kp=1.0)
        pid.set_gains(kp=5.0, ki=0.1)
        assert pid.kp == 5.0
        assert pid.ki == 0.1


class TestThrustVectorControl:
    """Tests for TVC system."""

    def test_disabled_returns_zero(self):
        """Disabled TVC returns zero gimbal angles."""
        tvc = ThrustVectorController()
        result = tvc.update(np.zeros(3), np.zeros(3), 0.0)
        assert result["gimbal_pitch"] == 0.0
        assert result["gimbal_yaw"] == 0.0
        assert not result["enabled"]

    def test_enabled_responds_to_error(self):
        """Enabled TVC responds to attitude error."""
        tvc = ThrustVectorController(max_gimbal_angle=5.0)
        tvc.enable()

        # Pitch error of 0.1 rad
        error = np.array([0.1, 0.0, 0.0])
        tvc.update(error, np.zeros(3), 0.0)
        result = tvc.update(error, np.zeros(3), 0.01)

        assert result["enabled"]
        assert result["gimbal_pitch"] != 0.0

    def test_gimbal_limits(self):
        """Gimbal angles stay within mechanical limits."""
        tvc = ThrustVectorController(max_gimbal_angle=5.0)
        tvc.enable()

        # Large error
        error = np.array([1.0, 1.0, 0.0])
        tvc.update(error, np.zeros(3), 0.0)
        result = tvc.update(error, np.zeros(3), 0.01)

        assert abs(result["gimbal_pitch"]) <= 5.0
        assert abs(result["gimbal_yaw"]) <= 5.0

    def test_thrust_direction_modification(self):
        """TVC modifies thrust direction from nominal."""
        tvc = ThrustVectorController()
        tvc.enable()

        # Force a gimbal angle
        tvc._gimbal_pitch = np.radians(3.0)
        tvc._gimbal_yaw = np.radians(2.0)

        nominal = np.array([0.0, 0.0, 1.0])
        actual = tvc.get_thrust_direction(nominal)

        # Should be close to but not exactly the nominal
        assert not np.allclose(actual, nominal)
        assert abs(np.linalg.norm(actual) - 1.0) < 1e-10


class TestReactionControlSystem:
    """Tests for RCS."""

    def test_disabled_returns_zero(self):
        """Disabled RCS returns zero torque."""
        rcs = ReactionControlSystem()
        result = rcs.update(np.zeros(3), np.zeros(3), 0.0)
        assert np.allclose(result["torque"], 0.0)
        assert not result["enabled"]

    def test_fires_to_correct_error(self):
        """RCS fires thrusters to correct attitude error."""
        rcs = ReactionControlSystem(deadband=0.001)
        rcs.enable()

        # Error exceeds deadband
        error = np.array([0.1, 0.0, 0.0])
        rcs.update(error, np.zeros(3), 0.0)
        result = rcs.update(error, np.zeros(3), 0.01)

        assert result["enabled"]
        assert result["firing_state"][0] != 0  # Roll thruster firing

    def test_deadband(self):
        """RCS does not fire within deadband."""
        rcs = ReactionControlSystem(deadband=0.01, rate_deadband=0.02)
        rcs.enable()

        # Error within deadband
        error = np.array([0.005, 0.005, 0.005])
        rates = np.array([0.005, 0.005, 0.005])
        rcs.update(error, rates, 0.0)
        result = rcs.update(error, rates, 0.01)

        assert np.allclose(result["firing_state"], 0.0)

    def test_fuel_consumption(self):
        """RCS consumes fuel when firing."""
        rcs = ReactionControlSystem(fuel_mass=5.0, deadband=0.001)
        rcs.enable()
        initial_fuel = rcs.fuel_remaining

        error = np.array([0.5, 0.0, 0.0])
        rcs.update(error, np.zeros(3), 0.0)
        rcs.update(error, np.zeros(3), 0.1)

        assert rcs.fuel_remaining < initial_fuel

    def test_fuel_depletion_disables(self):
        """RCS stops firing when fuel is depleted."""
        rcs = ReactionControlSystem(fuel_mass=0.0)
        rcs.enable()

        error = np.array([0.5, 0.0, 0.0])
        result = rcs.update(error, np.zeros(3), 0.0)
        assert np.allclose(result["torque"], 0.0)


class TestAttitudeController:
    """Tests for the unified attitude controller."""

    def test_mode_setting(self):
        """Mode can be set and changes subsystem states."""
        ctrl = AttitudeController()
        ctrl.set_mode("tvc")
        assert ctrl.mode == "tvc"
        assert ctrl.tvc.enabled
        assert not ctrl.rcs.enabled

    def test_combined_mode(self):
        """Combined mode enables both TVC and RCS."""
        ctrl = AttitudeController(mode="combined")
        ctrl.set_mode("combined")
        assert ctrl.tvc.enabled
        assert ctrl.rcs.enabled

    def test_off_mode(self):
        """Off mode produces zero torque."""
        ctrl = AttitudeController()
        ctrl.set_mode("off")

        result = ctrl.update(
            np.array([1, 0, 0, 0]),
            np.zeros(3),
            0.0,
        )

        assert np.allclose(result["torque"], 0.0)
        assert result["mode"] == "off"

    def test_attitude_error_computation(self):
        """Attitude error is correctly computed from quaternions."""
        ctrl = AttitudeController()

        # Same attitude -> zero error
        error = ctrl._compute_attitude_error(
            np.array([1, 0, 0, 0]),
            np.array([1, 0, 0, 0]),
        )
        assert np.allclose(error, 0.0, atol=1e-10)

    def test_invalid_mode_raises(self):
        """Invalid mode raises ValueError."""
        ctrl = AttitudeController()
        with pytest.raises(ValueError):
            ctrl.set_mode("invalid_mode")
