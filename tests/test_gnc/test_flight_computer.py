"""Tests for the integrated FlightComputer."""

import numpy as np
import pytest

from rocketpy.gnc import FlightComputer


class TestFlightComputer:
    """Tests for the integrated GNC flight computer."""

    def test_initialization(self):
        """Flight computer initializes all subsystems."""
        fc = FlightComputer(config={
            "guidance": {"target_altitude": 100000.0, "thrust": 25000.0},
        })
        assert not fc.armed
        assert not fc.running

    def test_arm_and_launch(self):
        """Flight computer can arm and launch."""
        fc = FlightComputer()
        fc.initialize()
        fc.arm()
        assert fc.armed

        assert fc.launch()
        assert fc.running

    def test_update_cycle(self):
        """Complete update cycle runs without errors."""
        fc = FlightComputer(config={
            "guidance": {"target_altitude": 100000.0, "thrust": 25000.0},
        })
        fc.initialize()
        fc.arm()
        fc.launch()

        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]

        result = fc.update(time=1.0, state=state)

        assert "thrust_direction" in result
        assert "throttle" in result
        assert "phase" in result

    def test_update_with_sensors(self):
        """Update cycle works with sensor data."""
        fc = FlightComputer()
        fc.initialize()
        fc.arm()
        fc.launch()

        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]
        sensors = {
            "accel": np.array([0, 0, -15.0]),
            "gyro": np.array([0.01, 0.01, 0.0]),
        }

        result = fc.update(time=1.0, state=state, sensors=sensors)
        assert result["nav_healthy"]

    def test_abort(self):
        """Abort shuts down guidance and control."""
        fc = FlightComputer()
        fc.initialize()
        fc.arm()
        fc.launch()

        fc.abort("test reason")
        assert not fc.running

    def test_shutdown(self):
        """Shutdown finalizes telemetry."""
        fc = FlightComputer(enable_telemetry=True)
        fc.initialize()
        fc.arm()
        fc.launch()

        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]
        fc.update(time=1.0, state=state)

        fc.shutdown()
        assert not fc.running
        assert not fc.recorder.is_recording

    def test_get_controller_function(self):
        """Controller function has correct signature for RocketPy."""
        fc = FlightComputer()
        fc.initialize()
        fc.arm()
        fc.launch()

        controller_fn = fc.get_controller_function()
        assert callable(controller_fn)

        # Call with RocketPy-style arguments
        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]
        result = controller_fn(
            time=1.0,
            sampling_rate=100.0,
            state=state,
            state_history=[state],
            observed_variables=[],
            interactive_objects=[],
            sensors=[],
            environment=None,
        )

        assert isinstance(result, list)
        assert len(result) == 3  # throttle, direction, phase

    def test_summary(self):
        """Summary returns mission information."""
        fc = FlightComputer(mission_name="test_mission")
        fc.initialize()
        fc.arm()
        fc.launch()

        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]
        fc.update(time=1.0, state=state)

        summary = fc.get_summary()
        assert "mission_time_s" in summary
        assert "navigation_state" in summary
        assert "guidance_phase" in summary

    def test_mass_update(self):
        """Mass can be updated during flight."""
        fc = FlightComputer()
        fc.set_mass(450.0)
        assert fc._vehicle_mass == 450.0

    def test_telemetry_disabled(self):
        """Works correctly with telemetry disabled."""
        fc = FlightComputer(enable_telemetry=False)
        fc.initialize()
        fc.arm()
        fc.launch()

        state = [0, 0, -100, 0, 0, -50, 1, 0, 0, 0, 0, 0, 0]
        result = fc.update(time=1.0, state=state)
        assert "throttle" in result
