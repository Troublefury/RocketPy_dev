"""Tests for the Guidance subsystem."""

import numpy as np
import pytest

from rocketpy.gnc.guidance import (
    GuidanceComputer,
    PoweredExplicitGuidance,
    TrajectoryPlanner,
)


class TestTrajectoryPlanner:
    """Tests for trajectory planning."""

    def test_gravity_turn_plan(self):
        """Generates a valid gravity turn plan."""
        planner = TrajectoryPlanner(target_altitude=100000.0)
        plan = planner.plan_gravity_turn(
            pitch_kick_angle=2.0,
            pitch_kick_time=10.0,
        )

        assert plan["type"] == "gravity_turn"
        assert len(plan["phases"]) >= 3
        assert plan["phases"][0]["name"] == "vertical_ascent"
        assert plan["estimated_burn_time"] > 0

    def test_gravity_turn_with_mass_data(self):
        """Gravity turn plan uses mass data for burn time."""
        planner = TrajectoryPlanner(target_altitude=100000.0)
        plan = planner.plan_gravity_turn(
            dry_mass=100.0,
            fuel_mass=400.0,
            isp=300.0,
            thrust_to_weight=1.5,
        )

        assert plan["estimated_burn_time"] > 0
        assert plan["estimated_burn_time"] < 500  # Reasonable range

    def test_powered_descent_plan(self):
        """Generates a valid powered descent plan."""
        planner = TrajectoryPlanner()
        plan = planner.plan_powered_descent(
            current_altitude=5000.0,
            current_velocity=200.0,
            max_thrust=50000.0,
            vehicle_mass=500.0,
        )

        assert plan["type"] == "powered_descent"
        assert plan["ignition_altitude"] > 0
        assert plan["burn_time"] > 0
        assert "throttle_profile" in plan

    def test_reference_state_lookup(self):
        """Reference state returns correct phase data."""
        planner = TrajectoryPlanner(target_altitude=100000.0)
        planner.plan_gravity_turn(pitch_kick_time=10.0)

        # During vertical ascent
        ref = planner.get_reference_state(5.0)
        assert ref["phase"] == "vertical_ascent"
        assert ref["throttle"] == 1.0

    def test_waypoint_management(self):
        """Waypoints can be added and are time-ordered."""
        planner = TrajectoryPlanner()

        planner.add_waypoint(time=30.0, position=[0, 0, -5000])
        planner.add_waypoint(time=10.0, position=[0, 0, -1000])
        planner.add_waypoint(time=60.0, position=[1000, 0, -10000])

        assert planner._waypoints[0]["time"] == 10.0
        assert planner._waypoints[1]["time"] == 30.0
        assert planner._waypoints[2]["time"] == 60.0


class TestPoweredExplicitGuidance:
    """Tests for Powered Explicit Guidance algorithm."""

    def test_initialization(self):
        """PEG initializes with default parameters."""
        peg = PoweredExplicitGuidance()
        assert peg.time_to_go > 0
        assert not peg.converged

    def test_update_computes_direction(self):
        """PEG update produces a valid thrust direction."""
        peg = PoweredExplicitGuidance(
            target_radius=6571000.0,
            target_velocity=7800.0,
            exhaust_velocity=3000.0,
            thrust=25000.0,
            vehicle_mass=1000.0,
        )

        result = peg.update(
            position=np.array([6371000.0, 0, 0]),  # On surface
            velocity=np.array([0, 5000.0, 0]),  # Moving tangentially
            mass=1000.0,
            time=0.0,
        )

        assert "thrust_direction" in result
        assert "time_to_go" in result
        direction = result["thrust_direction"]
        assert abs(np.linalg.norm(direction) - 1.0) < 0.01

    def test_burnout_detection(self):
        """PEG detects burnout condition."""
        peg = PoweredExplicitGuidance()
        peg._t_go = 0.05  # Very short time to go
        assert peg.is_burnout()

    def test_get_thrust_command(self):
        """Thrust command is a unit vector."""
        peg = PoweredExplicitGuidance()
        cmd = peg.get_thrust_command(dt=0.0)
        assert abs(np.linalg.norm(cmd) - 1.0) < 1e-10


class TestGuidanceComputer:
    """Tests for the top-level GuidanceComputer."""

    def test_arm_and_launch(self):
        """Guidance computer can arm and initiate launch."""
        gc = GuidanceComputer()
        gc.arm()
        assert gc.initiate_launch()
        assert gc.phase == GuidanceComputer.PHASE_LIFTOFF

    def test_launch_without_arm_fails(self):
        """Launch without arming returns False."""
        gc = GuidanceComputer()
        assert not gc.initiate_launch()

    def test_abort(self):
        """Abort transitions to terminal phase."""
        gc = GuidanceComputer()
        gc.arm()
        gc.initiate_launch()
        gc.abort("test abort")
        assert gc.is_abort
        assert gc.phase == GuidanceComputer.PHASE_TERMINAL

    def test_go_nogo_evaluation(self):
        """Go/No-Go evaluates criteria correctly."""
        gc = GuidanceComputer()

        # Good conditions
        result = gc.evaluate_go_nogo(wind_speed=5.0, visibility=10000.0)
        assert result["overall"] == "GO"

        # Bad wind
        gc2 = GuidanceComputer()
        result = gc2.evaluate_go_nogo(wind_speed=20.0, visibility=10000.0)
        assert result["overall"] == "NO-GO"

    def test_mission_planning(self):
        """Can generate a mission plan."""
        gc = GuidanceComputer(config={"target_altitude": 100000.0})
        plan = gc.plan_mission(pitch_kick_time=10.0)
        assert plan is not None
        assert "phases" in plan

    def test_phase_transitions(self):
        """Guidance transitions through expected phases."""
        gc = GuidanceComputer(config={"peg_start_time": 5.0})
        gc.plan_mission(pitch_kick_time=2.0)
        gc.arm()
        gc.initiate_launch()

        nav = {
            "position_ned": np.array([0, 0, -50]),  # 50m up
            "velocity_ned": np.array([0, 0, -20]),
        }

        # Update at t=0 (liftoff -> vertical ascent after clearing tower)
        cmd = gc.update(nav, mass=500.0, time=0.1)
        assert cmd["throttle"] == 1.0
