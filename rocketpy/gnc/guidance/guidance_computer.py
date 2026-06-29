"""Top-level guidance computer coordinating trajectory planning and execution.

Manages flight phases, selects appropriate guidance algorithms,
and provides commanded thrust direction and magnitude to the control system.
"""

import numpy as np

from rocketpy.gnc.guidance.powered_explicit_guidance import PoweredExplicitGuidance
from rocketpy.gnc.guidance.trajectory_planner import TrajectoryPlanner


class GuidanceComputer:
    """High-level guidance computer for rocket missions.

    Coordinates between trajectory planning and real-time guidance
    algorithms. Manages mission phases and transitions between
    open-loop and closed-loop guidance.

    Parameters
    ----------
    config : dict, optional
        Configuration with keys:
        - target_altitude: Target altitude [m]
        - target_velocity: Target velocity [m/s]
        - exhaust_velocity: Engine Isp * g0 [m/s]
        - thrust: Engine thrust [N]
        - vehicle_mass: Initial mass [kg]
        - gravity: Local gravity [m/s^2]
        - guidance_rate: Guidance update rate [Hz]
        - peg_start_time: Time to switch to PEG [s]
    """

    # Mission phases
    PHASE_PRELAUNCH = "PRELAUNCH"
    PHASE_LIFTOFF = "LIFTOFF"
    PHASE_VERTICAL_ASCENT = "VERTICAL_ASCENT"
    PHASE_PITCH_KICK = "PITCH_KICK"
    PHASE_GRAVITY_TURN = "GRAVITY_TURN"
    PHASE_CLOSED_LOOP = "CLOSED_LOOP_GUIDANCE"
    PHASE_COAST = "COAST"
    PHASE_DESCENT = "DESCENT"
    PHASE_LANDING = "LANDING"
    PHASE_TERMINAL = "TERMINAL"

    def __init__(self, config=None):
        config = config or {}

        self.target_altitude = config.get("target_altitude", 100000.0)
        self.target_velocity = config.get("target_velocity", None)
        self.exhaust_velocity = config.get("exhaust_velocity", 3000.0)
        self.thrust = config.get("thrust", 25000.0)
        self.vehicle_mass = config.get("vehicle_mass", 1000.0)
        self.gravity = config.get("gravity", 9.80665)
        self.guidance_rate = config.get("guidance_rate", 10.0)
        self.peg_start_time = config.get("peg_start_time", 60.0)

        # Trajectory planner
        self.planner = TrajectoryPlanner(
            target_altitude=self.target_altitude,
            target_velocity=self.target_velocity,
            gravity=self.gravity,
        )

        # PEG instance (initialized when needed)
        self._peg = None
        self._phase = self.PHASE_PRELAUNCH
        self._mission_time = 0.0
        self._last_guidance_time = 0.0
        self._trajectory_plan = None

        # Commanded outputs
        self._thrust_direction = np.array([0.0, 0.0, 1.0])  # Up
        self._throttle = 0.0
        self._pitch_command = 90.0  # degrees from horizontal

        # Go/No-Go criteria
        self._go_for_launch = False
        self._abort = False
        self._abort_reason = ""

    @property
    def phase(self):
        """Current mission phase."""
        return self._phase

    @property
    def thrust_direction(self):
        """Commanded thrust direction (unit vector in body frame)."""
        return self._thrust_direction.copy()

    @property
    def throttle(self):
        """Commanded throttle [0-1]."""
        return self._throttle

    @property
    def pitch_command(self):
        """Commanded pitch angle [deg from horizontal]."""
        return self._pitch_command

    @property
    def is_abort(self):
        """Whether mission abort has been commanded."""
        return self._abort

    def arm(self):
        """Arm the guidance computer for launch."""
        self._go_for_launch = True
        self._phase = self.PHASE_PRELAUNCH

    def initiate_launch(self):
        """Command liftoff."""
        if not self._go_for_launch:
            return False
        self._phase = self.PHASE_LIFTOFF
        self._throttle = 1.0
        self._mission_time = 0.0
        return True

    def abort(self, reason=""):
        """Command mission abort.

        Parameters
        ----------
        reason : str
            Reason for abort.
        """
        self._abort = True
        self._abort_reason = reason
        self._throttle = 0.0
        self._phase = self.PHASE_TERMINAL

    def update(self, nav_solution, mass, time):
        """Run one guidance cycle.

        Parameters
        ----------
        nav_solution : dict
            Navigation solution with position_ned, velocity_ned, attitude.
        mass : float
            Current vehicle mass [kg].
        time : float
            Mission elapsed time [s].

        Returns
        -------
        dict
            Guidance commands with thrust_direction, throttle, phase.
        """
        if self._abort:
            return self._get_abort_command()

        self._mission_time = time
        self.vehicle_mass = mass

        # Check if it's time for a guidance update
        dt_since_update = time - self._last_guidance_time
        if dt_since_update < (1.0 / self.guidance_rate) and self._phase != self.PHASE_LIFTOFF:
            return self._get_current_command()

        self._last_guidance_time = time

        # Phase management
        if self._phase == self.PHASE_LIFTOFF:
            self._run_liftoff_guidance(nav_solution)
        elif self._phase == self.PHASE_VERTICAL_ASCENT:
            self._run_vertical_ascent(nav_solution, time)
        elif self._phase == self.PHASE_PITCH_KICK:
            self._run_pitch_kick(nav_solution, time)
        elif self._phase == self.PHASE_GRAVITY_TURN:
            self._run_gravity_turn(nav_solution, time)
        elif self._phase == self.PHASE_CLOSED_LOOP:
            self._run_closed_loop_guidance(nav_solution, mass, time)
        elif self._phase == self.PHASE_COAST:
            self._run_coast(nav_solution)
        elif self._phase == self.PHASE_DESCENT:
            self._run_descent_guidance(nav_solution, mass, time)

        return self._get_current_command()

    def plan_mission(self, **kwargs):
        """Generate trajectory plan for the mission.

        Parameters
        ----------
        **kwargs
            Passed to TrajectoryPlanner.plan_gravity_turn().

        Returns
        -------
        dict
            Mission trajectory plan.
        """
        self._trajectory_plan = self.planner.plan_gravity_turn(**kwargs)
        return self._trajectory_plan

    def evaluate_go_nogo(self, wind_speed=0.0, visibility=10000.0,
                         battery_voltage=None, pressure=101325.0):
        """Evaluate Go/No-Go criteria for launch.

        Parameters
        ----------
        wind_speed : float
            Surface wind speed [m/s].
        visibility : float
            Visibility [m].
        battery_voltage : float, optional
            Flight computer battery voltage [V].
        pressure : float
            Atmospheric pressure [Pa].

        Returns
        -------
        dict
            Go/No-Go assessment with criteria results.
        """
        criteria = {}

        # Wind constraint (typically < 15 m/s for small rockets)
        criteria["wind"] = {
            "value": wind_speed,
            "limit": 15.0,
            "go": wind_speed <= 15.0,
        }

        # Visibility
        criteria["visibility"] = {
            "value": visibility,
            "limit": 5000.0,
            "go": visibility >= 5000.0,
        }

        # Battery
        if battery_voltage is not None:
            criteria["battery"] = {
                "value": battery_voltage,
                "limit": 11.0,
                "go": battery_voltage >= 11.0,
            }

        # Overall
        all_go = all(c["go"] for c in criteria.values())
        self._go_for_launch = all_go

        return {
            "overall": "GO" if all_go else "NO-GO",
            "criteria": criteria,
        }

    def _run_liftoff_guidance(self, nav_solution):
        """Guidance logic during liftoff."""
        self._thrust_direction = np.array([0.0, 0.0, 1.0])  # Straight up (NED: -z)
        self._throttle = 1.0
        self._pitch_command = 90.0

        # Transition to vertical ascent after clearing tower
        altitude = -nav_solution.get("position_ned", np.zeros(3))[2]
        if altitude > 10.0:  # Clear of launch rail
            self._phase = self.PHASE_VERTICAL_ASCENT

    def _run_vertical_ascent(self, nav_solution, time):
        """Guidance during vertical ascent phase."""
        self._thrust_direction = np.array([0.0, 0.0, 1.0])
        self._throttle = 1.0
        self._pitch_command = 90.0

        # Transition to pitch kick at configured time
        plan = self._trajectory_plan
        if plan and time >= plan.get("pitch_kick_time", 10.0):
            self._phase = self.PHASE_PITCH_KICK

    def _run_pitch_kick(self, nav_solution, time):
        """Execute pitch-over maneuver."""
        plan = self._trajectory_plan
        kick_angle = plan.get("pitch_kick_angle", 2.0) if plan else 2.0

        self._pitch_command = 90.0 - kick_angle
        # Convert pitch to thrust direction in NED
        pitch_rad = np.radians(self._pitch_command)
        self._thrust_direction = np.array([
            np.cos(pitch_rad), 0.0, -np.sin(pitch_rad)
        ])
        self._throttle = 1.0

        # Transition to gravity turn after kick
        kick_duration = 2.0
        plan_kick_time = plan.get("pitch_kick_time", 10.0) if plan else 10.0
        if time >= plan_kick_time + kick_duration:
            self._phase = self.PHASE_GRAVITY_TURN

    def _run_gravity_turn(self, nav_solution, time):
        """Gravity-turn guidance: follow velocity vector."""
        velocity = nav_solution.get("velocity_ned", np.zeros(3))
        v_norm = np.linalg.norm(velocity)

        if v_norm > 1.0:
            self._thrust_direction = velocity / v_norm
        self._throttle = 1.0

        # Compute pitch from velocity vector
        if v_norm > 1.0:
            v_up = -velocity[2]  # NED: -z is up
            self._pitch_command = np.degrees(np.arcsin(
                np.clip(v_up / v_norm, -1.0, 1.0)
            ))

        # Transition to closed-loop guidance
        if time >= self.peg_start_time:
            self._initialize_peg()
            self._phase = self.PHASE_CLOSED_LOOP

    def _run_closed_loop_guidance(self, nav_solution, mass, time):
        """Run Powered Explicit Guidance."""
        if self._peg is None:
            self._initialize_peg()

        position = nav_solution.get("position_ned", np.zeros(3))
        velocity = nav_solution.get("velocity_ned", np.zeros(3))

        result = self._peg.update(position, velocity, mass, time)
        self._thrust_direction = result["thrust_direction"]
        self._throttle = 1.0

        # Compute pitch
        v_up = -self._thrust_direction[2]
        self._pitch_command = np.degrees(np.arcsin(np.clip(v_up, -1.0, 1.0)))

        # Check for burnout
        if self._peg.is_burnout():
            self._throttle = 0.0
            self._phase = self.PHASE_COAST

    def _run_coast(self, nav_solution):
        """Coast phase guidance (engines off)."""
        self._throttle = 0.0

    def _run_descent_guidance(self, nav_solution, mass, time):
        """Powered descent guidance for landing."""
        position = nav_solution.get("position_ned", np.zeros(3))
        velocity = nav_solution.get("velocity_ned", np.zeros(3))
        altitude = -position[2]

        # Point thrust opposite to velocity for braking
        v_norm = np.linalg.norm(velocity)
        if v_norm > 0.1:
            self._thrust_direction = -velocity / v_norm
        else:
            self._thrust_direction = np.array([0.0, 0.0, -1.0])  # Up

        # Throttle based on altitude and velocity
        if altitude < 10.0 and v_norm < 2.0:
            self._throttle = 0.3  # Soft landing
            self._phase = self.PHASE_LANDING
        else:
            self._throttle = 1.0

    def _initialize_peg(self):
        """Initialize Powered Explicit Guidance algorithm."""
        earth_radius = 6371000.0
        self._peg = PoweredExplicitGuidance(
            target_radius=earth_radius + self.target_altitude,
            target_velocity=self.planner.target_velocity if self.target_velocity is None else self.target_velocity,
            exhaust_velocity=self.exhaust_velocity,
            thrust=self.thrust,
            vehicle_mass=self.vehicle_mass,
        )

    def _get_current_command(self):
        """Package current guidance command."""
        return {
            "thrust_direction": self._thrust_direction.copy(),
            "throttle": self._throttle,
            "pitch_command": self._pitch_command,
            "phase": self._phase,
            "mission_time": self._mission_time,
        }

    def _get_abort_command(self):
        """Return abort guidance command."""
        return {
            "thrust_direction": np.array([0.0, 0.0, 0.0]),
            "throttle": 0.0,
            "pitch_command": 0.0,
            "phase": self.PHASE_TERMINAL,
            "mission_time": self._mission_time,
            "abort": True,
            "abort_reason": self._abort_reason,
        }
