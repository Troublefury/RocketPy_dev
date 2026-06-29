"""Trajectory planning for rocket missions.

Generates reference trajectories including ascent profiles,
gravity turn parameters, and coast/burn phase timing.
"""

import numpy as np
from scipy.optimize import minimize_scalar


class TrajectoryPlanner:
    """Plans optimal trajectories for rocket flight phases.

    Supports ascent trajectory optimization, gravity turn planning,
    coast phase prediction, and powered descent planning.

    Parameters
    ----------
    target_altitude : float
        Target orbital/apogee altitude [m].
    target_velocity : float, optional
        Target velocity at burnout [m/s]. Default computes from altitude.
    max_acceleration : float
        Maximum allowed acceleration [m/s^2]. Default is 60 (6g).
    min_throttle : float
        Minimum throttle setting [0-1]. Default is 0.4.
    max_throttle : float
        Maximum throttle setting [0-1]. Default is 1.0.
    gravity : float
        Local gravitational acceleration [m/s^2]. Default is 9.80665.
    """

    def __init__(
        self,
        target_altitude=100000.0,
        target_velocity=None,
        max_acceleration=60.0,
        min_throttle=0.4,
        max_throttle=1.0,
        gravity=9.80665,
    ):
        self.target_altitude = target_altitude
        self.target_velocity = target_velocity
        self.max_acceleration = max_acceleration
        self.min_throttle = min_throttle
        self.max_throttle = max_throttle
        self.gravity = gravity

        # Derived parameters
        if target_velocity is None:
            # Approximate orbital velocity for circular orbit at target_alt
            earth_radius = 6371000.0
            mu = 3.986004418e14  # Earth GM [m^3/s^2]
            r = earth_radius + target_altitude
            self.target_velocity = np.sqrt(mu / r)

        self._waypoints = []
        self._phase_plan = []

    def plan_gravity_turn(self, initial_altitude=0.0, initial_velocity=0.0,
                          pitch_kick_angle=2.0, pitch_kick_time=10.0,
                          thrust_to_weight=1.5, dry_mass=None, fuel_mass=None,
                          isp=None):
        """Plan a gravity turn trajectory from launch to target.

        Parameters
        ----------
        initial_altitude : float
            Launch site altitude [m].
        initial_velocity : float
            Initial velocity [m/s] (usually 0 for launch).
        pitch_kick_angle : float
            Pitch-over angle after vertical ascent [deg]. Default is 2.
        pitch_kick_time : float
            Time of pitch kick maneuver after liftoff [s]. Default is 10.
        thrust_to_weight : float
            Initial thrust-to-weight ratio. Default is 1.5.
        dry_mass : float, optional
            Vehicle dry mass [kg].
        fuel_mass : float, optional
            Initial fuel mass [kg].
        isp : float, optional
            Specific impulse [s].

        Returns
        -------
        dict
            Trajectory plan with phases, timing, and reference states.
        """
        plan = {
            "type": "gravity_turn",
            "phases": [],
            "target_altitude": self.target_altitude,
            "target_velocity": self.target_velocity,
        }

        # Phase 1: Vertical ascent
        plan["phases"].append({
            "name": "vertical_ascent",
            "start_time": 0.0,
            "end_time": pitch_kick_time,
            "pitch_angle": 90.0,  # degrees from horizontal
            "throttle": self.max_throttle,
        })

        # Phase 2: Pitch kick
        plan["phases"].append({
            "name": "pitch_kick",
            "start_time": pitch_kick_time,
            "end_time": pitch_kick_time + 2.0,
            "pitch_angle": 90.0 - pitch_kick_angle,
            "throttle": self.max_throttle,
        })

        # Phase 3: Gravity turn (aerodynamically guided)
        # Estimate burn time using Tsiolkovsky equation if mass data available
        if dry_mass is not None and fuel_mass is not None and isp is not None:
            ve = isp * self.gravity  # exhaust velocity
            mass_ratio = (dry_mass + fuel_mass) / dry_mass
            delta_v = ve * np.log(mass_ratio)
            total_mass = dry_mass + fuel_mass
            thrust = thrust_to_weight * total_mass * self.gravity
            mdot = thrust / ve
            burn_time = fuel_mass / mdot
        else:
            # Rough estimate
            delta_v = self.target_velocity + 1500  # losses
            burn_time = delta_v / (thrust_to_weight * self.gravity - self.gravity)

        plan["phases"].append({
            "name": "gravity_turn",
            "start_time": pitch_kick_time + 2.0,
            "end_time": burn_time,
            "pitch_angle": "follow_velocity_vector",
            "throttle": self.max_throttle,
        })

        # Phase 4: Coast to apogee (if suborbital)
        if self.target_altitude < 200000:  # Suborbital
            plan["phases"].append({
                "name": "coast",
                "start_time": burn_time,
                "end_time": None,  # Until apogee
                "pitch_angle": "free",
                "throttle": 0.0,
            })

        plan["estimated_burn_time"] = burn_time
        plan["pitch_kick_angle"] = pitch_kick_angle
        plan["pitch_kick_time"] = pitch_kick_time

        self._phase_plan = plan["phases"]
        return plan

    def plan_powered_descent(self, current_altitude, current_velocity,
                             target_altitude=0.0, max_thrust=None,
                             vehicle_mass=None):
        """Plan a powered descent trajectory (propulsive landing).

        Uses a constant-deceleration approach similar to Rocket Lab's
        Electron first stage recovery.

        Parameters
        ----------
        current_altitude : float
            Current altitude above landing site [m].
        current_velocity : float
            Current descent velocity (positive downward) [m/s].
        target_altitude : float
            Target landing altitude [m]. Default is 0.
        max_thrust : float
            Maximum available thrust [N].
        vehicle_mass : float
            Current vehicle mass [kg].

        Returns
        -------
        dict
            Descent plan with ignition timing and throttle profile.
        """
        altitude = current_altitude - target_altitude
        velocity = abs(current_velocity)

        if max_thrust is not None and vehicle_mass is not None:
            max_decel = max_thrust / vehicle_mass - self.gravity
        else:
            max_decel = 3 * self.gravity  # Assume 4g total, minus 1g gravity

        # Compute ignition altitude for constant deceleration
        # v^2 = 2 * a * h => h = v^2 / (2*a)
        ignition_altitude = velocity**2 / (2 * max_decel)

        # Add safety margin (start burn 20% higher)
        ignition_altitude *= 1.2

        # Time to ignition (free-fall from current alt to ignition alt)
        fall_distance = altitude - ignition_altitude
        if fall_distance > 0:
            time_to_ignition = (
                -velocity + np.sqrt(velocity**2 + 2 * self.gravity * fall_distance)
            ) / self.gravity
        else:
            time_to_ignition = 0.0

        # Burn time
        burn_time = velocity / max_decel

        plan = {
            "type": "powered_descent",
            "ignition_altitude": ignition_altitude,
            "time_to_ignition": time_to_ignition,
            "burn_time": burn_time,
            "throttle_profile": self._compute_descent_throttle(
                altitude, velocity, max_decel, burn_time
            ),
            "target_altitude": target_altitude,
        }

        return plan

    def get_reference_state(self, time, phase_plan=None):
        """Get reference state at a given time from the trajectory plan.

        Parameters
        ----------
        time : float
            Mission elapsed time [s].
        phase_plan : list, optional
            List of phase dictionaries. Uses internal plan if None.

        Returns
        -------
        dict
            Reference state with position, velocity, attitude targets.
        """
        phases = phase_plan or self._phase_plan

        current_phase = None
        for phase in phases:
            if phase["end_time"] is None or time <= phase["end_time"]:
                if time >= phase["start_time"]:
                    current_phase = phase
                    break

        if current_phase is None and phases:
            current_phase = phases[-1]

        if current_phase is None:
            return {"throttle": 0.0, "pitch_angle": 0.0, "phase": "unknown"}

        return {
            "throttle": current_phase["throttle"],
            "pitch_angle": current_phase["pitch_angle"],
            "phase": current_phase["name"],
            "phase_start": current_phase["start_time"],
            "phase_end": current_phase["end_time"],
        }

    def add_waypoint(self, time, position, velocity=None, attitude=None):
        """Add a waypoint to the trajectory plan.

        Parameters
        ----------
        time : float
            Time at which to reach waypoint [s].
        position : array_like
            Target position [m] (3,).
        velocity : array_like, optional
            Target velocity [m/s] (3,).
        attitude : array_like, optional
            Target attitude quaternion.
        """
        self._waypoints.append({
            "time": time,
            "position": np.asarray(position, dtype=np.float64),
            "velocity": np.asarray(velocity, dtype=np.float64) if velocity is not None else None,
            "attitude": np.asarray(attitude, dtype=np.float64) if attitude is not None else None,
        })
        self._waypoints.sort(key=lambda w: w["time"])

    def _compute_descent_throttle(self, altitude, velocity, max_decel, burn_time):
        """Compute throttle profile for powered descent.

        Uses a linear throttle ramp-down for soft landing.
        """
        n_points = 50
        times = np.linspace(0, burn_time, n_points)
        throttles = np.ones(n_points)

        # Ramp down throttle in last 20% of burn for soft touchdown
        ramp_start = int(0.8 * n_points)
        throttles[ramp_start:] = np.linspace(1.0, 0.3, n_points - ramp_start)

        return {"times": times.tolist(), "throttles": throttles.tolist()}
