"""Reaction Control System (RCS) for attitude control.

Implements a cold-gas or monopropellant thruster-based RCS for
fine attitude control and roll control during coast phases.
"""

import numpy as np

from rocketpy.gnc.control.pid import PIDController


class ReactionControlSystem:
    """Reaction Control System using discrete thrusters.

    Provides 3-axis attitude control using on-off thrusters arranged
    around the vehicle. Used for roll control during powered flight
    and full attitude control during coast.

    Parameters
    ----------
    thruster_force : float
        Individual thruster force [N]. Default is 50.
    moment_arm : float
        Thruster moment arm from CG [m]. Default is 0.5.
    num_thruster_pairs : int
        Number of opposing thruster pairs per axis. Default is 2.
    min_pulse_width : float
        Minimum thruster firing duration [s]. Default is 0.02.
    deadband : float
        Attitude error deadband [rad]. Default is 0.005 (~0.3 deg).
    rate_deadband : float
        Angular rate deadband [rad/s]. Default is 0.01.
    fuel_mass : float
        Available RCS propellant mass [kg]. Default is 5.0.
    isp : float
        RCS specific impulse [s]. Default is 60 (cold gas).
    """

    def __init__(
        self,
        thruster_force=50.0,
        moment_arm=0.5,
        num_thruster_pairs=2,
        min_pulse_width=0.02,
        deadband=0.005,
        rate_deadband=0.01,
        fuel_mass=5.0,
        isp=60.0,
    ):
        self.thruster_force = thruster_force
        self.moment_arm = moment_arm
        self.num_thruster_pairs = num_thruster_pairs
        self.min_pulse_width = min_pulse_width
        self.deadband = deadband
        self.rate_deadband = rate_deadband
        self.fuel_mass = fuel_mass
        self.isp = isp

        # Derived
        self.max_torque = thruster_force * moment_arm * num_thruster_pairs
        self._fuel_remaining = fuel_mass
        self._enabled = False
        self._firing_state = np.zeros(3)  # [roll, pitch, yaw] firing commands
        self._last_time = None
        self._total_impulse = 0.0

        # Phase-plane controller parameters
        self._rate_limit = 0.1  # Max angular rate command [rad/s]

    @property
    def fuel_remaining(self):
        """Remaining RCS propellant [kg]."""
        return self._fuel_remaining

    @property
    def fuel_fraction(self):
        """Fraction of RCS fuel remaining [0-1]."""
        return self._fuel_remaining / self.fuel_mass if self.fuel_mass > 0 else 0.0

    @property
    def enabled(self):
        """Whether RCS is enabled."""
        return self._enabled

    def enable(self):
        """Enable RCS."""
        self._enabled = True

    def disable(self):
        """Disable RCS."""
        self._enabled = False
        self._firing_state = np.zeros(3)

    def update(self, attitude_error, angular_rates, timestamp):
        """Compute RCS thruster commands using phase-plane logic.

        Uses a bang-bang controller with deadband (phase-plane switching)
        for each axis independently.

        Parameters
        ----------
        attitude_error : array_like
            Attitude error [roll, pitch, yaw] in radians.
        angular_rates : array_like
            Body angular rates [p, q, r] in rad/s.
        timestamp : float
            Current time [s].

        Returns
        -------
        dict
            Thruster commands and resulting torque.
        """
        if not self._enabled or self._fuel_remaining <= 0:
            return {
                "firing_state": np.zeros(3),
                "torque": np.zeros(3),
                "fuel_remaining": self._fuel_remaining,
                "enabled": False,
            }

        attitude_error = np.asarray(attitude_error, dtype=np.float64)
        angular_rates = np.asarray(angular_rates, dtype=np.float64)

        # Compute dt for fuel accounting
        dt = 0.0
        if self._last_time is not None:
            dt = timestamp - self._last_time
        self._last_time = timestamp

        commands = np.zeros(3)

        for axis in range(3):
            commands[axis] = self._phase_plane_logic(
                attitude_error[axis], angular_rates[axis]
            )

        self._firing_state = commands

        # Compute torque
        torque = commands * self.max_torque

        # Fuel consumption
        if dt > 0:
            num_firing = np.sum(np.abs(commands))
            if num_firing > 0:
                mass_flow = self.thruster_force / (self.isp * 9.80665)
                fuel_used = mass_flow * num_firing * dt
                self._fuel_remaining = max(0, self._fuel_remaining - fuel_used)
                self._total_impulse += self.thruster_force * num_firing * dt

        return {
            "firing_state": commands.copy(),
            "torque": torque,
            "fuel_remaining": self._fuel_remaining,
            "enabled": True,
        }

    def _phase_plane_logic(self, error, rate):
        """Phase-plane switching logic for one axis.

        Uses a parabolic switching curve: fires thruster if the state
        is outside the target limit cycle.

        Parameters
        ----------
        error : float
            Attitude error [rad].
        rate : float
            Angular rate [rad/s].

        Returns
        -------
        float
            Thruster command: -1, 0, or +1.
        """
        # Inside deadband - no action
        if abs(error) < self.deadband and abs(rate) < self.rate_deadband:
            return 0.0

        # Angular acceleration from thrusters
        # (assuming unit moment of inertia - will be scaled externally)
        alpha = self.max_torque  # Simplified

        # Switching curve: rate^2 / (2 * alpha) = |error|
        # If above switching curve and moving away, fire opposite
        switching_distance = rate**2 / (2 * alpha) if alpha > 0 else 0

        if error > self.deadband:
            if rate > self.rate_deadband:
                # Moving away from target, fire to reduce error
                return -1.0
            elif rate < -self.rate_deadband and switching_distance > abs(error):
                # Moving toward target but too fast, brake
                return 1.0
            else:
                return -1.0
        elif error < -self.deadband:
            if rate < -self.rate_deadband:
                return 1.0
            elif rate > self.rate_deadband and switching_distance > abs(error):
                return -1.0
            else:
                return 1.0

        # Rate limiting without position error
        if rate > self._rate_limit:
            return -1.0
        elif rate < -self._rate_limit:
            return 1.0

        return 0.0

    def get_status(self):
        """Get RCS system status.

        Returns
        -------
        dict
            System status including fuel, health, and activity.
        """
        return {
            "enabled": self._enabled,
            "fuel_remaining_kg": self._fuel_remaining,
            "fuel_fraction": self.fuel_fraction,
            "total_impulse_Ns": self._total_impulse,
            "firing_state": self._firing_state.copy(),
            "healthy": self._fuel_remaining > 0,
        }
