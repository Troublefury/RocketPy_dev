"""Powered Explicit Guidance (PEG) algorithm.

Implements an iterative guidance algorithm based on the powered explicit
guidance used by orbital launch vehicles. This is similar to the algorithm
used by Rocket Lab's Electron for upper stage guidance to orbit.

The algorithm computes optimal thrust direction to reach a target state
(position and velocity) in minimum time with fixed thrust magnitude.
"""

import numpy as np


class PoweredExplicitGuidance:
    """Powered Explicit Guidance for orbital insertion and precision maneuvers.

    Iteratively solves for the optimal thrust steering law to reach a
    desired terminal state (position and velocity) given current state
    and vehicle parameters.

    The steering law is parameterized as:
        unit_thrust(t) = A + B * (t - t0)

    where A and B are unit vectors solved iteratively.

    Parameters
    ----------
    target_radius : float
        Target orbital radius [m] (from Earth center).
    target_velocity : float
        Target orbital velocity [m/s].
    target_flight_path_angle : float
        Target flight path angle at burnout [rad]. 0 = horizontal.
    exhaust_velocity : float
        Effective exhaust velocity ve = Isp * g0 [m/s].
    thrust : float
        Engine thrust [N].
    vehicle_mass : float
        Current vehicle mass [kg].
    mu : float
        Gravitational parameter [m^3/s^2]. Default is Earth.
    convergence_tol : float
        Convergence tolerance for iterative solution. Default is 1e-6.
    max_iterations : int
        Maximum guidance iterations per cycle. Default is 20.
    """

    def __init__(
        self,
        target_radius=6571000.0,
        target_velocity=7800.0,
        target_flight_path_angle=0.0,
        exhaust_velocity=3000.0,
        thrust=25000.0,
        vehicle_mass=1000.0,
        mu=3.986004418e14,
        convergence_tol=1e-6,
        max_iterations=20,
    ):
        self.target_radius = target_radius
        self.target_velocity = target_velocity
        self.target_fpa = target_flight_path_angle
        self.ve = exhaust_velocity
        self.thrust = thrust
        self.mass = vehicle_mass
        self.mu = mu
        self.convergence_tol = convergence_tol
        self.max_iterations = max_iterations

        # Guidance state
        self._A = np.array([0.0, 0.0, 1.0])  # Initial thrust direction
        self._B = np.array([0.0, 0.0, 0.0])  # Thrust rate
        self._t_go = 60.0  # Estimated time-to-go [s]
        self._converged = False
        self._cycle_count = 0

    @property
    def time_to_go(self):
        """Estimated time to burnout [s]."""
        return self._t_go

    @property
    def converged(self):
        """Whether guidance has converged to a solution."""
        return self._converged

    @property
    def commanded_direction(self):
        """Current commanded thrust direction (unit vector)."""
        direction = self._A.copy()
        norm = np.linalg.norm(direction)
        if norm > 1e-10:
            return direction / norm
        return np.array([0.0, 0.0, 1.0])

    def update(self, position, velocity, mass, time):
        """Run one guidance cycle to compute thrust direction.

        Parameters
        ----------
        position : array_like
            Current position in inertial frame [m] (3,).
        velocity : array_like
            Current velocity in inertial frame [m/s] (3,).
        mass : float
            Current vehicle mass [kg].
        time : float
            Current mission time [s].

        Returns
        -------
        dict
            Guidance output with thrust direction, time-to-go, and status.
        """
        position = np.asarray(position, dtype=np.float64)
        velocity = np.asarray(velocity, dtype=np.float64)
        self.mass = mass

        # Compute current orbital parameters
        r = np.linalg.norm(position)
        v = np.linalg.norm(velocity)
        r_hat = position / r
        v_radial = np.dot(velocity, r_hat)
        v_tangential = np.sqrt(max(v**2 - v_radial**2, 0.0))

        # Target conditions
        r_target = self.target_radius
        vt_target = self.target_velocity * np.cos(self.target_fpa)
        vr_target = self.target_velocity * np.sin(self.target_fpa)

        # Acceleration
        tau = self.ve * mass / self.thrust  # characteristic time

        # Iterative solution for time-to-go
        t_go = self._t_go
        for _ in range(self.max_iterations):
            if t_go <= 0:
                t_go = 1.0

            # Integrals of the thrust acceleration
            # b0 = -ve * ln(1 - t_go/tau)
            b0 = -self.ve * np.log(max(1 - t_go / tau, 0.01))
            # b1 = b0*tau - ve*t_go
            b1 = b0 * tau - self.ve * t_go
            # c0 = b0*t_go - b1
            c0 = b0 * t_go - b1
            # c1 = c0*tau - ve*t_go^2/2
            c1 = c0 * tau - 0.5 * self.ve * t_go**2

            # Required velocity changes
            delta_vr = vr_target - v_radial
            delta_vt = vt_target - v_tangential

            # Account for gravity during burn
            # Centripetal acceleration average
            mean_r = 0.5 * (r + r_target)
            gravity_loss_r = -self.mu / mean_r**2 * t_go
            centripetal_gain = v_tangential**2 / mean_r * t_go

            # Steering law coefficients
            # fr = delta_vr - gravity + centripetal
            fr = delta_vr - gravity_loss_r + centripetal_gain
            ft = delta_vt

            # Solve for A and B (linear steering law)
            if abs(b0) < 1e-10:
                break

            # f_r = A_r * b0 + B_r * b1
            # delta_r = A_r * c0 + B_r * c1
            delta_r = r_target - r - v_radial * t_go

            det = b0 * c1 - b1 * c0
            if abs(det) < 1e-10:
                break

            A_r = (c1 * fr - b1 * delta_r) / det
            B_r = (b0 * delta_r - c0 * fr) / det

            A_t = ft / b0
            B_t = 0.0  # Simplification for tangential

            # Update time-to-go estimate
            remaining_dv = np.sqrt(fr**2 + ft**2)
            new_t_go = tau * (1 - np.exp(-remaining_dv / self.ve))

            if abs(new_t_go - t_go) < self.convergence_tol:
                self._converged = True
                t_go = new_t_go
                break

            t_go = 0.5 * (t_go + new_t_go)  # Damped update

        self._t_go = max(t_go, 0.0)

        # Construct thrust direction in local frame
        # Use radial/tangential/normal decomposition
        h_vec = np.cross(position, velocity)
        h_norm = np.linalg.norm(h_vec)
        if h_norm > 1e-10:
            h_hat = h_vec / h_norm
        else:
            h_hat = np.array([0.0, 0.0, 1.0])

        t_hat = np.cross(h_hat, r_hat)

        # Build thrust direction in inertial frame
        self._A = A_r * r_hat + A_t * t_hat
        norm_A = np.linalg.norm(self._A)
        if norm_A > 1e-10:
            self._A /= norm_A

        self._B = B_r * r_hat + B_t * t_hat
        self._cycle_count += 1

        return {
            "thrust_direction": self._A.copy(),
            "thrust_rate": self._B.copy(),
            "time_to_go": self._t_go,
            "converged": self._converged,
            "cycle": self._cycle_count,
            "delta_v_remaining": remaining_dv if 'remaining_dv' in dir() else 0.0,
        }

    def get_thrust_command(self, dt=0.0):
        """Get thrust direction command at time offset from last update.

        Parameters
        ----------
        dt : float
            Time offset from last guidance update [s].

        Returns
        -------
        ndarray
            Unit thrust direction vector (3,).
        """
        direction = self._A + self._B * dt
        norm = np.linalg.norm(direction)
        if norm > 1e-10:
            return direction / norm
        return self._A.copy()

    def is_burnout(self):
        """Check if guidance predicts burnout (engine cutoff).

        Returns
        -------
        bool
            True if time-to-go is effectively zero.
        """
        return self._t_go <= 0.1
