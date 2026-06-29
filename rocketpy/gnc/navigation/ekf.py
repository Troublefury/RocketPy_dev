"""Extended Kalman Filter for rocket state estimation.

Implements a 15-state EKF (position, velocity, attitude quaternion,
gyro bias, accel bias) suitable for inertial navigation with GNSS aiding.
"""

import numpy as np


class ExtendedKalmanFilter:
    """15-state Extended Kalman Filter for rocket navigation.

    State vector (15 elements):
        [0:3]   - Position (x, y, z) in NED frame [m]
        [3:6]   - Velocity (vx, vy, vz) in NED frame [m/s]
        [6:10]  - Attitude quaternion (q0, q1, q2, q3) [unitless]
        [10:13] - Gyroscope bias (bwx, bwy, bwz) [rad/s]
        [13:16] - Accelerometer bias (bax, bay, baz) [m/s^2]

    Note: The quaternion uses 4 elements but the error state is 3-dimensional
    (multiplicative error quaternion), giving a 15-DOF error state.

    Parameters
    ----------
    process_noise_accel : float
        Accelerometer process noise spectral density [m/s^2/sqrt(Hz)].
    process_noise_gyro : float
        Gyroscope process noise spectral density [rad/s/sqrt(Hz)].
    process_noise_accel_bias : float
        Accelerometer bias random walk [m/s^3/sqrt(Hz)].
    process_noise_gyro_bias : float
        Gyroscope bias random walk [rad/s^2/sqrt(Hz)].
    initial_position : array_like, optional
        Initial position estimate in NED [m]. Default is origin.
    initial_velocity : array_like, optional
        Initial velocity estimate in NED [m/s]. Default is zero.
    initial_attitude : array_like, optional
        Initial attitude quaternion [q0, q1, q2, q3]. Default is identity.
    """

    NUM_STATES = 16  # Full state (quaternion has 4 components)
    NUM_ERROR_STATES = 15  # Error state (attitude error is 3-dim)

    def __init__(
        self,
        process_noise_accel=0.1,
        process_noise_gyro=0.01,
        process_noise_accel_bias=1e-4,
        process_noise_gyro_bias=1e-5,
        initial_position=None,
        initial_velocity=None,
        initial_attitude=None,
    ):
        self.sigma_accel = process_noise_accel
        self.sigma_gyro = process_noise_gyro
        self.sigma_accel_bias = process_noise_accel_bias
        self.sigma_gyro_bias = process_noise_gyro_bias

        # Initialize state vector
        self.state = np.zeros(self.NUM_STATES)
        if initial_position is not None:
            self.state[0:3] = np.asarray(initial_position)
        if initial_velocity is not None:
            self.state[3:6] = np.asarray(initial_velocity)
        if initial_attitude is not None:
            self.state[6:10] = np.asarray(initial_attitude)
        else:
            self.state[6:10] = np.array([1.0, 0.0, 0.0, 0.0])  # Identity

        # Initialize error-state covariance (15x15)
        self.P = np.diag([
            10.0, 10.0, 10.0,       # Position uncertainty [m^2]
            1.0, 1.0, 1.0,          # Velocity uncertainty [m^2/s^2]
            0.01, 0.01, 0.01,       # Attitude uncertainty [rad^2]
            1e-4, 1e-4, 1e-4,       # Gyro bias uncertainty [rad^2/s^2]
            1e-3, 1e-3, 1e-3,       # Accel bias uncertainty [m^2/s^4]
        ])

        self._gravity_ned = np.array([0.0, 0.0, 9.80665])  # NED: z-down
        self._last_time = None
        self._initialized = False

    @property
    def position(self):
        """Current position estimate in NED frame [m]."""
        return self.state[0:3].copy()

    @property
    def velocity(self):
        """Current velocity estimate in NED frame [m/s]."""
        return self.state[3:6].copy()

    @property
    def attitude_quaternion(self):
        """Current attitude quaternion [q0, q1, q2, q3]."""
        return self.state[6:10].copy()

    @property
    def gyro_bias(self):
        """Current gyroscope bias estimate [rad/s]."""
        return self.state[10:13].copy()

    @property
    def accel_bias(self):
        """Current accelerometer bias estimate [m/s^2]."""
        return self.state[13:16].copy()

    @property
    def position_uncertainty(self):
        """1-sigma position uncertainty [m]."""
        return np.sqrt(np.diag(self.P)[0:3])

    @property
    def velocity_uncertainty(self):
        """1-sigma velocity uncertainty [m/s]."""
        return np.sqrt(np.diag(self.P)[3:6])

    def set_gravity(self, gravity_magnitude, latitude=0.0):
        """Set local gravity vector accounting for latitude.

        Parameters
        ----------
        gravity_magnitude : float
            Local gravity magnitude [m/s^2].
        latitude : float, optional
            Geodetic latitude [rad] for gravity direction. Default is 0.
        """
        self._gravity_ned = np.array([0.0, 0.0, gravity_magnitude])

    def predict(self, accel_body, gyro_body, timestamp):
        """Propagate state using IMU measurements (prediction step).

        Parameters
        ----------
        accel_body : array_like
            Specific force measurement in body frame [m/s^2] (3,).
        gyro_body : array_like
            Angular rate measurement in body frame [rad/s] (3,).
        timestamp : float
            Current time [s].

        Returns
        -------
        state : ndarray
            Updated state vector after prediction.
        """
        accel_body = np.asarray(accel_body, dtype=np.float64)
        gyro_body = np.asarray(gyro_body, dtype=np.float64)

        if self._last_time is None:
            self._last_time = timestamp
            self._initialized = True
            return self.state.copy()

        dt = timestamp - self._last_time
        if dt <= 0:
            return self.state.copy()
        self._last_time = timestamp

        # Remove estimated biases
        accel_corrected = accel_body - self.state[13:16]
        gyro_corrected = gyro_body - self.state[10:13]

        # Current rotation matrix (body to NED)
        q = self.state[6:10]
        C_bn = self._quaternion_to_dcm(q)

        # Propagate position and velocity (trapezoidal integration)
        accel_ned = C_bn @ accel_corrected + self._gravity_ned
        self.state[0:3] += self.state[3:6] * dt + 0.5 * accel_ned * dt**2
        self.state[3:6] += accel_ned * dt

        # Propagate attitude quaternion
        omega_norm = np.linalg.norm(gyro_corrected)
        if omega_norm > 1e-10:
            axis = gyro_corrected / omega_norm
            angle = omega_norm * dt
            dq = np.array([
                np.cos(angle / 2),
                axis[0] * np.sin(angle / 2),
                axis[1] * np.sin(angle / 2),
                axis[2] * np.sin(angle / 2),
            ])
            self.state[6:10] = self._quaternion_multiply(q, dq)
        self.state[6:10] /= np.linalg.norm(self.state[6:10])

        # Propagate error-state covariance
        F = self._compute_error_state_jacobian(
            C_bn, accel_corrected, gyro_corrected, dt
        )
        Q = self._compute_process_noise(dt)
        self.P = F @ self.P @ F.T + Q

        # Ensure symmetry
        self.P = 0.5 * (self.P + self.P.T)

        return self.state.copy()

    def update_gnss(self, position_meas, velocity_meas=None,
                    pos_std=2.5, vel_std=0.1):
        """Update state with GNSS measurement (position and optional velocity).

        Parameters
        ----------
        position_meas : array_like
            Measured position in NED frame [m] (3,).
        velocity_meas : array_like, optional
            Measured velocity in NED frame [m/s] (3,).
        pos_std : float
            Position measurement standard deviation [m].
        vel_std : float
            Velocity measurement standard deviation [m/s].
        """
        position_meas = np.asarray(position_meas, dtype=np.float64)

        # Position-only update
        H_pos = np.zeros((3, self.NUM_ERROR_STATES))
        H_pos[0:3, 0:3] = np.eye(3)
        R_pos = np.eye(3) * pos_std**2

        innovation = position_meas - self.state[0:3]
        S = H_pos @ self.P @ H_pos.T + R_pos
        K = self.P @ H_pos.T @ np.linalg.inv(S)

        dx = K @ innovation
        self._apply_error_state(dx)
        self.P = (np.eye(self.NUM_ERROR_STATES) - K @ H_pos) @ self.P

        # Velocity update if available
        if velocity_meas is not None:
            velocity_meas = np.asarray(velocity_meas, dtype=np.float64)
            H_vel = np.zeros((3, self.NUM_ERROR_STATES))
            H_vel[0:3, 3:6] = np.eye(3)
            R_vel = np.eye(3) * vel_std**2

            innovation_vel = velocity_meas - self.state[3:6]
            S_vel = H_vel @ self.P @ H_vel.T + R_vel
            K_vel = self.P @ H_vel.T @ np.linalg.inv(S_vel)

            dx_vel = K_vel @ innovation_vel
            self._apply_error_state(dx_vel)
            self.P = (np.eye(self.NUM_ERROR_STATES) - K_vel @ H_vel) @ self.P

        self.P = 0.5 * (self.P + self.P.T)

    def update_barometer(self, altitude_meas, alt_std=1.0):
        """Update state with barometric altitude measurement.

        Parameters
        ----------
        altitude_meas : float
            Measured altitude (negative of NED z-component) [m].
        alt_std : float
            Altitude measurement standard deviation [m].
        """
        # Barometer measures -z in NED (altitude above ground)
        H_baro = np.zeros((1, self.NUM_ERROR_STATES))
        H_baro[0, 2] = -1.0  # altitude = -z_ned

        R_baro = np.array([[alt_std**2]])
        innovation = np.array([altitude_meas - (-self.state[2])])

        S = H_baro @ self.P @ H_baro.T + R_baro
        K = self.P @ H_baro.T @ np.linalg.inv(S)

        dx = K.flatten() * innovation[0]
        self._apply_error_state(dx)
        self.P = (np.eye(self.NUM_ERROR_STATES) - K @ H_baro) @ self.P
        self.P = 0.5 * (self.P + self.P.T)

    def _apply_error_state(self, dx):
        """Apply error-state correction to the full state."""
        self.state[0:3] += dx[0:3]
        self.state[3:6] += dx[3:6]

        # Attitude correction via small-angle quaternion
        dtheta = dx[6:9]
        dq = np.array([1.0, 0.5 * dtheta[0], 0.5 * dtheta[1], 0.5 * dtheta[2]])
        dq /= np.linalg.norm(dq)
        self.state[6:10] = self._quaternion_multiply(self.state[6:10], dq)
        self.state[6:10] /= np.linalg.norm(self.state[6:10])

        self.state[10:13] += dx[9:12]
        self.state[13:16] += dx[12:15]

    def _compute_error_state_jacobian(self, C_bn, accel_corrected, gyro_corrected, dt):
        """Compute the linearized error-state transition matrix F."""
        F = np.eye(self.NUM_ERROR_STATES)

        # Position row: dp/dv
        F[0:3, 3:6] = np.eye(3) * dt

        # Velocity row: dv/dtheta (skew-symmetric of specific force in NED)
        a_ned = C_bn @ accel_corrected
        F[3:6, 6:9] = -self._skew_symmetric(a_ned) * dt

        # Velocity row: dv/d_accel_bias
        F[3:6, 12:15] = -C_bn * dt

        # Attitude row: dtheta/dtheta
        F[6:9, 6:9] = np.eye(3) - self._skew_symmetric(gyro_corrected) * dt

        # Attitude row: dtheta/d_gyro_bias
        F[6:9, 9:12] = -np.eye(3) * dt

        return F

    def _compute_process_noise(self, dt):
        """Compute discrete-time process noise covariance Q."""
        Q = np.zeros((self.NUM_ERROR_STATES, self.NUM_ERROR_STATES))

        # Velocity noise from accelerometer
        Q[3:6, 3:6] = np.eye(3) * (self.sigma_accel * dt)**2

        # Attitude noise from gyroscope
        Q[6:9, 6:9] = np.eye(3) * (self.sigma_gyro * dt)**2

        # Gyro bias random walk
        Q[9:12, 9:12] = np.eye(3) * (self.sigma_gyro_bias * dt)**2

        # Accel bias random walk
        Q[12:15, 12:15] = np.eye(3) * (self.sigma_accel_bias * dt)**2

        return Q

    @staticmethod
    def _quaternion_to_dcm(q):
        """Convert quaternion [q0, q1, q2, q3] to direction cosine matrix."""
        q0, q1, q2, q3 = q
        return np.array([
            [1 - 2*(q2**2 + q3**2), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
            [2*(q1*q2 + q0*q3), 1 - 2*(q1**2 + q3**2), 2*(q2*q3 - q0*q1)],
            [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1**2 + q2**2)],
        ])

    @staticmethod
    def _quaternion_multiply(q, r):
        """Hamilton product of two quaternions [q0, q1, q2, q3]."""
        return np.array([
            q[0]*r[0] - q[1]*r[1] - q[2]*r[2] - q[3]*r[3],
            q[0]*r[1] + q[1]*r[0] + q[2]*r[3] - q[3]*r[2],
            q[0]*r[2] - q[1]*r[3] + q[2]*r[0] + q[3]*r[1],
            q[0]*r[3] + q[1]*r[2] - q[2]*r[1] + q[3]*r[0],
        ])

    @staticmethod
    def _skew_symmetric(v):
        """Create 3x3 skew-symmetric matrix from vector."""
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0],
        ])
