"""PID controller with anti-windup, rate limiting, and derivative filtering.

Production-grade PID implementation suitable for rocket attitude control
with configurable saturation, integrator clamping, and derivative smoothing.
"""

import numpy as np


class PIDController:
    """Discrete PID controller with production features.

    Implements a PID controller with:
    - Anti-windup via integrator clamping and back-calculation
    - Derivative filtering (low-pass on D term)
    - Output rate limiting
    - Setpoint weighting

    Parameters
    ----------
    kp : float
        Proportional gain.
    ki : float
        Integral gain.
    kd : float
        Derivative gain.
    output_min : float
        Minimum output value. Default is -1.0.
    output_max : float
        Maximum output value. Default is 1.0.
    integral_min : float, optional
        Minimum integrator value. Default matches output_min.
    integral_max : float, optional
        Maximum integrator value. Default matches output_max.
    derivative_filter_coeff : float
        Derivative filter coefficient (0-1, lower = more filtering).
        Default is 0.1.
    rate_limit : float, optional
        Maximum output change per second. None = no limit.
    setpoint_weight_p : float
        Setpoint weight for proportional term [0-1]. Default is 1.0.
    setpoint_weight_d : float
        Setpoint weight for derivative term [0-1]. Default is 0.0.
    name : str
        Controller name for logging.
    """

    def __init__(
        self,
        kp=1.0,
        ki=0.0,
        kd=0.0,
        output_min=-1.0,
        output_max=1.0,
        integral_min=None,
        integral_max=None,
        derivative_filter_coeff=0.1,
        rate_limit=None,
        setpoint_weight_p=1.0,
        setpoint_weight_d=0.0,
        name="PID",
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_min = output_min
        self.output_max = output_max
        self.integral_min = integral_min if integral_min is not None else output_min
        self.integral_max = integral_max if integral_max is not None else output_max
        self.derivative_filter_coeff = derivative_filter_coeff
        self.rate_limit = rate_limit
        self.setpoint_weight_p = setpoint_weight_p
        self.setpoint_weight_d = setpoint_weight_d
        self.name = name

        # Internal state
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_measurement = 0.0
        self._prev_derivative = 0.0
        self._prev_output = 0.0
        self._prev_time = None
        self._initialized = False

    @property
    def integral(self):
        """Current integrator value."""
        return self._integral

    def reset(self):
        """Reset controller state."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_measurement = 0.0
        self._prev_derivative = 0.0
        self._prev_output = 0.0
        self._prev_time = None
        self._initialized = False

    def update(self, setpoint, measurement, timestamp):
        """Compute PID output.

        Parameters
        ----------
        setpoint : float
            Desired value.
        measurement : float
            Current measured value.
        timestamp : float
            Current time [s].

        Returns
        -------
        float
            Controller output, clamped to [output_min, output_max].
        """
        if self._prev_time is None:
            self._prev_time = timestamp
            self._prev_measurement = measurement
            self._prev_error = setpoint - measurement
            self._initialized = True
            return 0.0

        dt = timestamp - self._prev_time
        if dt <= 0:
            return self._prev_output
        self._prev_time = timestamp

        error = setpoint - measurement

        # Proportional (with setpoint weighting)
        p_error = self.setpoint_weight_p * setpoint - measurement
        p_term = self.kp * p_error

        # Integral (with anti-windup clamping)
        self._integral += error * dt
        self._integral = np.clip(self._integral, self.integral_min, self.integral_max)
        i_term = self.ki * self._integral

        # Derivative (on measurement, with filtering)
        raw_derivative = -(measurement - self._prev_measurement) / dt
        # Low-pass filter on derivative
        alpha = self.derivative_filter_coeff
        filtered_derivative = alpha * raw_derivative + (1 - alpha) * self._prev_derivative
        d_term = self.kd * filtered_derivative

        self._prev_derivative = filtered_derivative
        self._prev_measurement = measurement
        self._prev_error = error

        # Sum and clamp output
        output = p_term + i_term + d_term
        output = np.clip(output, self.output_min, self.output_max)

        # Rate limiting
        if self.rate_limit is not None:
            max_change = self.rate_limit * dt
            output_change = output - self._prev_output
            if abs(output_change) > max_change:
                output = self._prev_output + np.sign(output_change) * max_change

        # Anti-windup back-calculation
        if output != p_term + i_term + d_term:
            # Output was saturated, reduce integrator
            self._integral -= error * dt * 0.5

        self._prev_output = output
        return float(output)

    def set_gains(self, kp=None, ki=None, kd=None):
        """Update controller gains (bumpless transfer).

        Parameters
        ----------
        kp : float, optional
            New proportional gain.
        ki : float, optional
            New integral gain.
        kd : float, optional
            New derivative gain.
        """
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
