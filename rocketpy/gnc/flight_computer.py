"""Integrated Flight Computer combining all GNC subsystems.

Provides a single interface for the complete GNC stack, coordinating
navigation, guidance, and control into a unified flight computer
that can be plugged into RocketPy's simulation loop.
"""

import numpy as np

from rocketpy.gnc.control import AttitudeController
from rocketpy.gnc.guidance import GuidanceComputer
from rocketpy.gnc.navigation import NavigationComputer
from rocketpy.gnc.telemetry import FlightRecorder, TelemetryStream


class FlightComputer:
    """Integrated GNC flight computer for RocketPy simulations.

    Combines navigation, guidance, and control subsystems into a
    single flight computer that can be used as a RocketPy controller
    function or standalone.

    Parameters
    ----------
    config : dict, optional
        Configuration dictionary with sections:
        - navigation: NavigationComputer config
        - guidance: GuidanceComputer config
        - control: AttitudeController config
        - telemetry: FlightRecorder config
    mission_name : str
        Mission identifier. Default is "mission".
    enable_telemetry : bool
        Whether to record telemetry. Default is True.

    Examples
    --------
    >>> from rocketpy.gnc import FlightComputer
    >>> fc = FlightComputer(config={
    ...     "guidance": {"target_altitude": 100000.0, "thrust": 25000.0},
    ...     "control": {"max_gimbal_angle": 5.0},
    ... })
    >>> fc.initialize()
    >>> fc.arm()
    """

    def __init__(self, config=None, mission_name="mission", enable_telemetry=True):
        config = config or {}

        # Initialize subsystems
        self.navigation = NavigationComputer(config.get("navigation", {}))
        self.guidance = GuidanceComputer(config.get("guidance", {}))

        ctrl_config = config.get("control", {})
        tvc_config = {
            "max_gimbal_angle": ctrl_config.get("max_gimbal_angle", 5.0),
            "gimbal_rate_limit": ctrl_config.get("gimbal_rate_limit", 20.0),
            "moment_arm": ctrl_config.get("moment_arm", 2.0),
        }
        rcs_config = {
            "thruster_force": ctrl_config.get("rcs_thruster_force", 50.0),
            "fuel_mass": ctrl_config.get("rcs_fuel_mass", 5.0),
        }
        self.control = AttitudeController(
            tvc_config=tvc_config,
            rcs_config=rcs_config,
            mode=ctrl_config.get("mode", "combined"),
        )

        # Telemetry
        self.enable_telemetry = enable_telemetry
        if enable_telemetry:
            tel_config = config.get("telemetry", {})
            self.recorder = FlightRecorder(
                recording_rate=tel_config.get("recording_rate", 100.0),
                mission_name=mission_name,
            )
            self.telemetry = TelemetryStream(
                stream_rate=tel_config.get("stream_rate", 10.0),
                mission_name=mission_name,
            )
        else:
            self.recorder = None
            self.telemetry = None

        # State
        self._armed = False
        self._running = False
        self._mission_time = 0.0
        self._vehicle_mass = config.get("guidance", {}).get("vehicle_mass", 1000.0)

    @property
    def armed(self):
        """Whether the flight computer is armed."""
        return self._armed

    @property
    def running(self):
        """Whether the flight computer is actively running."""
        return self._running

    @property
    def mission_time(self):
        """Current mission elapsed time [s]."""
        return self._mission_time

    def initialize(self, position=None, velocity=None, attitude=None):
        """Initialize all subsystems with known state.

        Parameters
        ----------
        position : array_like, optional
            Initial position in NED [m].
        velocity : array_like, optional
            Initial velocity in NED [m/s].
        attitude : array_like, optional
            Initial attitude quaternion.
        """
        self.navigation.initialize(position, velocity, attitude)
        if self.recorder:
            self.recorder.start(metadata={"mission_time_start": 0.0})
        if self.telemetry:
            self.telemetry.start()

    def arm(self):
        """Arm the flight computer for launch."""
        self._armed = True
        self.guidance.arm()
        self.control.set_mode("combined")
        if self.recorder:
            self.recorder.log_event("ARM", "Flight computer armed")

    def launch(self):
        """Command liftoff."""
        if not self._armed:
            return False
        self._running = True
        success = self.guidance.initiate_launch()
        if self.recorder:
            self.recorder.log_event("LIFTOFF", "Launch initiated")
        return success

    def abort(self, reason=""):
        """Command mission abort."""
        self.guidance.abort(reason)
        self.control.set_mode("off")
        self._running = False
        if self.recorder:
            self.recorder.log_event("ABORT", f"Mission abort: {reason}")

    def update(self, time, state, sensors=None):
        """Run one complete GNC cycle.

        This is the main entry point, designed to be called from
        RocketPy's controller mechanism or a standalone loop.

        Parameters
        ----------
        time : float
            Current simulation time [s].
        state : array_like
            Vehicle state [x, y, z, vx, vy, vz, e0, e1, e2, e3, wx, wy, wz].
        sensors : dict, optional
            Sensor readings {accel, gyro, gnss_position, baro_altitude}.

        Returns
        -------
        dict
            Flight computer outputs including thrust commands and telemetry.
        """
        self._mission_time = time

        # --- Navigation ---
        if sensors:
            accel = sensors.get("accel", np.zeros(3))
            gyro = sensors.get("gyro", np.zeros(3))
            nav_solution = self.navigation.process_imu(accel, gyro, time)

            if "gnss_position" in sensors:
                self.navigation.process_gnss(
                    sensors["gnss_position"],
                    sensors.get("gnss_velocity"),
                    time,
                )

            if "baro_altitude" in sensors:
                self.navigation.process_barometer(sensors["baro_altitude"], time)
        else:
            # Use state vector directly if no sensor simulation
            nav_solution = {
                "position_ned": np.array(state[0:3]),
                "velocity_ned": np.array(state[3:6]),
                "attitude_quaternion": np.array(state[6:10]),
                "healthy": True,
            }

        # --- Guidance ---
        guidance_cmd = self.guidance.update(nav_solution, self._vehicle_mass, time)

        # --- Control ---
        attitude = nav_solution.get("attitude_quaternion", np.array([1, 0, 0, 0]))
        angular_rates = np.array(state[10:13]) if len(state) >= 13 else np.zeros(3)
        thrust_active = guidance_cmd.get("throttle", 0) > 0

        # Convert guidance thrust direction to attitude command
        thrust_dir = guidance_cmd.get("thrust_direction", np.array([0, 0, 1]))
        target_attitude = self._direction_to_quaternion(thrust_dir)
        self.control.set_attitude_command(target_attitude)

        ctrl_output = self.control.update(
            attitude, angular_rates, time, thrust_active=thrust_active
        )

        # --- Telemetry ---
        if self.enable_telemetry and self.recorder:
            altitude = -nav_solution.get("position_ned", np.zeros(3))[2]
            speed = float(np.linalg.norm(
                nav_solution.get("velocity_ned", np.zeros(3))
            ))
            self.recorder.record(time, {
                "altitude": altitude,
                "speed": speed,
                "mass": self._vehicle_mass,
                "throttle": guidance_cmd.get("throttle", 0),
                "phase": guidance_cmd.get("phase", "unknown"),
            })

        if self.enable_telemetry and self.telemetry:
            self.telemetry.publish(
                time, nav_solution, guidance_cmd, ctrl_output,
                {"mass_kg": self._vehicle_mass},
            )

        # Build output
        actual_thrust_dir = self.control.get_thrust_direction(
            guidance_cmd.get("thrust_direction", np.array([0, 0, 1]))
        )

        return {
            "thrust_direction": actual_thrust_dir,
            "throttle": guidance_cmd.get("throttle", 0.0),
            "gimbal_angles": self.control.tvc.gimbal_angles if hasattr(self.control, 'tvc') else [0, 0],
            "phase": guidance_cmd.get("phase", "unknown"),
            "control_torque": ctrl_output.get("torque", np.zeros(3)),
            "nav_healthy": nav_solution.get("healthy", True),
        }

    def set_mass(self, mass):
        """Update current vehicle mass.

        Parameters
        ----------
        mass : float
            Current vehicle mass [kg].
        """
        self._vehicle_mass = mass

    def shutdown(self):
        """Shutdown flight computer and finalize telemetry."""
        self._running = False
        if self.recorder:
            self.recorder.stop()
        if self.telemetry:
            self.telemetry.stop()

    def get_controller_function(self):
        """Get a RocketPy-compatible controller function.

        Returns a function that matches RocketPy's controller signature
        for use with `rocket.add_controller()`.

        Returns
        -------
        callable
            Controller function compatible with RocketPy's _Controller.
        """
        flight_computer = self

        def gnc_controller(time, sampling_rate, state, state_history,
                           observed_variables, interactive_objects, sensors,
                           environment):
            """RocketPy-compatible GNC controller function."""
            # Extract sensor data if available
            sensor_data = {}
            if sensors:
                for sensor in sensors:
                    if hasattr(sensor, 'measurement') and sensor.measurement:
                        name = getattr(sensor, 'name', '').lower()
                        if 'accel' in name:
                            sensor_data['accel'] = np.array(sensor.measurement)
                        elif 'gyro' in name:
                            sensor_data['gyro'] = np.array(sensor.measurement)
                        elif 'gnss' in name or 'gps' in name:
                            sensor_data['gnss_position'] = np.array(
                                sensor.measurement[:3]
                            )
                        elif 'baro' in name:
                            sensor_data['baro_altitude'] = sensor.measurement

            result = flight_computer.update(time, state, sensor_data or None)

            # Modify interactive objects (e.g., air brakes)
            for obj in interactive_objects:
                if hasattr(obj, 'deployment_level'):
                    # Could control air brakes based on guidance
                    pass

            return [
                result["throttle"],
                result["thrust_direction"].tolist(),
                result["phase"],
            ]

        return gnc_controller

    def get_summary(self):
        """Get flight computer summary after mission.

        Returns
        -------
        dict
            Mission summary with key metrics and system health.
        """
        summary = {
            "mission_time_s": self._mission_time,
            "navigation_state": self.navigation.state,
            "guidance_phase": self.guidance.phase,
            "control_mode": self.control.mode,
            "rcs_fuel_remaining_kg": self.control.rcs.fuel_remaining,
        }

        if self.recorder:
            summary["telemetry"] = self.recorder.get_summary()

        return summary

    @staticmethod
    def _direction_to_quaternion(direction):
        """Convert a thrust direction vector to a target attitude quaternion.

        Assumes the rocket body z-axis should align with the thrust direction.
        """
        direction = np.asarray(direction, dtype=np.float64)
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            return np.array([1.0, 0.0, 0.0, 0.0])

        direction = direction / norm

        # Default body axis (z-up)
        body_z = np.array([0.0, 0.0, 1.0])

        # Rotation from body_z to target direction
        axis = np.cross(body_z, direction)
        axis_norm = np.linalg.norm(axis)

        if axis_norm < 1e-10:
            if np.dot(body_z, direction) > 0:
                return np.array([1.0, 0.0, 0.0, 0.0])
            else:
                return np.array([0.0, 1.0, 0.0, 0.0])

        axis /= axis_norm
        angle = np.arccos(np.clip(np.dot(body_z, direction), -1.0, 1.0))

        return np.array([
            np.cos(angle / 2),
            axis[0] * np.sin(angle / 2),
            axis[1] * np.sin(angle / 2),
            axis[2] * np.sin(angle / 2),
        ])
