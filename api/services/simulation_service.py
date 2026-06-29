"""Simulation execution service.

Orchestrates RocketPy simulations with GNC integration,
providing real-time progress updates and telemetry capture.
"""

import logging
import time

import numpy as np

from api.models.schemas import SimulationCreate

logger = logging.getLogger(__name__)


def run_simulation(config: SimulationCreate) -> dict:
    """Execute a trajectory simulation with GNC.

    Parameters
    ----------
    config : SimulationCreate
        Simulation configuration.

    Returns
    -------
    dict
        Simulation results summary.
    """
    start_time = time.time()

    try:
        # Import RocketPy components
        from rocketpy.gnc import (
            FlightRecorder,
            GuidanceComputer,
            NavigationComputer,
            TelemetryStream,
        )
        from rocketpy.gnc.control import AttitudeController

        # Initialize GNC subsystems
        nav_computer = NavigationComputer(config={
            "imu_rate": 400.0,
            "gnss_rate": 10.0,
            "process_noise_accel": 0.1,
            "process_noise_gyro": 0.01,
        })

        guidance_computer = GuidanceComputer(config={
            "target_altitude": 100000.0,
            "thrust": 25000.0,
            "vehicle_mass": 500.0,
            "exhaust_velocity": 2500.0,
        })

        attitude_ctrl = AttitudeController(
            tvc_config={"max_gimbal_angle": 5.0, "moment_arm": 2.0},
            rcs_config={"thruster_force": 50.0, "fuel_mass": 5.0},
        )

        flight_recorder = FlightRecorder(
            recording_rate=100.0,
            mission_name=config.mission_id,
        )

        telemetry = TelemetryStream(stream_rate=10.0, mission_name=config.mission_id)

        # Initialize systems
        nav_computer.initialize(
            position=np.array([0.0, 0.0, 0.0]),
            velocity=np.array([0.0, 0.0, 0.0]),
        )
        guidance_computer.arm()
        attitude_ctrl.set_mode("combined")
        flight_recorder.start()
        telemetry.start()

        # Plan mission
        guidance_computer.plan_mission(
            pitch_kick_angle=2.0,
            pitch_kick_time=10.0,
            thrust_to_weight=1.5,
        )

        # Run simplified GNC loop simulation
        dt = config.time_step
        max_time = min(config.max_time, 300.0)  # Cap at 5 min for API
        t = 0.0
        mass = 500.0
        fuel_mass = 200.0
        thrust = 25000.0
        isp = 250.0
        ve = isp * 9.80665

        # State: position and velocity in NED
        position = np.zeros(3)
        velocity = np.zeros(3)
        max_altitude = 0.0
        max_speed = 0.0
        max_acceleration = 0.0

        guidance_computer.initiate_launch()

        while t < max_time:
            # Simulated IMU data (simplified dynamics)
            if fuel_mass > 0 and guidance_computer.throttle > 0:
                accel_magnitude = thrust * guidance_computer.throttle / mass
                # Gravity turn: acceleration along thrust direction
                thrust_dir = guidance_computer.thrust_direction
                accel = thrust_dir * accel_magnitude
                accel[2] += 9.80665  # Gravity in NED (down)

                # Mass depletion
                mdot = thrust * guidance_computer.throttle / ve
                fuel_used = mdot * dt
                fuel_mass = max(0, fuel_mass - fuel_used)
                mass -= fuel_used
            else:
                accel = np.array([0.0, 0.0, 9.80665])  # Only gravity

            # Integrate motion (Euler for simplified sim)
            velocity += accel * dt
            # In NED: -z is up, so negate for upward motion
            velocity[2] -= 9.80665 * dt  # Gravity correction
            position += velocity * dt

            altitude = -position[2]
            speed = np.linalg.norm(velocity)
            accel_mag = np.linalg.norm(accel)

            max_altitude = max(max_altitude, altitude)
            max_speed = max(max_speed, speed)
            max_acceleration = max(max_acceleration, accel_mag)

            # Simulated sensor data for navigation
            gyro = np.array([0.001, 0.001, 0.0])  # Small rates
            accel_body = accel + np.random.normal(0, 0.01, 3)  # With noise

            # Navigation update
            nav_solution = nav_computer.process_imu(accel_body, gyro, t)

            # Guidance update
            if nav_solution:
                guidance_cmd = guidance_computer.update(nav_solution, mass, t)
            else:
                guidance_cmd = {"thrust_direction": np.array([0, 0, 1]),
                                "throttle": 0, "phase": "INIT", "pitch_command": 90}

            # Control update
            attitude = np.array([1.0, 0.0, 0.0, 0.0])
            angular_rates = np.zeros(3)
            ctrl_output = attitude_ctrl.update(
                attitude, angular_rates, t, thrust_active=(fuel_mass > 0)
            )

            # Record telemetry
            flight_recorder.record(t, {
                "altitude": altitude,
                "speed": speed,
                "acceleration": accel_mag,
                "mass": mass,
                "fuel_mass": fuel_mass,
                "throttle": guidance_computer.throttle,
                "phase": guidance_computer.phase,
            })

            # Telemetry stream
            telemetry.publish(t, nav_solution or {}, guidance_cmd, ctrl_output, {
                "mass_kg": mass,
                "fuel_kg": fuel_mass,
            })

            t += dt

            # Termination conditions
            if altitude < -10 and t > 5.0:
                break  # Crashed
            if altitude < 0 and velocity[2] > 0 and t > 30.0:
                break  # Landed

        flight_recorder.stop()
        telemetry.stop()

        execution_time = time.time() - start_time

        return {
            "status": "completed",
            "execution_time_s": execution_time,
            "max_altitude_m": max_altitude,
            "max_speed_ms": max_speed,
            "max_acceleration_ms2": max_acceleration,
            "max_acceleration_g": max_acceleration / 9.80665,
            "burnout_time_s": fuel_mass <= 0 and t or None,
            "final_mass_kg": mass,
            "flight_time_s": t,
            "telemetry_frames": telemetry.frame_count,
            "recorded_samples": flight_recorder.num_samples,
            "gnc_summary": {
                "navigation_state": nav_computer.state,
                "guidance_phase": guidance_computer.phase,
                "rcs_fuel_remaining_kg": attitude_ctrl.rcs.fuel_remaining,
            },
        }

    except Exception as e:
        logger.exception("Simulation failed")
        return {
            "status": "failed",
            "error": str(e),
            "execution_time_s": time.time() - start_time,
        }
