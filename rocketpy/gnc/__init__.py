"""GNC (Guidance, Navigation, and Control) module for production rocket systems.

This module implements flight-grade GNC algorithms similar to those used in
orbital launch vehicles. It provides:

- **Navigation**: Extended Kalman Filter-based state estimation with IMU/GNSS
  sensor fusion, providing accurate position, velocity, and attitude estimates.
- **Guidance**: Trajectory planning and powered explicit guidance algorithms
  for optimal ascent profiles and precision landing.
- **Control**: Thrust Vector Control (TVC), Reaction Control System (RCS),
  and PID-based attitude control loops.
- **Telemetry**: Real-time flight data recording, streaming, and mission
  event logging for post-flight analysis.
"""

from rocketpy.gnc.control import (
    AttitudeController,
    PIDController,
    ReactionControlSystem,
    ThrustVectorController,
)
from rocketpy.gnc.guidance import (
    GuidanceComputer,
    PoweredExplicitGuidance,
    TrajectoryPlanner,
)
from rocketpy.gnc.navigation import (
    ExtendedKalmanFilter,
    NavigationComputer,
    SensorFusion,
)
from rocketpy.gnc.flight_computer import FlightComputer
from rocketpy.gnc.telemetry import FlightRecorder, TelemetryStream

__all__ = [
    "FlightComputer",
    "NavigationComputer",
    "ExtendedKalmanFilter",
    "SensorFusion",
    "GuidanceComputer",
    "TrajectoryPlanner",
    "PoweredExplicitGuidance",
    "AttitudeController",
    "ThrustVectorController",
    "ReactionControlSystem",
    "PIDController",
    "FlightRecorder",
    "TelemetryStream",
]
