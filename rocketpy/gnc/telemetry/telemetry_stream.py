"""Real-time telemetry streaming for mission monitoring.

Provides live telemetry feeds for ground station displays,
range safety, and real-time decision support.
"""

import json
import time as time_module
from collections import deque
from typing import Callable

import numpy as np


class TelemetryStream:
    """Real-time telemetry streaming interface.

    Provides a publish-subscribe pattern for live telemetry data,
    supporting multiple subscribers (ground station displays,
    range safety systems, logging backends).

    Parameters
    ----------
    stream_rate : float
        Maximum stream update rate [Hz]. Default is 10.
    buffer_size : int
        Number of frames to buffer. Default is 1000.
    mission_name : str
        Mission identifier.
    """

    def __init__(
        self,
        stream_rate=10.0,
        buffer_size=1000,
        mission_name="mission",
    ):
        self.stream_rate = stream_rate
        self.buffer_size = buffer_size
        self.mission_name = mission_name

        self._dt = 1.0 / stream_rate
        self._last_stream_time = -1.0
        self._buffer = deque(maxlen=buffer_size)
        self._subscribers = []
        self._active = False
        self._frame_count = 0
        self._start_time = None

        # Range safety data
        self._impact_prediction = None
        self._flight_termination_armed = False

    @property
    def is_active(self):
        """Whether the stream is active."""
        return self._active

    @property
    def frame_count(self):
        """Total frames streamed."""
        return self._frame_count

    @property
    def latest_frame(self):
        """Most recent telemetry frame."""
        return self._buffer[-1] if self._buffer else None

    def start(self):
        """Start telemetry streaming."""
        self._active = True
        self._start_time = time_module.time()

    def stop(self):
        """Stop telemetry streaming."""
        self._active = False

    def subscribe(self, callback):
        """Register a telemetry subscriber.

        Parameters
        ----------
        callback : callable
            Function called with each telemetry frame.
            Signature: callback(frame: dict) -> None

        Returns
        -------
        int
            Subscriber ID for unsubscribing.
        """
        sub_id = len(self._subscribers)
        self._subscribers.append(callback)
        return sub_id

    def unsubscribe(self, sub_id):
        """Remove a telemetry subscriber.

        Parameters
        ----------
        sub_id : int
            Subscriber ID returned by subscribe().
        """
        if 0 <= sub_id < len(self._subscribers):
            self._subscribers[sub_id] = None

    def publish(self, timestamp, nav_solution, guidance_cmd, control_output,
                vehicle_state=None):
        """Publish a telemetry frame.

        Rate-limited to stream_rate. Excess calls are dropped.

        Parameters
        ----------
        timestamp : float
            Mission time [s].
        nav_solution : dict
            Navigation state (position, velocity, attitude).
        guidance_cmd : dict
            Guidance commands (thrust direction, throttle, phase).
        control_output : dict
            Control outputs (torques, gimbal angles).
        vehicle_state : dict, optional
            Additional vehicle state (mass, fuel, temperatures).

        Returns
        -------
        bool
            True if frame was published, False if rate-limited.
        """
        if not self._active:
            return False

        if timestamp - self._last_stream_time < self._dt:
            return False

        self._last_stream_time = timestamp

        frame = self._build_frame(
            timestamp, nav_solution, guidance_cmd, control_output, vehicle_state
        )

        self._buffer.append(frame)
        self._frame_count += 1

        # Notify subscribers
        for subscriber in self._subscribers:
            if subscriber is not None:
                try:
                    subscriber(frame)
                except Exception:
                    pass  # Don't let subscriber errors crash telemetry

        return True

    def get_buffer(self, last_n=None):
        """Get buffered telemetry frames.

        Parameters
        ----------
        last_n : int, optional
            Number of most recent frames. All if None.

        Returns
        -------
        list
            List of telemetry frames.
        """
        if last_n is None:
            return list(self._buffer)
        return list(self._buffer)[-last_n:]

    def set_impact_prediction(self, latitude, longitude, time_to_impact,
                              uncertainty_radius=None):
        """Update predicted impact point for range safety.

        Parameters
        ----------
        latitude : float
            Predicted impact latitude [deg].
        longitude : float
            Predicted impact longitude [deg].
        time_to_impact : float
            Estimated time to impact [s].
        uncertainty_radius : float, optional
            Impact prediction uncertainty [m].
        """
        self._impact_prediction = {
            "latitude": latitude,
            "longitude": longitude,
            "time_to_impact": time_to_impact,
            "uncertainty_radius": uncertainty_radius,
            "timestamp": time_module.time(),
        }

    def get_range_safety_data(self):
        """Get current range safety telemetry.

        Returns
        -------
        dict
            Range safety data including impact prediction and FTS status.
        """
        return {
            "impact_prediction": self._impact_prediction,
            "fts_armed": self._flight_termination_armed,
            "stream_active": self._active,
            "latest_position": (
                self._buffer[-1].get("position") if self._buffer else None
            ),
        }

    def arm_flight_termination(self):
        """Arm the flight termination system."""
        self._flight_termination_armed = True

    def disarm_flight_termination(self):
        """Disarm the flight termination system."""
        self._flight_termination_armed = False

    def _build_frame(self, timestamp, nav_solution, guidance_cmd,
                     control_output, vehicle_state):
        """Build a telemetry frame from component data."""
        frame = {
            "timestamp": timestamp,
            "wall_time": time_module.time(),
            "frame_id": self._frame_count,
            "mission": self.mission_name,
        }

        # Navigation data
        if nav_solution:
            pos = nav_solution.get("position_ned", np.zeros(3))
            vel = nav_solution.get("velocity_ned", np.zeros(3))
            frame["position"] = {
                "north": float(pos[0]),
                "east": float(pos[1]),
                "down": float(pos[2]),
                "altitude": float(-pos[2]),
            }
            frame["velocity"] = {
                "north": float(vel[0]),
                "east": float(vel[1]),
                "down": float(vel[2]),
                "speed": float(np.linalg.norm(vel)),
            }
            att = nav_solution.get("attitude_quaternion", np.array([1, 0, 0, 0]))
            frame["attitude"] = {
                "q0": float(att[0]),
                "q1": float(att[1]),
                "q2": float(att[2]),
                "q3": float(att[3]),
            }
            frame["nav_healthy"] = nav_solution.get("healthy", True)

        # Guidance data
        if guidance_cmd:
            frame["guidance"] = {
                "phase": guidance_cmd.get("phase", "unknown"),
                "throttle": guidance_cmd.get("throttle", 0.0),
                "pitch_command": guidance_cmd.get("pitch_command", 0.0),
            }

        # Control data
        if control_output:
            frame["control"] = {
                "mode": control_output.get("mode", "off"),
            }
            if control_output.get("tvc"):
                frame["control"]["gimbal_pitch"] = control_output["tvc"].get(
                    "gimbal_pitch", 0.0
                )
                frame["control"]["gimbal_yaw"] = control_output["tvc"].get(
                    "gimbal_yaw", 0.0
                )

        # Vehicle state
        if vehicle_state:
            frame["vehicle"] = vehicle_state

        # Range safety
        if self._impact_prediction:
            frame["range_safety"] = self._impact_prediction

        return frame

    def to_json(self, frame):
        """Serialize a telemetry frame to JSON string.

        Parameters
        ----------
        frame : dict
            Telemetry frame.

        Returns
        -------
        str
            JSON string.
        """
        return json.dumps(frame, default=str)
