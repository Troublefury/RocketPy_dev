"""Flight data recorder for mission telemetry.

Records all GNC data at configurable rates for post-flight analysis,
anomaly investigation, and performance assessment.
"""

import json
import time as time_module
from collections import defaultdict
from pathlib import Path

import numpy as np


class FlightRecorder:
    """Records flight telemetry data for post-flight analysis.

    Captures navigation, guidance, control, and vehicle state data
    at configurable rates. Supports real-time event logging and
    export to multiple formats.

    Parameters
    ----------
    recording_rate : float
        Data recording rate [Hz]. Default is 100.
    mission_name : str
        Mission identifier. Default is "mission".
    output_dir : str or Path, optional
        Directory for output files. Default is current directory.
    max_duration : float
        Maximum recording duration [s]. Default is 3600.
    """

    def __init__(
        self,
        recording_rate=100.0,
        mission_name="mission",
        output_dir=None,
        max_duration=3600.0,
    ):
        self.recording_rate = recording_rate
        self.mission_name = mission_name
        self.output_dir = Path(output_dir) if output_dir else Path(".")
        self.max_duration = max_duration

        self._dt = 1.0 / recording_rate
        self._last_record_time = -1.0
        self._recording = False
        self._start_time = None
        self._wall_start_time = None

        # Data storage
        self._channels = defaultdict(list)
        self._events = []
        self._metadata = {}

    @property
    def is_recording(self):
        """Whether recorder is actively capturing data."""
        return self._recording

    @property
    def duration(self):
        """Current recording duration [s]."""
        if not self._channels.get("time"):
            return 0.0
        times = self._channels["time"]
        return times[-1] - times[0] if len(times) > 1 else 0.0

    @property
    def num_samples(self):
        """Total number of recorded samples."""
        return len(self._channels.get("time", []))

    @property
    def channels(self):
        """List of recorded channel names."""
        return list(self._channels.keys())

    def start(self, metadata=None):
        """Start recording.

        Parameters
        ----------
        metadata : dict, optional
            Mission metadata (vehicle name, config, etc.).
        """
        self._recording = True
        self._wall_start_time = time_module.time()
        self._metadata = metadata or {}
        self._metadata["start_wall_time"] = self._wall_start_time
        self._metadata["mission_name"] = self.mission_name
        self._metadata["recording_rate_hz"] = self.recording_rate
        self.log_event("RECORDING_START", "Flight recorder started")

    def stop(self):
        """Stop recording."""
        self._recording = False
        self.log_event("RECORDING_STOP", "Flight recorder stopped")
        self._metadata["end_wall_time"] = time_module.time()
        self._metadata["total_samples"] = self.num_samples
        self._metadata["duration_s"] = self.duration

    def record(self, timestamp, data):
        """Record a data frame at the given timestamp.

        Only records if sufficient time has elapsed since last sample
        (respects recording_rate).

        Parameters
        ----------
        timestamp : float
            Mission time [s].
        data : dict
            Data channels to record. Keys become channel names.
            Values can be scalars, arrays, or nested dicts.

        Returns
        -------
        bool
            True if data was recorded, False if skipped (rate limiting).
        """
        if not self._recording:
            return False

        if timestamp - self._last_record_time < self._dt:
            return False

        if self._start_time is None:
            self._start_time = timestamp

        self._last_record_time = timestamp
        self._channels["time"].append(timestamp)

        # Flatten and record all channels
        self._record_dict(data, prefix="")

        return True

    def log_event(self, event_type, message, timestamp=None, data=None):
        """Log a mission event.

        Parameters
        ----------
        event_type : str
            Event category (e.g., "LIFTOFF", "MECO", "SEPARATION").
        message : str
            Human-readable event description.
        timestamp : float, optional
            Event time. Uses wall clock if None.
        data : dict, optional
            Additional event data.
        """
        event = {
            "type": event_type,
            "message": message,
            "timestamp": timestamp or time_module.time(),
            "data": data or {},
        }
        self._events.append(event)

    def get_channel(self, name):
        """Get recorded data for a specific channel.

        Parameters
        ----------
        name : str
            Channel name.

        Returns
        -------
        ndarray
            Array of recorded values.
        """
        if name in self._channels:
            return np.array(self._channels[name])
        return np.array([])

    def get_time_series(self, *channel_names):
        """Get time series for multiple channels.

        Parameters
        ----------
        *channel_names : str
            Channel names to retrieve.

        Returns
        -------
        dict
            Dictionary with 'time' and requested channels as arrays.
        """
        result = {"time": np.array(self._channels.get("time", []))}
        for name in channel_names:
            result[name] = self.get_channel(name)
        return result

    def export_json(self, filepath=None):
        """Export recorded data to JSON format.

        Parameters
        ----------
        filepath : str or Path, optional
            Output file path. Auto-generated if None.

        Returns
        -------
        Path
            Path to exported file.
        """
        if filepath is None:
            filepath = self.output_dir / f"{self.mission_name}_telemetry.json"

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        export_data = {
            "metadata": self._metadata,
            "events": self._events,
            "channels": {},
        }

        for name, values in self._channels.items():
            export_data["channels"][name] = [
                v.tolist() if isinstance(v, np.ndarray) else v for v in values
            ]

        with open(filepath, "w") as f:
            json.dump(export_data, f, indent=2, default=str)

        return filepath

    def export_csv(self, filepath=None):
        """Export recorded data to CSV format.

        Parameters
        ----------
        filepath : str or Path, optional
            Output file path. Auto-generated if None.

        Returns
        -------
        Path
            Path to exported file.
        """
        if filepath is None:
            filepath = self.output_dir / f"{self.mission_name}_telemetry.csv"

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        # Get scalar channels only
        scalar_channels = {}
        for name, values in self._channels.items():
            if values and not isinstance(values[0], (list, np.ndarray)):
                scalar_channels[name] = values

        if not scalar_channels:
            return filepath

        headers = list(scalar_channels.keys())
        with open(filepath, "w") as f:
            f.write(",".join(headers) + "\n")
            n_rows = len(next(iter(scalar_channels.values())))
            for i in range(n_rows):
                row = []
                for h in headers:
                    vals = scalar_channels[h]
                    row.append(str(vals[i]) if i < len(vals) else "")
                f.write(",".join(row) + "\n")

        return filepath

    def get_summary(self):
        """Get recording summary statistics.

        Returns
        -------
        dict
            Summary with duration, sample count, events, and key metrics.
        """
        summary = {
            "mission_name": self.mission_name,
            "duration_s": self.duration,
            "total_samples": self.num_samples,
            "recording_rate_hz": self.recording_rate,
            "num_channels": len(self._channels),
            "num_events": len(self._events),
            "events": [
                {"type": e["type"], "message": e["message"]}
                for e in self._events
            ],
        }

        # Key metrics from recorded data
        if "altitude" in self._channels and self._channels["altitude"]:
            altitudes = np.array(self._channels["altitude"])
            summary["max_altitude_m"] = float(np.max(altitudes))

        if "speed" in self._channels and self._channels["speed"]:
            speeds = np.array(self._channels["speed"])
            summary["max_speed_ms"] = float(np.max(speeds))

        return summary

    def _record_dict(self, data, prefix=""):
        """Recursively flatten and record dictionary data."""
        for key, value in data.items():
            channel_name = f"{prefix}{key}" if not prefix else f"{prefix}.{key}"

            if isinstance(value, dict):
                self._record_dict(value, prefix=channel_name)
            elif isinstance(value, np.ndarray):
                if value.ndim == 0:
                    self._channels[channel_name].append(float(value))
                elif len(value) <= 4:
                    # Store vector components separately
                    suffixes = ["x", "y", "z", "w"][:len(value)]
                    for i, suffix in enumerate(suffixes):
                        self._channels[f"{channel_name}.{suffix}"].append(
                            float(value[i])
                        )
                else:
                    self._channels[channel_name].append(value.tolist())
            elif isinstance(value, (int, float, bool)):
                self._channels[channel_name].append(value)
            elif isinstance(value, (list, tuple)) and len(value) <= 4:
                suffixes = ["x", "y", "z", "w"][:len(value)]
                for i, suffix in enumerate(suffixes):
                    self._channels[f"{channel_name}.{suffix}"].append(
                        float(value[i])
                    )
