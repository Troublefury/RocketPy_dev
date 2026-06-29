"""Tests for the Telemetry subsystem."""

import numpy as np
import pytest

from rocketpy.gnc.telemetry import FlightRecorder, TelemetryStream


class TestFlightRecorder:
    """Tests for the flight data recorder."""

    def test_start_stop(self):
        """Recorder can start and stop."""
        recorder = FlightRecorder(mission_name="test")
        recorder.start()
        assert recorder.is_recording
        recorder.stop()
        assert not recorder.is_recording

    def test_record_data(self):
        """Records data at specified rate."""
        recorder = FlightRecorder(recording_rate=100.0)
        recorder.start()

        # Record at 100Hz
        recorded = 0
        for i in range(200):
            t = i * 0.01
            if recorder.record(t, {"altitude": t * 100, "speed": t * 50}):
                recorded += 1

        assert recorded > 0
        assert recorder.num_samples > 0

    def test_rate_limiting(self):
        """Samples are rate-limited."""
        recorder = FlightRecorder(recording_rate=10.0)  # 10 Hz
        recorder.start()

        # Try to record 1000 samples in 1 second
        recorded = 0
        for i in range(1000):
            t = i * 0.001
            if recorder.record(t, {"value": i}):
                recorded += 1

        # Should only have ~10 samples for 1 second at 10Hz
        assert recorded <= 15

    def test_event_logging(self):
        """Events are logged correctly."""
        recorder = FlightRecorder()
        recorder.start()
        recorder.log_event("LIFTOFF", "Liftoff detected", timestamp=0.0)
        recorder.log_event("MECO", "Main engine cutoff", timestamp=150.0)

        summary = recorder.get_summary()
        assert summary["num_events"] >= 3  # start + 2 custom

    def test_channel_retrieval(self):
        """Can retrieve recorded channel data."""
        recorder = FlightRecorder(recording_rate=100.0)
        recorder.start()

        for i in range(10):
            recorder.record(i * 0.01, {"altitude": i * 100.0})

        altitudes = recorder.get_channel("altitude")
        assert len(altitudes) > 0
        assert altitudes[-1] > altitudes[0]

    def test_export_json(self, tmp_path):
        """Can export data to JSON."""
        recorder = FlightRecorder(
            recording_rate=100.0,
            mission_name="export_test",
            output_dir=str(tmp_path),
        )
        recorder.start()

        for i in range(10):
            recorder.record(i * 0.01, {"altitude": i * 100.0})

        recorder.stop()
        path = recorder.export_json()
        assert path.exists()

    def test_export_csv(self, tmp_path):
        """Can export data to CSV."""
        recorder = FlightRecorder(
            recording_rate=100.0,
            mission_name="csv_test",
            output_dir=str(tmp_path),
        )
        recorder.start()

        for i in range(10):
            recorder.record(i * 0.01, {"altitude": float(i * 100)})

        recorder.stop()
        path = recorder.export_csv()
        assert path.exists()


class TestTelemetryStream:
    """Tests for real-time telemetry streaming."""

    def test_start_stop(self):
        """Stream can start and stop."""
        stream = TelemetryStream()
        stream.start()
        assert stream.is_active
        stream.stop()
        assert not stream.is_active

    def test_publish_frame(self):
        """Can publish telemetry frames."""
        stream = TelemetryStream(stream_rate=10.0)
        stream.start()

        nav = {
            "position_ned": np.array([0, 0, -100]),
            "velocity_ned": np.array([10, 0, -50]),
            "attitude_quaternion": np.array([1, 0, 0, 0]),
        }
        guidance = {"phase": "ASCENT", "throttle": 1.0, "pitch_command": 85.0}
        control = {"mode": "combined"}

        published = stream.publish(0.0, nav, guidance, control)
        assert published
        assert stream.frame_count == 1

    def test_rate_limiting(self):
        """Stream is rate-limited."""
        stream = TelemetryStream(stream_rate=10.0)
        stream.start()

        nav = {"position_ned": np.zeros(3), "velocity_ned": np.zeros(3),
               "attitude_quaternion": np.array([1, 0, 0, 0])}

        # Try rapid-fire publishing
        published_count = 0
        for i in range(100):
            if stream.publish(i * 0.01, nav, {}, {}):
                published_count += 1

        # At 10Hz over 1 second, should get ~10 frames
        assert published_count <= 15

    def test_subscriber_notification(self):
        """Subscribers are notified on publish."""
        stream = TelemetryStream(stream_rate=100.0)
        stream.start()

        received = []
        stream.subscribe(lambda frame: received.append(frame))

        nav = {"position_ned": np.zeros(3), "velocity_ned": np.zeros(3),
               "attitude_quaternion": np.array([1, 0, 0, 0])}
        stream.publish(0.0, nav, {}, {})

        assert len(received) == 1
        assert "timestamp" in received[0]

    def test_buffer(self):
        """Buffer stores recent frames."""
        stream = TelemetryStream(stream_rate=100.0, buffer_size=10)
        stream.start()

        nav = {"position_ned": np.zeros(3), "velocity_ned": np.zeros(3),
               "attitude_quaternion": np.array([1, 0, 0, 0])}

        for i in range(20):
            stream.publish(i * 0.01, nav, {}, {})

        buffer = stream.get_buffer()
        assert len(buffer) <= 10  # Buffer size limit

    def test_range_safety(self):
        """Range safety data can be set and retrieved."""
        stream = TelemetryStream()
        stream.set_impact_prediction(
            latitude=28.5, longitude=-80.6, time_to_impact=120.0
        )

        data = stream.get_range_safety_data()
        assert data["impact_prediction"]["latitude"] == 28.5
        assert data["impact_prediction"]["time_to_impact"] == 120.0

    def test_flight_termination(self):
        """FTS can be armed and disarmed."""
        stream = TelemetryStream()
        assert not stream._flight_termination_armed

        stream.arm_flight_termination()
        assert stream._flight_termination_armed

        stream.disarm_flight_termination()
        assert not stream._flight_termination_armed
