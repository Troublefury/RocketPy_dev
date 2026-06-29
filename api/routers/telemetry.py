"""Telemetry streaming and data retrieval endpoints."""

from fastapi import APIRouter, HTTPException

from api.models.schemas import TelemetryFrame

router = APIRouter()

# In-memory telemetry buffer
_telemetry_buffer: list = []


@router.get("/telemetry/latest")
async def get_latest_telemetry():
    """Get most recent telemetry frame."""
    if not _telemetry_buffer:
        return {"message": "No telemetry data available", "frame": None}
    return _telemetry_buffer[-1]


@router.get("/telemetry/history")
async def get_telemetry_history(last_n: int = 100):
    """Get recent telemetry history.

    Parameters
    ----------
    last_n : int
        Number of most recent frames to return.
    """
    return _telemetry_buffer[-last_n:]


@router.get("/telemetry/range-safety")
async def get_range_safety():
    """Get range safety telemetry data."""
    return {
        "impact_prediction": None,
        "fts_armed": False,
        "corridor_status": "nominal",
        "tracking_status": "no_vehicle",
    }


@router.delete("/telemetry")
async def clear_telemetry():
    """Clear telemetry buffer."""
    _telemetry_buffer.clear()
    return {"cleared": True}
