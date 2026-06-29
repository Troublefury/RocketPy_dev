"""GNC system endpoints for status and configuration."""

import numpy as np
from fastapi import APIRouter

from api.models.schemas import GNCStatusResponse

router = APIRouter()


@router.get("/gnc/status", response_model=GNCStatusResponse)
async def get_gnc_status():
    """Get current GNC system status."""
    return GNCStatusResponse(
        navigation_state="READY",
        guidance_phase="PRELAUNCH",
        control_mode="combined",
        position={"north": 0.0, "east": 0.0, "altitude": 0.0},
        velocity={"north": 0.0, "east": 0.0, "down": 0.0},
        attitude={"q0": 1.0, "q1": 0.0, "q2": 0.0, "q3": 0.0},
        healthy=True,
    )


@router.get("/gnc/navigation")
async def get_navigation_state():
    """Get detailed navigation state."""
    return {
        "state": "READY",
        "position_ned_m": [0.0, 0.0, 0.0],
        "velocity_ned_ms": [0.0, 0.0, 0.0],
        "attitude_quaternion": [1.0, 0.0, 0.0, 0.0],
        "position_uncertainty_m": [10.0, 10.0, 10.0],
        "velocity_uncertainty_ms": [1.0, 1.0, 1.0],
        "sensor_health": {
            "imu": "healthy",
            "gnss": "healthy",
            "barometer": "healthy",
        },
    }


@router.get("/gnc/guidance")
async def get_guidance_state():
    """Get detailed guidance state."""
    return {
        "phase": "PRELAUNCH",
        "thrust_direction": [0.0, 0.0, 1.0],
        "throttle_command": 0.0,
        "pitch_command_deg": 90.0,
        "time_to_go_s": None,
        "target_altitude_m": 100000.0,
        "go_for_launch": False,
    }


@router.get("/gnc/control")
async def get_control_state():
    """Get detailed control system state."""
    return {
        "mode": "combined",
        "tvc": {
            "enabled": False,
            "gimbal_pitch_deg": 0.0,
            "gimbal_yaw_deg": 0.0,
            "max_gimbal_deg": 5.0,
        },
        "rcs": {
            "enabled": False,
            "fuel_remaining_kg": 5.0,
            "fuel_fraction": 1.0,
            "firing_state": [0, 0, 0],
        },
    }


@router.post("/gnc/configure")
async def configure_gnc(config: dict):
    """Update GNC configuration."""
    return {
        "status": "configured",
        "config": config,
    }
