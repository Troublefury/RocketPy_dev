"""Mission management endpoints."""

import time
import uuid

from fastapi import APIRouter, HTTPException

from api.models.schemas import GoNoGoRequest, MissionCreate, MissionResponse

router = APIRouter()

# In-memory mission store (production would use a database)
_missions: dict = {}


@router.post("/missions", response_model=MissionResponse, status_code=201)
async def create_mission(mission: MissionCreate):
    """Create a new mission configuration."""
    mission_id = str(uuid.uuid4())[:8]

    mission_data = {
        "id": mission_id,
        "name": mission.name,
        "description": mission.description,
        "status": "configured",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": mission.model_dump(),
    }

    _missions[mission_id] = mission_data

    return MissionResponse(**mission_data)


@router.get("/missions", response_model=list[MissionResponse])
async def list_missions():
    """List all configured missions."""
    return [MissionResponse(**m) for m in _missions.values()]


@router.get("/missions/{mission_id}", response_model=MissionResponse)
async def get_mission(mission_id: str):
    """Get mission details by ID."""
    if mission_id not in _missions:
        raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
    return MissionResponse(**_missions[mission_id])


@router.delete("/missions/{mission_id}")
async def delete_mission(mission_id: str):
    """Delete a mission configuration."""
    if mission_id not in _missions:
        raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")
    del _missions[mission_id]
    return {"deleted": mission_id}


@router.post("/missions/{mission_id}/go-nogo")
async def evaluate_go_nogo(mission_id: str, request: GoNoGoRequest):
    """Evaluate Go/No-Go criteria for launch."""
    if mission_id not in _missions:
        raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")

    from rocketpy.gnc.guidance import GuidanceComputer

    guidance = GuidanceComputer()
    result = guidance.evaluate_go_nogo(
        wind_speed=request.wind_speed,
        visibility=request.visibility,
        battery_voltage=request.battery_voltage,
        pressure=request.pressure,
    )

    _missions[mission_id]["status"] = (
        "go_for_launch" if result["overall"] == "GO" else "no_go"
    )

    return result


@router.post("/missions/{mission_id}/arm")
async def arm_mission(mission_id: str):
    """Arm mission for launch (enable GNC systems)."""
    if mission_id not in _missions:
        raise HTTPException(status_code=404, detail=f"Mission {mission_id} not found")

    _missions[mission_id]["status"] = "armed"
    return {"mission_id": mission_id, "status": "armed"}
