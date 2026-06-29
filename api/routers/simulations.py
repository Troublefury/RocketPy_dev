"""Simulation execution endpoints."""

import time
import uuid

from fastapi import APIRouter, HTTPException

from api.models.schemas import SimulationCreate, SimulationResponse, SimulationStatus
from api.services.simulation_service import run_simulation

router = APIRouter()

# In-memory simulation store
_simulations: dict = {}


@router.post("/simulations", response_model=SimulationResponse, status_code=201)
async def create_simulation(sim_config: SimulationCreate):
    """Launch a new simulation."""
    sim_id = str(uuid.uuid4())[:8]

    sim_data = {
        "id": sim_id,
        "mission_id": sim_config.mission_id,
        "status": SimulationStatus.RUNNING,
        "progress": 0.0,
        "results": None,
        "telemetry_url": None,
        "config": sim_config.model_dump(),
        "created_at": time.time(),
    }

    _simulations[sim_id] = sim_data

    # Run simulation (synchronous for now; production would use task queue)
    try:
        results = run_simulation(sim_config)
        sim_data["status"] = SimulationStatus.COMPLETED
        sim_data["progress"] = 1.0
        sim_data["results"] = results
    except Exception as e:
        sim_data["status"] = SimulationStatus.FAILED
        sim_data["results"] = {"error": str(e)}

    return SimulationResponse(**sim_data)


@router.get("/simulations/{sim_id}", response_model=SimulationResponse)
async def get_simulation(sim_id: str):
    """Get simulation status and results."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail=f"Simulation {sim_id} not found")
    return SimulationResponse(**_simulations[sim_id])


@router.get("/simulations", response_model=list[SimulationResponse])
async def list_simulations():
    """List all simulations."""
    return [
        SimulationResponse(**{k: v for k, v in s.items() if k != "config" and k != "created_at"})
        for s in _simulations.values()
    ]


@router.post("/simulations/{sim_id}/abort")
async def abort_simulation(sim_id: str):
    """Abort a running simulation."""
    if sim_id not in _simulations:
        raise HTTPException(status_code=404, detail=f"Simulation {sim_id} not found")

    sim = _simulations[sim_id]
    if sim["status"] == SimulationStatus.RUNNING:
        sim["status"] = SimulationStatus.ABORTED
        return {"simulation_id": sim_id, "status": "aborted"}

    return {"simulation_id": sim_id, "status": sim["status"]}
