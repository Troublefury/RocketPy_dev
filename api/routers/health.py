"""Health check and monitoring endpoints."""

import time

from fastapi import APIRouter

from api.models.schemas import HealthResponse

router = APIRouter()

_start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """System health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=time.time() - _start_time,
        components={
            "api": "healthy",
            "simulation_engine": "healthy",
            "gnc_module": "healthy",
            "telemetry": "healthy",
        },
    )


@router.get("/health/ready")
async def readiness_check():
    """Readiness probe for container orchestration."""
    return {"ready": True}


@router.get("/health/live")
async def liveness_check():
    """Liveness probe for container orchestration."""
    return {"alive": True}
