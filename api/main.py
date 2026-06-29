"""FastAPI application for RocketPy GNC Mission Control.

Production-ready API server for rocket mission management,
simulation, and real-time telemetry.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import gnc, health, missions, simulations, telemetry

logger = logging.getLogger(__name__)

# Application state
_app_state = {
    "start_time": None,
    "missions": {},
    "active_simulations": {},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    _app_state["start_time"] = time.time()
    logger.info("RocketPy GNC Mission Control API starting up")
    yield
    logger.info("RocketPy GNC Mission Control API shutting down")


app = FastAPI(
    title="RocketPy GNC Mission Control",
    description=(
        "Production-grade API for rocket Guidance, Navigation, and Control. "
        "Provides mission management, 6-DOF trajectory simulation with "
        "real-time telemetry, and GNC system health monitoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(missions.router, prefix="/api/v1", tags=["Missions"])
app.include_router(simulations.router, prefix="/api/v1", tags=["Simulations"])
app.include_router(gnc.router, prefix="/api/v1", tags=["GNC"])
app.include_router(telemetry.router, prefix="/api/v1", tags=["Telemetry"])


@app.get("/")
async def root():
    """API root - service information."""
    return {
        "service": "RocketPy GNC Mission Control",
        "version": "1.0.0",
        "status": "operational",
        "docs": "/docs",
    }
