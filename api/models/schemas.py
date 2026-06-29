"""Pydantic schemas for API request/response models."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MissionPhase(str, Enum):
    """Mission phase enumeration."""
    PRELAUNCH = "PRELAUNCH"
    LIFTOFF = "LIFTOFF"
    ASCENT = "ASCENT"
    COAST = "COAST"
    DESCENT = "DESCENT"
    LANDING = "LANDING"
    TERMINAL = "TERMINAL"


class GNCMode(str, Enum):
    """GNC control mode."""
    TVC = "tvc"
    RCS = "rcs"
    COMBINED = "combined"
    OFF = "off"


class SimulationStatus(str, Enum):
    """Simulation execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


# --- Request Models ---


class EnvironmentConfig(BaseModel):
    """Environment configuration for a mission."""
    latitude: float = Field(default=28.5729, description="Launch site latitude [deg]")
    longitude: float = Field(default=-80.6490, description="Launch site longitude [deg]")
    elevation: float = Field(default=0.0, description="Launch site elevation [m]")
    atmospheric_model: str = Field(default="standard", description="Atmospheric model type")
    wind_speed: float = Field(default=0.0, description="Surface wind speed [m/s]")
    wind_direction: float = Field(default=0.0, description="Surface wind direction [deg]")


class MotorConfig(BaseModel):
    """Motor configuration."""
    motor_type: str = Field(default="solid", description="Motor type: solid, liquid, hybrid")
    thrust: float = Field(description="Nominal thrust [N]")
    burn_time: float = Field(description="Total burn time [s]")
    isp: float = Field(default=250.0, description="Specific impulse [s]")
    dry_mass: float = Field(description="Motor dry mass [kg]")
    fuel_mass: float = Field(description="Propellant mass [kg]")
    nozzle_radius: float = Field(default=0.033, description="Nozzle exit radius [m]")
    throat_radius: float = Field(default=0.011, description="Throat radius [m]")


class RocketConfig(BaseModel):
    """Rocket configuration."""
    name: str = Field(default="Vehicle", description="Vehicle name")
    radius: float = Field(description="Body radius [m]")
    mass: float = Field(description="Dry mass without motor [kg]")
    center_of_mass: float = Field(default=0.0, description="CG position [m]")
    inertia: list[float] = Field(default=[1.0, 1.0, 0.1], description="Inertia [Ixx, Iyy, Izz] [kg*m^2]")


class GNCConfig(BaseModel):
    """GNC system configuration."""
    navigation: dict = Field(default_factory=lambda: {
        "imu_rate": 400.0,
        "gnss_rate": 10.0,
        "process_noise_accel": 0.1,
        "process_noise_gyro": 0.01,
    })
    guidance: dict = Field(default_factory=lambda: {
        "target_altitude": 100000.0,
        "peg_start_time": 60.0,
        "guidance_rate": 10.0,
    })
    control: dict = Field(default_factory=lambda: {
        "mode": "combined",
        "max_gimbal_angle": 5.0,
        "gimbal_rate_limit": 20.0,
    })


class MissionCreate(BaseModel):
    """Request to create a new mission."""
    name: str = Field(description="Mission name")
    description: str = Field(default="", description="Mission description")
    environment: EnvironmentConfig = Field(default_factory=EnvironmentConfig)
    motor: MotorConfig
    rocket: RocketConfig
    gnc: GNCConfig = Field(default_factory=GNCConfig)
    rail_length: float = Field(default=5.0, description="Launch rail length [m]")
    inclination: float = Field(default=85.0, description="Launch inclination [deg]")
    heading: float = Field(default=0.0, description="Launch heading [deg]")


class SimulationCreate(BaseModel):
    """Request to run a simulation."""
    mission_id: str = Field(description="Mission ID to simulate")
    max_time: float = Field(default=600.0, description="Max simulation time [s]")
    time_step: float = Field(default=0.01, description="Integration time step [s]")
    enable_gnc: bool = Field(default=True, description="Enable GNC system")
    enable_telemetry: bool = Field(default=True, description="Enable telemetry recording")
    monte_carlo_runs: int = Field(default=1, description="Number of MC runs (1 = deterministic)")


class GoNoGoRequest(BaseModel):
    """Go/No-Go evaluation request."""
    mission_id: str = Field(description="Mission ID")
    wind_speed: float = Field(default=0.0, description="Current wind speed [m/s]")
    visibility: float = Field(default=10000.0, description="Visibility [m]")
    battery_voltage: Optional[float] = Field(default=None, description="Battery voltage [V]")
    pressure: float = Field(default=101325.0, description="Atmospheric pressure [Pa]")


# --- Response Models ---


class MissionResponse(BaseModel):
    """Mission information response."""
    id: str
    name: str
    description: str
    status: str
    created_at: str
    config: dict


class SimulationResponse(BaseModel):
    """Simulation result response."""
    id: str
    mission_id: str
    status: SimulationStatus
    progress: float = Field(default=0.0, description="Progress [0-1]")
    results: Optional[dict] = None
    telemetry_url: Optional[str] = None


class GNCStatusResponse(BaseModel):
    """GNC system status response."""
    navigation_state: str
    guidance_phase: str
    control_mode: str
    position: dict
    velocity: dict
    attitude: dict
    healthy: bool


class TelemetryFrame(BaseModel):
    """Single telemetry frame."""
    timestamp: float
    position: dict
    velocity: dict
    attitude: dict
    guidance: dict
    control: dict


class HealthResponse(BaseModel):
    """System health check response."""
    status: str
    version: str
    uptime_seconds: float
    components: dict
