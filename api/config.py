"""Application configuration management.

Supports environment-based configuration for development,
testing, and production deployments.
"""

import os
from dataclasses import dataclass, field


@dataclass
class ServerConfig:
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    reload: bool = False
    log_level: str = "info"


@dataclass
class SimulationConfig:
    """Simulation engine configuration."""
    max_concurrent_sims: int = 4
    max_sim_duration_s: float = 3600.0
    default_time_step: float = 0.01
    telemetry_buffer_size: int = 10000


@dataclass
class GNCConfig:
    """GNC system defaults."""
    default_imu_rate: float = 400.0
    default_gnss_rate: float = 10.0
    default_control_rate: float = 100.0
    default_guidance_rate: float = 10.0
    max_gimbal_angle_deg: float = 8.0


@dataclass
class AppConfig:
    """Top-level application configuration."""
    environment: str = field(
        default_factory=lambda: os.getenv("APP_ENV", "development")
    )
    debug: bool = field(
        default_factory=lambda: os.getenv("APP_DEBUG", "false").lower() == "true"
    )
    server: ServerConfig = field(default_factory=ServerConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    gnc: GNCConfig = field(default_factory=GNCConfig)

    @classmethod
    def from_env(cls):
        """Create configuration from environment variables."""
        config = cls()

        config.server.port = int(os.getenv("PORT", "8000"))
        config.server.workers = int(os.getenv("WORKERS", "4"))
        config.server.log_level = os.getenv("LOG_LEVEL", "info")

        if config.environment == "production":
            config.server.reload = False
            config.debug = False
        elif config.environment == "development":
            config.server.reload = True
            config.debug = True

        return config


def get_config() -> AppConfig:
    """Get application configuration singleton."""
    return AppConfig.from_env()
