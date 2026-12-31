"""Runtime config (ADR 0002).

pydantic-settings owns the environment, Hydra owns the model config.
Env vars use ``PP_`` prefix and ``__`` for nesting (e.g. ``PP_MLFLOW__TRACKING_URI``).
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from price_predictor.domain.enums import ModelStage


class MLflowSettings(BaseModel):
    """Tracking/registry URIs (ADR 0003), local SQLite by default."""

    tracking_uri: str = "sqlite:///mlflow.db"
    registry_uri: str | None = None
    experiment_name: str = "price-predictor"


class APISettings(BaseModel):
    """Which registered model the API serves."""

    model_name: str = "price-predictor"
    model_stage: ModelStage = ModelStage.PRODUCTION
    # How long /predict waits for a model that is still loading before it
    # answers 503. Below the form's 30 s timeout, so its users see the 503
    # message. Behind a load balancer that checks /ready, 0 frees the
    # worker thread at once.
    load_timeout_seconds: float = Field(default=20.0, ge=0.0)


class MonitoringSettings(BaseModel):
    """Drift thresholds."""

    drift_p_value_threshold: float = Field(default=0.05, gt=0.0, lt=1.0)


class LoggingSettings(BaseModel):
    """structlog options."""

    level: str = "INFO"
    json_output: bool = False


class Settings(BaseSettings):
    """Root settings, composed from env + .env."""

    model_config = SettingsConfigDict(
        env_prefix="PP_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: str = "data"
    artifacts_dir: str = "artifacts"

    mlflow: MLflowSettings = Field(default_factory=MLflowSettings)
    api: APISettings = Field(default_factory=APISettings)
    monitoring: MonitoringSettings = Field(default_factory=MonitoringSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)


def get_settings() -> Settings:
    """Build fresh from env. Not cached, so callers keep the result."""
    return Settings()
