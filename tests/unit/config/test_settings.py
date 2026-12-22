"""Settings load from defaults and the environment."""

from __future__ import annotations

import pytest

from price_predictor.config import get_settings
from price_predictor.domain import ModelStage


def test_nested_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PP_MLFLOW__TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("PP_API__MODEL_STAGE", "staging")
    settings = get_settings()
    assert settings.mlflow.tracking_uri == "http://mlflow:5000"
    assert settings.api.model_stage is ModelStage.STAGING
