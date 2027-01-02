"""Hydra selects the model config."""

from __future__ import annotations

import pytest

from price_predictor.config.hydra import compose_config
from price_predictor.domain import TrainingError
from price_predictor.training import build_estimator


def test_default_model_is_xgboost() -> None:
    assert compose_config().model.name == "xgboost"


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "catboost"])
def test_every_model_config_builds_an_estimator(name: str) -> None:
    cfg = compose_config([f"model={name}"])
    assert cfg.model.name == name
    build_estimator(cfg.model.name, dict(cfg.model.params))


@pytest.mark.parametrize("override", ["model=foo", "--help"])
def test_bad_override_raises_a_domain_error(override: str) -> None:
    with pytest.raises(TrainingError, match="invalid config override"):
        compose_config([override])
