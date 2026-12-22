"""Thin wrapper over Hydra's compose API — owns its global state for callers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.errors import HydraException
from omegaconf import DictConfig

from price_predictor.domain import TrainingError

_CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"


def compose_config(overrides: Sequence[str] | None = None) -> DictConfig:
    """Compose with dotlist overrides like ``model=lightgbm``."""
    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(version_base=None, config_dir=str(_CONFIGS_DIR)):
            cfg = compose(config_name="config", overrides=list(overrides or []))
    except HydraException as exc:
        reason = str(exc).split("\nConfig search path")[0]
        msg = f"invalid config override: {reason}"
        raise TrainingError(msg) from exc
    assert isinstance(cfg, DictConfig)
    return cfg
