"""Estimator factory."""

from __future__ import annotations

import pytest

from price_predictor.domain import TrainingError
from price_predictor.training import build_estimator


def test_unknown_estimator_raises() -> None:
    with pytest.raises(TrainingError, match="unknown estimator"):
        build_estimator("randomforest", {})
