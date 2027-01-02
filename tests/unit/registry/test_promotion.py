"""recommend_promotion: first model, improvement, regression."""

from __future__ import annotations

import pytest

from price_predictor.registry import recommend_promotion


def test_first_model_is_promoted() -> None:
    rec = recommend_promotion(50_000.0, None)
    assert rec.should_promote is True
    assert rec.incumbent is None


def test_improvement_promotes_with_threshold() -> None:
    rec = recommend_promotion(40_000.0, 50_000.0, min_relative_improvement=0.05)
    assert rec.should_promote is True
    assert rec.relative_improvement == pytest.approx(0.2)


def test_marginal_gain_below_threshold_holds() -> None:
    rec = recommend_promotion(49_900.0, 50_000.0, min_relative_improvement=0.05)
    assert rec.should_promote is False


def test_regression_holds() -> None:
    rec = recommend_promotion(60_000.0, 50_000.0)
    assert rec.should_promote is False
