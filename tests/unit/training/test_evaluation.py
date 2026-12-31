"""regression_metrics: known values and guards."""

from __future__ import annotations

import numpy as np
import pytest

from price_predictor.domain import TrainingError
from price_predictor.training import regression_metrics


def test_known_metrics() -> None:
    metrics = regression_metrics(
        np.array([100.0, 200.0, 300.0, 400.0]), np.array([110.0, 190.0, 310.0, 390.0])
    )
    assert metrics == pytest.approx(
        {
            "mae": 10.0,
            "rmse": 10.0,
            "mape": (0.1 + 0.05 + 10 / 300 + 0.025) / 4,
            "r2": 1.0 - 400.0 / 50_000.0,
        }
    )


def test_mape_skips_rows_with_a_true_value_of_zero() -> None:
    metrics = regression_metrics(np.array([0.0, 100.0]), np.array([50.0, 110.0]))
    assert metrics["mape"] == pytest.approx(0.1)


def test_zero_variance_target_gives_r2_zero() -> None:
    metrics = regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([5.0, 6.0, 4.0]))
    assert metrics["r2"] == 0.0


@pytest.mark.parametrize(
    ("y_true", "y_pred"), [([], []), ([1.0, 2.0], [1.0]), ([1.0, 2.0], [1.0, np.nan])]
)
def test_bad_inputs_raise(y_true: list[float], y_pred: list[float]) -> None:
    with pytest.raises(TrainingError):
        regression_metrics(np.array(y_true), np.array(y_pred))
