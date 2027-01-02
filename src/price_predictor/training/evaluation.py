"""Regression evaluation."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from price_predictor.domain import TrainingError


def regression_metrics(
    y_true: npt.NDArray[np.float64], y_pred: npt.NDArray[np.float64]
) -> dict[str, float]:
    """MAE, RMSE, MAPE and R² of predictions against the true prices."""
    if y_true.size == 0 or y_true.size != y_pred.size:
        msg = f"metrics need equal non-empty arrays, got {y_true.size} vs {y_pred.size}"
        raise TrainingError(msg)
    err = y_true - y_pred
    if np.isnan(err).any():
        msg = "cannot score predictions that contain NaN"
        raise TrainingError(msg)

    # MAPE drops y==0 rows (undefined); R² → 0 when target has zero variance.
    nonzero = y_true != 0.0
    ss_tot = float(np.square(y_true - y_true.mean()).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.square(err).mean())),
        "mape": float(np.abs(err[nonzero] / y_true[nonzero]).mean()) if nonzero.any() else 0.0,
        "r2": 1.0 - float(np.square(err).sum()) / ss_tot if ss_tot != 0.0 else 0.0,
    }
