"""Split-conformal regression (ADR 0008).

Errors grow with the price, so they are measured as a share of the
predicted price. The interval is ± that share, taken as the
conformal-adjusted quantile on a held-out split. At least 1 - alpha of new
prices fall inside on average, whatever the error distribution.
"""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Self

import numpy as np
import numpy.typing as npt

from price_predictor.domain import TrainingError


class IntervalPrediction(NamedTuple):
    """Point estimate with a lower/upper conformal band."""

    point: npt.NDArray[np.float64]
    lower: npt.NDArray[np.float64]
    upper: npt.NDArray[np.float64]


class ConformalRegressor:
    """Wraps a fitted regressor with a calibrated ± share of the price."""

    def __init__(self, estimator: Any, alpha: float = 0.1) -> None:
        if not 0.0 < alpha < 1.0:
            msg = f"alpha must be in (0, 1), got {alpha}"
            raise TrainingError(msg)
        self._estimator = estimator
        self._alpha = alpha
        self._ratio: float | None = None

    def calibrate(
        self,
        x_cal: Any,
        y_cal: npt.NDArray[np.float64],
    ) -> Self:
        """Set ``ratio`` from relative errors on the calibration split."""
        n = int(y_cal.shape[0])
        if n == 0:
            msg = "conformal calibration set is empty"
            raise TrainingError(msg)
        point = np.asarray(self._estimator.predict(x_cal), dtype=np.float64)
        # The floor turns a prediction of zero or less into a huge error.
        errors = np.abs(y_cal - point) / np.maximum(point, 1.0)
        # Conformal level: ceil((n+1)(1-alpha)) / n, clipped to 1.
        level = min(math.ceil((n + 1) * (1.0 - self._alpha)) / n, 1.0)
        self._ratio = float(np.quantile(errors, level, method="higher"))
        return self

    @property
    def ratio(self) -> float:
        """Half-width of the interval as a share of the predicted price."""
        if self._ratio is None:
            msg = "interval used before calibrate"
            raise TrainingError(msg)
        return self._ratio

    def predict(self, x: Any) -> IntervalPrediction:
        """Point estimate with its interval."""
        ratio = self.ratio
        point = np.asarray(self._estimator.predict(x), dtype=np.float64)
        return IntervalPrediction(point, point * (1 - ratio), point * (1 + ratio))
