"""Split-conformal regression (ADR 0008).

Errors grow with the price, so they are measured as a share of the
predicted price. The interval is ± that share, taken as the
conformal-adjusted quantile on a held-out split. If requests were drawn like
the calibration rows, at least 1 - alpha of all prices would fall inside on
average, not in each city or price range. Repeated and linked listings meet
that condition only approximately.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import numpy.typing as npt

from price_predictor.domain import TrainingError


def conformal_ratio(
    estimator: Any, x_cal: Any, y_cal: npt.NDArray[np.float64], alpha: float = 0.1
) -> float:
    """Half-width of the interval as a share of the price ``estimator`` predicts."""
    if not 0.0 < alpha < 1.0:
        msg = f"alpha must be in (0, 1), got {alpha}"
        raise TrainingError(msg)
    n = int(y_cal.shape[0])
    if n == 0:
        msg = "conformal calibration set is empty"
        raise TrainingError(msg)
    point = np.asarray(estimator.predict(x_cal), dtype=np.float64)
    # The floor turns a prediction of zero or less into a huge error.
    errors = np.abs(y_cal - point) / np.maximum(point, 1.0)
    # The k-th smallest error, k = ceil((n+1)(1-alpha)), or the largest if k > n.
    rank = min(math.ceil((n + 1) * (1.0 - alpha)), n)
    return float(np.sort(errors)[rank - 1])
