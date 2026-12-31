"""Split-conformal intervals: coverage across price levels, and guards."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from price_predictor.domain import TrainingError
from price_predictor.training import conformal_ratio


def _prices(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Areas and prices whose error grows with the price, as in the real data."""
    area = rng.uniform(25, 150, (n, 1))
    return area, area[:, 0] * 10_000 * (1 + rng.normal(scale=0.15, size=n))


def test_interval_covers_cheap_and_expensive_apartments_alike() -> None:
    rng = np.random.default_rng(7)
    est = LinearRegression().fit(*_prices(rng, 2000))
    ratio = conformal_ratio(est, *_prices(rng, 2000), alpha=0.1)

    x, y = _prices(rng, 4000)
    point = est.predict(x)
    covered = np.abs(y - point) <= ratio * point
    cheap = point < np.quantile(point, 0.2)
    expensive = point > np.quantile(point, 0.8)
    assert covered[cheap].mean() == pytest.approx(0.9, abs=0.04)
    assert covered[expensive].mean() == pytest.approx(0.9, abs=0.04)


def test_default_interval_on_a_hand_computed_example() -> None:
    # Predictions of 100 against prices 1% to 30% off: ceil(31 * 0.9) = 28, so the
    # 28th error. An alpha of 0.3 gives 0.22, and leaving out the + 1 gives 0.27.
    at_100 = LinearRegression().fit([[0.0], [1.0]], [100.0, 100.0])
    prices = 100.0 + np.arange(1.0, 31.0)
    assert conformal_ratio(at_100, np.zeros((30, 1)), prices) == pytest.approx(0.28)


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha_rejected(alpha: float) -> None:
    with pytest.raises(TrainingError, match="alpha"):
        conformal_ratio(LinearRegression(), np.empty((0, 1)), np.empty(0), alpha=alpha)
