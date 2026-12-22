"""Split-conformal intervals: coverage across price levels, and guards."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from price_predictor.domain import TrainingError
from price_predictor.training import ConformalRegressor


def _prices(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Areas and prices whose error grows with the price, as in the real data."""
    area = rng.uniform(25, 150, (n, 1))
    return area, area[:, 0] * 10_000 * (1 + rng.normal(scale=0.15, size=n))


def test_interval_covers_cheap_and_expensive_apartments_alike() -> None:
    rng = np.random.default_rng(7)
    est = LinearRegression().fit(*_prices(rng, 2000))
    conf = ConformalRegressor(est, alpha=0.1).calibrate(*_prices(rng, 2000))

    x, y = _prices(rng, 4000)
    out = conf.predict(x)
    covered = (y >= out.lower) & (y <= out.upper)
    cheap = out.point < np.quantile(out.point, 0.2)
    expensive = out.point > np.quantile(out.point, 0.8)
    assert covered[cheap].mean() == pytest.approx(0.9, abs=0.04)
    assert covered[expensive].mean() == pytest.approx(0.9, abs=0.04)


def test_predict_before_calibrate_raises() -> None:
    est = LinearRegression().fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    with pytest.raises(TrainingError, match="before calibrate"):
        ConformalRegressor(est).predict(np.array([[0.5]]))


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha_rejected(alpha: float) -> None:
    with pytest.raises(TrainingError, match="alpha"):
        ConformalRegressor(LinearRegression(), alpha=alpha)
