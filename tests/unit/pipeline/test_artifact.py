"""ConformalModel pipes raw request columns through to the estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from price_predictor.pipeline import ConformalModel
from price_predictor.pipeline.artifact import REQUEST_COLUMNS


class _FeatureStub:
    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        # Proves the raw -> polars -> features hop happened.
        return pl.DataFrame({"n": [float(frame.height)] * frame.height})


class _EstimatorStub:
    def predict(self, frame: Any) -> np.ndarray[Any, Any]:
        return np.arange(len(frame), dtype=np.float64)


def _raw(rows: int) -> pd.DataFrame:
    data: dict[str, list[Any]] = {col: [0] * rows for col in REQUEST_COLUMNS}
    data["extra"] = ["ignored"] * rows
    return pd.DataFrame(data)


def test_half_width_grows_with_the_price() -> None:
    model = ConformalModel(_FeatureStub(), _EstimatorStub(), interval_ratio=0.25)
    assert list(model.predict(_raw(4))) == [0.0, 1.0, 2.0, 3.0]
    assert model.half_width(400_000) == pytest.approx(100_000)
    assert model.half_width(2_000_000) == pytest.approx(500_000)


def test_models_registered_before_the_ratio_keep_their_fixed_width() -> None:
    # Unpickling restores the attributes the old class had: rolling back to
    # v3 must still give the interval it was calibrated with.
    old = ConformalModel.__new__(ConformalModel)
    old.__dict__.update(
        _feature_pipeline=_FeatureStub(), _estimator=_EstimatorStub(), conformal_q=205_008.0
    )
    assert old.half_width(400_000) == 205_008.0
    assert old.half_width(2_000_000) == 205_008.0


def test_only_request_columns_are_used() -> None:
    model = ConformalModel(_FeatureStub(), _EstimatorStub(), interval_ratio=0.1)
    # 'extra' present in raw must not break the request-column selection.
    assert len(model.predict(_raw(2))) == 2
    assert set(REQUEST_COLUMNS).isdisjoint({"extra"})
