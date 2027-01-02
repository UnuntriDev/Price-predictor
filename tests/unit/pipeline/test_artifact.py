"""ConformalModel pipes raw request columns through to the estimator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from price_predictor.pipeline import ConformalModel
from price_predictor.pipeline.artifact import FORM_OMITS, REQUEST_COLUMNS

_PRICES = np.array([400_000.0, 2_000_000.0])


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
    model = ConformalModel(_FeatureStub(), _EstimatorStub(), 0.25, 0.5)
    assert list(model.predict(_raw(4))) == [0.0, 1.0, 2.0, 3.0]
    assert list(model.half_width(_PRICES, _raw(2))) == [100_000, 500_000]


def test_interval_is_wider_when_a_distance_is_missing() -> None:
    model = ConformalModel(_FeatureStub(), _EstimatorStub(), 0.25, 0.5)
    raw = _raw(4).astype(object)
    raw.loc[0, list(FORM_OMITS)] = None
    raw.loc[1, "school_distance_km"] = None
    # Missing in most listings of the complete data, so its interval allows for them.
    raw.loc[2, ["condition", "building_material"]] = None
    prices = np.full(4, 400_000.0)
    assert list(model.half_width(prices, raw)) == [200_000, 200_000, 100_000, 100_000]


def test_model_registered_before_the_form_ratio_has_one_ratio() -> None:
    old = ConformalModel.__new__(ConformalModel)
    old.__dict__.update(interval_ratio=0.25)  # As version 4 was pickled.
    raw = _raw(2).astype(object)
    raw.loc[0, list(FORM_OMITS)] = None
    assert list(old.half_width(_PRICES, raw)) == [100_000, 500_000]


def test_models_registered_before_the_ratio_keep_their_fixed_width() -> None:
    # Unpickling restores the attributes the old class had: rolling back to
    # v3 must still give the interval it was calibrated with.
    old = ConformalModel.__new__(ConformalModel)
    old.__dict__.update(
        _feature_pipeline=_FeatureStub(), _estimator=_EstimatorStub(), conformal_q=205_008.0
    )
    assert list(old.half_width(_PRICES, _raw(2))) == [205_008.0, 205_008.0]


def test_only_request_columns_are_used() -> None:
    model = ConformalModel(_FeatureStub(), _EstimatorStub(), 0.1, 0.1)
    # 'extra' present in raw must not break the request-column selection.
    assert len(model.predict(_raw(2))) == 2
