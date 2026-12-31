"""PriceFeaturePipeline: imputation + feature selection (Kaggle schema)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from price_predictor.data import load_listings
from price_predictor.domain import FeatureError
from price_predictor.features import FEATURE_COLUMNS, PriceFeaturePipeline

_FIXTURES = Path(__file__).parent.parent / "data" / "kaggle" / "fixtures"


def _frame() -> pl.DataFrame:
    return load_listings(_FIXTURES).collect()


def test_transform_before_fit_raises() -> None:
    with pytest.raises(FeatureError, match="before fit"):
        PriceFeaturePipeline().transform(_frame())


def test_transform_emits_features_with_no_nulls() -> None:
    frame = _frame()
    pipe = PriceFeaturePipeline().fit(frame)
    out = pipe.transform(frame)
    assert out.columns == [*FEATURE_COLUMNS, "month_idx"]
    assert out.null_count().to_numpy().sum() == 0
    assert "price_pln" not in out.columns


def test_imputes_unseen_nulls_with_learned_median() -> None:
    frame = _frame()
    pipe = PriceFeaturePipeline().fit(frame)
    one = frame.head(1).with_columns(
        floor=pl.lit(None, dtype=pl.Int64),
        condition=pl.lit(None, dtype=pl.Utf8),
        has_elevator=pl.lit(None, dtype=pl.Utf8),
    )
    out = pipe.transform(one)
    assert out["floor"].null_count() == 0
    assert out["condition"].to_list() == ["missing"]
    assert out["has_elevator"].to_list() == [0]


def test_month_is_a_feature_and_a_request_gets_the_latest_one() -> None:
    frame = _frame()  # snapshots 2023-08 and 2024-06
    pipe = PriceFeaturePipeline().fit(frame)
    assert pipe.transform(frame)["month_idx"].to_list() == [
        float(month == "2024-06") for month in frame["snapshot_month"]
    ]
    request = frame.head(3).drop("snapshot_month")
    assert pipe.transform(request)["month_idx"].to_list() == [1.0, 1.0, 1.0]


def test_pipeline_pickled_before_the_month_feature_keeps_its_columns() -> None:
    # Unpickling restores only the attributes the old class had: rolling
    # back to v4 must feed its estimator the 24 columns it was fitted on.
    old = PriceFeaturePipeline.__new__(PriceFeaturePipeline)
    old.__dict__.update(_medians=PriceFeaturePipeline().fit(_frame())._medians)
    assert old.transform(_frame()).columns == list(FEATURE_COLUMNS)


def test_ground_floor_is_priced_as_the_data_records_it() -> None:
    # The dataset has no floor 0: a ground-floor flat has no floor at all.
    listings = _frame()
    pipeline = PriceFeaturePipeline().fit(listings)
    ground = pipeline.transform(listings.with_columns(floor=pl.lit(0)))
    missing = pipeline.transform(listings.with_columns(floor=pl.lit(None, dtype=pl.Int64)))
    assert ground["floor"].to_list() == missing["floor"].to_list()
