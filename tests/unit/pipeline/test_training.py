"""run_training wires the full flow against a fake registry."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
import pytest

from price_predictor.domain import (
    ModelNotFoundError,
    ModelStage,
    ModelVersion,
    TrainingError,
)
from price_predictor.pipeline import ConformalModel, run_training
from price_predictor.pipeline.training import _baseline, split_listings


class FakeRegistry:
    """Captures the artifact; serves ``incumbent`` as the production model, if given."""

    def __init__(self, incumbent: object | None = None) -> None:
        self.logged: object | None = None
        self.metrics: dict[str, float] = {}
        self.params: dict[str, Any] = {}
        self._incumbent = incumbent

    def log_and_register(
        self, model: object, name: str, metrics: dict[str, float], params: dict[str, Any]
    ) -> ModelVersion:
        self.logged = model
        self.metrics = metrics
        self.params = params
        return self._version(name, "2", metrics)

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        if self._incumbent is None:
            raise ModelNotFoundError("no production model")
        # The figure stored with it came from other rows, in its favour.
        return self._version(name, "1", {"mae": 1.0})

    def load_model(self, name: str, version: str) -> object:
        assert version == "1"
        return self._incumbent

    @staticmethod
    def _version(name: str, version: str, metrics: dict[str, float]) -> ModelVersion:
        return ModelVersion(
            name=name,
            version=version,
            stage=ModelStage.NONE,
            run_id="run-1",
            metrics=metrics,
            created_at=datetime.now(UTC),
        )


def _listings(n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    sqm = rng.uniform(25, 150, n)
    rooms = rng.integers(1, 6, n)
    centre = rng.uniform(0.5, 12.0, n)
    price = 9_000 * sqm + 40_000 * rooms - 8_000 * centre + rng.normal(0, 4_000, n)
    return pl.DataFrame(
        {
            "id": [f"id-{i}" for i in range(n)],
            "city": rng.choice(["warszawa", "krakow", "gdansk"], n),
            "property_type": rng.choice(["blockOfFlats", "tenement"], n),
            "square_meters": sqm,
            "rooms": rooms,
            "floor": rng.integers(0, 12, n),
            "floor_count": rng.integers(1, 15, n),
            "build_year": rng.integers(1950, 2024, n),
            "latitude": rng.uniform(50.0, 54.0, n),
            "longitude": rng.uniform(15.0, 23.0, n),
            "centre_distance_km": centre,
            "poi_count": rng.integers(0, 60, n),
            "school_distance_km": rng.uniform(0.1, 3.0, n),
            "clinic_distance_km": rng.uniform(0.1, 3.0, n),
            "post_office_distance_km": rng.uniform(0.1, 3.0, n),
            "kindergarten_distance_km": rng.uniform(0.1, 3.0, n),
            "restaurant_distance_km": rng.uniform(0.1, 3.0, n),
            "college_distance_km": rng.uniform(0.1, 5.0, n),
            "pharmacy_distance_km": rng.uniform(0.1, 3.0, n),
            "ownership": rng.choice(["condominium", "cooperative", "udział"], n),
            "building_material": rng.choice(["brick", "concreteSlab"], n),
            "condition": rng.choice(["low", "premium"], n),
            "has_parking": rng.choice([True, False], n),
            "has_balcony": rng.choice([True, False], n),
            "has_elevator": rng.choice([True, False], n),
            "has_security": rng.choice([True, False], n),
            "has_storage": rng.choice([True, False], n),
            "price_pln": np.clip(price, 50_000, 5_000_000).astype(np.int64),
            "snapshot_month": ["2024-06"] * n,
        }
    )


def test_end_to_end_run() -> None:
    registry = FakeRegistry()
    result = run_training(
        _listings(120),
        registry,
        model_name="price-predictor",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
        seed=1,
    )

    assert result.metrics["r2"] > 0.5
    assert result.model_version.version == "2"
    assert result.recommendation.should_promote is True
    assert result.recommendation.incumbent is None

    assert isinstance(registry.logged, ConformalModel)
    assert registry.logged.interval_ratio == result.metrics["interval_ratio"] > 0.0
    assert 0.5 < registry.metrics["interval_coverage"] <= 1.0
    assert registry.metrics == result.metrics
    # What a reader of the registry needs to tell two versions apart.
    assert registry.params["algorithm"] == "xgboost"
    assert registry.params["n_estimators"] == 80
    assert result.metrics["mae"] < result.metrics["baseline_mae"]


def _fold_of(listings: pl.DataFrame) -> dict[str, int]:
    """Listing id -> number of the fold it landed in; fails if an id is in two."""
    folds = split_listings(listings, test_size=0.2, calibration_size=0.2, seed=42)
    ids = [set(fold["id"]) for fold in folds]
    assert sum(len(fold) for fold in ids) == listings["id"].n_unique()
    return {listing: number for number, fold in enumerate(ids) for listing in fold}


def test_relisted_apartment_stays_in_one_fold() -> None:
    first_month = _listings(60)
    listings = pl.concat(
        first_month.with_columns(pl.lit(month).alias("snapshot_month"))
        for month in ("2024-04", "2024-05", "2024-06")
    )
    assert set(_fold_of(listings)) == set(first_month["id"])


def test_flats_in_one_building_stay_in_one_fold() -> None:
    # Flats of one building share every location feature, so a model that
    # saw one of them in training has all but seen the others.
    building = pl.int_range(pl.len()) // 4
    listings = _listings(200).with_columns(
        city=pl.lit("warszawa"), latitude=52.0 + building * 0.01, longitude=pl.lit(21.0)
    )
    fold = _fold_of(listings)
    per_building = [{fold[f"id-{i}"] for i in range(b * 4, b * 4 + 4)} for b in range(50)]
    assert all(len(folds) == 1 for folds in per_building)
    assert len(set(fold.values())) == 3


def test_listing_seen_at_two_addresses_keeps_both_buildings_together() -> None:
    # 3% of the listings change coordinates between snapshots.
    base = _listings(120)
    moved = base.with_columns(
        latitude=pl.col("latitude").shift(-1, fill_value=pl.col("latitude").first()),
        longitude=pl.col("longitude").shift(-1, fill_value=pl.col("longitude").first()),
        city=pl.col("city").shift(-1, fill_value=pl.col("city").first()),
    ).filter(pl.int_range(pl.len()) % 2 == 0)
    fold = _fold_of(pl.concat([base, moved]))
    # id-0 was also seen in the building of id-1, id-2 in that of id-3, ...
    assert all(fold[f"id-{i}"] == fold[f"id-{i + 1}"] for i in range(0, 120, 2))


def test_new_listings_do_not_move_old_ones_between_folds() -> None:
    # The advice scores the production model on the candidate's test rows.
    # That is fair only if those rows were never in the older model's training.
    old = _listings(150)
    new = _listings(90).with_columns(id=pl.lit("new-") + pl.col("id"))
    before = _fold_of(old)
    after = _fold_of(pl.concat([old, new]))
    assert {listing: after[listing] for listing in before} == before


def test_split_too_small_raises() -> None:
    with pytest.raises(TrainingError, match="cannot split"):
        run_training(_listings(2), FakeRegistry(), model_name="m")


def test_logged_artifact_predicts_on_raw_request() -> None:
    registry = FakeRegistry()
    run_training(
        _listings(120),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 40, "max_depth": 3, "verbosity": 0},
        seed=2,
    )
    model = registry.logged
    assert isinstance(model, ConformalModel)

    raw = _listings(5).to_pandas()
    preds = model.predict(raw)
    assert len(preds) == 5
    assert (preds > 0).all()


def test_price_stays_positive_for_a_combination_never_seen_in_training() -> None:
    # Stumps are additive: on raw PLN the two discounts add up to a price
    # below zero for a flat with neither amenity.
    either = pl.col("has_parking") | pl.col("has_balcony")
    both = pl.col("has_parking") & pl.col("has_balcony")
    listings = (
        _listings(240)
        .filter(either)
        .with_columns(price_pln=pl.when(both).then(1_000_000).otherwise(450_000).cast(pl.Int64))
    )
    registry = FakeRegistry()
    run_training(
        listings,
        registry,
        model_name="m",
        estimator_params={"n_estimators": 200, "max_depth": 1, "verbosity": 0},
    )
    assert isinstance(registry.logged, ConformalModel)

    request = _listings(5).with_columns(has_parking=pl.lit(False), has_balcony=pl.lit(False))
    assert (registry.logged.predict(request.to_pandas()) > 0).all()


class _AlwaysTheSamePrice:
    def predict(self, raw: Any) -> np.ndarray[Any, Any]:
        return np.full(len(raw), 300_000.0)

    def half_width(self, price: Any) -> float:
        return 0.0


def test_advice_scores_the_production_model_on_the_candidates_test_rows() -> None:
    registry = FakeRegistry(incumbent=_AlwaysTheSamePrice())
    result = run_training(
        _listings(200),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
    )
    advice = result.recommendation
    assert advice.incumbent is not None
    assert advice.incumbent > 100_000  # measured now, not the 1.0 stored with it
    assert advice.should_promote


class _SlightlyWorse:
    """The wrapped model with every error 10 PLN larger."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self.half_width = model.half_width

    def predict(self, raw: Any) -> np.ndarray[Any, Any]:
        point = self._model.predict(raw)
        return point + 10 * np.where(point >= raw["price_pln"], 1, -1)


def test_small_gain_over_the_production_model_is_not_a_reason_to_promote() -> None:
    registry = FakeRegistry()
    params = {"n_estimators": 80, "max_depth": 3, "verbosity": 0}
    run_training(_listings(200), registry, model_name="m", estimator_params=params)

    barely_worse = FakeRegistry(incumbent=_SlightlyWorse(registry.logged))
    advice = run_training(
        _listings(200), barely_worse, model_name="m", estimator_params=params
    ).recommendation
    assert advice.relative_improvement is not None
    assert 0 < advice.relative_improvement < 0.01
    assert not advice.should_promote


def test_baseline_is_the_citys_median_price_per_metre() -> None:
    train = pl.DataFrame(
        {
            "city": ["radom", "radom", "radom", "lublin"],
            "square_meters": [50.0, 50.0, 50.0, 40.0],
            "price_pln": [500_000, 600_000, 1_000_000, 400_000],  # radom: 12,000 per m2
        }
    )
    test = pl.DataFrame(
        {
            "city": ["radom", "gdynia"],
            "square_meters": [50.0, 100.0],
            "price_pln": [700_000, 900_000],
        }
    )
    # Radom: 600,000 against 700,000. Gdynia is new: all-data median 11,000 per m2.
    assert _baseline(train, test)["baseline_mae"] == pytest.approx((100_000 + 200_000) / 2)


def test_scoring_prices_a_listing_at_its_own_month() -> None:
    early = _listings(160).with_columns(snapshot_month=pl.lit("2023-08"))
    late = early.with_columns(
        id=pl.lit("late-") + pl.col("id"),
        price_pln=(pl.col("price_pln") * 1.5).cast(pl.Int64),
        snapshot_month=pl.lit("2024-06"),
    )
    registry = FakeRegistry()
    run_training(
        pl.concat([early, late]),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
    )
    model = registry.logged
    assert isinstance(model, ConformalModel)

    flats = early.head(40).to_pandas()
    in_august = model.predict(flats)
    as_a_request = model.predict(flats.drop(columns="snapshot_month"))  # priced at the last month
    assert in_august.mean() < 0.85 * as_a_request.mean()
