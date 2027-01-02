"""run_training wires the full flow against a fake registry."""

from __future__ import annotations

import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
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
from price_predictor.pipeline import ConformalModel, run_training, training
from price_predictor.pipeline.training import _baseline, split_listings
from unit.helpers import make_listings


@pytest.fixture(autouse=True)
def _compare_on_any_number_of_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    # The real limit needs thousands of test rows; its own test puts it back.
    monkeypatch.setattr(training, "_MIN_COMPARED_ROWS", 1)


class FakeRegistry:
    """Captures the artifact; serves ``incumbent`` at ``stage``, if given."""

    def __init__(
        self,
        incumbent: object | None = None,
        *,
        stage: ModelStage = ModelStage.PRODUCTION,
        fitted_on: dict[str, str] | None = None,
    ) -> None:
        self.stage = stage
        self._fitted_on = fitted_on or {}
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
        if self._incumbent is None or stage != self.stage:
            raise ModelNotFoundError(f"no model in {stage}")
        # The figure stored with it came from other rows, in its favour.
        return self._version(name, "1", {"mae": 1.0}, self._fitted_on)

    def load_model(self, name: str, version: str) -> object:
        assert version == "1"
        return self._incumbent

    @staticmethod
    def _version(
        name: str, version: str, metrics: dict[str, float], params: dict[str, str] | None = None
    ) -> ModelVersion:
        return ModelVersion(
            name=name,
            version=version,
            stage=ModelStage.NONE,
            run_id="run-1",
            metrics=metrics,
            params=params or {},
            created_at=datetime.now(UTC),
        )


def test_end_to_end_run() -> None:
    registry = FakeRegistry()
    result = run_training(
        make_listings(120),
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
    first_month = make_listings(60)
    listings = pl.concat(
        first_month.with_columns(pl.lit(month).alias("snapshot_month"))
        for month in ("2024-04", "2024-05", "2024-06")
    )
    assert set(_fold_of(listings)) == set(first_month["id"])


def test_flats_in_one_building_stay_in_one_fold() -> None:
    # Flats of one building share every location feature, so a model that
    # saw one of them in training has all but seen the others.
    building = pl.int_range(pl.len()) // 4
    listings = make_listings(200).with_columns(
        city=pl.lit("warszawa"), latitude=52.0 + building * 0.01, longitude=pl.lit(21.0)
    )
    fold = _fold_of(listings)
    per_building = [{fold[f"id-{i}"] for i in range(b * 4, b * 4 + 4)} for b in range(50)]
    assert all(len(folds) == 1 for folds in per_building)
    assert len(set(fold.values())) == 3


def test_listing_seen_at_two_addresses_keeps_both_buildings_together() -> None:
    # 3% of the listings change coordinates between snapshots.
    base = make_listings(120)
    moved = base.with_columns(
        latitude=pl.col("latitude").shift(-1, fill_value=pl.col("latitude").first()),
        longitude=pl.col("longitude").shift(-1, fill_value=pl.col("longitude").first()),
        city=pl.col("city").shift(-1, fill_value=pl.col("city").first()),
    ).filter(pl.int_range(pl.len()) % 2 == 0)
    fold = _fold_of(pl.concat([base, moved]))
    # id-0 was also seen in the building of id-1, id-2 in that of id-3, ...
    assert all(fold[f"id-{i}"] == fold[f"id-{i + 1}"] for i in range(0, 120, 2))


def test_unrelated_new_listings_do_not_move_old_ones_between_folds() -> None:
    # The advice scores the production model on the candidate's test rows.
    # That is fair only if few of those rows were in the older model's training.
    old = make_listings(150)
    new = make_listings(90).with_columns(id=pl.lit("new-") + pl.col("id"))
    before = _fold_of(old)
    after = _fold_of(pl.concat([old, new]))
    assert {listing: after[listing] for listing in before} == before


def test_split_too_small_raises() -> None:
    with pytest.raises(TrainingError, match="cannot split"):
        run_training(make_listings(2), FakeRegistry(), model_name="m")


def test_logged_artifact_predicts_on_raw_request() -> None:
    registry = FakeRegistry()
    run_training(
        make_listings(120),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 40, "max_depth": 3, "verbosity": 0},
        seed=2,
    )
    model = registry.logged
    assert isinstance(model, ConformalModel)

    raw = make_listings(5).to_pandas()
    preds = model.predict(raw)
    assert len(preds) == 5
    assert (preds > 0).all()


def test_price_stays_positive_for_a_combination_never_seen_in_training() -> None:
    # Stumps are additive: on raw PLN the two discounts add up to a price
    # below zero for a flat with neither amenity.
    either = pl.col("has_parking") | pl.col("has_balcony")
    both = pl.col("has_parking") & pl.col("has_balcony")
    listings = (
        make_listings(240)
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

    request = make_listings(5).with_columns(has_parking=pl.lit(False), has_balcony=pl.lit(False))
    assert (registry.logged.predict(request.to_pandas()) > 0).all()


class _AlwaysTheSamePrice:
    def predict(self, raw: Any) -> np.ndarray[Any, Any]:
        return np.full(len(raw), 300_000.0)

    def half_width(self, price: Any, raw: Any) -> float:
        return 0.0


def test_advice_scores_the_production_model_on_the_candidates_test_rows() -> None:
    registry = FakeRegistry(incumbent=_AlwaysTheSamePrice())
    result = run_training(
        make_listings(200),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
    )
    advice = result.recommendation
    assert advice.incumbent is not None
    assert advice.incumbent > 100_000  # measured now, not the 1.0 stored with it
    assert advice.should_promote


class _BrokenIncumbentRegistry(FakeRegistry):
    def load_model(self, name: str, version: str) -> object:
        raise ConnectionError("artifact store is down")


def test_run_survives_a_production_model_that_cannot_be_loaded() -> None:
    # The candidate is registered by then: a crash would hide its version number.
    registry = _BrokenIncumbentRegistry(incumbent=object())
    result = run_training(
        make_listings(120),
        registry,
        model_name="m",
        estimator_params={"n_estimators": 20, "max_depth": 3, "verbosity": 0},
    )
    assert result.model_version.version == "2"
    assert result.metrics == registry.metrics
    advice = result.recommendation
    assert not advice.should_promote
    assert advice.incumbent is None
    assert "artifact store is down" in advice.reason


class _KnowsThePrice:
    def predict(self, raw: Any) -> np.ndarray[Any, Any]:
        return raw["price_pln"].to_numpy().astype(np.float64)

    def half_width(self, price: Any, raw: Any) -> float:
        return 0.0


@pytest.mark.parametrize(
    ("registry", "verdict"),
    [
        (FakeRegistry(), "promote"),
        (FakeRegistry(incumbent=_KnowsThePrice()), "hold"),
        (FakeRegistry(incumbent=_KnowsThePrice(), stage=ModelStage.STAGING), "hold"),
        (_BrokenIncumbentRegistry(incumbent=object()), "hold"),
    ],
    ids=[
        "first model",
        "worse than production",
        "worse than the served staging model",
        "production model cannot be loaded",
    ],
)
def test_train_script_ends_with_the_verdict(
    registry: FakeRegistry,
    verdict: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The script once ended every run with the bare promote command.
    monkeypatch.setattr("price_predictor.data.load_listings", lambda _: make_listings(120))
    monkeypatch.setattr("price_predictor.registry.MLflowModelRegistry", lambda _: registry)
    monkeypatch.setattr("price_predictor.config.configure_logging", lambda _: None)
    monkeypatch.setenv("PP_API__MODEL_STAGE", registry.stage)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(Path(__file__).parents[3] / "scripts" / "train.py"), run_name="__main__")
    assert stop.value.code == 0
    reason, last = capsys.readouterr().out.splitlines()[-2:]
    assert f"-> {verdict}" in reason
    assert f"advice: {verdict}" in last
    assert "VERSION=2" in last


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
    run_training(make_listings(200), registry, model_name="m", estimator_params=params)

    barely_worse = FakeRegistry(incumbent=_SlightlyWorse(registry.logged))
    advice = run_training(
        make_listings(200), barely_worse, model_name="m", estimator_params=params
    ).recommendation
    assert advice.relative_improvement is not None
    assert 0 < advice.relative_improvement < 0.01
    assert not advice.should_promote


class _RemembersItsRows:
    """Exact on the rows it was fitted on, useless elsewhere; keeps what it was asked."""

    def __init__(self, fitted_on: pl.DataFrame) -> None:
        self._ids = set(fitted_on["id"])
        self.asked = pl.DataFrame()

    def predict(self, raw: Any) -> np.ndarray[Any, Any]:
        self.asked = pl.from_pandas(raw)
        return np.where(raw["id"].isin(self._ids), raw["price_pln"], 5_000_000.0)

    def half_width(self, price: Any, raw: Any) -> float:
        return 0.0


def _places(frame: pl.DataFrame) -> list[tuple[Any, ...]]:
    return frame.select("city", "latitude", "longitude").rows()


def test_advice_leaves_out_rows_the_served_model_was_fitted_on() -> None:
    # Buildings change fold when months are added. Scored on rows it had seen,
    # the older model once turned a gain of 2.5% into 0.2%. Another seed moves
    # most buildings at once.
    old = make_listings(600).with_columns(
        snapshot_month=pl.Series(["2024-03", "2024-04", "2024-05"] * 200)
    )
    # Half are new flats in buildings of ``old``, a quarter are new flats
    # elsewhere, and a quarter are old listings seen at another address.
    row = pl.int_range(pl.len())
    new = make_listings(600).with_columns(
        id=pl.when(row % 4 == 1).then("id").otherwise(pl.lit("new-") + pl.col("id")),
        latitude=pl.col("latitude") + 0.01 * (row % 2),
        snapshot_month=pl.lit("2024-06"),
    )
    # A month from before ``old``, at addresses that put its buildings in other folds.
    earlier = old.with_columns(pl.col("latitude") - 0.01, snapshot_month=pl.lit("2024-02"))
    listings = pl.concat([earlier, old, new])
    small = {"n_estimators": 20, "max_depth": 3, "verbosity": 0}
    first = FakeRegistry()
    run_training(
        old,
        first,
        model_name="m",
        estimator_params=small,
        test_size=0.3,
        calibration_size=0.1,
        seed=7,
    )
    fitted_on = pl.concat(split_listings(old, 0.3, 0.1, seed=7)[:2])
    served = _RemembersItsRows(fitted_on)
    # MLflow gives every parameter back as text.
    params = {name: str(value) for name, value in first.params.items()}

    advice = run_training(
        listings,
        FakeRegistry(incumbent=served, fitted_on=params),
        model_name="m",
        estimator_params=small,
    ).recommendation

    ids, places = set(fitted_on["id"]), set(_places(fitted_on))
    test = split_listings(listings)[2].filter(pl.col("snapshot_month") >= "2024-05")
    unseen = [
        listing
        for listing, place in zip(test["id"], _places(test), strict=True)
        if listing not in ids and place not in places
    ]
    assert 0 < len(unseen) < test.height
    assert sorted(served.asked["id"]) == sorted(unseen)
    # Requests come from the form, so the models are compared without what it omits.
    assert served.asked["condition"].null_count() == len(unseen)
    assert advice.should_promote
    assert f"{len(unseen)} test rows" in advice.reason


@pytest.mark.parametrize(
    "fitted_on",
    [
        pytest.param({}, id="registered-before-the-split-by-building"),
        pytest.param(
            {
                "split": "by building, hashed",
                "first_month": "2024-04",
                "last_month": "2024-05",
                "rows": "401",  # today's files have 400
                "seed": "42",
                "test_size": "0.2",
                "calibration_size": "0.2",
            },
            id="files-changed-since",
        ),
    ],
)
def test_advice_says_when_the_served_model_may_have_seen_the_rows(
    fitted_on: dict[str, str],
) -> None:
    listings = make_listings(600).with_columns(
        snapshot_month=pl.Series(["2024-04", "2024-05", "2024-06"] * 200)
    )
    served = _RemembersItsRows(listings.clear())
    advice = run_training(
        listings,
        FakeRegistry(incumbent=served, fitted_on=fitted_on),
        model_name="m",
        estimator_params={"n_estimators": 20, "max_depth": 3, "verbosity": 0},
    ).recommendation
    test = split_listings(listings)[2].filter(pl.col("snapshot_month") >= "2024-05")
    assert set(served.asked["id"]) == set(test["id"])
    assert advice.incumbent is not None
    assert "may have seen" in advice.reason


def test_too_few_rows_to_compare_is_a_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(training, "_MIN_COMPARED_ROWS", 1_000)
    advice = run_training(
        make_listings(200),
        FakeRegistry(incumbent=_AlwaysTheSamePrice()),
        model_name="m",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
    ).recommendation
    assert not advice.should_promote
    assert advice.incumbent is None


def test_form_metrics_score_flats_without_what_the_form_leaves_out() -> None:
    # The condition doubles the price, and the form does not ask for it.
    listings = make_listings(400).with_columns(
        price_pln=pl.when(pl.col("condition") == "premium")
        .then(pl.col("price_pln") * 2)
        .otherwise("price_pln")
    )
    registry = FakeRegistry()
    metrics = run_training(
        listings,
        registry,
        model_name="m",
        estimator_params={"n_estimators": 80, "max_depth": 3, "verbosity": 0},
    ).metrics
    assert metrics["form_mae"] > 1.5 * metrics["mae"]
    # Its interval is sized on such flats too. One ratio for all covered too few of them.
    assert metrics["form_interval_ratio"] > 1.5 * metrics["interval_ratio"]
    assert metrics["form_interval_coverage"] > 0.8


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
    early = make_listings(160).with_columns(snapshot_month=pl.lit("2023-08"))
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
