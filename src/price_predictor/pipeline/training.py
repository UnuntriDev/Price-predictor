"""End-to-end training: validate → split → fit → calibrate → register.

Listings frame and registry are injected, so the same function runs under a
fake registry in tests and against MLflow in prod.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from price_predictor.data import PanderaListingValidator
from price_predictor.domain import ModelNotFoundError, ModelStage, TrainingError
from price_predictor.domain.model_version import ModelVersion
from price_predictor.features import CATEGORICAL_COLUMNS, PriceFeaturePipeline
from price_predictor.pipeline.artifact import ConformalModel
from price_predictor.registry.ports import ModelRegistry
from price_predictor.registry.promotion import (
    PromotionRecommendation,
    recommend_promotion,
)
from price_predictor.training import (
    ConformalRegressor,
    RegressionEvaluator,
    build_estimator,
)

# Two models scored on the same rows still differ by chance. Below this
# gain in MAE the advice is to keep the model that is already serving.
_MIN_IMPROVEMENT = 0.01


class TrainingRunResult(BaseModel):
    """Output of :func:`run_training`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metrics: dict[str, float]
    model_version: ModelVersion
    recommendation: PromotionRecommendation


def _buildings(frame: pl.DataFrame) -> pl.Series:
    """One label per row; rows that share a listing id or coordinates get the same one.

    Flats of one building share every location feature, and a listing keeps
    its id across the monthly snapshots. Either link, across the split,
    lets the model score rows it has all but seen.
    """
    place = frame.select(
        pl.concat_str(
            "city",
            (pl.col("latitude") * 1e6).round().cast(pl.Int64),
            (pl.col("longitude") * 1e6).round().cast(pl.Int64),
            separator="|",
        )
    ).to_series()
    _, listing = np.unique(frame["id"].to_numpy(), return_inverse=True)
    _, building = np.unique(place.to_numpy(), return_inverse=True)
    first_building = int(listing.max()) + 1
    nodes = first_building + int(building.max()) + 1
    links = coo_array(
        (np.ones(frame.height, dtype=np.int8), (listing, first_building + building)),
        shape=(nodes, nodes),
    )
    _, component = connected_components(links, directed=False)
    # Named after one of its buildings, not numbered: a number would change
    # with every new snapshot and reshuffle the split.
    return pl.DataFrame({"place": place, "component": component[listing]}).select(
        pl.col("place").min().over("component")
    )["place"]


def split_listings(
    frame: pl.DataFrame, test_size: float = 0.2, calibration_size: float = 0.2, seed: int = 42
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split into train, calibration and test by building.

    A building's fold comes from a hash of its label, so data added later
    moves no building to another fold. A model trained on the older data
    has therefore never seen the test rows of a newer split.
    """
    if frame.is_empty():
        msg = "cannot split an empty frame"
        raise TrainingError(msg)
    building = _buildings(frame)
    position = building.replace_strict(
        {
            label: int.from_bytes(hashlib.sha256(f"{seed}:{label}".encode()).digest()[:8]) / 2**64
            for label in building.unique()
        },
        return_dtype=pl.Float64,
    )
    in_test = position < test_size
    in_calibration = ~in_test & (position < test_size + calibration_size)
    folds = (
        frame.filter(~(in_test | in_calibration)),
        frame.filter(in_calibration),
        frame.filter(in_test),
    )
    wanted = (1.0 - test_size - calibration_size, calibration_size, test_size)
    if any(fold.is_empty() for fold, share in zip(folds, wanted, strict=True) if share > 0):
        msg = f"cannot split {building.n_unique()} buildings into train/cal/test with given sizes"
        raise TrainingError(msg)
    return folds


def fit_model(
    train: pl.DataFrame,
    calibration: pl.DataFrame,
    estimator_name: str,
    estimator_params: dict[str, Any],
) -> ConformalModel:
    """Fit on ``train``, size the interval on ``calibration``."""
    features = PriceFeaturePipeline().fit(train)

    def _xy(frame: pl.DataFrame) -> tuple[Any, Any]:
        x = features.transform(frame).to_pandas()
        y = frame["price_pln"].to_numpy().astype(np.float64)
        return x, y

    # Fitted on the log of the price: on raw PLN the trees can add up to a
    # price below zero for a combination they never saw.
    estimator = TransformedTargetRegressor(
        regressor=Pipeline(
            [
                (
                    "prep",
                    ColumnTransformer(
                        [
                            (
                                "cat",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                list(CATEGORICAL_COLUMNS),
                            )
                        ],
                        remainder="passthrough",
                    ),
                ),
                ("model", build_estimator(estimator_name, estimator_params)),
            ]
        ),
        func=np.log,
        inverse_func=np.exp,
    )
    estimator.fit(*_xy(train))
    conformal = ConformalRegressor(estimator).calibrate(*_xy(calibration))
    return ConformalModel(features, estimator, conformal.ratio)


def score_model(model: Any, test: pl.DataFrame) -> dict[str, float]:
    """Score any registered version on ``test``, each row at its own month."""
    actual = test["price_pln"].to_numpy().astype(np.float64)
    point = np.asarray(model.predict(test.to_pandas()), dtype=np.float64)
    report = RegressionEvaluator().evaluate(pl.Series("y", actual), pl.Series("p", point))
    covered = np.abs(actual - point) <= model.half_width(point)
    # The interval is a share of the estimate; it fits the dearest flats worst.
    dearest = point >= np.quantile(point, 0.9)
    return {
        **report.as_metrics(),
        "bias": float(np.mean(point - actual)),
        "interval_coverage": float(covered.mean()),
        "interval_coverage_top_decile": float(covered[dearest].mean()),
    }


def _baseline(train: pl.DataFrame, test: pl.DataFrame) -> dict[str, float]:
    """Median price per m² in the city times the area: what the model has to beat."""
    per_m2 = pl.col("price_pln") / pl.col("square_meters")
    by_city = train.group_by("city").agg(per_m2.median().alias("per_m2"))
    estimate = test.join(by_city, on="city", how="left").select(
        pl.col("per_m2").fill_null(train.select(per_m2.median()).item()) * pl.col("square_meters")
    )
    report = RegressionEvaluator().evaluate(test["price_pln"], estimate.to_series())
    return {f"baseline_{name}": value for name, value in report.as_metrics().items()}


def _score_incumbent(
    registry: ModelRegistry, model_name: str, test: pl.DataFrame
) -> dict[str, float] | None:
    try:
        incumbent = registry.get_version(model_name, ModelStage.PRODUCTION)
    except ModelNotFoundError:
        return None
    # Scored again on the candidate's test rows: the figures stored with a
    # version come from the rows of its own run, which may be other rows.
    return score_model(registry.load_model(model_name, incumbent.version), test)


def run_training(
    listings: pl.DataFrame,
    registry: ModelRegistry,
    *,
    model_name: str,
    estimator_name: str = "xgboost",
    estimator_params: dict[str, Any] | None = None,
    test_size: float = 0.2,
    calibration_size: float = 0.2,
    seed: int = 42,
    primary_metric: str = "mae",
) -> TrainingRunResult:
    """Train, calibrate, register and recommend in one call."""
    valid = PanderaListingValidator().validate(listings)
    train, calibration, test = split_listings(valid, test_size, calibration_size, seed)
    params = estimator_params or {}

    model = fit_model(train, calibration, estimator_name, params)
    metrics = {
        **score_model(model, test),
        "interval_ratio": model.interval_ratio,
        **_baseline(train, test),
    }
    version = registry.log_and_register(
        model,
        model_name,
        metrics,
        {
            "algorithm": estimator_name,
            **params,
            "target": "log(price_pln)",
            "split": "by building, hashed",
            "test_size": test_size,
            "calibration_size": calibration_size,
            "seed": seed,
            "rows": valid.height,
            "first_month": valid["snapshot_month"].min(),
            "last_month": valid["snapshot_month"].max(),
        },
    )

    recommendation = recommend_promotion(
        metrics,
        _score_incumbent(registry, model_name, test),
        primary=primary_metric,
        min_relative_improvement=_MIN_IMPROVEMENT,
    )
    return TrainingRunResult(metrics=metrics, model_version=version, recommendation=recommendation)
