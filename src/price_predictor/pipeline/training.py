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
    build_estimator,
    conformal_ratio,
    regression_metrics,
)

# Two models scored on the same rows still differ by chance. Below this
# gain in MAE the advice is to keep the model that is already serving.
_MIN_IMPROVEMENT = 0.01

# Requests are priced at the latest month, so the advice looks at the last two.
_COMPARED_MONTHS = 2
# On fewer rows the standard error of the gain (resampled by building) is about 1% or more.
_MIN_COMPARED_ROWS = 4_000

# Registered with a version: tells whether its folds can be worked out again.
_SPLIT = "by building, hashed"

# Columns the model uses and the form does not ask for.
FORM_OMITS = (
    "condition",
    "building_material",
    "school_distance_km",
    "clinic_distance_km",
    "post_office_distance_km",
    "kindergarten_distance_km",
    "restaurant_distance_km",
    "college_distance_km",
    "pharmacy_distance_km",
)

_PLACE = pl.concat_str(
    "city",
    (pl.col("latitude") * 1e6).round().cast(pl.Int64),
    (pl.col("longitude") * 1e6).round().cast(pl.Int64),
    separator="|",
)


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
    place = frame.select(_PLACE).to_series()
    _, listing = np.unique(frame["id"].to_numpy(), return_inverse=True)
    _, building = np.unique(place.to_numpy(), return_inverse=True)
    first_building = int(listing.max()) + 1
    nodes = first_building + int(building.max()) + 1
    links = coo_array(
        (np.ones(frame.height, dtype=np.int8), (listing, first_building + building)),
        shape=(nodes, nodes),
    )
    _, component = connected_components(links, directed=False)
    # Named after its smallest place, not numbered: a number would change with
    # every new snapshot. The name still changes when new listings link two
    # groups or add a smaller place to one.
    return pl.DataFrame({"place": place, "component": component[listing]}).select(
        pl.col("place").min().over("component")
    )["place"]


def split_listings(
    frame: pl.DataFrame, test_size: float = 0.2, calibration_size: float = 0.2, seed: int = 42
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split into train, calibration and test by building.

    A building's fold comes from a hash of its label, so most buildings keep
    their fold when data is added. Some move, because new listings link or
    extend groups: 0.7% to 3.0% of the earlier rows after one more month, 2.4%
    to 4.4% after three, depending on the cut-off. An older model has therefore
    seen part of a newer test set; the promotion advice leaves those rows out.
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
    if any(fold.is_empty() for fold in folds):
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
    return ConformalModel(features, estimator, conformal_ratio(estimator, *_xy(calibration)))


def score_model(model: Any, test: pl.DataFrame) -> dict[str, float]:
    """Score any registered version on ``test``, each row at its own month."""
    actual = test["price_pln"].to_numpy().astype(np.float64)
    point = np.asarray(model.predict(test.to_pandas()), dtype=np.float64)
    covered = np.abs(actual - point) <= model.half_width(point)
    # The interval is a share of the estimate; it fits the dearest flats worst.
    dearest = point >= np.quantile(point, 0.9)
    return {
        **regression_metrics(actual, point),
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
    metrics = regression_metrics(
        test["price_pln"].to_numpy().astype(np.float64), estimate.to_series().to_numpy()
    )
    return {f"baseline_{name}": value for name, value in metrics.items()}


def _as_from_form(rows: pl.DataFrame) -> pl.DataFrame:
    """``rows`` as the form would send them."""
    return rows.with_columns(
        pl.lit(None, dtype=rows.schema[column]).alias(column) for column in FORM_OMITS
    )


def _unseen(
    rows: pl.DataFrame, listings: pl.DataFrame, params: dict[str, str]
) -> pl.DataFrame | None:
    """``rows`` without the listings and places the version with ``params`` was fitted on.

    None if its folds cannot be worked out again.
    """
    if params.get("split") != _SPLIT:
        return None
    fitted_on = listings.filter(
        pl.col("snapshot_month") >= params["first_month"],
        pl.col("snapshot_month") <= params["last_month"],
    )
    # Other files than it was fitted on would give other folds.
    if fitted_on.height != int(params["rows"]):
        return None
    train, calibration, _ = split_listings(
        fitted_on,
        float(params["test_size"]),
        float(params["calibration_size"]),
        int(params["seed"]),
    )
    seen = pl.concat([train, calibration]).with_columns(place=_PLACE)
    return (
        rows.with_columns(place=_PLACE)
        .join(seen, on="id", how="anti")
        .join(seen, on="place", how="anti")
        .drop("place")
    )


def _hold(reason: str, candidate_mae: float) -> PromotionRecommendation:
    """Advice when the two models could not be compared."""
    return PromotionRecommendation(
        should_promote=False,
        reason=f"{reason} -> hold; compare the two by hand before promoting",
        candidate=candidate_mae,
        incumbent=None,
        relative_improvement=None,
    )


def _advise(
    registry: ModelRegistry,
    model_name: str,
    stage: ModelStage,
    candidate: ConformalModel,
    candidate_mae: float,
    listings: pl.DataFrame,
    test: pl.DataFrame,
) -> PromotionRecommendation:
    """Compare ``candidate`` with the served model on recent rows neither was fitted on."""
    try:
        served = registry.get_version(model_name, stage)
    except ModelNotFoundError:
        return recommend_promotion(candidate_mae, None)

    months = sorted(listings["snapshot_month"].unique())[-_COMPARED_MONTHS:]
    rows = test.filter(pl.col("snapshot_month").is_in(months))
    unseen = _unseen(rows, listings, served.params)
    if unseen is None:
        note = "(the served model may have seen some of them, which favours it)"
    else:
        rows = unseen
        note = "neither model was fitted on"
    compared = f"{rows.height} test rows from {months[0]} to {months[-1]} {note}"
    if rows.height < _MIN_COMPARED_ROWS:
        return _hold(
            f"{_MIN_COMPARED_ROWS} rows needed to compare, found {compared}", candidate_mae
        )

    # Both scored here: the figures stored with a version come from other rows.
    # Without what the form leaves out, because that is what the served model gets.
    rows = _as_from_form(rows)
    advice = recommend_promotion(
        score_model(candidate, rows)["mae"],
        score_model(registry.load_model(model_name, served.version), rows)["mae"],
        min_relative_improvement=_MIN_IMPROVEMENT,
    )
    return advice.model_copy(
        update={"reason": f"on {compared}, with the form's fields only: {advice.reason}"}
    )


def run_training(
    listings: pl.DataFrame,
    registry: ModelRegistry,
    *,
    model_name: str,
    stage: ModelStage = ModelStage.PRODUCTION,
    estimator_name: str = "xgboost",
    estimator_params: dict[str, Any] | None = None,
    test_size: float = 0.2,
    calibration_size: float = 0.2,
    seed: int = 42,
) -> TrainingRunResult:
    """Train, calibrate, register and compare with the model served at ``stage``."""
    valid = PanderaListingValidator().validate(listings)
    train, calibration, test = split_listings(valid, test_size, calibration_size, seed)
    params = estimator_params or {}

    model = fit_model(train, calibration, estimator_name, params)
    form_metrics = score_model(model, _as_from_form(test))
    metrics = {
        **score_model(model, test),
        **{f"form_{name}": value for name, value in form_metrics.items()},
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
            "split": _SPLIT,
            "test_size": test_size,
            "calibration_size": calibration_size,
            "seed": seed,
            "rows": valid.height,
            "first_month": valid["snapshot_month"].min(),
            "last_month": valid["snapshot_month"].max(),
        },
    )

    try:
        recommendation = _advise(registry, model_name, stage, model, metrics["mae"], valid, test)
    except Exception as exc:
        # The candidate is registered by now, so any failure here (network, a
        # pickle that no longer loads) must not hide its version number.
        recommendation = _hold(f"could not score the served model: {exc!r}", metrics["mae"])
    return TrainingRunResult(metrics=metrics, model_version=version, recommendation=recommendation)
