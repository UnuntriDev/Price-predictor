"""End-to-end training: validate → split → fit → calibrate → register.

Listings frame and registry are injected, so the same function runs under a
fake registry in tests and against MLflow in prod.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from price_predictor.data import PanderaListingValidator
from price_predictor.domain import ModelNotFoundError, ModelStage, TrainingError
from price_predictor.domain.model_version import ModelVersion
from price_predictor.features import PriceFeaturePipeline
from price_predictor.pipeline.artifact import ConformalModel
from price_predictor.registry.ports import ModelRegistry
from price_predictor.registry.promotion import (
    PromotionRecommendation,
    recommend_promotion,
)
from price_predictor.training import (
    ConformalRegressor,
    RegressionEvaluator,
    RegressionReport,
    build_estimator,
)

_CATEGORICAL = ["city", "property_type", "ownership", "building_material", "condition"]


class TrainingRunResult(BaseModel):
    """Output of :func:`run_training`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    report: RegressionReport
    model_version: ModelVersion
    recommendation: PromotionRecommendation
    interval_ratio: float
    interval_coverage: float


def _split(
    frame: pl.DataFrame, test_size: float, calibration_size: float, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split by listing id: monthly snapshots repeat the same apartment."""
    ids = frame["id"].unique().sort()
    n = ids.len()
    n_test = round(n * test_size)
    n_cal = round(n * calibration_size)
    if min(n - n_test - n_cal, n_cal, n_test) <= 0:
        msg = f"cannot split {n} listings into train/cal/test with given sizes"
        raise TrainingError(msg)
    order = np.random.default_rng(seed).permutation(n)
    test_ids = ids[order[:n_test]]
    cal_ids = ids[order[n_test : n_test + n_cal]]
    in_test = frame["id"].is_in(test_ids.implode())
    in_cal = frame["id"].is_in(cal_ids.implode())
    return frame.filter(~(in_test | in_cal)), frame.filter(in_cal), frame.filter(in_test)


def run_training(
    listings: pl.DataFrame,
    registry: ModelRegistry,
    *,
    model_name: str,
    estimator_name: str = "xgboost",
    estimator_params: dict[str, Any] | None = None,
    alpha: float = 0.1,
    test_size: float = 0.2,
    calibration_size: float = 0.2,
    seed: int = 42,
    primary_metric: str = "mae",
) -> TrainingRunResult:
    """Train, calibrate, register and recommend in one call."""
    valid = PanderaListingValidator().validate(listings)
    train_df, cal_df, test_df = _split(valid, test_size, calibration_size, seed)

    features = PriceFeaturePipeline().fit(train_df)

    def _xy(frame: pl.DataFrame) -> tuple[Any, Any]:
        x = features.transform(frame).to_pandas()
        y = frame["price_pln"].to_numpy().astype(np.float64)
        return x, y

    x_train, y_train = _xy(train_df)
    x_cal, y_cal = _xy(cal_df)
    x_test, y_test = _xy(test_df)

    estimator = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            _CATEGORICAL,
                        )
                    ],
                    remainder="passthrough",
                ),
            ),
            ("model", build_estimator(estimator_name, estimator_params or {})),
        ]
    )
    estimator.fit(x_train, y_train)

    conformal = ConformalRegressor(estimator, alpha=alpha).calibrate(x_cal, y_cal)
    predicted = conformal.predict(x_test)
    report = RegressionEvaluator().evaluate(pl.Series("y", y_test), pl.Series("p", predicted.point))
    covered = (y_test >= predicted.lower) & (y_test <= predicted.upper)
    metrics = {
        **report.as_metrics(),
        "interval_ratio": conformal.ratio,
        "interval_coverage": float(covered.mean()),
    }

    artifact = ConformalModel(features, estimator, conformal.ratio)
    version = registry.log_and_register(artifact, model_name, metrics)

    try:
        incumbent = registry.get_version(model_name, ModelStage.PRODUCTION)
        incumbent_metrics: dict[str, float] | None = (
            incumbent.metrics if primary_metric in incumbent.metrics else None
        )
    except ModelNotFoundError:
        incumbent_metrics = None

    recommendation = recommend_promotion(metrics, incumbent_metrics, primary=primary_metric)
    return TrainingRunResult(
        report=report,
        model_version=version,
        recommendation=recommendation,
        interval_ratio=metrics["interval_ratio"],
        interval_coverage=metrics["interval_coverage"],
    )
