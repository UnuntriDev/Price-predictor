"""Deployable model bundle: feature pipeline + estimator + interval.

Cloudpickle-friendly so MLflow logs/loads it as one object. Accepts the
raw request columns so serving stays oblivious to feature engineering.
"""

from __future__ import annotations

from typing import Any

import numpy.typing as npt
import polars as pl

from price_predictor.features import FEATURE_COLUMNS, PriceFeaturePipeline

# Raw columns the caller supplies, same as the modelled features.
REQUEST_COLUMNS = FEATURE_COLUMNS


class ConformalModel:
    """Raw request in, price + interval out."""

    def __init__(
        self,
        feature_pipeline: PriceFeaturePipeline,
        estimator: Any,
        interval_ratio: float,
    ) -> None:
        self._feature_pipeline = feature_pipeline
        self._estimator = estimator
        self.interval_ratio = interval_ratio

    def half_width(self, price: float) -> float:
        """Half of the 90% interval around ``price``, in PLN."""
        ratio: float | None = getattr(self, "interval_ratio", None)
        if ratio is None:
            # Versions 1 to 3 were pickled with one width for every price.
            fixed: float = self.__dict__["conformal_q"]
            return fixed
        return ratio * price

    def _features(self, raw: Any) -> Any:
        frame = pl.from_pandas(raw[list(REQUEST_COLUMNS)])
        return self._feature_pipeline.transform(frame).to_pandas()

    def predict(self, raw: Any) -> npt.NDArray[Any]:
        """Point predictions (PLN) for a pandas frame of REQUEST_COLUMNS."""
        predictions: npt.NDArray[Any] = self._estimator.predict(self._features(raw))
        return predictions
