"""Deployable model bundle: feature pipeline + estimator + interval.

Cloudpickle-friendly so MLflow logs/loads it as one object. Accepts the
raw request columns and runs the feature pipeline itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from price_predictor.features import FEATURE_COLUMNS, PriceFeaturePipeline

# Raw columns the caller supplies, same as the modelled features.
REQUEST_COLUMNS = FEATURE_COLUMNS

_AMENITY_DISTANCES = (
    "school_distance_km",
    "clinic_distance_km",
    "post_office_distance_km",
    "kindergarten_distance_km",
    "restaurant_distance_km",
    "college_distance_km",
    "pharmacy_distance_km",
)
# Columns the model uses and the form does not ask for.
FORM_OMITS = ("condition", "building_material", *_AMENITY_DISTANCES)


class ConformalModel:
    """Raw request in, price + interval out."""

    def __init__(
        self,
        feature_pipeline: PriceFeaturePipeline,
        estimator: Any,
        interval_ratio: float,
        form_interval_ratio: float,
    ) -> None:
        self._feature_pipeline = feature_pipeline
        self._estimator = estimator
        self.interval_ratio = interval_ratio
        self.form_interval_ratio = form_interval_ratio

    def half_width(self, price: npt.NDArray[np.float64], raw: Any) -> npt.NDArray[np.float64]:
        """Half of the 90% interval around each ``price``, in PLN.

        Wider for the rows of ``raw`` where any distance to an amenity is
        missing: of what the form leaves out, the distances matter most.
        """
        ratio: float | None = getattr(self, "interval_ratio", None)
        if ratio is None:
            # Versions 1 to 3 were pickled with one width for every price.
            return np.full(len(price), self.__dict__["conformal_q"], dtype=np.float64)
        # Version 4 was pickled with one ratio for every request.
        form_ratio: float = getattr(self, "form_interval_ratio", ratio)
        incomplete = raw[list(_AMENITY_DISTANCES)].isna().any(axis=1).to_numpy()
        return np.where(incomplete, form_ratio, ratio) * price

    def _features(self, raw: Any) -> Any:
        # A request has no month and is priced at the latest one. Rows of a
        # test set have theirs, and scoring must not move them in time.
        columns = list(REQUEST_COLUMNS)
        if "snapshot_month" in raw.columns:
            columns.append("snapshot_month")
        return self._feature_pipeline.transform(pl.from_pandas(raw[columns])).to_pandas()

    def predict(self, raw: Any) -> npt.NDArray[Any]:
        """Point predictions (PLN) for a pandas frame that has REQUEST_COLUMNS."""
        predictions: npt.NDArray[Any] = self._estimator.predict(self._features(raw))
        return predictions
