"""Feature pipeline for the Kaggle dataset (ADR 0014).

fit learns medians and the snapshot months; transform imputes
(numeric→median, bool→False, categorical→"missing") and emits exactly the
modelled columns. Target and ids are dropped to keep leakage out.
"""

from __future__ import annotations

from typing import Self

import polars as pl

from price_predictor.domain import FeatureError

_NUMERIC = (
    "square_meters",
    "rooms",
    "floor",
    "floor_count",
    "build_year",
    "centre_distance_km",
    "poi_count",
    "school_distance_km",
    "clinic_distance_km",
    "post_office_distance_km",
    "kindergarten_distance_km",
    "restaurant_distance_km",
    "college_distance_km",
    "pharmacy_distance_km",
)
CATEGORICAL_COLUMNS = ("city", "property_type", "ownership", "building_material", "condition")
_BOOL = ("has_parking", "has_balcony", "has_elevator", "has_security", "has_storage")

FEATURE_COLUMNS = (*_NUMERIC, *CATEGORICAL_COLUMNS, *_BOOL)
_MISSING = "missing"
# Position of the snapshot month among the training months. Prices rose over
# the snapshots; without it the model returns their average level.
MONTH_FEATURE = "month_idx"


class PriceFeaturePipeline:
    """Median/sentinel imputer + column projector."""

    def __init__(self) -> None:
        self._medians: dict[str, float] = {}
        self._months: dict[str, int] = {}

    def fit(self, frame: pl.DataFrame) -> Self:
        """Learn per-column medians and the order of the snapshot months."""
        self._medians = {
            col: float(frame.select(pl.col(col).cast(pl.Float64).median()).item() or 0.0)
            for col in _NUMERIC
        }
        months: list[str] = (
            frame["snapshot_month"].unique().to_list() if "snapshot_month" in frame.columns else []
        )
        self._months = {month: index for index, month in enumerate(sorted(months))}
        return self

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Impute + project to :data:`FEATURE_COLUMNS` plus the month."""
        if not self._medians:
            msg = "transform called before fit"
            raise FeatureError(msg)
        # Pipelines pickled before the month feature have no ``_months``.
        months: dict[str, int] = getattr(self, "_months", {})
        month: list[pl.Expr] = []
        if months:
            # A request has no snapshot: it is priced at the latest month.
            latest = float(len(months) - 1)
            month = [
                pl.col("snapshot_month")
                .replace_strict(months, default=latest, return_dtype=pl.Float64)
                .alias(MONTH_FEATURE)
                if "snapshot_month" in frame.columns
                else pl.lit(latest).alias(MONTH_FEATURE)
            ]
        # The dataset has no floor 0: the share of listings without a floor
        # falls with the height of the building, as a ground floor would. A 0
        # from a caller is therefore treated as the data records it, as missing.
        # Cast first: a request without a floor arrives as an all-null text column.
        floor = pl.col("floor").cast(pl.Float64)
        frame = frame.with_columns(pl.when(floor >= 1).then(floor).alias("floor"))
        return frame.with_columns(
            *[pl.col(col).cast(pl.Float64).fill_null(self._medians[col]) for col in _NUMERIC],
            *[pl.col(col).cast(pl.Utf8).fill_null(_MISSING) for col in CATEGORICAL_COLUMNS],
            *[
                pl.col(col).cast(pl.Boolean, strict=False).fill_null(value=False).cast(pl.Int8)
                for col in _BOOL
            ],
            *month,
        ).select(*FEATURE_COLUMNS, *([MONTH_FEATURE] if months else []))
