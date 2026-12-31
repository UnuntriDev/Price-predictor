"""Merge Kaggle sale CSVs into one Polars DataFrame.

Renames camelCase→snake, casts yes/no→bool, stamps ``snapshot_month``
from the filename. Rent files are skipped. Output matches
:class:`RawListingSchema`.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from price_predictor.domain import DataError

_SALE_FILE = re.compile(r"^apartments_pl_(\d{4})_(\d{2})\.csv$")

_RENAME = {
    "id": "id",
    "city": "city",
    "type": "property_type",
    "squareMeters": "square_meters",
    "rooms": "rooms",
    "floor": "floor",
    "floorCount": "floor_count",
    "buildYear": "build_year",
    "latitude": "latitude",
    "longitude": "longitude",
    "centreDistance": "centre_distance_km",
    "poiCount": "poi_count",
    "schoolDistance": "school_distance_km",
    "clinicDistance": "clinic_distance_km",
    "postOfficeDistance": "post_office_distance_km",
    "kindergartenDistance": "kindergarten_distance_km",
    "restaurantDistance": "restaurant_distance_km",
    "collegeDistance": "college_distance_km",
    "pharmacyDistance": "pharmacy_distance_km",
    "ownership": "ownership",
    "buildingMaterial": "building_material",
    "condition": "condition",
    "hasParkingSpace": "has_parking",
    "hasBalcony": "has_balcony",
    "hasElevator": "has_elevator",
    "hasSecurity": "has_security",
    "hasStorageRoom": "has_storage",
    "price": "price_pln",
}

_BOOL_COLUMNS = (
    "has_parking",
    "has_balcony",
    "has_elevator",
    "has_security",
    "has_storage",
)
_TEXT_COLUMNS = (
    "id",
    "city",
    "property_type",
    "ownership",
    "building_material",
    "condition",
    *_BOOL_COLUMNS,
)
# Given, not inferred: a column that is empty for a whole month would be read as text.
# Whole numbers too are read as floats, since a file may say 500000.0; validation casts them.
_CSV_TYPES = {
    source: pl.String if name in _TEXT_COLUMNS else pl.Float64 for source, name in _RENAME.items()
}


def _yes_no_to_bool(column: str) -> pl.Expr:
    return (
        pl.when(pl.col(column).str.to_lowercase() == "yes")
        .then(pl.lit(value=True))
        .when(pl.col(column).str.to_lowercase() == "no")
        .then(pl.lit(value=False))
        .otherwise(None)
        .alias(column)
    )


def load_listings(raw_dir: Path) -> pl.DataFrame:
    """Stack every ``apartments_pl_YYYY_MM.csv`` under ``raw_dir``.

    Raises ``DataError`` when a file cannot be read as listings.
    """
    frames: list[pl.DataFrame] = []
    for path in sorted(raw_dir.glob("apartments_pl_*.csv")):
        match = _SALE_FILE.match(path.name)
        if match is None:
            continue
        year, month = match.groups()
        try:
            frame = (
                pl.read_csv(path, schema_overrides=_CSV_TYPES, null_values=[""])
                .rename(_RENAME)
                .with_columns(
                    *[_yes_no_to_bool(col) for col in _BOOL_COLUMNS],
                    # A price written as "nan" is missing, not a number.
                    pl.col("price_pln").fill_nan(None),
                    pl.lit(f"{year}-{month}").alias("snapshot_month"),
                )
                .select(*_RENAME.values(), "snapshot_month")
            )
        except (OSError, pl.exceptions.PolarsError) as exc:
            # Polars adds a query plan and advice after the first line.
            msg = f"cannot read {path.name}: {str(exc).partition('\n')[0]}"
            raise DataError(msg) from exc
        if frame.is_empty():
            msg = f"{path.name} has no listings"
            raise DataError(msg)
        frames.append(frame)

    if not frames:
        msg = f"no apartments_pl_*.csv sale files found in {raw_dir}; run `make data` first"
        raise DataError(msg)
    return pl.concat(frames, how="vertical")
