"""Kaggle loader normalisation."""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from price_predictor.data import PanderaListingValidator, load_listings
from price_predictor.data.schemas import RawListingSchema
from price_predictor.domain import DataError

_FIXTURES = Path(__file__).parent / "fixtures"


def test_loader_merges_sales_and_ignores_rent() -> None:
    frame = load_listings(_FIXTURES)
    assert frame.height == 100  # 60 + 40, rent file excluded
    assert list(frame.columns) == list(RawListingSchema.to_schema().columns)
    assert set(frame["snapshot_month"].unique()) == {"2023-08", "2024-06"}
    assert frame["has_parking"].dtype == pl.Boolean
    assert "RENT-should-be-ignored" not in frame["id"].to_list()


def test_loader_output_satisfies_schema() -> None:
    frame = load_listings(_FIXTURES)
    validated = PanderaListingValidator().validate(frame)
    assert validated.height == 100


def test_loader_raises_without_sale_files(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="no apartments_pl"):
        load_listings(tmp_path)


def _copy_with_broken_june(raw_dir: Path, column: str, header: str, value: str | None) -> None:
    """Copy the sale fixtures; in June rename ``column``, or give it one ``value`` in all rows."""
    for path in _FIXTURES.glob("apartments_pl_*.csv"):
        shutil.copy(path, raw_dir)
    june = pl.read_csv(_FIXTURES / "apartments_pl_2024_06.csv", infer_schema=False)
    if value is not None:
        june = june.with_columns(pl.lit(value or None, dtype=pl.String).alias(column))
    june.rename({column: header}).write_csv(raw_dir / "apartments_pl_2024_06.csv")


def test_column_empty_for_a_whole_month_loads_as_missing(tmp_path: Path) -> None:
    _copy_with_broken_june(tmp_path, "collegeDistance", "collegeDistance", "")
    june = load_listings(tmp_path).filter(pl.col("snapshot_month") == "2024-06")
    assert june.height == 40
    assert june["college_distance_km"].null_count() == 40


@pytest.mark.parametrize(
    ("column", "name"), [("price", "price_pln"), ("centreDistance", "centre_distance_km")]
)
def test_number_written_as_nan_is_missing(column: str, name: str, tmp_path: Path) -> None:
    # As a number, one NaN hid any change in its column from the drift job.
    _copy_with_broken_june(tmp_path, column, column, "nan")
    june = load_listings(tmp_path).filter(pl.col("snapshot_month") == "2024-06")
    assert june[name].null_count() == 40


def test_price_with_a_decimal_point_is_still_a_whole_price(tmp_path: Path) -> None:
    # pandas writes whole numbers like this once a column has had a missing value.
    _copy_with_broken_june(tmp_path, "price", "price", "500000.0")
    june = (
        PanderaListingValidator()
        .validate(load_listings(tmp_path))
        .filter(pl.col("snapshot_month") == "2024-06")
    )
    assert june["price_pln"].to_list() == [500_000] * 40
    assert june["price_pln"].dtype == pl.Int64


@pytest.mark.parametrize(
    ("column", "header", "value"),
    [
        pytest.param("price", "cena", None, id="renamed"),
        pytest.param("squareMeters", "squareMeters", "brak", id="text-in-a-number-column"),
    ],
)
def test_unreadable_month_names_the_file_and_the_column(
    column: str, header: str, value: str | None, tmp_path: Path
) -> None:
    _copy_with_broken_june(tmp_path, column, header, value)
    with pytest.raises(DataError, match=f"2024_06.*{column}"):
        load_listings(tmp_path)


def test_month_without_rows_is_an_error_not_a_missing_month(tmp_path: Path) -> None:
    # Without the check the drift job compares the month before and reports no drift.
    _copy_with_broken_june(tmp_path, "price", "price", None)
    june = tmp_path / "apartments_pl_2024_06.csv"
    june.write_text(june.read_text(encoding="utf-8").partition("\n")[0] + "\n", encoding="utf-8")
    with pytest.raises(DataError, match="2024_06"):
        load_listings(tmp_path)


def test_file_the_system_will_not_open_is_a_data_error(tmp_path: Path) -> None:
    # Any other exception ends the drift job with 1, its code for drift.
    (tmp_path / "apartments_pl_2024_06.csv").mkdir()
    with pytest.raises(DataError, match="2024_06"):
        load_listings(tmp_path)
