"""Drift CLI: compares listings new in the latest month with those new just before.

Checks the model's features and the price, prints the result and writes
an Evidently HTML report. Exits with 1 when something drifted, so that a
scheduler can alert on it, and with 2 when the check could not run.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import polars as pl

from price_predictor.config import configure_logging, get_settings
from price_predictor.data import load_listings
from price_predictor.domain import MonitoringError, PricePredictorError
from price_predictor.features import FEATURE_COLUMNS
from price_predictor.monitoring.drift import drifted_columns

_COLUMNS = [*FEATURE_COLUMNS, "price_pln"]
# A rise in prices shifts the whole distribution by a little, which the KS
# threshold is built to ignore. Half of the model's typical error is not
# little for the price itself.
_PRICE_SHIFT_THRESHOLD = 0.05
# Against all earlier months, a steadily rising market would always be drift.
_REFERENCE_MONTHS = 3


def _split(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each listing once, at its first snapshot: in the reference months, and in the latest."""
    months = sorted(frame["snapshot_month"].unique().to_list())
    if len(months) < 2:
        msg = "drift needs at least two months of snapshots to compare"
        raise MonitoringError(msg)
    # A month repeats most listings of the one before. Left in, they are
    # compared with themselves and hide whatever changed.
    first_seen = frame.sort("snapshot_month").unique("id", keep="first", maintain_order=True)
    month = pl.col("snapshot_month")
    window = months[-1 - _REFERENCE_MONTHS : -1]
    return first_seen.filter(month.is_in(window)), first_seen.filter(month == months[-1])


def _price_change(reference: pl.DataFrame, current: pl.DataFrame) -> float:
    """Change in the median price per m2, with the mix of cities held fixed."""
    per_m2 = (pl.col("price_pln") / pl.col("square_meters")).median()
    # Change of each city's median, weighted by its reference listings; only cities on both sides.
    cities = (
        reference.group_by("city")
        .agg(before=per_m2, weight=pl.len())
        .join(current.group_by("city").agg(now=per_m2), on="city")
        .drop_nulls()
    )
    if cities.is_empty():
        msg = "no city has a price per m2 both in the reference months and in the latest"
        raise MonitoringError(msg)
    change = pl.col("now") / pl.col("before") - 1
    result: float = cities.select((change * pl.col("weight")).sum() / pl.col("weight").sum()).item()
    return result


def _check() -> int:
    """Print the drift result and write the HTML report."""
    settings = get_settings()
    configure_logging(settings.logging)

    reference, current = _split(load_listings(Path(settings.data_dir) / "raw"))
    checked = reference.select(_COLUMNS), current.select(_COLUMNS)
    drifted = list(drifted_columns(*checked))
    price_shift = _price_change(reference, current)
    if abs(price_shift) >= _PRICE_SHIFT_THRESHOLD and "price_pln" not in drifted:
        drifted.append("price_pln")

    # Both frames are sorted by month.
    months = reference["snapshot_month"]
    sys.stdout.write(
        f"[drift] {current.height} listings new in {current['snapshot_month'][0]} against "
        f"{reference.height} new in {months[0]} to {months[-1]}\n"
        f"[drift] median price per m2 {price_shift:+.1%} (average of the change in each city)\n"
        f"[drift] {len(drifted)} of {len(_COLUMNS)} columns drifted: "
        f"{', '.join(drifted) or 'none'}\n"
    )

    out = Path(settings.artifacts_dir) / "drift_report.html"
    try:
        # Imported here: the check itself works without Evidently.
        from price_predictor.monitoring.evidently_report import write_drift_report

        write_drift_report(*checked, out)
        sys.stdout.write(f"[drift] report: {out}\n")
    except Exception as exc:  # The result above stands without the report.
        sys.stdout.write(f"[drift] no HTML report: {exc}\n")
    return 1 if drifted else 0


def main() -> int:
    """Run the check; 2 if it fails, because Python's own code for a crash is 1."""
    try:
        return _check()
    except PricePredictorError as exc:
        sys.stdout.write(f"[drift] failed: {exc}\n")
    except Exception:
        traceback.print_exc()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
