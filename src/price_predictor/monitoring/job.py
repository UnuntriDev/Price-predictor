"""Drift CLI: compares listings new in the latest month with earlier ones.

Checks the model's features and the price, prints the result and writes
an Evidently HTML report. Exits with 1 when something drifted, so that a
scheduler can alert on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from price_predictor.config import configure_logging, get_settings
from price_predictor.data import load_listings
from price_predictor.domain import MonitoringError, PricePredictorError
from price_predictor.features import FEATURE_COLUMNS
from price_predictor.monitoring.drift import StatisticalDriftDetector
from price_predictor.monitoring.evidently_report import EvidentlyReportGenerator

_COLUMNS = [*FEATURE_COLUMNS, "price_pln"]
# A rise in prices shifts the whole distribution by a little, which the KS
# threshold is built to ignore. Half of the model's typical error is not
# little for the price itself.
_PRICE_SHIFT_THRESHOLD = 0.05


def _split(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each listing once, at its first snapshot: before the latest month, and in it."""
    months = sorted(frame["snapshot_month"].unique().to_list())
    if len(months) < 2:
        msg = "drift needs at least two months of snapshots to compare"
        raise MonitoringError(msg)
    # A month repeats most listings of the one before. Left in, they are
    # compared with themselves and hide whatever changed.
    first_seen = frame.sort("snapshot_month").unique("id", keep="first", maintain_order=True)
    latest = pl.col("snapshot_month") == months[-1]
    return first_seen.filter(~latest), first_seen.filter(latest)


def main() -> int:
    """Print the drift result and write the HTML report."""
    settings = get_settings()
    configure_logging(settings.logging)
    raw_dir = Path(settings.data_dir) / "raw"

    try:
        reference, current = (
            part.select(_COLUMNS) for part in _split(load_listings(raw_dir).collect())
        )
        drifted = list(
            StatisticalDriftDetector(
                p_value_threshold=settings.monitoring.drift_p_value_threshold
            ).detect(reference, current)
        )
        median = pl.col("price_pln").median()
        before: float = reference.select(median).item()
        now: float = current.select(median).item()
        price_shift = now / before - 1
        if abs(price_shift) >= _PRICE_SHIFT_THRESHOLD and "price_pln" not in drifted:
            drifted.append("price_pln")

        out = Path(settings.artifacts_dir) / "drift_report.html"
        EvidentlyReportGenerator().generate(reference, current, out)
    except PricePredictorError as exc:
        sys.stdout.write(f"[drift] failed: {exc}\n")
        return 2

    sys.stdout.write(
        f"[drift] {current.height} new listings against {reference.height} earlier ones\n"
        f"[drift] median price {before:,.0f} -> {now:,.0f} PLN ({price_shift:+.1%})\n"
        f"[drift] {len(drifted)} of {len(_COLUMNS)} columns drifted: "
        f"{', '.join(drifted) or 'none'}\n"
        f"[drift] report: {out}\n"
    )
    return 1 if drifted else 0


if __name__ == "__main__":
    raise SystemExit(main())
