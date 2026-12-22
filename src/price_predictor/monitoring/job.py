"""Drift CLI: compares the latest month with the earlier ones.

Checks the model's features and the price, prints the result and writes
an Evidently HTML report. With a single month it splits the rows in half.
Drift does not change the exit code.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

from price_predictor.config import configure_logging, get_settings
from price_predictor.data import load_listings
from price_predictor.domain import PricePredictorError
from price_predictor.features import FEATURE_COLUMNS
from price_predictor.monitoring.drift import StatisticalDriftDetector
from price_predictor.monitoring.evidently_report import EvidentlyReportGenerator

_COLUMNS = [*FEATURE_COLUMNS, "price_pln"]


def _split(frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    months = sorted(frame["snapshot_month"].unique().to_list())
    if len(months) > 1:
        latest = months[-1]
        return (
            frame.filter(pl.col("snapshot_month") != latest),
            frame.filter(pl.col("snapshot_month") == latest),
        )
    mid = frame.height // 2
    return frame[:mid], frame[mid:]


def main() -> int:
    """Print the drift result and write the HTML report."""
    settings = get_settings()
    configure_logging(settings.logging)
    raw_dir = Path(settings.data_dir) / "raw"

    try:
        frame = load_listings(raw_dir).collect()
        if frame.height < 2:
            sys.stdout.write(f"[drift] need >=2 listings under {raw_dir}; run `make data`\n")
            return 2
        reference, current = (part.select(_COLUMNS) for part in _split(frame))

        report = StatisticalDriftDetector(
            p_value_threshold=settings.monitoring.drift_p_value_threshold
        ).detect(reference, current)

        out = Path(settings.artifacts_dir) / "drift_report.html"
        EvidentlyReportGenerator().generate(reference, current, out)
    except PricePredictorError as exc:
        sys.stdout.write(f"[drift] failed: {exc}\n")
        return 2

    sys.stdout.write(
        f"[drift] {len(report.drifted_features)} of {len(_COLUMNS)} columns drifted: "
        f"{', '.join(report.drifted_features) or 'none'}\n"
        f"[drift] report: {out}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
