"""Evidently HTML drift report (ADR 0012).

The check itself is in :mod:`drift`. Only this file uses Evidently, whose
API changes often.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
from evidently import Report
from evidently.presets import DataDriftPreset

from price_predictor.domain import MonitoringError


def write_drift_report(reference: pl.DataFrame, current: pl.DataFrame, output_path: Path) -> None:
    """Write the ``DataDriftPreset`` as standalone HTML."""
    if reference.is_empty() or current.is_empty():
        msg = "drift report needs non-empty reference and current frames"
        raise MonitoringError(msg)
    # Evidently refuses a column without values; the check reports it as missing.
    filled = [
        column
        for column in reference.columns
        if reference[column].count() and current[column].count()
    ]
    try:
        report = Report([DataDriftPreset()])
        snapshot = report.run(
            current_data=current.select(filled).to_pandas(),
            reference_data=reference.select(filled).to_pandas(),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(output_path))
    except Exception as exc:  # Evidently throws a wide net
        msg = f"Evidently report generation failed: {exc}"
        raise MonitoringError(msg) from exc
