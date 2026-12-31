"""write_drift_report writes a non-empty standalone HTML report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from price_predictor.domain import MonitoringError
from price_predictor.monitoring.evidently_report import write_drift_report


def _frame(loc: float, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "area": rng.normal(loc, 5, 120),
            "city": rng.choice(["Warszawa", "Krakow"], 120),
        }
    )


def test_generates_html_artifact(tmp_path: Path) -> None:
    out = tmp_path / "drift" / "report.html"
    write_drift_report(_frame(50.0, 0), _frame(70.0, 1), out)
    assert out.exists()
    content = out.read_text(encoding="utf-8", errors="ignore")
    assert len(content) > 1000
    assert "html" in content.lower()


def test_empty_frame_raises(tmp_path: Path) -> None:
    with pytest.raises(MonitoringError, match="non-empty"):
        write_drift_report(pl.DataFrame(), _frame(1.0, 2), tmp_path / "r.html")


def test_column_empty_on_one_side_does_not_cost_the_report(tmp_path: Path) -> None:
    # Evidently refuses such a column; the drift check itself reports it.
    empty = pl.lit(None, dtype=pl.Float64).alias("college_distance_km")
    out = tmp_path / "drift.html"
    reference = _frame(50.0, 0)
    write_drift_report(
        reference.with_columns(pl.lit(1.0).alias("college_distance_km")),
        _frame(70.0, 1).with_columns(empty),
        out,
    )
    assert out.stat().st_size > 0
