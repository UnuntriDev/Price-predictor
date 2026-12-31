"""Drift check: KS, PSI and missing values, and the job around them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from price_predictor.domain import MonitoringError
from price_predictor.monitoring import job
from price_predictor.monitoring.drift import StatisticalDriftDetector
from unit.pipeline.test_training import _listings


def _frame(area: np.ndarray, city: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"area": area, "city": city})


def test_no_drift_on_same_distribution() -> None:
    rng = np.random.default_rng(0)
    ref = _frame(rng.normal(50, 5, 500), ["A"] * 250 + ["B"] * 250)
    cur = _frame(rng.normal(50, 5, 500), ["A"] * 250 + ["B"] * 250)
    assert StatisticalDriftDetector(p_value_threshold=0.05).detect(ref, cur) == ()


def test_numeric_and_categorical_drift_detected() -> None:
    rng = np.random.default_rng(1)
    ref = _frame(rng.normal(50, 5, 500), ["A"] * 400 + ["B"] * 100)
    cur = _frame(rng.normal(80, 5, 500), ["B"] * 400 + ["C"] * 100)
    assert set(StatisticalDriftDetector(p_value_threshold=0.05).detect(ref, cur)) == {
        "area",
        "city",
    }


def test_significant_but_tiny_shift_in_a_large_sample_is_not_drift() -> None:
    rng = np.random.default_rng(2)
    n = 50_000
    ref = pl.DataFrame({"area": rng.normal(50, 5, n)})
    cur = pl.DataFrame({"area": rng.normal(50.3, 5, n)})
    assert StatisticalDriftDetector(p_value_threshold=0.05).detect(ref, cur) == ()


def test_disjoint_frames_raise() -> None:
    det = StatisticalDriftDetector(p_value_threshold=0.05)
    with pytest.raises(MonitoringError):
        det.detect(pl.DataFrame({"a": [1.0]}), pl.DataFrame({"b": [1.0]}))


def test_jump_in_missing_values_is_drift() -> None:
    # KS looks only at the values that are there.
    rng = np.random.default_rng(3)
    area = rng.normal(50, 5, 2_000)
    ref = pl.DataFrame({"area": area[:1_000]})
    cur = pl.DataFrame({"area": area[1_000:]}).with_columns(
        area=pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise(pl.col("area"))
    )
    assert StatisticalDriftDetector(p_value_threshold=0.05).detect(ref, cur) == ("area",)


def _two_months(price_factor: float) -> pl.DataFrame:
    listings = _listings(4_000)
    latest = pl.int_range(pl.len()) >= 2_000
    return listings.with_columns(
        snapshot_month=pl.when(latest).then(pl.lit("2024-06")).otherwise(pl.lit("2024-05")),
        price_pln=pl.when(latest)
        .then(pl.col("price_pln") * price_factor)
        .otherwise(pl.col("price_pln"))
        .cast(pl.Int64),
    )


def test_only_listings_new_in_the_latest_month_are_compared() -> None:
    # Most rows of a month are listings carried over from the one before.
    # Compared with themselves, they hide whatever changed.
    frame = _two_months(1.0)
    carried_over = frame.head(1_500).with_columns(snapshot_month=pl.lit("2024-06"))
    reference, current = job._split(pl.concat([frame, carried_over]))
    assert reference.height == current.height == 2_000
    assert set(current["id"]).isdisjoint(reference["id"])


def test_one_month_of_data_is_an_error_not_a_made_up_comparison() -> None:
    with pytest.raises(MonitoringError, match="two months"):
        job._split(_listings(100))


@pytest.mark.parametrize(("price_factor", "exit_code"), [(1.0, 0), (1.08, 1)])
def test_exit_code_tells_a_scheduler_about_drift(
    price_factor: float,
    exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frame = _two_months(price_factor)
    monkeypatch.setenv("PP_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(job, "load_listings", lambda _raw_dir: frame.lazy())
    # It would point the log handler at this test's captured stderr for good.
    monkeypatch.setattr(job, "configure_logging", lambda _settings: None)
    # The HTML report has its own test; here it would only add seconds.
    monkeypatch.setattr(job.EvidentlyReportGenerator, "generate", lambda *_: tmp_path)

    assert job.main() == exit_code
    printed = capsys.readouterr().out
    # An 8% rise in prices moves no KS statistic past 0.1.
    assert ("price_pln" in printed) == bool(exit_code)
