"""Drift check: KS, PSI and missing values, and the job around them."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from price_predictor.domain import MonitoringError
from price_predictor.monitoring import job
from price_predictor.monitoring.drift import drifted_columns
from unit.helpers import make_listings


def _frame(area: np.ndarray, city: list[str]) -> pl.DataFrame:
    return pl.DataFrame({"area": area, "city": city})


def test_no_drift_on_same_distribution() -> None:
    rng = np.random.default_rng(0)
    ref = _frame(rng.normal(50, 5, 500), ["A"] * 250 + ["B"] * 250)
    cur = _frame(rng.normal(50, 5, 500), ["A"] * 250 + ["B"] * 250)
    assert drifted_columns(ref, cur) == ()


def test_numeric_and_categorical_drift_detected() -> None:
    rng = np.random.default_rng(1)
    ref = _frame(rng.normal(50, 5, 500), ["A"] * 400 + ["B"] * 100)
    cur = _frame(rng.normal(80, 5, 500), ["B"] * 400 + ["C"] * 100)
    assert set(drifted_columns(ref, cur)) == {
        "area",
        "city",
    }


def test_significant_but_tiny_shift_in_a_large_sample_is_not_drift() -> None:
    rng = np.random.default_rng(2)
    n = 50_000
    ref = pl.DataFrame({"area": rng.normal(50, 5, n)})
    cur = pl.DataFrame({"area": rng.normal(50.3, 5, n)})
    assert drifted_columns(ref, cur) == ()


def test_disjoint_frames_raise() -> None:
    with pytest.raises(MonitoringError):
        drifted_columns(pl.DataFrame({"a": [1.0]}), pl.DataFrame({"b": [1.0]}))


def test_jump_in_missing_values_is_drift() -> None:
    # KS looks only at the values that are there.
    rng = np.random.default_rng(3)
    area = rng.normal(50, 5, 2_000)
    ref = pl.DataFrame({"area": area[:1_000]})
    cur = pl.DataFrame({"area": area[1_000:]}).with_columns(
        area=pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise(pl.col("area"))
    )
    assert drifted_columns(ref, cur) == ("area",)


def _months(*price_factors: float) -> pl.DataFrame:
    """2,000 new listings a month, with one price factor per month."""
    month = pl.int_range(pl.len()) // 2_000
    names = [f"2024-{m:02}" for m in range(1, len(price_factors) + 1)]
    return make_listings(2_000 * len(price_factors)).with_columns(
        snapshot_month=month.replace_strict(dict(enumerate(names))),
        price_pln=(pl.col("price_pln") * month.replace_strict(dict(enumerate(price_factors)))).cast(
            pl.Int64
        ),
    )


# Within any three months this rise is small, over all ten it is not.
_STEADY_RISE = [1.015**month for month in range(10)]


def test_only_listings_new_in_the_latest_month_are_compared() -> None:
    # Most rows of a month are listings carried over from the one before.
    # Compared with themselves, they hide whatever changed.
    frame = _months(1.0, 1.0)
    carried_over = frame.head(1_500).with_columns(snapshot_month=pl.lit("2024-02"))
    reference, current = job._split(pl.concat([frame, carried_over]))
    assert reference.height == current.height == 2_000
    assert set(current["id"]).isdisjoint(reference["id"])


def test_reference_is_the_three_months_before_the_latest() -> None:
    reference, _ = job._split(_months(1.0, 1.0, 1.0, 1.0, 1.0))
    assert set(reference["snapshot_month"]) == {"2024-02", "2024-03", "2024-04"}


def _flats(city: str, count: int, square_meters: float, per_m2: float) -> pl.DataFrame:
    return pl.DataFrame({"city": [city], "square_meters": [square_meters]}).select(
        pl.all().repeat_by(count).explode(), price_pln=pl.lit(square_meters * per_m2)
    )


def test_price_change_ignores_which_cities_and_sizes_were_listed() -> None:
    # October 2023: prices rose 5.3%, the raw median only 4.0%.
    reference = pl.concat([_flats("warszawa", 50, 60, 10_000), _flats("lodz", 50, 60, 5_000)])
    current = pl.concat(
        [
            _flats("warszawa", 20, 90, 10_800),
            _flats("lodz", 80, 40, 5_400),
            # Listed on one side only, so there is nothing to compare it with.
            _flats("krakow", 50, 60, 20_000),
        ]
    )
    assert job._price_change(reference, current) == pytest.approx(0.08)


def test_no_comparable_price_is_an_error_not_drift() -> None:
    flats = _flats("lodz", 5, 60, 5_000)
    no_price = flats.with_columns(price_pln=pl.lit(None, dtype=pl.Float64))
    with pytest.raises(MonitoringError, match="price"):
        job._price_change(flats, no_price)


def test_unreadable_file_exits_with_2_not_the_code_for_drift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "apartments_pl_2024_06.csv").write_text("id,city,cena\n1,lodz,500000\n")
    monkeypatch.setenv("PP_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(job, "configure_logging", lambda _settings: None)
    assert job.main() == 2
    assert "[drift] failed:" in capsys.readouterr().out


def test_crash_exits_with_2_not_the_code_for_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    # Python ends an uncaught exception with 1, which a scheduler reads as drift.
    monkeypatch.setenv("PP_API__LOAD_TIMEOUT_SECONDS", "abc")
    assert job.main() == 2


def test_drift_is_reported_even_if_the_html_report_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PP_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(job, "load_listings", lambda _raw_dir: _months(1.0, 1.08))
    monkeypatch.setattr(job, "configure_logging", lambda _settings: None)
    # As in the images, which do not have Evidently.
    monkeypatch.setitem(sys.modules, "price_predictor.monitoring.evidently_report", None)
    assert job.main() == 1
    printed = capsys.readouterr().out
    assert "price_pln" in printed
    assert "no HTML report" in printed


def test_one_month_of_data_is_an_error_not_a_made_up_comparison() -> None:
    with pytest.raises(MonitoringError, match="two months"):
        job._split(make_listings(100))


@pytest.mark.parametrize(
    ("price_factors", "exit_code"),
    [
        ([1.0, 1.0], 0),
        ([1.0, 1.08], 1),
        (_STEADY_RISE, 0),
        ([*_STEADY_RISE[:-1], _STEADY_RISE[-1] * 1.08], 1),
    ],
)
def test_exit_code_tells_a_scheduler_about_drift(
    price_factors: list[float],
    exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frame = _months(*price_factors)
    monkeypatch.setenv("PP_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.setattr(job, "load_listings", lambda _raw_dir: frame)
    # It would point the log handler at this test's captured stderr for good.
    monkeypatch.setattr(job, "configure_logging", lambda _settings: None)
    # The HTML report has its own test; here it would only add seconds.
    monkeypatch.setattr(
        "price_predictor.monitoring.evidently_report.write_drift_report", lambda *_: None
    )

    assert job.main() == exit_code
    printed = capsys.readouterr().out
    # An 8% rise in prices moves no KS statistic past 0.1.
    assert ("price_pln" in printed) == bool(exit_code)
