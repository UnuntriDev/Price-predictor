"""``make evaluate``: which months each model is fitted on and scored on."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from price_predictor import pipeline
from unit.helpers import make_listings

_MONTHS = [f"2024-0{month}" for month in range(1, 8)]


def _evaluate(listings: pl.DataFrame, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr("price_predictor.data.load_listings", lambda _: listings)
    monkeypatch.setattr("price_predictor.config.configure_logging", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "model.params.n_estimators=5"])
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(
            str(Path(__file__).parents[3] / "scripts" / "evaluate.py"), run_name="__main__"
        )
    return stop.value.code


def test_the_first_model_never_sees_the_gap_or_the_test_months(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fitted: list[set[str]] = []
    scored: list[set[str]] = []
    fit, score = pipeline.fit_model, pipeline.score_model

    def _fit(train: pl.DataFrame, calibration: pl.DataFrame, *args: Any) -> Any:
        fitted.append({*train["snapshot_month"], *calibration["snapshot_month"]})
        return fit(train, calibration, *args)

    def _score(model: Any, test: pl.DataFrame) -> dict[str, float]:
        scored.append(set(test["snapshot_month"]))
        return score(model, test)

    monkeypatch.setattr(pipeline, "fit_model", _fit)
    monkeypatch.setattr(pipeline, "score_model", _score)
    listings = make_listings(700).with_columns(snapshot_month=pl.Series(_MONTHS * 100))

    assert _evaluate(listings, monkeypatch) == 0
    assert fitted == [set(_MONTHS[:3]), set(_MONTHS)]
    assert scored == [set(_MONTHS[-2:])] * 2
    assert "fitted on 2024-01 to 2024-03" in capsys.readouterr().out


def test_too_few_listings_before_the_cut_off_is_an_error_with_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    months = pl.Series([_MONTHS[0], *(_MONTHS[1:5] * 50)])
    assert _evaluate(make_listings(201).with_columns(snapshot_month=months), monkeypatch) == 2
    assert "[evaluate] failed: too few listings" in capsys.readouterr().out
