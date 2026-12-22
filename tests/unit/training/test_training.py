"""Estimator factory and the RegressionReport contract."""

from __future__ import annotations

import pytest

from price_predictor.domain import TrainingError
from price_predictor.training import RegressionReport, build_estimator


def test_regression_report_as_metrics() -> None:
    report = RegressionReport(mae=41000.0, rmse=60000.0, mape=0.12, r2=0.81, n_samples=2048)
    assert report.as_metrics()["r2"] == 0.81
    assert "n_samples" not in report.as_metrics()


def test_unknown_estimator_raises() -> None:
    with pytest.raises(TrainingError, match="unknown estimator"):
        build_estimator("randomforest", {})
