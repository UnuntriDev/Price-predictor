"""Registry adapter: pure mapping logic.

The end-to-end round-trip lives in tests/integration; here we only
cover what needs no MLflow backend.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from price_predictor.config.settings import MLflowSettings
from price_predictor.domain import ModelStage, ModelVersion
from price_predictor.registry import MLflowModelRegistry
from price_predictor.registry.mlflow_registry import _STAGE_TO_MLFLOW


def test_stage_mapping_is_total() -> None:
    assert set(_STAGE_TO_MLFLOW) == set(ModelStage)
    assert _STAGE_TO_MLFLOW[ModelStage.PRODUCTION] == "Production"


def test_to_domain_maps_mlflow_version() -> None:
    fake = SimpleNamespace(
        name="price-predictor",
        version=7,
        current_stage="Staging",
        run_id="abc123",
        creation_timestamp=1_700_000_000_000,
    )
    mv = MLflowModelRegistry._to_domain(fake)
    assert isinstance(mv, ModelVersion)
    assert mv.version == "7"
    assert mv.stage is ModelStage.STAGING
    assert mv.metrics == {}


def test_to_domain_extracts_metrics_from_model_version_tags() -> None:
    fake = SimpleNamespace(
        name="price-predictor",
        version=7,
        current_stage="Staging",
        run_id="abc123",
        creation_timestamp=1_700_000_000_000,
        tags={
            "metric.mae": "123.45",
            "metric.r2": 0.67,
            # JSON has neither: /health would answer with a null its own schema forbids.
            "metric.rmse": "nan",
            "metric.mape": "inf",
            "param.algorithm": "xgboost",
            "owner": "ml",
        },
    )
    mv = MLflowModelRegistry._to_domain(fake)
    assert mv.metrics == {"mae": 123.45, "r2": 0.67}
    assert mv.params == {"algorithm": "xgboost"}


def test_load_model_configures_global_mlflow_uris(monkeypatch) -> None:
    calls = []
    model = object()

    def fake_set_tracking_uri(uri):
        calls.append(("tracking", uri))

    def fake_set_registry_uri(uri):
        calls.append(("registry", uri))

    def fake_load_model(uri):
        calls.append(("load", uri))
        return model

    monkeypatch.setattr(
        "price_predictor.registry.mlflow_registry.mlflow.set_tracking_uri",
        fake_set_tracking_uri,
    )
    monkeypatch.setattr(
        "price_predictor.registry.mlflow_registry.mlflow.set_registry_uri",
        fake_set_registry_uri,
    )
    monkeypatch.setattr(
        "price_predictor.registry.mlflow_registry.mlflow.sklearn.load_model",
        fake_load_model,
    )

    registry = MLflowModelRegistry(
        MLflowSettings(tracking_uri="http://tracking", registry_uri="http://registry")
    )

    assert registry.load_model("price-predictor", "7") is model
    assert calls == [
        ("tracking", "http://tracking"),
        ("registry", "http://registry"),
        ("load", "models:/price-predictor/7"),
    ]


@pytest.mark.parametrize(("typed", "exit_code"), [("03", 0), ("three", 2), ("²", 2)])
def test_promote_script_reads_the_version_as_a_number(
    typed: str, exit_code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The registry answers "3", so "03" once looked like a promotion that lost a race.
    served = SimpleNamespace(
        name="price-predictor",
        version=3,
        current_stage="Production",
        run_id="abc123",
        creation_timestamp=1_700_000_000_000,
    )
    client = SimpleNamespace(
        transition_model_version_stage=lambda **_: served,
        get_latest_versions=lambda *_, **__: [served],
        get_model_version=lambda *_: served,
    )
    monkeypatch.setattr("price_predictor.registry.mlflow_registry.MlflowClient", lambda **_: client)
    monkeypatch.setattr("price_predictor.config.configure_logging", lambda _: None)
    monkeypatch.setattr(sys, "argv", ["promote.py", typed])
    script = Path(__file__).parents[3] / "scripts" / "promote.py"
    with pytest.raises(SystemExit) as stop:
        runpy.run_path(str(script), run_name="__main__")
    assert stop.value.code == exit_code
