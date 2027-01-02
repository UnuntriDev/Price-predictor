"""MLflowModelRegistry against a temporary SQLite store.

Uses ``log_and_register``, the same entrypoint as scripts/train.py.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LinearRegression

from price_predictor.config.settings import MLflowSettings
from price_predictor.domain import ModelNotFoundError, ModelStage, RegistryError
from price_predictor.features import PriceFeaturePipeline
from price_predictor.pipeline import ConformalModel
from price_predictor.registry import MLflowModelRegistry

pytestmark = pytest.mark.integration


@pytest.fixture
def registry(tmp_path: Path) -> MLflowModelRegistry:
    tracking_uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    # Pre-create the experiment with a local artifact location so the
    # default "./mlruns" doesn't leak into the working tree.
    MlflowClient(tracking_uri=tracking_uri).create_experiment(
        "price-predictor", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    return MLflowModelRegistry(MLflowSettings(tracking_uri=tracking_uri))


def _model(slope: float) -> LinearRegression:
    return LinearRegression().fit(np.array([[0.0], [1.0]]), np.array([0.0, slope]))


def test_log_and_register_round_trip(registry: MLflowModelRegistry) -> None:
    mv = registry.log_and_register(
        _model(1.0), "price-test", {"mae": 1.23}, {"algorithm": "linear", "seed": 42}
    )
    assert mv.name == "price-test"
    assert mv.version == "1"
    assert mv.stage is ModelStage.NONE
    assert mv.metrics == {"mae": 1.23}
    assert mv.params == {"algorithm": "linear", "seed": "42"}
    assert mlflow.get_run(mv.run_id).data.params == {"algorithm": "linear", "seed": "42"}

    promoted = registry.transition_stage("price-test", mv.version, ModelStage.STAGING)
    assert promoted.stage is ModelStage.STAGING
    assert promoted.metrics["mae"] == 1.23

    got = registry.get_version("price-test", ModelStage.STAGING)
    assert got.version == mv.version
    assert got.metrics["mae"] == 1.23
    assert got.params["algorithm"] == "linear"

    with pytest.raises(ModelNotFoundError):
        registry.get_version("price-test", ModelStage.PRODUCTION)

    loaded = registry.load_model("price-test", got.version)
    assert loaded.predict(np.array([[3.0]])) == pytest.approx(3.0)


def test_promoting_an_older_version_rolls_back(registry: MLflowModelRegistry) -> None:
    for slope in (1.0, 2.0):
        registry.log_and_register(_model(slope), "price-test", {"mae": slope}, {})
    registry.transition_stage("price-test", "2", ModelStage.PRODUCTION)
    registry.transition_stage("price-test", "1", ModelStage.PRODUCTION)

    assert registry.get_version("price-test", ModelStage.PRODUCTION).version == "1"
    served = registry.load_model("price-test", "1")
    assert served.predict(np.array([[1.0]])) == pytest.approx(1.0)


def test_promoting_an_unknown_version_raises(registry: MLflowModelRegistry) -> None:
    with pytest.raises(ModelNotFoundError, match="version 9"):
        registry.transition_stage("price-test", "9", ModelStage.PRODUCTION)


def test_promotion_that_lost_a_race_fails_instead_of_reporting_success(
    registry: MLflowModelRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    for slope in (1.0, 2.0):
        registry.log_and_register(_model(slope), "price-test", {"mae": slope}, {})
    registry.transition_stage("price-test", "2", ModelStage.PRODUCTION)

    # MLflow archives the old version without a lock. When two promotions
    # overlap, neither archives the other and the higher number is served.
    transition = registry._client.transition_model_version_stage
    monkeypatch.setattr(
        registry._client,
        "transition_model_version_stage",
        lambda **kwargs: transition(**{**kwargs, "archive_existing_versions": False}),
    )
    with pytest.raises(RegistryError, match="version 2"):
        registry.transition_stage("price-test", "1", ModelStage.PRODUCTION)


def test_the_projects_own_artifact_survives_the_registry(registry: MLflowModelRegistry) -> None:
    # MLflow 3.19 writes sklearn models with skops by default and refuses
    # classes it does not know, which is every class of this project.
    artifact = ConformalModel(PriceFeaturePipeline(), _model(1.0), 0.22, 0.26)
    version = registry.log_and_register(artifact, "price-test", {"mae": 1.0}, {})
    loaded = registry.load_model("price-test", version.version)
    assert isinstance(loaded, ConformalModel)
    assert (loaded.interval_ratio, loaded.form_interval_ratio) == (0.22, 0.26)
