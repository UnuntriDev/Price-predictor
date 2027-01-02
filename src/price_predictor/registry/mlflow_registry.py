"""MLflow-backed :class:`ModelRegistry`."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from price_predictor.config import get_logger
from price_predictor.config.settings import MLflowSettings
from price_predictor.domain import ModelNotFoundError, ModelStage, ModelVersion, RegistryError

_log = get_logger(__name__)

_STAGE_TO_MLFLOW: dict[ModelStage, str] = {
    ModelStage.NONE: "None",
    ModelStage.STAGING: "Staging",
    ModelStage.PRODUCTION: "Production",
    ModelStage.ARCHIVED: "Archived",
}
_METRIC_TAG_PREFIX = "metric."
_PARAM_TAG_PREFIX = "param."


class MLflowModelRegistry:
    """MLflow Model Registry adapter."""

    def __init__(self, settings: MLflowSettings) -> None:
        self._settings = settings
        self._client = MlflowClient(
            tracking_uri=settings.tracking_uri,
            registry_uri=settings.registry_uri or settings.tracking_uri,
        )

    def _configure_global_uris(self) -> None:
        # MLflow flavor APIs (sklearn.log/load) read these as module globals.
        registry_uri = self._settings.registry_uri or self._settings.tracking_uri
        mlflow.set_tracking_uri(self._settings.tracking_uri)
        mlflow.set_registry_uri(registry_uri)

    @staticmethod
    def _metrics_from_tags(tags: Mapping[str, Any] | None) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for key, value in (tags or {}).items():
            if not key.startswith(_METRIC_TAG_PREFIX):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = math.nan
            if math.isfinite(number):
                metrics[key.removeprefix(_METRIC_TAG_PREFIX)] = number
            else:
                _log.warning("registry.metric_tag_invalid", key=key, value=value)
        return metrics

    @classmethod
    def _to_domain(cls, version: Any) -> ModelVersion:
        tags: Mapping[str, Any] = getattr(version, "tags", None) or {}
        return ModelVersion(
            name=version.name,
            version=str(version.version),
            stage=ModelStage(str(version.current_stage).lower()),
            run_id=version.run_id,
            metrics=cls._metrics_from_tags(tags),
            params={
                key.removeprefix(_PARAM_TAG_PREFIX): str(value)
                for key, value in tags.items()
                if key.startswith(_PARAM_TAG_PREFIX)
            },
            created_at=datetime.fromtimestamp(version.creation_timestamp / 1000, tz=UTC),
        )

    def log_and_register(
        self, model: Any, name: str, metrics: Mapping[str, float], params: Mapping[str, Any]
    ) -> ModelVersion:
        """See :meth:`ModelRegistry.log_and_register`."""
        self._configure_global_uris()
        mlflow.set_experiment(self._settings.experiment_name)
        with mlflow.start_run():
            mlflow.log_params(dict(params))
            mlflow.log_metrics(dict(metrics))
            # MLflow's default, skops, refuses this project's own classes. Its
            # allow-list is read from the model itself, so it would add no
            # safety here; cloudpickle is also what every earlier version uses.
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
        # Tags go in with the version: set one by one afterwards, a network
        # error would leave a version that looks like it has no figures.
        tags = {f"{_METRIC_TAG_PREFIX}{key}": str(value) for key, value in metrics.items()}
        tags |= {f"{_PARAM_TAG_PREFIX}{key}": str(value) for key, value in params.items()}
        version = mlflow.register_model(model_uri=model_info.model_uri, name=name, tags=tags)
        return self._to_domain(self._client.get_model_version(name, str(version.version)))

    def transition_stage(self, name: str, version: str, stage: ModelStage) -> ModelVersion:
        """See :meth:`ModelRegistry.transition_stage`."""
        # Two versions in one stage would make MLflow serve the newer one,
        # so going back to an older version must archive the current one.
        exclusive = stage in (ModelStage.STAGING, ModelStage.PRODUCTION)
        try:
            updated = self._client.transition_model_version_stage(
                name=name,
                version=version,
                stage=_STAGE_TO_MLFLOW[stage],
                archive_existing_versions=exclusive,
            )
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
                msg = f"could not move '{name}' version {version} to {stage.value}: {exc}"
                raise RegistryError(msg) from exc
            msg = f"'{name}' version {version} is not in the registry"
            raise ModelNotFoundError(msg) from exc
        if not exclusive:
            return self._to_domain(self._client.get_model_version(name, str(updated.version)))
        # MLflow archives without a lock: two promotions at once leave both
        # versions in the stage and the higher number is the one served.
        served = self.get_version(name, stage)
        if served.version != str(version):
            msg = (
                f"'{name}' version {served.version} serves {stage.value}, not {version}: "
                "another promotion ran at the same time, run this one again"
            )
            raise RegistryError(msg)
        return served

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        """See :meth:`ModelRegistry.get_version`."""
        matches = self._client.get_latest_versions(name, stages=[_STAGE_TO_MLFLOW[stage]])
        if not matches:
            msg = f"no '{name}' version at stage {stage.value}"
            raise ModelNotFoundError(msg)
        version = matches[0]
        fresh = self._client.get_model_version(name, str(version.version))
        return self._to_domain(fresh)

    def load_model(self, name: str, version: str) -> Any:
        """See :meth:`ModelRegistry.load_model`."""
        # The pyfunc flavor would hide ConformalModel.half_width.
        self._configure_global_uris()
        loaded: Any = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        return loaded
