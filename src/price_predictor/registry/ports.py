"""Model registry port."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

from price_predictor.domain import ModelStage, ModelVersion


class ModelRegistry(Protocol):
    """Registers, promotes, and loads trained model artifacts."""

    def log_and_register(
        self, model: Any, name: str, metrics: Mapping[str, float], params: Mapping[str, Any]
    ) -> ModelVersion:
        """Log ``model`` in a fresh run and register it with its figures and settings."""
        ...

    def transition_stage(self, name: str, version: str, stage: ModelStage) -> ModelVersion:
        """Move a version to ``stage`` and archive the one it replaces.

        Raises:
            ModelNotFoundError: If the version is not registered.
            RegistryError: If another version ends up serving ``stage``.
        """
        ...

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        """Return the version currently at ``stage``.

        Raises:
            ModelNotFoundError: If no version occupies ``stage``.
        """
        ...

    def load_model(self, name: str, version: str) -> Any:
        """Load and return the runnable model object of ``version``."""
        ...
