"""Serving port."""

from __future__ import annotations

from typing import Protocol

from price_predictor.domain import PredictionRequest, PredictionResult
from price_predictor.serving.schemas import ModelInfo


class PredictorService(Protocol):
    """Turns a validated request into a price estimate."""

    def warmup(self) -> None:
        """Start loading the model without waiting for it."""
        ...

    def describe_model(self) -> ModelInfo:
        """Say which model is served and whether it is loaded (never raises)."""
        ...

    def predict(self, request: PredictionRequest) -> PredictionResult:
        """Return a :class:`PredictionResult` for ``request``.

        Raises:
            ModelNotLoadedError: If no model is loaded yet.
        """
        ...
