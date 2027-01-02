"""Pulls the model from the registry in the background.

If the model has ``half_width`` the response carries an interval
(ADR 0008).
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from threading import Lock, Semaphore, Thread
from typing import Any

import numpy as np
import polars as pl

from price_predictor.config import get_logger
from price_predictor.domain import (
    ModelNotLoadedError,
    ModelStage,
    ModelVersion,
    PredictionRequest,
    PredictionResult,
)
from price_predictor.features import FEATURE_COLUMNS
from price_predictor.monitoring.metrics import MODEL_INFO
from price_predictor.registry.ports import ModelRegistry
from price_predictor.serving.schemas import ModelInfo

_log = get_logger(__name__)

# A quarter of the server's 40 worker threads. If every request waited for a
# loading model, the next ones would queue for a thread, past their own timeout.
_MAX_WAITING = 10


@dataclass(frozen=True, slots=True)
class _Loaded:
    model: Any
    version: ModelVersion


class ModelBackedPredictor:
    """Loads the model once, keeps it, and predicts with it."""

    def __init__(
        self,
        registry: ModelRegistry,
        model_name: str,
        stage: ModelStage = ModelStage.PRODUCTION,
        load_timeout: float = 20.0,
    ) -> None:
        self._registry = registry
        self._model_name = model_name
        self._stage = stage
        self._load_timeout = load_timeout
        self._loaded: _Loaded | None = None
        self._loading: Future[_Loaded] | None = None
        self._lock = Lock()
        self._waiting = Semaphore(_MAX_WAITING)

    def _load(self, result: Future[_Loaded]) -> None:
        try:
            # One lookup, then that exact version: a promotion landing in
            # between must not relabel the model that was loaded.
            version = self._registry.get_version(self._model_name, self._stage)
            model = self._registry.load_model(self._model_name, version.version)
        except Exception as exc:
            _log.warning("model.load_failed", name=self._model_name, error=str(exc))
            result.set_exception(exc)
            return
        self._loaded = _Loaded(model=model, version=version)
        MODEL_INFO.labels(version=version.version).set(1)
        _log.info("model.loaded", name=self._model_name, version=version.version)
        result.set_result(self._loaded)

    def _start_loading(self) -> Future[_Loaded]:
        """Start a load, or join the one already running."""
        with self._lock:
            if self._loading is None or (self._loading.done() and self._loaded is None):
                self._loading = Future()
                # MLflow retries for minutes when the registry is down. A
                # daemon thread keeps that away from requests and shutdown.
                Thread(target=self._load, args=(self._loading,), daemon=True).start()
            return self._loading

    def _ensure_loaded(self) -> _Loaded:
        if self._loaded is not None:
            return self._loaded
        loading = self._start_loading()
        may_wait = self._waiting.acquire(blocking=False)
        try:
            return loading.result(timeout=self._load_timeout if may_wait else 0)
        except Exception as exc:
            target = f"'{self._model_name}'@{self._stage}"
            if loading.done():
                msg = f"could not load {target}"
            else:
                msg = f"{target} is still loading, try again in a moment"
            raise ModelNotLoadedError(msg) from exc
        finally:
            if may_wait:
                self._waiting.release()

    def describe_model(self) -> ModelInfo:
        """Read state for ``/health`` (never raises)."""
        version = self._loaded.version if self._loaded is not None else None
        params = version.params if version else {}
        return ModelInfo(
            name=self._model_name,
            version=version.version if version else "",
            stage=self._stage,
            loaded=version is not None,
            metrics=version.metrics if version else {},
            algorithm=params.get("algorithm"),
            # Tags can be edited by hand in the registry; a bad one is not shown.
            rows=int(params["rows"]) if params.get("rows", "").isdecimal() else None,
            first_month=params.get("first_month"),
            last_month=params.get("last_month"),
        )

    def warmup(self) -> None:
        """Start loading the model without waiting for it (ADR 0011)."""
        self._start_loading()

    def predict(self, request: PredictionRequest) -> PredictionResult:
        """See :meth:`PredictorService.predict`."""
        loaded = self._ensure_loaded()
        model = loaded.model
        row: dict[str, list[Any]] = {}
        for col in FEATURE_COLUMNS:
            value = getattr(request, col)
            row[col] = [value.value if isinstance(value, Enum) else value]
        raw = pl.DataFrame(row).to_pandas()

        point = round(float(model.predict(raw)[0]))
        half_width = getattr(model, "half_width", None)
        half = (
            float(half_width(np.array([point], dtype=np.float64), raw)[0])
            if half_width is not None
            else None
        )
        low = round(point - half) if half is not None else None
        high = round(point + half) if half is not None else None

        return PredictionResult(
            predicted_price=point,
            interval_low=max(low, 0) if low is not None else None,
            interval_high=high,
            model_name=self._model_name,
            model_version=loaded.version.version,
            predicted_at=datetime.now(UTC),
        )
