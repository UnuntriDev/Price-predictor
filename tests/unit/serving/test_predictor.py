"""ModelBackedPredictor: registry loading, intervals, error mapping."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from threading import Event
from typing import Any

import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from price_predictor.domain import (
    CityEnum,
    ModelNotLoadedError,
    ModelStage,
    ModelVersion,
    OwnershipType,
    PredictionRequest,
    RegistryError,
)
from price_predictor.serving.app import create_app
from price_predictor.serving.predictor import ModelBackedPredictor

_REQUEST = PredictionRequest(
    city=CityEnum.WARSZAWA,
    square_meters=55.0,
    rooms=3,
    latitude=52.23,
    longitude=21.01,
    centre_distance_km=2.0,
    poi_count=8,
    ownership=OwnershipType.CONDOMINIUM,
    has_parking=True,
    has_balcony=False,
    has_security=False,
    has_storage=True,
)


class _Model:
    def __init__(self, value: float) -> None:
        self._value = value

    def predict(self, frame: Any) -> list[float]:
        assert frame.shape[0] == 1
        return [self._value]


class _IntervalModel(_Model):
    def half_width(self, price: float) -> float:
        return 0.05 * price


class _Registry:
    def __init__(
        self,
        model: Any | None,
        fail: bool = False,
        fail_get_version: bool = False,
    ) -> None:
        self._model = model
        self._fail = fail
        self._fail_get_version = fail_get_version

    def log_and_register(
        self, model: Any, name: str, metrics: dict[str, float], params: dict[str, Any]
    ) -> ModelVersion:
        raise NotImplementedError

    def transition_stage(self, name: str, version: str, stage: ModelStage) -> ModelVersion:
        raise NotImplementedError

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        if self._fail_get_version:
            raise RegistryError("version boom")
        return ModelVersion(
            name=name,
            version="5",
            stage=stage,
            run_id="run-1",
            metrics={"mae": 85_384.0},
            params={"algorithm": "xgboost"},
            created_at=datetime(2026, 5, 19, tzinfo=UTC),
        )

    def load_model(self, name: str, version: str) -> Any:
        if self._fail:
            raise RegistryError("boom")
        return self._model


def test_predict_rounds_to_int_without_interval() -> None:
    pred = ModelBackedPredictor(_Registry(_Model(612_345.6789)), "price-predictor")
    out = pred.predict(_REQUEST)
    assert out.predicted_price == 612_346
    assert out.model_version == "5"
    assert out.interval_low is None


def test_predict_uses_conformal_band_when_present() -> None:
    pred = ModelBackedPredictor(_Registry(_IntervalModel(500_000.0)), "price-predictor")
    out = pred.predict(_REQUEST)
    assert out.interval_low == 475_000
    assert out.interval_high == 525_000


def test_model_caches_after_first_load() -> None:
    registry = _Registry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    pred.predict(_REQUEST)
    registry._model = None  # would break a second load if not cached
    pred.predict(_REQUEST)  # must not raise


def test_registry_failure_maps_to_model_not_loaded() -> None:
    pred = ModelBackedPredictor(_Registry(None, fail=True), "price-predictor")
    with pytest.raises(ModelNotLoadedError, match="could not load"):
        pred.predict(_REQUEST)


def test_version_lookup_failure_does_not_cache_partial_model() -> None:
    registry = _Registry(_Model(1.0), fail_get_version=True)
    pred = ModelBackedPredictor(registry, "price-predictor")
    with pytest.raises(ModelNotLoadedError, match="could not load"):
        pred.predict(_REQUEST)

    registry._fail_get_version = False
    out = pred.predict(_REQUEST)
    assert out.model_version == "5"


def test_warmup_loads_model_when_registry_ok() -> None:
    pred = ModelBackedPredictor(_Registry(_Model(1.0)), "price-predictor")
    pred.warmup()
    out = pred.predict(_REQUEST)
    assert out.model_version == "5"


def test_warmup_swallows_registry_failure() -> None:
    pred = ModelBackedPredictor(_Registry(None, fail=True), "price-predictor")
    pred.warmup()  # ADR 0011: must not raise
    with pytest.raises(ModelNotLoadedError):
        pred.predict(_REQUEST)


class _SlowRegistry(_Registry):
    """Blocks in ``load_model`` until released."""

    def __init__(self, model: Any) -> None:
        super().__init__(model)
        self.release = Event()
        self.loads = 0

    def load_model(self, name: str, version: str) -> Any:
        self.loads += 1
        assert self.release.wait(timeout=5)
        return super().load_model(name, version)


def test_warmup_does_not_wait_for_the_registry() -> None:
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    pred.warmup()
    assert pred.describe_model().loaded is False
    registry.release.set()
    assert pred.predict(_REQUEST).model_version == "5"


def test_predict_gives_up_while_the_model_is_still_loading() -> None:
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor", load_timeout=0.05)
    with pytest.raises(ModelNotLoadedError, match="still loading"):
        pred.predict(_REQUEST)
    registry.release.set()


def test_concurrent_requests_load_the_model_once() -> None:
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = [pool.submit(pred.predict, _REQUEST) for _ in range(5)]
        registry.release.set()
        assert {r.result().model_version for r in results} == {"5"}
    assert registry.loads == 1


class _PromotingRegistry(_Registry):
    """Someone promotes the next version right after the API asked which one to serve."""

    def __init__(self) -> None:
        super().__init__(None)
        self._served = 5

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        version = super().get_version(name, stage).model_copy(update={"version": str(self._served)})
        self._served += 1
        return version

    def load_model(self, name: str, version: str) -> Any:
        return _Model(float(version))


def test_reported_version_is_the_one_that_was_loaded() -> None:
    out = ModelBackedPredictor(_PromotingRegistry(), "price-predictor").predict(_REQUEST)
    assert out.predicted_price == int(out.model_version)


def test_loaded_version_is_exported_as_a_metric() -> None:
    ModelBackedPredictor(_Registry(_Model(1.0)), "price-predictor").predict(_REQUEST)
    assert REGISTRY.get_sample_value("price_predictor_model_info", {"version": "5"}) == 1.0


def test_ready_retries_a_failed_load_without_any_prediction() -> None:
    registry = _Registry(_Model(1.0), fail=True)
    pred = ModelBackedPredictor(registry, "price-predictor")
    client = TestClient(create_app(pred))

    assert client.get("/ready").status_code == 503  # starts a load, which fails
    assert pred._loading is not None
    assert pred._loading.exception(timeout=5) is not None
    registry._fail = False
    assert client.get("/ready").status_code == 503  # starts the next load
    pred._loading.result(timeout=5)
    assert client.get("/ready").status_code == 204


def test_health_describes_the_loaded_model_with_its_registry_figures() -> None:
    pred = ModelBackedPredictor(_Registry(_Model(1.0)), "price-predictor")
    assert pred.describe_model().metrics == {}
    pred.predict(_REQUEST)
    info = pred.describe_model()
    assert info.metrics == {"mae": 85_384.0}
    assert info.algorithm == "xgboost"
