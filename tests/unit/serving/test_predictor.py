"""ModelBackedPredictor: registry loading, intervals, error mapping."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event, Timer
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
)
from price_predictor.serving import get_app
from price_predictor.serving.app import create_app
from price_predictor.serving.predictor import ModelBackedPredictor
from unit.helpers import ServingRegistry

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
    def half_width(self, price: Any, raw: Any) -> Any:
        return 0.05 * price


def test_predict_rounds_to_int_without_interval() -> None:
    pred = ModelBackedPredictor(ServingRegistry(_Model(612_345.6789)), "price-predictor")
    out = pred.predict(_REQUEST)
    assert out.predicted_price == 612_346
    assert out.model_version == "5"
    assert out.interval_low is None


def test_predict_uses_conformal_band_when_present() -> None:
    pred = ModelBackedPredictor(ServingRegistry(_IntervalModel(500_000.0)), "price-predictor")
    out = pred.predict(_REQUEST)
    assert out.interval_low == 475_000
    assert out.interval_high == 525_000


class _FixedWidthModel(_Model):
    def half_width(self, price: Any, raw: Any) -> Any:
        return 0 * price + 205_008.0


def test_interval_of_a_cheap_flat_stops_at_zero() -> None:
    # Versions 1 to 3 use one width for every price (ADR 0008).
    pred = ModelBackedPredictor(ServingRegistry(_FixedWidthModel(150_000.0)), "price-predictor")
    out = pred.predict(_REQUEST)
    assert (out.interval_low, out.interval_high) == (0, 355_008)


def test_model_caches_after_first_load() -> None:
    registry = ServingRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    pred.predict(_REQUEST)
    registry._model = None  # would break a second load if not cached
    pred.predict(_REQUEST)  # must not raise


def test_registry_failure_maps_to_model_not_loaded() -> None:
    pred = ModelBackedPredictor(ServingRegistry(None, fail=True), "price-predictor")
    with pytest.raises(ModelNotLoadedError, match="could not load"):
        pred.predict(_REQUEST)


def test_version_lookup_failure_does_not_cache_partial_model() -> None:
    registry = ServingRegistry(_Model(1.0), fail_get_version=True)
    pred = ModelBackedPredictor(registry, "price-predictor")
    with pytest.raises(ModelNotLoadedError, match="could not load"):
        pred.predict(_REQUEST)

    registry._fail_get_version = False
    out = pred.predict(_REQUEST)
    assert out.model_version == "5"


def test_warmup_loads_model_when_registry_ok() -> None:
    pred = ModelBackedPredictor(ServingRegistry(_Model(1.0)), "price-predictor")
    pred.warmup()
    out = pred.predict(_REQUEST)
    assert out.model_version == "5"


def test_warmup_swallows_registry_failure() -> None:
    pred = ModelBackedPredictor(ServingRegistry(None, fail=True), "price-predictor")
    pred.warmup()  # ADR 0011: must not raise
    with pytest.raises(ModelNotLoadedError):
        pred.predict(_REQUEST)


class _SlowRegistry(ServingRegistry):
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


def test_settings_decide_the_stage_and_the_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = _SlowRegistry(_Model(1.0))
    monkeypatch.setattr("price_predictor.serving.asgi.MLflowModelRegistry", lambda _: registry)
    monkeypatch.setenv("PP_API__MODEL_STAGE", "staging")
    monkeypatch.setenv("PP_API__LOAD_TIMEOUT_SECONDS", "0.05")
    resp = TestClient(get_app()).post("/predict", json=_REQUEST.model_dump(mode="json"))
    registry.release.set()
    assert "@staging is still loading" in resp.json()["detail"]


def test_most_requests_do_not_wait_for_a_loading_model() -> None:
    # Waiting requests used to fill the worker threads, and later ones queued behind them.
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    with ThreadPoolExecutor(max_workers=40) as pool:
        results = [pool.submit(pred.predict, _REQUEST) for _ in range(40)]
        refused, _ = wait(results, timeout=2, return_when=FIRST_COMPLETED)
        registry.release.set()
        assert refused
        assert all("still loading" in str(result.exception()) for result in refused)


def test_requests_that_gave_up_leave_room_for_others_to_wait() -> None:
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor", load_timeout=0.3)
    with ThreadPoolExecutor(max_workers=10) as pool:
        given_up = [pool.submit(pred.predict, _REQUEST) for _ in range(10)]
    assert all("still loading" in str(result.exception()) for result in given_up)
    Timer(0.1, registry.release.set).start()
    assert pred.predict(_REQUEST).model_version == "5"


def test_concurrent_requests_load_the_model_once() -> None:
    registry = _SlowRegistry(_Model(1.0))
    pred = ModelBackedPredictor(registry, "price-predictor")
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = [pool.submit(pred.predict, _REQUEST) for _ in range(5)]
        registry.release.set()
        assert {r.result().model_version for r in results} == {"5"}
    assert registry.loads == 1


class _PromotingRegistry(ServingRegistry):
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
    ModelBackedPredictor(ServingRegistry(_Model(1.0)), "price-predictor").predict(_REQUEST)
    assert REGISTRY.get_sample_value("price_predictor_model_info", {"version": "5"}) == 1.0


def test_ready_retries_a_failed_load_without_any_prediction() -> None:
    registry = ServingRegistry(_Model(1.0), fail=True)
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
    pred = ModelBackedPredictor(ServingRegistry(_Model(1.0)), "price-predictor")
    assert pred.describe_model().metrics == {}
    pred.predict(_REQUEST)
    info = pred.describe_model()
    assert info.metrics == {"mae": 85_384.0}
    assert info.algorithm == "xgboost"
    assert info.rows == 201_345
    assert (info.first_month, info.last_month) == ("2024-01", "2024-09")


def test_version_registered_without_data_figures_is_still_described() -> None:
    registry = ServingRegistry(_Model(1.0))
    registry.params = {}
    pred = ModelBackedPredictor(registry, "price-predictor")
    pred.predict(_REQUEST)
    info = pred.describe_model()
    assert info.loaded is True
    assert (info.algorithm, info.rows, info.first_month, info.last_month) == (None,) * 4


@pytest.mark.parametrize("rows", ["about 200k", "²"])
def test_version_with_a_hand_written_row_count_is_still_described(rows: str) -> None:
    # /ready calls describe_model: a bad tag must not keep the service unready.
    registry = ServingRegistry(_Model(1.0))
    registry.params = {"rows": rows}
    pred = ModelBackedPredictor(registry, "price-predictor")
    pred.predict(_REQUEST)
    assert pred.describe_model().rows is None
