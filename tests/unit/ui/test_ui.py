"""Form logic: locations, validation, and what happens around a request."""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from price_predictor.ui import streamlit_app
from price_predictor.ui.locations import (
    DISTRICT_CENTRE,
    DISTRICT_OTHER,
    resolve_from_choice,
)
from price_predictor.ui.streamlit_app import _floor_error, _margin_percent, _marker_position


def test_centre_is_zero_kilometres_from_itself() -> None:
    assert resolve_from_choice("warszawa", DISTRICT_CENTRE).centre_distance_km == 0.0


def test_district_is_measured_from_the_centre_the_data_uses() -> None:
    # 4.3 km south and 2.1 km east of the point the dataset measures from.
    location = resolve_from_choice("warszawa", "Mokotów")
    assert location.label == "Mokotów"
    assert location.centre_distance_km == pytest.approx(4.8, abs=0.1)


def test_other_location_is_the_distance_the_user_gave() -> None:
    assert resolve_from_choice("krakow", DISTRICT_OTHER, 7.5).centre_distance_km == 7.5


def test_resolve_from_choice_unknown_district_raises() -> None:
    with pytest.raises(ValueError, match="unknown district"):
        resolve_from_choice("warszawa", "Atlantyda")


def test_margin_is_right_when_the_low_end_is_cut_at_zero() -> None:
    assert _margin_percent(price=150_000, high=355_000) == 137


def test_marker_shows_where_the_price_really_is() -> None:
    assert _marker_position(price=500, low=400, high=600) == 50
    assert _marker_position(price=150_000, low=0, high=600_000) == 25


def test_floor_cannot_be_above_the_building() -> None:
    assert _floor_error(floor=5, floor_count=5) is None
    assert _floor_error(floor=6, floor_count=5) is not None


class _Api:
    """Answers the UI's HTTP calls; ``status`` decides how /predict ends."""

    def __init__(self) -> None:
        self.status = 200
        self.health: dict[str, Any] = {}
        self.failure: Exception | None = None
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, request: Any, timeout: float) -> BytesIO:
        if isinstance(request, str):
            return BytesIO(json.dumps(self.health).encode())
        self.payloads.append(json.loads(request.data))
        if self.failure is not None:
            raise self.failure
        if self.status != 200:
            raise urllib.error.HTTPError(request.full_url, self.status, "", Message(), None)
        return BytesIO(b'{"predicted_price": 847123, "interval_low": 1, "interval_high": 900000}')


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> _Api:
    fake = _Api()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def _open_form() -> AppTest:
    return AppTest.from_file(str(Path(streamlit_app.__file__)), default_timeout=20).run()


def test_failed_request_keeps_the_form_and_allows_a_retry(api: _Api) -> None:
    api.status = 503
    app = _open_form()
    app.number_input[0].set_value(80.0)
    app.button(key="submit").click().run()
    assert len(app.error) == 1
    assert app.number_input[0].value == 80.0

    api.status = 200
    app.button(key="submit").click().run()
    assert not app.error
    assert [p["square_meters"] for p in api.payloads] == [80.0, 80.0]


def test_impossible_floor_blocks_the_request(api: _Api) -> None:
    app = _open_form()
    floor = next(field for field in app.number_input if field.label == "Piętro")
    floor.set_value(9).run()
    assert app.button(key="submit").disabled
    assert api.payloads == []


def test_changing_the_form_keeps_the_old_result_until_asked(api: _Api) -> None:
    app = _open_form()
    app.button(key="submit").click().run()
    result = app.session_state["outcome"]

    app.number_input[0].set_value(80.0).run()
    assert len(api.payloads) == 1
    assert app.session_state["outcome"] == result
    assert any("wcześniej wysłanych" in caption.value for caption in app.caption)

    app.button(key="submit").click().run()
    assert app.session_state["outcome"]["payload"]["square_meters"] == 80.0
    assert not any("wcześniej wysłanych" in caption.value for caption in app.caption)


def test_dropped_connection_shows_an_error_and_unlocks_the_form(api: _Api) -> None:
    api.failure = http.client.RemoteDisconnected("Remote end closed connection without response")
    app = _open_form()
    app.button(key="submit").click().run()
    assert not app.exception
    assert len(app.error) == 1
    assert not app.button(key="submit").disabled


def test_model_section_shows_the_figures_of_the_version_being_served(api: _Api) -> None:
    api.health = {
        "model_info": {
            "name": "price-predictor",
            "version": "7",
            "stage": "production",
            "loaded": True,
            "algorithm": "lightgbm",
            "metrics": {"mae": 85_384.26, "r2": 0.8928, "interval_coverage": 0.8987},
        }
    }
    streamlit_app._fetch_health.clear()
    app = _open_form()
    assert {metric.label: metric.value for metric in app.metric} == {
        "MAE": "85\u00a0384\u00a0zł",
        "R²": "0,893",
        "Pokrycie przedziału": "89,9%",
    }
    assert any("LightGBM" in block.proto.body for block in app.get("html"))


def test_place_off_the_list_is_priced_at_the_distance_given(api: _Api) -> None:
    # It used to be priced as the city centre, whatever address was typed.
    app = _open_form()
    next(box for box in app.selectbox if box.label == "Dzielnica").set_value(DISTRICT_OTHER).run()
    distance = next(f for f in app.number_input if f.label == "Odległość od centrum (km)")
    distance.set_value(7.5).run()
    app.button(key="submit").click().run()
    assert api.payloads[-1]["centre_distance_km"] == 7.5
    assert "latitude" not in api.payloads[-1]
