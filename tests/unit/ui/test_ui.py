"""Form logic: locations, validation, and what happens around a request."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.request
from email.message import Message
from io import BytesIO
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from price_predictor.domain import CityEnum, OwnershipType, PredictionRequest, PropertyType
from price_predictor.features import FEATURE_COLUMNS
from price_predictor.pipeline.artifact import FORM_OMITS
from price_predictor.serving.schemas import HealthResponse
from price_predictor.ui import streamlit_app
from price_predictor.ui.locations import (
    CITY_NAMES,
    DISTRICT_CENTRE,
    DISTRICT_OTHER,
    resolve_from_choice,
)
from price_predictor.ui.streamlit_app import (
    _OWNERSHIP,
    _PROPERTY_TYPES,
    _data_period,
    _floor_error,
    _margin_percent,
    _marker_position,
)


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


def test_every_option_is_one_the_api_knows() -> None:
    assert set(CITY_NAMES) == set(CityEnum)
    assert set(_OWNERSHIP) == set(OwnershipType)
    assert set(_PROPERTY_TYPES) - {""} == set(PropertyType)


class _Api:
    """Answers the UI's HTTP calls in the API's own types; ``status`` decides how /predict ends."""

    def __init__(self) -> None:
        self.status = 200
        self.delay = 0.0
        self.model: dict[str, Any] = {"version": "", "loaded": False}
        self.failure: Exception | None = None
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, request: Any, timeout: float) -> BytesIO:
        if isinstance(request, str):
            info = {"name": "price-predictor", "stage": "production", **self.model}
            health = HealthResponse(status="ok", version="1", model_info=info)
            return BytesIO(health.model_dump_json().encode())
        payload = json.loads(request.data)
        PredictionRequest(**payload)  # The form shows an error if this raises.
        self.payloads.append(payload)
        time.sleep(self.delay)
        if self.failure is not None:
            raise self.failure
        if self.status != 200:
            raise urllib.error.HTTPError(request.full_url, self.status, "", Message(), None)
        answer = {"predicted_price": 847_123, "interval_low": 1, "interval_high": 900_000}
        return BytesIO(json.dumps(answer | {"model_version": self.model["version"]}).encode())


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> _Api:
    fake = _Api()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    monkeypatch.setattr(streamlit_app, "_MIN_WAIT_S", 0.0)
    st.cache_data.clear()  # /health is cached across sessions, so across tests too.
    return fake


# Run as a script file, the form would be a second module that monkeypatch cannot reach.
def _page() -> None:
    from price_predictor.ui.streamlit_app import main

    main()


def _open_form() -> AppTest:
    return AppTest.from_function(_page, default_timeout=20).run()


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


def test_change_made_during_a_request_does_not_lose_the_price(api: _Api) -> None:
    app = _open_form()
    api.delay = 1.0
    # The timeout stops the script while it waits, as Streamlit does on a change in the form.
    with pytest.raises(RuntimeError, match="timed out"):
        app.button(key="submit").click().run(timeout=0.5)
    app.button(key="submit").set_value(False)
    app.number_input[0].set_value(80.0).run()

    assert app.session_state["outcome"]["payload"]["square_meters"] == 55.0
    assert "55 m²" in app.session_state["outcome"]["summary"]["Mieszkanie"]
    assert "847\u00a0000" in _html(app)
    assert not app.button(key="submit").disabled
    assert len(api.payloads) == 1


def test_page_moves_to_the_result_once_per_request(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripts: list[str] = []
    html = st.html

    def _record(body: Any, **kwargs: Any) -> Any:
        if "scrollIntoView" in str(body):
            scripts.append(body)
        return html(body, **kwargs)

    monkeypatch.setattr(st, "html", _record)
    app = _open_form()
    assert scripts == []

    api.delay = 1.0
    with pytest.raises(RuntimeError, match="timed out"):
        app.button(key="submit").click().run(timeout=0.5)
    assert len(scripts) == 1
    # A change in the form, while it waits or later, must not pull the page away from it.
    app.button(key="submit").set_value(False)
    app.number_input[0].set_value(80.0).run()
    app.number_input[0].set_value(81.0).run()
    assert len(scripts) == 1

    app.button(key="submit").click().run()
    assert len(scripts) == 2
    # The browser does not run a script again if its text has not changed.
    assert scripts[0] != scripts[1]


def test_nothing_vanishes_from_the_page_during_a_request(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    drawn: list[str] = []
    monkeypatch.setattr(streamlit_app, "_skeleton", lambda **_: drawn.append("skeleton"))
    # Comes second: it may wait for /health.
    monkeypatch.setattr(streamlit_app, "_about_model", lambda: drawn.append("model"))
    app = _open_form()
    drawn.clear()
    api.delay = 1.0
    with pytest.raises(RuntimeError, match="timed out"):
        app.button(key="submit").click().run(timeout=0.5)
    assert drawn == ["skeleton", "model"]


def test_fast_answer_is_held_back_but_an_error_is_not(
    api: _Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(streamlit_app, "_MIN_WAIT_S", 3.0)
    app = _open_form()
    with pytest.raises(RuntimeError, match="timed out"):
        app.button(key="submit").click().run(timeout=1.0)
    assert len(api.payloads) == 1
    assert "outcome" not in app.session_state

    api.status = 503
    app = _open_form()
    app.button(key="submit").click().run(timeout=2.5)
    assert len(app.error) == 1


@pytest.mark.parametrize(
    "failure",
    [
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        RuntimeError("a bug"),
    ],
    ids=["dropped connection", "unexpected"],
)
def test_failure_shows_an_error_and_unlocks_the_form(api: _Api, failure: Exception) -> None:
    api.failure = failure
    app = _open_form()
    app.button(key="submit").click().run()
    assert not app.exception
    assert len(app.error) == 1
    assert not app.button(key="submit").disabled


def test_model_section_shows_the_figures_of_the_version_being_served(api: _Api) -> None:
    api.model = {
        "version": "7",
        "loaded": True,
        "algorithm": "lightgbm",
        "metrics": {"mae": 85_384.26, "r2": 0.8928, "interval_coverage": 0.8987},
    }
    app = _open_form()
    assert {metric.label: metric.value for metric in app.metric} == {
        "MAE": "85\u00a0384\u00a0zł",
        "R²": "0,893",
        "Pokrycie przedziału": "89,9%",
    }
    assert "LightGBM" in _html(app)


_COMPLETE = {"mae": 91_228.0, "interval_coverage": 0.894}
_FORM = {"form_mae": 103_572.0, "form_interval_coverage": 0.857}


@pytest.mark.parametrize(
    ("metrics", "mae", "coverage", "warned"),
    [
        (_COMPLETE | _FORM, "103\u00a0572\u00a0zł", "85,7%", False),
        (_COMPLETE, "91\u00a0228\u00a0zł", "89,4%", True),
    ],
    ids=["measured on the form's fields", "measured on complete data only"],
)
def test_accuracy_is_what_the_form_gives_or_says_it_is_not(
    api: _Api, metrics: dict[str, float], mae: str, coverage: str, warned: bool
) -> None:
    api.model = {"version": "8", "loaded": True, "metrics": metrics}
    app = _open_form()
    app.button(key="submit").click().run()
    shown = {metric.label: metric.value for metric in app.metric}
    assert shown == {"MAE": mae, "Pokrycie przedziału": coverage}
    assert f"objęły {coverage} cen" in _html(app)
    # Once under the price, once in the model section.
    page = _html(app) + "".join(caption.value for caption in app.caption)
    assert page.count("pełnych danych") == (2 if warned else 0)


def test_price_of_a_new_version_does_not_get_the_figures_of_the_old_one(api: _Api) -> None:
    api.model = {"version": "8", "loaded": True, "metrics": {"form_interval_coverage": 0.857}}
    app = _open_form()  # /health of version 8 is cached from here on.
    api.model = {"version": "9", "loaded": True, "metrics": {"form_interval_coverage": 0.912}}
    app.button(key="submit").click().run()
    assert "objęły 91,2% cen" in _html(app)


def test_form_leaves_out_the_fields_its_accuracy_is_measured_without(api: _Api) -> None:
    app = _open_form()
    next(box for box in app.selectbox if box.label == "Typ budynku").set_value("tenement")
    app.button(key="submit").click().run()
    assert set(FEATURE_COLUMNS) - set(api.payloads[-1]) == set(FORM_OMITS)


def _html(app: AppTest) -> str:
    return "".join(block.proto.body for block in app.get("html"))


def test_data_figures_come_from_the_version_being_served(api: _Api) -> None:
    api.model = {
        "version": "8",
        "loaded": True,
        "rows": 201_345,
        "first_month": "2024-01",
        "last_month": "2024-09",
    }
    app = _open_form()
    app.button(key="submit").click().run()
    assert not app.exception
    page = _html(app)
    period = "od stycznia 2024 do września 2024"
    assert page.count(period) == 2  # The result card and the model section.
    assert f"201\u00a0345, {period}" in page


@pytest.mark.parametrize("month", [None, "2024/01", "2024-13", "2024-00", "2024"])
def test_missing_or_malformed_month_means_no_data_period(month: str | None) -> None:
    # The registry's tags can be edited by hand. One of these once hid a valid price.
    assert _data_period({"first_month": month, "last_month": "2024-09"}) is None


def test_place_off_the_list_is_priced_at_the_distance_given(api: _Api) -> None:
    # It used to be priced as the city centre, whatever address was typed.
    app = _open_form()
    next(box for box in app.selectbox if box.label == "Dzielnica").set_value(DISTRICT_OTHER).run()
    distance = next(f for f in app.number_input if f.label == "Odległość od centrum (km)")
    distance.set_value(7.5).run()
    app.button(key="submit").click().run()
    assert api.payloads[-1]["centre_distance_km"] == 7.5
    assert "latitude" not in api.payloads[-1]
