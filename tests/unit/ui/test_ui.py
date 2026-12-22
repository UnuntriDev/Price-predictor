"""Form logic: locations, validation, and what happens around a request."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from email.message import Message
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from price_predictor.ui import main, streamlit_app
from price_predictor.ui.locations import (
    CITY_CENTRES,
    DISTRICT_CENTRE,
    DISTRICT_OTHER,
    _resolve_location,
    resolve_from_choice,
)
from price_predictor.ui.streamlit_app import _floor_error, _margin_percent, _marker_position


def test_main_is_callable() -> None:
    assert callable(main)


def test_resolve_location_matches_known_district() -> None:
    location = _resolve_location("warszawa", "Mokotów, okolice metra")

    assert location.matched is True
    assert location.label == "Mokotów"
    assert (location.latitude, location.longitude) != CITY_CENTRES["warszawa"]
    assert location.centre_distance_km > 0


def test_resolve_location_matches_accents_inside_address() -> None:
    location = _resolve_location("lodz", "ul. Piotrkowska 100, Śródmieście")

    assert location.matched is True
    assert location.label == "Śródmieście"


def test_resolve_location_falls_back_to_city_centre_for_unknown_text() -> None:
    location = _resolve_location("gdansk", "nieznane osiedle testowe")

    assert location.matched is False
    assert location.label == "Gdańsk centrum"
    assert (location.latitude, location.longitude) == CITY_CENTRES["gdansk"]
    assert location.centre_distance_km == 0.0


def testresolve_from_choice_centre_sentinel_uses_city_centre() -> None:
    location = resolve_from_choice("warszawa", DISTRICT_CENTRE, "")

    assert location.matched is True
    assert (location.latitude, location.longitude) == CITY_CENTRES["warszawa"]
    assert location.centre_distance_km == 0.0
    assert "centrum" in location.label.lower()


def testresolve_from_choice_named_district_picks_district_coords() -> None:
    location = resolve_from_choice("warszawa", "Ursynów", "")

    assert location.matched is True
    assert location.label == "Ursynów"
    assert (location.latitude, location.longitude) != CITY_CENTRES["warszawa"]
    assert location.centre_distance_km > 0


def testresolve_from_choice_other_with_hint_falls_back_to_fuzzy_match() -> None:
    location = resolve_from_choice("krakow", DISTRICT_OTHER, "Kazimierz, blisko Wisły")

    assert location.matched is True
    assert location.label == "Kazimierz"


def testresolve_from_choice_other_with_unknown_hint_flags_unmatched() -> None:
    location = resolve_from_choice("krakow", DISTRICT_OTHER, "zupełnie nieznany adres")

    assert location.matched is False
    assert (location.latitude, location.longitude) == CITY_CENTRES["krakow"]


def testresolve_from_choice_unknown_district_raises() -> None:
    # Programmer error: the UI builds the dropdown from DISTRICTS, so a
    # label not present in the city's list should surface loudly, not
    # silently degrade to the city centre.
    with pytest.raises(ValueError, match="unknown district"):
        resolve_from_choice("warszawa", "Atlantyda", "")


def testresolve_from_choice_other_without_hint_uses_centre_silently() -> None:
    location = resolve_from_choice("gdansk", DISTRICT_OTHER, "")

    # No hint => no warning => matched stays True (= "user accepts centre").
    assert location.matched is True
    assert (location.latitude, location.longitude) == CITY_CENTRES["gdansk"]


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
        self.payloads: list[dict[str, Any]] = []

    def __call__(self, request: Any, timeout: float) -> BytesIO:
        if isinstance(request, str):
            return BytesIO(b"{}")
        self.payloads.append(json.loads(request.data))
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
