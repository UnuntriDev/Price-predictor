"""Streamlit demo: POSTs the form to the FastAPI on localhost:8000.

Supervisord wires both processes in the HF Space container (ADR 0004).
UI labels are Polish; API values stay lowercase ASCII to satisfy the
domain enums. Colours are in ``.streamlit/config.toml`` and ``style.css``.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import streamlit as st

from price_predictor.ui.locations import (
    CITY_NAMES,
    DISTRICT_CENTRE,
    DISTRICT_OTHER,
    DISTRICTS,
    LocationResolution,
    resolve_from_choice,
)

API_URL = os.environ.get("PP_INTERNAL_API_URL", "http://127.0.0.1:8000")
_TIMEOUT = 30

_PROPERTY_TYPES: dict[str, str] = {
    "": "Nie wiem",
    "apartmentBuilding": "Apartamentowiec",
    "blockOfFlats": "Blok",
    "tenement": "Kamienica",
}
_OWNERSHIP: dict[str, str] = {
    "condominium": "Pełna własność",
    "cooperative": "Spółdzielcze własnościowe",
    "udział": "Udział we własności",
}
_AMENITIES: dict[str, str] = {
    "has_parking": "Parking",
    "has_balcony": "Balkon",
    "has_elevator": "Winda",
    "has_security": "Ochrona",
    "has_storage": "Komórka lokatorska",
}

# Test-set results of the registered versions, from the README. /health has
# no metrics, so a version missing here gets a link to the registry instead.
_EVALUATION: dict[str, dict[str, str]] = {
    "4": {
        "Algorytm": "XGBoost",
        "Średni błąd (MAE)": "92 139 zł",
        "RMSE": "141 526 zł",
        "R²": "0,880",
        "Przedział 90%": "± 23,6% ceny, w teście objął 89,7% ogłoszeń",
    },
}
_REGISTRY_URL = "https://dagshub.com/UnuntriDev/Price-predictor.mlflow"
_REPO_URL = "https://github.com/UnuntriDev/Price-predictor"


def _call_predict(payload: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{API_URL}/predict",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        return body


# Streamlit re-runs the script top-to-bottom on every widget change;
# the cache avoids a fresh localhost roundtrip per keystroke.
@st.cache_data(ttl=30, show_spinner=False)
def _fetch_health() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=_TIMEOUT) as resp:
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return body
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def _error_message(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 503:
            return "Model jest chwilowo niedostępny. Spróbuj ponownie za chwilę."
        if exc.code == 422:
            return "Model nie przyjął tych danych. Sprawdź wartości w formularzu."
        return f"Nie udało się obliczyć ceny (błąd {exc.code}). Spróbuj ponownie."
    return "Brak połączenia z usługą wyceny. Spróbuj ponownie za chwilę."


def _floor_error(floor: int, floor_count: int) -> str | None:
    if floor <= floor_count:
        return None
    return f"Piętro mieszkania ({floor}) jest wyższe niż liczba pięter w budynku ({floor_count})."


def _group(value: float) -> str:
    """Digits grouped with a no-break space, as in 847 000."""
    return f"{round(value):,}".replace(",", "\u00a0")


def _fmt_price(value: float) -> str:
    """Rounded to 1,000 PLN: more digits would suggest precision the model lacks."""
    return f"{_group(round(value, -3))}\u00a0zł"


def _fmt_rooms(rooms: int) -> str:
    if rooms == 1:
        return "1 pokój"
    return f"{rooms} pokoje" if rooms in (2, 3, 4) else f"{rooms} pokoi"


def _margin_percent(price: int, high: int) -> int:
    """Interval as ± percent. The low end can be cut at zero, so use the high one."""
    return round((high - price) / price * 100)


def _facts(items: dict[str, str]) -> str:
    rows = "".join(f"<dt>{name}</dt><dd>{value}</dd>" for name, value in items.items())
    return f'<dl class="facts">{rows}</dl>'


def _summary(payload: dict[str, Any], location: LocationResolution) -> dict[str, str]:
    city = CITY_NAMES[payload["city"]]
    if location.centre_distance_km:
        distance = f"{location.centre_distance_km:.1f}".replace(".", ",")
        place = f"{city}, {location.label} ({distance} km od centrum)"
    else:
        place = f"{city}, centrum"
    building = f"{payload['build_year']} r."
    if "property_type" in payload:
        building = f"{_PROPERTY_TYPES[payload['property_type']]}, {building}"
    amenities = [label.lower() for key, label in _AMENITIES.items() if payload[key]]
    area = f"{payload['square_meters']:g}".replace(".", ",")
    return {
        "Lokalizacja": place,
        "Mieszkanie": f"{area} m², {_fmt_rooms(payload['rooms'])}, "
        f"piętro {payload['floor']} z {payload['floor_count']}",
        "Budynek": building,
        "Udogodnienia": ", ".join(amenities) or "brak",
    }


def _location_section() -> tuple[str, LocationResolution]:
    with st.container(key="section-location"):
        st.header("Lokalizacja", anchor=False)
        left, right = st.columns(2)
        city = left.selectbox("Miasto", list(CITY_NAMES), format_func=CITY_NAMES.__getitem__)
        districts = [place.label for place in DISTRICTS[city]]
        special = {DISTRICT_CENTRE: "Centrum miasta", DISTRICT_OTHER: "Inna (wpiszę adres)"}
        district = right.selectbox(
            "Dzielnica",
            [DISTRICT_CENTRE, *districts, DISTRICT_OTHER],
            format_func=lambda value: special.get(value, value),
            help="Służy do wyliczenia odległości od centrum. Sama nazwa nie wpływa na cenę.",
        )
        other = district == DISTRICT_OTHER
        address = st.text_input(
            "Adres (opcjonalnie)",
            placeholder=f"np. {districts[1]}, ul. Ogrodowa 5"
            if other
            else "Tylko dla dzielnicy „Inna”",
            disabled=not other,
            help="Szukamy w nim nazwy dzielnicy z listy. Samej ulicy nie rozpoznamy.",
        )
        location = resolve_from_choice(city, district, address)
        if other and not location.matched:
            st.caption(":orange[Nie znamy tego miejsca. Do wyceny przyjmiemy centrum miasta.]")
    return city, location


def _form() -> tuple[dict[str, Any], LocationResolution, bool]:
    """Draw the fields; return the request, the location and whether it is valid."""
    city, location = _location_section()

    with st.container(key="section-flat"):
        st.header("Parametry mieszkania", anchor=False)
        left, right = st.columns(2)
        square_meters = left.number_input("Powierzchnia (m²)", 25.0, 150.0, 55.0, step=1.0)
        rooms = right.number_input("Liczba pokoi", 1, 10, 3, step=1)
        left, right = st.columns(2)
        floor = left.number_input("Piętro", 0, 30, 2, step=1, help="Parter to 0.")
        ownership = right.selectbox(
            "Forma własności", list(_OWNERSHIP), format_func=_OWNERSHIP.__getitem__
        )

    with st.container(key="section-building"):
        st.header("Parametry budynku", anchor=False)
        left, right = st.columns(2)
        build_year = left.number_input("Rok budowy", 1850, 2024, 2010, step=1)
        floor_count = right.number_input("Liczba pięter w budynku", 1, 30, 5, step=1)
        floor_error = _floor_error(floor, floor_count)
        if floor_error:
            st.caption(f":red[{floor_error}]")
        left, right = st.columns(2)
        property_type = left.selectbox(
            "Typ budynku", list(_PROPERTY_TYPES), format_func=_PROPERTY_TYPES.__getitem__
        )
        poi_count = right.number_input(
            "Liczba usług w pobliżu",
            0,
            200,
            20,
            step=1,
            help=(
                "Szkoły, przychodnie, poczty, przedszkola, restauracje, uczelnie i apteki "
                "w promieniu około 500 m. W połowie ogłoszeń jest ich od 7 do 24."
            ),
        )

    with st.container(key="section-amenities"):
        st.header("Udogodnienia", anchor=False)
        with st.container(horizontal=True, gap="xsmall"):
            amenities = {
                key: st.checkbox(label, value=key == "has_balcony", width="content")
                for key, label in _AMENITIES.items()
            }

    payload: dict[str, Any] = {
        "city": city,
        "square_meters": float(square_meters),
        "rooms": int(rooms),
        "floor": int(floor),
        "floor_count": int(floor_count),
        "build_year": int(build_year),
        "latitude": location.latitude,
        "longitude": location.longitude,
        "centre_distance_km": location.centre_distance_km,
        "poi_count": int(poi_count),
        "ownership": ownership,
        **amenities,
    }
    if property_type:
        payload["property_type"] = property_type
    return payload, location, floor_error is None


def _start_prediction() -> None:
    st.session_state["pending"] = True


def _predict(payload: dict[str, Any], location: LocationResolution) -> None:
    """Call the API once and keep the outcome for the next run of the script."""
    outcome: dict[str, Any]
    try:
        outcome = {
            "payload": payload,
            "summary": _summary(payload, location),
            "result": _call_predict(payload),
        }
    except (urllib.error.URLError, TimeoutError) as exc:
        outcome = {"error": _error_message(exc)}
    st.session_state["outcome"] = outcome
    st.session_state["pending"] = False


def _show_result(outcome: dict[str, Any], payload: dict[str, Any]) -> None:
    result, square_meters = outcome["result"], outcome["payload"]["square_meters"]
    price, low, high = (
        result["predicted_price"],
        result.get("interval_low"),
        result.get("interval_high"),
    )
    interval = ""
    if low is not None and high is not None:
        interval = (
            f'<p class="interval"><span>Przedział 90% (± {_margin_percent(price, high)}%)</span>'
            f"<strong>od {_fmt_price(low)} do {_fmt_price(high)}</strong>"
            "<span>W danych testowych około 90% cen mieściło się w takim przedziale.</span></p>"
        )
    st.html(
        '<p class="price-label">Szacunkowa cena ofertowa</p>'
        f'<p class="price">{_fmt_price(price)}</p>'
        f'<p class="price-per-metre">{_group(round(price / square_meters, -2))}\u00a0zł/m²</p>'
        f"{interval}"
    )
    if payload != outcome["payload"]:
        st.caption(":orange[Dane w formularzu się zmieniły. Oszacuj cenę ponownie.]")
    st.html(_facts(outcome["summary"]))
    st.caption(
        "To szacunek ceny z ogłoszenia, a nie ceny sprzedaży. Model zna ceny do czerwca "
        "2024 i nie wie, w jakim stanie jest mieszkanie."
    )


def _about_model() -> None:
    info: dict[str, Any] = (_fetch_health() or {}).get("model_info") or {}
    if not info:
        status, version = "brak połączenia z usługą wyceny", ""
    elif info.get("loaded"):
        status, version = f"wczytany, etap {info['stage']}", info["version"]
    else:
        status, version = "wczytuje się", ""
    if not version:
        _fetch_health.clear()  # Check again on the next run, not in 30 seconds.

    with st.expander("O modelu"):
        facts = {"Status": status}
        if version:
            facts["Wersja"] = f"{info['name']} v{version}"
        facts |= _EVALUATION.get(version, {})
        facts["Dane"] = (
            "195 568 ogłoszeń sprzedaży (92 967 mieszkań) od sierpnia 2023 do czerwca 2024"
        )
        facts["Miasta"] = ", ".join(CITY_NAMES.values())
        st.html(_facts(facts))
        st.markdown(
            "**Ograniczenia**\n"
            "- Model uczył się na historycznych cenach **ofertowych**, a nie transakcyjnych. "
            "Wynik nie jest gwarantowaną ani aktualną wartością nieruchomości.\n"
            "- Z lokalizacji zna miasto i odległość od centrum, ale nie dzielnicę.\n"
            "- Formularz nie pyta o stan i materiał budynku, więc model traktuje je jako "
            "nieznane. Za odległości do szkoły, apteki i innych usług przyjmuje wartości "
            "typowe dla danych.\n\n"
            f"[Kod i opis projektu]({_REPO_URL}) oraz [rejestr modeli i metryki]({_REGISTRY_URL})"
        )


def main() -> None:
    """Render the valuation page."""
    st.set_page_config(page_title="PricePredictor", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    st.title("PricePredictor", anchor=False)
    st.html(
        '<p class="lead">Sprawdź szacunkową cenę ofertową mieszkania '
        "w jednym z 15 polskich miast.</p>"
    )

    pending = st.session_state.get("pending", False)
    form, side = st.columns([8, 5], gap="large")
    with form:
        payload, location, valid = _form()
        # Disabled while a request runs, so one click sends one request.
        st.button(
            "Obliczam cenę…" if pending else "Oszacuj cenę mieszkania",
            key="submit",
            type="primary",
            width="stretch",
            disabled=pending or not valid,
            on_click=_start_prediction,
        )
    outcome = st.session_state.get("outcome")
    # st.empty drops the previous content as soon as the spinner replaces it.
    with side, st.container(key="result"), st.empty():
        if pending:
            with st.spinner("Obliczam cenę…"):
                _predict(payload, location)
            st.rerun()
        with st.container():
            if outcome is None:
                st.caption("Uzupełnij dane i oszacuj cenę. Wynik pojawi się w tym miejscu.")
            elif "error" in outcome:
                st.error(outcome["error"])
                st.caption("Wpisane dane zostały w formularzu.")
            else:
                _show_result(outcome, payload)
    with st.container(key="about"):
        _about_model()


if __name__ == "__main__":
    main()
