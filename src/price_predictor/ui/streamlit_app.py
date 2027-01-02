"""Streamlit demo: POSTs the form to the FastAPI on localhost:8000.

Supervisord wires both processes in the HF Space container (ADR 0004).
UI labels are Polish; API values stay lowercase ASCII to satisfy the
domain enums. Colours are in ``.streamlit/config.toml`` and ``style.css``.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from base64 import b64encode
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path
from typing import Any
from uuid import uuid4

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
# Most prices take a fraction of a second, too short to see that a new one has come.
_MIN_WAIT_S = 2.0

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

_MONTHS_GENITIVE = (
    "stycznia",
    "lutego",
    "marca",
    "kwietnia",
    "maja",
    "czerwca",
    "lipca",
    "sierpnia",
    "września",
    "października",
    "listopada",
    "grudnia",
)

_ALGORITHM_NAMES = {"xgboost": "XGBoost", "lightgbm": "LightGBM", "catboost": "CatBoost"}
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


# A dropped connection or a non-JSON answer is not a URLError.
_REQUEST_ERRORS = (OSError, http.client.HTTPException, ValueError)


# Streamlit re-runs the script top-to-bottom on every widget change;
# the cache avoids a fresh localhost roundtrip per keystroke.
@st.cache_data(ttl=30, show_spinner=False)
def _fetch_health() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{API_URL}/health", timeout=_TIMEOUT) as resp:
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return body
    except _REQUEST_ERRORS:
        return None


def _model_info() -> dict[str, Any]:
    return (_fetch_health() or {}).get("model_info") or {}


def _model_info_of(version: str) -> dict[str, Any]:
    """Details of the version that gave a price; empty if /health names another one."""
    if _model_info().get("version") != version:
        _fetch_health.clear()  # Cached before the API restarted with this version.
    info = _model_info()
    return info if info.get("version") == version else {}


def _error_message(exc: Exception) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        if exc.code == 503:
            return "Model jest chwilowo niedostępny. Spróbuj ponownie za chwilę."
        if exc.code == 422:
            return "Model nie przyjął tych danych. Sprawdź wartości w formularzu."
        return f"Nie udało się obliczyć ceny (błąd {exc.code}). Spróbuj ponownie."
    if not isinstance(exc, _REQUEST_ERRORS):
        return "Nie udało się obliczyć ceny. Spróbuj ponownie."
    return "Brak połączenia z usługą wyceny. Spróbuj ponownie za chwilę."


def _floor_error(floor: int, floor_count: int) -> str | None:
    if floor <= floor_count:
        return None
    return f"Piętro mieszkania ({floor}) jest wyższe niż liczba pięter w budynku ({floor_count})."


def _group(value: float) -> str:
    """Digits grouped with a no-break space, as in 847 000."""
    return f"{round(value):,}".replace(",", "\u00a0")


def _fmt_zloty(value: float) -> str:
    return f"{_group(value)}\u00a0zł"


def _fmt_price(value: float) -> str:
    """Rounded to 1,000 PLN: more digits would suggest precision the model lacks."""
    return _fmt_zloty(round(value, -3))


def _fmt_percent(share: float) -> str:
    return f"{share * 100:.1f}%".replace(".", ",")


def _fmt_score(value: float) -> str:
    return f"{value:.3f}".replace(".", ",")


# How the figures that /health passes on from the registry are shown:
# label, format, tooltip. A version registered without one simply shows fewer.
_METRIC_VIEWS: dict[str, tuple[str, Callable[[float], str], str]] = {
    "mae": (
        "MAE",
        _fmt_zloty,
        "Średni błąd: o tyle przeciętnie wycena mija się z ceną ofertową.",
    ),
    "rmse": ("RMSE", _fmt_zloty, "Błąd, w którym duże pomyłki liczą się mocniej niż małe."),
    "r2": ("R²", _fmt_score, "Jaką część różnic w cenach wyjaśnia model. Najlepszy wynik to 1."),
    "interval_coverage": (
        "Pokrycie przedziału",
        _fmt_percent,
        "Tyle cen w danych testowych zmieściło się w przedziale.",
    ),
}
_COMPLETE_DATA_NOTE = (
    "Zmierzono to na pełnych danych. Formularz pomija część pól, więc wycena z niego jest "
    "mniej dokładna."
)


def _figures(info: dict[str, Any]) -> tuple[dict[str, float], bool]:
    """Metrics to show, and whether they were measured on the form's fields alone."""
    metrics = info.get("metrics") or {}
    form = {k.removeprefix("form_"): v for k, v in metrics.items() if k.startswith("form_")}
    return form or metrics, bool(form)


def _fmt_rooms(rooms: int) -> str:
    if rooms == 1:
        return "1 pokój"
    return f"{rooms} pokoje" if rooms in (2, 3, 4) else f"{rooms} pokoi"


def _fmt_month(month: str | None) -> str | None:
    """Genitive, as the period needs it: 2023-08 is "sierpnia 2023".

    None if missing or malformed: the registry's tags can be edited by hand.
    """
    match = re.fullmatch(r"([0-9]{4})-(0[1-9]|1[0-2])", month or "")
    return f"{_MONTHS_GENITIVE[int(match[2]) - 1]} {match[1]}" if match else None


def _data_period(info: dict[str, Any]) -> str | None:
    """Months of the training data, or None for a version registered without them."""
    first, last = _fmt_month(info.get("first_month")), _fmt_month(info.get("last_month"))
    return f"od {first} do {last}" if first and last else None


def _margin_percent(price: int, high: int) -> int:
    """Interval as ± percent. The low end can be cut at zero, so use the high one."""
    return round((high - price) / price * 100)


def _marker_position(price: int, low: int, high: int) -> float:
    """Where the price falls between low and high, in percent."""
    return (price - low) / (high - low) * 100


def _facts(items: dict[str, str]) -> str:
    # The name of the algorithm is a tag, which can be edited by hand in the registry.
    rows = "".join(f"<dt>{name}</dt><dd>{escape(value)}</dd>" for name, value in items.items())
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
        st.header("Lokalizacja", anchor=False, icon=":material/location_on:")
        left, right = st.columns(2)
        city = left.selectbox("Miasto", list(CITY_NAMES), format_func=CITY_NAMES.__getitem__)
        districts = [place.label for place in DISTRICTS[city]]
        special = {DISTRICT_CENTRE: "Centrum miasta", DISTRICT_OTHER: "Inna (podam odległość)"}
        district = right.selectbox(
            "Dzielnica",
            [DISTRICT_CENTRE, *districts, DISTRICT_OTHER],
            format_func=lambda value: special.get(value, value),
            help="Służy do wyliczenia odległości od centrum. Sama nazwa nie wpływa na cenę.",
        )
        distance = 0.0
        if district == DISTRICT_OTHER:
            distance = st.number_input(
                "Odległość od centrum (km)",
                0.0,
                17.0,
                4.0,
                step=0.5,
                help="W linii prostej. W połowie ogłoszeń to od 2 do 6 km.",
            )
        location = resolve_from_choice(city, district, distance)
    return city, location


def _form() -> tuple[dict[str, Any], LocationResolution, bool]:
    """Draw the fields; return the request, the location and whether it is valid."""
    city, location = _location_section()

    with st.container(key="section-flat"):
        st.header("Parametry mieszkania", anchor=False, icon=":material/home:")
        left, right = st.columns(2)
        square_meters = left.number_input("Powierzchnia (m²)", 25.0, 150.0, 55.0, step=1.0)
        rooms = right.number_input("Liczba pokoi", 1, 10, 3, step=1)
        left, right = st.columns(2)
        floor = left.number_input(
            "Piętro",
            0,
            30,
            2,
            step=1,
            help="Parter to 0. Dane nie odróżniają parteru, więc liczymy go jak typowe piętro.",
        )
        ownership = right.selectbox(
            "Forma własności", list(_OWNERSHIP), format_func=_OWNERSHIP.__getitem__
        )

    with st.container(key="section-building"):
        st.header("Parametry budynku", anchor=False, icon=":material/apartment:")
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
        st.header("Udogodnienia", anchor=False, icon=":material/checklist:")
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
        "centre_distance_km": location.centre_distance_km,
        "poi_count": int(poi_count),
        "ownership": ownership,
        **amenities,
    }
    if property_type:
        payload["property_type"] = property_type
    return payload, location, floor_error is None


def _start_prediction() -> None:
    st.session_state["request"] = {}


def _predict(payload: dict[str, Any], location: LocationResolution) -> None:
    """Call the API once and keep the outcome for the next run of the script.

    A change in the form stops the script at its next Streamlit call and starts
    it again. The request runs in its own thread, so that the new run can wait
    for the same answer. It stays in the session until its outcome is stored.
    """
    request: dict[str, Any] = st.session_state["request"]
    outcome: dict[str, Any]
    try:
        if not request:
            request.update(
                payload=payload,
                summary=_summary(payload, location),
                show_at=time.monotonic() + _MIN_WAIT_S,
                answer=ThreadPoolExecutor(max_workers=1).submit(_call_predict, payload),
            )
        result = request["answer"].result()
        info = _model_info_of(result["model_version"])
        outcome = {
            "payload": request["payload"],
            "summary": request["summary"],
            "result": result,
            # Kept with the price: a restart may start serving another version.
            "data_period": _data_period(info),
            "figures": _figures(info),
        }
        time.sleep(max(0.0, request["show_at"] - time.monotonic()))
    except Exception as exc:  # Anything not caught here would leave the button disabled.
        if not isinstance(exc, _REQUEST_ERRORS):
            logging.getLogger(__name__).exception("prediction failed")
        outcome = {"error": _error_message(exc)}
    st.session_state["outcome"] = outcome
    st.session_state["request"] = None


def _skeleton(*, scroll: bool) -> None:
    """The shape of the result while it is being worked out; keep it like ``_show_result``.

    ``scroll`` moves the page to it: it is below the form and may be out of sight.
    """
    script = (
        "<script>document.querySelector('.st-key-result').scrollIntoView({behavior: "
        "matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});"
        # The browser runs a script again only if its text has changed.
        f"// {uuid4()}\n</script>"
    )
    fact = '<dt><i style="width: 80px"></i></dt><dd><i style="width: 160px"></i></dd>'
    st.html(
        '<div class="skeleton"><div>'
        '<p class="note" role="status">Obliczam cenę…</p>'
        '<p class="price"><i style="width: 45%"></i></p>'
        '<p class="note"><i style="width: 65%"></i></p></div>'
        '<div class="interval"><p class="note"><i style="width: 30%"></i></p>'
        '<div class="range"></div>'
        '<div class="range-ends"><i style="width: 80px"></i><i style="width: 80px"></i></div>'
        '<p class="note"><i style="width: 100%"></i><i style="width: 60%"></i></p></div>'
        f'<dl class="facts">{fact * 4}</dl>'
        '<p class="note"><i style="width: 100%"></i><i style="width: 20%"></i></p></div>'
        f"{script if scroll else ''}",
        unsafe_allow_javascript=scroll,
    )


def _coverage_note(metrics: dict[str, float], for_form: bool) -> str:
    """How often such intervals were right, as far as the served version tells."""
    coverage = metrics.get("interval_coverage")
    if coverage is None:
        return "Przedział nie jest gwarancją dla tego mieszkania."
    fields = " przy polach, o które pyta formularz" if for_form else ""
    return (
        f"W danych testowych takie przedziały objęły {_fmt_percent(coverage)} cen "
        f"ofertowych{fields}. {'' if for_form else _COMPLETE_DATA_NOTE + ' '}"
        "To wynik dla całego zbioru, a nie gwarancja dla tego mieszkania."
    )


def _interval_chart(price: int, low: int, high: int, note: str) -> str:
    """A line from low to high with the prediction marked where it really falls."""
    position = _marker_position(price, low, high)
    return (
        '<div class="interval">'
        f'<p class="note">Prawdopodobny przedział (± {_margin_percent(price, high)}%)</p>'
        f'<div class="range" role="img" aria-label="Szacunek {_fmt_price(price)} w przedziale '
        f'od {_fmt_price(low)} do {_fmt_price(high)}">'
        f'<span style="left: {position:.1f}%"></span></div>'
        f'<div class="range-ends"><span>{_fmt_price(low)}</span>'
        f"<span>{_fmt_price(high)}</span></div>"
        f'<p class="note">{note}</p></div>'
    )


def _show_result(outcome: dict[str, Any], payload: dict[str, Any]) -> None:
    result, square_meters = outcome["result"], outcome["payload"]["square_meters"]
    price = result["predicted_price"]
    period = outcome["data_period"]
    source = f", według ogłoszeń {period}" if period else ""
    low, high = result.get("interval_low"), result.get("interval_high")
    if payload != outcome["payload"]:
        st.caption(
            ":orange[Formularz się zmienił. Ten wynik dotyczy wcześniej wysłanych "
            "parametrów, podanych niżej.]"
        )
    st.html(
        '<p class="note">Szacunkowa cena ofertowa</p>'
        f'<p class="price">{_fmt_price(price)}</p>'
        f'<p class="note">{_group(round(price / square_meters, -2))}\u00a0zł/m²{source}</p>'
    )
    if low is not None and high is not None:
        st.html(_interval_chart(price, low, high, _coverage_note(*outcome["figures"])))
    st.html(_facts(outcome["summary"]))
    st.caption(
        "To szacunek historycznej ceny z ogłoszenia, a nie aktualna wartość rynkowa ani "
        "cena sprzedaży. Model nie zna stanu mieszkania."
    )


def _about_model() -> None:
    info = _model_info()
    if not info:
        status, version = "brak połączenia z usługą wyceny", ""
    elif info.get("loaded"):
        status, version = f"wczytany, etap {info['stage']}", info["version"]
    else:
        status, version = "wczytuje się", ""
    if not version:
        _fetch_health.clear()  # Check again on the next run, not in 30 seconds.

    metrics, for_form = _figures(info)
    algorithm, rows, period = info.get("algorithm"), info.get("rows"), _data_period(info)
    with st.expander("O modelu"):
        shown = [name for name in _METRIC_VIEWS if name in metrics]
        if shown:
            with st.container(horizontal=True):
                for name in shown:
                    label, fmt, meaning = _METRIC_VIEWS[name]
                    dearest = metrics.get("interval_coverage_top_decile")
                    if name == "interval_coverage" and dearest is not None:
                        meaning += (
                            f" Dla najdroższej dziesiątej części wycen było to "
                            f"{_fmt_percent(dearest)}."
                        )
                    st.metric(label, fmt(metrics[name]), help=meaning, width=140)
            st.caption(
                "Wyniki dla danych testowych, w których wypełniono tylko pola z formularza."
                if for_form
                else _COMPLETE_DATA_NOTE
            )
        facts = {"Model": f"{info['name']} v{version}, {status}" if version else status}
        if algorithm:
            facts["Algorytm"] = _ALGORITHM_NAMES.get(algorithm, algorithm)
        if rows and period:
            facts["Ogłoszenia"] = f"{_group(rows)}, {period}"
        facts["Miasta"] = ", ".join(CITY_NAMES.values())
        st.html(_facts(facts))
        with st.container(key="limits"):
            st.markdown(
                "**Ograniczenia**\n"
                "- Model uczył się na historycznych cenach **ofertowych**, a nie transakcyjnych. "
                "Wynik nie jest gwarantowaną ani aktualną wartością nieruchomości.\n"
                "- Z lokalizacji zna miasto i odległość od centrum, ale nie dzielnicę.\n"
                "- Formularz nie pyta o stan i materiał budynku, więc model traktuje je jako "
                "nieznane. Za odległości do szkoły, apteki i innych usług przyjmuje wartości "
                "typowe dla danych.\n\n"
                f"[Kod i opis projektu]({_REPO_URL}) oraz "
                f"[rejestr modeli i metryki]({_REGISTRY_URL})"
            )


def main() -> None:
    """Render the valuation page."""
    here = Path(__file__).parent
    st.set_page_config(
        page_title="PricePredictor: szacunkowe ceny mieszkań",
        page_icon=here / "favicon.svg",
        layout="centered",
    )
    st.html(here / "style.css")
    # As an image: st.html removes inline SVG.
    logo = b64encode((here / "favicon.svg").read_bytes()).decode()
    st.html(
        f'<h1><img src="data:image/svg+xml;base64,{logo}" alt="">PricePredictor</h1>'
        '<p class="lead">Sprawdź szacunkową cenę ofertową mieszkania '
        "w jednym z 15 polskich miast.</p>"
    )

    pending = st.session_state.get("request") is not None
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
    outcome: dict[str, Any] = st.session_state.get("outcome") or {}
    # Always there, so that the section below keeps its place and stays open.
    with st.container():
        if pending or outcome:
            # st.empty drops the previous content as soon as the skeleton replaces it.
            with st.container(key="result"), st.empty():
                if pending:
                    # Empty until the request is sent, so a later run does not scroll again.
                    _skeleton(scroll=not st.session_state["request"])
                else:
                    with st.container():
                        if "error" in outcome:
                            st.error(outcome["error"])
                            st.caption("Wpisane dane zostały w formularzu.")
                        else:
                            _show_result(outcome, payload)
    with st.container(key="about"):
        _about_model()
    # Last, because it waits: everything above is on the page by then.
    if pending:
        _predict(payload, location)
        st.rerun()


if __name__ == "__main__":
    main()
