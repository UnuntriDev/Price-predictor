"""Contract tests for prediction request/response models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from price_predictor.domain import (
    CityEnum,
    OwnershipType,
    PredictionRequest,
    PredictionResult,
)


def _req() -> dict[str, object]:
    return {
        "city": CityEnum.KRAKOW,
        "square_meters": 55.0,
        "rooms": 3,
        "centre_distance_km": 2.0,
        "poi_count": 8,
        "ownership": OwnershipType.COOPERATIVE,
        "has_parking": True,
        "has_balcony": False,
        "has_security": False,
        "has_storage": True,
    }


def test_minimal_request_constructs_with_optional_defaults() -> None:
    req = PredictionRequest(**_req())
    assert req.property_type is None
    assert req.build_year is None
    assert req.school_distance_km is None


def test_request_rejects_price_field() -> None:
    with pytest.raises(ValidationError):
        PredictionRequest(**_req(), price_pln=1)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("square_meters", 10.0),
        ("square_meters", 200.0),
        ("rooms", 0),
        ("latitude", 60.0),
        ("longitude", 30.0),
        ("poi_count", 10**30),
        ("centre_distance_km", float("inf")),
        ("school_distance_km", 1e300),
        ("ownership", "freehold"),
        # Offered by the API before, though no listing ever had it.
        ("property_type", "apartmentBlock"),
        ("city", "berlin"),
    ],
)
def test_request_rejects_out_of_range_or_unknown_value(field: str, value: object) -> None:
    with pytest.raises(ValidationError, match=field):
        PredictionRequest(**{**_req(), field: value})


def test_request_rejects_future_build_year() -> None:
    with pytest.raises(ValidationError, match="build_year"):
        PredictionRequest(**_req(), build_year=datetime.now(UTC).year + 1)


def test_result_defaults_intervals_to_none() -> None:
    res = PredictionResult(
        predicted_price=612_345,
        model_name="price-predictor",
        model_version="3",
        predicted_at=datetime(2026, 5, 19, tzinfo=UTC),
    )
    assert res.interval_low is None
    assert res.interval_high is None


def test_result_rejects_non_positive_price() -> None:
    with pytest.raises(ValidationError):
        PredictionResult(
            predicted_price=0,
            model_name="m",
            model_version="1",
            predicted_at=datetime(2026, 5, 19, tzinfo=UTC),
        )
