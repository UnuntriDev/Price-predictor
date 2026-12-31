"""Contract tests for prediction request/response models."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from price_predictor.domain import (
    PredictionRequest,
    PredictionResult,
)
from unit.helpers import request_fields


def test_minimal_request_constructs_with_optional_defaults() -> None:
    req = PredictionRequest(**request_fields())
    assert req.property_type is None
    assert req.build_year is None
    assert req.school_distance_km is None


def test_request_rejects_price_field() -> None:
    with pytest.raises(ValidationError):
        PredictionRequest(**request_fields(), price_pln=1)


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
        PredictionRequest(**{**request_fields(), field: value})


def test_request_rejects_future_build_year() -> None:
    with pytest.raises(ValidationError, match="build_year"):
        PredictionRequest(**request_fields(), build_year=datetime.now(UTC).year + 1)


def test_request_rejects_floor_above_the_building() -> None:
    with pytest.raises(ValidationError, match="floor_count"):
        PredictionRequest(**request_fields(), floor=3, floor_count=2)


@pytest.mark.parametrize(
    "floors",
    [{"floor": 2, "floor_count": 2}, {"floor": 0, "floor_count": 0}, {"floor": 3}],
)
def test_request_accepts_floor_within_the_building(floors: dict[str, int]) -> None:
    PredictionRequest(**request_fields(), **floors)


def test_result_rejects_non_positive_price() -> None:
    with pytest.raises(ValidationError):
        PredictionResult(
            predicted_price=0,
            model_name="m",
            model_version="1",
            predicted_at=datetime(2026, 5, 19, tzinfo=UTC),
        )
