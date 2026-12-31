"""Inference request and response models (ADR 0014)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from price_predictor.domain import constants
from price_predictor.domain.enums import (
    BuildingMaterial,
    CityEnum,
    ConditionType,
    OwnershipType,
    PropertyType,
)
from price_predictor.domain.validation import NonEmptyStr, validate_build_year_not_future

_OptDist = Annotated[float | None, Field(default=None, ge=0.0, le=constants.DISTANCE_KM_MAX)]


class PredictionRequest(BaseModel):
    """What a caller sends to ``/predict``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    city: CityEnum
    property_type: PropertyType | None = None
    square_meters: Annotated[
        float,
        Field(ge=constants.SQUARE_METERS_MIN, le=constants.SQUARE_METERS_MAX),
    ]
    rooms: Annotated[int, Field(ge=constants.ROOMS_MIN, le=constants.ROOMS_MAX)]
    floor: Annotated[
        int | None, Field(default=None, ge=constants.FLOOR_MIN, le=constants.FLOOR_MAX)
    ]
    floor_count: Annotated[int | None, Field(default=None, ge=0, le=constants.FLOOR_MAX)]
    build_year: Annotated[int | None, Field(default=None, ge=constants.BUILD_YEAR_MIN)]
    # Not model inputs: the location reaches the model as the city and the
    # distance from its centre. Still accepted, so that existing callers work.
    latitude: Annotated[
        float | None,
        Field(
            default=None,
            ge=constants.LATITUDE_MIN,
            le=constants.LATITUDE_MAX,
            deprecated=True,
        ),
    ]
    longitude: Annotated[
        float | None,
        Field(
            default=None,
            ge=constants.LONGITUDE_MIN,
            le=constants.LONGITUDE_MAX,
            deprecated=True,
        ),
    ]
    centre_distance_km: Annotated[float, Field(ge=0.0, le=constants.DISTANCE_KM_MAX)]
    poi_count: Annotated[int, Field(ge=0, le=constants.POI_COUNT_MAX)]
    school_distance_km: _OptDist
    clinic_distance_km: _OptDist
    post_office_distance_km: _OptDist
    kindergarten_distance_km: _OptDist
    restaurant_distance_km: _OptDist
    college_distance_km: _OptDist
    pharmacy_distance_km: _OptDist
    ownership: OwnershipType
    building_material: BuildingMaterial | None = None
    condition: ConditionType | None = None
    has_parking: bool
    has_balcony: bool
    has_elevator: bool | None = None
    has_security: bool
    has_storage: bool

    @model_validator(mode="after")
    def _build_year_not_future(self) -> Self:
        """No build years past today."""
        validate_build_year_not_future(self.build_year)
        return self

    @model_validator(mode="after")
    def _floor_within_building(self) -> Self:
        """No floor above the top one."""
        if (
            self.floor is not None
            and self.floor_count is not None
            and self.floor > self.floor_count
        ):
            msg = f"floor {self.floor} exceeds floor_count {self.floor_count}"
            raise ValueError(msg)
        return self


class PredictionResult(BaseModel):
    """Point estimate + optional conformal interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predicted_price: Annotated[int, Field(gt=0)]
    interval_low: Annotated[int | None, Field(default=None, ge=0)]
    interval_high: Annotated[int | None, Field(default=None, ge=0)]
    model_name: NonEmptyStr
    model_version: NonEmptyStr
    predicted_at: datetime
