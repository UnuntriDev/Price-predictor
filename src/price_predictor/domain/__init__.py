"""Pure domain layer: Pydantic contracts, enums, and the error hierarchy.

This package has no I/O and no third-party dependencies beyond Pydantic.
It holds the request, response and registry contracts, the enums and the
error hierarchy that the other packages share.
"""

from __future__ import annotations

from price_predictor.domain.enums import (
    BuildingMaterial,
    CityEnum,
    ConditionType,
    ModelStage,
    OwnershipType,
    PropertyType,
)
from price_predictor.domain.exceptions import (
    DataError,
    FeatureError,
    ModelNotFoundError,
    ModelNotLoadedError,
    MonitoringError,
    PricePredictorError,
    RegistryError,
    SchemaValidationError,
    ServingError,
    TrainingError,
)
from price_predictor.domain.model_version import ModelVersion
from price_predictor.domain.prediction import PredictionRequest, PredictionResult

__all__ = [
    "BuildingMaterial",
    "CityEnum",
    "ConditionType",
    "DataError",
    "FeatureError",
    "ModelNotFoundError",
    "ModelNotLoadedError",
    "ModelStage",
    "ModelVersion",
    "MonitoringError",
    "OwnershipType",
    "PredictionRequest",
    "PredictionResult",
    "PricePredictorError",
    "PropertyType",
    "RegistryError",
    "SchemaValidationError",
    "ServingError",
    "TrainingError",
]
