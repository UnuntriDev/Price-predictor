"""Exception tree — one base, one ``except`` to cover the whole subsystem."""

from __future__ import annotations


class PricePredictorError(Exception):
    """Base class for every error raised by PricePredictor code."""


class DataError(PricePredictorError):
    """Listings could not be loaded or validated."""


class SchemaValidationError(DataError):
    """A dataframe failed its Pandera schema contract."""


class FeatureError(PricePredictorError):
    """Feature construction failed or produced an invalid frame."""


class TrainingError(PricePredictorError):
    """Model training failed."""


class RegistryError(PricePredictorError):
    """Base for model registry interactions."""


class ModelNotFoundError(RegistryError):
    """No model version matched the requested name/stage."""


class ServingError(PricePredictorError):
    """Base for the inference service."""


class ModelNotLoadedError(ServingError):
    """A prediction was requested before a model was loaded."""


class MonitoringError(PricePredictorError):
    """Drift detection or metrics emission failed."""
