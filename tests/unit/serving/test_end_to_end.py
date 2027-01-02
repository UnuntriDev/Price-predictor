"""A real request priced by a real model: the request fields must fit the model's columns."""

from __future__ import annotations

import pytest

from price_predictor.domain import PredictionRequest
from price_predictor.pipeline.training import fit_model, split_listings
from price_predictor.serving.predictor import ModelBackedPredictor
from unit.helpers import ServingRegistry, make_listings, request_fields

_OPTIONAL = {
    "property_type": "tenement",
    "floor": 2,
    "floor_count": 4,
    "build_year": 1990,
    "school_distance_km": 0.4,
    "clinic_distance_km": 0.5,
    "post_office_distance_km": 0.6,
    "kindergarten_distance_km": 0.3,
    "restaurant_distance_km": 0.2,
    "college_distance_km": 1.5,
    "pharmacy_distance_km": 0.3,
    "building_material": "brick",
    "condition": "premium",
    "has_elevator": True,
}


@pytest.fixture(scope="module")
def predictor() -> ModelBackedPredictor:
    train, calibration, _ = split_listings(make_listings(300))
    model = fit_model(train, calibration, "xgboost", {"n_estimators": 20, "max_depth": 3})
    # Otherwise the test below could not tell which of the two was used.
    assert abs(model.form_interval_ratio - model.interval_ratio) > 1e-3
    return ModelBackedPredictor(ServingRegistry(model), "price-predictor")


@pytest.mark.parametrize(
    ("optional", "ratio"),
    [({}, "form_interval_ratio"), (_OPTIONAL, "interval_ratio")],
    ids=["required only", "every field"],
)
def test_request_is_priced_with_the_interval_for_its_fields(
    predictor: ModelBackedPredictor, optional: dict[str, object], ratio: str
) -> None:
    result = predictor.predict(PredictionRequest(**request_fields(), **optional))
    assert result.interval_low is not None
    assert result.interval_high is not None
    assert 0 < result.interval_low < result.predicted_price < result.interval_high
    assert predictor._loaded is not None
    share = result.interval_high / result.predicted_price - 1
    assert share == pytest.approx(getattr(predictor._loaded.model, ratio), abs=1e-4)
