"""Test data and fakes used by more than one test module."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl

from price_predictor.domain import (
    CityEnum,
    ModelStage,
    ModelVersion,
    OwnershipType,
    RegistryError,
)


def request_fields() -> dict[str, object]:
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


def make_listings(n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(7)
    sqm = rng.uniform(25, 150, n)
    rooms = rng.integers(1, 6, n)
    centre = rng.uniform(0.5, 12.0, n)
    price = 9_000 * sqm + 40_000 * rooms - 8_000 * centre + rng.normal(0, 4_000, n)
    return pl.DataFrame(
        {
            "id": [f"id-{i}" for i in range(n)],
            "city": rng.choice(["warszawa", "krakow", "gdansk"], n),
            "property_type": rng.choice(["blockOfFlats", "tenement"], n),
            "square_meters": sqm,
            "rooms": rooms,
            "floor": rng.integers(0, 12, n),
            "floor_count": rng.integers(1, 15, n),
            "build_year": rng.integers(1950, 2024, n),
            "latitude": rng.uniform(50.0, 54.0, n),
            "longitude": rng.uniform(15.0, 23.0, n),
            "centre_distance_km": centre,
            "poi_count": rng.integers(0, 60, n),
            "school_distance_km": rng.uniform(0.1, 3.0, n),
            "clinic_distance_km": rng.uniform(0.1, 3.0, n),
            "post_office_distance_km": rng.uniform(0.1, 3.0, n),
            "kindergarten_distance_km": rng.uniform(0.1, 3.0, n),
            "restaurant_distance_km": rng.uniform(0.1, 3.0, n),
            "college_distance_km": rng.uniform(0.1, 5.0, n),
            "pharmacy_distance_km": rng.uniform(0.1, 3.0, n),
            "ownership": rng.choice(["condominium", "cooperative", "udział"], n),
            "building_material": rng.choice(["brick", "concreteSlab"], n),
            "condition": rng.choice(["low", "premium"], n),
            "has_parking": rng.choice([True, False], n),
            "has_balcony": rng.choice([True, False], n),
            "has_elevator": rng.choice([True, False], n),
            "has_security": rng.choice([True, False], n),
            "has_storage": rng.choice([True, False], n),
            "price_pln": np.clip(price, 50_000, 5_000_000).astype(np.int64),
            "snapshot_month": ["2024-06"] * n,
        }
    )


class ServingRegistry:
    def __init__(
        self,
        model: Any | None,
        fail: bool = False,
        fail_get_version: bool = False,
    ) -> None:
        self._model = model
        self._fail = fail
        self._fail_get_version = fail_get_version
        self.params = {
            "algorithm": "xgboost",
            "rows": "201345",
            "first_month": "2024-01",
            "last_month": "2024-09",
            "seed": "42",
        }

    def log_and_register(
        self, model: Any, name: str, metrics: dict[str, float], params: dict[str, Any]
    ) -> ModelVersion:
        raise NotImplementedError

    def transition_stage(self, name: str, version: str, stage: ModelStage) -> ModelVersion:
        raise NotImplementedError

    def get_version(self, name: str, stage: ModelStage) -> ModelVersion:
        if self._fail_get_version:
            raise RegistryError("version boom")
        return ModelVersion(
            name=name,
            version="5",
            stage=stage,
            run_id="run-1",
            metrics={"mae": 85_384.0},
            params=self.params,
            created_at=datetime(2026, 5, 19, tzinfo=UTC),
        )

    def load_model(self, name: str, version: str) -> Any:
        if self._fail:
            raise RegistryError("boom")
        return self._model
