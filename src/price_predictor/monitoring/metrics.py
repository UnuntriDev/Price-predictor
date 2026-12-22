"""Prometheus metric contract — dashboards point at these names."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

PREDICTION_REQUESTS = Counter(
    "price_predictor_prediction_requests_total",
    "Total prediction requests received.",
    labelnames=("outcome",),
)

PREDICTION_LATENCY = Histogram(
    "price_predictor_prediction_latency_seconds",
    "Wall-clock latency of a single prediction.",
)
