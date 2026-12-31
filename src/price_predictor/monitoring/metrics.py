"""Prometheus metrics exposed at ``/metrics``."""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

PREDICTION_REQUESTS = Counter(
    "price_predictor_prediction_requests_total",
    "Total prediction requests received.",
    labelnames=("outcome",),
)

PREDICTION_LATENCY = Histogram(
    "price_predictor_prediction_latency_seconds",
    "Wall-clock latency of a single prediction.",
)

MODEL_INFO = Gauge(
    "price_predictor_model_info",
    "1 for the model version this process serves; absent until it has loaded.",
    labelnames=("version",),
)
