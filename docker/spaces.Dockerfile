# syntax=docker/dockerfile:1.7
# ---------------------------------------------------------------------------
# Hugging Face Spaces (Docker SDK) image.
# One container, two processes via supervisord:
#   - Streamlit on :7860  (the public HF port)
#   - FastAPI   on :8000  (internal; Streamlit calls it over localhost)
# Postgres / MLflow / Prometheus / Grafana are NOT in this image - they
# only exist in docker-compose.yml for local runs (see README + ADR 0004).
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable

FROM python:3.12-slim AS runtime

# libgomp1: LightGBM's wheel loads the system's OpenMP runtime.
RUN apt-get update \
    && apt-get install --no-install-recommends -y supervisor libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 app \
    && useradd --uid 1000 --gid app --create-home app

# ADR 0011: the image is model-free. The Space pulls the production
# model from a REMOTE MLflow registry at startup. Supply these as
# Hugging Face Space *secrets/variables* at runtime (do NOT bake them):
#   PP_MLFLOW__TRACKING_URI   e.g. https://mlflow.example.com
#   PP_MLFLOW__REGISTRY_URI   (optional; defaults to the tracking URI)
#   PP_API__MODEL_NAME        (optional; default price-predictor)
#   PP_API__MODEL_STAGE       (optional; default production)
# If unset, settings fall back to local sqlite (no model) and the demo
# serves /predict -> 503 until a registry is configured.
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PP_LOGGING__JSON_OUTPUT=true

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY src ./src
COPY docker/supervisord.conf /etc/supervisor/conf.d/price-predictor.conf

RUN chown -R app:app /app
# Numeric, and the UID Hugging Face Spaces expects.
USER 1000:1000
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:7860/_stcore/health').status==200 else 1)"]

CMD ["supervisord", "-c", "/etc/supervisor/conf.d/price-predictor.conf"]
