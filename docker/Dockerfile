# syntax=docker/dockerfile:1.7
# Three images from one file: --target api, ui or spaces. `spaces` must stay
# the last stage: Hugging Face builds this file without a target.
# Pinned by digest, so that Hugging Face builds the bases CI tested. uv has a
# stage of its own because Dependabot reads only FROM lines.
FROM ghcr.io/astral-sh/uv:0.11.8@sha256:3b7b60a81d3c57ef471703e5c83fd4aaa33abcd403596fb22ab07db85ae91347 AS uv
FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base

FROM base AS builder

COPY --from=uv /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app
COPY pyproject.toml uv.lock ./

# The package on its own: the form needs it without the ML dependencies, and
# a code change does not reinstall those.
FROM builder AS package
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps --target /package .

FROM builder AS api-env
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

FROM builder AS ui-env
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --only-group ui

FROM api-env AS spaces-env
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --group ui --no-install-project

# ---------------------------------------------------------------------------
# Runtime: minimal, non-root, no build toolchain.
# ---------------------------------------------------------------------------
FROM base AS runtime

RUN groupadd --gid 1000 app && useradd --uid 1000 --gid app --create-home app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PP_LOGGING__JSON_OUTPUT=true

WORKDIR /app
# Only the folder itself: without PP_MLFLOW__TRACKING_URI MLflow creates its
# sqlite file there, and the API does not start if it cannot.
RUN chown app:app /app

# ---------------------------------------------------------------------------
FROM runtime AS api

# LightGBM's wheel loads the system's OpenMP runtime, which slim images lack.
RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=api-env /app/.venv /app/.venv
COPY --from=package /package /app/.venv/lib/python3.12/site-packages

# Numeric, so Kubernetes can check runAsNonRoot.
USER 1000:1000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:8000/health').status==200 else 1)"]

CMD ["uvicorn", "price_predictor.serving.asgi:get_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
FROM runtime AS ui

COPY --from=ui-env /app/.venv /app/.venv
COPY --from=package /package /app/.venv/lib/python3.12/site-packages
COPY src ./src

# Numeric, so Kubernetes can check runAsNonRoot.
USER 1000:1000
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u,sys; sys.exit(0 if u.urlopen('http://localhost:7860/_stcore/health').status==200 else 1)"]

CMD ["streamlit", "run", "src/price_predictor/ui/streamlit_app.py", \
     "--server.port", "7860", "--server.address", "0.0.0.0", \
     "--server.headless", "true"]

# ---------------------------------------------------------------------------
# Hugging Face Spaces (Docker SDK) image.
# One container, two processes via supervisord:
#   - Streamlit on :7860  (the public HF port)
#   - FastAPI   on :8000  (internal; Streamlit calls it over localhost)
# Postgres / MLflow / Prometheus / Grafana are NOT in this image - they
# only exist in docker-compose.yml for local runs (see README + ADR 0004).
# ---------------------------------------------------------------------------
FROM runtime AS spaces

# libgomp1: LightGBM's wheel loads the system's OpenMP runtime.
RUN apt-get update \
    && apt-get install --no-install-recommends -y supervisor libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# ADR 0011: the image is model-free. The Space pulls the production
# model from a REMOTE MLflow registry at startup. Supply these as
# Hugging Face Space *secrets/variables* at runtime (do NOT bake them):
#   PP_MLFLOW__TRACKING_URI   e.g. https://mlflow.example.com
#   PP_MLFLOW__REGISTRY_URI   (optional; defaults to the tracking URI)
#   PP_API__MODEL_NAME        (optional; default price-predictor)
#   PP_API__MODEL_STAGE       (optional; default production)
# If unset, settings fall back to local sqlite (no model) and the demo
# serves /predict -> 503 until a registry is configured.
COPY --from=spaces-env /app/.venv /app/.venv
COPY --from=package /package /app/.venv/lib/python3.12/site-packages
COPY src ./src
COPY docker/supervisord.conf /etc/supervisor/conf.d/price-predictor.conf

# Numeric, and the UID Hugging Face Spaces expects.
USER 1000:1000
EXPOSE 7860

# Both processes: supervisord keeps the container up when one of them is dead.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import urllib.request as u,sys; sys.exit(0 if all(u.urlopen(url).status==200 for url in ('http://localhost:7860/_stcore/health', 'http://localhost:8000/health')) else 1)"]

CMD ["supervisord", "-c", "/etc/supervisor/conf.d/price-predictor.conf"]
