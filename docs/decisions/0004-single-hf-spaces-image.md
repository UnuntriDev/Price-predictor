# 4. One image for the demo, the rest stays local

- Status: accepted
- Date: 2026-05-18, amended 2026-12-31

## Context

A Hugging Face Space is one container with one public port. The full
stack has seven services.

## Decision

- The Space image runs Streamlit on the public port 7860 and FastAPI on
  the internal port 8000. supervisord starts both.
- Postgres, MLflow, MinIO, Prometheus and Grafana run only in
  `docker-compose.yml`.
- One `docker/Dockerfile` builds the API, form and Space images, each as
  a target. The Space is the last stage, because Hugging Face builds the
  file without a target. MLflow has its own `docker/mlflow.Dockerfile`.
- The form's image holds Streamlit and this package, without the ML
  libraries. Streamlit is the dependency group `ui` for that reason.
- The base images are pinned by digest, so that Hugging Face builds on
  the same bases that CI tested.
- The health check of the Space image asks both the form and the API,
  because supervisord keeps the container up when one of them is dead.

## Consequences

- The demo is free to host, and `docker-compose.spaces.yml` runs the
  same image locally.
- The demo has no monitoring and stores nothing.
- In the images the API logs one JSON object per line, including the lines
  of uvicorn and MLflow. Every request gets an id, taken from
  `X-Request-ID` or generated, which is in its log lines and its response.
  Streamlit and supervisord still write plain text.
- The API is not public, so it can be tried only through the form.
