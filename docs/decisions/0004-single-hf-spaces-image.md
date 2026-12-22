# 4. One image for the demo, the rest stays local

- Status: accepted
- Date: 2026-05-18

## Context

A Hugging Face Space is one container with one public port. The full
stack has seven services.

## Decision

- The Space image runs Streamlit on the public port 7860 and FastAPI on
  the internal port 8000. supervisord starts both.
- Postgres, MLflow, MinIO, Prometheus and Grafana run only in
  `docker-compose.yml`.

## Consequences

- The demo is free to host, and `docker-compose.spaces.yml` runs the
  same image locally.
- The demo has no monitoring and stores nothing.
- The API is not public, so it can be tried only through the form.
