# 11. HF Space pulls the model from the remote registry at startup

- Status: accepted (wired)
- Date: 2026-05-19

## Context

The Hugging Face Space needs a model to serve. Either bake the artifact
into the image at build time, or fetch it from the remote MLflow
registry when the container starts.

## Decision

The Space **pulls the production model from the remote MLflow registry
at startup** (the `serving.asgi` composition root already resolves the
model by name + stage). The image stays model-free.

## Consequences

- Promoting a new model updates the demo on next restart — no image
  rebuild, no redeploy.
- Requires a reachable, authenticated remote MLflow tracking/registry
  server (a Phase 2 infra task) and startup-time network access.
- Cold start is slower (model download) and depends on registry
  availability — acceptable for a demo; a cached/bundled fallback can be
  revisited if it bites.

## Status note (wired)

`serving.app` runs a FastAPI **lifespan** that calls
`ModelBackedPredictor.warmup()` at startup. It starts loading the model
in a background thread and does not wait, because MLflow retries an
unreachable registry for about four minutes. `/health` answers right
away. `/predict` waits up to 20 seconds for the model, then returns 503,
and starts a new load if the last one failed. `docker/spaces.Dockerfile` is model-free and
documents the required runtime secrets; `docker-compose.spaces.yml`
parameterises them (`PP_MLFLOW__TRACKING_URI`,
`PP_MLFLOW__REGISTRY_URI`, `PP_API__MODEL_NAME`, `PP_API__MODEL_STAGE`).
**Still external:** standing up the hosted MLflow server and setting
the HF Space secrets is an operator task, not code.
