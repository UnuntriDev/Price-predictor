# 11. The demo downloads its model at startup

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

The model can be built into the demo image or downloaded from the MLflow
registry when the container starts.

## Decision

Download it. The API asks the registry for the version in the production
stage. The registry is hosted on DagsHub.

## Consequences

- A new model needs a restart, not a new image.
- The demo depends on DagsHub. MLflow retries a dead registry for about
  four minutes, so the API loads the model in a background thread.
  `/health` answers right away. `/predict` waits up to 20 seconds, then
  returns 503, and the next request tries again.
- The API keeps the model it loaded until it restarts.
