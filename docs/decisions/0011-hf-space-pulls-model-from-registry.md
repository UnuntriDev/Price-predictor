# 11. The demo downloads its model at startup

- Status: accepted
- Date: 2026-05-19, amended 2026-12-31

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
  returns 503 with `Retry-After`, and the next request tries again. The
  wait is `PP_API__LOAD_TIMEOUT_SECONDS`: behind a load balancer that
  checks `/ready`, 0 keeps waiting requests from holding worker threads.
- The API keeps the model it loaded until it restarts. It asks for the
  version once and loads that number, so `/health` names the model that
  really answers.
- A model is a pickle, and loading it runs code. Write access to the
  registry is therefore code execution in the API: the serving side gets
  a read-only credential, and the local MLflow listens on 127.0.0.1 only.
  MLflow 3.19 saves scikit-learn models with skops by default. That
  format refuses this project's own classes, and its list of allowed
  types is stored in the model, so it would not remove this risk. Models
  are saved with cloudpickle, as before.
