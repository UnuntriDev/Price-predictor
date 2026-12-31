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
- A new image could fail to load the model that is in production, or load
  it and fail to answer. Before a deploy, `deploy-spaces.yml` builds the
  image, starts it, waits up to five minutes for `/ready` and sends one
  request to `/predict`. If either fails, nothing is deployed.
- The check reads the registry in the secret `PP_MLFLOW__TRACKING_URI`,
  or the public one on DagsHub without it, so it always runs before a
  deploy. The login secrets `MLFLOW_TRACKING_USERNAME` and
  `MLFLOW_TRACKING_PASSWORD` are optional. It uses the default model name
  and stage, so it does not cover a Space that sets others.
- Without the secrets `HF_TOKEN` and `HF_SPACE_ID` the check and the push
  are skipped. A tag still publishes the API and form images.
- A push only starts a build on the Space, and the old container runs
  until it is done. The workflow therefore waits up to 30 minutes until
  the Space runs the new commit. Only then does a tag publish the API and
  form images. Deploys queue, so that two do not overlap.
- A tag must be `v` plus the version in `pyproject.toml`, so that an
  image tag names the version `/health` reports.
- The demo depends on DagsHub. MLflow retries a dead registry for about
  four minutes, so the API loads the model in a background thread.
  `/health` answers right away. `/predict` waits up to 20 seconds, then
  returns 503 with `Retry-After`, and the next request tries again. The
  wait is `PP_API__LOAD_TIMEOUT_SECONDS`: behind a load balancer that
  checks `/ready`, 0 keeps waiting requests from holding worker threads.
- At most 10 requests wait at a time; the others get the 503 at once. The
  server has 40 worker threads. If every request waited, the next ones
  would queue for a thread, past their own timeout.
- The API keeps the model it loaded until it restarts. It asks for the
  version once and loads that number, so `/health` names the model that
  really answers.
- `/health` also returns the test metrics stored with that version and its
  `algorithm`, `rows`, `first_month` and `last_month`. These four are null
  for a version registered without them. The form shows the metrics, the
  number of listings and the data period, and leaves out what is missing.
- The form shows the metrics measured with only its own fields (prefix
  `form_`). For a version without them it shows the ones for complete data
  and says so.
- A model is a pickle, and loading it runs code. Write access to the
  registry is therefore code execution in the API: the serving side gets
  a read-only credential, and the local MLflow listens on 127.0.0.1 only.
  MLflow 3.19 saves scikit-learn models with skops by default. That
  format refuses this project's own classes, and its list of allowed
  types is stored in the model, so it would not remove this risk. Models
  are saved with cloudpickle, as before.
