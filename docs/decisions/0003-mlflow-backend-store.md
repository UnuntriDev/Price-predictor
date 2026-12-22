# 3. MLflow on SQLite locally, on Postgres in compose

- Status: accepted
- Date: 2026-05-18, amended 2026-12-22

## Context

MLflow needs a database for runs and registered models. Local work
should need no services. The compose stack should resemble a real setup.

## Decision

- By default models go to `sqlite:///mlflow.db`.
- In compose an MLflow server stores them in Postgres.
- `PP_MLFLOW__TRACKING_URI` chooses between them.

## Consequences

- `make train` works right after `uv sync`.
- The two registries are separate. To train for the API in compose, set
  the variable to `http://localhost:5000`.
- SQLite allows one writer at a time, which is enough for one person.
