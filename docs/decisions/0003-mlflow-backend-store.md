# 3. MLflow on SQLite locally, on Postgres in compose

- Status: accepted
- Date: 2026-05-18, amended 2026-12-31

## Context

MLflow needs a database for runs and registered models. Local work
should need no services. The compose stack should resemble a real setup.

## Decision

- By default models go to `sqlite:///mlflow.db`.
- In compose an MLflow server stores them in Postgres.
- `PP_MLFLOW__TRACKING_URI` chooses between them.

## Consequences

- Training needs no running services: `make data`, then `make train`.
- The two registries are separate. To train for the API in compose, set
  the variable to `http://localhost:5000`.
- A newer MLflow migrates either database in place when it first opens it,
  and older versions cannot read it afterwards. Back it up before raising
  the MLflow version. The README has the commands.
- SQLite allows one writer at a time, which is enough for one person.
