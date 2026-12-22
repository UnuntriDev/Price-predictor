# 5. Protocol-first ports and constructor injection

- Status: accepted
- Date: 2026-05-18, amended 2026-12-22

## Context

Training and serving both talk to MLflow. Hard-wiring its client makes
the code untestable without a tracking server.

## Decision

- A dependency gets a `typing.Protocol` ("port") when callers need to
  swap it, in practice for a fake in tests. That is `ModelRegistry` and
  `PredictorService`.
- Everything else is a plain class or function. The first version had a
  port for every module, and nine of eleven had no consumer.
- Collaborators are passed via constructors / factory arguments.
- Domain models (`pydantic`) and dataframe schemas (`pandera`) are the
  stable contracts every layer depends on.

## Consequences

- Units test against fakes; no MLflow server needed.
- Swapping an adapter (e.g. registry backend) is a one-file change.
- A new port needs a second implementation or a test that uses it.
