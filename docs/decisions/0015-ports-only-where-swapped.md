# 15. Add a port only where something swaps the implementation

- Status: accepted
- Date: 2026-12-22
- Supersedes: [ADR 0005](0005-protocol-first-ports-and-di.md)

## Context

ADR 0005 put a `typing.Protocol` in front of every module. Of the eleven
ports, nine had one implementation and no code that took them by type.
Their only users were tests that checked `isinstance`.

## Decision

- A dependency gets a port when a caller has to swap it, for example for
  a fake in tests. Today that is `ModelRegistry` and `PredictorService`.
- Everything else is a plain class or function.
- Collaborators are still passed as arguments. `serving.asgi.get_app`
  wires the API, `scripts/train.py` wires training and
  `monitoring.job` wires the drift report.

## Consequences

- Training and serving are tested without an MLflow server.
- There is less code to read, and a port tells the reader that something
  really is swapped there.
- Adding a second implementation later means extracting a port first.
