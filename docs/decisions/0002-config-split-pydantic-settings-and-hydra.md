# 2. Settings from the environment, model parameters from Hydra

- Status: accepted
- Date: 2026-05-18, amended 2026-12-22

## Context

There are two kinds of configuration. The registry address and the model
stage differ between a laptop and the demo. Model parameters differ
between experiments and belong in version control.

## Decision

- pydantic-settings reads `PP_` environment variables and `.env`.
- Hydra reads `configs/model` and accepts overrides such as
  `model=lightgbm`.

## Consequences

- Experiments are reviewable as YAML, and addresses never end up there.
- Two tools for a small project. Hydra earns its place only through
  overrides, and a plain YAML file would also work.
