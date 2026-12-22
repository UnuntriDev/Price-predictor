# 9. DVC remote on local MinIO

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

A model should be traceable to the exact data it was trained on, but the
CSV files are too large for Git.

## Decision

- DVC stores the checksum of `data/raw` in `data/raw.dvc`.
- The files go to an S3-compatible remote. Locally that is MinIO from
  `docker-compose.yml`. AWS S3 would need only another address.

## Consequences

- Git shows when the data changed.
- The remote is on the author's machine. Others download the dataset from
  Kaggle with `make data`. That also updates `data/raw.dvc`, so
  `git diff data/raw.dvc` shows whether it is still the same version.
- CI does not use the data. It only checks that the remote is configured.
