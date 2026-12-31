# 10. A person promotes models

- Status: accepted
- Date: 2026-05-19, amended 2026-12-31

## Context

Promoting every model with a better score is risky, because the score
can be wrong. Promoting by hand without a comparison is guesswork.

## Decision

`make train` scores the new model and the one in production on the same
test listings and prints promote or hold. It says promote only when the
new model's error is at least 1% lower. A person decides and runs
`make promote VERSION=n`.

## Consequences

- Promoting a version archives the previous one, so promoting an older
  version is the rollback.
- MLflow archives without a lock. `make promote` checks afterwards which
  version is served and fails if two promotions overlapped.
- The advice used to compare the new error with a number stored when
  the old model was trained, on other rows. After the switch to
  splitting by listing it said hold, although the lower error of the old
  model came from leakage. Now both models answer the same listings.
- The test set is a hash of the building, so it does not change between
  runs. A model in production that was trained with another split has
  still seen part of it, and the comparison favours that model. This
  holds for every version registered before the split by building, and
  is why a person decides.
- Loading the model in production makes training slower and needs the
  registry's artifacts to be reachable.
