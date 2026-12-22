# 10. A person promotes models

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

Promoting every model with a better score is risky, because the score
can be wrong. Promoting by hand without a comparison is guesswork.

## Decision

`make train` compares the new model with the one in production and
prints promote or hold. A person decides and runs
`make promote VERSION=n`.

## Consequences

- Promoting a version archives the previous one, so promoting an older
  version is the rollback.
- The advice assumes both models were scored the same way. After the
  switch to splitting by listing it said hold, although the lower error
  of the old model came from leakage. This is why a person decides.
