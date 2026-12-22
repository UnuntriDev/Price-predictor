# 8. Conformal prediction intervals

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

A single price hides how uncertain the estimate is. The options were
quantile regression, NGBoost and conformal prediction.

## Decision

Use split conformal prediction. After training, take the absolute errors
on a separate calibration set. Their 90% quantile is the half-width of
every interval.

## Consequences

- It works with any regressor and needs no change to training.
- 90% coverage holds on average, for new listings that resemble the
  calibration data. It does not hold for each price range, and it weakens
  as prices drift.
- The width is the same for every apartment. On the test set the interval
  covers 59% of the 10% of apartments with the highest predicted price.
  Calibrating on relative errors would be the next step.
