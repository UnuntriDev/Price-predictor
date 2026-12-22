# 8. Conformal prediction intervals

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

A single price hides how uncertain the estimate is. The options were
quantile regression, NGBoost and conformal prediction.

## Decision

Use split conformal prediction. After training, take the errors on a
separate calibration set as a share of the predicted price. Their 90%
quantile is the half-width of every interval, in percent.

## Consequences

- It works with any regressor and needs no change to training.
- 90% coverage holds on average, for new listings that resemble the
  calibration data. It does not hold for each price range, and it weakens
  as prices drift.
- The first version used errors in PLN, so every apartment got the same
  ±205,008 PLN. That covered almost all cheap apartments and 59% of the
  most expensive tenth. With percentages every tenth is between 84% and
  93%, and the average interval is 10% narrower.
- Models registered before this change (v1 to v3) keep their fixed width,
  so rolling back to them still works.
