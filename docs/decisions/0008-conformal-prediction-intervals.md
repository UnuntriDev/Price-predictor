# 8. Conformal prediction intervals

- Status: accepted
- Date: 2026-05-19, amended 2027-01-02

## Context

A single price hides how uncertain the estimate is. The options were
quantile regression, NGBoost and conformal prediction.

## Decision

Use split conformal prediction. After training, take the errors on a
separate calibration set as a share of the predicted price. Their 90%
quantile is the half-width of the interval, in percent.

There are two such widths, measured on the same calibration rows: one with
complete data, and one without the nine fields the form does not ask for.
A request that has none of the nine gets the second.

## Consequences

- It works with any regressor and needs no change to training.
- 90% coverage is an average over requests drawn like the calibration
  rows. It is not promised for each city or price range, and it weakens
  as prices drift. Repeated and linked listings meet the condition only
  approximately.
- On the test set the interval covers 89.4%. By tenth of the predicted
  price it covers from 81.1% (the dearest) to 92.7%, and by city from
  84.1% (Katowice, 832 rows) to 95.8% (Radom, 545 rows).
- With only the fields the form asks for the error is larger, so the
  interval is ±25.7% instead of ±23.0%. It covers 89.1%, and 79.9% of the
  dearest tenth. With the width for complete data it covered 85.7% and
  75.8%.
- An API request with some of the nine fields gets the narrower interval,
  which may then cover less than 90%.
- The first version used errors in PLN, so every apartment got the same
  width. On the same test set a fixed width covers only 57.7% of the
  dearest tenth, and the interval in percent is on average 12% narrower.
- Models registered before these changes keep the one width they have, in
  PLN (v1 to v3) or in percent (v4), so rolling back to them still works.
