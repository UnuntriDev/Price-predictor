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
A request gets the second if any of the seven distances to amenities is
missing. They are the part of the nine that matters most, and 97% of the
rows of the complete data have all of them.

## Consequences

- It works with any regressor and needs no change to training.
- 90% coverage is an average over requests drawn like the calibration
  rows. It is not promised for each city or price range, and it weakens
  as prices drift. Repeated and linked listings meet the condition only
  approximately.
- On the test set the interval covers 89.4%. By tenth of the predicted
  price it covers from 81.3% (the dearest) to 92.8%, and by city from
  84.1% (Katowice, 832 rows) to 95.8% (Radom, 545 rows).
- With only the fields the form asks for the error is larger, so the
  interval is ±25.7% instead of ±23.0%. It covers 89.1%, and 79.9% of the
  dearest tenth. With the width for complete data it covered 85.7% and
  75.8%.
- On the test set the second width also holds for an API request with only
  some of the nine: with the condition or the material but no distance it
  covers 90.4%, and with the distance to a school alone 89.2%. The first
  width would cover 87.5% and 85.8%.
- The first version used errors in PLN, so every apartment got the same
  width. On the same test set a fixed width covers only 57.7% of the
  dearest tenth, and the interval in percent is on average 12% narrower.
- Models registered before these changes keep the one width they have, in
  PLN (v1 to v3) or in percent (v4), so rolling back to them still works.
