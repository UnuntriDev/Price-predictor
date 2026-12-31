# 12. Own drift check, Evidently for reports

- Status: accepted
- Date: 2026-05-19, amended 2026-12-31

## Context

Evidently changed its result format in versions 0.4, 0.6 and 0.7. Code
that reads those results breaks on upgrades.

## Decision

- The drift check uses the Kolmogorov-Smirnov test for numbers and the
  population stability index for categories, written with scipy.
- A number drifts only if the test is significant and its statistic is at
  least 0.1. A category drifts above an index of 0.2.
- A number also drifts when its share of missing values moves by 10
  points, because the test sees only the values that are there.
- It looks at the 24 model features and the price. The price also drifts
  when its median moves by 5%, about half of the model's typical error.
- Each listing counts once, in the month it first appears. Listings new
  in the latest month are compared with all earlier ones.
- The command exits with 1 on drift.
- Evidently only renders the HTML report.

## Consequences

- An Evidently upgrade can break one file, `evidently_report.py`.
- The two can disagree. Above 1,000 rows Evidently uses other tests by
  default.
- The check reports drift but does not stop anything. A scheduler can
  act on the exit code.
- With almost 200,000 rows a p-value alone flags very small differences.
  Before the size threshold the check reported 16 drifted columns for June
  2024, including the listing id and the month.
- With whole months compared, it then reported none, although prices
  were rising: 58% of the June rows are listings carried over from
  earlier months, and a rise of a few percent moves no test statistic
  past 0.1. For June 2024 it now reports the price: the median of new
  listings is 6.6% above that of earlier ones.
- One month of data is an error. It used to be split in half and
  compared with itself.
