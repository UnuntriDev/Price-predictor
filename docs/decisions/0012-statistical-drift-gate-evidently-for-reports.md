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
  least 0.1. A category drifts above an index of 0.2. These limits
  are constants in `drift.py`, not settings.
- A number also drifts when its share of missing values moves by 10
  points, because the test sees only the values that are there.
- It looks at the 24 model features and the price. The price also drifts
  when the median price per m² moves by 5%, about half of the model's
  typical error. The change is measured within each city and averaged,
  weighted by the city's reference listings. Cities found on one side
  only are left out.
- Each listing counts once, in the month it first appears. Listings new
  in the latest month are compared with those new in the three months
  before it, or fewer if there is less data. The first month of a listing
  is worked out over the whole history.
- The command exits with 1 on drift and with 2 when it cannot run, for
  example when a monthly file cannot be opened, cannot be read as
  listings or has no rows. Any crash is 2 as well, because Python's own
  code for one is 1.
- Evidently only renders the HTML report. It is the dependency group
  `drift`, which `uv sync` installs on the host. The images do not have
  it, so `make drift` is the way to get the report. The result is printed
  before the report is written, and a report that fails does not change
  the exit code.
- A column that is empty in one of the two periods is reported as drifted,
  unless it is almost empty in the other one too. It is left out of the
  HTML report, because Evidently refuses a column without values.

## Consequences

- An Evidently upgrade can break one file, `evidently_report.py`.
- The two can disagree. Above 1,000 rows Evidently uses other tests by
  default.
- The check reports drift but does not stop anything. A scheduler can
  act on the exit code. It should call
  `python -m price_predictor.monitoring.job` directly, because GNU make
  returns 2 for any failed recipe.
- The check does not run the schema validation that training runs.
- With almost 200,000 rows a p-value alone flags very small differences.
  Before the size threshold the check reported 16 drifted columns for June
  2024, including the listing id and the month.
- With whole months compared, it then reported none, although prices
  were rising: 58% of the June rows are listings carried over from
  earlier months, and a rise of a few percent moves no test statistic
  past 0.1. This is why only new listings count.
- The median price of all new listings also moves with the mix of flats.
  Against the three months before, it rose by 1.5% in January 2024, while
  prices per m² within the cities rose by 5.3%. This is why the check
  compares within cities.
- Compared with all earlier months, a steadily rising market is drift
  almost every time: the price would be flagged in 9 of the 10 months
  that have an earlier one. Compared with the three months before, it is
  flagged in 4 of 10, October 2023 to January 2024. The city is flagged
  in March 2024.
- October and November 2023 are compared partly with August 2023. That is
  the first file, so every listing in it counts as new, old stock
  included. Without August the two months show +2.4% and +2.5% and are not
  flagged.
- For June 2024 the check flags none of the 25 columns and exits with 0.
  It compares 9,042 new listings with 24,882 from March to May. The price
  per m² is 0.9% higher.
- A slow, steady rise does not trigger the alarm, and nothing here
  measures how stale the served model is. `make evaluate` fits its own
  models and shows what a gap of two months cost in this data.
- The window counts the monthly files that are present. With a file
  missing it reaches one month further back. If the missing month is the
  one just before the latest, listings first seen in it count as new in
  the latest month.
- One month of data is an error. It used to be split in half and
  compared with itself.
