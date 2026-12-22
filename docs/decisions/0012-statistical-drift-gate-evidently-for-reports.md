# 12. Own drift check, Evidently for reports

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

Evidently changed its result format in versions 0.4, 0.6 and 0.7. Code
that reads those results breaks on upgrades.

## Decision

- The drift check uses the Kolmogorov-Smirnov test for numbers and the
  population stability index for categories, written with scipy.
- Evidently only renders the HTML report.

## Consequences

- An Evidently upgrade can break one file, `evidently_report.py`.
- The two can disagree. Above 1,000 rows Evidently uses other tests by
  default.
- The check reports drift but does not stop anything.
- With almost 200,000 rows the Kolmogorov-Smirnov test flags very small
  differences. A threshold on the size of the change is still missing.
