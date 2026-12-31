# 10. A person promotes models

- Status: accepted
- Date: 2026-05-19, amended 2026-12-31

## Context

Promoting every model with a better score is risky, because the score
can be wrong. Promoting by hand without a comparison is guesswork.

## Decision

`make train` compares the new model with the one at the stage the API
serves (`PP_API__MODEL_STAGE`). Both score the new model's test rows of
the last two months, without rows whose listing or place the served model
was fitted on. To find those, the split of the served model is worked out
again from the parameters registered with it.

In both models the nine columns that the form does not ask for are set to
missing, because the served requests come from the form.

The last line is always `advice: promote` or `advice: hold`, with the
command that serves the new version. It says promote only when the new
model's mean absolute error is more than 1% lower, or when no model is
served. With fewer than 4,000 rows to compare on it says hold. A person
decides and runs `make promote VERSION=n`.

## Consequences

- Promoting a version archives the previous one, so promoting an older
  version is the rollback.
- MLflow archives without a lock. `make promote` checks afterwards which
  version is served and fails if two promotions overlapped.
- The advice used to compare the new error with a number stored when
  the old model was trained, on other rows. After the switch to
  splitting by listing it said hold, although the lower error of the old
  model came from leakage. Now both models answer the same listings.
- Only the last two months count, because requests are priced at the
  latest month.
- The test set comes from a hash of the label of a group of linked
  listings, so it is the same for the same data. The label can change
  when a new month links two groups or adds a place to one. Measured at
  every cut-off in the data, 0.7% to 3.0% of the earlier rows change set
  after one more month, and 2.4% to 4.4% after three.
- A served model that was trained on fewer months has therefore seen part
  of the new test set. On the rows compared, this flattered the served
  model by 0.4% to 2.2% after three months (measured on complete data).
  That can be more than the 1% threshold, so those rows are left out.
- On complete data the advice can be the opposite. The gain of the new
  model in three comparisons:

  | Served model | New model | Rows | Form's fields | Complete data |
  |---|---|---:|---|---|
  | fitted to 2023-12 | fitted to 2024-03 | 7,023 | +2.43%, promote | +5.83%, promote |
  | fitted to 2024-03 | fitted to 2024-06 | 9,414 | +0.98%, hold | +2.41%, promote |
  | XGBoost | LightGBM, same data | 10,055 | -0.57%, hold | +1.65%, promote |

- A client that sends all fields may therefore gain from a version that
  the advice holds back. The metrics on complete data of both versions are
  in the registry. Each was measured on its own version's test rows, so
  they compare exactly only if both versions had the same data.
- The limit of 4,000 rows is a floor, not a guarantee. With 4,000 rows the
  standard error of the gain is 0.9 to 1.2 points. On the 7,000 to 10,000
  rows above it is 0.6 to 0.9 points, a 95% margin of about ±1.1 to ±1.8
  points. A gain just over 1% can still be chance.
- The old split is worked out from the files that are there today. If they
  have another number of rows for the months of the served model, this is
  noticed. Changed values in the same rows are not.
- When the number of rows differs, or the version was registered without
  the split parameters, the split cannot be worked out. All rows then
  count, and the line with the reason says that the served model may have
  seen some of them, which favours it.
- Loading the served model makes training slower and needs the
  registry's artifacts to be reachable. If the model cannot be loaded or
  scored, the new version is still registered. The advice is then hold,
  with the error and a note to compare the two by hand.
