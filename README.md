# Price Predictor

[![Live demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/spaces/Ununtri/price-predictor)
[![MLflow on DagsHub](https://img.shields.io/badge/MLflow-DagsHub-blue?logo=mlflow)](https://dagshub.com/UnuntriDev/Price-predictor.mlflow)
[![CI](https://github.com/UnuntriDev/Price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/UnuntriDev/Price-predictor/actions/workflows/ci.yml)

Estimates the asking price of an apartment in 15 Polish cities and gives
a 90% prediction interval. The repo covers the whole path: data
validation, training, a model registry, an API, a web form and
deployment.

**[Try the demo](https://huggingface.co/spaces/Ununtri/price-predictor)**
(the form is in Polish).

<!-- Kept on the branch "assets": Hugging Face rejects a deploy with plain binary files in its history. -->
[![The form estimates the price of a flat in Kraków and shows the 90% interval](https://raw.githubusercontent.com/UnuntriDev/Price-predictor/assets/demo.gif)](https://huggingface.co/spaces/Ununtri/price-predictor)

## Results

| | MAE | RMSE | MAPE | R² | Interval covers |
|---|---:|---:|---:|---:|---:|
| XGBoost, complete data | **91,228 PLN** | 141,267 PLN | 11.3% | **0.878** | 89.4% |
| XGBoost, only the form's fields | **103,572 PLN** | 156,498 PLN | 13.1% | **0.851** | 89.1% |
| Baseline | 150,713 PLN | 220,090 PLN | 18.6% | 0.705 | – |

All three are measured on the same 46,408 test rows. The baseline is the
median price per m² in the city times the area. The median price is
699,000 PLN.

The web form does not ask for the condition, the building material and
the distances to seven kinds of amenities. The second row leaves them
out, so it is closer to what the form gives. It still assumes the exact
distance to the centre and the exact number of amenities nearby. In a
simulation with that number left at the form's default of 20, the MAE is
about 112,000 PLN and the interval covers 87.1%.

XGBoost is the default by choice, not because it scores best. With
complete data LightGBM has an MAE of 88,877 PLN (2.6% lower) and CatBoost
89,310 PLN. With only the form's fields the three are within 1%: XGBoost
103,572 PLN, LightGBM 103,668 PLN and CatBoost 102,850 PLN. The
parameters of none of them were tuned.

The data has 195,568 rows but only 92,967 different listings, because a
listing appears in several monthly snapshots. Listings linked by an id or
by coordinates stay together in the train, calibration or test set (57, 19
and 24% of the rows), as [ADR 0014](docs/decisions/0014-kaggle-dataset-primary-source.md)
explains. Resampling whole groups of linked listings gives a 95% range of
83,800 to 99,200 PLN for the MAE on complete data.

### Limits

- **The interval is wide:** ±23.0% of the estimated price, and ±25.7% if any
  distance to an amenity is missing, as it always is in the form. For the
  most expensive tenth of the estimates it covers only 81.3% of test
  prices, and 79.9% with the form's fields. By city it covers from 84.1%
  (Katowice) to 95.8% (Radom) on complete data, and from 77.7% (Gdańsk) to
  96.1% (Wrocław) with the form's fields.
- **The data ends in June 2024.** `make evaluate` fits the model on the
  months up to February 2024 and scores May and June: the MAE is 97,062
  PLN and the estimates are 40,000 PLN too low on average. Fitted on all
  months, the same listings give 90,980 PLN and 8,000 PLN too low.
- **Location is coarse.** The model knows the city, the distance to the
  centre and nearby amenities, not the district or the address.
- **The ground floor is not priced apart.** The data has no floor 0.
  Ground-floor listings appear to be the ones without a floor, which get
  the median floor like any other missing value.
- These are asking prices, not sale prices.

## How it works

```mermaid
flowchart LR
    CSV[Kaggle snapshots] --> VAL[validate with Pandera]
    VAL --> TRAIN[train and calibrate]
    TRAIN --> REG[(MLflow registry)]
    REG -- promoted version --> API[FastAPI]
    API --> UI[Streamlit form]
    API --> PROM[Prometheus metrics]
```

1. `make data` downloads the
   [Kaggle dataset](https://www.kaggle.com/datasets/krzysztofjamroz/apartment-prices-in-poland).
   If its files are not the ones used here, `git diff data/raw.dvc` shows
   a new checksum afterwards.
2. `make train` validates the rows, fits the model on the log of the
   price from 24 features of the listing and the snapshot month,
   calibrates the interval on a separate set and registers the result as
   one artifact, with its parameters and test metrics. It ends with
   `advice: promote` or `advice: hold`.
3. `make promote` decides which version the API serves. A person runs it.
4. The API loads that version in the background when it starts.
   - `/predict` returns the price and interval. It answers 422 if the
     floor is above the number of floors in the building; the floor can be
     left out. While the model loads it can answer 503 with `Retry-After`.
   - `/health` returns the model version, its test metrics and the size
     and months of its data. `/ready` answers 503 until the model is
     loaded. `/metrics` returns request counts and latency.

**Promotion advice.** It compares the new version with the served one on
recent test rows, with only the form's fields. It says promote if the new
one is more than 1% better or nothing is served yet, otherwise hold. A
gain just over 1% can still be chance, and a client that sends all fields
may gain from a version the advice holds back. The rules are in
[ADR 0010](docs/decisions/0010-manual-promotion-with-auto-recommendation.md).

**Drift.** `make drift` compares the listings that first appear in the
latest month with those of the three months before it, and writes an
Evidently report. Nothing runs it on a schedule here, and the demo does
not store requests to compare against. The check exits with 1 on drift
and with 2 when it cannot run; a failed report changes neither. GNU make returns 2 for both, so a
scheduler should call `python -m price_predictor.monitoring.job`
directly. The thresholds and what they miss are in
[ADR 0012](docs/decisions/0012-statistical-drift-gate-evidently-for-reports.md).

## Run it locally

You need Python 3.12, [uv](https://docs.astral.sh/uv/), GNU make with
bash (Git Bash on Windows) and a
[Kaggle API token](https://www.kaggle.com/docs/api). Docker is optional.

```bash
uv sync
make data
make train
make promote VERSION=1    # the number printed by make train
make serve                # API on http://localhost:8000
make ui                   # form on http://localhost:7860, in a second terminal
```

Models go to a local SQLite registry. `make train` fits XGBoost. For
another algorithm, run `uv run python scripts/train.py model=lightgbm`
(or `catboost`). To roll back, promote the older version and restart the API.

**With Docker.** `make up` starts the API, the form, MLflow on Postgres,
MinIO, Prometheus with four alert rules, and Grafana with one dashboard.
There is no Alertmanager, so a firing alert notifies nobody. `make down`
stops the stack and keeps its volumes. Training runs on the host, so
point it at that MLflow:

```bash
make up
export PP_MLFLOW__TRACKING_URI=http://localhost:5000
make train
make promote VERSION=1
```

**Upgrading from a version before 1.1.0.** MLflow 3.19 migrates an older
registry the first time it opens it, and older MLflow versions cannot read
it afterwards. Before the first `make train` or `make up`, copy
`mlflow.db`. For the Docker stack, dump its database while the old one is
still running, and do not stop it with the old `make down`, which deletes
the volumes:

```bash
docker compose exec -T postgres pg_dump -U price_predictor price_predictor > mlflow-backup.sql
```

**Checks.** `make check` runs Ruff, mypy in strict mode, the tests
(coverage must stay at 90%) and the pre-commit hooks. CI also builds and
starts all four Docker images. A weekly job audits the dependencies.

## Deployment

The demo is one Docker image on Hugging Face Spaces: Streamlit is public,
FastAPI is internal. The image contains no model. It downloads the
promoted version from the MLflow registry on DagsHub, so a restart is
enough to serve a new model.

The API has no login, rate limit or request-size limit of its own, and
it serves `/docs` and `/metrics` on the same port. In the demo and in
the compose stack it listens on 127.0.0.1 or an internal network only.
To expose it, put a gateway in front that terminates TLS, checks an API
key, limits the rate and the body size (a request is under 1 KB) and
forwards only `POST /predict`.

To release, raise the version in `pyproject.toml`, run `uv lock`, and
push a tag that is `v` plus that version; the workflow
`deploy-spaces.yml` stops if the two differ. After CI passes, it checks
that the demo image loads the production model and answers a request,
updates the Space, and publishes the API and form images to the GitHub
container registry. A manual run updates the Space only.

The Space needs the repository secrets `HF_TOKEN` and `HF_SPACE_ID`;
without them it is not updated. In the Space's own settings, set the
variable `PP_MLFLOW__TRACKING_URI` to the registry: without it the demo
starts but has no model, and the workflow does not notice. The secrets
for another MLflow registry are optional and listed, with the details of
the check, in
[ADR 0011](docs/decisions/0011-hf-space-pulls-model-from-registry.md).

## Code

```
src/price_predictor/
  config                settings, Hydra loading, logging
  data, domain          loading, validation, shared types and limits
  features, training    imputation, estimators, metrics, intervals
  pipeline              the training run and the artifact it produces
  registry              MLflow adapter and promotion advice
  serving, ui           FastAPI app and Streamlit form
  monitoring            drift check, Evidently report, metrics
configs/model/          parameters of each algorithm
scripts/                train.py, evaluate.py, promote.py
docs/decisions/         why it is built this way
```

[Decision records](docs/decisions/README.md) explain the main choices.

## License

The code is under the [MIT licence](LICENSE). The Kaggle dataset has its
own licence; check it before any commercial use.
