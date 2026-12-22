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

## Results

| | MAE | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| Model (XGBoost) | **92,139 PLN** | 141,526 PLN | 11.8% | **0.880** |
| Baseline | 154,929 PLN | | 19.1% | 0.695 |

The baseline is the median price per m² in the city times the area. The
median price in the data is 699,000 PLN.

The data has 195,568 rows but only 92,967 different apartments, because
the same listing appears in several monthly snapshots. Train,
calibration and test sets are therefore split by listing (60/20/20). An
earlier version split by row and reported an MAE of 82,005 PLN, which
was too good: 63% of its test rows were apartments the model had already
seen.

### Limits

- **The interval is wide:** ±23.6% of the estimated price. It covers 89.7%
  of test prices. Split into ten groups by estimated price, coverage goes
  from 93% in the middle to 84% for the most expensive tenth.
- **The data ends in June 2024.** Trained on data up to February 2024
  and tested on May and June, the MAE rises to 101,063 PLN and the
  estimates are 71,000 PLN too low on average.
- **Location is coarse.** The model knows the city, the distance to the
  centre and nearby amenities, not the district or the address.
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
   The checksum of the version used here is in `data/raw.dvc`. If Kaggle
   has changed the files, `git diff data/raw.dvc` shows it after the
   download.
2. `make train` validates the rows, fits the model on 24 features,
   calibrates the interval on a separate set and registers the result as
   one artifact. It also compares the new model with the current one.
3. `make promote` decides which version the API serves. A person runs it.
4. The API loads that version in the background when it starts.
   `/predict` returns the price and interval, `/health` the model
   version, `/metrics` request counts and latency.

`make drift` compares the latest month with the earlier ones and writes
an Evidently report. It only reports: nothing runs it on a schedule, and
the demo does not store requests to compare against. For June 2024 it
finds no drift in any of the 25 columns.

## Run it locally

You need Python 3.12, [uv](https://docs.astral.sh/uv/) and a
[Kaggle API token](https://www.kaggle.com/docs/api). Docker is optional.

```bash
uv sync
make data
make train
make promote VERSION=1    # the number printed by make train
make serve                # API on http://localhost:8000
make ui                   # form on http://localhost:7860, in a second terminal
```

Models go to a local SQLite registry. To try another algorithm, run
`uv run python scripts/train.py model=lightgbm` (or `catboost`). To roll
back, promote the older version and restart the API.

**With Docker.** `make up` starts the API, the form, MLflow on Postgres,
MinIO, Prometheus and Grafana. Training runs on the host, so point it at
that MLflow:

```bash
make up
export PP_MLFLOW__TRACKING_URI=http://localhost:5000
make train
make promote VERSION=1
```

**Checks.** `make check` runs Ruff, mypy in strict mode, the tests and
the pre-commit hooks. CI runs the same and builds all four Docker images.

## Deployment

The demo is one Docker image on Hugging Face Spaces: Streamlit is public,
FastAPI is internal, and supervisord runs both. The image contains no
model. It downloads the promoted version from the MLflow registry on
DagsHub, so a restart is enough to serve a new model. The metrics shown
in the form are kept in `streamlit_app.py` for each version, so a new
version also needs an entry there.

A `v*` tag or a manual run of `deploy-spaces.yml` rebuilds the Space,
after CI passes on the same commit.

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
scripts/                train.py, promote.py
docs/decisions/         why it is built this way
```

[Decision records](docs/decisions/README.md) explain the main choices,
such as why the project uses a Kaggle dataset instead of scraping.

## License

[MIT](LICENSE)
