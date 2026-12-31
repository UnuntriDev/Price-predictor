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
| Model (XGBoost) | **91,228 PLN** | 141,267 PLN | 11.3% | **0.878** |
| Baseline | 150,713 PLN | 220,090 PLN | 18.7% | 0.705 |

`make train` prints both rows. The baseline is the median price per m² in
the city times the area. LightGBM and CatBoost score 88,877 and 89,310
PLN. The median price in the data is 699,000 PLN.

The data has 195,568 rows but only 92,967 different listings: a listing
appears in several monthly snapshots, and a flat is often listed again
under a new id. Train, calibration and test sets are therefore split by
building, so listings that share coordinates stay together (about
60/20/20). The set is a hash of the building, so new months of data do
not move earlier listings between sets. Two earlier splits were too
kind. Split by row, the first model reported an MAE of 82,005 PLN, with
63% of its test rows being apartments it had already seen. Split by
listing, the current model reported 85,384 PLN, because re-listed flats
were on both sides.

### Limits

- **The interval is wide:** ±23.0% of the estimated price. It covers 89.4%
  of test prices, but only 81.1% for the most expensive tenth of the
  estimates.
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
   The checksum of the version used here is in `data/raw.dvc`. If Kaggle
   has changed the files, `git diff data/raw.dvc` shows it after the
   download.
2. `make train` validates the rows, fits the model on the log of the
   price from 24 features of the listing and the snapshot month,
   calibrates the interval on a separate set and registers the result as
   one artifact, with its parameters and test metrics. It also scores the
   model now in production on the same test listings and advises
   promotion only if the new one is at least 1% better.
3. `make promote` decides which version the API serves. A person runs it.
4. The API loads that version in the background when it starts.
   `/predict` returns the price and interval, `/health` the model
   version and its test metrics, `/metrics` request counts and latency.
   `/ready` answers 503 until the model is loaded, for a load balancer.

`make drift` compares the listings that first appear in the latest month
with those first seen earlier and writes an Evidently report. It exits
with 1 when a feature or the price drifted, so a scheduler can alert on
it. Nothing runs it on a schedule here, and the demo does not store
requests to compare against. For June 2024 it flags the price: the
median of the new listings is 6.6% higher (725,000 against 680,000 PLN).
None of the 24 features crosses its threshold (KS 0.1, PSI 0.2, or 10
points more or fewer missing values).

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

Models go to a local SQLite registry. To try another algorithm, run
`uv run python scripts/train.py model=lightgbm` (or `catboost`). To roll
back, promote the older version and restart the API.

**With Docker.** `make up` starts the API, the form, MLflow on Postgres,
MinIO, Prometheus and Grafana. Prometheus has four alert rules (API
down, model not loaded, more than 5% of requests failing, p95 latency
above 1 s) and Grafana one dashboard for the same figures. There is no
Alertmanager, so a firing alert shows in Prometheus and notifies nobody.
`make down` stops the stack and keeps its volumes. Training runs on the
host, so point it at that MLflow:

```bash
make up
export PP_MLFLOW__TRACKING_URI=http://localhost:5000
make train
make promote VERSION=1
```

**Checks.** `make check` runs Ruff, mypy in strict mode, the tests
(coverage must stay at 90%) and the pre-commit hooks. CI runs the same,
builds all four Docker images and starts each one to see that it
answers. A weekly job runs pip-audit on the locked dependencies, and
Dependabot proposes updates.

## Deployment

The demo is one Docker image on Hugging Face Spaces: Streamlit is public,
FastAPI is internal, and supervisord runs both. The image contains no
model. It downloads the promoted version from the MLflow registry on
DagsHub, so a restart is enough to serve a new model. The form shows
the metrics stored with that version in the registry.

In the images the API logs one JSON object per line, including the
lines of uvicorn and MLflow. Every request gets an id, taken from
`X-Request-ID` or generated, which is in its log lines and its response.
Streamlit and supervisord still write plain text.

The API has no login, rate limit or request-size limit of its own, and
it serves `/docs` and `/metrics` on the same port. In the demo and in
the compose stack it listens on 127.0.0.1 or an internal network only.
To expose it, put a gateway in front that terminates TLS, checks an API
key, limits the rate and the body size (a request is under 1 KB) and
forwards only `POST /predict`.

A `v*` tag or a manual run of `deploy-spaces.yml` rebuilds the Space,
after CI passes on the same commit. A tag also publishes the API and
form images to the GitHub container registry.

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

[Decision records](docs/decisions/README.md) explain the main choices,
such as why the project uses a Kaggle dataset instead of scraping.

## License

[MIT](LICENSE)
