# PricePredictor

[![Live demo on HF Spaces](https://img.shields.io/badge/demo-HF%20Space-yellow?logo=huggingface)](https://huggingface.co/spaces/Ununtri/price-predictor)
[![MLflow tracking on DagsHub](https://img.shields.io/badge/MLflow-DagsHub-blue?logo=mlflow)](https://dagshub.com/UnuntriDev/Price-predictor.mlflow)
[![CI](https://github.com/UnuntriDev/Price-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/UnuntriDev/Price-predictor/actions/workflows/ci.yml)

**End-to-end MLOps pipeline that predicts Polish apartment prices from
the public Kaggle dataset** — versioned data, validated contracts,
training with conformal intervals and experiment tracking, a
registry-backed inference API, a Streamlit demo, and drift monitoring.
Built to portfolio quality: strict typing, a swappable model
registry, and a reproducible toolchain.

The live demo Space pulls the production model from a public **DagsHub
MLflow** registry at startup (ADR 0011 wired); the same artefact is
trained from the **DVC-pinned** Kaggle snapshot (`data/raw.dvc`).

> **Status: Phase 2 — implemented.** The loop runs end to end:
> `make data → train (+ conformal) → MLflow register → promote → serve
> /predict → drift gate + Evidently report`. Strict typing, tests, and CI are
> green.

## Data Source & Ethics

Direct scraping of Polish real estate portals (Otodom, OLX) was
initially planned but proved infeasible due to aggressive anti-bot
protection (DataDome). The project pivoted to using a public Kaggle
dataset (Apartment Prices in Poland, krzysztofjamroz) which actually
provides richer features (POI distances, building condition) than basic
scraping would yield. The scraper has been removed. This is a deliberate
trade-off prioritizing reproducibility and focus on MLOps over scraping
engineering.

Fetch the data on demand (Kaggle token required; CSVs are never
committed, they are DVC-tracked):

```bash
make data        # kaggle download -> data/raw + dvc add
make data-push   # upload to the MinIO/S3 DVC remote
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Acquire
        KG[Kaggle dataset] -->|kaggle CLI + DVC| LD[data.kaggle loader]
        LD --> VAL[data: Pandera RawListingSchema]
    end
    subgraph Learn
        VAL --> FE[features]
        FE --> TR[training: xgb/lgbm/catboost + conformal]
        TR --> ML[(MLflow tracking)]
        TR --> REG[registry: MLflow Model Registry]
    end
    subgraph Serve
        REG --> API[serving: FastAPI /predict]
        API --> UI[ui: Streamlit]
    end
    subgraph Observe
        API --> PROM[monitoring: Prometheus]
        VAL --> EV[monitoring: KS+PSI gate / Evidently HTML]
        PROM --> GRAF[Grafana]
    end

    CFG[[config: pydantic-settings + Hydra]] -.-> TR & API
    DOM[[domain: Pydantic contracts]] -.-> VAL & TR & API
```

Training and serving take the model registry as a `typing.Protocol`, so
tests replace MLflow with a fake. `serving.asgi.get_app` wires the API.
Inputs are checked by the `domain` Pydantic models and the
`data.schemas` Pandera schema. See [`docs/decisions/`](docs/decisions/) for the ADRs.

## Quickstart

```bash
uv sync                 # locked environment (Python 3.12)
make check              # ruff + mypy --strict + pytest + pre-commit
make serve              # FastAPI at :8000  (GET /health, /metrics)
make ui                 # Streamlit at :7860
make up                 # full local stack (pg/mlflow/prometheus/grafana)
```

`make help` lists every target.

## Quality gate

All green on a clean clone:

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run mypy src/
uv run pytest
docker compose config
pre-commit run --all-files
```

Plus a green GitHub Actions run (`.github/workflows/ci.yml`).

## Deployment trade-offs

The public demo is a **single Hugging Face Space** (Docker SDK): one
image, supervisord running Streamlit on `:7860` (public) and FastAPI on
`:8000` (internal, called over localhost). It serves a
**model-from-registry** only — no scraping, training, or persistence.

Postgres, MLflow, Prometheus, and Grafana run **only** in the local
`docker-compose.yml`. A Space is one container with one public port;
shipping a database and an observability stack there would be wrong, so
the heavy stack stays local by design. `docker-compose.spaces.yml`
reproduces the exact Space image locally. Rationale:
[ADR 0004](docs/decisions/0004-single-hf-spaces-image.md).

## Layout

```
src/price_predictor/   domain · config · data · features · training
                       pipeline · registry · serving · monitoring · ui
configs/               model parameters (xgboost, lightgbm, catboost)
docker/                multi-stage Dockerfiles, supervisord, prometheus
docs/decisions/        ADRs
tests/unit + tests/integration   mirror src/
```

## Modelled fields

Target `price_pln`. Numeric: `square_meters`, `rooms`, `floor`,
`floor_count`, `build_year`, `centre_distance_km`, `poi_count` + 7 POI
distances. Categorical: `city`, `property_type`, `ownership`,
`building_material`, `condition`. Boolean: `has_*`. Bounds live in
`domain.constants`, shared by the API request model and the Pandera
`RawListingSchema` (ADR 0014).

## Results (model card)

Computed with the committed training pipeline and config on the pinned
Kaggle snapshot (`data/raw.dvc`, md5 `d4b0c88d…`): 195,568 rows, 92,967
listings, 11 monthly snapshots from 2023-08 to 2024-06, 15 cities.

The same apartment appears in several snapshots, so folds are split by
listing id and no apartment is in more than one fold. The live demo
still serves v2, trained with the earlier row-level split.

| Metric | Test set |
|---|---:|
| MAE | **92,139 PLN** |
| RMSE | 141,526 PLN |
| MAPE | 11.81% |
| R² | **0.880** |
| Conformal half-width (α = 0.1) | ±205,008 PLN |
| Interval coverage | 90.0% |
| Test rows | 39,123 (18,593 listings, 20% hold-out, seed 42) |

Model: xgboost (`n_estimators=600`, `max_depth=6`, `lr=0.05`) over a
`ColumnTransformer` (OHE on five categoricals, median imputation on
numerics). Conformal interval is split-conformal on a separate 20%
calibration fold (ADR 0008). Reproduce with `make data && make train`.

## Phase 2 — implemented

Design decisions are recorded in [ADRs](docs/decisions/).
Run the loop:

```bash
make data                 # Kaggle download -> data/raw + dvc add
make train                # fit, evaluate and register a new model version
make promote VERSION=1    # let the API serve that version
make serve                # /predict: price + conformal interval
make drift                # KS+PSI gate + Evidently HTML report
```

This uses a local SQLite registry and needs no Docker. To run the same
loop against the Docker stack, start it and point training at its MLflow.
The API is then already running on `:8000`, so skip `make serve`:

```bash
make up
export PP_MLFLOW__TRACKING_URI=http://localhost:5000
make train
make promote VERSION=1
```

To roll back, promote the older version and restart the API.

- **Data** — Kaggle "Apartment Prices in Poland" via the Kaggle CLI;
  loader merges monthly sale snapshots, normalises, Pandera-validated;
  DVC-tracked on an S3-compatible MinIO remote (ADR 0009/0014).
- **Features** — median/sentinel imputation + feature selection;
  target and ids are never emitted as features.
- **Training** — `run_training` orchestrates validate→split→features→
  fit→**conformal**→evaluate→MLflow `log_and_register`. Pick another model with
  `uv run python scripts/train.py model=lightgbm`.
- **Registry**: `make train` compares the new model with the one in
  production and recommends promote or hold; `make promote` does it.
- **Serving** — real `/predict` returns price + conformal interval;
  the model loads in the background at startup, so `/health` answers
  even when the registry is down.
- **Monitoring** — KS+PSI drift gate (deterministic) plus the Evidently
  HTML report job (ADR 0012).
- **Deploy** — the HF Space is model-free and pulls the production
  model from a remote MLflow registry at startup via a tolerant
  warmup (ADR 0011). `PP_MLFLOW__TRACKING_URI` (+ optional
  registry/model/stage) is configured as a Space secret; the
  `deploy-spaces.yml` workflow rebuilds the Space image on every tag
  push using `HF_TOKEN`/`HF_SPACE_ID` GitHub Secrets.

## License

MIT — see [LICENSE](LICENSE).
