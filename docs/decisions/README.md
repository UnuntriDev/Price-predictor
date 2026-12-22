# Decision records

Each file records one choice, the reason for it and what it costs. When
a decision changes, the old file stays and links to the new one.

| | Decision | Status |
|---|---|---|
| [0002](0002-config-split-pydantic-settings-and-hydra.md) | Settings from the environment, model parameters from Hydra | accepted |
| [0003](0003-mlflow-backend-store.md) | MLflow on SQLite locally, on Postgres in compose | accepted |
| [0004](0004-single-hf-spaces-image.md) | One image for the demo, the rest stays local | accepted |
| [0005](0005-protocol-first-ports-and-di.md) | A port for every module | replaced by 0015 |
| [0008](0008-conformal-prediction-intervals.md) | Conformal prediction intervals | accepted |
| [0009](0009-dvc-remote-s3-compatible.md) | DVC remote on local MinIO | accepted |
| [0010](0010-manual-promotion-with-auto-recommendation.md) | A person promotes models | accepted |
| [0011](0011-hf-space-pulls-model-from-registry.md) | The demo downloads its model at startup | accepted |
| [0012](0012-statistical-drift-gate-evidently-for-reports.md) | Own drift check, Evidently for reports | accepted |
| [0014](0014-kaggle-dataset-primary-source.md) | Kaggle dataset instead of scraping | accepted |
| [0015](0015-ports-only-where-swapped.md) | Ports only where something is swapped | accepted |

0001 is now this page. 0006, 0007 and 0013 described the Otodom scraper,
which was dropped before the first release. 0014 explains why.
