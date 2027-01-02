.DEFAULT_GOAL := help
SHELL := /bin/bash

.PHONY: help install lint format type test check pre-commit \
        up down serve ui data train evaluate promote drift data-push data-pull clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the locked virtual environment
	uv sync

lint: ## Ruff lint
	uv run ruff check .

format: ## Ruff auto-format
	uv run ruff format .

type: ## mypy --strict on the package and the scripts
	uv run mypy src/ scripts/

test: ## Run the test suite with the coverage floor
	uv run pytest --cov

pre-commit: ## Run every pre-commit hook
	uv run pre-commit run --all-files

check: lint type test pre-commit ## Full local quality gate
	uv run ruff format --check .

up: ## Start the full local stack (minio/pg/mlflow/prometheus/grafana/api/ui)
	docker compose up -d --build
	@echo "to train and promote in this stack, first run:"
	@echo "  export PP_MLFLOW__TRACKING_URI=http://localhost:5000"

down: ## Stop the local stack; models, runs and the DVC remote stay in their volumes
	docker compose down

serve: ## Run the FastAPI service with autoreload
	uv run uvicorn price_predictor.serving.asgi:get_app --factory \
		--reload --host 127.0.0.1 --port 8000

ui: ## Run the Streamlit demo
	uv run streamlit run src/price_predictor/ui/streamlit_app.py \
		--server.port 7860

data: ## Download the Kaggle dataset into data/raw and track with DVC
	uv run kaggle datasets download \
		-d krzysztofjamroz/apartment-prices-in-poland -p data/raw/ --unzip
	uv run dvc add data/raw
	@echo "tracked data/raw with DVC; run 'make data-push' to upload"

train: ## Train+register a model from the Kaggle data (run `make data` first)
	uv run python scripts/train.py

evaluate: ## Score a model fitted on the earlier months against the last two
	uv run python scripts/evaluate.py

promote: ## Serve a registered model version, e.g. `make promote VERSION=3`
	uv run python scripts/promote.py $(VERSION)

drift: ## Compare listings new in the latest month with the three months before; fails on drift
	uv run python -m price_predictor.monitoring.job

data-push: ## Push DVC-tracked data to the MinIO remote
	uv run dvc push

data-pull: ## Pull DVC-tracked data from the MinIO remote
	uv run dvc pull

clean: ## Remove caches and build artifacts
	rm -rf .ruff_cache .mypy_cache .pytest_cache htmlcov .coverage dist build
	find . -name __pycache__ -not -path './.venv/*' -prune -exec rm -rf {} +
