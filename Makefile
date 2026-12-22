.DEFAULT_GOAL := help
SHELL := /bin/bash

.PHONY: help install lint format type test check pre-commit \
        up down serve ui data train promote drift data-push data-pull clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the locked virtual environment
	uv sync

lint: ## Ruff lint
	uv run ruff check .

format: ## Ruff auto-format
	uv run ruff format .

type: ## mypy --strict on the package
	uv run mypy src/

test: ## Run the test suite
	uv run pytest

pre-commit: ## Run every pre-commit hook
	uv run pre-commit run --all-files

check: lint type test pre-commit ## Full local quality gate
	uv run ruff format --check .

up: ## Start the full local stack (pg/mlflow/prometheus/grafana/api/ui)
	docker compose up -d --build
	@echo "to train and promote in this stack, first run:"
	@echo "  export PP_MLFLOW__TRACKING_URI=http://localhost:5000"

down: ## Stop the local stack and drop volumes
	docker compose down -v

serve: ## Run the FastAPI service with autoreload
	uv run uvicorn price_predictor.serving.asgi:get_app --factory \
		--reload --host 0.0.0.0 --port 8000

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

promote: ## Serve a registered model version, e.g. `make promote VERSION=3`
	uv run python scripts/promote.py $(VERSION)

drift: ## Compare the latest month with earlier ones, write an HTML report
	uv run python -m price_predictor.monitoring.job

data-push: ## Push DVC-tracked data/models to the MinIO remote
	uv run dvc push

data-pull: ## Pull DVC-tracked data/models from the MinIO remote
	uv run dvc pull

clean: ## Remove caches and build artifacts
	rm -rf .ruff_cache .mypy_cache .pytest_cache htmlcov .coverage \
		dist build **/__pycache__
