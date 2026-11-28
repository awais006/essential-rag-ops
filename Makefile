# Essential RAG — task runner.
# Wraps the project's routine operations (see the Runbook in README.md) as one-word targets.
#
# Windows note: `make` is not bundled with Windows. Install a binary
# (`scoop install make` or `choco install make`) or run under Git Bash / WSL.
# The recipes themselves call `uv`/`docker`, which are cross-platform.

.DEFAULT_GOAL := help
.PHONY: help install lint format test gate eval serve trends mlflow up down clean

help: ## List available targets
	@echo Essential RAG - available make targets:
	@echo   make install   - uv sync (create venv, install deps + dev tools)
	@echo   make lint      - ruff check .
	@echo   make format    - ruff format .
	@echo   make test      - pytest -q
	@echo   make gate      - offline eval + metric threshold gate (no servers)
	@echo   make up        - docker compose up (full stack)
	@echo   make down      - docker compose down
	@echo   make eval      - local batch evaluation (needs mlflow + ollama)
	@echo   make serve     - run the FastAPI serving API
	@echo   make mlflow    - start a local MLflow tracking server on :6001
	@echo   make trends    - regenerate reports/trends.png from MLflow run history

install: ## Create the venv and install deps
	uv sync

lint: ## Lint with ruff
	uv run ruff check .

format: ## Auto-format with ruff
	uv run ruff format .

test: ## Run the unit tests
	uv run python -m pytest -q

gate: ## Offline eval + threshold gate (deterministic fake backend, no servers)
	uv run python scripts/check_eval_gate.py

eval: ## Local batch evaluation (needs an MLflow server + Ollama running)
	uv run essential-rag

serve: ## Run the FastAPI serving API
	uv run rag-serve

mlflow: ## Start a local MLflow tracking server on port 6001
	uv run mlflow server --port 6001

trends: ## Build the metric-trend report -> reports/trends.png
	uv run python scripts/report_trends.py

up: ## Bring up the full containerized stack
	docker compose up

down: ## Stop the containerized stack
	docker compose down

clean: ## Remove generated local artifacts
	docker compose down -v
