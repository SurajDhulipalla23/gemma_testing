.PHONY: help install dev test lint fmt strata pilot main compare analyze clean

PY ?= python
VENV ?= .venv

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install: ## Create venv and install the package (no model deps)
	uv venv $(VENV)
	uv pip install --python $(VENV)/bin/python -e ".[dev,plot]"

dev: install ## Alias for install

test: ## Run the test suite (skips slow/gpu/network)
	$(VENV)/bin/python -m pytest -m "not slow and not gpu and not network"

test-all: ## Run everything, including slow tests
	$(VENV)/bin/python -m pytest

lint: ## Lint
	$(VENV)/bin/python -m ruff check src tests scripts

fmt: ## Format
	$(VENV)/bin/python -m ruff format src tests scripts
	$(VENV)/bin/python -m ruff check --fix src tests scripts

fetch-sources: ## Download the strata source files (large, networked)
	$(VENV)/bin/python scripts/fetch_strata_sources.py --all

strata: ## Phase 1: build the gene-level literature-depth table
	$(VENV)/bin/python scripts/build_strata.py --out artifacts/strata_table

reproduce: ## Phase 0: the reproduction gate (needs weights + GPU)
	$(VENV)/bin/python scripts/reproduce_modelcard.py --config configs/experiments/phase0_reproduction.yaml

pilot: ## Phase 2: 100-perturbation pilot across all arms
	$(VENV)/bin/python scripts/run_pilot.py --config configs/experiments/phase2_pilot.yaml

main: ## Phase 3: the main Replogle sweep
	$(VENV)/bin/python scripts/run_main.py --config configs/experiments/phase3_main.yaml

compare: ## Phase 4: comparison models on identical splits
	$(VENV)/bin/python scripts/run_comparisons.py --config configs/experiments/phase4_comparisons.yaml

analyze: ## Phase 5: fit the statistical model and build figures
	$(VENV)/bin/python scripts/analyze.py --config configs/experiments/phase5_analysis.yaml

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
