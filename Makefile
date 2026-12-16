.PHONY: help install dev test lint fmt sources fetch-sources fetch-model fetch-preamble fetch-pharos digests \
	strata reproduce pilot main compare analyze clean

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

sources: ## Phase 1: report which strata sources are present (no download)
	$(VENV)/bin/python scripts/fetch_strata_sources.py --root data/strata

fetch-sources: ## Phase 1: DOWNLOAD the strata sources (~418 MB, networked)
	$(VENV)/bin/python scripts/fetch_strata_sources.py --root data/strata --download

fetch-model: ## Phase 0: download the CellGemma snapshot (~15.6 GB) + extract the preamble
	$(VENV)/bin/python scripts/fetch_model.py --local-dir weights/cellgemma-e4b --download

digests: ## Refresh docs/strata_sources.sha256 from the local manifest
	$(VENV)/bin/python scripts/record_digests.py

fetch-pharos: ## Phase 1: build the Pharos TDL table (the headline stratum)
	$(VENV)/bin/litdepth fetch-sources --sources pharos_tdl_uniprot --download
	$(VENV)/bin/python scripts/fetch_pharos.py

fetch-preamble: ## Phase 0: fetch only README.md and extract the preamble (small)
	$(VENV)/bin/python scripts/fetch_model.py --local-dir weights/cellgemma-e4b --preamble-only --download

strata: ## Phase 1: build the gene-level literature-depth table
	$(VENV)/bin/python scripts/build_strata.py --config configs/experiments/phase1_strata.yaml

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
