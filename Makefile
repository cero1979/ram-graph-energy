# =============================================================================
# RAM Graph Energy — reproduction of the article's figures and tables
# =============================================================================

SHELL := /bin/bash

.DEFAULT_GOAL := help
.PHONY: help install dev pre-commit-install pre-commit lint format format-check test check \
	reproduce tables figures verify-227 e0 verify audit inventory prepare-data build clean

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv exactly from uv.lock
	uv sync --locked

dev: install pre-commit-install ## Development environment (sync + hooks)

pre-commit-install: ## Install the pre-commit hooks
	uv run pre-commit install

pre-commit: ## Run all hooks on the repository
	uv run pre-commit run --all-files

lint: ## Ruff (lint)
	uv run ruff check .

format: ## Format the code with Ruff
	uv run ruff format .

format-check: ## Check formatting without modifying it
	uv run ruff format --check .

test: ## Run the test suite
	uv run pytest

check: lint format-check test ## Full verification (lint + format + tests)

reproduce: ## Regenerate figures, tables, and numbers in results/
	uv run python scripts/reproduce.py

tables: ## Regenerate only the tables and numbers (no figures)
	uv run python scripts/reproduce.py --no-figures

figures: reproduce ## Alias for reproduce

verify-227: ## Run the 227 mathematical checks (CPU/float64)
	@tmp=$$(mktemp -d); cp mathematical_checks/verify_mathematics.py $$tmp/; \
		uv run python $$tmp/verify_mathematics.py; status=$$?; rm -rf $$tmp; exit $$status

e0: ## Run E0 + E1 + audit regressions (~5 min)
	uv run python -m ram_experiments.cli verify --suite E0,E1,AUDIT --out E0

verify: verify-227 e0 ## Full mathematical verification (227 checks + E0/E1)

audit: ## Audit the manifest and the repository
	uv run python -m ram_experiments.cli audit --manifest configs/main_manifest.jsonl --root .

inventory: ## Summarize the 610-run manifest
	uv run python -m ram_experiments.cli inventory --manifest configs/main_manifest.jsonl

prepare-data: ## Download MNIST/Fashion-MNIST and create the deterministic splits
	uv run python -m ram_experiments.cli prepare-data --datasets mnist,fashion_mnist

build: ## Build sdist + wheel
	uv build

clean: ## Clean caches and local artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build htmlcov .coverage E0
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
