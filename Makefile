.PHONY: help setup up down corpus ingest ask eval api test lint fmt check

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-10s %s\n", $$1, $$2}'

setup: ## install the project and dev tools with uv
	uv sync --extra dev

up: ## start PostgreSQL 16 + pgvector on port 55433
	docker compose up -d --wait

down: ## stop the database container
	docker compose down

corpus: ## download the PEP sources into data/peps
	uv run python scripts/fetch_corpus.py

ingest: ## parse, chunk, embed and store the corpus
	uv run rag ingest

ask: ## ask a question: make ask Q="..."
	@test -n "$(Q)" || (echo 'usage: make ask Q="your question"' && exit 1)
	uv run rag ask "$(Q)"

eval: ## run the labelled evaluation and write reports/
	uv run rag eval

api: ## serve the FastAPI app on port 8000
	uv run uvicorn ragevallab.api:app --reload --port 8000

test: ## run the unit tests
	uv run pytest

lint: ## run ruff
	uv run ruff check .

fmt: ## format with ruff
	uv run ruff format .

check: lint test ## lint and test
