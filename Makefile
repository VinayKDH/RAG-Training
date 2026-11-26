.PHONY: setup infra-up infra-down test labs api lint clean

setup:
	uv sync --extra labs --extra dev

setup-all:
	uv sync --all-extras

infra-up:
	docker compose -f infra/docker-compose.yml up -d

infra-down:
	docker compose -f infra/docker-compose.yml down

test:
	uv run pytest

labs:
	uv run jupyter lab labs/

api:
	uv run uvicorn apps.api.main:app --reload --host 0.0.0.0 --port 8000

lint:
	uv run ruff check src apps tests

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache build dist
