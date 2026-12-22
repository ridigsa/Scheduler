.PHONY: setup test lint data

setup:
	uv sync --locked

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

data:
	uv run cs data
	uv run cs fit-synthetic
	uv run cs summarize-data
