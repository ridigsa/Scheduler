.PHONY: setup test lint data predictor experiments plots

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

# The predicted schedulers in experiments read data/processed/predicted_duration.parquet.
predictor:
	uv run cs train-predictor
	uv run cs predict-durations

# Resumes: runs already in results/runs for the same config and slice are kept, so an
# interrupted sweep picks up where it stopped. Delete results/runs to start over.
experiments:
	uv run cs sweep

# Needs results/runs from experiments: the slowdown CDF reads every job's record.
plots:
	uv run cs plots
