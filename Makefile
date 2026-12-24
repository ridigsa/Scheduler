.PHONY: setup test lint data predictor perf experiments plots bound viewer reproduce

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

# Wall times depend on the machine, so results/sim_perf.md records which one it ran on.
perf:
	uv run cs sim-perf

# Resumes: runs already in results/runs for the same config and slice are kept, so an
# interrupted sweep picks up where it stopped. Delete results/runs to start over.
experiments:
	uv run cs sweep

# Needs results/runs from experiments: the slowdown CDF reads every job's record.
plots:
	uv run cs plots

# Every scheduler against the CP-SAT bound on small instances, with up to time_limit seconds of
# search each (configs/optimality_gap.yaml). The predicted schedulers need make predictor.
bound:
	uv run cs optimality-gap

# Reads the two runs configs/replay.yaml names from results/runs, running them if they are missing.
viewer:
	uv run cs export-replay

# Each stage needs the one before it, so they run one after another even under make -j.
reproduce:
	$(MAKE) setup
	$(MAKE) data
	$(MAKE) predictor
	$(MAKE) perf
	$(MAKE) experiments
	$(MAKE) bound
	$(MAKE) plots
	$(MAKE) viewer
