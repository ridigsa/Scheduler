import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.experiments.run import (
    SCHEDULERS,
    RunConfig,
    load_config,
    run,
    sample_slice_start,
)
from clustersched.trace import synthetic
from clustersched.trace.slicing import DAY

CONFIGS = Path(__file__).parents[1] / "configs"
SPLIT = CONFIGS / "split.yaml"
BASE = RunConfig(
    scheduler="best-fit",
    target_load=0.9,
    seed=3,
    machines=2,
    warmup_hours=1.0,
    measure_hours=2.0,
    max_instances=1,
    tetris_srt_weight=1.0,
)


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    # Synthetic tasks spread over the two test days, about 60 an hour.
    tasks = synthetic.generate(synthetic.load_params(CONFIGS / "synthetic.yaml"), 3000, seed=4)
    rng = np.random.default_rng(4)
    tasks["arrival"] = np.sort(rng.integers(6 * DAY, 8 * DAY, len(tasks)))
    processed = tmp_path / "processed"
    processed.mkdir()
    tasks.to_parquet(processed / "tasks.parquet", index=False)
    (processed / "machines.json").write_text(json.dumps({"count": 4034, "cpu": 96.0, "mem": 1.0}))
    return processed


def test_slice_start_is_a_whole_hour_inside_the_test_days_and_fixed_by_seed() -> None:
    starts = [sample_slice_start([6, 7], 6.0, seed) for seed in range(30)]
    assert all(start % 3600 == 0 for start in starts)
    assert all(6 * DAY <= start <= 8 * DAY - 6 * 3600 for start in starts)
    assert starts == [sample_slice_start([6, 7], 6.0, seed) for seed in range(30)]
    assert len(set(starts)) > 1


def test_slice_needs_consecutive_test_days_that_are_long_enough() -> None:
    with pytest.raises(ValueError, match="consecutive"):
        sample_slice_start([6, 8], 6.0, seed=0)
    with pytest.raises(ValueError, match="longer"):
        sample_slice_start([6, 7], 49.0, seed=0)


def test_warmup_jobs_are_simulated_but_not_measured(processed_dir: Path, tmp_path: Path) -> None:
    row = run(BASE, processed_dir, SPLIT, tmp_path / "runs")
    run_dir = tmp_path / "runs" / "best-fit_load0.9_seed3"
    records = pd.read_parquet(run_dir / "records.parquet")
    assert records["measured"].any()
    assert not records["measured"].all()
    assert row["n_jobs"] == records["measured"].sum()
    assert row["slice_start"] == sample_slice_start([6, 7], 3.0, seed=3)
    assert 0 < row["cpu_utilization"] < 1
    assert json.loads((run_dir / "summary.json").read_text()) == row


def test_same_config_gives_identical_records(processed_dir: Path, tmp_path: Path) -> None:
    run(BASE, processed_dir, SPLIT, tmp_path / "first")
    run(BASE, processed_dir, SPLIT, tmp_path / "second")
    records = [
        pd.read_parquet(tmp_path / out / BASE.run_id / "records.parquet")
        for out in ("first", "second")
    ]
    pd.testing.assert_frame_equal(records[0], records[1])


@pytest.mark.parametrize("scheduler", sorted(SCHEDULERS))
def test_every_scheduler_runs(scheduler: str, processed_dir: Path, tmp_path: Path) -> None:
    row = run(replace(BASE, scheduler=scheduler), processed_dir, SPLIT, tmp_path)
    assert row["scheduler"] == scheduler
    assert row["n_jobs"] > 0


def test_config_must_name_a_known_scheduler_and_every_field() -> None:
    raw = {**asdict(BASE), "scheduler": "round-robin"}
    with pytest.raises(ValueError, match="unknown scheduler"):
        RunConfig.from_dict(raw)
    del raw["seed"]
    with pytest.raises(ValueError, match="missing \\['seed'\\]"):
        RunConfig.from_dict(raw)


def test_committed_config_loads_and_overrides_apply() -> None:
    config = load_config(CONFIGS / "run.yaml", seed=7, target_load=None)
    assert config.seed == 7
    assert config == replace(load_config(CONFIGS / "run.yaml"), seed=7)


def test_cli_run_writes_a_summary(processed_dir: Path, tmp_path: Path) -> None:
    args = ["run", "--scheduler", "fifo-first-fit", "--load", "0.5", "--seed", "1"]
    args += ["--processed-dir", str(processed_dir), "--split", str(SPLIT)]
    args += ["--out-dir", str(tmp_path / "runs")]
    assert main(args) == 0
    summary = json.loads((tmp_path / "runs/fifo-first-fit_load0.5_seed1/summary.json").read_text())
    assert summary["target_load"] == 0.5
    assert summary["scheduler_name"] == "FIFO first-fit"
