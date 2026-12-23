import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.experiments.run import (
    SCHEDULERS,
    RunConfig,
    load_config,
    predicted_estimator,
    run,
    sample_slice_start,
)
from clustersched.sim.job import jobs_from_frame
from clustersched.trace.slicing import DAY, expand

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


def test_seeds_pick_distinct_back_to_back_slices_of_the_test_days() -> None:
    starts = [sample_slice_start([6, 7], 6.0, seed) for seed in range(8)]
    assert sorted(starts) == [6 * DAY + hour * 3600 for hour in range(0, 48, 6)]
    assert starts == [sample_slice_start([6, 7], 6.0, seed) for seed in range(8)]
    # Low seeds are spread over both days, not all on day 6.
    assert {start // DAY for start in starts[:3]} == {6, 7}


def test_slice_needs_consecutive_test_days_that_are_long_enough() -> None:
    with pytest.raises(ValueError, match="consecutive"):
        sample_slice_start([6, 8], 6.0, seed=0)
    with pytest.raises(ValueError, match="longer"):
        sample_slice_start([6, 7], 49.0, seed=0)
    with pytest.raises(ValueError, match="hold 8 slices"):
        sample_slice_start([6, 7], 6.0, seed=8)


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


def test_predicted_estimates_follow_each_job_s_task(processed_dir: Path) -> None:
    tasks = pd.read_parquet(processed_dir / "tasks.parquet").head(3)
    jobs = expand(tasks.assign(instance_num=[1, 3, 2]), max_instances=2)
    estimator = predicted_estimator(jobs, processed_dir)
    predictions = pd.read_parquet(processed_dir / "predicted_duration.parquet").set_index("task_id")
    expected = predictions.loc[jobs["task_id"], "predicted_duration"].tolist()
    assert [estimator.estimate(job) for job in jobs_from_frame(jobs)] == expected
    assert estimator.name == "predicted"


def test_predicted_schedulers_need_the_prediction_file(processed_dir: Path, tmp_path: Path) -> None:
    (processed_dir / "predicted_duration.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="cs predict-durations"):
        run(replace(BASE, scheduler="sjf-predicted"), processed_dir, SPLIT, tmp_path)
    # Schedulers that do not use predictions still run without the file.
    assert run(replace(BASE, scheduler="sjf-oracle"), processed_dir, SPLIT, tmp_path)["n_jobs"] > 0


def test_a_job_without_a_prediction_is_an_error(processed_dir: Path) -> None:
    tasks = pd.read_parquet(processed_dir / "tasks.parquet").head(2)
    jobs = expand(tasks.assign(task_id=[tasks["task_id"].iloc[0], 10**9]), max_instances=1)
    with pytest.raises(ValueError, match="no prediction for 1 of the jobs"):
        predicted_estimator(jobs, processed_dir)
