from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from clustersched.cli import main
from clustersched.experiments.optimality_gap import (
    REPORT,
    TABLE,
    GapConfig,
    InstanceSize,
    gap_report,
    sample_instances,
)
from clustersched.experiments.run import SCHEDULERS

CONFIGS = Path(__file__).parents[1] / "configs"
GAP = {
    "schedulers": list(SCHEDULERS),
    "sizes": [{"jobs": 6, "machines": 2}, {"jobs": 8, "machines": 3}],
    "instances": 2,
    "machine_cpu": 4.0,
    "time_limit": 10.0,
    "workers": 1,
    "seed": 0,
}


@pytest.fixture
def whole_unit_dir(processed_dir: Path) -> Path:
    # The solver takes CPU in hundredths of a core and memory in ten-thousandths, as the trace
    # gives them; synthetic demands are continuous, so round them up to whole units.
    path = processed_dir / "tasks.parquet"
    tasks = pd.read_parquet(path)
    tasks["cpu"] = np.ceil(tasks["cpu"] * 100) / 100
    tasks["mem"] = np.ceil(tasks["mem"] * 10_000) / 10_000
    tasks.to_parquet(path, index=False)
    return processed_dir


def task_table(cpu: list[float]) -> pd.DataFrame:
    n = len(cpu)
    return pd.DataFrame(
        {
            "task_id": np.arange(n, dtype=np.int64) + 1000,
            "arrival": np.arange(n, dtype=np.int64) * 3 + 500,
            "duration": np.full(n, 5, dtype=np.int64),
            "cpu": cpu,
            "mem": np.full(n, 0.001),
        }
    )


def test_instances_are_disjoint_runs_of_tasks_that_fit() -> None:
    cpu = [1.0] * 100
    # One task too large for a machine in each odd block of ten, so exactly six blocks are usable
    # and asking for six must take each of them once.
    for block in (1, 3, 5, 7):
        cpu[block * 10 + 5] = 9.0
    tasks = task_table(cpu)
    instances = sample_instances(tasks, 10, 6, 4.0, 1.0, np.random.default_rng(3))
    assert len(instances) == 6
    seen: set[int] = set()
    for frame in instances:
        ids = frame["task_id"].to_numpy()
        np.testing.assert_array_equal(np.diff(ids), 1)
        assert seen.isdisjoint(ids)
        seen.update(ids.tolist())
        assert (frame["cpu"] <= 4.0).all()
        assert frame["arrival"].iloc[0] == 0
        np.testing.assert_array_equal(frame["job_id"], np.arange(10))
    assert seen == {
        1000 + i for block in (0, 2, 4, 6, 8, 9) for i in range(block * 10, block * 10 + 10)
    }

    again = sample_instances(tasks, 10, 6, 4.0, 1.0, np.random.default_rng(3))
    for first, second in zip(instances, again, strict=True):
        pd.testing.assert_frame_equal(first, second)


def test_asking_for_more_instances_than_blocks_that_fit_is_an_error() -> None:
    tasks = task_table([1.0] * 30)
    with pytest.raises(ValueError, match="only 3 blocks"):
        sample_instances(tasks, 10, 4, 4.0, 1.0, np.random.default_rng(0))


@pytest.mark.parametrize(
    "change",
    [{"schedulers": ["no-such-scheduler"]}, {"instances": 0}, {"sizes": []}, {"time_limit": 0}],
    ids=["unknown scheduler", "no instances", "no sizes", "no time"],
)
def test_bad_configs_are_refused(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GapConfig.from_dict({**GAP, **change})


def test_every_scheduler_is_at_or_above_the_bound(whole_unit_dir: Path, tmp_path: Path) -> None:
    gap_path = tmp_path / "gap.yaml"
    gap_path.write_text(yaml.safe_dump(GAP))
    out = tmp_path / "results"
    main(
        [
            "optimality-gap",
            "--gap",
            str(gap_path),
            "--config",
            str(CONFIGS / "run.yaml"),
            "--processed-dir",
            str(whole_unit_dir),
            "--split",
            str(CONFIGS / "split.yaml"),
            "--out-dir",
            str(out),
        ]
    )
    table = pd.read_parquet(out / TABLE)
    assert len(table) == 2 * 2 * len(SCHEDULERS)
    assert (table["status"] == "OPTIMAL").all()
    assert (table["gap"] >= -1e-9).all()
    np.testing.assert_allclose(table["gap"], table["mean_jct"] / table["bound_jct"] - 1)
    # Every job runs at least its own duration, and an optimum is no worse than any scheduler.
    assert (table["bound_jct"] >= table["no_wait_jct"] - 1e-9).all()
    assert (table["best_jct"] <= table["mean_jct"] + 1e-9).all()
    report = (out / REPORT).read_text(encoding="utf-8")
    # 4 of the trace machine's 96 cores, so memory is 4/96 of a trace machine's.
    assert "4 cores and 0.0417 memory" in report
    for name in table["scheduler_name"].unique():
        assert name in report
    assert "## Every instance: 6 jobs, 2 machines" in report
    assert "## Every instance: 8 jobs, 3 machines" in report


def test_report_shows_unfinished_searches_and_no_wait_instances() -> None:
    def row(instance: int, status: str, best: float, mean_jct: float) -> dict[str, object]:
        return {
            "jobs": 30,
            "machines": 4,
            "instance": instance,
            "first_task_id": 7 + instance,
            "status": status,
            "solve_seconds": 60.0,
            "no_wait_jct": 10.0,
            "bound_jct": 10.0 if status == "OPTIMAL" else 12.0,
            "best_jct": best,
            "scheduler": "fifo-first-fit",
            "scheduler_name": "FIFO first-fit",
            "mean_jct": mean_jct,
            "gap": mean_jct / (10.0 if status == "OPTIMAL" else 12.0) - 1,
        }

    # Two instances where no job waits and one search that found no schedule.
    table = pd.DataFrame(
        [
            row(0, "OPTIMAL", 10.0, 10.0),
            row(1, "UNKNOWN", np.nan, 15.0),
            row(2, "OPTIMAL", 10.0, 10.0),
        ]
    )
    config = GapConfig.from_dict({**GAP, "sizes": [{"jobs": 30, "machines": 4}]})
    report = gap_report(table, config, machine_mem=4 / 96, trace_cpu=96.0)
    assert "| 30 jobs, 4 machines | 3 | 2 | 0 | 1 | 60.0 | 2 |" in report
    assert "| 1 | 8 | UNKNOWN | 60.0 | 10.0 | 12.0 | n/a | 25.0% |" in report
    assert "| FIFO first-fit | 8.3% (25.0%) |" in report
    assert InstanceSize(30, 4).label in report
