"""Run one scheduler on one sampled slice of the test days; write its job records and summary."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from clustersched.schedulers.base import Scheduler
from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.easy_backfilling import EasyBackfilling
from clustersched.schedulers.estimator import ORACLE, Estimator
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.schedulers.sjf import ShortestJobFirst
from clustersched.schedulers.tetris import Tetris
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate
from clustersched.sim.job import jobs_from_frame
from clustersched.sim.metrics import summarize
from clustersched.trace.slicing import DAY, expand, load_split, scale_load, window

log = logging.getLogger(__name__)

HOUR = 3600
TASK_COLUMNS = ["task_id", "arrival", "duration", "cpu", "mem", "instance_num"]
PREDICTIONS = "predicted_duration.parquet"


@dataclass(frozen=True)
class RunConfig:
    """Everything that decides a run's job records; see configs/run.yaml."""

    scheduler: str
    target_load: float
    seed: int
    machines: int
    warmup_hours: float
    measure_hours: float
    max_instances: int
    tetris_srt_weight: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "RunConfig":
        expected = {field.name for field in fields(cls)}
        if set(raw) != expected:
            raise ValueError(
                f"run config needs exactly {sorted(expected)}; "
                f"missing {sorted(expected - set(raw))}, unknown {sorted(set(raw) - expected)}"
            )
        config = cls(
            scheduler=str(raw["scheduler"]),
            target_load=float(raw["target_load"]),
            seed=int(raw["seed"]),
            machines=int(raw["machines"]),
            warmup_hours=float(raw["warmup_hours"]),
            measure_hours=float(raw["measure_hours"]),
            max_instances=int(raw["max_instances"]),
            tetris_srt_weight=float(raw["tetris_srt_weight"]),
        )
        if config.scheduler not in SCHEDULERS:
            raise ValueError(f"unknown scheduler {config.scheduler!r}; one of {sorted(SCHEDULERS)}")
        return config

    @property
    def run_id(self) -> str:
        return f"{self.scheduler}_load{self.target_load:g}_seed{self.seed}"


# Each factory gets the config and a function that loads the duration model's predictions for
# the run's jobs; only the predicted schedulers call it, so the others need no prediction file.
SCHEDULERS: dict[str, Callable[[RunConfig, Callable[[], Estimator]], Scheduler]] = {
    "fifo-first-fit": lambda config, predicted: FifoFirstFit(),
    "best-fit": lambda config, predicted: BestFit(),
    "sjf-oracle": lambda config, predicted: ShortestJobFirst(ORACLE),
    "sjf-predicted": lambda config, predicted: ShortestJobFirst(predicted()),
    "easy-oracle": lambda config, predicted: EasyBackfilling(ORACLE),
    "easy-predicted": lambda config, predicted: EasyBackfilling(predicted()),
    "tetris-oracle": lambda config, predicted: Tetris(srt_weight=config.tetris_srt_weight),
}


def load_config(path: Path, **overrides: Any) -> RunConfig:
    """Read a run config from YAML; keyword arguments that are not None replace its values."""
    config = RunConfig.from_dict(yaml.safe_load(path.read_text()))
    return replace(config, **{key: value for key, value in overrides.items() if value is not None})


def sample_slice_start(test_days: list[int], slice_hours: float, seed: int) -> int:
    """Start of the seed's slice: one of the back-to-back slice_hours slices of the test days."""
    # Seeds must not share jobs. Drawing a start per seed let two seeds land on the same or
    # overlapping hours, which makes them look more alike than independent samples and narrows
    # the confidence bands for no reason.
    days = sorted(test_days)
    if days != list(range(days[0], days[-1] + 1)):
        raise ValueError("test days must be consecutive")
    n_slices = int((days[-1] + 1 - days[0]) * DAY // (slice_hours * HOUR))
    if n_slices < 1:
        raise ValueError("the slice is longer than the test days")
    if not 0 <= seed < n_slices:
        raise ValueError(f"seed must be in [0, {n_slices}): the test days hold {n_slices} slices")
    # Fixed so a seed always means the same slice; shuffled so low seeds are not all one day.
    order = np.random.default_rng(0).permutation(n_slices)
    return days[0] * DAY + int(order[seed] * slice_hours * HOUR)


def build_jobs(
    tasks: pd.DataFrame, config: RunConfig, start: int, machine_cpu: float, machine_mem: float
) -> tuple[pd.DataFrame, float]:
    """Expand and load-scale the slice; return the jobs and the scaled time measuring starts.

    The whole slice, warm-up included, is scaled with one factor, so the warm-up runs at the
    target load too.
    """
    slice_seconds = (config.warmup_hours + config.measure_hours) * HOUR
    jobs = expand(window(tasks, start, slice_seconds), config.max_instances)
    measured = jobs["arrival"] >= start + config.warmup_hours * HOUR
    if not measured.any():
        raise ValueError(f"no task arrives in the measured part of the slice at {start}")
    scaled = scale_load(jobs, config.machines, config.target_load, machine_cpu, machine_mem)
    return scaled, float(scaled.loc[measured, "arrival"].min())


def predicted_estimator(jobs: pd.DataFrame, processed_dir: Path) -> Estimator:
    """Estimator that returns the duration model's prediction for each job's task."""
    path = processed_dir / PREDICTIONS
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; cs predict-durations writes it")
    task_id = jobs["task_id"]
    predictions = pd.read_parquet(
        path, filters=[("task_id", ">=", int(task_id.min())), ("task_id", "<=", int(task_id.max()))]
    )
    per_job = task_id.map(predictions.set_index("task_id")["predicted_duration"])
    if per_job.isna().any():
        raise ValueError(f"{path} has no prediction for {int(per_job.isna().sum())} of the jobs")
    # A list indexed by job_id is the cheapest lookup; schedulers ask for estimates constantly.
    estimates = [0.0] * len(jobs)
    for job_id, estimate in zip(jobs["job_id"], per_job, strict=True):
        estimates[int(job_id)] = float(estimate)
    return Estimator("predicted", lambda job: estimates[job.job_id])


def run(config: RunConfig, processed_dir: Path, split_path: Path, out_dir: Path) -> dict[str, Any]:
    """Simulate one run, write records.parquet and summary.json, and return the summary row."""
    machines = json.loads((processed_dir / "machines.json").read_text())
    slice_hours = config.warmup_hours + config.measure_hours
    start = sample_slice_start(load_split(split_path)["test"], slice_hours, config.seed)
    # Read only the slice: the whole table is millions of rows, and sweeps run several at once.
    end = start + int(np.ceil(slice_hours * HOUR))
    tasks = pd.read_parquet(
        processed_dir / "tasks.parquet",
        columns=TASK_COLUMNS,
        filters=[("arrival", ">=", start), ("arrival", "<", end)],
    )
    frame, measure_from = build_jobs(tasks, config, start, machines["cpu"], machines["mem"])
    scheduler = SCHEDULERS[config.scheduler](
        config, lambda: predicted_estimator(frame, processed_dir)
    )

    began = time.perf_counter()
    result = simulate(
        jobs_from_frame(frame),
        Cluster(config.machines, machines["cpu"], machines["mem"]),
        scheduler,
    )
    wall_seconds = time.perf_counter() - began
    summary = summarize(result, config.machines, machines["cpu"], measure_from)

    row = {
        **asdict(config),
        "scheduler_name": scheduler.name,
        "slice_start": start,
        "wall_seconds": wall_seconds,
        **summary.to_dict(),
    }
    run_dir = out_dir / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    records = result.records.assign(measured=result.records["arrival"] >= measure_from)
    records.to_parquet(run_dir / "records.parquet", index=False)
    (run_dir / "summary.json").write_text(json.dumps(row, indent=2) + "\n")
    log.info(
        "%s: %d measured jobs, mean JCT %.1f s, utilisation %.2f at target %g, %.0f s",
        config.run_id,
        summary.n_jobs,
        summary.mean_jct,
        summary.cpu_utilization,
        config.target_load,
        wall_seconds,
    )
    return row
