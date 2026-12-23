"""Run every scheduler at every load and seed, then gather the summaries into one table."""

import json
import logging
import multiprocessing
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from clustersched.experiments.run import SCHEDULERS, RunConfig, run, sample_slice_start
from clustersched.trace.slicing import load_split

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SweepConfig:
    """The grid to run; see configs/sweep.yaml."""

    schedulers: list[str]
    loads: list[float]
    seeds: list[int]
    workers: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SweepConfig":
        config = cls(
            schedulers=[str(name) for name in raw["schedulers"]],
            loads=[float(load) for load in raw["loads"]],
            seeds=[int(seed) for seed in raw["seeds"]],
            workers=int(raw["workers"]),
        )
        unknown = set(config.schedulers) - set(SCHEDULERS)
        if unknown:
            raise ValueError(f"unknown schedulers {sorted(unknown)}; one of {sorted(SCHEDULERS)}")
        if config.workers < 1:
            raise ValueError("workers must be at least 1")
        return config


def load_sweep(path: Path) -> SweepConfig:
    return SweepConfig.from_dict(yaml.safe_load(path.read_text()))


def plan_runs(base: RunConfig, grid: SweepConfig) -> list[RunConfig]:
    """One run per scheduler, load and seed, lowest load first.

    Low loads finish in seconds and high loads can take many minutes, so this order gives the
    most finished runs early if the sweep is stopped.
    """
    return [
        replace(base, scheduler=scheduler, target_load=load, seed=seed)
        for load, seed, scheduler in product(sorted(grid.loads), grid.seeds, grid.schedulers)
    ]


def finished(config: RunConfig, runs_dir: Path, slice_start: int) -> dict[str, Any] | None:
    """The run's summary if it is on disk and was made from this config and slice, else None."""
    path = runs_dir / config.run_id / "summary.json"
    if not path.exists():
        return None
    row: dict[str, Any] = json.loads(path.read_text())
    # A run left over from a different base config (machines, slice lengths) or a different way
    # of choosing slices must not be reused.
    made_with = {key: row.get(key) for key in asdict(config)}
    if made_with != asdict(config) or row.get("slice_start") != slice_start:
        return None
    return row


def _run_job(job: tuple[RunConfig, Path, Path, Path]) -> dict[str, Any]:
    # Module level so worker processes can import it.
    return run(*job)


def sweep(
    base: RunConfig,
    grid: SweepConfig,
    processed_dir: Path,
    split_path: Path,
    runs_dir: Path,
    out_path: Path,
) -> pd.DataFrame:
    """Run every planned run not already on disk, then write one summary row per run."""
    planned = plan_runs(base, grid)
    test_days = load_split(split_path)["test"]
    slice_hours = base.warmup_hours + base.measure_hours
    starts = {seed: sample_slice_start(test_days, slice_hours, seed) for seed in grid.seeds}
    todo = [c for c in planned if finished(c, runs_dir, starts[c.seed]) is None]
    log.info(
        "%d runs planned, %d already on disk, %d to run",
        len(planned),
        len(planned) - len(todo),
        len(todo),
    )
    jobs = [(config, processed_dir, split_path, runs_dir) for config in todo]
    began = time.perf_counter()
    if grid.workers == 1:
        _log_progress(map(_run_job, jobs), len(jobs), began)
    else:
        # A fresh process per run returns its memory to the system and keeps runs from
        # sharing state; spawn is the only start method on Windows, so use it everywhere.
        context = multiprocessing.get_context("spawn")
        with context.Pool(grid.workers, maxtasksperchild=1) as pool:
            _log_progress(pool.imap_unordered(_run_job, jobs), len(jobs), began)

    summaries = [finished(c, runs_dir, starts[c.seed]) for c in planned]
    table = pd.DataFrame([row for row in summaries if row is not None])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False)
    log.info("wrote %d rows to %s", len(table), out_path)
    return table


def _log_progress(rows: Iterable[dict[str, Any]], total: int, began: float) -> None:
    for done, row in enumerate(rows, start=1):
        log.info(
            "%d/%d done after %.0f s: %s_load%g_seed%d took %.0f s, mean JCT %.1f s",
            done,
            total,
            time.perf_counter() - began,
            row["scheduler"],
            row["target_load"],
            row["seed"],
            row["wall_seconds"],
            row["mean_jct"],
        )
