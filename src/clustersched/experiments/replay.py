"""Export half an hour of two sweep runs for the replay viewer in viewer/."""

import json
import logging
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml

from clustersched.experiments.run import HOUR, SCHEDULERS, RunConfig, run, sample_slice_start
from clustersched.experiments.sweep import finished
from clustersched.trace.slicing import DAY, load_split

log = logging.getLogger(__name__)

MINUTE = 60
# Shares are written as whole thousandths: three digits per number keeps the file small.
PER_MILLE = 1000


@dataclass(frozen=True)
class ReplayConfig:
    """Which runs and which stretch of them to export; see configs/replay.yaml."""

    schedulers: list[str]
    target_load: float
    seed: int
    window_start_minutes: float
    window_minutes: float
    step_seconds: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ReplayConfig":
        expected = {field.name for field in fields(cls)}
        if set(raw) != expected:
            raise ValueError(
                f"replay config needs exactly {sorted(expected)}; "
                f"missing {sorted(expected - set(raw))}, unknown {sorted(set(raw) - expected)}"
            )
        config = cls(
            schedulers=[str(name) for name in raw["schedulers"]],
            target_load=float(raw["target_load"]),
            seed=int(raw["seed"]),
            window_start_minutes=float(raw["window_start_minutes"]),
            window_minutes=float(raw["window_minutes"]),
            step_seconds=float(raw["step_seconds"]),
        )
        unknown = set(config.schedulers) - set(SCHEDULERS)
        if unknown:
            raise ValueError(f"unknown schedulers {sorted(unknown)}; one of {sorted(SCHEDULERS)}")
        if len(config.schedulers) != 2:
            raise ValueError("the viewer shows exactly two schedulers side by side")
        if config.window_start_minutes < 0:
            raise ValueError("window_start_minutes must not be negative")
        if config.step_seconds <= 0 or config.window_minutes <= 0:
            raise ValueError("window_minutes and step_seconds must be positive")
        if not float(config.window_minutes * MINUTE / config.step_seconds).is_integer():
            raise ValueError("the window must be a whole number of steps")
        return config

    @property
    def frames(self) -> int:
        return round(self.window_minutes * MINUTE / self.step_seconds)


def load_replay_config(path: Path) -> ReplayConfig:
    return ReplayConfig.from_dict(yaml.safe_load(path.read_text()))


def machine_use(
    records: pd.DataFrame, n_machines: int, column: str, start: float, step: float, frames: int
) -> npt.NDArray[np.float64]:
    """Mean amount of column in use on each machine over each step, shape (frames, machines)."""
    edges = start + step * np.arange(frames + 1)
    use = np.zeros((frames, n_machines))
    # A job that ended before the first edge adds the same amount at every edge, so it cancels
    # out of every step; dropping it only saves work.
    live = records[(records["end"] > edges[0]) & (records["start"] < edges[-1])]
    for machine, jobs in live.groupby("machine"):
        amount = jobs[column].to_numpy(dtype=np.float64)
        in_use = _amount_seconds(jobs["start"].to_numpy(dtype=np.float64), amount, edges)
        in_use -= _amount_seconds(jobs["end"].to_numpy(dtype=np.float64), amount, edges)
        use[:, int(machine)] = np.diff(in_use) / step
    return use


def _amount_seconds(
    times: npt.NDArray[np.float64], amount: npt.NDArray[np.float64], edges: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    # Sum over jobs of amount * max(0, edge - time) at each edge, from sorted prefix sums. Times
    # are taken from the first edge so the products stay small next to the trace's timestamps.
    order = np.argsort(times)
    offset = times[order] - edges[0]
    weight = amount[order]
    reached = np.searchsorted(offset, edges - edges[0], side="right")
    total = np.concatenate([[0.0], np.cumsum(weight)])
    weighted = np.concatenate([[0.0], np.cumsum(weight * offset)])
    result: npt.NDArray[np.float64] = (edges - edges[0]) * total[reached] - weighted[reached]
    return result


def waiting(records: pd.DataFrame, times: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Jobs that have arrived but not started at each time."""
    arrived = np.searchsorted(np.sort(records["arrival"].to_numpy()), times, side="right")
    started = np.searchsorted(np.sort(records["start"].to_numpy()), times, side="right")
    result: npt.NDArray[np.int64] = (arrived - started).astype(np.int64)
    return result


def finished_jct(
    records: pd.DataFrame, start: float, end: float, times: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Count and total JCT of the jobs arriving in [start, end) that have finished by each time."""
    inside = records[(records["arrival"] >= start) & (records["arrival"] < end)]
    order = np.argsort(inside["end"].to_numpy())
    done_at = inside["end"].to_numpy(dtype=np.float64)[order]
    jct = (inside["end"] - inside["arrival"]).to_numpy(dtype=np.float64)[order]
    count = np.searchsorted(done_at, times, side="right").astype(np.int64)
    total = np.concatenate([[0.0], np.cumsum(jct)])[count]
    return count, total


def replay_frames(
    records: pd.DataFrame,
    n_machines: int,
    machine_cpu: float,
    machine_mem: float,
    start: float,
    config: ReplayConfig,
) -> dict[str, Any]:
    """One run's stretch: each machine's CPU and memory share per step, and the queue and
    finished jobs at every step boundary."""
    step = config.step_seconds
    end = start + config.window_minutes * MINUTE
    times = start + step * np.arange(config.frames + 1)
    cpu = machine_use(records, n_machines, "cpu", start, step, config.frames) / machine_cpu
    mem = machine_use(records, n_machines, "mem", start, step, config.frames) / machine_mem
    count, total = finished_jct(records, start, end, times)
    return {
        "cpu": np.rint(cpu * PER_MILLE).astype(int).tolist(),
        "mem": np.rint(mem * PER_MILLE).astype(int).tolist(),
        "waiting": waiting(records, times).tolist(),
        "finished": count.tolist(),
        "jct_sum": np.rint(total).astype(int).tolist(),
    }


def export_replay(
    base: RunConfig,
    config: ReplayConfig,
    processed_dir: Path,
    split_path: Path,
    runs_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Write the viewer's JSON for the configured stretch, running any run not already on disk."""
    machines = json.loads((processed_dir / "machines.json").read_text())
    slice_hours = base.warmup_hours + base.measure_hours
    slice_start = sample_slice_start(load_split(split_path)["test"], slice_hours, config.seed)
    panels = []
    for name in config.schedulers:
        run_config = replace(base, scheduler=name, target_load=config.target_load, seed=config.seed)
        row = finished(run_config, runs_dir, slice_start)
        if row is None:
            log.info("%s is not in %s; running it", run_config.run_id, runs_dir)
            row = run(run_config, processed_dir, split_path, runs_dir)
        records = pd.read_parquet(runs_dir / run_config.run_id / "records.parquet")
        # Every scheduler gets the same jobs, so the first arrival, and with it the window, is the
        # same in each run.
        start = float(records["arrival"].min()) + config.window_start_minutes * MINUTE
        frames = replay_frames(
            records, base.machines, float(machines["cpu"]), float(machines["mem"]), start, config
        )
        panels.append(
            {
                "scheduler": name,
                "name": row["scheduler_name"],
                "run_mean_jct": round(float(row["mean_jct"]), 1),
                **frames,
            }
        )
    document = {
        "target_load": config.target_load,
        "seed": config.seed,
        "slice": f"day {slice_start // DAY}, {slice_start % DAY // HOUR:02d}:00",
        "machines": base.machines,
        "machine_cpu": float(machines["cpu"]),
        "measure_hours": base.measure_hours,
        "window_start_minutes": config.window_start_minutes,
        "window_minutes": config.window_minutes,
        "step_seconds": config.step_seconds,
        "schedulers": panels,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, separators=(",", ":")) + "\n")
    log.info("wrote %d steps of %s to %s", config.frames, " and ".join(config.schedulers), out_path)
    return document
