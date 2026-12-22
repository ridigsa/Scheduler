"""Synthetic workloads with Poisson arrivals and lognormal demands fitted to the trace."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import yaml


@dataclass(frozen=True)
class LogNormal:
    """Lognormal given by the mean and std of log values, clipped to [low, high]."""

    log_mean: float
    log_std: float
    low: float
    high: float

    @classmethod
    def fit(cls, values: pd.Series) -> "LogNormal":
        logs = np.log(values.to_numpy(dtype=np.float64))
        return cls(float(logs.mean()), float(logs.std()), float(values.min()), float(values.max()))

    def sample(self, rng: np.random.Generator, n: int) -> npt.NDArray[np.float64]:
        return np.clip(np.exp(rng.normal(self.log_mean, self.log_std, n)), self.low, self.high)


@dataclass(frozen=True)
class WorkloadParams:
    """Arrival rate in tasks per second and one distribution per task attribute."""

    arrival_rate: float
    duration: LogNormal
    cpu: LogNormal
    mem: LogNormal
    instance_num: LogNormal

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "WorkloadParams":
        return cls(
            arrival_rate=float(raw["arrival_rate"]),
            duration=LogNormal(**raw["duration"]),
            cpu=LogNormal(**raw["cpu"]),
            mem=LogNormal(**raw["mem"]),
            instance_num=LogNormal(**raw["instance_num"]),
        )


def fit(tasks: pd.DataFrame) -> WorkloadParams:
    """Fit WorkloadParams to a task table with the columns written by alibaba.build."""
    hourly = np.bincount(tasks["arrival"].to_numpy() // 3600)
    # The first and last day of the trace window are almost empty and would drag a plain average
    # down; the median alone is too low because busy hours skew the counts upward.
    active = hourly[hourly >= 0.1 * np.median(hourly)]
    return WorkloadParams(
        arrival_rate=float(active.mean()) / 3600,
        duration=LogNormal.fit(tasks["duration"]),
        cpu=LogNormal.fit(tasks["cpu"]),
        mem=LogNormal.fit(tasks["mem"]),
        instance_num=LogNormal.fit(tasks["instance_num"]),
    )


def generate(params: WorkloadParams, n_tasks: int, seed: int) -> pd.DataFrame:
    """Draw n_tasks independent tasks; the same seed always gives the same table."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1 / params.arrival_rate, n_tasks)
    return pd.DataFrame(
        {
            "task_id": np.arange(n_tasks, dtype=np.int64),
            # Whole seconds, as in the trace, so several tasks can share an arrival time.
            "arrival": np.floor(np.cumsum(gaps)).astype(np.int64),
            "duration": np.rint(params.duration.sample(rng, n_tasks)).astype(np.int64),
            "cpu": params.cpu.sample(rng, n_tasks),
            "mem": params.mem.sample(rng, n_tasks),
            "instance_num": np.rint(params.instance_num.sample(rng, n_tasks)).astype(np.int64),
        }
    )


def save_params(params: WorkloadParams, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(asdict(params), sort_keys=False))


def load_params(path: Path) -> WorkloadParams:
    return WorkloadParams.from_dict(yaml.safe_load(path.read_text()))
