"""Day splits, time windows, instance expansion and load scaling for task tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DAY = 86_400
SPLITS = ("train", "validation", "test")


def load_split(path: Path) -> dict[str, list[int]]:
    """Read the train, validation and test day lists from a YAML config."""
    split = yaml.safe_load(path.read_text())
    return {name: [int(day) for day in split[name]] for name in SPLITS}


def select_days(tasks: pd.DataFrame, days: list[int]) -> pd.DataFrame:
    return tasks[(tasks["arrival"] // DAY).isin(days)]


def window(tasks: pd.DataFrame, start: float, length: float) -> pd.DataFrame:
    """Tasks arriving in [start, start + length)."""
    arrival = tasks["arrival"]
    return tasks[(arrival >= start) & (arrival < start + length)]


def expand(tasks: pd.DataFrame, max_instances: int) -> pd.DataFrame:
    """Turn each task into min(instance_num, max_instances) identical jobs numbered by job_id."""
    if max_instances < 1:
        raise ValueError("max_instances must be at least 1")
    counts = np.minimum(tasks["instance_num"].to_numpy(), max_instances)
    rows = np.repeat(np.arange(len(tasks)), counts)
    columns = ["task_id", "arrival", "duration", "cpu", "mem"]
    jobs = tasks.iloc[rows][columns].reset_index(drop=True)
    jobs.insert(0, "job_id", np.arange(len(jobs), dtype=np.int64))
    return jobs


def offered_load(
    jobs: pd.DataFrame, n_machines: int, machine_cpu: float, machine_mem: float
) -> float:
    """Work arriving per second divided by cluster capacity, for the busier resource."""
    span = jobs["arrival"].max() - jobs["arrival"].min()
    if span <= 0:
        raise ValueError("jobs must arrive over a positive time span")
    cpu = (jobs["cpu"] * jobs["duration"]).sum() / (n_machines * machine_cpu * span)
    mem = (jobs["mem"] * jobs["duration"]).sum() / (n_machines * machine_mem * span)
    # The cluster saturates on whichever resource runs out first.
    return float(max(cpu, mem))


def scale_load(
    jobs: pd.DataFrame,
    n_machines: int,
    target_util: float,
    machine_cpu: float,
    machine_mem: float,
) -> pd.DataFrame:
    """Stretch or compress arrival times so offered_load equals target_util.

    Arrivals are shifted to start at 0 and keep their order; durations and demands are unchanged.
    """
    if target_util <= 0:
        raise ValueError("target_util must be positive")
    factor = offered_load(jobs, n_machines, machine_cpu, machine_mem) / target_util
    scaled = jobs.copy()
    scaled["arrival"] = (jobs["arrival"] - jobs["arrival"].min()) * factor
    return scaled
