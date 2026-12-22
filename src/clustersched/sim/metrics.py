"""Per-job and summary metrics computed from a simulation's job records."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from clustersched.sim.engine import SimResult

# Bounded slowdown, as used in the parallel job scheduling literature: durations below this many
# seconds count as this long, so a 1 s job that waits 9 s scores 1, not 10. Many trace tasks last
# 1 s (results/data_summary.md), and plain slowdown would let them swamp the average.
SLOWDOWN_FLOOR = 10.0


@dataclass(frozen=True)
class Summary:
    """One run's headline numbers. Times are in seconds, decision times in milliseconds."""

    n_jobs: int
    mean_jct: float
    p95_jct: float
    mean_wait: float
    mean_slowdown: float
    p95_slowdown: float
    cpu_utilization: float
    jain_fairness: float
    decision_p50_ms: float
    decision_p99_ms: float
    makespan: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def add_job_metrics(records: pd.DataFrame) -> pd.DataFrame:
    """Return records with jct, wait and slowdown columns added."""
    jct = records["end"] - records["arrival"]
    return records.assign(
        jct=jct,
        wait=records["start"] - records["arrival"],
        slowdown=np.maximum(jct / np.maximum(records["duration"], SLOWDOWN_FLOOR), 1.0),
    )


def jain_index(values: pd.Series) -> float:
    """(sum x)^2 / (n * sum x^2): 1 when all values are equal, 1/n when one value dominates."""
    x = values.to_numpy(dtype=np.float64)
    return float(x.sum() ** 2 / (len(x) * (x**2).sum()))


def arrival_window_utilization(records: pd.DataFrame, n_machines: int, machine_cpu: float) -> float:
    """Share of CPU capacity in use between the first and the last arrival.

    The drain after the last arrival is left out: one long job can keep a run going for hours
    on an almost idle cluster, which would make every scheduler look the same. Over the arrival
    window the number is comparable with the target load given to scale_load.
    """
    first, last = records["arrival"].min(), records["arrival"].max()
    if last == first:
        return float("nan")
    overlap = records["end"].clip(first, last) - records["start"].clip(first, last)
    return float((records["cpu"] * overlap).sum() / (n_machines * machine_cpu * (last - first)))


def summarize(result: SimResult, n_machines: int, machine_cpu: float) -> Summary:
    """Summarise a run; makespan runs from the first arrival to the last completion."""
    jobs = add_job_metrics(result.records)
    decision_ms = result.decision_seconds * 1000
    return Summary(
        n_jobs=len(jobs),
        mean_jct=float(jobs["jct"].mean()),
        p95_jct=float(np.percentile(jobs["jct"], 95)),
        mean_wait=float(jobs["wait"].mean()),
        mean_slowdown=float(jobs["slowdown"].mean()),
        p95_slowdown=float(np.percentile(jobs["slowdown"], 95)),
        cpu_utilization=arrival_window_utilization(jobs, n_machines, machine_cpu),
        jain_fairness=jain_index(jobs["slowdown"]),
        decision_p50_ms=float(np.percentile(decision_ms, 50)),
        decision_p99_ms=float(np.percentile(decision_ms, 99)),
        makespan=float(jobs["end"].max() - jobs["arrival"].min()),
    )
