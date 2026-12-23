"""Features of a task that are known when it is submitted.

History features summarise tasks that had already finished when the task arrived, using the
trace's own times. In a simulation with compressed arrivals some of those tasks may not have
finished yet; the features describe what the real cluster knew, not what the simulated one does.
"""

import re

import numpy as np
import numpy.typing as npt
import pandas as pd

from clustersched.trace.slicing import DAY

HOUR = 3600
NAME_KINDS = {"M": 0, "R": 1, "J": 2, "L": 3, "task": 4, "MergeTask": 5}
OTHER_KIND = len(NAME_KINDS)
# No day-of-week feature: the trace has seven usable days, so the test days fall on weekdays
# that the training days never show and the model could not learn anything from it.
FEATURES = [
    "cpu",
    "mem",
    "instance_num",
    "task_type",
    "name_kind",
    "n_parents",
    "tasks_in_job",
    "hour_of_day",
    "name_history_count",
    "name_history_mean_log",
    "job_history_count",
    "job_history_mean_log",
]
CATEGORICAL = ["task_type", "name_kind"]
COLUMNS = [
    "arrival",
    "duration",
    "cpu",
    "mem",
    "instance_num",
    "task_type",
    "job_name",
    "task_name",
]

# Tasks of a job's DAG are named by kind letter and index, then one _n per parent task, as in
# R2_1 or J12_6_7_11. Some names carry a _StgN suffix and some are cut short; the prefix still
# gives the kind and the parents listed.
_DAG_NAME = re.compile(r"^([A-Z])(\d+)((?:_\d+)*)")


def parse_task_name(name: str) -> tuple[int, int]:
    """Kind code and number of parent tasks of a trace task name."""
    if name.startswith("task_"):
        return NAME_KINDS["task"], 0
    if name == "MergeTask":
        return NAME_KINDS["MergeTask"], 0
    match = _DAG_NAME.match(name)
    if match is None or match.group(1) not in NAME_KINDS:
        return OTHER_KIND, 0
    return NAME_KINDS[match.group(1)], match.group(3).count("_")


def finished_history(
    keys: npt.NDArray[np.int64],
    arrival: npt.NDArray[np.int64],
    end: npt.NDArray[np.int64],
    value: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Count and mean of value over same-key tasks that ended by each task's arrival.

    The mean is NaN when there are none. A task never counts itself: it ends after it arrives.
    """
    if len(keys) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    if (end <= arrival).any():
        raise ValueError("every task must end after it arrives")
    # One sorted array of (key, end) pairs packed into integers, so every task's history is
    # the run between its key's first entry and the last end at or before its arrival.
    scale = int(end.max()) + 1
    if int(keys.max()) >= np.iinfo(np.int64).max // scale:
        raise ValueError("too many keys for the time range to pack into int64")
    done = keys * scale + end
    order = np.argsort(done, kind="stable")
    done = done[order]
    sums = np.concatenate([[0.0], np.cumsum(value[order])])
    first = np.searchsorted(done, keys * scale, side="left")
    upto = np.searchsorted(done, keys * scale + arrival, side="right")
    count = upto - first
    mean = np.full(len(keys), np.nan)
    seen = count > 0
    mean[seen] = (sums[upto[seen]] - sums[first[seen]]) / count[seen]
    return count.astype(np.int64), mean


def build_features(tasks: pd.DataFrame) -> pd.DataFrame:
    """Submit-time features of every task, with the same index as tasks.

    tasks_in_job counts the job's tasks over the whole trace: a job submits its DAG at once, so
    its size is known when the first task arrives. Tasks that did not terminate normally were
    dropped from the processed trace, so for the few jobs with such a task the count is lower.
    hour_of_day is in trace time; the trace does not say which clock hour its time 0 was.
    """
    missing = [c for c in COLUMNS if c not in tasks.columns]
    if missing:
        raise ValueError(f"tasks lack columns {missing}")
    arrival = tasks["arrival"].to_numpy(dtype=np.int64)
    duration = tasks["duration"].to_numpy(dtype=np.int64)
    end = arrival + duration
    log_duration = np.log(duration.astype(np.float64))

    name_codes, names = pd.factorize(tasks["task_name"])
    job_codes, _ = pd.factorize(tasks["job_name"])
    name_codes = name_codes.astype(np.int64)
    job_codes = job_codes.astype(np.int64)
    parsed = np.array([parse_task_name(str(name)) for name in names], dtype=np.int64)
    parsed = parsed.reshape(-1, 2)

    name_count, name_mean = finished_history(name_codes, arrival, end, log_duration)
    job_count, job_mean = finished_history(job_codes, arrival, end, log_duration)
    return pd.DataFrame(
        {
            "cpu": tasks["cpu"].to_numpy(dtype=np.float32),
            "mem": tasks["mem"].to_numpy(dtype=np.float32),
            "instance_num": tasks["instance_num"].to_numpy(dtype=np.int32),
            "task_type": tasks["task_type"].to_numpy(dtype=np.int8),
            "name_kind": parsed[name_codes, 0].astype(np.int8),
            "n_parents": parsed[name_codes, 1].astype(np.int16),
            "tasks_in_job": np.bincount(job_codes)[job_codes].astype(np.int32),
            "hour_of_day": ((arrival % DAY) // HOUR).astype(np.int8),
            "name_history_count": name_count.astype(np.int32),
            "name_history_mean_log": name_mean.astype(np.float32),
            "job_history_count": job_count.astype(np.int32),
            "job_history_mean_log": job_mean.astype(np.float32),
        },
        index=tasks.index,
    )
