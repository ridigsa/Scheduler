"""Download the Alibaba cluster-trace-v2018 batch tables and build a clean task table."""

import hashlib
import json
import logging
import tarfile
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces"

# From trace_2018.md in alibaba/clusterdata. The server is plain HTTP, so the checksum is the
# only guarantee that the file is the published one.
SHA256 = {
    "batch_task.tar.gz": "7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6",
    "machine_meta.tar.gz": "b5b1b786b22cd413a3674b8f2ebfb2f02fac991c95df537f363ef2797c8f6d55",
}

BATCH_TASK_COLUMNS = [
    "task_name",
    "instance_num",
    "job_name",
    "task_type",
    "status",
    "start_time",
    "end_time",
    "plan_cpu",
    "plan_mem",
]
MACHINE_META_COLUMNS = [
    "machine_id",
    "time_stamp",
    "failure_domain_1",
    "failure_domain_2",
    "cpu_num",
    "mem_size",
    "status",
]
STRING_COLUMNS = {"task_name": "str", "job_name": "str", "status": "str"}


def download(raw_dir: Path) -> None:
    """Fetch any missing trace archives into raw_dir and check them against SHA256."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = raw_dir / name
        if not path.exists():
            log.info("downloading %s", name)
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", partial)
            partial.replace(path)
        if _sha256(path) != expected:
            raise ValueError(f"{path} does not match the published checksum; delete it and rerun")


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean_tasks(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep finished tasks with valid demands, in cores, machine-memory fraction and seconds."""
    valid = (
        (raw["status"] == "Terminated")
        & (raw["instance_num"] > 0)
        & raw["task_type"].notna()
        & (raw["plan_cpu"] > 0)
        & (raw["plan_mem"] > 0)
        & (raw["plan_mem"] <= 100)
        # Time 0 is the start of the trace window, so these tasks probably began earlier and
        # their real duration is unknown.
        & (raw["start_time"] > 0)
        & (raw["end_time"] >= raw["start_time"])
    )
    tasks = raw.loc[valid]
    return pd.DataFrame(
        {
            "arrival": tasks["start_time"].astype("int64"),
            # Timestamps are whole seconds, so end == start means the task ran for under a second.
            "duration": (tasks["end_time"] - tasks["start_time"]).clip(lower=1).astype("int64"),
            "cpu": tasks["plan_cpu"] / 100,
            # plan_mem and every machine's mem_size share one [0, 100] scale with machines at 100.
            "mem": tasks["plan_mem"] / 100,
            "task_type": tasks["task_type"].astype("int8"),
            "job_name": tasks["job_name"],
            "task_name": tasks["task_name"],
            "instance_num": tasks["instance_num"].astype("int64"),
        }
    )


def read_tasks(source: str | Path | IO[bytes], chunksize: int = 1_000_000) -> pd.DataFrame:
    """Read a header-less batch_task CSV in chunks and return the cleaned tasks in time order."""
    cleaned = []
    n_raw = 0
    for chunk in pd.read_csv(
        source,
        header=None,
        names=BATCH_TASK_COLUMNS,
        dtype=STRING_COLUMNS,
        chunksize=chunksize,
    ):
        n_raw += len(chunk)
        cleaned.append(clean_tasks(chunk))
    tasks = pd.concat(cleaned, ignore_index=True)
    log.info("kept %d of %d batch_task rows", len(tasks), n_raw)
    # The CSV is not in time order; sorting makes time slices and day splits contiguous, and the
    # extra keys make the order, and so task_id, deterministic.
    tasks = tasks.sort_values(["arrival", "job_name", "task_name"], ignore_index=True)
    tasks.insert(0, "task_id", np.arange(len(tasks), dtype=np.int64))
    return tasks


def read_machine_capacity(source: str | Path | IO[bytes]) -> dict[str, float]:
    """Return machine count and per-machine capacity, in cores and memory fraction."""
    machines = pd.read_csv(source, header=None, names=MACHINE_META_COLUMNS)
    cpu_sizes = machines["cpu_num"].unique()
    if len(cpu_sizes) != 1 or (machines["mem_size"] != 100).any():
        raise ValueError(
            "machine_meta lists machines of different sizes; the simulator assumes one"
        )
    return {
        "count": int(machines["machine_id"].nunique()),
        "cpu": float(cpu_sizes[0]),
        "mem": 1.0,
    }


@contextmanager
def _open_csv(archive: Path) -> Iterator[IO[bytes]]:
    # Read the CSV straight out of the archive so the 800 MB extracted file never hits the disk.
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.next()
        csv = tar.extractfile(member) if member is not None else None
        if csv is None:
            raise ValueError(f"{archive} does not start with a regular file")
        yield csv


def build(raw_dir: Path, out_dir: Path) -> None:
    """Write tasks.parquet and machines.json to out_dir from the archives in raw_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with _open_csv(raw_dir / "machine_meta.tar.gz") as csv:
        machines = read_machine_capacity(csv)
    with _open_csv(raw_dir / "batch_task.tar.gz") as csv:
        tasks = read_tasks(csv)
    tasks.to_parquet(out_dir / "tasks.parquet", index=False)
    (out_dir / "machines.json").write_text(json.dumps(machines, indent=2) + "\n")
    log.info("wrote %d tasks and machine capacity to %s", len(tasks), out_dir)
