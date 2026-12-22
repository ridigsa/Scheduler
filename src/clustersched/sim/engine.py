"""Event loop: replay arrivals, ask the scheduler for placements, check them, record every job."""

import heapq
import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job

ARRIVAL = "arrival"
COMPLETION = "completion"


class InvalidPlacement(Exception):
    """A scheduler asked for a placement that breaks the simulator's rules."""


class SimulationError(Exception):
    """The run could not finish every job."""


@dataclass
class SimResult:
    """One row per job (arrival, start, end, machine and demands) and each call's wall time."""

    records: pd.DataFrame
    decision_seconds: npt.NDArray[np.float64]


def simulate(jobs: list[Job], cluster: Cluster, scheduler: Scheduler) -> SimResult:
    """Run every job through the cluster under the scheduler until all have finished."""
    by_id = _index_jobs(jobs, cluster)
    # Each event is (time, seq, kind, job_id). seq is unique and increasing, so ties in time are
    # broken by insertion order and two runs always pop events in the same order. A sorted list
    # is already a valid heap.
    ordered = sorted(jobs, key=lambda job: (job.arrival, job.job_id))
    events = [(job.arrival, seq, ARRIVAL, job.job_id) for seq, job in enumerate(ordered)]
    seq = len(events)
    pending: dict[int, Job] = {}
    start: dict[int, float] = {}
    machine_of: dict[int, int] = {}
    decision_seconds: list[float] = []
    scheduler.reset()

    while events:
        now = events[0][0]
        # Apply every event at this timestamp before scheduling, so the scheduler sees all
        # resources freed and all jobs arrived at once.
        while events and events[0][0] == now:
            _, _, kind, job_id = heapq.heappop(events)
            if kind == ARRIVAL:
                pending[job_id] = by_id[job_id]
            else:
                cluster.release(by_id[job_id], machine_of[job_id])
        if not pending:
            continue

        # Pass a view, not a copy: copying a queue of tens of thousands of jobs on every call
        # was most of the run time on a congested day (see the git history of sim_perf.md).
        began = time.perf_counter()
        placements = scheduler.schedule(now, pending.values(), cluster)
        decision_seconds.append(time.perf_counter() - began)

        for placement in placements:
            job = _validate(placement, pending, cluster)
            machine = placement[1]
            cluster.place(job, machine, now)
            del pending[job.job_id]
            start[job.job_id] = now
            machine_of[job.job_id] = machine
            heapq.heappush(events, (now + job.duration, seq, COMPLETION, job.job_id))
            seq += 1

    if pending:
        raise SimulationError(
            f"{len(pending)} jobs never started: the scheduler waited with no event left to wake it"
        )
    return SimResult(_records(ordered, start, machine_of), np.array(decision_seconds))


def _index_jobs(jobs: list[Job], cluster: Cluster) -> dict[int, Job]:
    by_id: dict[int, Job] = {}
    for job in jobs:
        if job.job_id in by_id:
            raise ValueError(f"job_id {job.job_id} appears more than once")
        if job.duration <= 0:
            raise ValueError(f"job {job.job_id} has a non-positive duration")
        if not cluster.fits_empty_machine(job):
            raise ValueError(f"job {job.job_id} is larger than a whole machine")
        by_id[job.job_id] = job
    return by_id


def _validate(placement: Placement, pending: dict[int, Job], cluster: Cluster) -> Job:
    job_id, machine = placement
    job = pending.get(job_id)
    if job is None:
        raise InvalidPlacement(f"job {job_id} is not pending (unknown, running or done)")
    if not 0 <= machine < cluster.n_machines:
        raise InvalidPlacement(f"machine {machine} does not exist")
    if not cluster.fits(job, machine):
        raise InvalidPlacement(f"job {job_id} does not fit on machine {machine}")
    return job


def _records(jobs: list[Job], start: dict[int, float], machine_of: dict[int, int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "job_id": [job.job_id for job in jobs],
            "arrival": [job.arrival for job in jobs],
            "duration": [job.duration for job in jobs],
            "cpu": [job.cpu for job in jobs],
            "mem": [job.mem for job in jobs],
            "start": [start[job.job_id] for job in jobs],
            "end": [start[job.job_id] + job.duration for job in jobs],
            "machine": [machine_of[job.job_id] for job in jobs],
        }
    )
