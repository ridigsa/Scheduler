"""EASY backfilling: FIFO first-fit, with later jobs filling gaps that cannot delay the head job."""

import heapq
import math
from collections.abc import Collection, Iterable, Iterator
from typing import NamedTuple

import numpy as np

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.capacity import FreeCapacity
from clustersched.schedulers.estimator import ORACLE, Estimator
from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.job import Job


class Reservation(NamedTuple):
    """Where and when the blocked head job is promised to start, and the room it leaves there."""

    machine: int
    time: float
    spare_cpu: float
    spare_mem: float


class EasyBackfilling(Scheduler):
    """FIFO first-fit until the head job is blocked, then backfilling behind it.

    The head job gets a reservation: the earliest time and machine at which it fits, assuming
    running jobs end when the estimator says. A later job starts now only if it cannot delay that
    reservation. Only the head is protected, but every job becomes the head in turn, so with
    correct estimates none starves.
    """

    def __init__(self, estimator: Estimator = ORACLE) -> None:
        self.estimator = estimator
        self.name = f"EASY backfilling ({estimator.name})"
        self.reset()

    def reset(self) -> None:
        # Every job this scheduler started, as (estimated end, job_id, machine, job), so finding a
        # reservation reads only the jobs that end before it instead of every running job.
        # job_id is unique, so ties never fall through to comparing Jobs.
        self._ends: list[tuple[float, int, int, Job]] = []

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        free = FreeCapacity(cluster)
        queue = iter(pending)
        started, head = _first_fit_until_blocked(queue, free)
        self._remember(started, now)
        if head is not None:
            # queue resumes after the head, so this is every job behind it.
            candidates = free.could_fit(queue)
            if candidates:
                just_started = {job.job_id for job, _ in started}
                reservation = self._reserve(head, now, cluster, free, just_started)
                backfilled = self._backfill(candidates, now, free, reservation)
                self._remember(backfilled, now)
                started += backfilled
        return [(job.job_id, machine) for job, machine in started]

    def _remember(self, started: list[tuple[Job, int]], now: float) -> None:
        for job, machine in started:
            end = now + self.estimator.estimate(job)
            heapq.heappush(self._ends, (end, job.job_id, machine, job))

    def _reserve(
        self, head: Job, now: float, cluster: Cluster, free: FreeCapacity, just_started: set[int]
    ) -> Reservation:
        cpu, mem = free.cpu.copy(), free.mem.copy()
        passed = []
        try:
            while self._ends:
                end, job_id, machine, job = self._ends[0]
                if job_id not in cluster.running[machine] and job_id not in just_started:
                    heapq.heappop(self._ends)
                    continue
                passed.append(heapq.heappop(self._ends))
                cpu[machine] += job.cpu
                mem[machine] += job.mem
                if head.cpu <= cpu[machine] + EPS and head.mem <= mem[machine] + EPS:
                    # A job that has run past its estimate is assumed to end now; only a wrong
                    # estimate (never the oracle) gets here. Other jobs ending at this same moment
                    # are not counted, which can only make the spare room smaller, never larger.
                    return Reservation(
                        machine,
                        max(end, now),
                        float(cpu[machine] - head.cpu),
                        float(mem[machine] - head.mem),
                    )
            raise RuntimeError(
                f"job {head.job_id} fits nowhere even after every running job ends; "
                "EASY backfilling must start every job on the cluster itself"
            )
        finally:
            for entry in passed:
                heapq.heappush(self._ends, entry)

    def _backfill(
        self, candidates: Iterable[Job], now: float, free: FreeCapacity, reservation: Reservation
    ) -> list[tuple[Job, int]]:
        estimate = self.estimator.estimate
        reserved = reservation.machine
        spare_cpu, spare_mem = reservation.spare_cpu, reservation.spare_mem
        elsewhere_cpu, elsewhere_mem = _most_room_elsewhere(free, reserved)
        started = []
        for job in candidates:
            # Scalar tests before the numpy mask: the reserved machine often has the most room, so
            # most of a long queue passes could_fit only to be refused it.
            fits_elsewhere = job.cpu <= elsewhere_cpu + EPS and job.mem <= elsewhere_mem + EPS
            may_use_reserved = free.fits(job, reserved) and (
                (job.cpu <= spare_cpu + EPS and job.mem <= spare_mem + EPS)
                or now + estimate(job) <= reservation.time
            )
            if not (fits_elsewhere or may_use_reserved):
                continue
            fits = free.fit_mask(job)
            if not may_use_reserved:
                fits[reserved] = False
            if not fits.any():
                continue
            machine = int(fits.argmax())
            if machine == reserved and now + estimate(job) > reservation.time:
                spare_cpu -= job.cpu
                spare_mem -= job.mem
            free.take(job, machine)
            started.append((job, machine))
            # Without this a placement that fills the only room elsewhere leaves the bound too
            # high, and the rest of the queue goes through the numpy mask for nothing.
            elsewhere_cpu, elsewhere_mem = _most_room_elsewhere(free, reserved)
        return started


def _most_room_elsewhere(free: FreeCapacity, machine: int) -> tuple[float, float]:
    """Largest free CPU and largest free memory on any other machine (-inf if there is none)."""
    cpu, mem = np.delete(free.cpu, machine), np.delete(free.mem, machine)
    if not len(cpu):
        return -math.inf, -math.inf
    return float(cpu.max()), float(mem.max())


def _first_fit_until_blocked(
    queue: Iterator[Job], free: FreeCapacity
) -> tuple[list[tuple[Job, int]], Job | None]:
    """Start jobs in order on the first machine with room; return them and the job that blocked."""
    started: list[tuple[Job, int]] = []
    for job in queue:
        if not free.may_fit(job):
            return started, job
        fits = free.fit_mask(job)
        if not fits.any():
            return started, job
        machine = int(fits.argmax())
        free.take(job, machine)
        started.append((job, machine))
    return started, None
