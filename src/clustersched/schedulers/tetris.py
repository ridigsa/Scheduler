"""Tetris-style packing: place the (job, machine) pair whose demand best matches the free room."""

from collections.abc import Collection

import numpy as np

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.capacity import FreeCapacity
from clustersched.schedulers.estimator import ORACLE, Estimator
from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.job import Job


class Tetris(Scheduler):
    """Greedy multi-resource packing with a pull toward short jobs, after Grandl et al. (2014).

    A (job, machine) pair scores the dot product of the job's demand and the machine's free room,
    both as fractions of one machine, plus srt_weight times how short the job is. The best pair is
    placed and the rest rescored until nothing fits. The dot product favours big jobs and machines
    with room in the resources the job uses most; srt_weight 0 is packing alone.
    """

    def __init__(self, srt_weight: float = 1.0, estimator: Estimator = ORACLE) -> None:
        if srt_weight < 0:
            raise ValueError("srt_weight must be non-negative")
        self.srt_weight = srt_weight
        self.estimator = estimator
        self.name = f"Tetris ({estimator.name})"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        free = FreeCapacity(cluster)
        jobs = free.could_fit(pending)
        if not jobs:
            return []
        cpu = np.array([job.cpu for job in jobs])
        mem = np.array([job.mem for job in jobs])
        duration = np.array([self.estimator.estimate(job) for job in jobs])
        # 1 for the shortest job in this call, 0.1 for one ten times longer.
        shortness = duration.min() / duration
        rows = np.arange(len(jobs))
        weight: float | None = None
        placements = []
        while len(rows):
            fits = (cpu[rows, None] <= free.cpu + EPS) & (mem[rows, None] <= free.mem + EPS)
            # Room only shrinks during the call, so a job that fits nowhere now never will.
            fits_somewhere = fits.any(axis=1)
            rows, fits = rows[fits_somewhere], fits[fits_somewhere]
            if not len(rows):
                break
            alignment = (cpu[rows, None] / free.machine_cpu) * (free.cpu / free.machine_cpu) + (
                mem[rows, None] / free.machine_mem
            ) * (free.mem / free.machine_mem)
            if weight is None:
                # A small job's dot product is a few hundredths while shortness reaches 1, so
                # srt_weight is scaled to make 1 mean both terms have the same average size.
                weight = self.srt_weight * float(alignment[fits].mean() / shortness[rows].mean())
            score = np.where(fits, alignment + weight * shortness[rows, None], -np.inf)
            # Flat argmax takes the first best pair: the earliest arrival, then the lowest machine.
            row, machine = divmod(int(score.argmax()), len(free.cpu))
            job = jobs[rows[row]]
            free.take(job, machine)
            placements.append((job.job_id, machine))
            rows = np.delete(rows, row)
        return placements
