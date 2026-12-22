"""Best-fit: arrival order, skip jobs that do not fit, pack each job where it leaves least room."""

from collections.abc import Collection

import numpy as np

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.capacity import FreeCapacity
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job


class BestFit(Scheduler):
    """Places every job that fits, in arrival order, on the machine with the least room left.

    Room left is free CPU plus free memory after placement, each as a fraction of one machine, so
    the two resources count equally. Packing tightly keeps other machines empty enough for large
    jobs. Skipping a job that fits nowhere removes FIFO's head-of-line blocking, at the price of
    letting a large job wait while smaller ones keep overtaking it.
    """

    name = "best-fit"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        free = FreeCapacity(cluster)
        placements = []
        for job in pending:
            if not free.may_fit(job):
                continue
            fits = free.fit_mask(job)
            if not fits.any():
                continue
            room_left = (free.cpu - job.cpu) / free.machine_cpu + (
                free.mem - job.mem
            ) / free.machine_mem
            machine = int(np.where(fits, room_left, np.inf).argmin())
            free.take(job, machine)
            placements.append((job.job_id, machine))
        return placements
