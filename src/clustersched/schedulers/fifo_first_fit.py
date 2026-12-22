"""FIFO first-fit: strict arrival order, lowest-numbered machine with room."""

from collections.abc import Collection

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.capacity import FreeCapacity
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job


class FifoFirstFit(Scheduler):
    """Starts jobs in arrival order and stops at the first one that fits nowhere.

    Stopping is the point: a large job at the head of the queue blocks smaller jobs behind it even
    when they would fit (head-of-line blocking), which is the behaviour the other baselines improve
    on. It also keeps each call cheap, since it never scans past the head of a long queue.
    """

    name = "FIFO first-fit"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        free = FreeCapacity(cluster)
        placements = []
        for job in pending:
            if not free.may_fit(job):
                break
            fits = free.fit_mask(job)
            if not fits.any():
                break
            machine = int(fits.argmax())
            free.take(job, machine)
            placements.append((job.job_id, machine))
        return placements
