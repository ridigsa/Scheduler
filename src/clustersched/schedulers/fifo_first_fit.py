"""FIFO first-fit: strict arrival order, lowest-numbered machine with room."""

from collections.abc import Collection

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.job import Job


class FifoFirstFit(Scheduler):
    """Starts jobs in arrival order and stops at the first one that fits nowhere.

    Stopping is the point: a large job at the head of the queue blocks smaller jobs behind it even
    when they would fit (head-of-line blocking), which is the behaviour the other baselines improve
    on. It also keeps each call cheap, since it never scans past the head of a long queue.
    """

    name = "FIFO first-fit"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        free_cpu, free_mem = cluster.free_cpu.copy(), cluster.free_mem.copy()
        placements = []
        for job in pending:
            fits = (job.cpu <= free_cpu + EPS) & (job.mem <= free_mem + EPS)
            if not fits.any():
                break
            machine = int(fits.argmax())
            free_cpu[machine] -= job.cpu
            free_mem[machine] -= job.mem
            placements.append((job.job_id, machine))
        return placements
