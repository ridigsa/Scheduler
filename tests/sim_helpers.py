from collections.abc import Callable, Collection, Iterable

import numpy as np
import numpy.typing as npt

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.job import Job


def job(job_id: int, arrival: float, duration: float, cpu: float, mem: float = 0.1) -> Job:
    return Job(job_id, arrival, duration, cpu, mem)


def place_greedily(
    order: Iterable[Job], cluster: Cluster, choose: Callable[[npt.NDArray[np.intp]], int]
) -> list[Placement]:
    free_cpu, free_mem = cluster.free_cpu.copy(), cluster.free_mem.copy()
    most_cpu, most_mem = free_cpu.max(), free_mem.max()
    placements = []
    for pending_job in order:
        # Cheap scalar test first: with a long queue most jobs fit nowhere, and the numpy mask
        # per job would dominate the run time.
        if pending_job.cpu > most_cpu + EPS or pending_job.mem > most_mem + EPS:
            continue
        fits = np.flatnonzero(
            (pending_job.cpu <= free_cpu + EPS) & (pending_job.mem <= free_mem + EPS)
        )
        if len(fits):
            machine = choose(fits)
            free_cpu[machine] -= pending_job.cpu
            free_mem[machine] -= pending_job.mem
            most_cpu, most_mem = free_cpu.max(), free_mem.max()
            placements.append((pending_job.job_id, machine))
    return placements


class GreedyFirstFit(Scheduler):
    """Places pending jobs in order on the first machine with room; skips jobs that do not fit."""

    name = "greedy"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        return place_greedily(pending, cluster, lambda fits: int(fits[0]))


class RandomValid(Scheduler):
    """Valid but arbitrary: random job order, random machine among those with room."""

    name = "random"

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        queue = list(pending)
        order = [queue[i] for i in self.rng.permutation(len(queue))]
        return place_greedily(order, cluster, lambda fits: int(self.rng.choice(fits)))
