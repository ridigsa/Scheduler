"""A scheduler's working copy of free capacity while it plans one call's placements."""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.job import Job


class FreeCapacity:
    """Free CPU and memory per machine, reduced as placements are planned.

    The engine applies a call's placements one after another, so a scheduler has to account for
    its own earlier choices; this copy does that without touching the real cluster.
    """

    def __init__(self, cluster: Cluster) -> None:
        self.machine_cpu = cluster.machine_cpu
        self.machine_mem = cluster.machine_mem
        self.cpu = cluster.free_cpu.copy()
        self.mem = cluster.free_mem.copy()
        self._most_cpu = float(self.cpu.max())
        self._most_mem = float(self.mem.max())

    def may_fit(self, job: Job) -> bool:
        """Scalar pre-check, far cheaper than fit_mask. False means the job fits nowhere."""
        return job.cpu <= self._most_cpu + EPS and job.mem <= self._most_mem + EPS

    def could_fit(self, jobs: Iterable[Job]) -> list[Job]:
        """The jobs that pass may_fit now, in their given order.

        Placements only shrink free capacity, so a job dropped here would fit nowhere later in
        the same call either, and filtering first changes no placement.
        """
        most_cpu = self._most_cpu + EPS
        most_mem = self._most_mem + EPS
        return [job for job in jobs if job.cpu <= most_cpu and job.mem <= most_mem]

    def fits(self, job: Job, machine: int) -> bool:
        return bool(job.cpu <= self.cpu[machine] + EPS and job.mem <= self.mem[machine] + EPS)

    def fit_mask(self, job: Job) -> npt.NDArray[np.bool_]:
        return (job.cpu <= self.cpu + EPS) & (job.mem <= self.mem + EPS)

    def take(self, job: Job, machine: int) -> None:
        self.cpu[machine] -= job.cpu
        self.mem[machine] -= job.mem
        self._most_cpu = float(self.cpu.max())
        self._most_mem = float(self.mem.max())
