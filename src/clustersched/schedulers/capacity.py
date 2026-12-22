"""A scheduler's working copy of free capacity while it plans one call's placements."""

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
        """Scalar pre-check. False means the job fits nowhere; True still needs fit_mask.

        With a long queue most jobs fit nowhere, and skipping the numpy mask for them is what
        keeps a full-queue scan affordable.
        """
        return job.cpu <= self._most_cpu + EPS and job.mem <= self._most_mem + EPS

    def fit_mask(self, job: Job) -> npt.NDArray[np.bool_]:
        return (job.cpu <= self.cpu + EPS) & (job.mem <= self.mem + EPS)

    def take(self, job: Job, machine: int) -> None:
        self.cpu[machine] -= job.cpu
        self.mem[machine] -= job.mem
        self._most_cpu = float(self.cpu.max())
        self._most_mem = float(self.mem.max())
