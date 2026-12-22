"""Identical machines with free CPU and memory tracked in numpy arrays."""

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from clustersched.sim.job import Job

# Free capacity is updated with float additions and subtractions, which drift by a few ulps;
# without a tolerance a job that exactly fills a machine could be refused.
EPS = 1e-9


class Running(NamedTuple):
    job: Job
    start: float


class Cluster:
    """Machines with equal capacity. Schedulers read this; only the engine changes it."""

    def __init__(self, n_machines: int, machine_cpu: float, machine_mem: float) -> None:
        if n_machines < 1:
            raise ValueError("a cluster needs at least one machine")
        self.n_machines = n_machines
        self.machine_cpu = float(machine_cpu)
        self.machine_mem = float(machine_mem)
        # Explicit float64: np.full(n, 96) makes an integer array, and subtracting 0.5 cores
        # from an element of it silently truncates, leaking capacity.
        self.free_cpu = np.full(n_machines, self.machine_cpu, dtype=np.float64)
        self.free_mem = np.full(n_machines, self.machine_mem, dtype=np.float64)
        self.running: list[dict[int, Running]] = [{} for _ in range(n_machines)]

    def fits(self, job: Job, machine: int) -> bool:
        return bool(
            job.cpu <= self.free_cpu[machine] + EPS and job.mem <= self.free_mem[machine] + EPS
        )

    def fit_mask(self, job: Job) -> npt.NDArray[np.bool_]:
        """Boolean array over machines: True where the job fits now."""
        return (job.cpu <= self.free_cpu + EPS) & (job.mem <= self.free_mem + EPS)

    def fits_empty_machine(self, job: Job) -> bool:
        return job.cpu <= self.machine_cpu + EPS and job.mem <= self.machine_mem + EPS

    def place(self, job: Job, machine: int, now: float) -> None:
        self.free_cpu[machine] -= job.cpu
        self.free_mem[machine] -= job.mem
        self.running[machine][job.job_id] = Running(job, now)

    def release(self, job: Job, machine: int) -> None:
        del self.running[machine][job.job_id]
        if self.running[machine]:
            self.free_cpu[machine] += job.cpu
            self.free_mem[machine] += job.mem
        else:
            # Resetting an empty machine exactly stops rounding drift from building up.
            self.free_cpu[machine] = self.machine_cpu
            self.free_mem[machine] = self.machine_mem
