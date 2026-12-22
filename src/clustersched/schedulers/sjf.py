"""Shortest job first with best-fit placement."""

from collections.abc import Collection

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.best_fit import place_best_fit
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job


class SjfOracle(Scheduler):
    """Shortest true duration first, placed with best-fit.

    "Oracle" because it reads each job's real duration, which no deployed scheduler knows at
    submit time. It shows how much ordering alone is worth; Phase 5 replaces the true durations
    with predictions. Long jobs can starve while short ones keep arriving.
    """

    name = "SJF (oracle)"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        # sorted is stable and pending is in arrival order, so equal durations keep arrival order.
        return place_best_fit(sorted(pending, key=lambda job: job.duration), cluster)
