"""Shortest job first with best-fit placement."""

from collections.abc import Collection

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.best_fit import place_best_fit
from clustersched.schedulers.estimator import ORACLE, Estimator
from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job


class ShortestJobFirst(Scheduler):
    """Shortest estimated duration first, placed with best-fit.

    With the oracle estimator it reads each job's real duration, which no deployed scheduler
    knows at submit time; that shows how much ordering alone is worth. Long jobs can starve
    while short ones keep arriving.
    """

    def __init__(self, estimator: Estimator = ORACLE) -> None:
        self.estimator = estimator
        self.name = f"SJF ({estimator.name})"

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        # The sort is stable and pending is in arrival order, so equal estimates keep arrival order.
        return place_best_fit(pending, cluster, key=self.estimator.estimate)
