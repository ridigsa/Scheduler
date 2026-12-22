"""The interface every scheduler implements."""

from abc import ABC, abstractmethod

from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job

Placement = tuple[int, int]
"""(job_id, machine)"""


class Scheduler(ABC):
    """Decides which pending jobs start now, and where."""

    name: str

    @abstractmethod
    def schedule(self, now: float, pending: list[Job], cluster: Cluster) -> list[Placement]:
        """Return placements to start at time now; an empty list means wait.

        pending is in arrival order. The engine applies placements in list order, so each one
        must fit given the placements before it. The cluster must not be modified.
        """

    # Not abstract on purpose: most schedulers keep no state between calls.
    def reset(self) -> None:  # noqa: B027
        """Clear any state kept between calls; the engine calls this before each run."""
