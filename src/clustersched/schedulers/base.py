"""The interface every scheduler implements."""

from abc import ABC, abstractmethod
from collections.abc import Collection

from clustersched.sim.cluster import Cluster
from clustersched.sim.job import Job

Placement = tuple[int, int]
"""(job_id, machine)"""


class Scheduler(ABC):
    """Decides which pending jobs start now, and where."""

    name: str

    @abstractmethod
    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        """Return placements to start at time now; an empty list means wait.

        pending is a read-only view of the queue in arrival order. It is not copied, so a
        scheduler that only looks at the head of a long queue stays cheap; one that needs a list
        or a sorted order builds it, and that cost counts as its decision time. The engine
        applies placements in list order, so each must fit given the ones before it. Neither
        pending nor the cluster may be modified.
        """

    # Not abstract on purpose: most schedulers keep no state between calls.
    def reset(self) -> None:  # noqa: B027
        """Clear any state kept between calls; the engine calls this before each run."""
