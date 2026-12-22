"""Duration estimates that schedulers use in place of the real duration."""

from collections.abc import Callable
from dataclasses import dataclass

from clustersched.sim.job import Job


@dataclass(frozen=True)
class Estimator:
    """A named way to guess how long a job will run before it starts."""

    name: str
    estimate: Callable[[Job], float]


def _true_duration(job: Job) -> float:
    return job.duration


ORACLE = Estimator("oracle", _true_duration)
"""The real duration, which only the simulator knows."""
