"""The unit the simulator schedules: one task instance with fixed demands."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True, slots=True)
class Job:
    """A job needs cpu cores and a mem fraction of one machine for duration seconds."""

    job_id: int
    arrival: float
    duration: float
    cpu: float
    mem: float


def jobs_from_frame(frame: pd.DataFrame) -> list[Job]:
    """Convert a table with job_id, arrival, duration, cpu and mem columns into Jobs."""
    return [
        Job(int(job_id), float(arrival), float(duration), float(cpu), float(mem))
        for job_id, arrival, duration, cpu, mem in zip(
            frame["job_id"],
            frame["arrival"],
            frame["duration"],
            frame["cpu"],
            frame["mem"],
            strict=True,
        )
    ]
