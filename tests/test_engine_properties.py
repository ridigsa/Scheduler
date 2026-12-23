from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sim_helpers import RandomValid

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.capacity import FreeCapacity
from clustersched.schedulers.easy_backfilling import EasyBackfilling
from clustersched.schedulers.estimator import Estimator
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.schedulers.sjf import ShortestJobFirst
from clustersched.schedulers.tetris import Tetris
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate
from clustersched.sim.job import Job, jobs_from_frame
from clustersched.trace import slicing, synthetic

MACHINE_CPU = 4.0
MACHINE_MEM = 1.0
TOLERANCE = 1e-6

# Every scheduler, given a seed for the ones that use randomness, must keep the invariants.
SCHEDULERS: dict[str, Callable[[int], Scheduler]] = {
    "random valid": RandomValid,
    "FIFO first-fit": lambda seed: FifoFirstFit(),
    "best-fit": lambda seed: BestFit(),
    "SJF (oracle)": lambda seed: ShortestJobFirst(),
    # Estimates that order jobs longest first, the worst a predictor could do.
    "SJF (reversed estimates)": lambda seed: ShortestJobFirst(
        Estimator("reversed", lambda job: -job.duration)
    ),
    "EASY backfilling (oracle)": lambda seed: EasyBackfilling(),
    # Every estimate 1 s: running jobs outlive their estimates, which the oracle never does.
    "EASY backfilling (wrong estimates)": lambda seed: EasyBackfilling(
        Estimator("always 1 s", lambda job: 1.0)
    ),
    "Tetris (oracle)": lambda seed: Tetris(),
}


@st.composite
def workloads(draw: st.DrawFn) -> list[Job]:
    n_jobs = draw(st.integers(min_value=1, max_value=40))
    return [
        Job(
            job_id=job_id,
            arrival=float(draw(st.integers(min_value=0, max_value=50))),
            duration=draw(st.floats(min_value=0.5, max_value=30.0)),
            cpu=draw(st.floats(min_value=0.05, max_value=MACHINE_CPU)),
            mem=draw(st.floats(min_value=0.01, max_value=MACHINE_MEM)),
        )
        for job_id in range(n_jobs)
    ]


def assert_capacity_never_exceeded(records: pd.DataFrame) -> None:
    # Usage on a machine only rises when a job starts, so checking at every start is enough.
    for _, on_machine in records.groupby("machine"):
        for t in on_machine["start"]:
            running = on_machine[(on_machine["start"] <= t) & (on_machine["end"] > t)]
            assert running["cpu"].sum() <= MACHINE_CPU + TOLERANCE
            assert running["mem"].sum() <= MACHINE_MEM + TOLERANCE


@pytest.mark.parametrize("make_scheduler", SCHEDULERS.values(), ids=SCHEDULERS.keys())
@settings(max_examples=200, deadline=None)
@given(
    jobs=workloads(),
    n_machines=st.integers(min_value=1, max_value=4),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_scheduler_keeps_every_invariant(
    make_scheduler: Callable[[int], Scheduler], jobs: list[Job], n_machines: int, seed: int
) -> None:
    cluster = Cluster(n_machines, MACHINE_CPU, MACHINE_MEM)
    records = simulate(jobs, cluster, make_scheduler(seed)).records

    assert sorted(records["job_id"]) == [job.job_id for job in jobs]
    assert records["machine"].between(0, n_machines - 1).all()
    assert (records["start"] >= records["arrival"]).all()
    assert (records["end"] == records["start"] + records["duration"]).all()
    work_done = ((records["end"] - records["start"]) * records["cpu"]).sum()
    work_asked = sum(job.duration * job.cpu for job in jobs)
    assert work_done == pytest.approx(work_asked)
    assert_capacity_never_exceeded(records)


class UnfilteredBestFit(Scheduler):
    """Best-fit without the up-front filter: every job gets the full fit check at its turn."""

    name = "unfiltered best-fit"

    def __init__(self, key: Callable[[Job], float] | None = None) -> None:
        self.key = key

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        order = list(pending) if self.key is None else sorted(pending, key=self.key)
        free = FreeCapacity(cluster)
        placements = []
        for job in order:
            fits = free.fit_mask(job)
            if fits.any():
                room_left = (free.cpu - job.cpu) / free.machine_cpu + (
                    free.mem - job.mem
                ) / free.machine_mem
                machine = int(np.where(fits, room_left, np.inf).argmin())
                free.take(job, machine)
                placements.append((job.job_id, machine))
        return placements


WITH_AND_WITHOUT_FILTER: dict[str, tuple[Callable[[], Scheduler], Callable[[], Scheduler]]] = {
    "best-fit": (BestFit, UnfilteredBestFit),
    "SJF (oracle)": (ShortestJobFirst, lambda: UnfilteredBestFit(key=lambda job: job.duration)),
}


@pytest.mark.parametrize(
    "pair", WITH_AND_WITHOUT_FILTER.values(), ids=WITH_AND_WITHOUT_FILTER.keys()
)
@settings(max_examples=200, deadline=None)
@given(jobs=workloads(), n_machines=st.integers(min_value=1, max_value=4))
def test_up_front_filter_changes_no_placement(
    pair: tuple[Callable[[], Scheduler], Callable[[], Scheduler]],
    jobs: list[Job],
    n_machines: int,
) -> None:
    def run(scheduler: Scheduler) -> pd.DataFrame:
        return simulate(jobs, Cluster(n_machines, MACHINE_CPU, MACHINE_MEM), scheduler).records

    make_filtered, make_unfiltered = pair
    pd.testing.assert_frame_equal(run(make_filtered()), run(make_unfiltered()))


def test_two_runs_give_identical_records() -> None:
    params = synthetic.load_params(Path(__file__).parents[1] / "configs" / "synthetic.yaml")
    tasks = synthetic.generate(params, 500, seed=5)
    frame = slicing.scale_load(
        slicing.expand(tasks, max_instances=10), 4, 0.8, machine_cpu=96, machine_mem=1.0
    )
    jobs = jobs_from_frame(frame)

    def run() -> str:
        return simulate(jobs, Cluster(4, 96, 1.0), RandomValid(seed=1)).records.to_csv()

    assert run() == run()
