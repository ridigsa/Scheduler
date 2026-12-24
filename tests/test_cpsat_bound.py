import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clustersched.opt.cpsat_bound import CPU_SCALE, MEM_SCALE, BoundResult, solve_bound
from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.easy_backfilling import EasyBackfilling
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.schedulers.sjf import ShortestJobFirst
from clustersched.schedulers.tetris import Tetris
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate
from clustersched.sim.job import Job


def solve(
    jobs: list[Job], n_machines: int = 1, break_symmetry: bool = True, mem: float = 1.0
) -> BoundResult:
    # One worker keeps the search, and so every test, deterministic.
    return solve_bound(
        jobs, n_machines, 1.0, mem, time_limit=20, workers=1, break_symmetry=break_symmetry
    )


def total_jct(records: pd.DataFrame) -> float:
    return float((records["end"] - records["arrival"]).sum())


def assert_valid_schedule(jobs: list[Job], result: BoundResult, n_machines: int) -> None:
    start, machine = result.start, result.machine
    arrival = np.array([job.arrival for job in jobs])
    duration = np.array([job.duration for job in jobs])
    assert (start >= arrival).all()
    assert ((machine >= 0) & (machine < n_machines)).all()
    cpu = np.rint(np.array([job.cpu for job in jobs]) * CPU_SCALE)
    mem = np.rint(np.array([job.mem for job in jobs]) * MEM_SCALE)
    # Usage on a machine only rises when a job starts, so checking at every start is enough.
    for j in range(len(jobs)):
        running = (machine == machine[j]) & (start <= start[j]) & (start + duration > start[j])
        assert cpu[running].sum() <= CPU_SCALE
        assert mem[running].sum() <= MEM_SCALE
    assert (start + duration - arrival).sum() == result.best


def test_shortest_first_is_optimal_when_each_job_fills_the_machine() -> None:
    jobs = [Job(0, 0.0, 3.0, 1.0, 0.1), Job(1, 0.0, 1.0, 1.0, 0.1), Job(2, 0.0, 2.0, 1.0, 0.1)]
    result = solve(jobs)
    assert result.status == "OPTIMAL"
    assert result.bound == result.best == 1 + 3 + 6
    np.testing.assert_array_equal(result.start, [3.0, 0.0, 1.0])


def test_the_bound_can_wait_for_a_job_that_has_not_arrived() -> None:
    # Starting the long job at once gives 10 + 10; leaving the machine idle for one second so the
    # short job goes first gives 1 + 12. No scheduler in the simulator idles a machine like that.
    jobs = [Job(0, 0.0, 10.0, 1.0, 0.1), Job(1, 1.0, 1.0, 1.0, 0.1)]
    result = solve(jobs)
    assert result.status == "OPTIMAL"
    assert result.best == 13
    assert total_jct(simulate(jobs, Cluster(1, 1.0, 1.0), FifoFirstFit()).records) == 20


def test_memory_limits_sharing_a_machine() -> None:
    jobs = [Job(0, 0.0, 5.0, 0.1, 0.6), Job(1, 0.0, 5.0, 0.1, 0.6)]
    assert solve(jobs, n_machines=1).best == 5 + 10
    assert solve(jobs, n_machines=2).best == 5 + 5


def test_capacity_that_is_not_a_whole_unit_is_rounded_down() -> None:
    # 0.83335 of memory holds 8333 units, so two jobs of 4167 units cannot run together.
    jobs = [Job(0, 0.0, 5.0, 0.1, 0.4167), Job(1, 0.0, 5.0, 0.1, 0.4167)]
    assert solve(jobs, mem=0.83335).best == 5 + 10


@pytest.mark.parametrize(
    "bad_job",
    [
        Job(0, 0.5, 1.0, 0.5, 0.1),
        Job(0, 0.0, 1.5, 0.5, 0.1),
        Job(0, 0.0, 1.0, 0.005, 0.1),
        Job(0, 0.0, 1.0, 0.5, 0.00005),
    ],
    ids=["arrival", "duration", "cpu", "mem"],
)
def test_values_that_are_not_whole_units_are_refused(bad_job: Job) -> None:
    with pytest.raises(ValueError, match="whole multiple"):
        solve([bad_job])


def test_a_job_larger_than_a_machine_is_refused() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        solve([Job(7, 0.0, 1.0, 1.5, 0.1)])


@st.composite
def instances(draw: st.DrawFn) -> tuple[list[Job], int]:
    n_jobs = draw(st.integers(min_value=1, max_value=7))
    jobs = [
        Job(
            job_id=job_id,
            arrival=float(draw(st.integers(min_value=0, max_value=10))),
            duration=float(draw(st.integers(min_value=1, max_value=10))),
            cpu=draw(st.integers(min_value=1, max_value=CPU_SCALE)) / CPU_SCALE,
            mem=draw(st.integers(min_value=1, max_value=MEM_SCALE)) / MEM_SCALE,
        )
        for job_id in range(n_jobs)
    ]
    return jobs, draw(st.integers(min_value=1, max_value=3))


@settings(max_examples=60, deadline=None)
@given(instance=instances())
def test_bound_is_never_above_a_simulated_schedule(instance: tuple[list[Job], int]) -> None:
    jobs, n_machines = instance
    result = solve(jobs, n_machines)
    assert result.status == "OPTIMAL"
    assert result.bound == result.best
    assert_valid_schedule(jobs, result, n_machines)
    for scheduler in [
        FifoFirstFit(),
        BestFit(),
        ShortestJobFirst(),
        EasyBackfilling(),
        Tetris(),
    ]:
        records = simulate(jobs, Cluster(n_machines, 1.0, 1.0), scheduler).records
        assert result.bound <= total_jct(records)


@settings(max_examples=40, deadline=None)
@given(instance=instances())
def test_breaking_machine_symmetry_keeps_the_optimum(instance: tuple[list[Job], int]) -> None:
    jobs, n_machines = instance
    broken = solve(jobs, n_machines, break_symmetry=True)
    full = solve(jobs, n_machines, break_symmetry=False)
    assert broken.status == full.status == "OPTIMAL"
    assert broken.best == full.best
