from collections.abc import Collection

import pytest
from sim_helpers import GreedyFirstFit, job

from clustersched.schedulers.base import Placement, Scheduler
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import InvalidPlacement, SimulationError, simulate
from clustersched.sim.job import Job


class Fixed(Scheduler):
    """Returns the same placements on every call."""

    name = "fixed"

    def __init__(self, placements: list[Placement]) -> None:
        self.placements = placements

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        return self.placements


class Counting(GreedyFirstFit):
    def __init__(self) -> None:
        self.calls = 0
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def schedule(self, now: float, pending: Collection[Job], cluster: Cluster) -> list[Placement]:
        self.calls += 1
        return super().schedule(now, pending, cluster)


def one_machine() -> Cluster:
    return Cluster(n_machines=1, machine_cpu=4.0, machine_mem=1.0)


def test_single_job_on_empty_cluster_starts_at_arrival() -> None:
    records = simulate([job(0, 5.0, 10.0, cpu=2.0)], one_machine(), GreedyFirstFit()).records
    assert records.loc[0, ["start", "end", "machine"]].tolist() == [5.0, 15.0, 0]


def test_job_that_does_not_fit_waits_for_a_completion() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0)]
    records = simulate(jobs, one_machine(), GreedyFirstFit()).records.set_index("job_id")
    assert records.loc[1, "start"] == 10.0


def test_memory_also_blocks_a_job() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=1.0, mem=0.7), job(1, 1.0, 5.0, cpu=1.0, mem=0.5)]
    records = simulate(jobs, one_machine(), GreedyFirstFit()).records.set_index("job_id")
    assert records.loc[1, "start"] == 10.0


def test_completion_frees_room_for_an_arrival_at_the_same_time() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=4.0), job(1, 10.0, 5.0, cpu=4.0)]
    records = simulate(jobs, one_machine(), GreedyFirstFit()).records.set_index("job_id")
    assert records.loc[1, "start"] == 10.0


def test_jobs_that_fit_together_share_a_machine() -> None:
    jobs = [job(i, 0.0, 10.0, cpu=1.0) for i in range(4)]
    records = simulate(jobs, one_machine(), GreedyFirstFit()).records
    assert (records["start"] == 0.0).all()


def test_integer_capacity_does_not_truncate_fractional_demands() -> None:
    cluster = Cluster(n_machines=1, machine_cpu=1, machine_mem=1)
    jobs = [job(0, 0.0, 10.0, cpu=0.5), job(1, 0.0, 10.0, cpu=0.5)]
    records = simulate(jobs, cluster, GreedyFirstFit()).records
    assert (records["start"] == 0.0).all()


def test_cluster_is_empty_after_the_run() -> None:
    cluster = Cluster(n_machines=2, machine_cpu=4.0, machine_mem=1.0)
    jobs = [job(i, float(i), 3.0, cpu=1.5, mem=0.3) for i in range(10)]
    simulate(jobs, cluster, GreedyFirstFit())
    assert cluster.free_cpu.tolist() == [4.0, 4.0]
    assert cluster.free_mem.tolist() == [1.0, 1.0]
    assert all(not running for running in cluster.running)


def test_scheduler_is_reset_once_and_timed_on_every_call() -> None:
    scheduler = Counting()
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0)]
    result = simulate(jobs, one_machine(), scheduler)
    assert scheduler.resets == 1
    # Calls at t=0 (job 0), t=1 (job 1 waits) and t=10 (job 1 starts); none at t=15.
    assert scheduler.calls == 3
    assert len(result.decision_seconds) == 3


@pytest.mark.parametrize(
    "placements",
    [
        [(0, 0), (1, 0)],  # second job no longer fits
        [(7, 0)],  # unknown job
        [(0, 0), (0, 0)],  # same job twice
        [(0, 1)],  # machine does not exist
        [(0, -1)],
    ],
)
def test_engine_rejects_invalid_placements(placements: list[Placement]) -> None:
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 0.0, 10.0, cpu=3.0)]
    with pytest.raises(InvalidPlacement):
        simulate(jobs, one_machine(), Fixed(placements))


def test_engine_rejects_placing_a_running_job_again() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=1.0), job(1, 5.0, 10.0, cpu=1.0)]
    with pytest.raises(InvalidPlacement):
        simulate(jobs, one_machine(), Fixed([(0, 0)]))


def test_scheduler_that_never_places_is_reported() -> None:
    with pytest.raises(SimulationError):
        simulate([job(0, 0.0, 10.0, cpu=1.0)], one_machine(), Fixed([]))


@pytest.mark.parametrize(
    "bad_jobs",
    [
        [job(0, 0.0, 10.0, cpu=5.0)],  # larger than a machine
        [job(0, 0.0, 10.0, cpu=1.0, mem=1.5)],
        [job(0, 0.0, 0.0, cpu=1.0)],  # zero duration
        [job(0, 0.0, 10.0, cpu=1.0), job(0, 1.0, 10.0, cpu=1.0)],  # duplicate id
    ],
)
def test_engine_rejects_impossible_jobs(bad_jobs: list[Job]) -> None:
    with pytest.raises(ValueError):
        simulate(bad_jobs, one_machine(), GreedyFirstFit())
