from sim_helpers import job

from clustersched.schedulers.estimator import Estimator
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.schedulers.sjf import ShortestJobFirst
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate


def starts(scheduler: ShortestJobFirst | FifoFirstFit) -> dict[int, float]:
    # A fills the machine until t=10. B (long) arrives before C (short); both need the machine.
    jobs = [job(0, 0.0, 10.0, cpu=4.0), job(1, 1.0, 50.0, cpu=4.0), job(2, 2.0, 5.0, cpu=4.0)]
    records = simulate(jobs, Cluster(1, 4.0, 1.0), scheduler).records
    return dict(zip(records["job_id"], records["start"], strict=True))


def test_shorter_job_starts_first_unlike_fifo() -> None:
    assert starts(ShortestJobFirst()) == {0: 0.0, 1: 15.0, 2: 10.0}
    assert starts(FifoFirstFit()) == {0: 0.0, 1: 10.0, 2: 60.0}


def test_order_follows_the_estimates_not_the_true_durations() -> None:
    # The estimates call B short and C long, the reverse of the truth, so B goes first.
    guesses = {0: 10.0, 1: 2.0, 2: 90.0}
    scheduler = ShortestJobFirst(Estimator("guess", lambda j: guesses[j.job_id]))
    assert starts(scheduler) == {0: 0.0, 1: 10.0, 2: 60.0}
    assert scheduler.name == "SJF (guess)"


def test_equal_durations_keep_arrival_order() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=4.0), job(1, 2.0, 5.0, cpu=4.0), job(2, 1.0, 5.0, cpu=4.0)]
    records = simulate(jobs, Cluster(1, 4.0, 1.0), ShortestJobFirst()).records.set_index("job_id")
    assert records.loc[2, "start"] == 10.0
    assert records.loc[1, "start"] == 15.0


def test_a_short_job_that_does_not_fit_lets_a_longer_one_start() -> None:
    # A holds 2 of 4 cores. B is shorter but needs 3, so C (1 core, long) starts now.
    jobs = [job(0, 0.0, 100.0, cpu=2.0), job(1, 1.0, 1.0, cpu=3.0), job(2, 1.0, 100.0, cpu=1.0)]
    records = simulate(jobs, Cluster(1, 4.0, 1.0), ShortestJobFirst()).records.set_index("job_id")
    assert records.loc[2, "start"] == 1.0
    assert records.loc[1, "start"] == 100.0


def test_default_name_says_oracle() -> None:
    assert ShortestJobFirst().name == "SJF (oracle)"
