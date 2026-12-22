from sim_helpers import job

from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate


def machine_of_last_job(scheduler: BestFit | FifoFirstFit) -> int:
    # X leaves machine 0 with 2 cores free; Y does not fit there and leaves machine 1 with 1.
    jobs = [
        job(0, 0.0, 100.0, cpu=2.0),
        job(1, 0.0, 100.0, cpu=3.0),
        job(2, 1.0, 10.0, cpu=1.0),
    ]
    records = simulate(jobs, Cluster(2, 4.0, 1.0), scheduler).records.set_index("job_id")
    return int(records.loc[2, "machine"])


def test_job_goes_where_it_leaves_least_room_unlike_first_fit() -> None:
    assert machine_of_last_job(BestFit()) == 1
    assert machine_of_last_job(FifoFirstFit()) == 0


def test_memory_counts_as_much_as_cpu() -> None:
    # Machine 0 ends up with 3 cores and 0.15 memory free, machine 1 with 0.5 cores and 0.9.
    # On CPU alone machine 1 is tighter, but the job's leftover sum is smaller on machine 0.
    jobs = [
        job(0, 0.0, 100.0, cpu=1.0, mem=0.85),
        job(1, 0.0, 100.0, cpu=3.5, mem=0.1),
        job(2, 1.0, 10.0, cpu=0.5, mem=0.1),
    ]
    records = simulate(jobs, Cluster(2, 4.0, 1.0), BestFit()).records.set_index("job_id")
    assert records.loc[1, "machine"] == 1
    assert records.loc[2, "machine"] == 0


def test_small_job_overtakes_a_job_that_does_not_fit() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0), job(2, 2.0, 5.0, cpu=1.0)]
    records = simulate(jobs, Cluster(1, 4.0, 1.0), BestFit()).records.set_index("job_id")
    assert records.loc[2, "start"] == 2.0
    assert records.loc[1, "start"] == 10.0
