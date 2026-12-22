from sim_helpers import job

from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate


def test_head_of_line_job_blocks_a_smaller_job_that_would_fit() -> None:
    # A holds 3 of 4 cores until t=10. B needs 2 and must wait; C needs 1 and would fit at t=2,
    # but strict FIFO does not start it ahead of B.
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0), job(2, 2.0, 5.0, cpu=1.0)]
    cluster = Cluster(1, 4.0, 1.0)
    records = simulate(jobs, cluster, FifoFirstFit()).records.set_index("job_id")
    assert records.loc[1, "start"] == 10.0
    assert records.loc[2, "start"] == 10.0


def test_each_job_goes_to_the_lowest_numbered_machine_with_room() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 0.0, 10.0, cpu=3.0), job(2, 0.0, 10.0, cpu=1.0)]
    records = simulate(jobs, Cluster(2, 4.0, 1.0), FifoFirstFit()).records
    assert records["machine"].tolist() == [0, 1, 0]


def test_jobs_start_in_arrival_order_when_resources_free_up() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=4.0), job(1, 1.0, 5.0, cpu=4.0), job(2, 2.0, 5.0, cpu=4.0)]
    records = simulate(jobs, Cluster(1, 4.0, 1.0), FifoFirstFit()).records
    assert records["start"].tolist() == [0.0, 10.0, 15.0]
