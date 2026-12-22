import pandas as pd
from sim_helpers import job

from clustersched.schedulers.base import Scheduler
from clustersched.schedulers.best_fit import BestFit
from clustersched.schedulers.easy_backfilling import EasyBackfilling
from clustersched.schedulers.estimator import Estimator
from clustersched.schedulers.fifo_first_fit import FifoFirstFit
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import simulate
from clustersched.sim.job import Job

# In every scenario job 0 holds 3 of machine 0's 4 cores until t=10, and job 1 (the head) arrives
# at t=1 and cannot start until then. Job 2 arrives at t=2 and could start at once.


def run(jobs: list[Job], scheduler: Scheduler, n_machines: int = 1) -> pd.DataFrame:
    return simulate(jobs, Cluster(n_machines, 4.0, 1.0), scheduler).records.set_index("job_id")


def test_short_job_fills_the_gap_before_the_reservation() -> None:
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0), job(2, 2.0, 5.0, cpu=1.0)]
    easy = run(jobs, EasyBackfilling())
    assert easy.loc[2, "start"] == 2.0
    assert easy.loc[1, "start"] == 10.0
    # FIFO keeps job 2 behind the blocked head.
    assert run(jobs, FifoFirstFit()).loc[2, "start"] == 10.0


def test_long_job_that_would_delay_the_head_waits() -> None:
    # The head needs the whole machine at t=10, and job 2 would still be running then.
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=4.0), job(2, 2.0, 20.0, cpu=1.0)]
    easy = run(jobs, EasyBackfilling())
    assert easy.loc[1, "start"] == 10.0
    assert easy.loc[2, "start"] == 15.0
    # Best-fit has no reservation: job 2 overtakes and the head waits until t=22.
    best_fit = run(jobs, BestFit())
    assert best_fit.loc[2, "start"] == 2.0
    assert best_fit.loc[1, "start"] == 22.0


def test_long_job_starts_if_it_fits_in_the_room_the_head_leaves() -> None:
    # At t=10 the head takes 2 of 4 cores, so a 1-core job can run through the reservation.
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=2.0), job(2, 2.0, 50.0, cpu=1.0)]
    easy = run(jobs, EasyBackfilling())
    assert easy.loc[2, "start"] == 2.0
    assert easy.loc[1, "start"] == 10.0


def test_spare_room_is_used_up_by_the_jobs_that_take_it() -> None:
    # The head takes 3 cores at t=10, leaving 1 spare: room for job 2 but not for job 3 as well.
    jobs = [
        job(0, 0.0, 10.0, cpu=2.0),
        job(1, 1.0, 5.0, cpu=3.0),
        job(2, 2.0, 50.0, cpu=1.0),
        job(3, 2.0, 50.0, cpu=1.0),
    ]
    easy = run(jobs, EasyBackfilling())
    assert easy.loc[2, "start"] == 2.0
    assert easy.loc[1, "start"] == 10.0
    assert easy.loc[3, "start"] == 15.0


def test_long_job_runs_on_a_machine_without_the_reservation() -> None:
    # Job 3 holds machine 1 until t=20, so the head's reservation is machine 0 at t=10.
    jobs = [
        job(0, 0.0, 10.0, cpu=3.0),
        job(3, 0.0, 20.0, cpu=3.5),
        job(1, 1.0, 5.0, cpu=4.0),
        job(2, 2.0, 50.0, cpu=0.5),
    ]
    easy = run(jobs, EasyBackfilling(), n_machines=2)
    assert easy.loc[2, ["start", "machine"]].tolist() == [2.0, 1]
    assert easy.loc[1, ["start", "machine"]].tolist() == [10.0, 0]


def test_jobs_started_in_the_same_call_count_toward_the_reservation() -> None:
    # At t=1 job 2 starts on machine 0 and ends at t=4; with it, machine 0 frees fully at t=10,
    # before machine 1 does at t=20. So the reservation is machine 0 and job 4 may use machine 1.
    jobs = [
        job(0, 0.0, 10.0, cpu=2.0),
        job(1, 0.0, 20.0, cpu=3.0),
        job(2, 1.0, 3.0, cpu=2.0),
        job(3, 1.0, 5.0, cpu=4.0),
        job(4, 1.0, 50.0, cpu=1.0),
    ]
    easy = run(jobs, EasyBackfilling(), n_machines=2)
    assert easy.loc[4, ["start", "machine"]].tolist() == [1.0, 1]
    assert easy.loc[3, ["start", "machine"]].tolist() == [10.0, 0]


def test_reservation_holds_only_if_estimates_are_right() -> None:
    # Told job 2 takes 1 s, EASY backfills it; it really runs 20 s and the head waits for it.
    jobs = [job(0, 0.0, 10.0, cpu=3.0), job(1, 1.0, 5.0, cpu=4.0), job(2, 2.0, 20.0, cpu=1.0)]
    underestimate_job_2 = Estimator(
        "job 2 underestimated", lambda j: 1.0 if j.job_id == 2 else j.duration
    )
    easy = run(jobs, EasyBackfilling(underestimate_job_2))
    assert easy.loc[2, "start"] == 2.0
    assert easy.loc[1, "start"] == 22.0


def test_name_says_which_estimator_it_uses() -> None:
    assert EasyBackfilling().name == "EASY backfilling (oracle)"
