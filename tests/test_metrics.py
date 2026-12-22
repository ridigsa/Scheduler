import numpy as np
import pandas as pd
import pytest
from sim_helpers import GreedyFirstFit, job

from clustersched.sim import metrics
from clustersched.sim.cluster import Cluster
from clustersched.sim.engine import SimResult, simulate


def hand_result() -> SimResult:
    # One 4-core machine. A runs 0-20; B arrives at 0 but waits for A; C arrives at 10.
    records = pd.DataFrame(
        {
            "job_id": [0, 1, 2],
            "arrival": [0.0, 0.0, 10.0],
            "duration": [20.0, 5.0, 100.0],
            "cpu": [2.0, 4.0, 1.0],
            "mem": [0.1, 0.1, 0.1],
            "start": [0.0, 20.0, 10.0],
            "end": [20.0, 25.0, 110.0],
            "machine": [0, 0, 0],
        }
    )
    return SimResult(records, np.array([0.001, 0.002, 0.003, 0.010]))


def test_job_metrics_by_hand() -> None:
    jobs = metrics.add_job_metrics(hand_result().records)
    assert jobs["jct"].tolist() == [20.0, 25.0, 100.0]
    assert jobs["wait"].tolist() == [0.0, 20.0, 0.0]
    # B is shorter than the floor, so its slowdown is 25 / 10, not 25 / 5.
    assert jobs["slowdown"].tolist() == [1.0, 2.5, 1.0]


def test_slowdown_is_never_below_one() -> None:
    records = hand_result().records.assign(duration=[1.0, 1.0, 1.0], end=[1.0, 21.0, 11.0])
    assert (metrics.add_job_metrics(records)["slowdown"] >= 1.0).all()


def test_summary_by_hand() -> None:
    summary = metrics.summarize(hand_result(), n_machines=1, machine_cpu=4.0)
    assert summary.n_jobs == 3
    assert summary.mean_jct == pytest.approx(145 / 3)
    assert summary.p95_jct == pytest.approx(92.5)  # linear interpolation between 25 and 100
    assert summary.mean_wait == pytest.approx(20 / 3)
    assert summary.mean_slowdown == pytest.approx(1.5)
    # Arrivals span 0-10 s; only A runs then, using 2 of 4 cores.
    assert summary.cpu_utilization == pytest.approx(0.5)
    assert summary.jain_fairness == pytest.approx(4.5**2 / (3 * 8.25))
    assert summary.decision_p50_ms == pytest.approx(2.5)
    assert summary.makespan == 110.0


def test_utilization_counts_only_the_part_of_a_job_inside_the_window() -> None:
    records = pd.DataFrame({"start": [50.0, 100.0], "end": [150.0, 101.0], "cpu": [4.0, 4.0]})
    # Job 0 runs 50 of the 100 window seconds on a full machine; job 1 starts at the window end.
    assert metrics.utilization(records, 0.0, 100.0, 1, 4.0) == pytest.approx(0.5)


def test_summary_measures_only_later_arrivals_but_counts_earlier_jobs_in_utilization() -> None:
    # One 4-core machine. Job 0 arrives before measuring starts and runs 0-30 on 2 cores.
    records = pd.DataFrame(
        {
            "job_id": [0, 1, 2],
            "arrival": [0.0, 10.0, 20.0],
            "duration": [30.0, 5.0, 20.0],
            "cpu": [2.0, 1.0, 1.0],
            "mem": [0.1, 0.1, 0.1],
            "start": [0.0, 10.0, 20.0],
            "end": [30.0, 15.0, 40.0],
            "machine": [0, 0, 0],
        }
    )
    summary = metrics.summarize(
        SimResult(records, np.array([0.001])), n_machines=1, machine_cpu=4.0, measure_from=10.0
    )
    assert summary.n_jobs == 2
    assert summary.mean_jct == pytest.approx(12.5)
    # Window 10-20 s: job 0 uses 2 cores throughout, job 1 uses 1 core for 5 s.
    assert summary.cpu_utilization == pytest.approx((2 * 10 + 1 * 5) / (4 * 10))
    assert summary.makespan == 30.0


def test_summary_needs_at_least_one_measured_job() -> None:
    with pytest.raises(ValueError, match="measure_from"):
        metrics.summarize(hand_result(), n_machines=1, machine_cpu=4.0, measure_from=1000.0)


def test_utilization_is_undefined_over_an_empty_window() -> None:
    records = pd.DataFrame({"start": [5.0, 5.0], "end": [6.0, 7.0], "cpu": [1.0, 1.0]})
    assert np.isnan(metrics.utilization(records, 5.0, 5.0, 1, 4.0))


def test_jain_index_extremes() -> None:
    assert metrics.jain_index(pd.Series([3.0, 3.0, 3.0, 3.0])) == pytest.approx(1.0)
    assert metrics.jain_index(pd.Series([1.0, 0.0, 0.0, 0.0])) == pytest.approx(0.25)


def test_summary_of_a_real_run_is_consistent() -> None:
    jobs = [job(i, float(i), 5.0 + i % 7, cpu=1.0 + i % 3) for i in range(60)]
    result = simulate(jobs, Cluster(2, 4.0, 1.0), GreedyFirstFit())
    summary = metrics.summarize(result, n_machines=2, machine_cpu=4.0)
    assert 0 < summary.cpu_utilization <= 1
    assert summary.mean_jct >= summary.mean_wait
    assert summary.p95_slowdown >= summary.mean_slowdown >= 1
    assert 0 < summary.jain_fairness <= 1
    assert set(summary.to_dict()) == set(metrics.Summary.__dataclass_fields__)
