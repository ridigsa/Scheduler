from pathlib import Path

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clustersched.trace import slicing, synthetic

CONFIGS = Path(__file__).parents[1] / "configs"
MACHINE_CPU = 96.0
MACHINE_MEM = 1.0


def make_tasks() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task_id": [0, 1, 2, 3],
            "arrival": [100, 86_400, 86_500, 2 * 86_400 + 5],
            "duration": [10, 20, 30, 40],
            "cpu": [1.0, 2.0, 0.5, 4.0],
            "mem": [0.01, 0.02, 0.03, 0.04],
            "instance_num": [1, 3, 50, 2],
        }
    )


def synthetic_jobs() -> pd.DataFrame:
    params = synthetic.load_params(CONFIGS / "synthetic.yaml")
    return slicing.expand(synthetic.generate(params, 20_000, seed=3), max_instances=10)


def test_split_config_is_ordered_in_time_without_overlap() -> None:
    split = slicing.load_split(CONFIGS / "split.yaml")
    assert max(split["train"]) < min(split["validation"])
    assert max(split["validation"]) < min(split["test"])


def test_select_days() -> None:
    tasks = slicing.select_days(make_tasks(), [1])
    assert tasks["task_id"].tolist() == [1, 2]


def test_window_includes_start_and_excludes_end() -> None:
    tasks = slicing.window(make_tasks(), start=86_400, length=100)
    assert tasks["task_id"].tolist() == [1]


def test_expand_caps_instances_and_copies_attributes() -> None:
    jobs = slicing.expand(make_tasks(), max_instances=5)
    assert jobs["task_id"].tolist() == [0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3]
    assert jobs["job_id"].tolist() == list(range(11))
    task_two = jobs[jobs["task_id"] == 2]
    assert (task_two["duration"] == 30).all()
    assert (task_two["cpu"] == 0.5).all()


def test_expand_with_cap_one_gives_one_job_per_task() -> None:
    assert len(slicing.expand(make_tasks(), max_instances=1)) == 4


def test_expand_rejects_cap_below_one() -> None:
    with pytest.raises(ValueError):
        slicing.expand(make_tasks(), max_instances=0)


def test_offered_load_by_hand() -> None:
    jobs = pd.DataFrame(
        {"arrival": [0, 10], "duration": [10, 10], "cpu": [2.0, 2.0], "mem": [0.1, 0.1]}
    )
    # 40 core-seconds arrive over 10 s on 4 cores; memory needs only 2 of 10 machine-seconds.
    assert slicing.offered_load(jobs, n_machines=1, machine_cpu=4, machine_mem=1) == 1.0


def test_offered_load_uses_the_busier_resource() -> None:
    jobs = pd.DataFrame(
        {"arrival": [0, 10], "duration": [10, 10], "cpu": [0.1, 0.1], "mem": [0.5, 0.5]}
    )
    assert slicing.offered_load(jobs, n_machines=1, machine_cpu=4, machine_mem=1) == 1.0


def test_offered_load_rejects_zero_span() -> None:
    jobs = pd.DataFrame(
        {"arrival": [5, 5], "duration": [1, 1], "cpu": [1.0, 1.0], "mem": [0.1, 0.1]}
    )
    with pytest.raises(ValueError):
        slicing.offered_load(jobs, n_machines=1, machine_cpu=4, machine_mem=1)


@settings(max_examples=25, deadline=None)
@given(
    target=st.floats(min_value=0.1, max_value=1.5),
    n_machines=st.integers(min_value=1, max_value=200),
)
def test_scale_load_hits_target_within_two_percent(target: float, n_machines: int) -> None:
    jobs = synthetic_jobs()
    scaled = slicing.scale_load(jobs, n_machines, target, MACHINE_CPU, MACHINE_MEM)

    span = scaled["arrival"].max() - scaled["arrival"].min()
    cpu_load = (scaled["cpu"] * scaled["duration"]).sum() / (n_machines * MACHINE_CPU * span)
    mem_load = (scaled["mem"] * scaled["duration"]).sum() / (n_machines * MACHINE_MEM * span)
    assert max(cpu_load, mem_load) == pytest.approx(target, rel=0.02)


def test_scale_load_keeps_order_and_jobs() -> None:
    jobs = synthetic_jobs()
    scaled = slicing.scale_load(jobs, 20, 0.9, MACHINE_CPU, MACHINE_MEM)
    assert scaled["arrival"].iloc[0] == 0
    assert scaled["arrival"].is_monotonic_increasing
    pd.testing.assert_frame_equal(scaled.drop(columns="arrival"), jobs.drop(columns="arrival"))
