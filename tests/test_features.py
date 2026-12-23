import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from clustersched.predict.features import (
    FEATURES,
    NAME_KINDS,
    OTHER_KIND,
    build_features,
    finished_history,
    parse_task_name,
)


@pytest.mark.parametrize(
    ("name", "kind", "parents"),
    [
        ("M10", "M", 0),
        ("R2_1", "R", 1),
        ("J12_6_7_11", "J", 3),
        ("R2_1_Stg8", "R", 1),
        ("J10_7_9_Stg4", "J", 2),
        ("L5_Stg12", "L", 0),
        ("R134_1_2_3_", "R", 3),
        ("task_LTI0MjU2NDM0NTE3NDI0MzkwNjE=", "task", 0),
        ("MergeTask", "MergeTask", 0),
    ],
)
def test_task_names_give_kind_and_parent_count(name: str, kind: str, parents: int) -> None:
    assert parse_task_name(name) == (NAME_KINDS[kind], parents)


@pytest.mark.parametrize("name", ["Q1", "x", "1M"])
def test_unknown_task_names_get_their_own_kind(name: str) -> None:
    assert parse_task_name(name) == (OTHER_KIND, 0)


def test_history_counts_only_tasks_ended_by_arrival() -> None:
    count, mean = finished_history(
        keys=np.array([0, 0, 0, 1]),
        arrival=np.array([0, 5, 10, 10]),
        end=np.array([5, 8, 12, 11]),
        value=np.array([1.0, 2.0, 3.0, 4.0]),
    )
    # Task 1 arrives at 5, the moment task 0 ends, so it already knows task 0's duration.
    assert count.tolist() == [0, 1, 2, 0]
    assert np.isnan(mean[0]) and np.isnan(mean[3])
    assert mean[1:3].tolist() == [1.0, 1.5]


def test_history_rejects_tasks_that_do_not_end_after_arriving() -> None:
    with pytest.raises(ValueError, match="end after"):
        finished_history(np.array([0]), np.array([5]), np.array([5]), np.array([1.0]))


def make_tasks(
    arrival: list[int], duration: list[int], names: list[str], jobs: list[str]
) -> pd.DataFrame:
    n = len(arrival)
    return pd.DataFrame(
        {
            "arrival": arrival,
            "duration": duration,
            "cpu": [1.0] * n,
            "mem": [0.01] * n,
            "instance_num": [1] * n,
            "task_type": [1] * n,
            "job_name": jobs,
            "task_name": names,
        }
    )


def test_features_of_a_small_trace() -> None:
    tasks = make_tasks(
        arrival=[0, 3600, 3610, 90000],
        duration=[3600, 5, 7, 2],
        names=["M1", "R2_1", "M1", "task_abc"],
        jobs=["j_1", "j_1", "j_2", "j_3"],
    ).set_axis([10, 11, 12, 13])
    features = build_features(tasks)
    assert list(features.columns) == FEATURES
    assert features.index.tolist() == [10, 11, 12, 13]
    assert features["tasks_in_job"].tolist() == [2, 2, 1, 1]
    assert features["hour_of_day"].tolist() == [0, 1, 1, 1]
    assert features["n_parents"].tolist() == [0, 1, 0, 0]
    # The first M1 ended at 3600, so the second M1 (arriving at 3610) and the R task of the
    # same job (arriving at 3600) both see its duration.
    assert features["name_history_count"].tolist() == [0, 0, 1, 0]
    assert features["job_history_count"].tolist() == [0, 1, 0, 0]
    assert features["name_history_mean_log"].iloc[2] == pytest.approx(np.log(3600))


def test_missing_columns_are_named() -> None:
    with pytest.raises(ValueError, match="task_name"):
        build_features(make_tasks([0], [1], ["M1"], ["j_1"]).drop(columns="task_name"))


NAMES = ["M1", "R2_1", "J3_1_2", "task_a", "task_b"]
JOBS = ["j_1", "j_2", "j_3"]


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_no_feature_changes_when_the_future_changes(data: st.DataObject) -> None:
    n = data.draw(st.integers(1, 30))
    arrival = data.draw(st.lists(st.integers(0, 100), min_size=n, max_size=n))
    duration = data.draw(st.lists(st.integers(1, 60), min_size=n, max_size=n))
    names = data.draw(st.lists(st.sampled_from(NAMES), min_size=n, max_size=n))
    jobs = data.draw(st.lists(st.sampled_from(JOBS), min_size=n, max_size=n))
    now = data.draw(st.integers(0, 160))
    tasks = make_tasks(arrival, duration, names, jobs)

    # Rewrite everything not yet known at time now: tasks arriving later get new arrival times,
    # durations and demands; tasks already running get new durations that still end after now.
    future = tasks.copy()
    for i in range(n):
        if arrival[i] > now:
            future.loc[i, "arrival"] = data.draw(st.integers(now + 1, now + 100))
            future.loc[i, "duration"] = data.draw(st.integers(1, 60))
            future.loc[i, "cpu"] = data.draw(st.sampled_from([0.5, 2.0, 8.0]))
            future.loc[i, "instance_num"] = data.draw(st.integers(1, 50))
        elif arrival[i] + duration[i] > now:
            future.loc[i, "duration"] = data.draw(st.integers(now - arrival[i] + 1, 200))

    known = np.array(arrival) <= now
    before = build_features(tasks)[known]
    after = build_features(future)[known]
    pd.testing.assert_frame_equal(before, after, rtol=1e-6)
