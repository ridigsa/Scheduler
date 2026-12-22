from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clustersched.trace import synthetic
from clustersched.trace.synthetic import LogNormal, WorkloadParams

PARAMS = WorkloadParams(
    arrival_rate=2.0,
    duration=LogNormal(log_mean=4.0, log_std=1.0, low=1.0, high=1e6),
    cpu=LogNormal(log_mean=0.0, log_std=0.5, low=0.05, high=10.0),
    mem=LogNormal(log_mean=-6.0, log_std=0.7, low=1e-6, high=1.0),
    instance_num=LogNormal(log_mean=1.0, log_std=1.5, low=1.0, high=1e5),
)


def test_same_seed_gives_identical_tasks() -> None:
    pd.testing.assert_frame_equal(
        synthetic.generate(PARAMS, 1000, seed=7), synthetic.generate(PARAMS, 1000, seed=7)
    )


def test_different_seeds_give_different_tasks() -> None:
    first = synthetic.generate(PARAMS, 1000, seed=7)
    second = synthetic.generate(PARAMS, 1000, seed=8)
    assert not first["duration"].equals(second["duration"])


def test_tasks_respect_bounds_and_order() -> None:
    tasks = synthetic.generate(PARAMS, 10_000, seed=0)
    assert tasks["arrival"].is_monotonic_increasing
    assert tasks["duration"].min() >= 1
    assert tasks["instance_num"].min() >= 1
    assert tasks["cpu"].between(PARAMS.cpu.low, PARAMS.cpu.high).all()
    assert tasks["mem"].between(PARAMS.mem.low, PARAMS.mem.high).all()


def test_fit_recovers_generating_params() -> None:
    fitted = synthetic.fit(synthetic.generate(PARAMS, 200_000, seed=1))
    assert fitted.arrival_rate == pytest.approx(PARAMS.arrival_rate, rel=0.05)
    for name in ("duration", "cpu", "mem"):
        true, got = getattr(PARAMS, name), getattr(fitted, name)
        assert got.log_mean == pytest.approx(true.log_mean, abs=0.05), name
        assert got.log_std == pytest.approx(true.log_std, abs=0.05), name


def test_fit_rate_ignores_sparse_edges() -> None:
    busy = np.arange(0, 10 * 3600, 0.5)
    sparse = np.array([10 * 3600 + 5, 11 * 3600 + 5])
    tasks = pd.DataFrame({"arrival": np.concatenate([busy, sparse]).astype(np.int64)})
    for column in ("duration", "cpu", "mem", "instance_num"):
        tasks[column] = 1.0
    assert synthetic.fit(tasks).arrival_rate == pytest.approx(2.0)


def test_params_round_trip_through_yaml(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.yaml"
    synthetic.save_params(PARAMS, path)
    assert synthetic.load_params(path) == PARAMS
