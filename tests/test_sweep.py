import json
import logging
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.experiments.plots import SERIES
from clustersched.experiments.run import SCHEDULERS, RunConfig
from clustersched.experiments.sweep import SweepConfig, load_sweep, plan_runs, sweep

CONFIGS = Path(__file__).parents[1] / "configs"
SPLIT = CONFIGS / "split.yaml"
BASE = RunConfig(
    scheduler="best-fit",
    target_load=0.9,
    seed=0,
    machines=2,
    warmup_hours=1.0,
    measure_hours=2.0,
    max_instances=1,
    tetris_srt_weight=1.0,
)
GRID = SweepConfig(
    schedulers=["fifo-first-fit", "sjf-oracle"], loads=[0.9, 0.5], seeds=[1], workers=1
)


def test_plan_covers_the_grid_lowest_load_first() -> None:
    planned = plan_runs(BASE, replace(GRID, seeds=[1, 2]))
    assert len(planned) == 2 * 2 * 2
    assert [config.target_load for config in planned] == [0.5] * 4 + [0.9] * 4
    assert {(c.scheduler, c.seed) for c in planned} == {
        (name, seed) for name in GRID.schedulers for seed in (1, 2)
    }
    assert all(config.machines == BASE.machines for config in planned)


def test_sweep_writes_one_row_per_run_and_skips_finished_runs(
    processed_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    out = tmp_path / "sweep.parquet"
    table = sweep(BASE, GRID, processed_dir, SPLIT, tmp_path / "runs", out)
    assert len(table) == 4
    pd.testing.assert_frame_equal(pd.read_parquet(out), table)
    assert "4 to run" in caplog.text

    caplog.clear()
    sweep(BASE, GRID, processed_dir, SPLIT, tmp_path / "runs", out)
    assert "4 already on disk, 0 to run" in caplog.text


def test_runs_from_a_different_base_config_are_run_again(
    processed_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    runs = tmp_path / "runs"
    sweep(BASE, GRID, processed_dir, SPLIT, runs, tmp_path / "a.parquet")
    caplog.clear()
    table = sweep(
        replace(BASE, machines=3), GRID, processed_dir, SPLIT, runs, tmp_path / "b.parquet"
    )
    assert "0 already on disk, 4 to run" in caplog.text
    assert (table["machines"] == 3).all()


def test_a_run_from_another_slice_is_run_again(
    processed_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    runs = tmp_path / "runs"
    sweep(BASE, GRID, processed_dir, SPLIT, runs, tmp_path / "a.parquet")
    summary = runs / "sjf-oracle_load0.5_seed1" / "summary.json"
    row = json.loads(summary.read_text())
    summary.write_text(json.dumps({**row, "slice_start": row["slice_start"] + 3600}))
    caplog.clear()
    sweep(BASE, GRID, processed_dir, SPLIT, runs, tmp_path / "b.parquet")
    assert "3 already on disk, 1 to run" in caplog.text
    assert json.loads(summary.read_text())["slice_start"] == row["slice_start"]


def test_parallel_sweep_matches_a_serial_one(processed_dir: Path, tmp_path: Path) -> None:
    grid = replace(GRID, loads=[0.5])
    serial = sweep(BASE, grid, processed_dir, SPLIT, tmp_path / "serial", tmp_path / "s.parquet")
    parallel = sweep(
        BASE,
        replace(grid, workers=2),
        processed_dir,
        SPLIT,
        tmp_path / "par",
        tmp_path / "p.parquet",
    )
    # Timings differ between any two runs; everything the simulation decides must not.
    timing = ["wall_seconds", "decision_p50_ms", "decision_p99_ms"]
    pd.testing.assert_frame_equal(serial.drop(columns=timing), parallel.drop(columns=timing))


def test_sweep_config_is_checked_and_the_committed_one_loads() -> None:
    with pytest.raises(ValueError, match="unknown schedulers"):
        SweepConfig.from_dict(
            {"schedulers": ["lottery"], "loads": [0.5], "seeds": [0], "workers": 1}
        )
    with pytest.raises(ValueError, match="workers"):
        SweepConfig.from_dict({"schedulers": [], "loads": [0.5], "seeds": [0], "workers": 0})
    committed = load_sweep(CONFIGS / "sweep.yaml")
    assert committed.workers >= 1
    # The committed sweep runs every scheduler, and the plots have a colour for each.
    assert set(committed.schedulers) == set(SCHEDULERS)
    assert set(committed.schedulers) <= set(SERIES)


def test_cli_sweep(processed_dir: Path, tmp_path: Path) -> None:
    grid = tmp_path / "sweep.yaml"
    grid.write_text("schedulers: [best-fit]\nloads: [0.5]\nseeds: [0, 1]\nworkers: 4\n")
    out = tmp_path / "sweep.parquet"
    args = ["sweep", "--sweep", str(grid), "--workers", "1", "--processed-dir", str(processed_dir)]
    args += ["--split", str(SPLIT), "--runs-dir", str(tmp_path / "runs"), "--out", str(out)]
    assert main(args) == 0
    assert sorted(pd.read_parquet(out)["seed"]) == [0, 1]
