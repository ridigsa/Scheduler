import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.experiments.replay import (
    ReplayConfig,
    export_replay,
    finished_jct,
    load_replay_config,
    machine_use,
    waiting,
)
from clustersched.experiments.run import RunConfig, sample_slice_start
from clustersched.trace.slicing import DAY

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "configs"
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
REPLAY = ReplayConfig(
    schedulers=["fifo-first-fit", "sjf-predicted"],
    target_load=0.9,
    seed=1,
    # The synthetic slice's jobs all arrive within its first minute once scaled to two machines.
    window_start_minutes=0.25,
    window_minutes=0.5,
    step_seconds=1.0,
)


def raw_config(**changes: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "schedulers": ["fifo-first-fit", "sjf-oracle"],
        "target_load": 0.9,
        "seed": 1,
        "window_start_minutes": 185,
        "window_minutes": 30,
        "step_seconds": 5,
    }
    return {**raw, **changes}


def test_config_is_checked_and_the_committed_one_loads() -> None:
    with pytest.raises(ValueError, match="missing"):
        ReplayConfig.from_dict({k: v for k, v in raw_config().items() if k != "seed"})
    with pytest.raises(ValueError, match="unknown schedulers"):
        ReplayConfig.from_dict(raw_config(schedulers=["fifo-first-fit", "lottery"]))
    with pytest.raises(ValueError, match="exactly two"):
        ReplayConfig.from_dict(raw_config(schedulers=["fifo-first-fit"]))
    with pytest.raises(ValueError, match="whole number of steps"):
        ReplayConfig.from_dict(raw_config(step_seconds=7))
    with pytest.raises(ValueError, match="positive"):
        ReplayConfig.from_dict(raw_config(step_seconds=0))
    with pytest.raises(ValueError, match="negative"):
        ReplayConfig.from_dict(raw_config(window_start_minutes=-1))
    assert ReplayConfig.from_dict(raw_config()).frames == 360
    load_replay_config(CONFIGS / "replay.yaml")


def records(rows: list[tuple[float, float, float, float, int]]) -> pd.DataFrame:
    """Records from (arrival, start, duration, cpu, machine) rows."""
    frame = pd.DataFrame(rows, columns=["arrival", "start", "duration", "cpu", "machine"])
    return frame.assign(end=frame["start"] + frame["duration"], mem=frame["cpu"] / 96)


def test_machine_use_is_the_mean_over_each_step() -> None:
    # 48 cores from 102.5 to 107.5 covers half of each 5 s step; 10 cores on machine 1 run from
    # before the window to after it.
    jobs = records([(100, 102.5, 5, 48, 0), (0, 50, 500, 10, 1), (0, 0, 20, 96, 0)])
    use = machine_use(jobs, 3, "cpu", 100.0, 5.0, 2)
    np.testing.assert_allclose(use, [[24, 10, 0], [24, 10, 0]])


def test_machine_use_matches_summing_every_overlap() -> None:
    rng = np.random.default_rng(3)
    n = 400
    start = rng.uniform(0, 1000, n)
    jobs = records(
        list(
            zip(
                start,
                start,
                rng.integers(1, 300, n).astype(float),
                rng.integers(1, 30, n).astype(float),
                rng.integers(0, 4, n),
                strict=True,
            )
        )
    )
    begin, step, frames = 400.0, 7.0, 50
    expected = np.zeros((frames, 4))
    for job in jobs.itertuples():
        for k in range(frames):
            left, right = begin + k * step, begin + (k + 1) * step
            overlap = max(0.0, min(float(job.end), right) - max(float(job.start), left))
            expected[k, int(job.machine)] += float(job.cpu) * overlap / step
    np.testing.assert_allclose(machine_use(jobs, 4, "cpu", begin, step, frames), expected)


def test_waiting_and_finished_count_at_each_time() -> None:
    jobs = records(
        [
            (5, 10, 10, 1, 0),  # arrived before the window: waits, but is not one of its jobs
            (10, 10, 5, 1, 0),  # starts the moment it arrives, so never waits
            (12, 20, 8, 1, 0),  # waits from 12 to 20, finishes at 28 exactly
            (25, 40, 1, 1, 0),  # arrives after the window ends
        ]
    )
    times = np.array([9.0, 10.0, 15.0, 20.0, 28.0])
    assert waiting(jobs, times).tolist() == [1, 0, 1, 0, 1]
    count, total = finished_jct(jobs, 10.0, 20.0, times)
    assert count.tolist() == [0, 0, 1, 1, 2]
    assert total.tolist() == [0, 0, 5, 5, 5 + 16]


def test_export_reads_finished_runs_and_runs_missing_ones(
    processed_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    runs, out = tmp_path / "runs", tmp_path / "viewer" / "replay.json"
    document = export_replay(BASE, REPLAY, processed_dir, SPLIT, runs, out)
    assert caplog.text.count("running it") == 2
    assert json.loads(out.read_text()) == document
    slice_start = sample_slice_start([6, 7], 3.0, REPLAY.seed)
    assert document["slice"] == f"day {slice_start // DAY}, {slice_start % DAY // 3600:02d}:00"

    caplog.clear()
    assert export_replay(BASE, REPLAY, processed_dir, SPLIT, runs, out) == document
    assert "running it" not in caplog.text

    assert [p["scheduler"] for p in document["schedulers"]] == REPLAY.schedulers
    for panel in document["schedulers"]:
        run_dir = runs / f"{panel['scheduler']}_load0.9_seed1"
        summary = json.loads((run_dir / "summary.json").read_text())
        assert panel["name"] == summary["scheduler_name"]
        cpu, mem = np.array(panel["cpu"]), np.array(panel["mem"])
        assert cpu.shape == mem.shape == (REPLAY.frames, BASE.machines)
        assert cpu.min() >= 0 and cpu.max() <= 1000 and mem.max() <= 1000
        assert len(panel["waiting"]) == len(panel["finished"]) == REPLAY.frames + 1
        assert np.all(np.diff(panel["finished"]) >= 0)

        # The same quantities straight from the records, done another way.
        jobs = pd.read_parquet(run_dir / "records.parquet")
        start = jobs["arrival"].min() + REPLAY.window_start_minutes * 60
        end = start + REPLAY.window_minutes * 60
        overlap = (jobs["end"].clip(upper=end) - jobs["start"].clip(lower=start)).clip(lower=0)
        mean_cpu = (jobs["cpu"] * overlap).sum() / (BASE.machines * 96.0 * (end - start))
        mean_mem = (jobs["mem"] * overlap).sum() / (BASE.machines * 1.0 * (end - start))
        assert mean_cpu > 0.05 and mean_mem > 0.05
        assert cpu.mean() / 1000 == pytest.approx(mean_cpu, abs=1e-3)
        assert mem.mean() / 1000 == pytest.approx(mean_mem, abs=1e-3)
        done = jobs[(jobs["arrival"] >= start) & (jobs["arrival"] < end) & (jobs["end"] <= end)]
        assert len(done) > 0
        assert panel["finished"][-1] == len(done)
        assert panel["jct_sum"][-1] == round((done["end"] - done["arrival"]).sum())
        queued = ((jobs["arrival"] <= end) & (jobs["start"] > end)).sum()
        assert panel["waiting"][-1] == queued


def test_cli_export_replay(processed_dir: Path, tmp_path: Path) -> None:
    config = tmp_path / "run.yaml"
    raw = "\n".join(f"{key}: {value}" for key, value in asdict(BASE).items())
    config.write_text(raw + "\n")
    replay = tmp_path / "replay.yaml"
    replay.write_text(
        "schedulers: [fifo-first-fit, best-fit]\ntarget_load: 0.9\nseed: 1\n"
        "window_start_minutes: 30\nwindow_minutes: 10\nstep_seconds: 60\n"
    )
    out = tmp_path / "replay.json"
    args = ["export-replay", "--config", str(config), "--replay", str(replay)]
    args += ["--processed-dir", str(processed_dir), "--split", str(SPLIT)]
    args += ["--runs-dir", str(tmp_path / "runs"), "--out", str(out)]
    assert main(args) == 0
    assert len(json.loads(out.read_text())["schedulers"][1]["waiting"]) == 11


def test_committed_replay_matches_its_config() -> None:
    # The viewer reads this file; it must be the stretch configs/replay.yaml describes.
    committed = json.loads((ROOT / "viewer" / "replay.json").read_text())
    config = load_replay_config(CONFIGS / "replay.yaml")
    assert [p["scheduler"] for p in committed["schedulers"]] == config.schedulers
    assert committed["seed"] == config.seed
    assert committed["target_load"] == config.target_load
    assert committed["window_start_minutes"] == config.window_start_minutes
    assert committed["step_seconds"] == config.step_seconds
    assert all(len(p["cpu"]) == config.frames for p in committed["schedulers"])
