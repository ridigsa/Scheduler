import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.experiments.plots import (
    SERIES,
    longest_waits,
    plot_slowdown_cdf,
    pooled_slowdowns,
    results_table,
    seed_stats,
)
from clustersched.experiments.run import RunConfig
from clustersched.experiments.sweep import SweepConfig, sweep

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
    schedulers=["fifo-first-fit", "sjf-oracle"], loads=[0.5, 0.9], seeds=[1, 2], workers=1
)
METRICS = [
    "mean_jct",
    "p95_jct",
    "mean_wait",
    "mean_slowdown",
    "p95_slowdown",
    "cpu_utilization",
    "jain_fairness",
    "decision_p50_ms",
    "decision_p99_ms",
]
NAMES = {"fifo-first-fit": "FIFO first-fit", "sjf-oracle": "SJF (oracle)"}


def summary_rows(values: dict[tuple[str, float, int], float]) -> pd.DataFrame:
    rows = [
        {
            "scheduler": scheduler,
            "scheduler_name": NAMES.get(scheduler, scheduler),
            "target_load": load,
            "seed": seed,
            "slice_start": 6 * 86_400 + seed * 6 * 3600,
            **{metric: value for metric in METRICS},
        }
        for (scheduler, load, seed), value in values.items()
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def finished_sweep(processed_dir: Path, tmp_path: Path) -> tuple[Path, Path]:
    runs = tmp_path / "runs"
    out = tmp_path / "sweep.parquet"
    sweep(BASE, GRID, processed_dir, SPLIT, runs, out)
    return out, runs


def test_interval_is_a_t_interval_over_seeds_and_absent_for_one_seed() -> None:
    table = seed_stats(
        summary_rows(
            {
                ("sjf-oracle", 0.9, 0): 1.0,
                ("sjf-oracle", 0.9, 1): 2.0,
                ("sjf-oracle", 0.9, 2): 3.0,
                ("sjf-oracle", 0.5, 0): 5.0,
            }
        ),
        "mean_jct",
    ).set_index("target_load")
    # Sample sd 1 over 3 seeds; t for 2 degrees of freedom at 95 percent is 4.303.
    assert table.loc[0.9, "mean"] == 2.0
    assert table.loc[0.9, "n"] == 3
    assert table.loc[0.9, "half_width"] == pytest.approx(4.303 / math.sqrt(3), rel=1e-3)
    assert math.isnan(table.loc[0.5, "half_width"])


def test_table_lists_schedulers_in_fixed_order_with_intervals() -> None:
    values = {
        (s, load, seed): v
        for s, v in (("fifo-first-fit", 20.0), ("sjf-oracle", 10.0))
        for load in (0.5, 0.9)
        for seed in (0, 1)
    }
    values[("sjf-oracle", 0.9, 1)] = 12.0
    table = results_table(summary_rows(values), detail_load=0.9)
    assert table.index("SJF (oracle)") < table.index("FIFO first-fit")
    assert "| load 0.5 | load 0.9 |" in table
    # Seeds 10 and 12: mean 11, sd 1.414, t for 1 degree of freedom is 12.71.
    assert "| SJF (oracle) | 10.0 ± 0.00 | 11.0 ± 12.7 |" in table
    assert "n = 2, t = 12.71" in table
    assert "| Scheduler | seed 0 (day 6, 00:00) | seed 1 (day 6, 06:00) |" in table
    assert "| SJF (oracle) | 10.0 | 12.0 |" in table


def test_a_scheduler_without_a_colour_is_refused() -> None:
    assert "made-up" not in SERIES
    rows = summary_rows({("made-up", 0.9, 0): 1.0, ("made-up", 0.9, 1): 2.0})
    with pytest.raises(ValueError, match="no colour"):
        results_table(rows, detail_load=0.9)


def test_pooled_slowdowns_hold_every_measured_job_of_every_seed(
    finished_sweep: tuple[Path, Path],
) -> None:
    out, runs = finished_sweep
    summaries = pd.read_parquet(out)
    pooled = pooled_slowdowns(summaries, runs, 0.9)
    assert set(pooled) == set(GRID.schedulers)
    for scheduler, values in pooled.items():
        at_load = summaries[
            (summaries["scheduler"] == scheduler) & (summaries["target_load"] == 0.9)
        ]
        assert len(values) == at_load["n_jobs"].sum()
        assert (values[:-1] <= values[1:]).all()
        assert values[0] >= 1.0


def test_longest_waits_cover_every_measured_job_of_every_seed(
    finished_sweep: tuple[Path, Path],
) -> None:
    out, runs = finished_sweep
    summaries = pd.read_parquet(out)
    waits = longest_waits(summaries, runs, 0.9).set_index("scheduler")
    for scheduler in GRID.schedulers:
        expected = []
        for seed in GRID.seeds:
            config = replace(BASE, scheduler=scheduler, target_load=0.9, seed=seed)
            records = pd.read_parquet(runs / config.run_id / "records.parquet")
            measured = records[records["measured"]]
            expected.append((measured["start"] - measured["arrival"]).to_numpy())
        pooled = np.concatenate(expected)
        assert waits.loc[scheduler, "max_wait"] == pooled.max()
        assert waits.loc[scheduler, "p999_wait"] == pytest.approx(np.percentile(pooled, 99.9))


def test_table_lists_the_longest_waits_when_given() -> None:
    values = {(s, 0.9, seed): 1.0 for s in ("fifo-first-fit", "sjf-oracle") for seed in (0, 1)}
    waits = pd.DataFrame(
        {
            "scheduler": ["sjf-oracle", "fifo-first-fit"],
            "p999_wait": [400.0, 300.0],
            "max_wait": [5000.0, 2500.0],
        }
    )
    table = results_table(summary_rows(values), detail_load=0.9, waits=waits)
    assert "## Longest waits at target load 0.9" in table
    assert "| SJF (oracle) | 400 | 5000 |" in table
    assert "| FIFO first-fit | 300 | 2500 |" in table
    assert "Longest waits" not in results_table(summary_rows(values), detail_load=0.9)


def test_cdf_needs_the_load_and_the_job_records(
    finished_sweep: tuple[Path, Path], tmp_path: Path
) -> None:
    out, runs = finished_sweep
    summaries = pd.read_parquet(out)
    with pytest.raises(ValueError, match="no runs at load 0.7"):
        plot_slowdown_cdf(summaries, runs, 0.7, tmp_path / "cdf.png")
    with pytest.raises(FileNotFoundError, match="cs sweep"):
        plot_slowdown_cdf(summaries, tmp_path / "empty", 0.9, tmp_path / "cdf.png")


def test_cli_writes_three_figures_and_the_table(
    finished_sweep: tuple[Path, Path], tmp_path: Path
) -> None:
    out, runs = finished_sweep
    figures = tmp_path / "figures"
    args = ["plots", "--sweep", str(out), "--runs-dir", str(runs), "--out-dir", str(figures)]
    assert main(args) == 0
    for name in ("jct_vs_load.png", "p95_slowdown_vs_load.png", "slowdown_cdf_load0.9.png"):
        assert (figures / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    table = (figures / "sweep_results.md").read_text(encoding="utf-8")
    assert "8 runs, 2 schedulers, target loads 0.5, 0.9, seeds 1, 2" in table
    assert "## Every metric at target load 0.9" in table
    assert "## Longest waits at target load 0.9" in table


def test_table_reports_the_share_of_the_oracle_gain_kept() -> None:
    values = {
        (s, 0.9, seed): v
        for s, v in (("fifo-first-fit", 100.0), ("sjf-oracle", 60.0), ("sjf-predicted", 70.0))
        for seed in (0, 1)
    }
    table = results_table(summary_rows(values), detail_load=0.9)
    # FIFO 100 s, oracle 60 s, predicted 70 s: the predicted version keeps 30 of the 40 s.
    assert "## Share of the oracle's gain kept" in table
    assert "| sjf-predicted | 75% |" in table
    del values[("sjf-predicted", 0.9, 0)], values[("sjf-predicted", 0.9, 1)]
    assert "gain kept" not in results_table(summary_rows(values), detail_load=0.9)
