import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from clustersched.cli import main
from clustersched.predict.duration_model import (
    Part,
    baselines,
    load_parts,
    log_mae,
    predict_durations,
    rank_correlation,
    train_predictor,
    tune,
)
from clustersched.trace.slicing import DAY

SMALL_GRID = [
    {"num_leaves": 7, "min_data_in_leaf": 5},
    {"num_leaves": 15, "min_data_in_leaf": 20},
]
# Typical durations by task name: two named tasks of the same type differ by 30x, so only a
# predictor that looks past the task type can order them.
TYPICAL = {"task_short": (3, 10.0), "task_long": (3, 300.0), "M1": (1, 30.0)}


@pytest.fixture
def trace(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    n = 1800
    names = rng.choice(list(TYPICAL), n)
    typical = np.array([TYPICAL[name][1] for name in names])
    tasks = pd.DataFrame(
        {
            "task_id": np.arange(n),
            "arrival": np.sort(rng.integers(1 * DAY, 4 * DAY, n)),
            "duration": np.maximum(1, np.rint(typical * rng.lognormal(0, 0.3, n))).astype(int),
            "cpu": rng.choice([0.5, 1.0, 2.0], n),
            "mem": 0.01,
            "task_type": np.array([TYPICAL[name][0] for name in names], dtype=np.int8),
            "job_name": [f"j_{i // 2}" for i in range(n)],
            "task_name": names,
            "instance_num": rng.integers(1, 5, n),
        }
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    tasks.to_parquet(processed / "tasks.parquet", index=False)
    split = tmp_path / "split.yaml"
    split.write_text("train: [1]\nvalidation: [2]\ntest: [3]\n")
    return processed, split


def part(types: list[int], log_duration: list[float], history: list[float] | None = None) -> Part:
    n = len(types)
    features = pd.DataFrame(
        {
            "task_type": types,
            "name_history_mean_log": history if history is not None else [math.nan] * n,
        }
    )
    return Part([1], np.arange(n), features, np.array(log_duration))


def test_error_and_rank_measures() -> None:
    actual = np.array([0.0, 1.0, 2.0])
    assert log_mae(np.array([1.0, 1.0, 1.0]), actual) == pytest.approx(2 / 3)
    assert rank_correlation(np.array([5.0, 6.0, 9.0]), actual) == pytest.approx(1.0)
    assert math.isnan(rank_correlation(np.array([1.0, 1.0, 1.0]), actual))


def test_baselines_fall_back_when_a_type_or_history_is_missing() -> None:
    train = part([1, 1, 3], [1.0, 2.0, 5.0])
    target = part([1, 3, 9, 3], [0.0, 0.0, 0.0, 0.0], history=[math.nan, 4.0, math.nan, math.nan])
    predicted = baselines(train, target)
    assert predicted["Global median"].tolist() == [2.0] * 4
    # Type 9 never appears in training, so it gets the global median.
    assert predicted["Task-type median"].tolist() == [1.5, 5.0, 2.0, 5.0]
    assert predicted["Past runs of the same task name"].tolist() == [1.5, 4.0, 2.0, 5.0]


def test_tuning_keeps_the_trial_with_the_best_rank(trace: tuple[Path, Path]) -> None:
    parts = load_parts(*trace)
    model, trials, chosen = tune(parts["train"], parts["validation"], SMALL_GRID, 1, 40)
    assert len(trials) == len(SMALL_GRID)
    assert chosen == max(range(len(trials)), key=lambda i: trials[i].rank)
    assert model.best_iteration == trials[chosen].rounds


def test_model_learns_what_the_task_type_cannot_tell(
    trace: tuple[Path, Path], tmp_path: Path
) -> None:
    model_path = tmp_path / "model.txt"
    report_path = tmp_path / "predictor.md"
    train_predictor(*trace, model_path, report_path, 1, SMALL_GRID, 40)
    report = report_path.read_text(encoding="utf-8")
    scores = {
        line.split(" | ")[0].strip("| "): line.split(" | ")
        for line in report.splitlines()
        if line.startswith("| ") and line.count(" | ") == 3
    }
    mae = {name: float(cells[1]) for name, cells in scores.items() if name != "Predictor"}
    # The global median comes from the training day and is scored on the test day only.
    tasks = pd.read_parquet(trace[0] / "tasks.parquet")
    day = tasks["arrival"] // DAY
    log_duration = np.log(tasks["duration"])
    expected = np.abs(np.median(log_duration[day == 1]) - log_duration[day == 3]).mean()
    assert mae["Global median"] == pytest.approx(expected, abs=5e-4)
    # Type 3 mixes 10 s and 300 s tasks, so its median helps no more than the global one.
    assert mae["LightGBM"] < mae["Task-type median"] / 2
    assert mae["LightGBM"] < mae["Global median"] / 2
    assert "| Global median | " in report and "n/a (constant)" in report
    loaded = lgb.Booster(model_file=str(model_path))
    assert loaded.num_trees() == model_tree_count(report)


def model_tree_count(report: str) -> int:
    chosen = next(line for line in report.splitlines() if line.endswith("| chosen |"))
    return int(chosen.split(" | ")[2])


def test_training_twice_writes_the_same_report(trace: tuple[Path, Path], tmp_path: Path) -> None:
    reports = []
    for run in ("a", "b"):
        path = tmp_path / f"{run}.md"
        train_predictor(*trace, tmp_path / f"{run}.txt", path, 1, SMALL_GRID, 40)
        reports.append(path.read_text(encoding="utf-8"))
    assert reports[0] == reports[1]


def test_cli_trains_and_reports(trace: tuple[Path, Path], tmp_path: Path) -> None:
    processed, split = trace
    report = tmp_path / "predictor.md"
    args = [
        "train-predictor",
        "--processed-dir",
        str(processed),
        "--split",
        str(split),
        "--model",
        str(tmp_path / "models" / "duration.txt"),
        "--report",
        str(report),
        "--threads",
        "1",
    ]
    assert main(args) == 0
    text = report.read_text(encoding="utf-8")
    assert "Train on day 1 (" in text and "score on day 3 (" in text
    assert (tmp_path / "models" / "duration.txt").exists()


def test_predictions_cover_the_test_days_only(trace: tuple[Path, Path], tmp_path: Path) -> None:
    processed, split = trace
    model = tmp_path / "model.txt"
    train_predictor(processed, split, model, tmp_path / "predictor.md", 1, SMALL_GRID, 40)
    out = tmp_path / "predicted.parquet"
    predict_durations(processed, split, model, out, 1)
    predicted = pd.read_parquet(out)
    tasks = pd.read_parquet(processed / "tasks.parquet")
    test_ids = tasks.loc[tasks["arrival"] // DAY == 3, "task_id"]
    assert predicted["task_id"].tolist() == test_ids.tolist()
    assert (predicted["predicted_duration"] > 0).all()
    # Short and long named tasks of the same type get clearly different predictions.
    by_name = predicted.merge(tasks, on="task_id").groupby("task_name")["predicted_duration"]
    assert by_name.median()["task_long"] > 10 * by_name.median()["task_short"]
