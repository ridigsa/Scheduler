"""LightGBM model of log task duration, compared with simple baselines on the test days."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from clustersched.predict.features import CATEGORICAL, COLUMNS, build_features
from clustersched.trace.slicing import DAY, load_split

log = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

BASE_PARAMS: dict[str, Any] = {
    "objective": "regression",
    "metric": "l1",
    "learning_rate": 0.1,
    "seed": 0,
    # Same data and settings give the same model, so the report regenerates exactly.
    "deterministic": True,
    "force_col_wise": True,
    "verbose": -1,
}
GRID: list[dict[str, Any]] = [
    {"num_leaves": 63, "min_data_in_leaf": 100},
    {"num_leaves": 255, "min_data_in_leaf": 100},
    {"num_leaves": 1023, "min_data_in_leaf": 1000},
]
MAX_ROUNDS = 500
PATIENCE = 30


@dataclass(frozen=True)
class Part:
    """Features and log durations of the tasks in one split."""

    days: list[int]
    task_id: npt.NDArray[np.int64]
    features: pd.DataFrame
    log_duration: FloatArray


@dataclass(frozen=True)
class Score:
    """How one predictor did on the test days."""

    predictor: str
    mae: float
    rank: float

    @property
    def factor(self) -> float:
        return math.exp(self.mae)


@dataclass(frozen=True)
class Trial:
    """One tuning setting and how the model it produced did on the validation day."""

    options: dict[str, Any]
    rounds: int
    mae: float
    rank: float


def load_parts(processed_dir: Path, split_path: Path) -> dict[str, Part]:
    """Build features over the whole trace, then cut them into the train, validation and test days.

    Features come from the whole trace so a test task's history includes training-day tasks
    that finished before it, as it would in a running cluster.
    """
    # Names as dictionaries: 14M rows share about 4M job names and 0.4M task names.
    tasks = pd.read_parquet(
        processed_dir / "tasks.parquet",
        columns=["task_id", *COLUMNS],
        read_dictionary=["job_name", "task_name"],
    )
    features = build_features(tasks)
    day = (tasks["arrival"] // DAY).to_numpy()
    task_id = tasks["task_id"].to_numpy(dtype=np.int64)
    log_duration = np.log(tasks["duration"].to_numpy(dtype=np.float64))
    parts = {}
    for name, days in load_split(split_path).items():
        mask = np.isin(day, days)
        parts[name] = Part(
            days, task_id[mask], features[mask].reset_index(drop=True), log_duration[mask]
        )
    return parts


def _predict(model: lgb.Booster, features: pd.DataFrame, threads: int) -> FloatArray:
    predicted = model.predict(features, num_iteration=model.best_iteration, num_threads=threads)
    return np.asarray(predicted, dtype=np.float64)


def log_mae(predicted: FloatArray, actual: FloatArray) -> float:
    """Mean absolute error of log duration."""
    return float(np.mean(np.abs(predicted - actual)))


def rank_correlation(predicted: FloatArray, actual: FloatArray) -> float:
    """Spearman correlation of predicted and actual duration; NaN for a constant prediction."""
    if np.all(predicted == predicted[0]):
        return math.nan
    return float(stats.spearmanr(predicted, actual).statistic)


def baselines(train: Part, target: Part) -> dict[str, FloatArray]:
    """Predictions of log duration for target's tasks from rules fitted on train."""
    overall = float(np.median(train.log_duration))
    by_type = pd.Series(train.log_duration).groupby(train.features["task_type"].to_numpy()).median()
    type_median = target.features["task_type"].map(by_type).fillna(overall).to_numpy(np.float64)
    history = target.features["name_history_mean_log"].to_numpy(np.float64)
    return {
        "Global median": np.full(len(target.log_duration), overall),
        "Task-type median": type_median,
        # Not one of the plan's baselines: the simplest use of the history feature, to show
        # how much the model adds over looking up past runs of the same task.
        "Past runs of the same task name": np.where(np.isnan(history), type_median, history),
    }


def tune(
    train: Part, validation: Part, grid: list[dict[str, Any]], threads: int, max_rounds: int
) -> tuple[lgb.Booster, list[Trial], int]:
    """Train one model per grid setting with early stopping on the validation day.

    Returns the model with the highest validation rank correlation, every trial, and the index
    of the chosen one.
    """
    train_set = lgb.Dataset(
        train.features,
        train.log_duration,
        categorical_feature=CATEGORICAL,
        free_raw_data=False,
    )
    valid_set = lgb.Dataset(validation.features, validation.log_duration, reference=train_set)
    best: lgb.Booster | None = None
    chosen = -1
    trials: list[Trial] = []
    for options in grid:
        params = {**BASE_PARAMS, **options, "num_threads": threads}
        model = lgb.train(
            params,
            train_set,
            num_boost_round=max_rounds,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(PATIENCE, verbose=False)],
        )
        predicted = _predict(model, validation.features, threads)
        trial = Trial(
            options,
            model.best_iteration,
            log_mae(predicted, validation.log_duration),
            rank_correlation(predicted, validation.log_duration),
        )
        log.info(
            "%s: %d rounds, validation MAE %.3f, rank correlation %.3f",
            options,
            trial.rounds,
            trial.mae,
            trial.rank,
        )
        # Chosen by rank correlation, not MAE: SJF only needs the order of jobs right.
        if best is None or trial.rank > trials[chosen].rank:
            best, chosen = model, len(trials)
        trials.append(trial)
    if best is None:
        raise ValueError("the tuning grid is empty")
    return best, trials, chosen


def evaluate(model: lgb.Booster, train: Part, test: Part, threads: int) -> list[Score]:
    """MAE and rank correlation on test for each baseline and the model."""
    predictions = baselines(train, test)
    predictions["LightGBM"] = _predict(model, test.features, threads)
    return [
        Score(
            name,
            log_mae(predicted, test.log_duration),
            rank_correlation(predicted, test.log_duration),
        )
        for name, predicted in predictions.items()
    ]


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _rank(value: float) -> str:
    return "n/a (constant)" if math.isnan(value) else f"{value:.3f}"


def _days(part: Part) -> str:
    label = "day" if len(part.days) == 1 else "days"
    return f"{label} {', '.join(map(str, part.days))} ({len(part.log_duration):,} tasks)"


def report(
    parts: dict[str, Part],
    trials: list[Trial],
    chosen: int,
    max_rounds: int,
    scores: list[Score],
    gain: list[tuple[str, float]],
) -> str:
    """The predictor's results as markdown."""
    sections = [
        "# Duration predictor",
        "Generated by `cs train-predictor`. The target is the log of task duration in seconds. "
        f"Train on {_days(parts['train'])}, tune on {_days(parts['validation'])}, "
        f"score on {_days(parts['test'])}.",
        "## Test days",
        _table(
            ["Predictor", "MAE (log)", "Geometric mean error factor", "Rank correlation"],
            [[r.predictor, f"{r.mae:.3f}", f"{r.factor:.2f}", _rank(r.rank)] for r in scores],
        ),
        "MAE is the mean absolute error of log duration. The error factor is exp(MAE): 2.00 "
        "would mean predictions are off by a factor of two either way, on geometric average. "
        "Rank correlation is Spearman's between predicted and actual duration; shortest-job-first "
        "needs the order of jobs right more than their lengths.",
        "## Tuning on the validation day",
        _table(
            ["num_leaves", "min_data_in_leaf", "Rounds", "MAE (log)", "Rank correlation", ""],
            [
                [
                    str(t.options["num_leaves"]),
                    str(t.options["min_data_in_leaf"]),
                    str(t.rounds),
                    f"{t.mae:.3f}",
                    _rank(t.rank),
                    "chosen" if i == chosen else "",
                ]
                for i, t in enumerate(trials)
            ],
        ),
        f"Learning rate {BASE_PARAMS['learning_rate']}, at most {max_rounds} rounds, stopping "
        f"after {PATIENCE} rounds without a better validation MAE. The chosen setting has the "
        "highest validation rank correlation.",
        "## Feature importance (share of total split gain)",
        _table(
            ["Feature", "Share"],
            [[name, f"{share:.1%}"] for name, share in gain],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def train_predictor(
    processed_dir: Path,
    split_path: Path,
    model_path: Path,
    report_path: Path,
    threads: int,
    grid: list[dict[str, Any]] = GRID,
    max_rounds: int = MAX_ROUNDS,
) -> None:
    """Tune and train the model, save it, and write its report."""
    parts = load_parts(processed_dir, split_path)
    model, trials, chosen = tune(parts["train"], parts["validation"], grid, threads, max_rounds)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    scores = evaluate(model, parts["train"], parts["test"], threads)
    total_gain = np.asarray(model.feature_importance("gain"), dtype=np.float64)
    gain = sorted(
        zip(model.feature_name(), total_gain / total_gain.sum(), strict=True),
        key=lambda pair: -pair[1],
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        report(parts, trials, chosen, max_rounds, scores, gain), encoding="utf-8"
    )
    for row in scores:
        log.info("test %s: MAE %.3f, rank correlation %s", row.predictor, row.mae, _rank(row.rank))
    log.info("wrote %s and %s", model_path, report_path)


def predict_durations(
    processed_dir: Path, split_path: Path, model_path: Path, out_path: Path, threads: int
) -> None:
    """Write the saved model's predicted duration, in seconds, for every test-day task."""
    test = load_parts(processed_dir, split_path)["test"]
    model = lgb.Booster(model_file=str(model_path))
    predicted = np.exp(_predict(model, test.features, threads))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"task_id": test.task_id, "predicted_duration": predicted}).to_parquet(
        out_path, index=False
    )
    log.info("wrote %d predictions to %s", len(predicted), out_path)
