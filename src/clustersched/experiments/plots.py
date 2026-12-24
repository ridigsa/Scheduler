"""Figures and a markdown table built from results/sweep.parquet and the per-run job records."""

import logging
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, PercentFormatter, ScalarFormatter
from scipy import stats

from clustersched.experiments.run import HOUR, RunConfig
from clustersched.sim.metrics import add_job_metrics
from clustersched.trace.slicing import DAY
from clustersched.trace.summary import AXIS, GRID, MUTED_INK

log = logging.getLogger(__name__)

LEVEL = 0.95
INK = "#191919"
# Colour and marker stay with the scheduler in every figure, so a colour always means the same
# scheduler. Schedulers are listed roughly by mean JCT at high load, each predicted one next to
# its oracle: lines that run close together then get distinct neighbouring colours (this order
# passes the colour-blind checks for neighbours), and the marker is a second cue.
SERIES: dict[str, tuple[str, str]] = {
    "tetris-oracle": ("#f47230", "s"),
    "sjf-oracle": ("#257de0", "o"),
    "sjf-predicted": ("#008a17", "P"),
    "best-fit": ("#00b894", "^"),
    "easy-predicted": ("#6a4ce2", "X"),
    "easy-oracle": ("#f2a600", "D"),
    "fifo-first-fit": ("#ee7fac", "v"),
}
# Each predicted scheduler and the oracle version it imitates, compared against FIFO.
PREDICTED_PAIRS = {"sjf-predicted": "sjf-oracle", "easy-predicted": "easy-oracle"}
BASELINE = "fifo-first-fit"
LINE_WIDTH = 1.5
MARKER_SIZE = 6.0
BAND_ALPHA = 0.1
AT_LOAD_COLUMNS = {
    "mean_jct": "mean JCT (s)",
    "p95_jct": "p95 JCT (s)",
    "mean_wait": "mean wait (s)",
    "mean_slowdown": "mean slowdown",
    "p95_slowdown": "p95 slowdown",
    "cpu_utilization": "CPU utilisation",
    "jain_fairness": "Jain's index",
    "decision_p50_ms": "decision p50 (ms)",
    "decision_p99_ms": "decision p99 (ms)",
}


def seed_stats(sweep: pd.DataFrame, metric: str, level: float = LEVEL) -> pd.DataFrame:
    """Mean of metric over seeds for each scheduler and load, with a t-interval half-width.

    Seeds are separate slices of the test days, so the interval is over seeds. With one seed
    there is no interval and the half-width is NaN.
    """
    grouped = sweep.groupby(["scheduler", "target_load"])[metric]
    table = grouped.agg(["mean", "std", "count"]).reset_index()
    t = stats.t.ppf((1 + level) / 2, table["count"] - 1)
    table["half_width"] = t * table["std"] / np.sqrt(table["count"])
    return table.drop(columns="std").rename(columns={"count": "n"})


def _schedulers(sweep: pd.DataFrame) -> list[str]:
    unknown = sorted(set(sweep["scheduler"]) - set(SERIES))
    if unknown:
        raise ValueError(f"no colour for {unknown}: add them to SERIES in plots.py")
    present = set(sweep["scheduler"])
    return [name for name in SERIES if name in present]


def _display_names(sweep: pd.DataFrame) -> dict[str, str]:
    pairs = sweep[["scheduler", "scheduler_name"]].drop_duplicates()
    return dict(zip(pairs["scheduler"], pairs["scheduler_name"], strict=True))


def _one_two_five(low: float, high: float) -> list[float]:
    ticks = [m * 10.0**e for e in range(-1, 7) for m in (1, 2, 5)]
    return [t for t in ticks if low <= t <= high]


def _style(ax: Axes) -> None:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED_INK)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _figure(title: str, subtitle: str) -> tuple[Figure, Axes]:
    fig = Figure(figsize=(8.5, 4.5), dpi=150, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    ax = fig.add_subplot()
    ax.set_title(subtitle, loc="left", fontsize=9, color=MUTED_INK)
    _style(ax)
    return fig, ax


def _legend(fig: Figure, sweep: pd.DataFrame) -> None:
    names = _display_names(sweep)
    handles = [
        Line2D(
            [],
            [],
            color=SERIES[s][0],
            marker=SERIES[s][1],
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            markeredgecolor="white",
        )
        for s in _schedulers(sweep)
    ]
    labels = [names[s] for s in _schedulers(sweep)]
    fig.legend(handles, labels, loc="outside right center", frameon=False, labelcolor=MUTED_INK)


def plot_vs_load(
    sweep: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    path: Path,
    *,
    floor: float,
    log_y: bool = False,
) -> None:
    """One line per scheduler of metric against target load, with confidence bands over seeds.

    floor is the smallest value the metric can take; bands stop there.
    """
    table = seed_stats(sweep, metric)
    n_seeds = sweep["seed"].nunique()
    fig, ax = _figure(
        title,
        f"Mean over {n_seeds} seeds; band: {LEVEL:.0%} t-interval over seeds",
    )
    for scheduler in _schedulers(sweep):
        rows = table[table["scheduler"] == scheduler].sort_values("target_load")
        colour, marker = SERIES[scheduler]
        x = rows["target_load"].to_numpy()
        mean = rows["mean"].to_numpy()
        half = rows["half_width"].to_numpy()
        # With few seeds that disagree a lot, a t-interval reaches below values the metric
        # can take; the band stops at the floor rather than draw impossible values.
        ax.fill_between(
            x, np.maximum(mean - half, floor), mean + half, color=colour, alpha=BAND_ALPHA, lw=0
        )
        ax.plot(
            x,
            mean,
            color=colour,
            marker=marker,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            markeredgecolor="white",
        )

    loads = sorted(sweep["target_load"].unique())
    ax.set_xticks(loads, [f"{load:g}" for load in loads])
    ax.set_xlabel("Target load", color=MUTED_INK)
    ax.set_ylabel(ylabel, color=MUTED_INK)
    if log_y:
        ax.set_yscale("log")
        ax.set_ylim(bottom=floor)
        low, high = ax.get_ylim()
        ax.yaxis.set_major_locator(FixedLocator(_one_two_five(low, high)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_locator(NullLocator())
    else:
        ax.set_ylim(bottom=floor)
    _legend(fig, sweep)
    fig.savefig(path)


def _records_path(row: pd.Series, runs_dir: Path) -> Path:
    config = RunConfig.from_dict({f.name: row[f.name] for f in fields(RunConfig)})
    return runs_dir / config.run_id / "records.parquet"


def _measured_records(
    sweep: pd.DataFrame, runs_dir: Path, load: float
) -> dict[str, list[pd.DataFrame]]:
    at_load = sweep[np.isclose(sweep["target_load"], load)]
    if at_load.empty:
        raise ValueError(f"the sweep has no runs at load {load:g}")
    measured: dict[str, list[pd.DataFrame]] = {}
    for scheduler in _schedulers(at_load):
        measured[scheduler] = []
        for _, row in at_load[at_load["scheduler"] == scheduler].iterrows():
            path = _records_path(row, runs_dir)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; cs sweep writes the job records")
            records = pd.read_parquet(
                path, columns=["arrival", "start", "end", "duration", "measured"]
            )
            measured[scheduler].append(records[records["measured"]])
    return measured


def pooled_slowdowns(sweep: pd.DataFrame, runs_dir: Path, load: float) -> dict[str, np.ndarray]:
    """Sorted bounded slowdowns of every measured job at load, pooled over seeds."""
    return {
        scheduler: np.sort(
            np.concatenate([add_job_metrics(part)["slowdown"].to_numpy() for part in parts])
        )
        for scheduler, parts in _measured_records(sweep, runs_dir, load).items()
    }


def longest_waits(sweep: pd.DataFrame, runs_dir: Path, load: float) -> pd.DataFrame:
    """Per scheduler, the 99.9th percentile and the largest wait of measured jobs at load."""
    rows = []
    for scheduler, parts in _measured_records(sweep, runs_dir, load).items():
        waits = np.concatenate([(part["start"] - part["arrival"]).to_numpy() for part in parts])
        rows.append(
            {
                "scheduler": scheduler,
                "p999_wait": float(np.percentile(waits, 99.9)),
                "max_wait": float(waits.max()),
            }
        )
    return pd.DataFrame(rows)


def plot_slowdown_cdf(sweep: pd.DataFrame, runs_dir: Path, load: float, path: Path) -> None:
    """Cumulative share of measured jobs at or below each bounded slowdown, at one load."""
    at_load = sweep[np.isclose(sweep["target_load"], load)]
    pooled = pooled_slowdowns(sweep, runs_dir, load)
    highest = max(float(values[-1]) for values in pooled.values())
    marks = _one_two_five(1.0, highest)
    grid = np.union1d(np.geomspace(1.0, highest, 400), marks)
    shares = {
        s: np.searchsorted(values, grid, side="right") / len(values) for s, values in pooled.items()
    }
    # Most jobs never wait, so every curve starts high; the axis starts at the lowest
    # starting point, rounded down, to give the part where curves differ the room.
    bottom = np.floor(min(float(share[0]) for share in shares.values()) * 10) / 10

    fig, ax = _figure(
        f"Bounded slowdown of every measured job at target load {load:g}",
        f"Jobs from {at_load['seed'].nunique()} seeds pooled; the y axis starts at {bottom:.0%}",
    )
    at_marks = [int(i) for i in np.searchsorted(grid, marks)]
    for scheduler, share in shares.items():
        colour, marker = SERIES[scheduler]
        ax.plot(
            grid,
            share,
            color=colour,
            marker=marker,
            markevery=at_marks,
            linewidth=LINE_WIDTH,
            markersize=MARKER_SIZE,
            markeredgecolor="white",
        )
    ax.set_xscale("log")
    ax.set_xlim(1.0, highest)
    ax.xaxis.set_major_locator(FixedLocator(marks))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(bottom, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Bounded slowdown (log scale)", color=MUTED_INK)
    ax.set_ylabel("Share of jobs at or below", color=MUTED_INK)
    _legend(fig, at_load)
    fig.savefig(path)


def _number(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """A markdown table with one header row; cells are already formatted."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _by_load(sweep: pd.DataFrame, metric: str, with_interval: bool) -> str:
    table = seed_stats(sweep, metric)
    names = _display_names(sweep)
    loads = sorted(sweep["target_load"].unique())
    rows = []
    for scheduler in _schedulers(sweep):
        cells = [names[scheduler]]
        for load in loads:
            hit = table[(table["scheduler"] == scheduler) & (table["target_load"] == load)]
            mean = float(hit["mean"].iloc[0])
            half = float(hit["half_width"].iloc[0])
            cell = _number(mean)
            if with_interval and not np.isnan(half):
                cell += f" ± {_number(half)}"
            cells.append(cell)
        rows.append(cells)
    return markdown_table(["Scheduler"] + [f"load {load:g}" for load in loads], rows)


def _oracle_gain_kept(sweep: pd.DataFrame) -> str | None:
    present = set(sweep["scheduler"])
    pairs = [(p, o) for p, o in PREDICTED_PAIRS.items() if {p, o, BASELINE} <= present]
    if not pairs:
        return None
    means = sweep.groupby(["scheduler", "target_load"])["mean_jct"].mean()
    names = _display_names(sweep)
    loads = sorted(sweep["target_load"].unique())
    rows = []
    for predicted, oracle in pairs:
        cells = [names[predicted]]
        for load in loads:
            gain = means[(BASELINE, load)] - means[(oracle, load)]
            kept = means[(BASELINE, load)] - means[(predicted, load)]
            cells.append(f"{kept / gain:.0%}" if gain > 0 else "n/a")
        rows.append(cells)
    return markdown_table(["Scheduler", *(f"load {load:g}" for load in loads)], rows)


def _per_slice(sweep: pd.DataFrame, metric: str, load: float) -> str:
    at_load = sweep[np.isclose(sweep["target_load"], load)]
    names = _display_names(sweep)
    starts = at_load.groupby("seed")["slice_start"].first().sort_index()
    header = [
        f"seed {seed} (day {start // DAY}, {start % DAY // HOUR:02d}:00)"
        for seed, start in starts.items()
    ]
    values = at_load.pivot_table(index="scheduler", columns="seed", values=metric)
    rows = [
        [names[s], *(_number(float(values.loc[s, seed])) for seed in starts.index)]
        for s in _schedulers(at_load)
    ]
    return markdown_table(["Scheduler", *header], rows)


def results_table(
    sweep: pd.DataFrame, detail_load: float, waits: pd.DataFrame | None = None
) -> str:
    """Markdown tables of the sweep: key metrics against load, and every metric at one load.

    waits, from longest_waits at detail_load, adds a table of the longest waits.
    """
    seeds = sorted(sweep["seed"].unique())
    loads = sorted(sweep["target_load"].unique())
    t = float(stats.t.ppf((1 + LEVEL) / 2, len(seeds) - 1)) if len(seeds) > 1 else float("nan")
    names = _display_names(sweep)

    at_load = sweep[np.isclose(sweep["target_load"], detail_load)]
    means = at_load.groupby("scheduler")[list(AT_LOAD_COLUMNS)].mean()
    detail = [
        [names[s]] + [_number(float(v)) for v in means.loc[s].to_numpy(dtype=np.float64)]
        for s in _schedulers(at_load)
    ]
    achieved = sweep.groupby("target_load")["cpu_utilization"].mean()
    kept = _oracle_gain_kept(sweep)
    kept_section = (
        []
        if kept is None
        else [
            "## Share of the oracle's gain kept with predicted durations",
            "(FIFO mean JCT minus the predicted version's) divided by (FIFO minus the oracle "
            "version's), using means over seeds. Above 100% means the predicted version beat its "
            "oracle on mean JCT.",
            kept,
        ]
    )
    waits_section = (
        []
        if waits is None
        else [
            f"## Longest waits at target load {detail_load:g}",
            "Waits of every measured job, pooled over seeds. A mean hides starvation: a scheduler "
            "can keep the average wait short and still hold a few jobs back for a long time.",
            markdown_table(
                ["Scheduler", "p99.9 wait (s)", "longest wait (s)"],
                [
                    [names[str(scheduler)], _number(float(p999)), _number(float(longest))]
                    for scheduler, p999, longest in zip(
                        waits["scheduler"],
                        waits["p999_wait"].to_numpy(dtype=np.float64),
                        waits["max_wait"].to_numpy(dtype=np.float64),
                        strict=True,
                    )
                ],
            ),
        ]
    )

    sections = [
        "# Sweep results",
        f"Generated by `cs plots` from results/sweep.parquet: {len(sweep)} runs, "
        f"{sweep['scheduler'].nunique()} schedulers, target loads "
        f"{', '.join(f'{load:g}' for load in loads)}, seeds {', '.join(map(str, seeds))}.",
        "Each cell is the mean over seeds. Each seed is a different slice of the test days, and "
        f"± is the half-width of a {LEVEL:.0%} t-interval over seeds "
        f"(n = {len(seeds)}, t = {t:.2f}), so it shows how much results change between slices.",
        "## Mean job completion time (s)",
        _by_load(sweep, "mean_jct", with_interval=True),
        *kept_section,
        "## Mean wait (s)",
        _by_load(sweep, "mean_wait", with_interval=True),
        "## p95 bounded slowdown",
        _by_load(sweep, "p95_slowdown", with_interval=True),
        f"## Every metric at target load {detail_load:g} (mean over seeds)",
        "Decision times are wall-clock times on the machine that ran the sweep. Runs made at "
        "different times or power states (battery or mains) can differ by a few times, so compare "
        "decision times only by order of magnitude.",
        markdown_table(["Scheduler", *AT_LOAD_COLUMNS.values()], detail),
        f"## Mean job completion time (s) on each slice at target load {detail_load:g}",
        "The ± in the tables above mixes how much busier one slice is than another with how the "
        "schedulers compare. This table shows each slice apart, so they can be compared slice by "
        "slice.",
        _per_slice(sweep, "mean_jct", detail_load),
        *waits_section,
        "## Target load and achieved CPU utilisation",
        "Achieved utilisation counts busy time inside the measured window only; work of jobs "
        "that run past the window's end is offered but not counted.",
        markdown_table(
            ["", *(f"load {load:g}" for load in loads)],
            [["achieved (mean over runs)", *(f"{achieved[load]:.2f}" for load in loads)]],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def make_plots(sweep_path: Path, runs_dir: Path, out_dir: Path, cdf_load: float = 0.9) -> None:
    """Write the sweep figures and results table into out_dir."""
    sweep = pd.read_parquet(sweep_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    jct = out_dir / "jct_vs_load.png"
    plot_vs_load(
        sweep, "mean_jct", "Mean job completion time against load", "Mean JCT (s)", jct, floor=0.0
    )
    slowdown = out_dir / "p95_slowdown_vs_load.png"
    plot_vs_load(
        sweep,
        "p95_slowdown",
        "95th percentile bounded slowdown against load",
        "p95 bounded slowdown (log scale)",
        slowdown,
        floor=1.0,
        log_y=True,
    )
    cdf = out_dir / f"slowdown_cdf_load{cdf_load:g}.png"
    plot_slowdown_cdf(sweep, runs_dir, cdf_load, cdf)
    table = out_dir / "sweep_results.md"
    waits = longest_waits(sweep, runs_dir, cdf_load)
    table.write_text(results_table(sweep, cdf_load, waits), encoding="utf-8")
    for path in (jct, slowdown, cdf, table):
        log.info("wrote %s", path)
