"""Every scheduler and the CP-SAT bound on the same small instances cut from the test days."""

import functools
import json
import logging
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from clustersched.experiments.plots import markdown_table
from clustersched.experiments.run import SCHEDULERS, RunConfig, predicted_estimator
from clustersched.opt.cpsat_bound import solve_bound
from clustersched.sim.cluster import EPS, Cluster
from clustersched.sim.engine import simulate
from clustersched.sim.job import jobs_from_frame
from clustersched.trace.slicing import DAY, load_split, select_days

log = logging.getLogger(__name__)

TASK_COLUMNS = ["task_id", "arrival", "duration", "cpu", "mem"]
TABLE = "optimality_gap.parquet"
REPORT = "optimality_gap.md"


@dataclass(frozen=True)
class InstanceSize:
    jobs: int
    machines: int

    @property
    def label(self) -> str:
        return f"{self.jobs} jobs, {self.machines} machines"


@dataclass(frozen=True)
class GapConfig:
    """The instances and solver settings; see configs/optimality_gap.yaml."""

    schedulers: list[str]
    sizes: list[InstanceSize]
    instances: int
    machine_cpu: float
    time_limit: float
    workers: int
    seed: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "GapConfig":
        config = cls(
            schedulers=[str(name) for name in raw["schedulers"]],
            sizes=[InstanceSize(int(size["jobs"]), int(size["machines"])) for size in raw["sizes"]],
            instances=int(raw["instances"]),
            machine_cpu=float(raw["machine_cpu"]),
            time_limit=float(raw["time_limit"]),
            workers=int(raw["workers"]),
            seed=int(raw["seed"]),
        )
        unknown = set(config.schedulers) - set(SCHEDULERS)
        if unknown:
            raise ValueError(f"unknown schedulers {sorted(unknown)}; one of {sorted(SCHEDULERS)}")
        if not config.sizes or any(size.jobs < 1 or size.machines < 1 for size in config.sizes):
            raise ValueError("give at least one size, each with at least one job and machine")
        if config.instances < 1 or config.workers < 1:
            raise ValueError("instances and workers must be at least 1")
        if config.machine_cpu <= 0 or config.time_limit <= 0:
            raise ValueError("machine_cpu and time_limit must be positive")
        return config


def load_gap_config(path: Path) -> GapConfig:
    return GapConfig.from_dict(yaml.safe_load(path.read_text()))


def sample_instances(
    tasks: pd.DataFrame,
    n_jobs: int,
    count: int,
    machine_cpu: float,
    machine_mem: float,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    """count runs of n_jobs consecutive tasks, no task in two runs, every task fitting a machine.

    tasks must be in arrival order. Each instance numbers its jobs from 0 and starts at time 0.
    """
    # Drawing whole blocks from back-to-back cuts keeps instances apart; skipping a block with a
    # task too large for a machine, instead of dropping the task, keeps each instance a true run
    # of consecutive tasks.
    blocks = len(tasks) // n_jobs
    fits = (tasks["cpu"] <= machine_cpu + EPS) & (tasks["mem"] <= machine_mem + EPS)
    usable = fits.to_numpy()[: blocks * n_jobs].reshape(blocks, n_jobs).all(axis=1)
    candidates = np.flatnonzero(usable)
    if len(candidates) < count:
        raise ValueError(
            f"only {len(candidates)} blocks of {n_jobs} tasks fit the machines; {count} needed"
        )
    instances = []
    for block in np.sort(rng.choice(candidates, size=count, replace=False)):
        part = tasks.iloc[block * n_jobs : (block + 1) * n_jobs].reset_index(drop=True)
        part = part.assign(arrival=part["arrival"] - part["arrival"].min())
        part.insert(0, "job_id", np.arange(n_jobs, dtype=np.int64))
        instances.append(part)
    return instances


def run_instance(
    frame: pd.DataFrame,
    size: InstanceSize,
    config: GapConfig,
    base: RunConfig,
    machine_mem: float,
    processed_dir: Path,
) -> list[dict[str, Any]]:
    """Solve the bound for one instance and simulate every scheduler on it; one row per scheduler.

    JCT columns are means over the instance's jobs, so the bound's total is divided by the count.
    """
    jobs = jobs_from_frame(frame)
    bound = solve_bound(
        jobs,
        size.machines,
        config.machine_cpu,
        machine_mem,
        config.time_limit,
        config.workers,
        config.seed,
    )
    bound_jct = bound.bound / len(jobs)
    instance = {
        "jobs": size.jobs,
        "machines": size.machines,
        "first_task_id": int(frame["task_id"].iloc[0]),
        "status": bound.status,
        "solve_seconds": bound.solve_seconds,
        "no_wait_jct": float(frame["duration"].mean()),
        "bound_jct": bound_jct,
        "best_jct": bound.best / len(jobs),
    }
    predicted = functools.cache(lambda: predicted_estimator(frame, processed_dir))
    rows = []
    for name in config.schedulers:
        scheduler = SCHEDULERS[name](replace(base, scheduler=name), predicted)
        cluster = Cluster(size.machines, config.machine_cpu, machine_mem)
        records = simulate(jobs, cluster, scheduler).records
        mean_jct = float((records["end"] - records["arrival"]).mean())
        rows.append(
            {
                **instance,
                "scheduler": name,
                "scheduler_name": scheduler.name,
                "mean_jct": mean_jct,
                "gap": mean_jct / bound_jct - 1,
            }
        )
    return rows


def optimality_gap(
    config: GapConfig, base: RunConfig, processed_dir: Path, split_path: Path, out_dir: Path
) -> pd.DataFrame:
    """Run every size's instances, then write optimality_gap.parquet and .md into out_dir."""
    machines = json.loads((processed_dir / "machines.json").read_text())
    # Memory shrinks by the same share as CPU, so a small machine keeps a trace machine's balance
    # between the two.
    machine_mem = machines["mem"] * config.machine_cpu / machines["cpu"]
    test_days = load_split(split_path)["test"]
    tasks = pd.read_parquet(
        processed_dir / "tasks.parquet",
        columns=TASK_COLUMNS,
        filters=[
            ("arrival", ">=", min(test_days) * DAY),
            ("arrival", "<", (max(test_days) + 1) * DAY),
        ],
    )
    tasks = select_days(tasks, test_days).sort_values(["arrival", "task_id"], kind="stable")

    rows: list[dict[str, Any]] = []
    for size in config.sizes:
        # A stream per size, so adding or removing a size leaves the other sizes' instances alone.
        rng = np.random.default_rng([config.seed, size.jobs, size.machines])
        instances = sample_instances(
            tasks, size.jobs, config.instances, config.machine_cpu, machine_mem, rng
        )
        for index, frame in enumerate(instances):
            instance_rows = run_instance(frame, size, config, base, machine_mem, processed_dir)
            rows += [{**row, "instance": index} for row in instance_rows]
            first = instance_rows[0]
            log.info(
                "%s, instance %d/%d: %s after %.0f s, bound mean JCT %.1f s, best %.1f s",
                size.label,
                index + 1,
                len(instances),
                first["status"],
                first["solve_seconds"],
                first["bound_jct"],
                first["best_jct"],
            )

    table = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_dir / TABLE, index=False)
    report = gap_report(table, config, machine_mem, machines["cpu"])
    (out_dir / REPORT).write_text(report, encoding="utf-8")
    log.info("wrote %s and %s", out_dir / TABLE, out_dir / REPORT)
    return table


def gap_report(table: pd.DataFrame, config: GapConfig, machine_mem: float, trace_cpu: float) -> str:
    """Markdown summary of the gaps, the solver's status, and every instance."""
    names = dict(zip(table["scheduler"], table["scheduler_name"], strict=False))
    schedulers = list(dict.fromkeys(table["scheduler"]))
    sizes = list(dict.fromkeys(zip(table["jobs"], table["machines"], strict=True)))
    instances = table.drop_duplicates(["jobs", "machines", "instance"])

    def at(size: tuple[int, int], frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame["jobs"] == size[0]) & (frame["machines"] == size[1])]

    def labelled(size: tuple[int, int]) -> str:
        return InstanceSize(*size).label

    summary_rows = [
        ["CP-SAT best schedule"]
        + [
            _mean_and_worst(at(size, instances)["best_jct"] / at(size, instances)["bound_jct"] - 1)
            for size in sizes
        ]
    ]
    for name in schedulers:
        of_scheduler = table[table["scheduler"] == name]
        summary_rows.append(
            [names[name]] + [_mean_and_worst(at(size, of_scheduler)["gap"]) for size in sizes]
        )

    solver_rows = []
    for size in sizes:
        of_size = at(size, instances)
        statuses = of_size["status"].value_counts()
        waited = at(size, table)["mean_jct"] > at(size, table)["no_wait_jct"] + EPS
        no_wait = int((~waited).groupby(at(size, table)["instance"]).all().sum())
        solver_rows.append(
            [
                labelled(size),
                str(len(of_size)),
                str(int(statuses.get("OPTIMAL", 0))),
                str(int(statuses.get("FEASIBLE", 0))),
                str(len(of_size) - int(statuses.get("OPTIMAL", 0) + statuses.get("FEASIBLE", 0))),
                f"{of_size['solve_seconds'].median():.1f}",
                str(no_wait),
            ]
        )

    sections = [
        "# Gap to the CP-SAT bound on small instances",
        f"Generated by `cs optimality-gap` from results/{TABLE}. Each instance is a run of "
        "consecutive test-day tasks with their trace arrival times, shifted to start at 0. "
        f"Machines have {config.machine_cpu:g} cores and {machine_mem:.4f} memory, the same share "
        f"({config.machine_cpu / trace_cpu:.3f}) of a trace machine for both: small enough that a "
        "few dozen jobs compete for room. Runs holding a task too large for one machine are "
        f"skipped. {config.instances} instances per size, drawn with seed {config.seed}; no "
        "task is in two instances.",
        f"CP-SAT (OR-Tools {version('ortools')}) minimises total JCT, searching for at most "
        f"{config.time_limit:g} s with {config.workers} workers per instance. Its objective bound "
        "is at most the total JCT of every valid schedule, so no scheduler can beat it, whether or "
        "not the search finished. OPTIMAL means CP-SAT proved its best schedule optimal, so the "
        "bound is the optimum. FEASIBLE means it stopped at the time limit: the optimum lies "
        "between the bound and its best schedule, so a scheduler's gap to the optimum is between "
        "its gap to that schedule and its gap to the bound. With more than one worker the "
        "search is not repeatable, so FEASIBLE rows can change a little between runs.",
        "Gap is a scheduler's mean JCT divided by the bound's mean JCT, minus 1.",
        "## Mean gap to the bound, worst instance in brackets",
        markdown_table(["Scheduler", *(labelled(size) for size in sizes)], summary_rows),
        "## Solver status",
        "No-wait instances are those where every scheduler started every job on arrival, so every "
        "gap there is 0.",
        markdown_table(
            [
                "Size",
                "instances",
                "OPTIMAL",
                "FEASIBLE",
                "no schedule found",
                "median solve time (s)",
                "no-wait instances",
            ],
            solver_rows,
        ),
    ]
    for size in sizes:
        of_size = at(size, table)
        rows = []
        for index, frame in of_size.groupby("instance", sort=True):
            first = frame.iloc[0]
            gaps = frame.set_index("scheduler")["gap"]
            rows.append(
                [
                    str(index),
                    str(int(first["first_task_id"])),
                    str(first["status"]),
                    f"{first['solve_seconds']:.1f}",
                    f"{first['no_wait_jct']:.1f}",
                    f"{first['bound_jct']:.1f}",
                    _jct(float(first["best_jct"])),
                    *(_percent(float(gaps[name])) for name in schedulers),
                ]
            )
        sections += [
            f"## Every instance: {labelled(size)}",
            "Mean JCT in seconds for the no-wait case (every job starting on arrival), the bound "
            "and CP-SAT's best schedule, then each scheduler's gap to the bound.",
            markdown_table(
                [
                    "Instance",
                    "first task_id",
                    "status",
                    "solve (s)",
                    "no-wait",
                    "bound",
                    "CP-SAT best",
                    *(names[name] for name in schedulers),
                ],
                rows,
            ),
        ]
    return "\n\n".join(sections) + "\n"


def _percent(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{100 * value:.1f}%"


def _jct(value: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.1f}"


def _mean_and_worst(gaps: pd.Series) -> str:
    if gaps.isna().all():
        return "n/a"
    return f"{_percent(float(gaps.mean()))} ({_percent(float(gaps.max()))})"
