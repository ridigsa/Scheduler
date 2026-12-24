"""Command-line entry point: `cs <command>`."""

import argparse
import logging
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from clustersched.experiments import optimality_gap, plots, replay, run, sweep
from clustersched.predict import duration_model
from clustersched.sim import perf
from clustersched.trace import alibaba, summary, synthetic


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cs",
        description="Simulate and compare cluster schedulers on trace-driven workloads.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('cluster-sched')}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    data = commands.add_parser(
        "data", help="download the Alibaba 2018 batch trace and build the task table"
    )
    data.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    data.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    data.set_defaults(run=run_data)

    fit = commands.add_parser(
        "fit-synthetic", help="fit synthetic workload parameters to the processed trace"
    )
    fit.add_argument("--tasks", type=Path, default=Path("data/processed/tasks.parquet"))
    fit.add_argument("--out", type=Path, default=Path("configs/synthetic.yaml"))
    fit.set_defaults(run=run_fit_synthetic)

    summarize = commands.add_parser(
        "summarize-data", help="write results/data_summary.md and the arrivals plot"
    )
    summarize.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    summarize.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    summarize.add_argument("--results-dir", type=Path, default=Path("results"))
    summarize.set_defaults(run=run_summarize_data)

    sim_perf = commands.add_parser(
        "sim-perf", help="measure simulator throughput and write results/sim_perf.md"
    )
    sim_perf.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    sim_perf.add_argument("--results-dir", type=Path, default=Path("results"))
    sim_perf.set_defaults(run=run_sim_perf)

    one_run = commands.add_parser(
        "run", help="simulate one scheduler on one sampled test slice and write results/runs/"
    )
    one_run.add_argument("--config", type=Path, default=Path("configs/run.yaml"))
    one_run.add_argument("--scheduler", choices=sorted(run.SCHEDULERS))
    one_run.add_argument("--load", type=float, help="target load, replacing the config's")
    one_run.add_argument("--seed", type=int, help="slice seed, replacing the config's")
    one_run.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    one_run.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    one_run.add_argument("--out-dir", type=Path, default=Path("results/runs"))
    one_run.set_defaults(run=run_one)

    load_sweep = commands.add_parser(
        "sweep", help="run every scheduler, load and seed and write results/sweep.parquet"
    )
    load_sweep.add_argument("--config", type=Path, default=Path("configs/run.yaml"))
    load_sweep.add_argument("--sweep", type=Path, default=Path("configs/sweep.yaml"))
    load_sweep.add_argument("--workers", type=int, help="runs at once, replacing the sweep's")
    load_sweep.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    load_sweep.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    load_sweep.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    load_sweep.add_argument("--out", type=Path, default=Path("results/sweep.parquet"))
    load_sweep.set_defaults(run=run_sweep)

    make_plots = commands.add_parser(
        "plots", help="draw the sweep figures and write results/sweep_results.md"
    )
    make_plots.add_argument("--sweep", type=Path, default=Path("results/sweep.parquet"))
    make_plots.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    make_plots.add_argument("--out-dir", type=Path, default=Path("results"))
    make_plots.add_argument(
        "--cdf-load", type=float, default=0.9, help="target load of the slowdown CDF"
    )
    make_plots.set_defaults(run=run_plots)

    predictor = commands.add_parser(
        "train-predictor", help="tune and train the duration model and write results/predictor.md"
    )
    predictor.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    predictor.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    predictor.add_argument("--model", type=Path, default=Path("models/duration_lgbm.txt"))
    predictor.add_argument("--report", type=Path, default=Path("results/predictor.md"))
    predictor.add_argument("--threads", type=int, default=6, help="LightGBM threads")
    predictor.set_defaults(run=run_train_predictor)

    predict = commands.add_parser(
        "predict-durations",
        help="write the saved model's predicted duration for every test-day task",
    )
    predict.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    predict.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    predict.add_argument("--model", type=Path, default=Path("models/duration_lgbm.txt"))
    predict.add_argument("--out", type=Path, default=Path("data/processed") / run.PREDICTIONS)
    predict.add_argument("--threads", type=int, default=6, help="LightGBM threads")
    predict.set_defaults(run=run_predict_durations)

    gap = commands.add_parser(
        "optimality-gap",
        help="run every scheduler and the CP-SAT bound on small test-day instances and write "
        "results/optimality_gap.md",
    )
    gap.add_argument("--config", type=Path, default=Path("configs/run.yaml"))
    gap.add_argument("--gap", type=Path, default=Path("configs/optimality_gap.yaml"))
    gap.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    gap.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    gap.add_argument("--out-dir", type=Path, default=Path("results"))
    gap.set_defaults(run=run_optimality_gap)

    export = commands.add_parser(
        "export-replay", help="write half an hour of two runs to viewer/replay.json"
    )
    export.add_argument("--config", type=Path, default=Path("configs/run.yaml"))
    export.add_argument("--replay", type=Path, default=Path("configs/replay.yaml"))
    export.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    export.add_argument("--split", type=Path, default=Path("configs/split.yaml"))
    export.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    export.add_argument("--out", type=Path, default=Path("viewer/replay.json"))
    export.set_defaults(run=run_export_replay)
    return parser


def run_data(args: argparse.Namespace) -> None:
    alibaba.download(args.raw_dir)
    alibaba.build(args.raw_dir, args.out_dir)


def run_fit_synthetic(args: argparse.Namespace) -> None:
    columns = ["arrival", "duration", "cpu", "mem", "instance_num"]
    tasks = pd.read_parquet(args.tasks, columns=columns)
    synthetic.save_params(synthetic.fit(tasks), args.out)


def run_summarize_data(args: argparse.Namespace) -> None:
    summary.write_summary(args.processed_dir, args.split, args.results_dir)


def run_sim_perf(args: argparse.Namespace) -> None:
    perf.measure(args.processed_dir, args.results_dir)


def run_one(args: argparse.Namespace) -> None:
    config = run.load_config(
        args.config, scheduler=args.scheduler, target_load=args.load, seed=args.seed
    )
    run.run(config, args.processed_dir, args.split, args.out_dir)


def run_sweep(args: argparse.Namespace) -> None:
    grid = sweep.load_sweep(args.sweep)
    if args.workers is not None:
        grid = replace(grid, workers=args.workers)
    sweep.sweep(
        run.load_config(args.config), grid, args.processed_dir, args.split, args.runs_dir, args.out
    )


def run_plots(args: argparse.Namespace) -> None:
    plots.make_plots(args.sweep, args.runs_dir, args.out_dir, args.cdf_load)


def run_train_predictor(args: argparse.Namespace) -> None:
    duration_model.train_predictor(
        args.processed_dir, args.split, args.model, args.report, args.threads
    )


def run_predict_durations(args: argparse.Namespace) -> None:
    duration_model.predict_durations(
        args.processed_dir, args.split, args.model, args.out, args.threads
    )


def run_optimality_gap(args: argparse.Namespace) -> None:
    optimality_gap.optimality_gap(
        optimality_gap.load_gap_config(args.gap),
        run.load_config(args.config),
        args.processed_dir,
        args.split,
        args.out_dir,
    )


def run_export_replay(args: argparse.Namespace) -> None:
    replay.export_replay(
        run.load_config(args.config),
        replay.load_replay_config(args.replay),
        args.processed_dir,
        args.split,
        args.runs_dir,
        args.out,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.run(args)
    return 0
