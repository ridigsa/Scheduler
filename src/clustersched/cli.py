"""Command-line entry point: `cs <command>`."""

import argparse
import logging
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from clustersched.trace import alibaba, synthetic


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
    return parser


def run_data(args: argparse.Namespace) -> None:
    alibaba.download(args.raw_dir)
    alibaba.build(args.raw_dir, args.out_dir)


def run_fit_synthetic(args: argparse.Namespace) -> None:
    columns = ["arrival", "duration", "cpu", "mem", "instance_num"]
    tasks = pd.read_parquet(args.tasks, columns=columns)
    synthetic.save_params(synthetic.fit(tasks), args.out)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.run(args)
    return 0
