"""Command-line entry point: `cs <command>`."""

import argparse
import logging
from importlib.metadata import version
from pathlib import Path

from clustersched.trace import alibaba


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
    return parser


def run_data(args: argparse.Namespace) -> None:
    alibaba.download(args.raw_dir)
    alibaba.build(args.raw_dir, args.out_dir)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested command."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.run(args)
    return 0
