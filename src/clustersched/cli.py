"""Command-line entry point: `cs <command>`."""

import argparse
from importlib.metadata import version


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cs",
        description="Simulate and compare cluster schedulers on trace-driven workloads.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('cluster-sched')}"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the requested command."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
