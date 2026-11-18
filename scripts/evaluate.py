#!/usr/bin/env python3
"""Evaluate trained or scripted policies (round-robin and metrics)."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for evaluation.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed namespace with checkpoint paths, config, and eval settings.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate Hoops policies and write metrics / plots.",
    )
    parser.add_argument(
        "--offense",
        type=Path,
        nargs="*",
        default=[],
        help="Offense checkpoint paths (empty = scripted).",
    )
    parser.add_argument(
        "--defense",
        type=Path,
        nargs="*",
        default=[],
        help="Defense checkpoint paths (empty = scripted).",
    )
    parser.add_argument(
        "--n-possessions",
        type=int,
        default=100,
        help="Possessions per matchup.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Evaluation seed.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/eval"),
        help="Directory for metrics and plots.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point: load policies and run round-robin evaluation.

    TODO: Load config and checkpoints (or scripted policies), call
    ``run_round_robin``, compute metrics, and write plots under ``--out-dir``.
    """
    args = parse_args(argv)
    _ = args
    # TODO: implement evaluation dispatch
    raise SystemExit("TODO: implement evaluation entry point")


if __name__ == "__main__":
    main()
