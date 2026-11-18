#!/usr/bin/env python3
"""Train offense or defense under a chosen regime."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for training.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed namespace with ``regime``, ``side``, ``seed``, and ``config``.
    """
    parser = argparse.ArgumentParser(
        description="Train a Hoops PPO agent under a self-play regime.",
    )
    parser.add_argument(
        "--regime",
        type=str,
        required=True,
        choices=["scripted", "self_play", "uniform_pool", "pfsp"],
        help="Training regime.",
    )
    parser.add_argument(
        "--side",
        type=str,
        required=True,
        choices=["offense", "defense"],
        help="Learning side.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point: load config and dispatch to the selected regime.

    TODO: Load YAML config, set seed, call the matching ``train_*`` function
    from ``hoops.training.regimes``, and write run metadata.
    """
    args = parse_args(argv)
    _ = args  # regime / side / seed / config available once implemented
    # TODO: implement training dispatch
    raise SystemExit("TODO: implement training entry point")


if __name__ == "__main__":
    main()
