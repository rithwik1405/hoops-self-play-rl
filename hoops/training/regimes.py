"""Training regime entry points: scripted, self-play, uniform pool, PFSP."""

from __future__ import annotations

from typing import Any


def train_vs_scripted(config: dict[str, Any], side: str, seed: int) -> dict[str, Any]:
    """Train one side against a fixed scripted opponent.

    Args:
        config: Merged hyperparameter / env / logging config.
        side: ``\"offense\"`` or ``\"defense\"`` — the learning side.
        seed: Run seed.

    Returns:
        Dict with paths to checkpoints, logs, and summary metrics.
    """
    raise NotImplementedError


def train_self_play(config: dict[str, Any], side: str, seed: int) -> dict[str, Any]:
    """Train via plain self-play (latest checkpoint as the opponent).

    Args:
        config: Merged hyperparameter / env / logging config.
        side: Primary side whose metrics are logged (both sides may update).
        seed: Run seed.

    Returns:
        Dict with paths to checkpoints, logs, and summary metrics.
    """
    raise NotImplementedError


def train_uniform_pool(config: dict[str, Any], side: str, seed: int) -> dict[str, Any]:
    """Train against opponents sampled uniformly from a growing pool.

    Args:
        config: Merged hyperparameter / env / logging config.
        side: Learning side.
        seed: Run seed.

    Returns:
        Dict with paths to checkpoints, logs, and summary metrics.
    """
    raise NotImplementedError


def train_pfsp(config: dict[str, Any], side: str, seed: int) -> dict[str, Any]:
    """Train with Prioritized Fictitious Self-Play opponent sampling.

    Args:
        config: Merged hyperparameter / env / logging config.
        side: Learning side.
        seed: Run seed.

    Returns:
        Dict with paths to checkpoints, logs, and summary metrics.
    """
    raise NotImplementedError
