"""Behavior cloning from scripted demonstrations."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from hoops.agents.ppo import CategoricalActorCritic


def collect_scripted_demos(
    env: Any,
    offense_policy: Any,
    defense_policy: Any,
    *,
    n_possessions: int,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Roll out scripted agents and record observation-action pairs.

    Args:
        env: Parallel Hoops environment (or single-side wrapper).
        offense_policy: Policy with ``act(obs) -> int`` for offense.
        defense_policy: Policy with ``act(obs) -> int`` for defense.
        n_possessions: Number of possessions / episodes to record.
        seed: Optional RNG seed for the collection run.

    Returns:
        Dict with per-side arrays, e.g. ``offense_obs``, ``offense_actions``,
        ``defense_obs``, ``defense_actions``.
    """
    raise NotImplementedError


def train_behavior_cloning(
    model: CategoricalActorCritic | nn.Module,
    demos: dict[str, np.ndarray],
    *,
    side: str,
    n_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: torch.device | str = "cpu",
) -> dict[str, float]:
    """Supervise a categorical policy on scripted demonstration actions.

    Args:
        model: Policy (or actor-critic) to train; uses categorical logits.
        demos: Output of ``collect_scripted_demos``.
        side: ``\"offense\"`` or ``\"defense\"`` — selects which demo arrays
            to use.
        n_epochs: Number of training epochs.
        batch_size: Minibatch size.
        lr: Learning rate.
        device: Torch device.

    Returns:
        Dict of training metrics (e.g. final cross-entropy loss, accuracy).
    """
    raise NotImplementedError
