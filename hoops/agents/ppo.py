"""Categorical actor-critic PPO stubs (separate offense / defense policies)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class CategoricalActorCritic(nn.Module):
    """Shared trunk with a categorical policy head and a value head."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
    ) -> None:
        """Build network modules (weights unused until implemented).

        Args:
            obs_dim: Flat observation dimension.
            action_dim: Number of discrete actions (18 offense / 11 defense).
            hidden_sizes: MLP hidden layer widths.
        """
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        """Compute action logits and state value.

        Args:
            obs: Batch of observations, shape ``(B, obs_dim)``.

        Returns:
            ``(logits, values)`` with shapes ``(B, action_dim)`` and ``(B,)``.
        """
        raise NotImplementedError

    def act(
        self,
        obs: np.ndarray | Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Sample (or greedily select) an action and return log-prob / value.

        Args:
            obs: Single observation vector.
            deterministic: If True, take ``argmax`` over logits.

        Returns:
            ``(action, log_prob, value)``.
        """
        raise NotImplementedError


class RolloutBuffer:
    """Stores on-policy transitions for one PPO update."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        """Allocate storage for a fixed-length rollout.

        Args:
            capacity: Maximum number of steps to store.
            obs_dim: Observation vector size.
        """
        raise NotImplementedError

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
    ) -> None:
        """Append one transition.

        Args:
            obs: Observation at this step.
            action: Discrete action taken.
            reward: Scalar reward.
            done: True if episode ended (terminated or truncated).
            log_prob: Log-probability of ``action`` under the policy.
            value: Critic value estimate at this step.
        """
        raise NotImplementedError

    def clear(self) -> None:
        """Reset the buffer to empty."""
        raise NotImplementedError

    def as_tensors(self, device: torch.device | str = "cpu") -> dict[str, Tensor]:
        """Return stored fields as a dict of tensors on ``device``.

        Args:
            device: Torch device for the returned tensors.

        Returns:
            Dict with keys such as ``obs``, ``actions``, ``rewards``,
            ``dones``, ``log_probs``, ``values``.
        """
        raise NotImplementedError


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    next_value: float | Tensor,
    *,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Compute Generalized Advantage Estimation and returns.

    Args:
        rewards: Shape ``(T,)`` rewards.
        values: Shape ``(T,)`` value estimates for each step.
        dones: Shape ``(T,)`` done flags (1.0 if episode ended).
        next_value: Bootstrap value after the last step.
        gamma: Discount factor.
        gae_lambda: GAE lambda.

    Returns:
        ``(advantages, returns)`` each of shape ``(T,)``.
    """
    raise NotImplementedError


def ppo_update(
    model: CategoricalActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict[str, Tensor],
    *,
    clip_coef: float = 0.2,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    n_epochs: int = 4,
    minibatch_size: int = 64,
) -> dict[str, float]:
    """Run one PPO update over a rollout batch.

    Args:
        model: Actor-critic to update.
        optimizer: Optimizer for ``model`` parameters.
        batch: Tensors including ``obs``, ``actions``, ``old_log_probs``,
            ``advantages``, ``returns``.
        clip_coef: PPO clipping epsilon.
        entropy_coef: Entropy bonus coefficient.
        value_coef: Value loss coefficient.
        max_grad_norm: Gradient clipping norm.
        n_epochs: Number of passes over the batch.
        minibatch_size: Minibatch size per update step.

    Returns:
        Dict of scalar training metrics (policy loss, value loss, entropy, …).
    """
    raise NotImplementedError
