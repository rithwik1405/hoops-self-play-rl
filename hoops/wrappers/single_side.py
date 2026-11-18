"""Expose one side of the parallel env as a single-agent Gymnasium env."""

from __future__ import annotations

from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from pettingzoo.utils.env import ParallelEnv


class OpponentPolicy(Protocol):
    """Minimal interface for the frozen opponent used by ``SingleSideEnv``."""

    def act(self, obs: np.ndarray) -> int:
        """Return a discrete action for the opponent side."""
        ...


class SingleSideEnv(gym.Env):
    """Gymnasium env that trains one side while the other is scripted/frozen.

    The learner sees only its own observation and action space. At each step
    the wrapper queries ``opponent_policy`` for the other agent's action and
    forwards both actions to the underlying ``ParallelEnv``.
    """

    metadata: dict[str, Any] = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        parallel_env: ParallelEnv,
        side: str,
        opponent_policy: OpponentPolicy,
    ) -> None:
        """Wrap a parallel Hoops env for single-side training.

        Args:
            parallel_env: Instantiated ``HoopsEnv`` (or compatible ParallelEnv).
            side: ``\"offense\"`` or ``\"defense\"`` (maps to ``offense_0`` /
                ``defense_0``).
            opponent_policy: Policy providing actions for the other side.
        """
        raise NotImplementedError

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the underlying parallel env and return the learner observation.

        Args:
            seed: Optional RNG seed.
            options: Forwarded to the parallel env reset.

        Returns:
            ``(observation, info)`` for the learner side only.
        """
        raise NotImplementedError

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step with the learner action plus an opponent action from the policy.

        Args:
            action: Discrete action for the learner side.

        Returns:
            Standard Gymnasium ``(obs, reward, terminated, truncated, info)``.
        """
        raise NotImplementedError

    def render(self) -> np.ndarray | None:
        """Delegate rendering to the underlying parallel env."""
        raise NotImplementedError

    def close(self) -> None:
        """Close the underlying parallel env."""
        raise NotImplementedError
