"""PettingZoo ParallelEnv for 1v1 half-court basketball."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv

# Action space sizes (offense: move + shot/pass/etc.; defense: move + contest/steal/etc.).
OFFENSE_ACTION_N: int = 18
DEFENSE_ACTION_N: int = 11

# Flat observation vector length per agent (placeholder until obs layout is fixed).
OBS_DIM: int = 32

AGENT_OFFENSE: str = "offense_0"
AGENT_DEFENSE: str = "defense_0"


class HoopsEnv(ParallelEnv):
    """1v1 half-court basketball as a PettingZoo parallel environment.

    Agents:
        ``offense_0``: Discrete(18) actions, float32 observation vector.
        ``defense_0``: Discrete(11) actions, float32 observation vector.
    """

    metadata: dict[str, Any] = {
        "render_modes": ["human", "rgb_array"],
        "name": "hoops_v0",
    }

    def __init__(
        self,
        team_size: int = 1,
        render_mode: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Construct the environment (structure only; no dynamics).

        Args:
            team_size: Players per side (1 for 1v1).
            render_mode: ``None``, ``\"human\"``, or ``\"rgb_array\"``.
            config: Optional env overrides (dt, shot clock, profiles, etc.).
        """
        raise NotImplementedError

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Reset to a new possession / episode.

        Args:
            seed: Optional RNG seed for this episode.
            options: Optional reset options (e.g. fixed profiles, held-out
                matchup flags).

        Returns:
            ``(observations, infos)`` keyed by agent id. Observations are
            flat ``float32`` vectors; infos hold episode metadata.
        """
        raise NotImplementedError

    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Advance one environment timestep.

        Args:
            actions: Mapping from agent id to discrete action index.

        Returns:
            ``(observations, rewards, terminations, truncations, infos)``
            each keyed by agent id.
        """
        raise NotImplementedError

    def observation_space(self, agent: str) -> spaces.Space:
        """Return the observation space for ``agent``.

        Args:
            agent: Agent id (``offense_0`` or ``defense_0``).

        Returns:
            A ``Box`` of flat ``float32`` observations for that agent.
        """
        raise NotImplementedError

    def action_space(self, agent: str) -> spaces.Space:
        """Return the action space for ``agent``.

        Args:
            agent: Agent id (``offense_0`` or ``defense_0``).

        Returns:
            ``Discrete(18)`` for offense, ``Discrete(11)`` for defense.
        """
        raise NotImplementedError

    def render(self) -> np.ndarray | None:
        """Render the current frame.

        Returns:
            An RGB array if ``render_mode == \"rgb_array\"``, else ``None``
            (human mode draws via the rendering helpers).
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release rendering or other resources."""
        raise NotImplementedError
