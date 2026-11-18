"""Hand-authored scripted offense and defense policies."""

from __future__ import annotations

import numpy as np


class ScriptedOffense:
    """Heuristic offense policy for bootstrapping and baselines."""

    def act(self, obs: np.ndarray) -> int:
        """Select a discrete offense action from an observation.

        Args:
            obs: Flat float32 observation for ``offense_0``.

        Returns:
            Integer action in ``[0, 17]``.
        """
        raise NotImplementedError


class ScriptedDefense:
    """Heuristic defense policy for bootstrapping and baselines."""

    def act(self, obs: np.ndarray) -> int:
        """Select a discrete defense action from an observation.

        Args:
            obs: Flat float32 observation for ``defense_0``.

        Returns:
            Integer action in ``[0, 10]``.
        """
        raise NotImplementedError
