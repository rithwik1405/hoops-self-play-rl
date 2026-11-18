"""Opponent checkpoint pool with uniform and PFSP sampling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class OpponentPool:
    """Stores historical opponent checkpoints and win-rate statistics."""

    def __init__(self) -> None:
        """Create an empty opponent pool."""
        raise NotImplementedError

    def add(self, checkpoint_path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        """Register a new opponent checkpoint in the pool.

        Args:
            checkpoint_path: Path to a saved policy checkpoint.
            metadata: Optional tags (step, side, regime, etc.).
        """
        raise NotImplementedError

    def sample_uniform(self, rng: np.random.Generator) -> Any:
        """Sample an opponent uniformly at random from the pool.

        Args:
            rng: NumPy random generator.

        Returns:
            A pool entry (checkpoint path and/or loaded policy handle).
        """
        raise NotImplementedError

    def sample_pfsp(self, rng: np.random.Generator, learner_strength: float | None = None) -> Any:
        """Sample an opponent with Prioritized Fictitious Self-Play weights.

        Args:
            rng: NumPy random generator.
            learner_strength: Optional estimate of current learner skill used
                to bias sampling toward informative opponents.

        Returns:
            A pool entry (checkpoint path and/or loaded policy handle).
        """
        raise NotImplementedError

    def update_win_rates(
        self,
        opponent_id: Any,
        wins: int,
        games: int,
    ) -> None:
        """Update win-rate statistics for an opponent after evaluation games.

        Args:
            opponent_id: Key identifying the pool entry.
            wins: Number of wins by the learner (or as defined by the regime).
            games: Number of games played against this opponent.
        """
        raise NotImplementedError
