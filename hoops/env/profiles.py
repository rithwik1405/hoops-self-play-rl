"""Player attribute profiles and archetype / matchup sampling stubs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class PlayerProfile:
    """Static player attributes used by the environment dynamics.

    Attributes:
        speed: Maximum movement speed scale.
        shot_noise: Noise scale applied to shot release / aim.
        three_range: Effective three-point shooting range / skill.
        contest_reach: Reach used for contesting shots.
        steal_skill: Probability scale for steal attempts.
    """

    speed: float
    shot_noise: float
    three_range: float
    contest_reach: float
    steal_skill: float


def shooter() -> PlayerProfile:
    """Return the Shooter archetype profile (stub).

    Returns:
        A ``PlayerProfile`` tuned for perimeter shooting.
    """
    raise NotImplementedError


def slasher() -> PlayerProfile:
    """Return the Slasher archetype profile (stub).

    Returns:
        A ``PlayerProfile`` tuned for driving and finishing.
    """
    raise NotImplementedError


def rim_protector() -> PlayerProfile:
    """Return the Rim protector archetype profile (stub).

    Returns:
        A ``PlayerProfile`` tuned for interior defense and contests.
    """
    raise NotImplementedError


def perimeter_pest() -> PlayerProfile:
    """Return the Perimeter pest archetype profile (stub).

    Returns:
        A ``PlayerProfile`` tuned for on-ball perimeter pressure and steals.
    """
    raise NotImplementedError


def sample_matchup(
    rng: np.random.Generator,
    held_out_pairing: Any | None = None,
) -> tuple[PlayerProfile, PlayerProfile]:
    """Sample an offense/defense profile pairing for an episode.

    Args:
        rng: NumPy random generator for reproducible sampling.
        held_out_pairing: Optional identifier of a pairing to exclude from
            sampling (for generalization / held-out evaluation).

    Returns:
        ``(offense_profile, defense_profile)`` for the episode.
    """
    raise NotImplementedError
