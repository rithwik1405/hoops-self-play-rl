"""Episode- and possession-level evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def points_per_possession(episodes: list[dict[str, Any]]) -> float:
    """Compute average points scored per possession.

    Args:
        episodes: Episode records containing points and possession counts
            (or per-possession point outcomes).

    Returns:
        Mean points per possession.
    """
    raise NotImplementedError


def three_point_attempt_rate(episodes: list[dict[str, Any]]) -> float:
    """Compute the fraction of shots that are three-point attempts.

    Args:
        episodes: Episode records with shot attempt metadata.

    Returns:
        Three-point attempts / total shot attempts in ``[0, 1]``.
    """
    raise NotImplementedError


def steal_rate(episodes: list[dict[str, Any]]) -> float:
    """Compute steals per possession (or per defensive opportunity).

    Args:
        episodes: Episode records with steal / turnover events.

    Returns:
        Steal rate as defined by the evaluation protocol.
    """
    raise NotImplementedError


def shot_timing_histogram(
    episodes: list[dict[str, Any]],
    *,
    bins: int | np.ndarray = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of shot release times within the shot clock.

    Args:
        episodes: Episode records with shot-clock timestamps at release.
        bins: Number of bins or explicit bin edges (seconds or steps).

    Returns:
        ``(counts, bin_edges)`` suitable for plotting.
    """
    raise NotImplementedError
