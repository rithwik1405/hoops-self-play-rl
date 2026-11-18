"""Matplotlib / NumPy drawing helpers for the half-court environment."""

from __future__ import annotations

from typing import Any

import numpy as np


def draw_court(ax: Any) -> None:
    """Draw static half-court markings onto a matplotlib axes.

    Args:
        ax: Matplotlib axes to draw on.
    """
    raise NotImplementedError


def draw_frame(
    ax: Any,
    state: dict[str, Any],
    *,
    clear: bool = True,
) -> None:
    """Draw one environment frame (players, ball, shot clock) on ``ax``.

    Args:
        ax: Matplotlib axes to draw on.
        state: Environment state dict (positions, ball status, etc.).
        clear: If True, clear the axes before drawing.
    """
    raise NotImplementedError


def draw_shot_chart(
    ax: Any,
    shot_records: list[dict[str, Any]] | np.ndarray,
    *,
    show_court: bool = True,
) -> None:
    """Plot make/miss shot locations as a shot chart.

    Args:
        ax: Matplotlib axes to draw on.
        shot_records: Per-shot records (position, make/miss, three-point flag)
            or an array of shot coordinates with outcome labels.
        show_court: If True, draw court lines under the chart.
    """
    raise NotImplementedError
