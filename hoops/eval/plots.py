"""Plotting helpers for learning curves and shot charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def plot_learning_curves(
    logs: dict[str, Any] | list[dict[str, Any]],
    *,
    metrics: list[str] | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Plot training metrics over time for one or more runs.

    Args:
        logs: Logged time series (single run dict or list of runs).
        metrics: Metric keys to plot; default chooses standard PPO metrics.
        save_path: If set, save the figure to this path.

    Returns:
        Matplotlib figure (or axes) handle.
    """
    raise NotImplementedError


def plot_shot_charts(
    shot_records: list[dict[str, Any]] | np.ndarray,
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Render a shot chart from recorded make/miss locations.

    Args:
        shot_records: Per-shot records or coordinate/outcome array.
        title: Optional figure title.
        save_path: If set, save the figure to this path.

    Returns:
        Matplotlib figure (or axes) handle.
    """
    raise NotImplementedError
