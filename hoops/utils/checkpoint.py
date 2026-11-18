"""Save and load model / training checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def save_checkpoint(
    path: str | Path,
    payload: dict[str, Any],
) -> None:
    """Write a checkpoint dict to disk.

    Args:
        path: Destination file path (e.g. ``.pt``).
        payload: Serializable state (model weights, optimizer, step, config).
    """
    raise NotImplementedError


def load_checkpoint(
    path: str | Path,
    map_location: str | Any = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint dict from disk.

    Args:
        path: Checkpoint file path.
        map_location: Torch device mapping for tensors.

    Returns:
        The loaded checkpoint dictionary.
    """
    raise NotImplementedError
