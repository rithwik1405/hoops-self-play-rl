"""Global RNG seeding for reproducibility."""

from __future__ import annotations


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Args:
        seed: Non-negative integer seed applied across libraries.
    """
    raise NotImplementedError
