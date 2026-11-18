"""Court geometry, timing constants, move directions, and ball-status enums."""

from __future__ import annotations

from enum import IntEnum
from typing import Sequence

import numpy as np

# --- Court dimensions (meters) ---
COURT_WIDTH: float = 15.2
COURT_DEPTH: float = 14.3
HOOP_FROM_BASELINE: float = 1.6  # hoop centered in width
RIM_HEIGHT: float = 3.05
RIM_RADIUS: float = 0.23
BALL_RADIUS: float = 0.12
THREE_PT_DIST: float = 7.24
THREE_PT_CORNER: float = 6.7

# --- Timing ---
DT: float = 0.2
SHOT_CLOCK_SEC: float = 24.0
SHOT_CLOCK_STEPS: int = 120

# --- Physics / interaction ---
MAX_SPEED: float = 4.0
RELEASE_HEIGHT: float = 2.2
GRAVITY: float = 9.81
CONTEST_RADIUS: float = 1.5
STEAL_RADIUS: float = 1.0
REBOUND_RADIUS: float = 0.5

# Hoop position: centered in width, HOOP_FROM_BASELINE from baseline.
HOOP_POS: tuple[float, float] = (COURT_WIDTH / 2.0, HOOP_FROM_BASELINE)


class BallStatus(IntEnum):
    """Discrete ball possession / flight state."""

    HELD_OFFENSE = 0
    IN_FLIGHT = 1
    LOOSE = 2
    HELD_DEFENSE = 3


# 8 move direction unit vectors plus stay (index 0).
# Order: stay, N, NE, E, SE, S, SW, W, NW.
_SQRT2_INV: float = float(1.0 / np.sqrt(2.0))
MOVE_DIRS: tuple[tuple[float, float], ...] = (
    (0.0, 0.0),  # stay
    (0.0, 1.0),  # N
    (_SQRT2_INV, _SQRT2_INV),  # NE
    (1.0, 0.0),  # E
    (_SQRT2_INV, -_SQRT2_INV),  # SE
    (0.0, -1.0),  # S
    (-_SQRT2_INV, -_SQRT2_INV),  # SW
    (-1.0, 0.0),  # W
    (-_SQRT2_INV, _SQRT2_INV),  # NW
)

NUM_MOVE_DIRS: int = len(MOVE_DIRS)


def is_three(pos: Sequence[float] | np.ndarray) -> bool:
    """Return whether a floor position counts as a three-point attempt.

    Args:
        pos: (x, y) court coordinates in meters.

    Returns:
        True if the shot from ``pos`` is a three-pointer under the court
        three-point arc / corner rules; False otherwise.
    """
    raise NotImplementedError
