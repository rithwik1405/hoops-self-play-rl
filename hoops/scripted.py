"""Scripted offense and defense, and a random baseline policy.
"""

from __future__ import annotations

import numpy as np

from hoops import env as C
from hoops.env import DEF_CONTEST, DEF_STEAL, NUM_SHOT_POWERS, BallStatus, ObsLayout


# ---- scripted --------------------------------------------------------------

def direction_to_action(vec: np.ndarray, min_norm: float = 0.15) -> int:
    """Map a desired 2D direction to the closest move action (0 = stay)."""
    norm = float(np.hypot(vec[0], vec[1]))
    if norm < min_norm:
        return 0
    best, best_dot = 0, -np.inf
    for k in range(1, C.NUM_MOVE_DIRS):
        dx, dy = C.MOVE_DIRS[k]
        dot = (vec[0] * dx + vec[1] * dy) / norm
        if dot > best_dot:
            best, best_dot = k, dot
    return best


def shot_action(angle_idx: int, power_idx: int) -> int:
    """Offense action index for a shot option."""
    return C.NUM_MOVE_DIRS + angle_idx * NUM_SHOT_POWERS + power_idx


class ScriptedOffense:
    """Heuristic offense policy: drive, then shoot within range."""

    def __init__(
        self,
        team_size: int = 1,
        shoot_range: float = 1.6,
        open_shot_range: float = 7.8,
        open_gap: float = 2.6,
        clock_panic_steps: int = 4,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Configure the heuristic.

        Args:
            team_size: Players per side (to decode observations).
            shoot_range: Always shoot inside this distance from the hoop (m).
            open_shot_range: Take an open jumper inside this distance.
            open_gap: Defender distance (m) that counts as "open".
            clock_panic_steps: Shoot regardless once the shot clock is this low.
            rng: Optional generator for small tie-breaking randomness.
        """
        self.L = ObsLayout(team_size)
        self.shoot_range = shoot_range
        self.open_shot_range = open_shot_range
        self.open_gap = open_gap
        self.clock_panic_steps = clock_panic_steps
        self.rng = rng or np.random.default_rng()

    def act(self, obs: np.ndarray) -> int:
        """Select a discrete offense action from an observation."""
        L = self.L
        me = L.self_index(obs)
        status = L.status(obs)
        pos = L.pos(obs, L.off_pos[me])
        ball = L.ball_xyz(obs)

        if status == BallStatus.LOOSE:
            return direction_to_action(ball[:2] - pos, min_norm=0.05)
        holding = status == BallStatus.HELD_OFFENSE and obs[L.holder][me] > 0.5
        if not holding:
            return 0

        hoop = np.array(C.HOOP_POS)
        to_hoop = hoop - pos
        d = float(np.hypot(*to_hoop))
        defs = [L.pos(obs, s) for s in L.def_pos]
        gaps = [float(np.hypot(*(p - pos))) for p in defs]
        j = int(np.argmin(gaps))
        gap = gaps[j]
        clock_steps = float(obs[L.shot_clock][0]) * C.SHOT_CLOCK_STEPS
        contested = gap < 1.3

        panic = clock_steps <= self.clock_panic_steps
        if C.behind_backboard(pos) and not panic:
            # The board is in the way: step out to the side and in front of the rim.
            side = 1.0 if pos[0] >= hoop[0] else -1.0
            return direction_to_action(hoop + np.array([side * 1.2, 1.2]) - pos, min_norm=0.05)

        take = (
            d <= self.shoot_range
            or (gap >= self.open_gap and d <= self.open_shot_range)
            or panic
        )
        if take:
            # High arc close to the rim; medium arc otherwise; push harder when
            # contested or from deep since those shots tend to fall short.
            angle = 2 if d < 2.0 else 1
            power = 2 if (contested or d > 7.6) else 1
            return shot_action(angle, power)

        # Drive toward a finishing spot in front of the rim (never under the
        # board), sliding sideways around a defender in the way.
        out = pos - hoop
        out = out / max(float(np.hypot(*out)), 1e-6)
        out[1] = max(out[1], 0.6)
        finish = hoop + 1.0 * out / float(np.hypot(*out))
        to_finish = finish - pos
        u = to_finish / max(float(np.hypot(*to_finish)), 1e-6)
        rel = defs[j] - pos
        ahead = float(rel @ u)
        if 0.0 < ahead < 2.0:
            lateral = rel - ahead * u
            perp = np.array([-u[1], u[0]])
            side = -1.0 if float(lateral @ perp) > 0 else 1.0
            if abs(float(lateral @ perp)) < 1e-3:
                side = 1.0 if self.rng.random() < 0.5 else -1.0
            u = u + 1.3 * side * perp
        return direction_to_action(u)


class ScriptedDefense:
    """Heuristic defense policy: stay between the shooter and the hoop."""

    def __init__(
        self,
        team_size: int = 1,
        cushion: float = 1.1,
        contest_range: float = 8.0,
        contest_prob: float = 0.3,
        rim_contest_prob: float = 0.8,
        rim_zone: float = 3.0,
        steal_prob: float = 0.04,
        rng: np.random.Generator | None = None,
    ) -> None:
        """Configure the heuristic.

        Args:
            team_size: Players per side (to decode observations).
            cushion: Desired gap (m) between defender and ball handler.
            contest_range: Only contest when the handler is within this
                distance of the hoop.
            contest_prob: Per-step probability of contesting when in position.
            rim_contest_prob: Contest probability once the handler is within
                ``rim_zone`` meters of the hoop.
            rim_zone: Distance from the hoop where ``rim_contest_prob`` applies.
            steal_prob: Per-step probability of a steal attempt when in reach.
            rng: Random generator for the stochastic choices.
        """
        self.L = ObsLayout(team_size)
        self.cushion = cushion
        self.contest_range = contest_range
        self.contest_prob = contest_prob
        self.rim_contest_prob = rim_contest_prob
        self.rim_zone = rim_zone
        self.steal_prob = steal_prob
        self.rng = rng or np.random.default_rng()

    def act(self, obs: np.ndarray) -> int:
        """Select a discrete defense action from an observation."""
        L = self.L
        me = L.self_index(obs)
        status = L.status(obs)
        pos = L.pos(obs, L.def_pos[me])
        ball = L.ball_xyz(obs)
        hoop = np.array(C.HOOP_POS)

        if status == BallStatus.LOOSE:
            return direction_to_action(ball[:2] - pos, min_norm=0.05)
        if status == BallStatus.IN_FLIGHT:
            # Box out: drift toward the rim to win the rebound.
            return direction_to_action(hoop + np.array([0.0, 1.0]) - pos)
        if status != BallStatus.HELD_OFFENSE:
            return 0
        if obs[L.def_recover[me]][0] > 0:
            return 0

        handler = int(np.argmax(obs[L.holder]))
        # With several defenders, guard the same-index man; help on the ball.
        man = me if L.n > 1 and me != handler else handler
        mpos = L.pos(obs, L.off_pos[man])
        to_hoop = hoop - mpos
        dh = float(np.hypot(*to_hoop))
        u = to_hoop / max(dh, 1e-6)
        gap = float(np.hypot(*(mpos - pos)))

        if man == handler:
            if gap <= C.STEAL_RADIUS * 0.8 and self.rng.random() < self.steal_prob:
                return DEF_STEAL
            in_front = float((pos - mpos) @ u) > 0.3
            # Near the rim the shot is imminent, so contest much more eagerly.
            p_contest = self.rim_contest_prob if dh <= self.rim_zone else self.contest_prob
            if (in_front and gap <= C.CONTEST_RADIUS and dh <= self.contest_range
                    and obs[L.def_contest[me]][0] <= 0 and self.rng.random() < p_contest):
                return DEF_CONTEST

        target = mpos + min(self.cushion, 0.6 * dh) * u
        return direction_to_action(target - pos, min_norm=0.2)


class RandomPolicy:
    """Uniform-random policy over a discrete action space."""

    def __init__(self, n_actions: int, rng: np.random.Generator | None = None) -> None:
        self.n = n_actions
        self.rng = rng or np.random.default_rng()

    def act(self, obs: np.ndarray) -> int:
        """Return a uniformly random action."""
        return int(self.rng.integers(self.n))


__all__ = ["ScriptedOffense", "ScriptedDefense", "RandomPolicy", "direction_to_action", "shot_action"]
