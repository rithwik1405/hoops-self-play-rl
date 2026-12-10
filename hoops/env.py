"""1v1 half-court environment: court constants, player profiles, the PettingZoo env and a
single-agent Gymnasium wrapper.
"""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Protocol, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pettingzoo.utils.env import ParallelEnv


# ---- court -----------------------------------------------------------------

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
PLAYER_RADIUS: float = 0.4  # body radius; players cannot overlap closer than 2x this
MAX_ACCEL: float = 12.0  # m/s^2, limits how fast velocity can change direction
REACH_HEIGHT: float = 2.6  # a loose ball below this height can be grabbed

# Hoop position: centered in width, HOOP_FROM_BASELINE from baseline.
HOOP_POS: tuple[float, float] = (COURT_WIDTH / 2.0, HOOP_FROM_BASELINE)

# Backboard: a vertical plane between the rim and the baseline (NBA: 4 ft in
# from the baseline, rim center 15 in in front of it).
BACKBOARD_Y: float = HOOP_POS[1] - 0.38
BACKBOARD_HALF_WIDTH: float = 0.915  # 6 ft wide
BACKBOARD_BOTTOM: float = 2.90
BACKBOARD_TOP: float = 3.97  # 3.5 ft tall

# Depth (measured from the hoop center) where the straight corner-three lines
# meet the arc: sqrt(THREE_PT_DIST^2 - THREE_PT_CORNER^2) ~= 2.74 m.
CORNER_THREE_DEPTH: float = float(np.sqrt(THREE_PT_DIST**2 - THREE_PT_CORNER**2))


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
    dx = float(pos[0]) - HOOP_POS[0]
    dy = float(pos[1]) - HOOP_POS[1]
    if dy <= CORNER_THREE_DEPTH:
        # Corner region: the line is straight, THREE_PT_CORNER from the hoop.
        return abs(dx) >= THREE_PT_CORNER
    return dx * dx + dy * dy >= THREE_PT_DIST * THREE_PT_DIST


def dist_to_hoop(pos: Sequence[float] | np.ndarray) -> float:
    """Return horizontal distance (m) from ``pos`` to the hoop center."""
    return float(np.hypot(float(pos[0]) - HOOP_POS[0], float(pos[1]) - HOOP_POS[1]))


def behind_backboard(pos: Sequence[float] | np.ndarray) -> bool:
    """Return whether the straight line from ``pos`` to the rim hits the board.

    True for floor positions between the backboard and the baseline whose
    line to the hoop passes through the board's width, i.e. shots that have
    to go through the back of the backboard.
    """
    y = float(pos[1])
    if y >= BACKBOARD_Y:
        return False
    hx, hy = HOOP_POS
    frac = (BACKBOARD_Y - y) / (hy - y)
    x_cross = float(pos[0]) + frac * (hx - float(pos[0]))
    return abs(x_cross - hx) <= BACKBOARD_HALF_WIDTH


# ---- profiles --------------------------------------------------------------

@dataclass(frozen=True)
class PlayerProfile:
    """Static player attributes used by the environment dynamics.

    Attributes:
        speed: Maximum movement speed scale (multiplies ``MAX_SPEED``).
        shot_noise: Noise scale applied to shot release / aim (1.0 = average).
        three_range: Distance (m) beyond which shots start falling short.
        contest_reach: Multiplier on ``CONTEST_RADIUS`` when contesting.
        steal_skill: Base success probability of a steal attempt at point-blank.
        name: Human-readable archetype name.
    """

    speed: float
    shot_noise: float
    three_range: float
    contest_reach: float
    steal_skill: float
    name: str = "default"


def default_profile() -> PlayerProfile:
    """Return the neutral profile used for the main experiments."""
    return PlayerProfile(
        speed=1.0,
        shot_noise=1.0,
        three_range=7.6,
        contest_reach=1.0,
        steal_skill=0.25,
        name="default",
    )


def shooter() -> PlayerProfile:
    """Return the Shooter archetype: accurate with long range, a bit slower."""
    return PlayerProfile(
        speed=0.92,
        shot_noise=0.85,
        three_range=8.5,
        contest_reach=0.9,
        steal_skill=0.2,
        name="shooter",
    )


def slasher() -> PlayerProfile:
    """Return the Slasher archetype: fast, noisier jumper, short range."""
    return PlayerProfile(
        speed=1.1,
        shot_noise=1.15,
        three_range=6.8,
        contest_reach=1.0,
        steal_skill=0.25,
        name="slasher",
    )


def rim_protector() -> PlayerProfile:
    """Return the Rim protector archetype: long contests, slower feet."""
    return PlayerProfile(
        speed=0.9,
        shot_noise=1.2,
        three_range=6.5,
        contest_reach=1.3,
        steal_skill=0.15,
        name="rim_protector",
    )


def perimeter_pest() -> PlayerProfile:
    """Return the Perimeter pest archetype: quick hands and feet, short reach."""
    return PlayerProfile(
        speed=1.08,
        shot_noise=1.0,
        three_range=7.2,
        contest_reach=0.85,
        steal_skill=0.4,
        name="perimeter_pest",
    )


OFFENSE_ARCHETYPES: dict[str, Callable[[], PlayerProfile]] = {
    "shooter": shooter,
    "slasher": slasher,
}
DEFENSE_ARCHETYPES: dict[str, Callable[[], PlayerProfile]] = {
    "rim_protector": rim_protector,
    "perimeter_pest": perimeter_pest,
}


def sample_matchup(
    rng: np.random.Generator,
    held_out_pairing: Any | None = None,
) -> tuple[PlayerProfile, PlayerProfile]:
    """Sample an offense/defense profile pairing for an episode.

    Args:
        rng: NumPy random generator for reproducible sampling.
        held_out_pairing: Optional ``(offense_name, defense_name)`` tuple to
            exclude from sampling (for held-out generalization evaluation).

    Returns:
        ``(offense_profile, defense_profile)`` for the episode.
    """
    pairs = [
        (o, d)
        for o in OFFENSE_ARCHETYPES
        for d in DEFENSE_ARCHETYPES
        if held_out_pairing is None or (o, d) != tuple(held_out_pairing)
    ]
    if not pairs:
        raise ValueError("held_out_pairing excludes every matchup")
    o, d = pairs[int(rng.integers(len(pairs)))]
    return OFFENSE_ARCHETYPES[o](), DEFENSE_ARCHETYPES[d]()


# ---- hoops env -------------------------------------------------------------

# Action space sizes.
NUM_SHOT_ANGLES: int = 3
NUM_SHOT_POWERS: int = 3
NUM_SHOT_OPTIONS: int = NUM_SHOT_ANGLES * NUM_SHOT_POWERS
OFFENSE_ACTION_N: int = NUM_MOVE_DIRS + NUM_SHOT_OPTIONS  # 18
DEFENSE_ACTION_N: int = NUM_MOVE_DIRS + 2  # 11
DEF_CONTEST: int = NUM_MOVE_DIRS  # 9
DEF_STEAL: int = NUM_MOVE_DIRS + 1  # 10

AGENT_OFFENSE: str = "offense_0"
AGENT_DEFENSE: str = "defense_0"

BALL_VEL_SCALE: float = 10.0  # observation normalisation for ball velocity

DEFAULT_CONFIG: dict[str, Any] = {
    "dt": DT,
    "shot_clock_steps": SHOT_CLOCK_STEPS,
    # Hard cap on episode length (offensive rebounds can extend a possession).
    "max_episode_steps": 3 * SHOT_CLOCK_STEPS,
    "offensive_rebound_clock_steps": 70,  # 14 s reset when a shot hits the rim
    "shot_model": "physics",  # "physics" | "probabilistic"
    # Player profiles: "default" (neutral for both sides), "sample" (random
    # archetype matchup each possession), or a fixed "<offense>/<defense>"
    # archetype pairing such as "shooter/rim_protector".
    "profiles": "default",
    "held_out_pairing": None,
    "handler_speed_factor": 0.92,  # dribbling slows the ball handler slightly
    # Shot option grid (index = 3 * angle_idx + power_idx).
    "shot_angles_deg": [48.0, 55.0, 62.0],
    "shot_power_offsets": [-0.02, 0.0, 0.02],  # relative to the ideal speed
    # Release noise: std = base * shot_noise * (1 + dist_coef * d) * (1 + pressure)
    "noise_angle_deg": 1.3,
    "noise_speed_rel": 0.0075,
    "noise_azimuth_deg": 0.85,
    "noise_dist_coef": 0.04,
    # Distance-independent aim jitter (m) of the target point at the rim; keeps
    # short shots from being automatic. Also scaled by shot_noise and pressure.
    "noise_aim_m": 0.17,
    # Close shots get less aim jitter: factor ramps from close_factor at the rim
    # to 1.0 at close_dist meters.
    "noise_aim_close_factor": 0.65,
    "noise_aim_close_dist": 4.0,
    # Defensive pressure = max over defenders of coef * proximity * facing.
    "passive_pressure_coef": 1.0,  # defender nearby without contesting
    "contest_pressure_coef": 2.4,  # defender actively contesting
    "contest_steps": 2,  # how long a contest stays "up"
    "contest_short_bias": 0.012,  # contested shots fall short (speed bias)
    "range_short_bias": 0.012,  # per meter beyond the shooter's three_range
    "min_release_dist": 1.0,  # can't shoot from directly under the rim
    # Steals.
    "steal_fail_recover_steps": 3,
    # Loose-ball physics.
    "rim_bounce_speed": [1.5, 4.0],
    "rim_bounce_vz": [0.5, 2.5],
    "floor_restitution": 0.5,
    "floor_friction": 2.5,  # m/s^2 horizontal deceleration on the floor
    "physics_substeps": 10,
    # Probabilistic shot model.
    "prob_make_by_dist": [[0.0, 0.62], [1.5, 0.60], [4.0, 0.44], [7.2, 0.37],
                          [9.0, 0.22], [12.0, 0.04]],
    "prob_power_factor": [0.85, 1.0, 0.85],
    "prob_angle_factor": [0.95, 1.0, 0.97],
    "prob_pressure_penalty": 0.6,  # make prob *= (1 - penalty * pressure)
    # Probabilistic model: shots whose line to the rim goes through the back
    # of the backboard (see court.behind_backboard) are scaled by this factor.
    "prob_behind_board_factor": 0.1,
    # Physics model: speed kept (and reversed) when the ball hits the board.
    "backboard_restitution": 0.55,
    # Reward shaping (keeps the game zero sum): bonus at release for open shots.
    "open_shot_shaping": 0.0,
    # Start-of-possession spawn.
    "spawn_dist_range": [7.6, 9.5],
    "spawn_def_gap_range": [1.2, 2.5],
}


def obs_dim(team_size: int = 1) -> int:
    """Length of the flat observation vector for a given team size."""
    return ObsLayout(team_size).dim


class ObsLayout:
    """Index map of the flat observation vector (shared by all agents).

    Fields (all normalised, float32):
        ``off_pos[i]`` (2), ``off_vel[i]`` (2) for each offense player;
        ``def_pos[j]`` (2), ``def_vel[j]`` (2), ``def_contest[j]`` (1),
        ``def_recover[j]`` (1) for each defender;
        ``ball_pos`` (3), ``ball_vel`` (3), ``ball_status`` one-hot (4),
        ``holder`` one-hot over offense players (n), ``shot_clock`` (1),
        ``hoop_vec`` from ball-handler/ball to hoop (2), ``hoop_dist`` (1),
        ``in_three`` (1), ``nearest_def_dist`` to the ball (1),
        ``self_idx`` one-hot within the agent's team (n).
    """

    def __init__(self, team_size: int = 1) -> None:
        n = team_size
        self.n = n
        i = 0

        def take(k: int) -> slice:
            nonlocal i
            s = slice(i, i + k)
            i += k
            return s

        self.off_pos = [take(2) for _ in range(n)]
        self.off_vel = [take(2) for _ in range(n)]
        self.def_pos = [take(2) for _ in range(n)]
        self.def_vel = [take(2) for _ in range(n)]
        self.def_contest = [take(1) for _ in range(n)]
        self.def_recover = [take(1) for _ in range(n)]
        self.ball_pos = take(3)
        self.ball_vel = take(3)
        self.ball_status = take(4)
        self.holder = take(n)
        self.shot_clock = take(1)
        self.hoop_vec = take(2)
        self.hoop_dist = take(1)
        self.in_three = take(1)
        self.nearest_def_dist = take(1)
        self.self_idx = take(n)
        self.dim = i

    # Decoding helpers (inverse of the normalisation in HoopsEnv._observe).
    @staticmethod
    def pos(obs: np.ndarray, s: slice) -> np.ndarray:
        """Decode a normalised 2D position slice back to meters."""
        v = obs[s]
        return np.array([v[0] * COURT_WIDTH, v[1] * COURT_DEPTH])

    @staticmethod
    def vel(obs: np.ndarray, s: slice) -> np.ndarray:
        """Decode a normalised 2D player velocity slice back to m/s."""
        return np.asarray(obs[s], dtype=np.float64) * MAX_SPEED

    def status(self, obs: np.ndarray) -> BallStatus:
        """Decode the ball status one-hot."""
        return BallStatus(int(np.argmax(obs[self.ball_status])))

    def ball_xyz(self, obs: np.ndarray) -> np.ndarray:
        """Decode ball position back to meters."""
        v = obs[self.ball_pos]
        return np.array([v[0] * COURT_WIDTH, v[1] * COURT_DEPTH, v[2] * RIM_HEIGHT])

    def self_index(self, obs: np.ndarray) -> int:
        """Index of the observing agent within its team."""
        return int(np.argmax(obs[self.self_idx]))


def _interp(x: float, table: list[list[float]]) -> float:
    xs = [p[0] for p in table]
    ys = [p[1] for p in table]
    return float(np.interp(x, xs, ys))


class HoopsEnv(ParallelEnv):
    """1v1 half-court basketball as a PettingZoo parallel environment.

    Agents:
        ``offense_i``: Discrete(18) actions, float32 observation vector.
        ``defense_i``: Discrete(11) actions, float32 observation vector.

    With ``team_size > 1`` there are ``offense_0..n-1`` / ``defense_0..n-1``;
    any offense player holding the ball can shoot (there is no passing yet).
    """

    metadata: dict[str, Any] = {
        "render_modes": ["human", "rgb_array"],
        "name": "hoops_v0",
        "render_fps": 5,
    }

    def __init__(
        self,
        team_size: int = 1,
        render_mode: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Construct the environment.

        Args:
            team_size: Players per side (1 for 1v1).
            render_mode: ``None``, ``"human"``, or ``"rgb_array"``.
            config: Optional overrides of ``DEFAULT_CONFIG``.
        """
        if team_size < 1:
            raise ValueError("team_size must be >= 1")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        unknown = set(config or {}) - set(DEFAULT_CONFIG)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        self.cfg: dict[str, Any] = copy.deepcopy(DEFAULT_CONFIG)
        self.cfg.update(copy.deepcopy(config or {}))
        if self.cfg["shot_model"] not in ("physics", "probabilistic"):
            raise ValueError("shot_model must be 'physics' or 'probabilistic'")
        prof = str(self.cfg["profiles"])
        if prof not in ("default", "sample"):
            o_name, _, d_name = prof.partition("/")
            if o_name not in OFFENSE_ARCHETYPES or d_name not in DEFENSE_ARCHETYPES:
                raise ValueError(f"profiles must be 'default', 'sample' or '<offense>/<defense>' with offense in "
                                 f"{sorted(OFFENSE_ARCHETYPES)} and defense in {sorted(DEFENSE_ARCHETYPES)}")

        self.team_size = team_size
        self.render_mode = render_mode
        self.layout = ObsLayout(team_size)
        self.offense_agents = [f"offense_{i}" for i in range(team_size)]
        self.defense_agents = [f"defense_{i}" for i in range(team_size)]
        self.possible_agents = self.offense_agents + self.defense_agents
        self.agents: list[str] = []

        self._obs_space = spaces.Box(-10.0, 10.0, shape=(self.layout.dim,), dtype=np.float32)
        self._act_spaces = {
            a: spaces.Discrete(OFFENSE_ACTION_N if a.startswith("offense") else DEFENSE_ACTION_N)
            for a in self.possible_agents
        }
        self.np_random = np.random.default_rng()
        self._fig = None
        self._ax = None
        self._init_state()

    # ------------------------------------------------------------------ spaces
    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        """Return the observation space for ``agent`` (flat float32 Box)."""
        return self._obs_space

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        """Return ``Discrete(18)`` for offense, ``Discrete(11)`` for defense."""
        return self._act_spaces[agent]

    # ------------------------------------------------------------------- state
    def _init_state(self) -> None:
        n = self.team_size
        self.off_pos = np.zeros((n, 2))
        self.off_vel = np.zeros((n, 2))
        self.def_pos = np.zeros((n, 2))
        self.def_vel = np.zeros((n, 2))
        self.def_contest = np.zeros(n, dtype=np.int64)
        self.def_recover = np.zeros(n, dtype=np.int64)
        self.ball_pos = np.zeros(3)
        self.ball_vel = np.zeros(3)
        self.ball_status = BallStatus.HELD_OFFENSE
        self.holder = 0  # offense index while HELD_OFFENSE, defense index while HELD_DEFENSE
        self.shot_clock = int(self.cfg["shot_clock_steps"])
        self.t = 0
        self.flight: dict[str, Any] | None = None  # current shot record while in flight
        self.shots: list[dict[str, Any]] = []
        self.points = 0
        self.outcome: str | None = None
        self.off_profiles = [default_profile()] * n
        self.def_profiles = [default_profile()] * n

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        """Reset to a new possession.

        Args:
            seed: Optional RNG seed for this and subsequent episodes.
            options: Optional reset options:
                ``off_pos`` / ``def_pos``: arrays of shape (n, 2) to fix spawns;
                ``profiles``: ``(offense_profile, defense_profile)`` to fix
                the matchup; ``shot_clock``: starting shot clock in steps.

        Returns:
            ``(observations, infos)`` keyed by agent id.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        options = options or {}
        self._init_state()
        self.agents = list(self.possible_agents)
        rng = self.np_random
        n = self.team_size

        if "profiles" in options:
            op, dp = options["profiles"]
            self.off_profiles, self.def_profiles = [op] * n, [dp] * n
        elif self.cfg["profiles"] == "sample":
            pairs = [sample_matchup(rng, self.cfg["held_out_pairing"]) for _ in range(n)]
            self.off_profiles = [p[0] for p in pairs]
            self.def_profiles = [p[1] for p in pairs]
        elif self.cfg["profiles"] != "default":
            o_name, d_name = str(self.cfg["profiles"]).split("/")
            self.off_profiles = [OFFENSE_ARCHETYPES[o_name]()] * n
            self.def_profiles = [DEFENSE_ARCHETYPES[d_name]()] * n

        hoop = np.array(HOOP_POS)
        for i in range(n):
            # Offense spawns on the perimeter, in front of the baseline.
            d = rng.uniform(*self.cfg["spawn_dist_range"])
            ang = rng.uniform(np.deg2rad(20.0), np.deg2rad(160.0))
            p = hoop + d * np.array([math.cos(ang), math.sin(ang)])
            self.off_pos[i] = self._clamp_xy(p)
            # Defender sits between its man and the hoop.
            gap = rng.uniform(*self.cfg["spawn_def_gap_range"])
            u = hoop - self.off_pos[i]
            u /= max(np.linalg.norm(u), 1e-6)
            self.def_pos[i] = self._clamp_xy(self.off_pos[i] + gap * u)
        if "off_pos" in options:
            self.off_pos = np.array(options["off_pos"], dtype=np.float64).reshape(n, 2)
        if "def_pos" in options:
            self.def_pos = np.array(options["def_pos"], dtype=np.float64).reshape(n, 2)
        if "shot_clock" in options:
            self.shot_clock = int(options["shot_clock"])

        self.holder = 0
        self._attach_ball()
        obs = self._observe_all()
        infos = {a: self._info(events=[]) for a in self.agents}
        if self.render_mode == "human":
            self.render()
        return obs, infos

    # -------------------------------------------------------------------- step
    def step(
        self,
        actions: dict[str, int],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Advance one environment timestep (``dt`` seconds).

        Args:
            actions: Mapping from agent id to discrete action index. Missing
                agents default to action 0 (stay).

        Returns:
            ``(observations, rewards, terminations, truncations, infos)``.
        """
        if not self.agents:
            raise RuntimeError("step() called on a finished episode; call reset()")
        n = self.team_size
        cfg = self.cfg
        rng = self.np_random
        off_act = [int(actions.get(a, 0)) for a in self.offense_agents]
        def_act = [int(actions.get(a, 0)) for a in self.defense_agents]
        for a in off_act:
            if not 0 <= a < OFFENSE_ACTION_N:
                raise ValueError(f"invalid offense action {a}")
        for a in def_act:
            if not 0 <= a < DEFENSE_ACTION_N:
                raise ValueError(f"invalid defense action {a}")

        events: list[dict[str, Any]] = []
        reward_off = 0.0
        terminated = False

        # Defender action bookkeeping: off-balance defenders can't act.
        def_move = [0] * n
        steal_attempts: list[int] = []
        for j, a in enumerate(def_act):
            if self.def_recover[j] > 0:
                continue
            if a == DEF_CONTEST:
                self.def_contest[j] = int(cfg["contest_steps"])
            elif a == DEF_STEAL:
                steal_attempts.append(j)
            else:
                def_move[j] = a

        # 1) Shot release (resolved before steals: the ball is already gone).
        off_move = [0] * n
        shooter = -1
        for i, a in enumerate(off_act):
            if a >= NUM_MOVE_DIRS:
                if self.ball_status == BallStatus.HELD_OFFENSE and self.holder == i:
                    shooter = i
                # Shooting without the ball is a wasted (stay) action.
            else:
                off_move[i] = a
        if shooter >= 0:
            rec, shaping = self._release_shot(shooter, off_act[shooter] - NUM_MOVE_DIRS)
            reward_off += shaping
            events.append({"type": "shot", **rec})

        # 2) Steal attempts on the ball handler.
        for j in steal_attempts:
            ok = False
            if self.ball_status == BallStatus.HELD_OFFENSE:
                d = float(np.linalg.norm(self.def_pos[j] - self.off_pos[self.holder]))
                if d <= STEAL_RADIUS:
                    p = self.def_profiles[j].steal_skill * (1.0 - 0.5 * d / STEAL_RADIUS)
                    ok = bool(rng.random() < p)
            if ok:
                self.ball_status = BallStatus.HELD_DEFENSE
                self.holder = j
                self.outcome = "steal"
                terminated = True
                events.append({"type": "steal", "defender": j})
                break
            self.def_recover[j] = int(cfg["steal_fail_recover_steps"])
            events.append({"type": "steal_fail", "defender": j})

        # 3) Player movement.
        dt = cfg["dt"]
        for i in range(n):
            planted = i == shooter
            factor = cfg["handler_speed_factor"] if (
                self.ball_status == BallStatus.HELD_OFFENSE and self.holder == i) else 1.0
            target = 0 if planted else off_move[i]
            self.off_vel[i] = self._accelerate(
                self.off_vel[i], target, self.off_profiles[i].speed * factor, dt)
        for j in range(n):
            planted = self.def_recover[j] > 0 or def_act[j] in (DEF_CONTEST, DEF_STEAL)
            target = 0 if planted else def_move[j]
            self.def_vel[j] = self._accelerate(self.def_vel[j], target, self.def_profiles[j].speed, dt)
        self.off_pos += self.off_vel * dt
        self.def_pos += self.def_vel * dt
        self._clamp_players()
        self._resolve_collisions()

        # 4) Ball update.
        if not terminated:
            if self.ball_status == BallStatus.HELD_OFFENSE:
                self._attach_ball()
            elif self.ball_status == BallStatus.IN_FLIGHT:
                result = self._advance_flight(dt)
                if result is not None:
                    events.append({"type": "shot_result", **result})
                    if result["made"]:
                        reward_off += result["points"]
                        self.points += result["points"]
                        self.outcome = "make"
                        terminated = True
            if not terminated and self.ball_status == BallStatus.LOOSE:
                self._advance_loose(dt)
                grab = self._try_grab()
                if grab is not None:
                    side, idx = grab
                    if side == "offense":
                        self.ball_status = BallStatus.HELD_OFFENSE
                        self.holder = idx
                        self._attach_ball()
                        events.append({"type": "off_rebound", "player": idx})
                    else:
                        self.ball_status = BallStatus.HELD_DEFENSE
                        self.holder = idx
                        self.outcome = "def_rebound"
                        terminated = True
                        events.append({"type": "def_rebound", "player": idx})

        # 5) Clocks.
        self.t += 1
        self.def_contest = np.maximum(self.def_contest - 1, 0)
        self.def_recover = np.maximum(self.def_recover - 1, 0)
        self.shot_clock = max(self.shot_clock - 1, 0)
        if (not terminated and self.shot_clock == 0
                and self.ball_status in (BallStatus.HELD_OFFENSE, BallStatus.LOOSE)):
            # Holding the ball, or a loose ball nobody secured before expiry.
            self.outcome = "shot_clock"
            terminated = True
            events.append({"type": "shot_clock"})
        truncated = not terminated and self.t >= int(cfg["max_episode_steps"])
        if truncated:
            self.outcome = "truncated"

        obs = self._observe_all()
        rewards = {a: (reward_off if a.startswith("offense") else -reward_off) for a in self.agents}
        terms = {a: terminated for a in self.agents}
        truncs = {a: truncated for a in self.agents}
        info = self._info(events)
        infos = {a: info for a in self.agents}
        if terminated or truncated:
            self.agents = []
        if self.render_mode == "human":
            self.render()
        return obs, rewards, terms, truncs, infos

    # --------------------------------------------------------------- dynamics
    @staticmethod
    def _clamp_xy(p: np.ndarray) -> np.ndarray:
        return np.array([
            min(max(p[0], PLAYER_RADIUS), COURT_WIDTH - PLAYER_RADIUS),
            min(max(p[1], PLAYER_RADIUS), COURT_DEPTH - PLAYER_RADIUS),
        ])

    @staticmethod
    def _accelerate(v: np.ndarray, move: int, speed_scale: float, dt: float) -> np.ndarray:
        target = np.array(MOVE_DIRS[move]) * MAX_SPEED * speed_scale
        dv = target - v
        max_dv = MAX_ACCEL * dt
        norm = float(np.hypot(dv[0], dv[1]))
        if norm > max_dv:
            dv *= max_dv / norm
        return v + dv

    def _clamp_players(self) -> None:
        lo = PLAYER_RADIUS
        for pos, vel in ((self.off_pos, self.off_vel), (self.def_pos, self.def_vel)):
            for k, hi in ((0, COURT_WIDTH - lo), (1, COURT_DEPTH - lo)):
                out = (pos[:, k] < lo) | (pos[:, k] > hi)
                pos[:, k] = np.clip(pos[:, k], lo, hi)
                vel[out, k] = 0.0

    def _resolve_collisions(self) -> None:
        """Push overlapping players apart (bodies can block drives)."""
        pos = np.concatenate([self.off_pos, self.def_pos])
        min_d = 2.0 * PLAYER_RADIUS
        m = len(pos)
        for _ in range(2):
            for a in range(m):
                for b in range(a + 1, m):
                    d = pos[b] - pos[a]
                    dist = float(np.hypot(d[0], d[1]))
                    if dist < min_d:
                        u = d / dist if dist > 1e-9 else np.array([1.0, 0.0])
                        push = 0.5 * (min_d - dist)
                        pos[a] -= u * push
                        pos[b] += u * push
        n = self.team_size
        self.off_pos[:] = pos[:n]
        self.def_pos[:] = pos[n:]
        lo = PLAYER_RADIUS
        for arr in (self.off_pos, self.def_pos):
            arr[:, 0] = np.clip(arr[:, 0], lo, COURT_WIDTH - lo)
            arr[:, 1] = np.clip(arr[:, 1], lo, COURT_DEPTH - lo)

    def _attach_ball(self) -> None:
        p = self.off_pos[self.holder]
        self.ball_pos[:] = (p[0], p[1], 1.0)
        self.ball_vel[:] = (self.off_vel[self.holder][0], self.off_vel[self.holder][1], 0.0)

    def shot_pressure(self, shooter_pos: np.ndarray) -> float:
        """Defensive pressure on a shot released from ``shooter_pos``.

        Pressure is the max over defenders of ``coef * proximity * facing``,
        where proximity falls linearly to 0 at ``CONTEST_RADIUS * reach`` and
        facing rewards defenders between the shooter and the hoop.
        """
        cfg = self.cfg
        hoop = np.array(HOOP_POS)
        to_hoop = hoop - shooter_pos
        to_hoop /= max(float(np.linalg.norm(to_hoop)), 1e-6)
        best = 0.0
        for j in range(self.team_size):
            rel = self.def_pos[j] - shooter_pos
            d = float(np.linalg.norm(rel))
            radius = CONTEST_RADIUS * self.def_profiles[j].contest_reach
            prox = max(0.0, 1.0 - d / radius)
            if prox <= 0.0:
                continue
            cos = float(rel @ to_hoop) / max(d, 1e-6)
            facing = 0.5 + 0.5 * max(cos, 0.0) if d > 0.3 else 1.0
            coef = cfg["contest_pressure_coef"] if self.def_contest[j] > 0 else cfg["passive_pressure_coef"]
            best = max(best, coef * prox * facing)
        return best

    def _release_shot(self, i: int, option: int) -> tuple[dict[str, Any], float]:
        cfg = self.cfg
        rng = self.np_random
        prof = self.off_profiles[i]
        pos = self.off_pos[i].copy()
        d = dist_to_hoop(pos)
        three = is_three(pos)
        pts = 3 if three else 2
        pressure = self.shot_pressure(pos)
        a_idx, p_idx = divmod(option, NUM_SHOT_POWERS)
        rec: dict[str, Any] = {
            "shooter": i,
            "x": float(pos[0]),
            "y": float(pos[1]),
            "dist": d,
            "is_three": three,
            "points_value": pts,
            "option": option,
            "angle_idx": a_idx,
            "power_idx": p_idx,
            "pressure": pressure,
            "shot_clock": self.shot_clock,
            "t": self.t,
        }
        self.shots.append(rec)
        openness = 1.0 - min(1.0, pressure / cfg["contest_pressure_coef"])
        shaping = float(cfg["open_shot_shaping"]) * openness

        if cfg["shot_model"] == "probabilistic":
            p = self.make_probability(d, pressure, option, prof, pos)
            made = bool(rng.random() < p)
            rec["p_make"] = p
            if made:
                # Resolve immediately: the ball drops through the hoop this step.
                self.flight = {"rec": rec, "made_now": True}
                self.ball_status = BallStatus.IN_FLIGHT
                self.ball_pos[:] = (HOOP_POS[0], HOOP_POS[1], RIM_HEIGHT)
                self.ball_vel[:] = 0.0
            else:
                self.flight = {"rec": rec, "miss_now": True}
                self.ball_status = BallStatus.IN_FLIGHT
            return rec, shaping

        # Physics: aim at the rim center, add release noise and biases.
        hoop = np.array(HOOP_POS)
        away = pos - hoop
        dn = float(np.linalg.norm(away))
        u_away = away / dn if dn > 1e-6 else np.array([0.0, 1.0])
        rel_xy = hoop + max(d, float(cfg["min_release_dist"])) * u_away
        pscale = prof.shot_noise * (1.0 + pressure)
        cf = cfg["noise_aim_close_factor"]
        close = cf + (1.0 - cf) * min(d / cfg["noise_aim_close_dist"], 1.0)
        aim = hoop + rng.normal(0.0, cfg["noise_aim_m"] * close * pscale, 2)
        to_aim = aim - rel_xy
        r = float(np.linalg.norm(to_aim))
        u_away = -to_aim / r if r > 1e-6 else u_away
        theta = math.radians(cfg["shot_angles_deg"][a_idx])
        h = RIM_HEIGHT - RELEASE_HEIGHT
        r = max(r, (h + 0.15) / math.tan(theta))  # keep the ideal trajectory solvable
        v_ideal = math.sqrt(GRAVITY * r * r / (2.0 * math.cos(theta) ** 2 * (r * math.tan(theta) - h)))
        scale = prof.shot_noise * (1.0 + cfg["noise_dist_coef"] * d) * (1.0 + pressure)
        bias = (cfg["shot_power_offsets"][p_idx]
                - cfg["contest_short_bias"] * pressure
                - cfg["range_short_bias"] * max(0.0, d - prof.three_range))
        v = v_ideal * (1.0 + bias + rng.normal(0.0, cfg["noise_speed_rel"] * scale))
        th = theta + math.radians(rng.normal(0.0, cfg["noise_angle_deg"] * scale))
        az = math.atan2(-u_away[1], -u_away[0]) + math.radians(rng.normal(0.0, cfg["noise_azimuth_deg"] * scale))
        vh = v * math.cos(th)
        self.ball_pos[:] = (rel_xy[0], rel_xy[1], RELEASE_HEIGHT)
        self.ball_vel[:] = (vh * math.cos(az), vh * math.sin(az), v * math.sin(th))
        self.ball_status = BallStatus.IN_FLIGHT
        self.flight = {"rec": rec}
        return rec, shaping

    def make_probability(
        self,
        d: float,
        pressure: float,
        option: int,
        prof: PlayerProfile | None = None,
        pos: np.ndarray | None = None,
    ) -> float:
        """Make probability used by the probabilistic shot model.

        ``pos`` (shooter floor position) enables the behind-the-backboard
        penalty; without it only distance, pressure, and option matter.
        """
        cfg = self.cfg
        prof = prof or default_profile()
        a_idx, p_idx = divmod(option, NUM_SHOT_POWERS)
        # Better/worse shooters shift the effective distance.
        d_eff = d * prof.shot_noise + max(0.0, d - prof.three_range) * 0.8
        p = _interp(d_eff, cfg["prob_make_by_dist"])
        p *= cfg["prob_power_factor"][p_idx] * cfg["prob_angle_factor"][a_idx]
        p *= max(0.0, 1.0 - cfg["prob_pressure_penalty"] * pressure)
        if pos is not None and behind_backboard(pos):
            p *= cfg["prob_behind_board_factor"]
        return float(min(max(p, 0.0), 1.0))

    def _rim_bounce(self, at_xy: np.ndarray) -> None:
        """Turn the ball into a loose ball bouncing off the rim."""
        rng = self.np_random
        cfg = self.cfg
        hoop = np.array(HOOP_POS)
        out = at_xy - hoop
        base = math.atan2(out[1], out[0]) if np.linalg.norm(out) > 1e-6 else rng.uniform(0, 2 * math.pi)
        ang = base + rng.uniform(-1.0, 1.0)
        spd = rng.uniform(*cfg["rim_bounce_speed"])
        self.ball_pos[:] = (at_xy[0], at_xy[1], RIM_HEIGHT)
        self.ball_vel[:] = (spd * math.cos(ang), spd * math.sin(ang), rng.uniform(*cfg["rim_bounce_vz"]))
        self.ball_status = BallStatus.LOOSE

    def _rim_contact_clock_reset(self) -> None:
        """A shot that hits the rim resets the shot clock (NBA-style 14 s)."""
        self.shot_clock = max(self.shot_clock, int(self.cfg["offensive_rebound_clock_steps"]))

    def _advance_flight(self, dt: float) -> dict[str, Any] | None:
        """Integrate an in-flight shot; return a result dict once resolved."""
        assert self.flight is not None
        rec = self.flight["rec"]
        if self.flight.get("made_now"):
            self.flight = None  # ball stays IN_FLIGHT at the rim; possession ends
            rec["made"] = True
            return {"made": True, "points": rec["points_value"], "shooter": rec["shooter"]}
        if self.flight.get("miss_now"):
            self.flight = None
            self._rim_bounce(np.array(HOOP_POS) + self.np_random.normal(0, 0.15, 2))
            self._rim_contact_clock_reset()
            rec["made"] = False
            return {"made": False, "points": 0, "shooter": rec["shooter"]}

        hoop = np.array(HOOP_POS)
        sub = int(self.cfg["physics_substeps"])
        h = dt / sub
        g = GRAVITY
        p = self.ball_pos
        v = self.ball_vel
        for _ in range(sub):
            z0 = p[2]
            p_new = p + v * h
            p_new[2] -= 0.5 * g * h * h
            v_new = v.copy()
            v_new[2] -= g * h
            hit = self._backboard_hit(p, p_new)
            if hit is not None:
                if v[1] > 0:
                    # Hit the back of the board: dead ball, falls off as a miss.
                    self.flight = None
                    rec["made"] = False
                    rec["miss_r"] = float(np.linalg.norm(hit[:2] - hoop))
                    rec["blocked_by_backboard"] = True
                    self.ball_pos[:] = (hit[0], BACKBOARD_Y - BALL_RADIUS, hit[2])
                    self.ball_vel[:] = (0.3 * v_new[0], -0.3 * v_new[1], 0.0)
                    self.ball_status = BallStatus.LOOSE
                    return {"made": False, "points": 0, "shooter": rec["shooter"]}
                # Front of the board: bounce back toward the rim (bank shots).
                e = self.cfg["backboard_restitution"]
                # Reflect the part of the substep travelled past the board.
                p_new[1] = BACKBOARD_Y + max(e * (BACKBOARD_Y - p_new[1]), 1e-3)
                v_new[1] = -e * v_new[1]
                rec["banked"] = True
            if z0 >= RIM_HEIGHT > p_new[2] and v_new[2] < 0:
                frac = (z0 - RIM_HEIGHT) / max(z0 - p_new[2], 1e-9)
                cross = p[:2] + frac * (p_new[:2] - p[:2])
                r = float(np.linalg.norm(cross - hoop))
                if r < RIM_RADIUS:
                    self.ball_pos[:] = (cross[0], cross[1], RIM_HEIGHT)
                    self.ball_vel[:] = (0.0, 0.0, v_new[2])
                    self.flight = None
                    rec["made"] = True
                    rec["miss_r"] = r
                    return {"made": True, "points": rec["points_value"], "shooter": rec["shooter"]}
                if r < RIM_RADIUS + BALL_RADIUS + 0.35:  # rim / backboard contact
                    self.flight = None
                    rec["made"] = False
                    rec["miss_r"] = r
                    self._rim_bounce(cross)
                    self._rim_contact_clock_reset()
                    return {"made": False, "points": 0, "shooter": rec["shooter"]}
            p[:] = p_new
            v[:] = v_new
            if p[2] <= BALL_RADIUS:  # air ball: hits the floor
                p[2] = BALL_RADIUS
                self.flight = None
                rec["made"] = False
                rec["miss_r"] = float(np.linalg.norm(p[:2] - hoop))
                self.ball_status = BallStatus.LOOSE
                self._bounce_walls()
                return {"made": False, "points": 0, "shooter": rec["shooter"]}
            self._bounce_walls()
        return None

    @staticmethod
    def _backboard_hit(p: np.ndarray, p_new: np.ndarray) -> np.ndarray | None:
        """Point where the segment ``p -> p_new`` crosses the backboard, if it does."""
        by = BACKBOARD_Y
        if (p[1] - by) * (p_new[1] - by) > 0 or p[1] == p_new[1]:
            return None
        frac = (p[1] - by) / (p[1] - p_new[1])
        hit = p + frac * (p_new - p)
        if (abs(hit[0] - HOOP_POS[0]) <= BACKBOARD_HALF_WIDTH
                and BACKBOARD_BOTTOM <= hit[2] <= BACKBOARD_TOP):
            return hit
        return None

    def _bounce_walls(self) -> None:
        p, v = self.ball_pos, self.ball_vel
        for k, hi in ((0, COURT_WIDTH), (1, COURT_DEPTH)):
            if p[k] < 0.0:
                p[k] = -p[k]
                v[k] = -0.5 * v[k]
            elif p[k] > hi:
                p[k] = 2 * hi - p[k]
                v[k] = -0.5 * v[k]
            p[k] = min(max(p[k], 0.0), hi)

    def _advance_loose(self, dt: float) -> None:
        cfg = self.cfg
        sub = int(cfg["physics_substeps"])
        h = dt / sub
        p, v = self.ball_pos, self.ball_vel
        for _ in range(sub):
            if p[2] > BALL_RADIUS or v[2] > 0:
                p += v * h
                v[2] -= GRAVITY * h
                if p[2] <= BALL_RADIUS:
                    p[2] = BALL_RADIUS
                    v[2] = -v[2] * cfg["floor_restitution"]
                    if v[2] < 0.5:
                        v[2] = 0.0
            else:
                p[2] = BALL_RADIUS
                v[2] = 0.0
                sp = float(np.hypot(v[0], v[1]))
                if sp > 0:
                    new_sp = max(0.0, sp - cfg["floor_friction"] * h)
                    v[:2] *= new_sp / sp
                p[:2] += v[:2] * h
            self._bounce_walls()

    def _try_grab(self) -> tuple[str, int] | None:
        if self.ball_pos[2] > REACH_HEIGHT:
            return None
        reach = REBOUND_RADIUS + PLAYER_RADIUS
        best: tuple[float, str, int] | None = None
        for side, arr in (("offense", self.off_pos), ("defense", self.def_pos)):
            for k in range(self.team_size):
                d = float(np.hypot(arr[k][0] - self.ball_pos[0], arr[k][1] - self.ball_pos[1]))
                if d <= reach and (best is None or d < best[0]):
                    best = (d, side, k)
        return None if best is None else (best[1], best[2])

    # ------------------------------------------------------------ observation
    def _base_obs(self) -> np.ndarray:
        L = self.layout
        o = np.zeros(L.dim, dtype=np.float32)
        scale = np.array([COURT_WIDTH, COURT_DEPTH])
        for i in range(self.team_size):
            o[L.off_pos[i]] = self.off_pos[i] / scale
            o[L.off_vel[i]] = self.off_vel[i] / MAX_SPEED
            o[L.def_pos[i]] = self.def_pos[i] / scale
            o[L.def_vel[i]] = self.def_vel[i] / MAX_SPEED
            o[L.def_contest[i]] = self.def_contest[i] / max(1, self.cfg["contest_steps"])
            o[L.def_recover[i]] = self.def_recover[i] / max(1, self.cfg["steal_fail_recover_steps"])
        o[L.ball_pos] = self.ball_pos / np.array([COURT_WIDTH, COURT_DEPTH, RIM_HEIGHT])
        o[L.ball_vel] = np.clip(self.ball_vel / BALL_VEL_SCALE, -5, 5)
        o[L.ball_status.start + int(self.ball_status)] = 1.0
        if self.ball_status == BallStatus.HELD_OFFENSE:
            o[L.holder.start + self.holder] = 1.0
        o[L.shot_clock] = self.shot_clock / self.cfg["shot_clock_steps"]
        ref = self.ball_pos[:2]
        hv = np.array(HOOP_POS) - ref
        o[L.hoop_vec] = hv / scale
        o[L.hoop_dist] = float(np.hypot(*hv)) / THREE_PT_DIST
        o[L.in_three] = float(is_three(ref))
        dd = np.hypot(self.def_pos[:, 0] - ref[0], self.def_pos[:, 1] - ref[1])
        o[L.nearest_def_dist] = float(dd.min()) / THREE_PT_DIST
        return o

    def _observe_all(self) -> dict[str, np.ndarray]:
        base = self._base_obs()
        L = self.layout
        out = {}
        for a in self.possible_agents if not self.agents else self.agents:
            o = base.copy()
            o[L.self_idx.start + int(a.rsplit("_", 1)[1])] = 1.0
            out[a] = o
        return out

    def _info(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "t": self.t,
            "ball_status": int(self.ball_status),
            "shot_clock": self.shot_clock,
            "events": events,
            "points": self.points,
            "outcome": self.outcome,
        }

    def get_state(self) -> dict[str, Any]:
        """Return a copy of the raw simulator state (meters, for rendering/analysis)."""
        return {
            "off_pos": self.off_pos.copy(),
            "off_vel": self.off_vel.copy(),
            "def_pos": self.def_pos.copy(),
            "def_vel": self.def_vel.copy(),
            "def_contest": self.def_contest.copy(),
            "def_recover": self.def_recover.copy(),
            "ball_pos": self.ball_pos.copy(),
            "ball_vel": self.ball_vel.copy(),
            "ball_status": BallStatus(self.ball_status),
            "holder": self.holder,
            "shot_clock": self.shot_clock,
            "shot_clock_max": self.cfg["shot_clock_steps"],
            "dt": self.cfg["dt"],
            "t": self.t,
            "points": self.points,
            "outcome": self.outcome,
            "shots": [dict(s) for s in self.shots],
        }

    # ---------------------------------------------------------------- render
    def render(self) -> np.ndarray | None:
        """Render the current frame.

        Returns:
            An RGB array if ``render_mode == "rgb_array"``, else ``None``.
        """
        if self.render_mode is None:
            return None
        from hoops import render as rendering

        if self._fig is None:
            if self.render_mode == "rgb_array":
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                self._fig = Figure(figsize=(6, 5.8), dpi=80)
                FigureCanvasAgg(self._fig)
            else:
                import matplotlib.pyplot as plt

                plt.ion()
                self._fig = plt.figure(figsize=(6, 5.8), dpi=80)
            self._ax = self._fig.add_subplot(111)
        rendering.draw_frame(self._ax, self.get_state(), clear=True)
        if self.render_mode == "rgb_array":
            self._fig.canvas.draw()
            return np.asarray(self._fig.canvas.buffer_rgba())[..., :3].copy()
        import matplotlib.pyplot as plt

        plt.pause(1.0 / self.metadata["render_fps"])
        return None

    def close(self) -> None:
        """Release rendering resources."""
        if self._fig is not None and self.render_mode == "human":
            import matplotlib.pyplot as plt

            plt.close(self._fig)
        self._fig = None
        self._ax = None


# Backwards-compatible constant (1v1 observation length).
OBS_DIM: int = obs_dim(1)


# ---- single side -----------------------------------------------------------

class OpponentPolicy(Protocol):
    """Minimal interface for the frozen opponent used by ``SingleSideEnv``."""

    def act(self, obs: np.ndarray) -> int:
        """Return a discrete action for the opponent side."""
        ...


class SingleSideEnv(gym.Env):
    """Gymnasium env that trains one side while the other is scripted/frozen.

    The learner sees only its own observation and action space. At each step
    the wrapper queries ``opponent_policy`` for the other agent's action and
    forwards both actions to the underlying ``ParallelEnv``.
    """

    metadata: dict[str, Any] = {"render_modes": ["human", "rgb_array"]}

    def __init__(
        self,
        parallel_env: ParallelEnv,
        side: str,
        opponent_policy: OpponentPolicy,
    ) -> None:
        """Wrap a parallel Hoops env for single-side training.

        Args:
            parallel_env: Instantiated ``HoopsEnv`` (or compatible ParallelEnv).
            side: ``\"offense\"`` or ``\"defense\"`` (maps to ``offense_0`` /
                ``defense_0``).
            opponent_policy: Policy providing actions for the other side.
        """
        if side not in ("offense", "defense"):
            raise ValueError("side must be 'offense' or 'defense'")
        if getattr(parallel_env, "team_size", 1) != 1:
            raise ValueError("SingleSideEnv currently supports team_size=1 only")
        self.env = parallel_env
        self.side = side
        self.agent = f"{side}_0"
        self.opponent = "defense_0" if side == "offense" else "offense_0"
        self.opponent_policy = opponent_policy
        self.observation_space = parallel_env.observation_space(self.agent)
        self.action_space = parallel_env.action_space(self.agent)
        self.render_mode = getattr(parallel_env, "render_mode", None)
        self._opp_obs: np.ndarray | None = None

    def set_opponent(self, opponent_policy: OpponentPolicy) -> None:
        """Swap the frozen opponent (takes effect immediately)."""
        self.opponent_policy = opponent_policy

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the underlying parallel env and return the learner observation.

        Args:
            seed: Optional RNG seed.
            options: Forwarded to the parallel env reset.

        Returns:
            ``(observation, info)`` for the learner side only.
        """
        super().reset(seed=seed)
        obs, infos = self.env.reset(seed=seed, options=options)
        self._opp_obs = obs[self.opponent]
        return obs[self.agent], infos[self.agent]

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Step with the learner action plus an opponent action from the policy.

        Args:
            action: Discrete action for the learner side.

        Returns:
            Standard Gymnasium ``(obs, reward, terminated, truncated, info)``.
        """
        if self._opp_obs is None:
            raise RuntimeError("call reset() before step()")
        opp_action = int(self.opponent_policy.act(self._opp_obs))
        obs, rew, term, trunc, infos = self.env.step(
            {self.agent: int(action), self.opponent: opp_action}
        )
        self._opp_obs = obs[self.opponent]
        info = dict(infos[self.agent])
        info["opponent_action"] = opp_action
        return (
            obs[self.agent],
            float(rew[self.agent]),
            bool(term[self.agent]),
            bool(trunc[self.agent]),
            info,
        )

    def render(self) -> np.ndarray | None:
        """Delegate rendering to the underlying parallel env."""
        return self.env.render()

    def close(self) -> None:
        """Close the underlying parallel env."""
        self.env.close()
