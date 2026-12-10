"""API and integration tests for the Hoops environment and baselines."""

from __future__ import annotations

import time

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from hoops import env as C
from hoops.render import estimate_make_prob
from hoops.env import BallStatus
from hoops.env import (
    DEFENSE_ACTION_N,
    OBS_DIM,
    OFFENSE_ACTION_N,
    HoopsEnv,
    ObsLayout,
)
from hoops.scripted import RandomPolicy, ScriptedDefense, ScriptedOffense
from hoops.env import SingleSideEnv

SHOT_MODELS = ["physics", "probabilistic"]


def _rollout(env: HoopsEnv, off, de, seed: int, check=None) -> int:
    obs, _ = env.reset(seed=seed)
    steps = 0
    while env.agents:
        acts = {}
        for a in env.agents:
            pol = off if a.startswith("offense") else de
            acts[a] = pol.act(obs[a])
        obs, _, _, _, _ = env.step(acts)
        steps += 1
        if check is not None:
            check(env, obs)
    return steps


@pytest.mark.parametrize("shot_model", SHOT_MODELS)
def test_parallel_api_test(shot_model: str) -> None:
    """``HoopsEnv`` passes PettingZoo ``parallel_api_test``."""
    env = HoopsEnv(config={"shot_model": shot_model})
    parallel_api_test(env, num_cycles=1000)
    assert env.action_space("offense_0").n == OFFENSE_ACTION_N == 18
    assert env.action_space("defense_0").n == DEFENSE_ACTION_N == 11
    assert env.observation_space("offense_0").shape == (OBS_DIM,)


def test_team_size_two_runs() -> None:
    """The env is parameterized by team size and still passes the API test."""
    env = HoopsEnv(team_size=2)
    assert env.possible_agents == ["offense_0", "offense_1", "defense_0", "defense_1"]
    parallel_api_test(env, num_cycles=300)
    _rollout(env, ScriptedOffense(team_size=2), ScriptedDefense(team_size=2), seed=0)


def test_is_three() -> None:
    hx, hy = C.HOOP_POS
    assert not C.is_three((hx, hy + 2.0))
    assert C.is_three((hx, hy + 7.5))
    assert C.is_three((hx + 6.9, 1.0))  # corner three
    assert not C.is_three((hx + 6.5, 1.0))


@pytest.mark.parametrize("shot_model", SHOT_MODELS)
def test_random_rollouts_stay_in_bounds(shot_model: str) -> None:
    """Players and ball stay inside the court for random rollouts."""
    env = HoopsEnv(config={"shot_model": shot_model})
    rng = np.random.default_rng(0)
    off, de = RandomPolicy(OFFENSE_ACTION_N, rng), RandomPolicy(DEFENSE_ACTION_N, rng)
    space = env.observation_space("offense_0")

    def check(e: HoopsEnv, obs: dict) -> None:
        for pos in (e.off_pos, e.def_pos):
            assert np.all(pos[:, 0] >= 0) and np.all(pos[:, 0] <= C.COURT_WIDTH)
            assert np.all(pos[:, 1] >= 0) and np.all(pos[:, 1] <= C.COURT_DEPTH)
        b = e.ball_pos
        assert 0 <= b[0] <= C.COURT_WIDTH and 0 <= b[1] <= C.COURT_DEPTH
        assert 0 <= b[2] < 20.0
        for o in obs.values():
            assert space.contains(o)

    for ep in range(60):
        _rollout(env, off, de, seed=ep, check=check)


def test_exactly_one_ball_status() -> None:
    """Exactly one ball-status flag is active in every observation."""
    env = HoopsEnv()
    L = ObsLayout(1)
    rng = np.random.default_rng(1)
    off, de = RandomPolicy(OFFENSE_ACTION_N, rng), ScriptedDefense(rng=rng)
    seen: set[int] = set()

    def check(e: HoopsEnv, obs: dict) -> None:
        for o in obs.values():
            flags = o[L.ball_status]
            assert flags.sum() == 1.0 and set(np.unique(flags)) <= {0.0, 1.0}
            seen.add(int(np.argmax(flags)))
        holder = obs["offense_0"][L.holder]
        assert holder.sum() == (1.0 if e.ball_status == BallStatus.HELD_OFFENSE else 0.0)

    for ep in range(100):
        _rollout(env, off, de, seed=ep, check=check)
    assert {BallStatus.HELD_OFFENSE, BallStatus.IN_FLIGHT, BallStatus.LOOSE} <= seen


@pytest.mark.parametrize("shot_model", SHOT_MODELS)
def test_every_episode_terminates(shot_model: str) -> None:
    """Every episode ends within the hard step cap under several policy pairs."""
    env = HoopsEnv(config={"shot_model": shot_model})
    cap = env.cfg["max_episode_steps"]
    rng = np.random.default_rng(2)
    pairs = [
        (RandomPolicy(OFFENSE_ACTION_N, rng), RandomPolicy(DEFENSE_ACTION_N, rng)),
        (ScriptedOffense(rng=rng), ScriptedDefense(rng=rng)),
        (RandomPolicy(1, rng), RandomPolicy(1, rng)),  # both always stay
    ]
    for off, de in pairs:
        for ep in range(40):
            steps = _rollout(env, off, de, seed=ep)
            assert 1 <= steps <= cap
            assert env.outcome in {"make", "steal", "def_rebound", "shot_clock", "truncated"}
    # Standing still with the ball is a shot-clock violation at exactly 24 s.
    _rollout(env, RandomPolicy(1, rng), RandomPolicy(1, rng), seed=0)
    assert env.outcome == "shot_clock" and env.t == C.SHOT_CLOCK_STEPS


def test_rewards_zero_sum_and_points() -> None:
    env = HoopsEnv()
    rng = np.random.default_rng(3)
    off, de = ScriptedOffense(rng=rng), ScriptedDefense(rng=rng)
    for ep in range(100):
        obs, _ = env.reset(seed=ep)
        total = 0.0
        while env.agents:
            obs, r, _, _, _ = env.step({"offense_0": off.act(obs["offense_0"]),
                                        "defense_0": de.act(obs["defense_0"])})
            assert r["offense_0"] == -r["defense_0"]
            total += r["offense_0"]
        assert total == env.points
        if env.outcome == "make":
            assert env.points == (3 if env.shots[-1]["is_three"] else 2)
        else:
            assert env.points == 0


def test_seeding_is_deterministic() -> None:
    def trace(seed: int) -> list[float]:
        env = HoopsEnv()
        rng = np.random.default_rng(0)
        off, de = RandomPolicy(OFFENSE_ACTION_N, rng), RandomPolicy(DEFENSE_ACTION_N, rng)
        out = []
        obs, _ = env.reset(seed=seed)
        while env.agents:
            obs, r, _, _, _ = env.step({"offense_0": off.act(obs["offense_0"]),
                                        "defense_0": de.act(obs["defense_0"])})
            out.append(float(obs["offense_0"].sum()) + r["offense_0"])
        return out

    assert trace(5) == trace(5)


def test_shot_calibration_ranges() -> None:
    """Make probabilities land in documented bands (physics model)."""
    n = 800
    layup_open = max(estimate_make_prob(1.0, o, n=n) for o in (7, 8))
    mid_open = estimate_make_prob(4.0, 4, n=n)
    three_open = estimate_make_prob(7.4, 4, n=n)
    three_contested = estimate_make_prob(7.4, 4, defender_gap=1.0, contest=True, n=n)
    deep_open = estimate_make_prob(10.5, 4, n=n)
    assert 0.40 <= layup_open <= 0.75
    assert 0.35 <= mid_open <= 0.70
    assert 0.25 <= three_open <= 0.50
    assert three_contested < three_open - 0.08
    assert deep_open < three_open
    # Probabilistic model uses the same bands.
    cfg = {"shot_model": "probabilistic"}
    p3 = estimate_make_prob(7.4, 4, n=n, config=cfg)
    assert 0.25 <= p3 <= 0.50
    assert estimate_make_prob(7.4, 4, 1.0, True, n=n, config=cfg) < p3 - 0.05


def test_behind_backboard_geometry() -> None:
    hx, hy = C.HOOP_POS
    assert C.behind_backboard((hx, 0.6))
    assert C.behind_backboard((hx + 0.5, 0.5))
    assert not C.behind_backboard((hx, hy + 2.0))  # in front
    assert not C.behind_backboard((hx + 3.0, 0.8))  # baseline, line passes beside the board


@pytest.mark.parametrize("shot_model", SHOT_MODELS)
def test_shots_from_behind_backboard_mostly_miss(shot_model: str) -> None:
    """Shots through the back of the board miss far more than the same shot from the front."""
    cfg = {"shot_model": shot_model}
    best = {}
    for name, ang in (("behind", -90.0), ("front", 90.0)):
        best[name] = max(estimate_make_prob(1.0, o, n=300, angle_deg=ang, config=cfg) for o in range(9))
    assert best["behind"] <= 0.10
    assert best["front"] >= 0.40


@pytest.mark.parametrize("shot_model", SHOT_MODELS)
def test_scripted_vs_scripted_points_per_possession(shot_model: str) -> None:
    """Scripted offense vs scripted defense yields a plausible PPP."""
    env = HoopsEnv(config={"shot_model": shot_model})
    rng = np.random.default_rng(4)
    off, de = ScriptedOffense(rng=rng), ScriptedDefense(rng=rng)
    n = 300
    pts = 0
    for ep in range(n):
        _rollout(env, off, de, seed=ep)
        pts += env.points
    ppp = pts / n
    assert 0.7 <= ppp <= 1.5, ppp
    # Scripted offense should beat a random defense, and vice versa.
    rand_def = RandomPolicy(DEFENSE_ACTION_N, rng)
    pts_vs_rand = sum((_rollout(env, off, rand_def, seed=ep), env.points)[1] for ep in range(100))
    assert pts_vs_rand / 100 > ppp


def test_single_side_wrapper() -> None:
    for side, opp in (("offense", ScriptedDefense()), ("defense", ScriptedOffense())):
        env = SingleSideEnv(HoopsEnv(), side, opp)
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(env.action_space.sample())
            total += r
            done = term or trunc
        assert ("opponent_action" in info)
        env.close()


def test_render_rgb_array() -> None:
    env = HoopsEnv(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3
    env.close()


def test_steps_per_second_benchmark() -> None:
    """Environment throughput under random actions is high enough for laptop training."""
    env = HoopsEnv()
    rng = np.random.default_rng(5)
    env.reset(seed=0)
    acts_o = rng.integers(OFFENSE_ACTION_N, size=20000)
    acts_d = rng.integers(DEFENSE_ACTION_N, size=20000)
    t0 = time.perf_counter()
    for k in range(20000):
        if not env.agents:
            env.reset()
        env.step({"offense_0": int(acts_o[k]), "defense_0": int(acts_d[k])})
    sps = 20000 / (time.perf_counter() - t0)
    print(f"SPS: {sps:.0f}")
    assert sps > 3000


def test_fixed_profile_pairing_config() -> None:

    env = HoopsEnv(config={"profiles": "slasher/perimeter_pest"})
    for seed in (0, None):
        env.reset(seed=seed)
        assert env.off_profiles[0].name == "slasher" and env.def_profiles[0].name == "perimeter_pest"
    with pytest.raises(ValueError):
        HoopsEnv(config={"profiles": "slasher/nobody"})
