"""Tests for the agents (BC, PPO, demo loss), training regimes, opponent pool, and evaluation.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from hoops.agents import (
    BCAgent,
    collect_scripted_demos,
    compute_gae,
    load_policy,
    PolicyNetwork,
    PPOAgent,
    train_behavior_cloning,
)
from hoops.env import DEFENSE_ACTION_N, OBS_DIM, OFFENSE_ACTION_N, HoopsEnv, SingleSideEnv
from hoops.evaluation import (
    discover_policies,
    play_matchup,
    policy_behavior,
    ppp_matrix,
    regime_tables,
    run_round_robin,
    shot_timing_histogram,
    summarize,
)
from hoops.scripted import ScriptedDefense, ScriptedOffense
from hoops.training import REGIME_FNS, OpponentPool, read_jsonl


# ---- test agents -----------------------------------------------------------

def test_compute_gae_matches_manual() -> None:
    r = np.array([0.0, 0.0, 2.0], dtype=np.float32)
    v = np.array([0.5, 0.7, 1.0], dtype=np.float32)
    g, lam = 0.9, 0.8
    adv, tgt = compute_gae(r, v, 0.0, g, lam)
    d = r + g * np.append(v[1:], 0.0) - v
    expected = np.array([d[0] + g * lam * (d[1] + g * lam * d[2]), d[1] + g * lam * d[2], d[2]])
    assert np.allclose(adv, expected, atol=1e-6)
    assert np.allclose(tgt, expected + v, atol=1e-6)


def _demos(n: int = 150) -> dict:
    return collect_scripted_demos(HoopsEnv(), ScriptedOffense(rng=np.random.default_rng(0)),
                                  ScriptedDefense(rng=np.random.default_rng(1)), n_possessions=n, seed=0)


def test_collect_demos_and_bc_learns() -> None:
    demos = _demos()
    assert demos["offense_obs"].shape[1] == OBS_DIM
    assert len(demos["offense_obs"]) == len(demos["defense_actions"])
    assert demos["offense_actions"].max() < OFFENSE_ACTION_N
    assert demos["defense_actions"].max() < DEFENSE_ACTION_N
    agent = BCAgent(OBS_DIM, OFFENSE_ACTION_N, seed=0)
    agent.set_demos(demos["offense_obs"], demos["offense_actions"])
    losses, accs = agent.train(8, verbose=False)
    assert losses[-1] < losses[0] and accs[-1] > 0.6
    m = train_behavior_cloning(PolicyNetwork(OBS_DIM, DEFENSE_ACTION_N), demos, side="defense", n_epochs=3)
    assert 0 < m["acc"] <= 1


def test_ppo_update_and_checkpoint_roundtrip(tmp_path) -> None:
    torch.manual_seed(0)
    env = SingleSideEnv(HoopsEnv(), "defense", ScriptedOffense(rng=np.random.default_rng(0)))
    env.reset(seed=0)
    demos = _demos(40)
    agent = PPOAgent(OBS_DIM, DEFENSE_ACTION_N, params={"n_steps": 256, "epochs": 2, "auxiliary_weight": 0.1},
                     demos=(demos["defense_obs"], demos["defense_actions"]))
    before = [p.clone() for p in agent.pnetwork.parameters()]
    stats = agent.update(env)
    assert all(np.isfinite(v) for v in stats.values())
    assert any(not torch.equal(a, b) for a, b in zip(before, agent.pnetwork.parameters()))
    curve = agent.train(env, 512, eval_fn=lambda a: a.evaluate(env, n_rollouts=3)[0])
    assert curve.shape == (2, 2) and curve[-1, 0] == 512

    path = tmp_path / "def.pt"
    agent.save_checkpoint(path)
    opp = load_policy(path)
    obs = HoopsEnv().reset(seed=0)[0]["defense_0"]
    assert 0 <= opp.act(obs) < DEFENSE_ACTION_N
    # A loaded policy works as the frozen opponent of the other side.
    off_env = SingleSideEnv(HoopsEnv(), "offense", opp)
    off_env.reset(seed=1)
    off_env.step(0)


def test_make_bc_ppo_agent_both_sides() -> None:
    import pytest

    from hoops.agents import make_bc_ppo_agent, make_demos

    demos = make_demos(n_possessions=60, seed=0)
    for side, n_act in (("offense", OFFENSE_ACTION_N), ("defense", DEFENSE_ACTION_N)):
        agent, m = make_bc_ppo_agent(side, demos, bc_epochs=3, ppo_params={"n_steps": 128, "epochs": 1})
        assert agent.action_size == n_act and agent.demo_weight > 0
        assert agent.expert_states is not None and 0 < m["bc_acc"] <= 1
    with pytest.raises(ValueError):
        make_bc_ppo_agent("offense", demos, ppo_params={"auxiliary_weight": 0.0})


def test_demo_weight_schedule() -> None:
    const = PPOAgent(OBS_DIM, OFFENSE_ACTION_N)
    assert const.demo_weight_at(0) == const.demo_weight_at(10**7) == 0.1
    ann = PPOAgent(OBS_DIM, OFFENSE_ACTION_N, params={
        "auxiliary_weight": 0.1, "auxiliary_weight_final": 0.0,
        "auxiliary_anneal_start": 1000, "auxiliary_anneal_steps": 2000})
    assert ann.demo_weight_at(0) == ann.demo_weight_at(1000) == 0.1
    assert np.isclose(ann.demo_weight_at(2000), 0.05)
    assert ann.demo_weight_at(3000) == ann.demo_weight_at(10**7) == 0.0


# ---- test training ---------------------------------------------------------

def test_pfsp_prefers_opponents_the_learner_loses_to() -> None:
    pool = OpponentPool(pfsp_power=2.0, pfsp_epsilon=0.1)
    for _ in range(3):
        pool.add(None, {"step": 0}, policy=PolicyNetwork(OBS_DIM, DEFENSE_ACTION_N))
    pool.update_win_rates(0, wins=95, games=100)  # learner crushes opponent 0
    pool.update_win_rates(2, wins=5, games=100)   # learner loses to opponent 2
    probs = pool.pfsp_probs()
    assert np.isclose(probs.sum(), 1.0)
    assert probs[2] > probs[1] > probs[0] > 0  # epsilon keeps every opponent possible
    rng = np.random.default_rng(0)
    counts = np.bincount([pool.sample_pfsp(rng)["id"] for _ in range(2000)], minlength=3)
    assert counts[2] > counts[0] * 3
    counts_u = np.bincount([pool.sample_uniform(rng)["id"] for _ in range(3000)], minlength=3)
    assert counts_u.min() > 800


def test_pool_snapshots_are_frozen_copies(tmp_path) -> None:
    net = PolicyNetwork(OBS_DIM, DEFENSE_ACTION_N)
    pool = OpponentPool()
    pool.add(tmp_path / "snap.pt", {"step": 7}, policy=net)
    with np.errstate(all="ignore"):
        for p in net.parameters():
            p.data.add_(1.0)  # later training must not change the snapshot
    snap = pool.entries[0]["policy"]
    assert not all((a == b).all() for a, b in zip(snap.parameters(), net.parameters()))
    assert load_policy(tmp_path / "snap.pt").a_size == DEFENSE_ACTION_N


TINY = {
    "ppo": {"total_timesteps": 2048, "n_steps": 512, "epochs": 1},
    "bc": {"demo_possessions": 30, "epochs": 2},
    "regime": {"pool_add_every_steps": 1024},
    "eval": {"curve_every_steps": 1024, "n_possessions": 5},
}


@pytest.mark.parametrize("regime,side", [("scripted", "offense"), ("scripted", "defense"),
                                         ("self_play", None), ("uniform_pool", None), ("pfsp", None)])
def test_regime_tiny_run(tmp_path, regime: str, side: str | None) -> None:
    cfg = {**TINY, "logging": {"run_dir": str(tmp_path)}}
    summary = REGIME_FNS[regime](cfg, side, 0)
    sides = [side] if regime == "scripted" else ["offense", "defense"]
    assert set(summary["final_ppp_vs_scripted"]) == set(sides)
    out = tmp_path / (f"scripted_{side}" if side else regime) / "seed0"
    for s in sides:
        assert load_policy(out / f"{s}.pt").a_size > 0
        curve = [r for r in read_jsonl(out / "eval.jsonl") if r["side"] == s]
        assert [r["step"] for r in curve] == [0, 1024, 2048]
    recs = read_jsonl(out / "metrics.jsonl")
    assert {r["side"] for r in recs} == set(sides)
    assert json.loads((out / "summary.json").read_text())["regime"] == regime
    if regime in ("uniform_pool", "pfsp"):
        assert all(r["opponent"].startswith("pool:") for r in recs)
        # BC snapshot + one at 1024 + one at 2048 for each side
        assert all(len(v) == 3 for v in summary["pools"].values())
    if regime == "self_play":
        assert all(r["opponent"] == "current" for r in recs)


@pytest.mark.parametrize("regime,side", [("scripted", "defense"), ("pfsp", None)])
def test_resume_extends_run_continuously(tmp_path, regime: str, side: str | None) -> None:
    cfg = {**TINY, "logging": {"run_dir": str(tmp_path), "state_every_steps": 1024}}
    REGIME_FNS[regime](cfg, side, 0)
    out = tmp_path / (f"scripted_{side}" if side else regime) / "seed0"
    assert (out / "train_state.pt").exists()

    longer = {**cfg, "ppo": {**TINY["ppo"], "total_timesteps": 4096}}
    summary = REGIME_FNS[regime](longer, side, 0, resume=True)
    sides = [side] if side else ["offense", "defense"]
    assert summary["steps"] == {s: 4096 for s in sides}
    for s in sides:
        steps = [r["step"] for r in read_jsonl(out / "eval.jsonl") if r["side"] == s]
        assert steps == [0, 1024, 2048, 3072, 4096]  # one continuous curve, no duplicates
        m = [r["step"] for r in read_jsonl(out / "metrics.jsonl") if r["side"] == s]
        assert m == sorted(m) and m[-1] == 4096 and len(set(m)) == len(m)
    if regime == "pfsp":
        # BC + 1024 + 2048 snapshots, then 3072 + 4096 after resuming; win stats carried over.
        assert all(len(v) == 5 for v in summary["pools"].values())
        assert all(sum(e["times_sampled"] for e in v) > 0 for v in summary["pools"].values())

    # Resuming at the same budget is a no-op that keeps the logs intact.
    REGIME_FNS[regime](longer, side, 0, resume=True)
    assert len([r for r in read_jsonl(out / "eval.jsonl") if r["side"] == sides[0]]) == 5


def test_resume_after_interruption_drops_unsaved_logs(tmp_path) -> None:
    cfg = {**TINY, "logging": {"run_dir": str(tmp_path), "state_every_steps": 1024}}
    REGIME_FNS["self_play"](cfg, None, 0)
    out = tmp_path / "self_play" / "seed0"
    # Simulate a crash after the saved state: extra log lines, no updated state.
    with open(out / "eval.jsonl", "a") as fh:
        fh.write(json.dumps({"step": 3072, "side": "offense", "ppp_vs_scripted": 9.9}) + "\n")
    longer = {**cfg, "ppo": {**TINY["ppo"], "total_timesteps": 3072}}
    REGIME_FNS["self_play"](longer, None, 0, resume=True)
    recs = [r for r in read_jsonl(out / "eval.jsonl") if r["side"] == "offense"]
    assert [r["step"] for r in recs] == [0, 1024, 2048, 3072]
    assert recs[-1]["ppp_vs_scripted"] != 9.9

    # Without --resume the run starts over and old logs are cleared.
    REGIME_FNS["self_play"](cfg, None, 0)
    assert [r["step"] for r in read_jsonl(out / "eval.jsonl") if r["side"] == "offense"] == [0, 1024, 2048]


def test_resume_with_annealed_demo_loss(tmp_path) -> None:
    cfg = {**TINY, "logging": {"run_dir": str(tmp_path), "state_every_steps": 1024}}
    REGIME_FNS["scripted"](cfg, "offense", 0)
    out = tmp_path / "scripted_offense" / "seed0"
    # Extend 2048 -> 4096 with the demo weight annealed 0.1 -> 0 over 2048..3072.
    longer = {**cfg, "ppo": {**TINY["ppo"], "total_timesteps": 4096, "auxiliary_weight_final": 0.0,
                             "auxiliary_anneal_start": 2048, "auxiliary_anneal_steps": 1024}}
    REGIME_FNS["scripted"](longer, "offense", 0, resume=True)
    w = {r["step"]: r["demo_weight"] for r in read_jsonl(out / "metrics.jsonl")}
    # Logged at the end of each 512-step update, with the weight set at its start.
    assert w[512] == w[2048] == 0.1
    assert np.isclose(w[3072], 0.05) and w[3584] == w[4096] == 0.0
    assert json.loads((out / "config.json").read_text())["ppo"]["auxiliary_anneal_start"] == 2048


# ---- test eval -------------------------------------------------------------

TINY_EVAL = {
    "ppo": {"total_timesteps": 1024, "n_steps": 512, "epochs": 1},
    "bc": {"demo_possessions": 20, "epochs": 1},
    "regime": {"pool_add_every_steps": 1024},
    "eval": {"curve_every_steps": 1024, "n_possessions": 3},
}


def test_metrics_on_scripted_matchup() -> None:
    eps = play_matchup(ScriptedOffense(rng=np.random.default_rng(0)), ScriptedDefense(rng=np.random.default_rng(1)),
                       40, seed=3)
    m = summarize(eps)
    assert m["possessions"] == 40
    assert m["ppp"] == pytest.approx(np.mean([e["points"] for e in eps]))
    assert 0 <= m["three_rate"] <= 1 and 0 <= m["steal_rate"] <= 1 and m["fga_per_poss"] > 0
    outcomes = m["steal_rate"] + m["shot_clock_violation_rate"] + m["def_rebound_rate"]
    assert outcomes <= 1.0
    counts, edges = shot_timing_histogram(eps)
    assert counts.sum() == sum(len(e["shots"]) for e in eps) and edges[-1] == pytest.approx(24.0)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    cfg = {**TINY_EVAL, "logging": {"run_dir": str(root)}}
    REGIME_FNS["scripted"](cfg, "offense", 0)
    REGIME_FNS["self_play"](cfg, None, 0)
    REGIME_FNS["self_play"](cfg, None, 1)
    return root


def test_round_robin_and_tables(runs) -> None:
    pol = discover_policies(runs)
    assert [p["name"] for p in pol["offense"]] == ["scripted_bot", "scripted_s0", "self_play_s0", "self_play_s1"]
    assert [p["name"] for p in pol["defense"]] == ["scripted_bot", "self_play_s0", "self_play_s1"]
    res = run_round_robin(pol["offense"], pol["defense"], 6, seed=0, jobs=1)
    assert len(res["cells"]) == 12
    m, on, dn = ppp_matrix(res)
    assert m.shape == (4, 3) and np.isfinite(m).all()

    t = regime_tables(res)
    # self_play_s0 offense vs trained defenses excludes its own partner (self_play_s0 defense).
    sp = t["offense"]["self_play"]
    cell = {(c["offense"], c["defense"]): c["ppp"] for c in res["cells"]}
    assert sp["vs_trained"]["per_seed"][0] == pytest.approx(cell[("self_play_s0", "self_play_s1")])
    assert sp["vs_scripted"]["per_seed"][1] == pytest.approx(cell[("self_play_s1", "scripted_bot")])
    assert t["matrix"]["self_play"]["self_play"] == pytest.approx(
        np.mean([cell[("self_play_s0", "self_play_s1")], cell[("self_play_s1", "self_play_s0")]]))
    b = policy_behavior(res, "defense")
    assert set(b) == {"scripted_bot", "self_play_s0", "self_play_s1"} and "three_rate" in b["self_play_s0"]


def test_round_robin_parallel_matches_serial(runs) -> None:
    pol = discover_policies(runs)
    a = run_round_robin(pol["offense"][:2], pol["defense"][:2], 5, seed=4, jobs=1, keep_shots=False)
    b = run_round_robin(pol["offense"][:2], pol["defense"][:2], 5, seed=4, jobs=2, keep_shots=False)
    assert [c["ppp"] for c in a["cells"]] == [c["ppp"] for c in b["cells"]]


def test_evaluate_script_writes_outputs(runs, tmp_path) -> None:
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).parents[1] / "scripts" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--run-dir", str(runs), "--out-dir", str(tmp_path), "--n-possessions", "4", "--jobs", "1"])
    for f in ("round_robin.json", "cells.csv", "regime_summary.csv", "regime_matrix.csv", "behavior_offense.csv",
              "learning_curves.png", "ppp_heatmap.png", "regime_bars.png", "shot_charts.png", "shot_timing.png"):
        assert (tmp_path / f).exists(), f
    mod.main(["--run-dir", str(runs), "--out-dir", str(tmp_path), "--plots-only"])


def test_generalization_script(runs, tmp_path) -> None:
    import importlib.util
    import sys
    from pathlib import Path
    scripts = Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    spec = importlib.util.spec_from_file_location("evaluate", scripts / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--generalization", "--run-dir", str(runs), "--out-dir", str(tmp_path), "--n-possessions", "3",
              "--jobs", "1", "--conditions", "train", "slasher_vs_rim_protector"])
    rows = list(__import__("csv").DictReader(open(tmp_path / "generalization.csv")))
    assert {r["condition"] for r in rows} == {"train", "slasher_vs_rim_protector"}
    assert (tmp_path / "generalization.png").exists()
    rr = __import__("json").loads((tmp_path / "slasher_vs_rim_protector" / "round_robin.json").read_text())
    assert rr["env_config"]["profiles"] == "slasher/rim_protector"
