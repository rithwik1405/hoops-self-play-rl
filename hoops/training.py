"""Training regimes (vs scripted, self-play, uniform pool, PFSP), the opponent pool, and
seeding / checkpoint / logging helpers.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from hoops.agents import SIDES, make_bc_ppo_agent, make_demos, PolicyNetwork, PPOAgent
from hoops.env import DEFENSE_ACTION_N, OFFENSE_ACTION_N, HoopsEnv, obs_dim, SingleSideEnv
from hoops.scripted import ScriptedDefense, ScriptedOffense


# ---- seeding ---------------------------------------------------------------

def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs.

    Args:
        seed: Non-negative integer seed applied across libraries.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # torch is optional for env-only use
        return
    torch.manual_seed(seed)


# ---- checkpoint ------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    payload: dict[str, Any],
) -> None:
    """Write a checkpoint dict to disk (parent directories are created).

    Args:
        path: Destination file path (e.g. ``.pt``).
        payload: Serializable state (model weights, optimizer, step, config).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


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
    return torch.load(path, map_location=map_location, weights_only=False)


# ---- logging ---------------------------------------------------------------

def _clean(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


class FileLogger:
    """Append-only logger that writes scalar metrics to CSV or JSONL."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        filename: str = "metrics.jsonl",
        fmt: str = "jsonl",
    ) -> None:
        """Create a logger writing under ``log_dir``.

        Args:
            log_dir: Directory for log files (created if missing).
            filename: Log file name inside ``log_dir``.
            fmt: ``"jsonl"`` or ``"csv"``.
        """
        if fmt not in ("jsonl", "csv"):
            raise ValueError("fmt must be 'jsonl' or 'csv'")
        self.fmt = fmt
        self.path = Path(log_dir) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", newline="")
        self._csv: csv.DictWriter | None = None

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        """Append one metrics record.

        Args:
            step: Global training or evaluation step.
            metrics: Flat dict of scalar (or JSON-serializable) values.
        """
        rec = {"step": int(step), **{k: _clean(v) for k, v in metrics.items()}}
        if self.fmt == "jsonl":
            self._fh.write(json.dumps(rec) + "\n")
        else:
            if self._csv is None:
                self._csv = csv.DictWriter(self._fh, fieldnames=list(rec), extrasaction="ignore")
                if self._fh.tell() == 0:
                    self._csv.writeheader()
            self._csv.writerow(rec)
        self._fh.flush()

    def close(self) -> None:
        """Flush and close the underlying file handle."""
        if not self._fh.closed:
            self._fh.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load all records from a JSONL log."""
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---- opponent pool ---------------------------------------------------------

class OpponentPool:
    """Stores historical opponent checkpoints and win-rate statistics."""

    def __init__(
        self,
        pfsp_power: float = 2.0,
        pfsp_epsilon: float = 0.1,
        win_decay: float = 0.9,
        prior_games: float = 4.0,
    ) -> None:
        """Create an empty opponent pool.

        Args:
            pfsp_power: Exponent ``p`` in the PFSP weight ``(1 - win_rate)^p``.
            pfsp_epsilon: Fraction of uniform sampling mixed into PFSP.
            win_decay: Per-update decay of old win/game counts, so win rates
                track the *current* learner.
            prior_games: Pseudo-games at a 50% win rate for new entries.
        """
        self.entries: list[dict[str, Any]] = []
        self.pfsp_power = pfsp_power
        self.pfsp_epsilon = pfsp_epsilon
        self.win_decay = win_decay
        self.prior_games = prior_games

    def __len__(self) -> int:
        return len(self.entries)

    def add(
        self,
        checkpoint_path: str | Path | None,
        metadata: dict[str, Any] | None = None,
        policy: PolicyNetwork | None = None,
    ) -> int:
        """Register a new opponent in the pool.

        Args:
            checkpoint_path: Where the snapshot is (or will be) saved. If
                ``policy`` is given it is written there; if only a path is
                given the policy is loaded from it.
            metadata: Optional tags (step, side, regime, etc.).
            policy: In-memory policy to snapshot (deep-copied and frozen).

        Returns:
            The new entry's id.
        """
        if policy is not None:
            net = copy.deepcopy(policy)
            if checkpoint_path is not None:
                save_checkpoint(checkpoint_path, {
                    "policy": net.state_dict(), "state_size": net.s_size,
                    "action_size": net.a_size, **(metadata or {}),
                })
        elif checkpoint_path is not None:
            ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            net = PolicyNetwork(ck["state_size"], ck["action_size"])
            net.load_state_dict(ck["policy"])
        else:
            raise ValueError("need a checkpoint_path or a policy")
        net.eval()
        net.deterministic = False
        for p in net.parameters():
            p.requires_grad_(False)
        eid = len(self.entries)
        self.entries.append({
            "id": eid,
            "path": str(checkpoint_path) if checkpoint_path is not None else None,
            "policy": net,
            "meta": dict(metadata or {}),
            "wins": 0.5 * self.prior_games,
            "games": float(self.prior_games),
            "times_sampled": 0,
        })
        return eid

    def win_rates(self) -> np.ndarray:
        """Learner's decayed win rate against each entry."""
        return np.array([e["wins"] / max(e["games"], 1e-9) for e in self.entries])

    def pfsp_probs(self) -> np.ndarray:
        """Sampling distribution used by ``sample_pfsp``."""
        k = len(self.entries)
        w = (1.0 - np.clip(self.win_rates(), 0.0, 1.0)) ** self.pfsp_power
        w = w / w.sum() if w.sum() > 0 else np.full(k, 1.0 / k)
        return (1.0 - self.pfsp_epsilon) * w + self.pfsp_epsilon / k

    def _pick(self, idx: int) -> dict[str, Any]:
        e = self.entries[idx]
        e["times_sampled"] += 1
        return e

    def sample_uniform(self, rng: np.random.Generator) -> dict[str, Any]:
        """Sample an opponent entry uniformly at random."""
        if not self.entries:
            raise IndexError("empty opponent pool")
        return self._pick(int(rng.integers(len(self.entries))))

    def sample_pfsp(self, rng: np.random.Generator, learner_strength: float | None = None) -> dict[str, Any]:
        """Sample an opponent entry with PFSP weights (harder = more likely).

        ``learner_strength`` is accepted for interface compatibility; the
        per-opponent win rates already encode it.
        """
        if not self.entries:
            raise IndexError("empty opponent pool")
        return self._pick(int(rng.choice(len(self.entries), p=self.pfsp_probs())))

    def update_win_rates(self, opponent_id: Any, wins: int, games: int) -> None:
        """Fold in new results (learner wins out of games) against an entry."""
        if games <= 0:
            return
        e = self.entries[int(opponent_id)]
        e["wins"] = self.win_decay * e["wins"] + wins
        e["games"] = self.win_decay * e["games"] + games

    def summary(self) -> list[dict[str, Any]]:
        """JSON-friendly per-entry stats (no policies)."""
        wr = self.win_rates()
        return [
            {"id": e["id"], "path": e["path"], "win_rate": float(wr[i]),
             "times_sampled": e["times_sampled"], **e["meta"]}
            for i, e in enumerate(self.entries)
        ]


# ---- regimes ---------------------------------------------------------------

REGIMES = ("scripted", "self_play", "uniform_pool", "pfsp")
STATE_FILE = "train_state.pt"

DEFAULTS: dict[str, Any] = {
    "env": {"config": {}},
    "ppo": {"total_timesteps": 1_000_000},
    "bc": {"demo_possessions": 2000, "epochs": 30, "lr": 1e-3, "minibatch": 128},
    "regime": {"pool_add_every_steps": 50_000, "pfsp_epsilon": 0.1, "pfsp_power": 2.0, "win_decay": 0.9},
    "eval": {"curve_every_steps": 51_200, "n_possessions": 300},
    "logging": {"run_dir": "runs", "state_every_steps": 204_800},
}

# PPO keys read by PPOAgent (everything else in the ppo: section is ignored).
_PPO_KEYS = ("gamma", "gae_lambda", "clip_ratio", "n_steps", "epochs", "minibatch", "pi_lr", "vf_lr",
             "max_grad_norm", "entropy_coef", "auxiliary_weight", "demo_batch",
             "auxiliary_weight_final", "auxiliary_anneal_start", "auxiliary_anneal_steps")
# Keys that describe the schedule for steps not yet trained, so on resume they
# come from the new config (everything else keeps the run's saved values).
_RESUME_OVERRIDE_PPO_KEYS = ("total_timesteps", "auxiliary_weight_final",
                             "auxiliary_anneal_start", "auxiliary_anneal_steps")


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _scripted(side: str, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    return ScriptedOffense(rng=rng) if side == "offense" else ScriptedDefense(rng=rng)


def _other(side: str) -> str:
    return "defense" if side == "offense" else "offense"


def _is_win(side: str, ep_return: float) -> bool:
    """Possession outcome from the learner's point of view (robust to light shaping)."""
    return ep_return >= 1.0 if side == "offense" else ep_return > -1.0


def run_dir_for(run_dir: str | Path, regime: str, side: str | None, seed: int) -> Path:
    """Folder a regime run writes to."""
    name = f"scripted_{side}" if regime == "scripted" else regime
    return Path(run_dir) / name / f"seed{seed}"


def evaluate_ppp(policy: Any, side: str, opponent: Any, n_possessions: int, seed: int,
                 env_config: dict[str, Any] | None = None) -> float:
    """Points per possession when ``policy`` plays ``side`` against ``opponent``.

    Policies act stochastically (as trained). Always reported from the
    offense's perspective, so lower is better for a defense learner.
    """
    env = HoopsEnv(config=env_config)
    agent_o, agent_d = (policy, opponent) if side == "offense" else (opponent, policy)
    pts = 0
    for ep in range(n_possessions):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        while env.agents:
            obs, *_ = env.step({"offense_0": agent_o.act(obs["offense_0"]),
                                "defense_0": agent_d.act(obs["defense_0"])})
        pts += env.points
    return pts / n_possessions


class _Learner:
    """One side's agent, training env, and bookkeeping."""

    def __init__(self, side: str, agent: PPOAgent, env_config: dict[str, Any], seed: int) -> None:
        self.side = side
        self.agent = agent
        self.env = SingleSideEnv(HoopsEnv(config=env_config), side, _scripted(_other(side), seed + 101))
        self.env.reset(seed=seed + (0 if side == "offense" else 1))
        self.steps = 0
        self.next_eval = 0
        self.next_snapshot = 0
        self.curve: list[list[float]] = []

    @property
    def policy(self):
        return self.agent.pnetwork

    def state(self) -> dict[str, Any]:
        a = self.agent
        return {
            "policy": a.pnetwork.state_dict(), "value": a.vnetwork.state_dict(),
            "pi_opt": a.pi_opt.state_dict(), "vf_opt": a.vf_opt.state_dict(),
            "steps": self.steps, "next_eval": self.next_eval, "next_snapshot": self.next_snapshot,
            "curve": self.curve,
            "opp_rng": self.env.opponent_policy.rng.bit_generator.state
            if hasattr(self.env.opponent_policy, "rng") else None,
        }

    def load_state(self, st: dict[str, Any]) -> None:
        a = self.agent
        a.pnetwork.load_state_dict(st["policy"])
        a.vnetwork.load_state_dict(st["value"])
        a.pi_opt.load_state_dict(st["pi_opt"])
        a.vf_opt.load_state_dict(st["vf_opt"])
        self.steps, self.next_eval, self.next_snapshot = st["steps"], st["next_eval"], st["next_snapshot"]
        self.curve = [list(p) for p in st["curve"]]
        if st.get("opp_rng") is not None and hasattr(self.env.opponent_policy, "rng"):
            self.env.opponent_policy.rng.bit_generator.state = st["opp_rng"]
        a.obs = None  # start a fresh possession


def _pool_state(pool: OpponentPool) -> list[dict[str, Any]]:
    return [{k: e[k] for k in ("id", "path", "meta", "wins", "games", "times_sampled")} for e in pool.entries]


def _restore_pool(pool: OpponentPool, entries: list[dict[str, Any]]) -> None:
    for e in entries:
        pool.add(e["path"], e["meta"])  # reloads the frozen policy from its snapshot file
        pool.entries[-1].update(wins=e["wins"], games=e["games"], times_sampled=e["times_sampled"])


def _truncate_log(path: Path, max_steps: dict[str, int]) -> None:
    """Drop records logged after the saved state (per side), e.g. after a crash."""
    if not path.exists():
        return
    keep = [r for r in read_jsonl(path) if r["step"] <= max_steps.get(r.get("side"), 0)]
    path.write_text("".join(json.dumps(r) + "\n" for r in keep))


def _run(config: dict[str, Any], regime: str, learn_sides: tuple[str, ...], seed: int,
         run_name: str, resume: bool = False) -> dict[str, Any]:
    cfg = _merge(DEFAULTS, config)
    out = Path(cfg["logging"]["run_dir"]) / run_name / f"seed{seed}"
    state_path = out / STATE_FILE
    saved = load_checkpoint(state_path) if resume and state_path.exists() else None
    if saved is not None:
        # Keep the run's original hyperparameters; only the step budget and the
        # demo-weight schedule (which only affects future steps) may change.
        new_ppo = {k: cfg["ppo"][k] for k in _RESUME_OVERRIDE_PPO_KEYS if k in cfg["ppo"]}
        cfg = _merge(saved["config"], {"ppo": new_ppo,
                                       "logging": {"run_dir": cfg["logging"]["run_dir"]}})
    env_cfg = cfg["env"].get("config") or {}
    ppo_params = {k: cfg["ppo"][k] for k in _PPO_KEYS if k in cfg["ppo"]}
    total = int(cfg["ppo"]["total_timesteps"])
    n_steps = int(ppo_params.get("n_steps", 2048))
    rcfg, ecfg = cfg["regime"], cfg["eval"]
    state_every = int(cfg["logging"]["state_every_steps"])
    tag = f"[{run_name} s{seed}]"

    out.mkdir(parents=True, exist_ok=True)
    if saved is None:
        for f in ("metrics.jsonl", "eval.jsonl", "summary.json", STATE_FILE):
            (out / f).unlink(missing_ok=True)  # fresh start: no stale logs
    else:
        steps_by_side = {s: st["steps"] for s, st in saved["learners"].items()}
        _truncate_log(out / "metrics.jsonl", steps_by_side)
        _truncate_log(out / "eval.jsonl", steps_by_side)
        print(f"{tag} resuming from {steps_by_side} -> {total} steps per side", flush=True)
    (out / "config.json").write_text(json.dumps({"regime": regime, "seed": seed, **cfg}, indent=2, default=str))
    metrics = FileLogger(out, filename="metrics.jsonl")
    evals = FileLogger(out, filename="eval.jsonl")

    set_global_seed(seed)
    t0 = time.time()
    wall_before = saved["wall_s"] if saved else 0.0
    demos = make_demos(int(cfg["bc"]["demo_possessions"]), seed=seed, env_config=env_cfg)
    learners: dict[str, _Learner] = {}
    bc_metrics = saved["bc"] if saved else {}
    for side in learn_sides:
        if saved is None:
            agent, m = make_bc_ppo_agent(side, demos, ppo_params=ppo_params, bc_epochs=int(cfg["bc"]["epochs"]),
                                         bc_lr=float(cfg["bc"]["lr"]), bc_minibatch=int(cfg["bc"]["minibatch"]),
                                         seed=seed)
            bc_metrics[side] = m
            print(f"{tag} BC {side}: acc {m['bc_acc']:.3f}", flush=True)
        else:
            n_act = OFFENSE_ACTION_N if side == "offense" else DEFENSE_ACTION_N
            agent = PPOAgent(obs_dim(1), n_act, params=ppo_params,
                             demos=(demos[f"{side}_obs"], demos[f"{side}_actions"]))
        learners[side] = _Learner(side, agent, env_cfg, seed)
        if saved is not None:
            learners[side].load_state(saved["learners"][side])
            # Different env stream than the original run's first segment.
            learners[side].env.reset(seed=seed + 1000 * (1 + learners[side].steps // n_steps))

    # Pools hold snapshots of the side a learner plays AGAINST (key = learner side).
    pools: dict[str, OpponentPool] = {}
    if regime in ("uniform_pool", "pfsp"):
        for side in learn_sides:
            pools[side] = OpponentPool(pfsp_power=float(rcfg["pfsp_power"]),
                                       pfsp_epsilon=float(rcfg["pfsp_epsilon"]),
                                       win_decay=float(rcfg["win_decay"]))
            if saved is not None:
                _restore_pool(pools[side], saved["pools"][side])
    rng = np.random.default_rng(seed + 7)
    eval_opp = {s: _scripted(_other(s), seed + 555) for s in learn_sides}
    next_state = state_every
    if saved is not None:
        rng.bit_generator.state = saved["rng"]["sampler"]
        np.random.set_state(saved["rng"]["numpy"])
        random.setstate(saved["rng"]["python"])
        torch.set_rng_state(saved["rng"]["torch"])
        next_state = saved["next_state"]

    def save_state() -> None:
        save_checkpoint(state_path, {
            "config": cfg, "regime": regime, "seed": seed, "bc": bc_metrics,
            "wall_s": wall_before + time.time() - t0,
            "learners": {s: lr.state() for s, lr in learners.items()},
            "pools": {s: _pool_state(p) for s, p in pools.items()},
            "next_state": next_state,
            "rng": {"sampler": rng.bit_generator.state, "numpy": np.random.get_state(),
                    "python": random.getstate(), "torch": torch.get_rng_state()},
        })

    def snapshot(lr: _Learner) -> None:
        """Add the learner's current policy to the opponent pool of the other side."""
        other = _other(lr.side)
        if other in pools:
            path = out / f"pool_{lr.side}" / f"{lr.side}_{lr.steps:09d}.pt"
            pools[other].add(path, {"side": lr.side, "step": lr.steps}, policy=lr.policy)

    def run_eval(lr: _Learner) -> None:
        ppp = evaluate_ppp(lr.policy, lr.side, eval_opp[lr.side], int(ecfg["n_possessions"]),
                           seed=10_000 + seed, env_config=env_cfg)
        lr.curve.append([lr.steps, ppp])
        evals.log(lr.steps, {"side": lr.side, "ppp_vs_scripted": ppp,
                             "wall_s": wall_before + time.time() - t0})
        print(f"{tag} {lr.side:7s} steps {lr.steps:8d}  PPP vs scripted {ppp:.3f}", flush=True)

    def maybe_eval(lr: _Learner) -> None:
        if lr.steps >= lr.next_eval:
            if not (lr.curve and lr.curve[-1][0] == lr.steps):  # already have this point
                run_eval(lr)
            while lr.next_eval <= lr.steps:
                lr.next_eval += int(ecfg["curve_every_steps"])

    if saved is None:
        for lr in learners.values():
            maybe_eval(lr)
            snapshot(lr)  # step-0 (BC) snapshot seeds the pools
            lr.next_snapshot = int(rcfg["pool_add_every_steps"])

    while any(lr.steps < total for lr in learners.values()):
        for side, lr in learners.items():
            if lr.steps >= total:
                continue
            # --- choose this rollout's opponent
            opp_id, opp_label = None, "scripted"
            if regime == "self_play":
                lr.env.set_opponent(learners[_other(side)].policy)
                opp_label = "current"
            elif regime in ("uniform_pool", "pfsp"):
                pool = pools[side]
                entry = pool.sample_uniform(rng) if regime == "uniform_pool" else pool.sample_pfsp(rng)
                lr.env.set_opponent(entry["policy"])
                opp_id, opp_label = entry["id"], f"pool:{entry['id']}"
            if regime != "scripted":
                lr.agent.obs = None  # start the rollout fresh against the new opponent

            n = min(n_steps, total - lr.steps)
            lr.agent.demo_weight = lr.agent.demo_weight_at(lr.steps)
            stats = lr.agent.update(lr.env, n)
            lr.steps += n
            rets, lr.agent.ep_returns = lr.agent.ep_returns, []
            wins = sum(_is_win(side, r) for r in rets)
            if opp_id is not None:
                pools[side].update_win_rates(opp_id, wins, len(rets))
            metrics.log(lr.steps, {
                "side": side, "opponent": opp_label, "episodes": len(rets),
                "train_return": float(np.mean(rets)) if rets else None,
                "win_rate": wins / len(rets) if rets else None, **stats,
            })
            maybe_eval(lr)
            if pools and lr.steps >= lr.next_snapshot:
                snapshot(lr)
                while lr.next_snapshot <= lr.steps:
                    lr.next_snapshot += int(rcfg["pool_add_every_steps"])
        if min(lr.steps for lr in learners.values()) >= next_state:
            while next_state <= min(lr.steps for lr in learners.values()):
                next_state += state_every
            save_state()

    for lr in learners.values():
        if not lr.curve or lr.curve[-1][0] != lr.steps:
            run_eval(lr)  # final point at exactly the step budget
        lr.agent.save_checkpoint(out / f"{lr.side}.pt", regime=regime, seed=seed, steps=lr.steps)
    save_state()
    metrics.close()
    evals.close()

    summary = {
        "regime": regime, "seed": seed, "run_dir": str(out), "wall_s": wall_before + time.time() - t0,
        "steps": {s: lr.steps for s, lr in learners.items()},
        "bc": bc_metrics,
        "final_ppp_vs_scripted": {s: lr.curve[-1][1] for s, lr in learners.items()},
        "checkpoints": {s: str(out / f"{s}.pt") for s in learners},
        "pools": {s: p.summary() for s, p in pools.items()},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{tag} done ({summary['steps']}) in {summary['wall_s'] / 60:.1f} min total: "
          f"{summary['final_ppp_vs_scripted']}", flush=True)
    return summary


def train_vs_scripted(config: dict[str, Any], side: str, seed: int, resume: bool = False) -> dict[str, Any]:
    """Train one side against a fixed scripted opponent.

    Args:
        config: Merged hyperparameter / env / logging config.
        side: ``"offense"`` or ``"defense"`` — the learning side.
        seed: Run seed.
        resume: Continue from ``train_state.pt`` if the run has one.

    Returns:
        Dict with paths to checkpoints, logs, and summary metrics.
    """
    if side not in SIDES:
        raise ValueError("side must be 'offense' or 'defense'")
    return _run(config, "scripted", (side,), seed, f"scripted_{side}", resume)


def train_self_play(config: dict[str, Any], side: str | None, seed: int, resume: bool = False) -> dict[str, Any]:
    """Plain self-play: offense and defense learn together vs each other's current policy.

    ``side`` is accepted for a uniform CLI; both sides always train and log.
    """
    return _run(config, "self_play", SIDES, seed, "self_play", resume)


def train_uniform_pool(config: dict[str, Any], side: str | None, seed: int, resume: bool = False) -> dict[str, Any]:
    """Both sides learn against opponents sampled uniformly from past snapshots."""
    return _run(config, "uniform_pool", SIDES, seed, "uniform_pool", resume)


def train_pfsp(config: dict[str, Any], side: str | None, seed: int, resume: bool = False) -> dict[str, Any]:
    """Both sides learn with Prioritized Fictitious Self-Play opponent sampling."""
    return _run(config, "pfsp", SIDES, seed, "pfsp", resume)


REGIME_FNS = {
    "scripted": train_vs_scripted,
    "self_play": train_self_play,
    "uniform_pool": train_uniform_pool,
    "pfsp": train_pfsp,
}
