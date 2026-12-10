

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import Categorical

from hoops.env import DEFENSE_ACTION_N, OFFENSE_ACTION_N, HoopsEnv, obs_dim
from hoops.scripted import ScriptedDefense, ScriptedOffense


# ---- ppo -------------------------------------------------------------------

DEFAULT_PPO_PARAMS: dict[str, Any] = {
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_ratio": 0.2,
    "n_steps": 2048,
    "epochs": 10,
    "minibatch": 64,
    "pi_lr": 3e-4,
    "vf_lr": 1e-3,
    "max_grad_norm": 0.5,
    "entropy_coef": 0.01,
    "auxiliary_weight": 0.1,  # demo-loss weight (Project 4 lambda); used when demos are given
    # Linear anneal of the demo-loss weight over learner env steps:
    # auxiliary_weight until auxiliary_anneal_start, then linearly to
    # auxiliary_weight_final over auxiliary_anneal_steps (0 = constant weight).
    "auxiliary_weight_final": None,  # None = same as auxiliary_weight (no anneal)
    "auxiliary_anneal_start": 0,
    "auxiliary_anneal_steps": 0,
    "demo_batch": 64,
    "eval_every": 20480,
}


class PolicyNetwork(nn.Module):
    """MLP mapping observations to categorical action logits."""

    def __init__(self, s_size: int, a_size: int, hidden: int = 128) -> None:
        super().__init__()
        self.s_size, self.a_size, self.hidden = s_size, a_size, hidden
        self.fc1 = nn.Linear(s_size, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, a_size)

        self.deterministic = False

    def forward(self, state: Tensor) -> Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def dist(self, state: Tensor) -> Categorical:
        return Categorical(logits=self.forward(state))

    @torch.no_grad()
    def select_action(self, state: np.ndarray) -> int:
        """Sample an action."""
        s = torch.as_tensor(state, dtype=torch.float32)
        return int(self.dist(s).sample().item())

    @torch.no_grad()
    def select_greedy_action(self, state: np.ndarray) -> int:
        """Argmax action."""
        s = torch.as_tensor(state, dtype=torch.float32)
        return int(torch.argmax(self.forward(s)).item())

    def act(self, obs: np.ndarray) -> int:
        """``OpponentPolicy`` interface (sampled unless ``deterministic``)."""
        return self.select_greedy_action(obs) if self.deterministic else self.select_action(obs)


class ValueNetwork(nn.Module):
    """State-value critic."""

    def __init__(self, obs_dim: int, hidden: int = 64) -> None:
        super().__init__()
        self.v = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: Tensor) -> Tensor:
        return self.v(obs).squeeze(-1)


def reward_to_go(x: np.ndarray, discount: float, last: float = 0.0) -> np.ndarray:
    """Discounted cumulative sum, bootstrapped with ``last``."""
    out = np.zeros(len(x), dtype=np.float32)
    running = last
    for t in reversed(range(len(x))):
        running = x[t] + discount * running
        out[t] = running
    return out


def compute_gae(
    rews: np.ndarray, vals: np.ndarray, last_val: float, gamma: float, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """GAE advantages and value targets for one episode segment."""
    vals_ext = np.append(vals, last_val)
    deltas = rews + gamma * vals_ext[1:] - vals_ext[:-1]
    adv = reward_to_go(deltas, gamma * lam)
    return adv, adv + vals


class PPOAgent:
    """PPO-clip agent for one side of the Hoops game."""

    def __init__(
        self,
        state_size: int,
        action_size: int,
        params: dict[str, Any] | None = None,
        bc_policy: PolicyNetwork | str | Path | None = None,
        demos: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Create the agent.

        Args:
            state_size: Observation dimension.
            action_size: Number of discrete actions.
            params: Overrides of ``DEFAULT_PPO_PARAMS``.
            bc_policy: Optional BC-pretrained policy (network or checkpoint
                path) to start from.
            demos: Optional ``(obs, actions)`` demo arrays for the auxiliary
                demo loss (used when ``auxiliary_weight > 0``).
        """
        self.state_size, self.action_size = state_size, action_size
        self.params = {**DEFAULT_PPO_PARAMS, **(params or {})}
        p = self.params
        self.gamma, self.lam, self.clip = p["gamma"], p["gae_lambda"], p["clip_ratio"]
        self.n_steps, self.epochs, self.minibatch = p["n_steps"], p["epochs"], p["minibatch"]
        self.max_grad_norm = p["max_grad_norm"]
        self.entropy_coef = p["entropy_coef"]
        self.eval_every = p["eval_every"]
        self.demo_weight, self.demo_batch = p["auxiliary_weight"], p["demo_batch"]

        self.pnetwork = PolicyNetwork(state_size, action_size)
        if isinstance(bc_policy, PolicyNetwork):
            self.pnetwork.load_state_dict(bc_policy.state_dict())
        elif bc_policy is not None:
            self.pnetwork.load_state_dict(torch.load(bc_policy, map_location="cpu")["policy"])
        self.vnetwork = ValueNetwork(state_size)
        self.pi_opt = torch.optim.Adam(self.pnetwork.parameters(), lr=p["pi_lr"])
        self.vf_opt = torch.optim.Adam(self.vnetwork.parameters(), lr=p["vf_lr"])

        self.expert_states = self.expert_actions = None
        if demos is not None:
            self.expert_states = torch.as_tensor(demos[0], dtype=torch.float32)
            self.expert_actions = torch.as_tensor(demos[1], dtype=torch.long)

        self.obs: np.ndarray | None = None
        self.ep_returns: list[float] = []  # training-episode returns since last read
        self._ep_ret = 0.0

    def demo_weight_at(self, steps: int) -> float:
        """Scheduled demo-loss weight after ``steps`` learner env steps."""
        p = self.params
        w0 = float(p["auxiliary_weight"])
        w1 = w0 if p.get("auxiliary_weight_final") is None else float(p["auxiliary_weight_final"])
        start, span = int(p.get("auxiliary_anneal_start", 0)), int(p.get("auxiliary_anneal_steps", 0))
        if steps <= start:
            return w0
        if span <= 0:
            return w1  # step change at auxiliary_anneal_start
        return w0 + min(1.0, (steps - start) / span) * (w1 - w0)

    # ----------------------------------------------------------- rollouts
    def collect(self, env: Any, n_steps: int) -> list[dict[str, Any]]:
        """Run the current policy for ``n_steps`` and split into segments."""
        segments, seg = [], {"obs": [], "act": [], "rew": []}
        if self.obs is None:
            self.obs, _ = env.reset()
            self._ep_ret = 0.0
        for t in range(n_steps):
            a = self.pnetwork.select_action(self.obs)
            next_obs, r, term, trunc, _ = env.step(a)
            seg["obs"].append(self.obs)
            seg["act"].append(a)
            seg["rew"].append(r)
            self._ep_ret += r
            self.obs = next_obs
            done = term or trunc
            if done or t == n_steps - 1:
                seg["bootstrap"] = not term  # truncated or cut off mid-episode
                seg["last_obs"] = self.obs
                segments.append({k: np.array(v) if isinstance(v, list) else v for k, v in seg.items()})
                seg = {"obs": [], "act": [], "rew": []}
                if done:
                    self.ep_returns.append(self._ep_ret)
                    self._ep_ret = 0.0
                    self.obs, _ = env.reset()
        return segments

    def make_batch(self, segments: list[dict[str, Any]]) -> tuple[Tensor, ...]:
        all_obs, all_act, all_adv, all_tgt = [], [], [], []
        for seg in segments:
            obs_t = torch.as_tensor(seg["obs"], dtype=torch.float32)
            with torch.no_grad():
                vals = self.vnetwork(obs_t).numpy()
                last_val = 0.0
                if seg["bootstrap"]:
                    last_val = self.vnetwork(torch.as_tensor(seg["last_obs"], dtype=torch.float32)).item()
            adv, tgt = compute_gae(seg["rew"].astype(np.float32), vals, last_val, self.gamma, self.lam)
            all_obs.append(seg["obs"])
            all_act.append(seg["act"])
            all_adv.append(adv)
            all_tgt.append(tgt)
        obs = torch.as_tensor(np.concatenate(all_obs), dtype=torch.float32)
        act = torch.as_tensor(np.concatenate(all_act), dtype=torch.long)
        adv = torch.as_tensor(np.concatenate(all_adv), dtype=torch.float32)
        tgt = torch.as_tensor(np.concatenate(all_tgt), dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        with torch.no_grad():
            logp_old = self.pnetwork.dist(obs).log_prob(act)
        return obs, act, adv, tgt, logp_old

    # ------------------------------------------------------------- update
    def learn(self, obs: Tensor, act: Tensor, adv: Tensor, tgt: Tensor, logp_old: Tensor) -> dict[str, float]:
        """PPO-clip update; returns mean losses, entropy, and approx KL."""
        n = len(obs)
        stats = {"pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "demo_loss": 0.0}
        k = 0
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.minibatch):
                idx = perm[start:start + self.minibatch]
                dist = self.pnetwork.dist(obs[idx])
                logp = dist.log_prob(act[idx])
                ratio = torch.exp(logp - logp_old[idx])
                a = adv[idx]
                pi_loss = -torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                ent = dist.entropy().mean()
                loss = pi_loss - self.entropy_coef * ent
                if self.expert_states is not None and self.demo_weight > 0:
                    j = torch.randint(0, len(self.expert_states), (self.demo_batch,))
                    demo_loss = F.cross_entropy(self.pnetwork(self.expert_states[j]), self.expert_actions[j])
                    loss = loss + self.demo_weight * demo_loss
                    stats["demo_loss"] += demo_loss.item()
                self.pi_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.pnetwork.parameters(), self.max_grad_norm)
                self.pi_opt.step()

                v_loss = F.mse_loss(self.vnetwork(obs[idx]), tgt[idx])
                self.vf_opt.zero_grad()
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.vnetwork.parameters(), self.max_grad_norm)
                self.vf_opt.step()

                stats["pi_loss"] += pi_loss.item()
                stats["v_loss"] += v_loss.item()
                stats["entropy"] += ent.item()
                stats["approx_kl"] += (logp_old[idx] - logp).mean().item()
                k += 1
        out = {key: v / max(k, 1) for key, v in stats.items()}
        out["demo_weight"] = float(self.demo_weight)
        return out

    def update(self, env: Any, n_steps: int | None = None) -> dict[str, float]:
        """Collect one rollout and run one PPO update."""
        segments = self.collect(env, n_steps or self.n_steps)
        return self.learn(*self.make_batch(segments))

    # ---------------------------------------------------------- evaluation
    def evaluate(self, env: Any, n_rollouts: int = 200, deterministic: bool = True) -> tuple[float, float]:
        """Mean and std of episode return (offense: points per possession)."""
        rewards = []
        for _ in range(n_rollouts):
            state, _ = env.reset()
            done, total = False, 0.0
            while not done:
                a = (self.pnetwork.select_greedy_action(state) if deterministic
                     else self.pnetwork.select_action(state))
                state, r, term, trunc, _ = env.step(a)
                total += r
                done = term or trunc
            rewards.append(total)
        return float(np.mean(rewards)), float(np.std(rewards))

    def train(
        self,
        env: Any,
        max_steps: int,
        eval_fn: Callable[["PPOAgent"], float] | None = None,
        log_fn: Callable[[dict[str, Any]], None] | None = None,
    ) -> np.ndarray:
        """Train for ``max_steps`` env steps; returns ``[[steps, eval], ...]``.

        Args:
            env: Single-agent training env (e.g. ``SingleSideEnv``).
            max_steps: Environment step budget.
            eval_fn: Called every ``eval_every`` steps and at the end. Use a
                separate eval env so evaluation doesn't perturb training (as
                in Project 4); with ``None`` no evaluation is run.
            log_fn: Optional callback receiving per-update stats.
        """
        steps, next_eval, results = 0, 0, []
        self.obs = None
        while steps < max_steps:
            if eval_fn is not None and steps >= next_eval:
                score = eval_fn(self)
                results.append([steps, score])
                print(f"steps {steps:8d} | eval {score:+.3f}", flush=True)
                next_eval += self.eval_every
            n = min(self.n_steps, max_steps - steps)
            self.demo_weight = self.demo_weight_at(steps)
            stats = self.update(env, n)
            steps += n
            if log_fn is not None:
                rets, self.ep_returns = self.ep_returns, []
                log_fn({"steps": steps, "train_return": float(np.mean(rets)) if rets else float("nan"), **stats})
        if eval_fn is not None:
            score = eval_fn(self)
            results.append([steps, score])
            print(f"steps {steps:8d} | eval {score:+.3f}", flush=True)
        return np.array(results)

    # ---------------------------------------------------------- checkpoints
    def save_checkpoint(self, filename: str | Path, **extra: Any) -> None:
        torch.save({
            "policy": self.pnetwork.state_dict(),
            "value": self.vnetwork.state_dict(),
            "state_size": self.state_size,
            "action_size": self.action_size,
            "params": self.params,
            **extra,
        }, filename)

    def load_checkpoint(self, filename: str | Path) -> None:
        ck = torch.load(filename, map_location="cpu")
        self.pnetwork.load_state_dict(ck["policy"])
        if "value" in ck:
            self.vnetwork.load_state_dict(ck["value"])


def load_policy(filename: str | Path, deterministic: bool = False) -> PolicyNetwork:
    """Load a saved policy as a frozen opponent (``.act(obs) -> int``)."""
    ck = torch.load(filename, map_location="cpu")
    net = PolicyNetwork(ck["state_size"], ck["action_size"])
    net.load_state_dict(ck["policy"])
    net.eval()
    net.deterministic = deterministic
    return net


# ---- bc --------------------------------------------------------------------

def collect_scripted_demos(
    env: Any,
    offense_policy: Any,
    defense_policy: Any,
    *,
    n_possessions: int,
    seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Roll out scripted agents and record observation-action pairs.

    Args:
        env: Parallel ``HoopsEnv`` (1v1).
        offense_policy: Policy with ``act(obs) -> int`` for offense.
        defense_policy: Policy with ``act(obs) -> int`` for defense.
        n_possessions: Number of possessions to record.
        seed: Optional RNG seed for the first reset.

    Returns:
        Dict with ``offense_obs``, ``offense_actions``, ``defense_obs``,
        ``defense_actions`` and summary ``points`` (per possession).
    """
    out: dict[str, list] = {k: [] for k in ("offense_obs", "offense_actions", "defense_obs", "defense_actions")}
    points = []
    for ep in range(n_possessions):
        obs, _ = env.reset(seed=seed if (ep == 0 and seed is not None) else None)
        while env.agents:
            a_o = int(offense_policy.act(obs["offense_0"]))
            a_d = int(defense_policy.act(obs["defense_0"]))
            out["offense_obs"].append(obs["offense_0"])
            out["offense_actions"].append(a_o)
            out["defense_obs"].append(obs["defense_0"])
            out["defense_actions"].append(a_d)
            obs, *_ = env.step({"offense_0": a_o, "defense_0": a_d})
        points.append(env.points)
    demos = {
        k: np.asarray(v, dtype=np.float32 if k.endswith("obs") else np.int64) for k, v in out.items()
    }
    demos["points"] = np.asarray(points, dtype=np.float32)
    return demos


class BCAgent:
    """Behavior-cloning agent (Project 4 ``BCAgent``, demos passed in memory)."""

    def __init__(self, state_size: int, action_size: int, lr: float = 1e-3,
                 minibatch_size: int = 128, seed: int = 0) -> None:
        torch.manual_seed(seed)
        self.state_size, self.action_size = state_size, action_size
        self.lr, self.minibatch_size = lr, minibatch_size
        self.pnetwork = PolicyNetwork(state_size, action_size)
        self.optimizer = torch.optim.Adam(self.pnetwork.parameters(), lr=lr)
        self.expert_states: torch.Tensor | None = None
        self.expert_actions: torch.Tensor | None = None
        self.last_acc = 0.0

    def set_demos(self, states: np.ndarray, actions: np.ndarray) -> None:
        self.expert_states = torch.as_tensor(states, dtype=torch.float32)
        self.expert_actions = torch.as_tensor(actions, dtype=torch.long)

    def learn(self) -> float:
        """One epoch of minibatch cross-entropy; returns the mean loss."""
        assert self.expert_states is not None and self.expert_actions is not None
        n = self.expert_states.shape[0]
        perm = torch.randperm(n)
        total_loss, correct = 0.0, 0
        for start in range(0, n, self.minibatch_size):
            idx = perm[start:start + self.minibatch_size]
            logits = self.pnetwork(self.expert_states[idx])
            loss = F.cross_entropy(logits, self.expert_actions[idx])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(dim=1) == self.expert_actions[idx]).sum().item()
        self.last_acc = correct / n
        return total_loss / n

    def train(self, epochs: int, verbose: bool = True) -> tuple[list[float], list[float]]:
        losses, accs = [], []
        for epoch in range(epochs):
            losses.append(self.learn())
            accs.append(self.last_acc)
            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                print(f"BC epoch {epoch:3d}  loss {losses[-1]:.4f}  acc {self.last_acc:.3f}", flush=True)
        return losses, accs

    def save_checkpoint(self, filename: str | Path) -> None:
        torch.save({"policy": self.pnetwork.state_dict(), "state_size": self.state_size,
                    "action_size": self.action_size}, filename)

    def load_checkpoint(self, filename: str | Path) -> None:
        self.pnetwork.load_state_dict(torch.load(filename, map_location="cpu")["policy"])


def train_behavior_cloning(
    model: PolicyNetwork,
    demos: dict[str, np.ndarray],
    *,
    side: str,
    n_epochs: int = 10,
    batch_size: int = 128,
    lr: float = 1e-3,
    verbose: bool = False,
) -> dict[str, float]:
    """Supervise ``model`` in place on one side's scripted demo actions.

    Returns:
        ``{"loss": final cross-entropy, "acc": final train accuracy}``.
    """
    if side not in ("offense", "defense"):
        raise ValueError("side must be 'offense' or 'defense'")
    agent = BCAgent(model.s_size, model.a_size, lr=lr, minibatch_size=batch_size)
    agent.pnetwork = model
    agent.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    agent.set_demos(demos[f"{side}_obs"], demos[f"{side}_actions"])
    losses, accs = agent.train(n_epochs, verbose=verbose)
    return {"loss": losses[-1], "acc": accs[-1]}


# ---- bc ppo ----------------------------------------------------------------

SIDES = ("offense", "defense")


def make_demos(
    n_possessions: int = 2000,
    seed: int = 0,
    env_config: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Scripted offense vs scripted defense demonstrations for both sides."""
    env = HoopsEnv(config=env_config)
    return collect_scripted_demos(
        env,
        ScriptedOffense(rng=np.random.default_rng(seed)),
        ScriptedDefense(rng=np.random.default_rng(seed + 1)),
        n_possessions=n_possessions,
        seed=seed,
    )


def make_bc_ppo_agent(
    side: str,
    demos: dict[str, np.ndarray],
    *,
    ppo_params: dict[str, Any] | None = None,
    bc_epochs: int = 30,
    bc_lr: float = 1e-3,
    bc_minibatch: int = 128,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[PPOAgent, dict[str, float]]:
    """BC-pretrain a policy for ``side`` and wrap it in a PPO agent with demo loss.

    Args:
        side: ``"offense"`` or ``"defense"``.
        demos: Output of ``make_demos`` / ``collect_scripted_demos``.
        ppo_params: Overrides of ``DEFAULT_PPO_PARAMS`` (``auxiliary_weight``
            must stay > 0: the demo loss is part of the method).
        bc_epochs: BC epochs before PPO.
        bc_lr: BC learning rate.
        bc_minibatch: BC minibatch size.
        seed: Seed for network initialization.
        verbose: Print BC progress.

    Returns:
        ``(agent, bc_metrics)`` where ``bc_metrics`` has the final BC loss
        and action-match accuracy.
    """
    if side not in SIDES:
        raise ValueError("side must be 'offense' or 'defense'")
    params = {**DEFAULT_PPO_PARAMS, **(ppo_params or {})}
    if params["auxiliary_weight"] <= 0:
        raise ValueError("BC+PPO+demo-loss needs auxiliary_weight > 0")
    n_act = OFFENSE_ACTION_N if side == "offense" else DEFENSE_ACTION_N
    obs, acts = demos[f"{side}_obs"], demos[f"{side}_actions"]

    bc = BCAgent(obs_dim(1), n_act, lr=bc_lr, minibatch_size=bc_minibatch, seed=seed)
    bc.set_demos(obs, acts)
    losses, accs = bc.train(bc_epochs, verbose=verbose)

    agent = PPOAgent(obs_dim(1), n_act, params=params, bc_policy=bc.pnetwork, demos=(obs, acts))
    return agent, {"bc_loss": losses[-1], "bc_acc": accs[-1]}
