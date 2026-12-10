"""Evaluation: possession metrics, the round robin, and plots.
"""

from __future__ import annotations

import functools
import json
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from hoops.env import DEF_CONTEST, DEF_STEAL, HoopsEnv
from hoops.render import draw_shot_chart
from hoops.scripted import ScriptedDefense, ScriptedOffense


# ---- metrics ---------------------------------------------------------------

def play_matchup(offense: Any, defense: Any, n_possessions: int, seed: int | None = None,
                 env_config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Play ``n_possessions`` of ``offense`` vs ``defense`` (each with ``act(obs)``)."""
    env = HoopsEnv(config=env_config)
    episodes = []
    for ep in range(n_possessions):
        obs, _ = env.reset(seed=seed if ep == 0 else None)
        n_def = contests = steals = 0
        while env.agents:
            a_o, a_d = offense.act(obs["offense_0"]), defense.act(obs["defense_0"])
            n_def += 1
            contests += int(a_d == DEF_CONTEST)
            steals += int(a_d == DEF_STEAL)
            obs, *_ = env.step({"offense_0": a_o, "defense_0": a_d})
        episodes.append({
            "points": int(env.points), "outcome": env.outcome, "steps": int(env.t),
            "shots": [dict(s, made=bool(s.get("made", False))) for s in env.shots],
            "def_steps": n_def, "def_contests": contests, "def_steal_attempts": steals,
        })
    return episodes


def _shots(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for e in episodes for s in e["shots"]]


def points_per_possession(episodes: list[dict[str, Any]]) -> float:
    """Mean points scored per possession."""
    return float(np.mean([e["points"] for e in episodes])) if episodes else float("nan")


def three_point_attempt_rate(episodes: list[dict[str, Any]]) -> float:
    """Three-point attempts / all shot attempts (NaN if no shots)."""
    shots = _shots(episodes)
    return float(np.mean([s["is_three"] for s in shots])) if shots else float("nan")


def steal_rate(episodes: list[dict[str, Any]]) -> float:
    """Fraction of possessions that end in a steal."""
    return float(np.mean([e["outcome"] == "steal" for e in episodes])) if episodes else float("nan")


def shot_timing_histogram(
    episodes: list[dict[str, Any]],
    *,
    bins: int | np.ndarray = 12,
    dt: float = 0.2,
    clock_steps: int = 120,
) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of shot release time, in seconds elapsed on the shot clock.

    Elapsed = ``(clock_steps - shot_clock_left) * dt``; after a rim-contact
    reset this is measured from the reset clock value's full length.
    """
    shots = _shots(episodes)
    t = np.array([(clock_steps - s["shot_clock"]) * dt for s in shots], dtype=float)
    if isinstance(bins, int):
        bins = np.linspace(0.0, clock_steps * dt, bins + 1)
    return np.histogram(t, bins=bins)


def summarize(episodes: list[dict[str, Any]], dt: float = 0.2, clock_steps: int = 120) -> dict[str, float]:
    """All scalar metrics for a set of possessions (offense perspective)."""
    shots = _shots(episodes)
    n = max(len(episodes), 1)
    def_steps = max(sum(e["def_steps"] for e in episodes), 1)
    elapsed = [(clock_steps - s["shot_clock"]) * dt for s in shots]
    return {
        "possessions": len(episodes),
        "ppp": points_per_possession(episodes),
        "fga_per_poss": len(shots) / n,
        "fg_pct": float(np.mean([s["made"] for s in shots])) if shots else float("nan"),
        "three_rate": three_point_attempt_rate(episodes),
        "shot_dist": float(np.mean([s["dist"] for s in shots])) if shots else float("nan"),
        "shot_pressure": float(np.mean([s["pressure"] for s in shots])) if shots else float("nan"),
        "shot_time_s": float(np.mean(elapsed)) if shots else float("nan"),
        "steal_rate": steal_rate(episodes),
        "shot_clock_violation_rate": float(np.mean([e["outcome"] == "shot_clock" for e in episodes])),
        "def_rebound_rate": float(np.mean([e["outcome"] == "def_rebound" for e in episodes])),
        "possession_s": float(np.mean([e["steps"] for e in episodes])) * dt,
        "contest_action_rate": sum(e["def_contests"] for e in episodes) / def_steps,
        "steal_attempt_rate": sum(e["def_steal_attempts"] for e in episodes) / def_steps,
    }


# ---- round robin -----------------------------------------------------------

SCRIPTED = "scripted"
REGIME_ORDER = ("scripted", "self_play", "uniform_pool", "pfsp")


def discover_policies(run_dir: str | Path, include_scripted: bool = True) -> dict[str, list[dict[str, Any]]]:
    """Find final policies under ``<run_dir>/<run>/seed<k>/{offense,defense}.pt``.

    Returns ``{"offense": [spec, ...], "defense": [...]}``; a spec is
    ``{name, side, regime, seed, run, path}`` (``path`` None for scripted).
    Runs named ``scripted_<side>`` get regime ``scripted``.
    """
    out: dict[str, list[dict[str, Any]]] = {"offense": [], "defense": []}
    for side in out:
        if include_scripted:
            out[side].append({"name": f"{SCRIPTED}_bot", "side": side, "regime": "scripted_bot",
                              "seed": None, "run": None, "path": None})
        for p in sorted(Path(run_dir).glob(f"*/seed*/{side}.pt")):
            run, seed = p.parent.parent.name, int(p.parent.name[4:])
            regime = "scripted" if run.startswith("scripted_") else run
            out[side].append({"name": f"{regime}_s{seed}", "side": side, "regime": regime,
                              "seed": seed, "run": f"{run}/seed{seed}", "path": str(p)})
        order = {r: i for i, r in enumerate(("scripted_bot",) + REGIME_ORDER)}
        out[side].sort(key=lambda s: (order.get(s["regime"], 99), s["regime"], s["seed"] or 0))
    return out


@functools.lru_cache(maxsize=None)
def _load(path: str) -> Any:
    from hoops.agents import load_policy
    return load_policy(path)


def _policy(spec: dict[str, Any], seed: int) -> Any:
    if spec["path"] is None:
        cls = ScriptedOffense if spec["side"] == "offense" else ScriptedDefense
        return cls(rng=np.random.default_rng(seed))
    return _load(spec["path"])


def _cell_seed(seed: int, o: dict[str, Any], d: dict[str, Any]) -> int:
    return (seed * 1_000_003 + zlib.crc32(f"{o['name']}|{d['name']}".encode())) % (2**31)


def _play_cell(args: tuple) -> dict[str, Any]:
    o, d, n, seed, env_config, keep_shots = args
    torch.set_num_threads(1)
    s = _cell_seed(seed, o, d)
    off, de = _policy(o, s + 1), _policy(d, s + 2)  # load first: building a net consumes torch RNG
    torch.manual_seed(s)
    episodes = play_matchup(off, de, n, seed=s, env_config=env_config)
    dt = float((env_config or {}).get("dt", 0.2))
    clock = int((env_config or {}).get("shot_clock_steps", 120))
    cell = {"offense": o["name"], "defense": d["name"], **summarize(episodes, dt=dt, clock_steps=clock)}
    if keep_shots:
        cell["shots"] = [{k: sh[k] for k in ("x", "y", "dist", "is_three", "made", "shot_clock", "t", "pressure")}
                         for e in episodes for sh in e["shots"]]
    return cell


def run_round_robin(
    offenses: list[dict[str, Any]],
    defenses: list[dict[str, Any]],
    n_possessions: int,
    *,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
    jobs: int = 1,
    keep_shots: bool = True,
) -> dict[str, Any]:
    """Play every offense against every defense for ``n_possessions`` each.

    Args:
        offenses: Offense specs from :func:`discover_policies` (a spec with
            ``path=None`` is the scripted player).
        defenses: Defense specs.
        n_possessions: Possessions per matchup cell.
        seed: Base seed; each cell gets its own seed derived from it and the
            two policy names, so results don't depend on ``jobs``.
        config: Env config overrides (``HoopsEnv(config=...)``).
        jobs: Worker processes.
        keep_shots: Keep per-shot records in each cell (for shot charts).

    Returns:
        ``{"offenses", "defenses", "n_possessions", "seed", "cells"}`` where
        each cell holds the :func:`summarize` metrics.
    """
    seed = 0 if seed is None else int(seed)
    tasks = [(o, d, n_possessions, seed, config, keep_shots) for o in offenses for d in defenses]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            cells = list(ex.map(_play_cell, tasks, chunksize=max(1, len(tasks) // (jobs * 4))))
    else:
        cells = [_play_cell(t) for t in tasks]
    return {"offenses": offenses, "defenses": defenses, "n_possessions": n_possessions,
            "seed": seed, "cells": cells}


def ppp_matrix(result: dict[str, Any]) -> tuple[np.ndarray, list[str], list[str]]:
    """``(M, offense_names, defense_names)`` with ``M[i, j]`` = PPP of offense i vs defense j."""
    on = [o["name"] for o in result["offenses"]]
    dn = [d["name"] for d in result["defenses"]]
    m = np.full((len(on), len(dn)), np.nan)
    idx_o, idx_d = {n: i for i, n in enumerate(on)}, {n: j for j, n in enumerate(dn)}
    for c in result["cells"]:
        m[idx_o[c["offense"]], idx_d[c["defense"]]] = c["ppp"]
    return m, on, dn


def _same_run(o: dict[str, Any], d: dict[str, Any]) -> bool:
    return o["run"] is not None and o["run"] == d["run"]


def regime_tables(result: dict[str, Any], metric: str = "ppp") -> dict[str, Any]:
    """Regime-level summaries of a round robin (excluding same-run cells).

    Returns:
        ``matrix``: ``{off_regime: {def_regime: mean}}`` over all cross-run cells.
        ``offense`` / ``defense``: per regime, the per-seed policy scores
        against all *trained* opponents from other runs (``vs_trained``) and
        against the scripted player (``vs_scripted``), as mean, std over
        seeds, and the per-seed values. PPP is from the offense's view, so a
        defense is better when its numbers are lower.
    """
    by_name = {(c["offense"], c["defense"]): c for c in result["cells"]}

    # Regime x regime matrix.
    acc: dict[tuple[str, str], list[float]] = {}
    for c in result["cells"]:
        o, d = _find(result, "offenses", c["offense"]), _find(result, "defenses", c["defense"])
        if _same_run(o, d):
            continue
        acc.setdefault((o["regime"], d["regime"]), []).append(c[metric])
    regimes_o = list(dict.fromkeys(o["regime"] for o in result["offenses"]))
    regimes_d = list(dict.fromkeys(d["regime"] for d in result["defenses"]))
    matrix = {ro: {rd: float(np.mean(acc[(ro, rd)])) if (ro, rd) in acc else float("nan")
                   for rd in regimes_d} for ro in regimes_o}

    def per_policy(side: str) -> dict[str, Any]:
        mine, theirs = ("offenses", "defenses") if side == "offense" else ("defenses", "offenses")
        rows: dict[str, dict[str, list[float]]] = {}
        for p in result[mine]:
            if p["path"] is None:
                continue
            vs_trained, vs_bot = [], []
            for q in result[theirs]:
                key = (p["name"], q["name"]) if side == "offense" else (q["name"], p["name"])
                if key not in by_name or _same_run(p, q):
                    continue
                (vs_bot if q["path"] is None else vs_trained).append(by_name[key][metric])
            r = rows.setdefault(p["regime"], {"vs_trained": [], "vs_scripted": [], "seeds": []})
            r["vs_trained"].append(float(np.mean(vs_trained)) if vs_trained else float("nan"))
            r["vs_scripted"].append(float(np.mean(vs_bot)) if vs_bot else float("nan"))
            r["seeds"].append(p["seed"])
        return {reg: {k: (v if k == "seeds" else {"mean": float(np.nanmean(v)), "std": float(np.nanstd(v)),
                                                  "per_seed": v})
                      for k, v in r.items()} for reg, r in rows.items()}

    return {"metric": metric, "matrix": matrix, "offense": per_policy("offense"), "defense": per_policy("defense")}


def _find(result: dict[str, Any], key: str, name: str) -> dict[str, Any]:
    for s in result[key]:
        if s["name"] == name:
            return s
    raise KeyError(name)


def policy_behavior(result: dict[str, Any], side: str, exclude_same_run: bool = True) -> dict[str, dict[str, float]]:
    """Per policy, every metric averaged over its cells (equal weight per opponent)."""
    mine, theirs = ("offenses", "defenses") if side == "offense" else ("defenses", "offenses")
    by_name = {(c["offense"], c["defense"]): c for c in result["cells"]}
    out = {}
    for p in result[mine]:
        cells = []
        for q in result[theirs]:
            key = (p["name"], q["name"]) if side == "offense" else (q["name"], p["name"])
            if key in by_name and not (exclude_same_run and _same_run(p, q)):
                cells.append(by_name[key])
        keys = [k for k, v in cells[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
        out[p["name"]] = {"regime": p["regime"], "seed": p["seed"],
                          **{k: float(np.nanmean([c[k] for c in cells])) for k in keys}}
    return out


# ---- plots -----------------------------------------------------------------

REGIME_COLORS = {"scripted": "#4c6ef5", "self_play": "#e8590c", "uniform_pool": "#2f9e44",
                 "pfsp": "#ae3ec9", "scripted_bot": "#868e96"}
REGIME_LABELS = {"scripted": "vs scripted", "self_play": "self-play", "uniform_pool": "uniform pool",
                 "pfsp": "PFSP", "scripted_bot": "scripted bot"}


def _save(fig: Any, save_path: str | Path | None) -> Any:
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def load_learning_curves(run_dir: str | Path) -> dict[str, dict[str, list[np.ndarray]]]:
    """``{regime: {side: [array (n, 2) of (step, ppp) per seed]}}`` from ``eval.jsonl`` files."""
    out: dict[str, dict[str, list[np.ndarray]]] = {}
    for f in sorted(Path(run_dir).glob("*/seed*/eval.jsonl")):
        run = f.parent.parent.name
        regime = "scripted" if run.startswith("scripted_") else run
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        for side in ("offense", "defense"):
            pts = np.array([[r["step"], r["ppp_vs_scripted"]] for r in recs if r["side"] == side])
            if len(pts):
                out.setdefault(regime, {}).setdefault(side, []).append(pts)
    return out


def plot_learning_curves(
    logs: dict[str, Any] | str | Path,
    *,
    metrics: list[str] | None = None,
    smooth: int = 3,
    save_path: str | Path | None = None,
    markers: dict[str, float] | None = None,
) -> Any:
    """PPP vs scripted over training steps, mean ± std over seeds, one panel per side.

    Args:
        logs: Output of :func:`load_learning_curves` or a run directory.
        metrics: Sides to plot (default ``["offense", "defense"]``).
        smooth: Moving-average window (in eval points) applied per seed.
        save_path: If set, save the figure there.
        markers: Optional ``{label: step}`` vertical lines (e.g. anneal start).
    """
    curves = load_learning_curves(logs) if isinstance(logs, (str, Path)) else logs
    sides = metrics or ["offense", "defense"]
    fig, axes = plt.subplots(1, len(sides), figsize=(6 * len(sides), 4), squeeze=False)
    for ax, side in zip(axes[0], sides):
        for regime in ("scripted", "self_play", "uniform_pool", "pfsp"):
            runs = curves.get(regime, {}).get(side)
            if not runs:
                continue
            n = min(len(r) for r in runs)
            steps = runs[0][:n, 0]
            ys = np.stack([r[:n, 1] for r in runs])
            if smooth > 1:
                k = np.ones(smooth) / smooth
                ys = np.stack([np.convolve(np.pad(y, (smooth - 1, 0), mode="edge"), k, mode="valid") for y in ys])
            mu, sd = ys.mean(0), ys.std(0)
            c = REGIME_COLORS[regime]
            ax.plot(steps / 1e6, mu, color=c, label=f"{REGIME_LABELS[regime]} (n={len(runs)})")
            ax.fill_between(steps / 1e6, mu - sd, mu + sd, color=c, alpha=0.18, lw=0)
        for label, step in (markers or {}).items():
            ax.axvline(step / 1e6, color="k", ls=":", lw=1)
            ax.text(step / 1e6, ax.get_ylim()[1], f" {label}", va="top", fontsize=8)
        ax.set_xlabel("learner env steps (M)")
        ax.set_ylabel("points per possession vs scripted")
        ax.set_title(f"{side} ({'higher' if side == 'offense' else 'lower'} is better)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_ppp_heatmap(matrix: np.ndarray, offense_names: list[str], defense_names: list[str], *,
                     title: str = "Round robin: PPP (offense row vs defense column)",
                     save_path: str | Path | None = None, fmt: str = "{:.2f}") -> Any:
    """Heatmap of a PPP matrix with values in each cell."""
    h, w = matrix.shape
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * w, 1.0 + 0.45 * h))
    finite = matrix[np.isfinite(matrix)]
    center = float(np.median(finite)) if finite.size else 1.0
    span = float(np.max(np.abs(finite - center))) if finite.size else 1.0
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=center - span, vmax=center + span, aspect="auto")
    for i in range(h):
        for j in range(w):
            if np.isfinite(matrix[i, j]):
                ax.text(j, i, fmt.format(matrix[i, j]), ha="center", va="center", fontsize=7)
    ax.set_xticks(range(w), defense_names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(h), offense_names, fontsize=8)
    ax.set_xlabel("defense")
    ax.set_ylabel("offense")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, label="PPP (red = offense better)")
    fig.tight_layout()
    return _save(fig, save_path)


def plot_shot_charts(
    shot_records: list[dict[str, Any]] | np.ndarray | dict[str, list[dict[str, Any]]],
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
    max_shots: int = 1500,
    seed: int = 0,
) -> Any:
    """Shot chart(s) of make/miss locations.

    ``shot_records`` may be one list of shots or ``{panel_title: shots}`` for
    side-by-side charts. Each panel subsamples to ``max_shots`` for legibility
    and reports FG% and 3PA rate over all its shots.
    """
    panels = shot_records if isinstance(shot_records, dict) else {title or "shots": shot_records}
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.4), squeeze=False)
    rng = np.random.default_rng(seed)
    for ax, (name, shots) in zip(axes[0], panels.items()):
        shots = list(shots)
        fg = np.mean([s["made"] for s in shots]) if shots else float("nan")
        tpa = np.mean([s["is_three"] for s in shots]) if shots else float("nan")
        shown = [shots[i] for i in rng.choice(len(shots), max_shots, replace=False)] if len(shots) > max_shots else shots
        draw_shot_chart(ax, shown, size=9, alpha=0.45)
        ax.set_title(f"{name}\nFG {fg:.0%}  3PA {tpa:.0%}  n={len(shots)}", fontsize=9)
    if title and isinstance(shot_records, dict):
        fig.suptitle(title, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95) if title and isinstance(shot_records, dict) else None)
    return _save(fig, save_path)


def plot_shot_timing(
    timings: dict[str, np.ndarray],
    *,
    bins: np.ndarray | None = None,
    save_path: str | Path | None = None,
) -> Any:
    """Overlaid density of shot release time (seconds elapsed on the shot clock)."""
    bins = np.arange(0, 24.5, 1.0) if bins is None else bins
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, t in timings.items():
        if len(t):
            ax.hist(t, bins=bins, density=True, histtype="step", lw=1.8,
                    color=REGIME_COLORS.get(name), label=f"{REGIME_LABELS.get(name, name)} (mean {np.mean(t):.1f}s)")
    ax.set_xlabel("shot clock elapsed at release (s)")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, save_path)


def plot_regime_bars(tables: dict[str, Any], *, save_path: str | Path | None = None) -> Any:
    """Per-regime PPP vs trained opponents and vs scripted, mean ± std over seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, side in zip(axes, ("offense", "defense")):
        rows = tables[side]
        regs = [r for r in ("scripted", "self_play", "uniform_pool", "pfsp") if r in rows]
        x = np.arange(len(regs))
        for k, (key, label, alpha) in enumerate((("vs_trained", "vs trained (other runs)", 1.0),
                                                 ("vs_scripted", "vs scripted bot", 0.45))):
            mu = [rows[r][key]["mean"] for r in regs]
            sd = [rows[r][key]["std"] for r in regs]
            ax.bar(x + (k - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=3, alpha=alpha, label=label,
                   color=[REGIME_COLORS[r] for r in regs])
            for xi, r in zip(x, regs):
                ax.scatter(np.full(len(rows[r][key]["per_seed"]), xi + (k - 0.5) * 0.38),
                           rows[r][key]["per_seed"], color="k", s=8, zorder=3)
        ax.set_xticks(x, [REGIME_LABELS[r] for r in regs])
        ax.set_ylabel("PPP")
        ax.set_title(f"{side}s ({'higher' if side == 'offense' else 'lower'} is better)")
        lo = min(min(rows[r][k]["per_seed"]) for r in regs for k in ("vs_trained", "vs_scripted"))
        ax.set_ylim(max(0.0, lo - 0.25), None)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return _save(fig, save_path)
