#!/usr/bin/env python3
"""Round-robin evaluation of every trained policy, plus metrics and plots.

    python scripts/evaluate.py --run-dir runs --jobs 8
    python scripts/evaluate.py --env-set profiles=shooter/rim_protector --out-dir runs/eval_gen/shooter_rim
    python scripts/evaluate.py --run-dir runs --jobs 8 --generalization     # ~5 min, see below

Plays every offense (scripted bot + each run's offense.pt) against every
defense for --n-possessions each, then writes to --out-dir (default
<run-dir>/eval):

    round_robin.json      all cells (metrics per matchup; shots unless --no-shots)
    cells.csv             one row per matchup
    regime_summary.csv    per regime and side: PPP vs trained opponents from
                          other runs and vs scripted, mean/std over seeds
    regime_matrix.csv     offense regime x defense regime mean PPP (cross-run)
    behavior_<side>.csv   per policy: PPP, 3PA rate, FG%, steal rate, shot timing, ...
    learning_curves.png, ppp_heatmap.png, regime_bars.png,
    shot_charts.png, shot_timing.png

--generalization re-runs the round robin under conditions never seen in training.

Every policy trained with neutral default players and the physics shot model.
This evaluates the same 13 x 13 round robin under:

    train                      the training conditions (reference)
    probabilistic              probabilistic shot model instead of physics
    shooter/rim_protector      fixed archetype matchups (profiles are not in the
    shooter/perimeter_pest     observation, so policies can't tell which
    slasher/rim_protector      archetypes are playing)
    slasher/perimeter_pest

Within a condition every regime faces the same opponents, so regimes are
compared per condition: PPP vs trained opponents from other runs and vs the
scripted bot, plus each regime's offset from the condition's regime average
(``rel``), which removes the shift every policy shares when the condition
changes. Writes ``<out-dir>/<condition>/`` (full evaluate.py output each),
``generalization.csv`` and ``generalization.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hoops.evaluation import (  # noqa: E402
    REGIME_COLORS,
    REGIME_LABELS,
    plot_learning_curves,
    plot_ppp_heatmap,
    plot_regime_bars,
    plot_shot_charts,
    plot_shot_timing,
)
from hoops.evaluation import (  # noqa: E402
    REGIME_ORDER,
    discover_policies,
    policy_behavior,
    ppp_matrix,
    regime_tables,
    run_round_robin,
)


CONDITIONS: dict[str, list[str]] = {
    "train": [],
    "probabilistic": ["shot_model=probabilistic"],
    "shooter_vs_rim_protector": ["profiles=shooter/rim_protector"],
    "shooter_vs_perimeter_pest": ["profiles=shooter/perimeter_pest"],
    "slasher_vs_rim_protector": ["profiles=slasher/rim_protector"],
    "slasher_vs_perimeter_pest": ["profiles=slasher/perimeter_pest"],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Round-robin evaluation, metrics, and plots for trained Hoops policies.")
    p.add_argument("--run-dir", type=Path, default=Path("runs"), help="Training output root (from train.py).")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory (default <run-dir>/eval).")
    p.add_argument("--n-possessions", type=int, default=None,
                   help="Possessions per matchup (default eval.round_robin_possessions in the config).")
    p.add_argument("--seed", type=int, default=0, help="Evaluation seed.")
    p.add_argument("--jobs", type=int, default=8, help="Worker processes.")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml",
                   help="Config for env settings (must match training).")
    p.add_argument("--env-set", action="append", default=[], metavar="KEY=VALUE",
                   help="Override an env config key for evaluation only (repeatable), e.g. "
                        "--env-set shot_model=probabilistic --env-set profiles=shooter/rim_protector.")
    p.add_argument("--no-shots", action="store_true", help="Don't store per-shot records (smaller JSON, no shot charts).")
    p.add_argument("--plots-only", action="store_true", help="Re-plot from an existing round_robin.json.")
    g = p.add_argument_group("generalization")
    g.add_argument("--generalization", action="store_true",
                   help="Run the round robin under every condition below (default out-dir <run-dir>/eval_gen).")
    g.add_argument("--conditions", nargs="*", default=list(CONDITIONS), choices=list(CONDITIONS))
    g.add_argument("--summary-only", action="store_true",
                   help="With --generalization, rebuild the table/plot from existing results.")
    return p.parse_args(argv)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.generalization:
        run_generalization(args)
        return
    out = args.out_dir or args.run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(args.config)) or {}
    env_cfg = dict((cfg.get("env") or {}).get("config") or {})
    for kv in args.env_set:
        key, sep, val = kv.partition("=")
        if not sep:
            raise SystemExit(f"--env-set expects KEY=VALUE, got {kv!r}")
        env_cfg[key] = yaml.safe_load(val)
    n = args.n_possessions or int((cfg.get("eval") or {}).get("round_robin_possessions", 400))
    rr_path = out / "round_robin.json"

    if args.plots_only:
        result = json.loads(rr_path.read_text())
    else:
        pol = discover_policies(args.run_dir)
        if len(pol["offense"]) + len(pol["defense"]) <= 2:
            raise SystemExit(f"no trained policies found under {args.run_dir}/*/seed*/{{offense,defense}}.pt")
        n_cells = len(pol["offense"]) * len(pol["defense"])
        print(f"{len(pol['offense'])} offenses x {len(pol['defense'])} defenses = {n_cells} matchups "
              f"x {n} possessions, {args.jobs} jobs", flush=True)
        t0 = time.time()
        result = run_round_robin(pol["offense"], pol["defense"], n, seed=args.seed, config=env_cfg,
                                 jobs=args.jobs, keep_shots=not args.no_shots)
        result["run_dir"] = str(args.run_dir)
        result["env_config"] = env_cfg
        print(f"played in {time.time() - t0:.0f}s", flush=True)
        rr_path.write_text(json.dumps(result))

    # ---- tables
    _write_csv(out / "cells.csv", [{k: v for k, v in c.items() if k != "shots"} for c in result["cells"]])
    tables = regime_tables(result)
    rows = []
    for side in ("offense", "defense"):
        for reg, r in tables[side].items():
            rows.append({"side": side, "regime": reg, "seeds": len(r["seeds"]),
                         "ppp_vs_trained_mean": r["vs_trained"]["mean"], "ppp_vs_trained_std": r["vs_trained"]["std"],
                         "ppp_vs_scripted_mean": r["vs_scripted"]["mean"],
                         "ppp_vs_scripted_std": r["vs_scripted"]["std"],
                         "ppp_vs_trained_per_seed": " ".join(f"{v:.3f}" for v in r["vs_trained"]["per_seed"])})
    _write_csv(out / "regime_summary.csv", rows)
    _write_csv(out / "regime_matrix.csv",
               [{"offense \\ defense": ro, **row} for ro, row in tables["matrix"].items()])
    behavior = {side: policy_behavior(result, side) for side in ("offense", "defense")}
    for side, b in behavior.items():
        _write_csv(out / f"behavior_{side}.csv", [{"policy": k, **v} for k, v in b.items()])

    # ---- plots
    curves_dir = Path(result.get("run_dir", args.run_dir))
    plot_learning_curves(curves_dir, save_path=out / "learning_curves.png")
    m, on, dn = ppp_matrix(result)
    plot_ppp_heatmap(m, on, dn, save_path=out / "ppp_heatmap.png")
    plot_regime_bars(tables, save_path=out / "regime_bars.png")
    if result["cells"] and "shots" in result["cells"][0]:
        regime_of = {o["name"]: o["regime"] for o in result["offenses"]}
        by_regime: dict[str, list] = {}
        for c in result["cells"]:
            by_regime.setdefault(regime_of[c["offense"]], []).extend(c["shots"])
        order = [r for r in ("scripted_bot",) + REGIME_ORDER if r in by_regime]
        labels = {"scripted_bot": "scripted bot", "scripted": "trained vs scripted", "self_play": "self-play",
                  "uniform_pool": "uniform pool", "pfsp": "PFSP"}
        plot_shot_charts({labels[r]: by_regime[r] for r in order},
                         title="Offense shot charts (all defenses)", save_path=out / "shot_charts.png")
        clock, dt = int(env_cfg.get("shot_clock_steps", 120)), float(env_cfg.get("dt", 0.2))
        plot_shot_timing({r: np.array([(clock - s["shot_clock"]) * dt for s in by_regime[r]]) for r in order},
                         save_path=out / "shot_timing.png")

    plt.close("all")

    # ---- console summary
    print("\nPPP per regime, mean ± std over seeds (offense: higher better; defense: lower better)")
    print(f"{'side':8s} {'regime':13s} {'vs trained (other runs)':>24s} {'vs scripted bot':>18s}")
    for r in rows:
        print(f"{r['side']:8s} {r['regime']:13s} {r['ppp_vs_trained_mean']:15.3f} ± {r['ppp_vs_trained_std']:.3f}"
              f" {r['ppp_vs_scripted_mean']:10.3f} ± {r['ppp_vs_scripted_std']:.3f}")
    print(f"\nwrote tables and plots to {out}")


def summarize_conditions(results: dict[str, dict]) -> list[dict]:
    """One row per (condition, side, regime) with PPP and offset from the condition mean."""
    rows = []
    for cond, res in results.items():
        t = regime_tables(res)
        for side in ("offense", "defense"):
            regs = [r for r in REGIME_ORDER if r in t[side]]
            for key in ("vs_trained", "vs_scripted"):
                avg = float(np.mean([t[side][r][key]["mean"] for r in regs]))
                for r in regs:
                    v = t[side][r][key]
                    rows.append({"condition": cond, "side": side, "regime": r, "opponents": key,
                                 "ppp_mean": v["mean"], "ppp_std": v["std"], "rel": v["mean"] - avg,
                                 "per_seed": " ".join(f"{x:.3f}" for x in v["per_seed"])})
    return rows


def plot_conditions(rows: list[dict], save_path: Path) -> None:
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharex=True)
    x = np.arange(len(conds))
    for col, side in enumerate(("offense", "defense")):
        for row, key in enumerate(("vs_trained", "vs_scripted")):
            ax = axes[row, col]
            regs = [r for r in REGIME_ORDER if any(q["regime"] == r and q["side"] == side for q in rows)]
            w = 0.8 / max(len(regs), 1)
            for k, reg in enumerate(regs):
                sel = {q["condition"]: q for q in rows if q["side"] == side and q["regime"] == reg
                       and q["opponents"] == key}
                mu = [sel[c]["ppp_mean"] for c in conds]
                sd = [sel[c]["ppp_std"] for c in conds]
                ax.bar(x + (k - (len(regs) - 1) / 2) * w, mu, w, yerr=sd, capsize=2,
                       color=REGIME_COLORS[reg], label=REGIME_LABELS[reg])
            lo = min(q["ppp_mean"] - q["ppp_std"] for q in rows if q["side"] == side and q["opponents"] == key)
            ax.set_ylim(max(0.0, lo - 0.1), None)
            better = "higher" if side == "offense" else "lower"
            opp = "trained opponents (other runs)" if key == "vs_trained" else "scripted bot"
            ax.set_title(f"{side}s vs {opp} ({better} is better)", fontsize=10)
            ax.set_ylabel("PPP")
            ax.grid(alpha=0.3, axis="y")
            ax.axvspan(-0.5, 0.5, color="k", alpha=0.05)
    for ax in axes[1]:
        short = {"rim_protector": "rim prot.", "perimeter_pest": "per. pest"}
        labels = []
        for c in conds:
            o, _, d = c.partition("_vs_")
            labels.append(f"{o}\nvs {short.get(d, d)}" if d else c.replace("probabilistic", "probabilistic\nshots"))
        ax.set_xticks(x, labels, fontsize=8)
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Generalization to unseen conditions (shaded = training conditions)", y=1.0)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_generalization(args: argparse.Namespace) -> None:
    out = args.out_dir or args.run_dir / "eval_gen"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for cond in args.conditions:
        cdir = out / cond
        if not args.summary_only:
            print(f"\n=== {cond} {' '.join(CONDITIONS[cond]) or '(training conditions)'}", flush=True)
            argv_c = ["--run-dir", str(args.run_dir), "--out-dir", str(cdir), "--jobs", str(args.jobs),
                      "--seed", str(args.seed)]
            for kv in CONDITIONS[cond]:
                argv_c += ["--env-set", kv]
            if args.n_possessions:
                argv_c += ["--n-possessions", str(args.n_possessions)]
            main(argv_c)
        results[cond] = json.loads((cdir / "round_robin.json").read_text())

    rows = summarize_conditions(results)
    with open(out / "generalization.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot_conditions(rows, out / "generalization.png")

    for key, label in (("vs_trained", "vs trained opponents (other runs)"), ("vs_scripted", "vs scripted bot")):
        print(f"\nPPP {label}: mean over seeds [offset from the condition's regime average]")
        for side in ("offense", "defense"):
            regs = [r for r in REGIME_ORDER if any(q["regime"] == r and q["side"] == side for q in rows)]
            print(f"  {side:27s}" + "".join(f"{REGIME_LABELS[r]:>22s}" for r in regs))
            for cond in results:
                sel = {q["regime"]: q for q in rows if q["condition"] == cond and q["side"] == side
                       and q["opponents"] == key}
                print(f"  {cond:27s}" + "".join(f"{sel[r]['ppp_mean']:13.3f} [{sel[r]['rel']:+.3f}]" for r in regs))
    print(f"\nwrote {out / 'generalization.csv'} and {out / 'generalization.png'}")


if __name__ == "__main__":
    main()
