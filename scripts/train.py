#!/usr/bin/env python3
"""Train under a chosen regime (BC warm start + PPO with demo loss for every learner).

One run:
    python scripts/train.py --regime scripted --side offense --seed 0
    python scripts/train.py --regime pfsp --seed 1
    python scripts/train.py --regime self_play --seed 0 --total-timesteps 200000   # quick run
    python scripts/train.py --regime pfsp --seed 1 --total-timesteps 6000000 --resume  # extend a run

Full grid (scripted offense + scripted defense + self-play + uniform pool + PFSP, x seeds), as parallel
processes with one torch thread each; each job's output goes to ``<run_dir>/logs/<job>.log``:
    python scripts/train.py --grid --jobs 8 --total-timesteps 6000000

Re-running the grid is always safe: finished runs are skipped, interrupted runs continue from their last
saved state, and finished runs with a larger ``--total-timesteps`` are extended in place.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REGIMES = ["scripted", "self_play", "uniform_pool", "pfsp"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for one training run or the full grid."""
    parser = argparse.ArgumentParser(
        description="Train Hoops agents under a self-play regime.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__,
    )
    parser.add_argument("--regime", type=str, default=None, choices=REGIMES, help="Training regime (one run).")
    parser.add_argument("--side", type=str, default=None, choices=["offense", "defense"],
                        help="Learning side (required for --regime scripted; other regimes train both).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (one run).")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml",
                        help="Path to YAML config file.")
    parser.add_argument("--total-timesteps", type=int, default=None,
                        help="Override ppo.total_timesteps (PPO steps per learning side).")
    parser.add_argument("--run-dir", type=Path, default=None, help="Override logging.run_dir.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from the run's train_state.pt (if any) up to --total-timesteps.")
    parser.add_argument("--threads", type=int, default=1, help="torch CPU threads (1 is fastest for parallel runs).")
    grid = parser.add_argument_group("grid")
    grid.add_argument("--grid", action="store_true", help="Run every regime x seed as parallel processes.")
    grid.add_argument("--jobs", type=int, default=8, help="Parallel processes for --grid.")
    grid.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Seeds for --grid.")
    grid.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES, help="Regimes for --grid.")
    grid.add_argument("--dry-run", action="store_true", help="With --grid, print the jobs and exit.")
    args = parser.parse_args(argv)
    if not args.grid and args.regime is None:
        parser.error("pass --regime for one run, or --grid for the full grid")
    if args.regime == "scripted" and args.side is None:
        parser.error("--side is required for --regime scripted")
    return args


def load_config(path: Path) -> dict[str, Any]:
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def grid_jobs(seeds: list[int], regimes: list[str]) -> list[tuple[str, str | None, int]]:
    out = []
    for seed in seeds:
        for regime in regimes:
            if regime == "scripted":
                out += [("scripted", "offense", seed), ("scripted", "defense", seed)]
            else:
                out.append((regime, None, seed))
    return out


def run_grid(a: argparse.Namespace) -> None:
    run_dir = a.run_dir or ROOT / "runs"
    target = a.total_timesteps
    if target is None:
        target = int(load_config(a.config).get("ppo", {}).get("total_timesteps", 1_000_000))

    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    queue = []
    for regime, side, seed in grid_jobs(a.seeds, a.regimes):
        name = f"{regime}_{side}" if side else regime
        summary = run_dir / name / f"seed{seed}" / "summary.json"
        if summary.exists():
            done = json.loads(summary.read_text()).get("steps", {})
            if done and min(done.values()) >= target:
                print(f"skip {name} seed{seed} (done: {min(done.values())} steps)")
                continue
        cmd = [sys.executable, str(Path(__file__).resolve()), "--regime", regime, "--seed", str(seed),
               "--config", str(a.config), "--run-dir", str(run_dir), "--resume",
               "--total-timesteps", str(target)]
        if side:
            cmd += ["--side", side]
        queue.append((f"{name}_seed{seed}", cmd))
    if a.dry_run:
        for name, cmd in queue:
            print(name, " ".join(cmd))
        return

    running: list[tuple[str, subprocess.Popen, float]] = []
    t0, failed = time.time(), []
    while queue or running:
        while queue and len(running) < a.jobs:
            name, cmd = queue.pop(0)
            fh = open(log_dir / f"{name}.log", "a")
            running.append((name, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT), time.time()))
            print(f"start {name}", flush=True)
        time.sleep(2)
        for item in list(running):
            name, proc, ts = item
            if proc.poll() is not None:
                running.remove(item)
                status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
                if proc.returncode != 0:
                    failed.append(name)
                print(f"{status:>6} {name}  {(time.time() - ts) / 60:.1f} min", flush=True)
    print(f"grid finished in {(time.time() - t0) / 60:.1f} min; failed: {failed or 'none'}")
    if failed:
        sys.exit(1)


def main(argv: list[str] | None = None) -> dict[str, Any] | None:
    """Run one regime, or the whole grid with ``--grid``."""
    args = parse_args(argv)
    if args.grid:
        run_grid(args)
        return None
    import torch

    from hoops.training import REGIME_FNS

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    if args.total_timesteps is not None:
        cfg.setdefault("ppo", {})["total_timesteps"] = args.total_timesteps
    if args.run_dir is not None:
        cfg.setdefault("logging", {})["run_dir"] = str(args.run_dir)
    return REGIME_FNS[args.regime](cfg, args.side, args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
