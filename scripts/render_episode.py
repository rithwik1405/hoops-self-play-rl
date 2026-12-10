#!/usr/bin/env python3
"""Render Hoops possessions to a video (GIF, or MP4 if ffmpeg is installed).

Examples:
    python scripts/render_episode.py                       # scripted vs scripted -> videos/episode.gif
    python scripts/render_episode.py --episodes 5 --out videos/five.gif
    python scripts/render_episode.py --offense random --shot-model probabilistic
    python scripts/render_episode.py --live                # play in a window instead of saving
    python scripts/render_episode.py --offense pfsp_s0 --defense scripted_s1 --out videos/pfsp.gif
        # trained policies by round-robin name (<regime>_s<seed>, found under --run-dir) or a .pt path
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hoops.env import DEFENSE_ACTION_N, OFFENSE_ACTION_N, HoopsEnv  # noqa: E402
from hoops.scripted import RandomPolicy, ScriptedDefense, ScriptedOffense  # noqa: E402


def make_policy(kind: str, side: str, rng: np.random.Generator, run_dir: Path = Path("runs")):
    """``scripted``/``scripted_bot``, ``random``, a trained policy name (``pfsp_s0``) or a ``.pt`` path."""
    if kind in ("scripted", "scripted_bot"):
        return ScriptedOffense(rng=rng) if side == "offense" else ScriptedDefense(rng=rng)
    if kind == "random":
        return RandomPolicy(OFFENSE_ACTION_N if side == "offense" else DEFENSE_ACTION_N, rng)
    from hoops.agents import load_policy
    if kind.endswith(".pt"):
        return load_policy(kind)
    from hoops.evaluation import discover_policies
    specs = {s["name"]: s for s in discover_policies(run_dir, include_scripted=False)[side]}
    if kind not in specs:
        raise ValueError(f"unknown {side} policy {kind!r}; known: {', '.join(sorted(specs)) or 'none'}")
    return load_policy(specs[kind]["path"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--offense", default="scripted", help="scripted | random | <regime>_s<seed> | path.pt")
    p.add_argument("--defense", default="scripted", help="scripted | random | <regime>_s<seed> | path.pt")
    p.add_argument("--run-dir", type=Path, default=Path("runs"), help="where trained policies are found")
    p.add_argument("--title", default=None, help="caption drawn above the court")
    p.add_argument("--shot-model", choices=["physics", "probabilistic"], default="physics")
    p.add_argument("--episodes", type=int, default=3, help="possessions to play back to back")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=10, help="playback fps (real time is 5)")
    p.add_argument("--out", type=Path, default=Path("videos/episode.gif"))
    p.add_argument("--live", action="store_true", help="show in a window instead of saving")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rng = np.random.default_rng(args.seed)
    import torch
    off = make_policy(args.offense, "offense", rng, args.run_dir)
    de = make_policy(args.defense, "defense", rng, args.run_dir)
    torch.manual_seed(args.seed)  # after loading, so trained policies sample reproducibly
    mode = "human" if args.live else "rgb_array"
    env = HoopsEnv(render_mode=mode, config={"shot_model": args.shot_model})

    frames: list[np.ndarray] = []
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        if not args.live:
            frames.append(env.render())
        while env.agents:
            obs, *_ = env.step({"offense_0": off.act(obs["offense_0"]),
                                "defense_0": de.act(obs["defense_0"])})
            if not args.live:
                frames.append(env.render())
        if not args.live:
            frames.extend([frames[-1]] * args.fps)  # hold the final frame ~1 s
        print(f"possession {ep}: {env.outcome}, {env.points} pts, {env.t} steps")
    env.close()
    if args.live:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    h, w = frames[0].shape[:2]
    top = 30 if args.title else 0
    fig = plt.figure(figsize=(w / 100, (h + top) / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, h / (h + top)])
    if args.title:
        fig.text(0.5, 1 - (top / 2) / (h + top), args.title, ha="center", va="center", fontsize=11)
    ax.axis("off")
    im = ax.imshow(frames[0])
    anim = animation.FuncAnimation(fig, lambda i: im.set_data(frames[i]) or [im],
                                   frames=len(frames), blit=True)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".mp4" and not animation.writers.is_available("ffmpeg"):
        out = out.with_suffix(".gif")
        print("ffmpeg not found; writing a GIF instead (brew install ffmpeg for MP4)")
    writer = animation.FFMpegWriter(fps=args.fps) if out.suffix == ".mp4" else animation.PillowWriter(fps=args.fps)
    anim.save(out, writer=writer)
    plt.close(fig)
    print(f"saved {len(frames)} frames -> {out}")


if __name__ == "__main__":
    main()
