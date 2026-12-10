"""Drawing helpers (court, frames, shot charts) and Monte Carlo shot calibration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hoops import env as C
from hoops.env import NUM_SHOT_OPTIONS, BallStatus, HoopsEnv


# ---- rendering -------------------------------------------------------------

OFFENSE_COLOR = "#d9480f"
DEFENSE_COLOR = "#1c7ed6"
LINE_COLOR = "#495057"
COURT_COLOR = "#f8f1e5"


def draw_court(ax: Any) -> None:
    """Draw static half-court markings onto a matplotlib axes.

    Args:
        ax: Matplotlib axes to draw on.
    """
    from matplotlib.patches import Arc, Circle, Rectangle

    hx, hy = C.HOOP_POS
    ax.set_facecolor(COURT_COLOR)
    ax.add_patch(Rectangle((0, 0), C.COURT_WIDTH, C.COURT_DEPTH, fill=False, lw=2, ec=LINE_COLOR))
    # Paint (4.9 m wide, free-throw line 5.8 m from baseline) and free-throw circle.
    ax.add_patch(Rectangle((hx - 2.45, 0), 4.9, 5.8, fill=False, lw=1.2, ec=LINE_COLOR))
    ax.add_patch(Circle((hx, 5.8), 1.8, fill=False, lw=1.2, ec=LINE_COLOR))
    # Three-point line: straight corners plus arc.
    cd = C.CORNER_THREE_DEPTH
    for sx in (-1, 1):
        ax.plot([hx + sx * C.THREE_PT_CORNER] * 2, [0, hy + cd], color=LINE_COLOR, lw=1.2)
    theta = np.degrees(np.arctan2(cd, C.THREE_PT_CORNER))
    ax.add_patch(Arc((hx, hy), 2 * C.THREE_PT_DIST, 2 * C.THREE_PT_DIST,
                     theta1=theta, theta2=180 - theta, lw=1.2, color=LINE_COLOR))
    # Backboard and rim.
    bw, by = C.BACKBOARD_HALF_WIDTH, C.BACKBOARD_Y
    ax.plot([hx - bw, hx + bw], [by, by], color=LINE_COLOR, lw=2.5)
    ax.add_patch(Circle((hx, hy), C.RIM_RADIUS, fill=False, lw=1.8, ec="#e8590c"))
    ax.set_xlim(-0.3, C.COURT_WIDTH + 0.3)
    ax.set_ylim(-0.3, C.COURT_DEPTH + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_frame(
    ax: Any,
    state: dict[str, Any],
    *,
    clear: bool = True,
) -> None:
    """Draw one environment frame (players, ball, shot clock) on ``ax``.

    Args:
        ax: Matplotlib axes to draw on.
        state: Output of ``HoopsEnv.get_state()``.
        clear: If True, clear the axes before drawing.
    """
    from matplotlib.patches import Circle

    if clear:
        ax.clear()
    draw_court(ax)
    for color, key, label in ((OFFENSE_COLOR, "off_pos", "O"), (DEFENSE_COLOR, "def_pos", "D")):
        for k, p in enumerate(state[key]):
            ax.add_patch(Circle(tuple(p), C.PLAYER_RADIUS, color=color, alpha=0.85, zorder=3))
            ax.text(p[0], p[1], f"{label}{k}", ha="center", va="center", color="white",
                    fontsize=8, weight="bold", zorder=4)
            if key == "def_pos" and state["def_contest"][k] > 0:
                ax.add_patch(Circle(tuple(p), C.CONTEST_RADIUS, fill=False, ls="--",
                                    ec=DEFENSE_COLOR, zorder=2))
    draw_shot_markers(ax, state.get("shots", []))
    bx, by, bz = state["ball_pos"]
    # Ball size grows with height so flight is visible from above.
    r = C.BALL_RADIUS * (1.6 + 0.35 * bz)
    ax.add_patch(Circle((bx, by), r, color="#f76707", ec="black", lw=0.8, zorder=5))
    status = BallStatus(state["ball_status"]).name
    secs = state["shot_clock"] * state.get("dt", C.DT)
    title = f"t={state['t']}  shot clock {secs:4.1f}s  {status}  pts={state['points']}"
    if state.get("outcome"):
        title += f"  [{state['outcome']}]"
    ax.set_title(title, fontsize=9)


MAKE_COLOR = "#2b8a3e"
MISS_COLOR = "#c92a2a"
PENDING_COLOR = "#868e96"


def draw_shot_markers(ax: Any, shots: list[dict[str, Any]]) -> None:
    """Mark where each shot of the current possession was taken from.

    ``shots`` is the env's per-possession shot list, so markers vanish on the
    next reset. A shot still in the air gets a small gray ring; once resolved
    it becomes a green circle (make) or red X (miss) with a short label.
    """
    # Drawn above players/ball: the shooter is usually still standing on the spot.
    z = 6
    for s in shots:
        x, y = s["x"], s["y"]
        if "made" not in s:
            ax.scatter([x], [y], s=45, marker="o", facecolors="white",
                       edgecolors=PENDING_COLOR, linewidths=1.8, zorder=z)
            continue
        if s["made"]:
            ax.scatter([x], [y], s=55, marker="o", c=MAKE_COLOR, edgecolors="white",
                       linewidths=1.0, zorder=z)
            label, color = f"MAKE +{s['points_value']}", MAKE_COLOR
        else:
            ax.scatter([x], [y], s=65, marker="X", c=MISS_COLOR, edgecolors="white",
                       linewidths=0.8, zorder=z)
            label, color = "MISS", MISS_COLOR
        ax.annotate(label, (x, y), xytext=(0, 13), textcoords="offset points",
                    ha="center", fontsize=7, weight="bold", color=color, zorder=z,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def draw_shot_chart(
    ax: Any,
    shot_records: list[dict[str, Any]] | np.ndarray,
    *,
    show_court: bool = True,
    size: float = 22,
    alpha: float = 1.0,
) -> None:
    """Plot make/miss shot locations as a shot chart.

    Args:
        ax: Matplotlib axes to draw on.
        shot_records: Per-shot dicts with ``x``, ``y``, ``made`` (as recorded
            in the env's ``shot`` events), or an ``(N, 3)`` array of
            ``x, y, made``.
        show_court: If True, draw court lines under the chart.
    """
    if show_court:
        draw_court(ax)
    if isinstance(shot_records, np.ndarray):
        arr = shot_records.reshape(-1, 3)
    else:
        arr = np.array([[s["x"], s["y"], float(bool(s.get("made", False)))] for s in shot_records])
    if arr.size == 0:
        return
    made = arr[:, 2] > 0.5
    # Misses first so makes stay visible where shots overlap.
    ax.scatter(arr[~made, 0], arr[~made, 1], marker="x", s=size, c="#c92a2a", alpha=alpha, lw=0.8,
               label=f"miss ({(~made).sum()})", zorder=4)
    ax.scatter(arr[made, 0], arr[made, 1], marker="o", s=size, c="#2b8a3e", alpha=alpha, lw=0,
               label=f"make ({made.sum()})", zorder=4)
    ax.legend(loc="upper right", fontsize=8)


# ---- calibration -----------------------------------------------------------

def estimate_make_prob(
    dist: float,
    option: int = 4,
    defender_gap: float | None = None,
    contest: bool = False,
    n: int = 2000,
    seed: int = 0,
    angle_deg: float = 90.0,
    config: dict[str, Any] | None = None,
) -> float:
    """Estimate the make probability of a single shot by simulation.

    Args:
        dist: Shooter distance from the hoop (m).
        option: Shot option ``0..8`` (``3 * angle_idx + power_idx``).
        defender_gap: Defender distance from the shooter, placed between the
            shooter and the hoop; ``None`` = wide open (defender far away).
        contest: Whether the defender has an active contest.
        n: Number of simulated shots.
        seed: RNG seed.
        angle_deg: Polar angle of the shooter around the hoop (90 = straight on).
        config: Optional env config overrides (e.g. ``shot_model``).

    Returns:
        Fraction of shots made.
    """
    if not 0 <= option < NUM_SHOT_OPTIONS:
        raise ValueError("option out of range")
    env = HoopsEnv(config=config)
    env.reset(seed=seed)
    hoop = np.array(C.HOOP_POS)
    u = np.array([np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))])
    shooter = hoop + dist * u
    if defender_gap is None:
        defender = np.array([0.5, C.COURT_DEPTH - 0.5])
    else:
        defender = shooter - defender_gap * u
    made = 0
    for _ in range(n):
        env.off_pos[0] = shooter
        env.def_pos[0] = defender
        env.def_contest[0] = 2 if contest else 0
        env.ball_status = BallStatus.HELD_OFFENSE
        env.holder = 0
        env._attach_ball()
        rec, _ = env._release_shot(0, option)
        res = None
        for _ in range(40):
            res = env._advance_flight(env.cfg["dt"])
            if res is not None:
                break
        made += bool(res and res["made"])
        env.shots.clear()
    return made / n


def calibration_table(
    dists: tuple[float, ...] = (1.0, 3.0, 5.0, 7.3, 9.0),
    n: int = 1000,
    config: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Best-option make probability per distance for open / contested shots."""
    out: dict[str, list[float]] = {"dist": list(dists), "open": [], "guarded": [], "contested": []}
    for d in dists:
        for key, gap, cont in (("open", None, False), ("guarded", 1.0, False), ("contested", 1.0, True)):
            out[key].append(max(
                estimate_make_prob(d, o, gap, cont, n=n, config=config) for o in range(NUM_SHOT_OPTIONS)
            ))
    return out
