"""Round-robin evaluation between offense and defense policies."""

from __future__ import annotations

from typing import Any


def run_round_robin(
    offenses: list[Any],
    defenses: list[Any],
    n_possessions: int,
    *,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Play every offense against every defense for ``n_possessions`` each.

    Args:
        offenses: Sequence of offense policies (each with ``act(obs)``).
        defenses: Sequence of defense policies (each with ``act(obs)``).
        n_possessions: Possessions per matchup cell.
        seed: Optional base seed for the evaluation sweep.
        config: Optional env / metric config overrides.

    Returns:
        Nested results with per-matchup metrics and aggregated tables.
    """
    raise NotImplementedError
