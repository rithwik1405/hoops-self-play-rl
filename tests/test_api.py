"""API and integration test stubs for the Hoops environment and baselines."""

from __future__ import annotations

import pytest


def test_parallel_api_test() -> None:
    """Check ``HoopsEnv`` passes PettingZoo ``parallel_api_test``.

    Verifies reset/step signatures, agent naming, spaces, and parallel API
    invariants required by PettingZoo.
    """
    pytest.skip("not implemented")


def test_random_rollouts_stay_in_bounds() -> None:
    """Check random-policy rollouts keep players and ball inside the court.

    Positions must remain within ``COURT_WIDTH`` x ``COURT_DEPTH`` (and valid
    vertical bounds for the ball) for the full episode.
    """
    pytest.skip("not implemented")


def test_exactly_one_ball_status() -> None:
    """Check that exactly one ball status flag is active at every timestep.

    ``BallStatus`` must be exactly one of HELD_OFFENSE, IN_FLIGHT, LOOSE, or
    HELD_DEFENSE — never multiple or none.
    """
    pytest.skip("not implemented")


def test_every_episode_terminates() -> None:
    """Check every episode reaches a terminal or truncated state.

    No infinite loops under random or scripted policies within the shot-clock
    / max-step horizon.
    """
    pytest.skip("not implemented")


def test_shot_calibration_ranges() -> None:
    """Check calibrated make probabilities fall in expected ranges.

    Open / contested twos and threes should land in documented probability
    bands used for physics / shooting calibration.
    """
    pytest.skip("not implemented")


def test_scripted_vs_scripted_points_per_possession() -> None:
    """Check scripted offense vs scripted defense yields sane PPP.

    Points per possession should lie in a plausible basketball range (not
    zero forever, not absurdly high) over a fixed evaluation budget.
    """
    pytest.skip("not implemented")


def test_steps_per_second_benchmark() -> None:
    """Benchmark environment throughput (steps per second) on CPU.

    Records and asserts a minimum SPS under random actions so training stays
    feasible on a laptop.
    """
    pytest.skip("not implemented")
