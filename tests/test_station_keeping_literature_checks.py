"""Checks of the comparison with published station-keeping costs [EQ-AERO-SKFIX-001].

Each test stands for an error that the comparison once had.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

# CI collects with unittest, which reports the skip of pytest.importorskip as an error.
try:
    import numpy as np
    import scipy  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest(f"needs NumPy and SciPy: {error}") from error

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
GROW = 2.1891


@pytest.fixture(autouse=True)
def _path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(BENCHMARKS), *sys.path])


def test_no_ship_skips_its_turn() -> None:
    """A ship that starts before its apolune must fly a whole turn.

    The search for the next apolune alone returned half of the ships at once.
    """
    from station_keeping_literature_checks import reading_errors, turn
    from station_keeping_radio_year import apolune, orbit, target

    o = orbit()
    rng = np.random.default_rng(3)
    z = np.repeat(apolune(), 60, 1) + reading_errors(rng, "turning", 60)
    outward = (z[0] - 1 + o["mu"]) * z[3] + z[1] * z[4] + z[2] * z[5] > 0
    assert outward.sum() > 10
    before = np.linalg.norm(target(z, 6)[0], axis=0)
    after = np.linalg.norm(target(turn(z), 6)[0], axis=0)
    large = before * o["cm_s"] > 0.1
    np.testing.assert_allclose((after / before)[large], abs(o["grow"]), rtol=0.08)


def test_fresh_fixes_against_a_simulation() -> None:
    """Raw fixes and the filter with the rule meet their formulas."""
    from station_keeping_literature_checks import TURNS_PER_YEAR, fresh_fixes
    from station_keeping_one_line import best_cut

    push = 0.7
    whole, least = fresh_fixes(1.0, push, GROW)
    rng = np.random.default_rng(4)
    ships, turns = 20_000, 70
    ahead = 1.0
    x = {"raw": np.zeros(ships), "filter": rng.standard_normal(ships)}
    guess = np.zeros(ships)
    fuel = dict.fromkeys(x, 0.0)
    # Steady variance of the filter, for the place at which its burns stop.
    steady = 1.0
    for _ in range(200):
        steady = GROW**2 * steady / (steady + 1) + push**2
    moved = np.sqrt(steady - steady / (steady + 1))
    stop = best_cut(np.log(GROW))[1] * moved / np.sqrt(GROW**2 - 1)
    for k in range(turns):
        fix = rng.standard_normal(ships)
        force = push * rng.standard_normal(ships)
        gain = ahead / (ahead + 1)
        guess = guess + gain * (x["filter"] + fix - guess)
        burn = {
            "raw": x["raw"] + fix,
            "filter": np.sign(guess) * np.maximum(np.abs(guess) - stop, 0),
        }
        guess = GROW * (guess - burn["filter"])
        ahead = GROW**2 * ahead / (ahead + 1) + push**2
        for name, u in burn.items():
            x[name] = GROW * (x[name] - u) + force
            if k >= 10:
                fuel[name] += np.abs(u).mean() / (turns - 10)
    year = TURNS_PER_YEAR / 100
    assert fuel["raw"] * year == pytest.approx(whole, rel=0.01)
    assert fuel["filter"] * year == pytest.approx(least, rel=0.01)
    assert least < whole


def test_published_reading_is_met() -> None:
    """The errors in the text of arXiv 2512.01182 give its fuel within 3 %."""
    from station_keeping_literature_checks import OPTICAL, optical

    [row] = [
        r
        for r in optical()["drawn"]["readings"]
        if r["frame_of_the_speed_error"] == "turning"
        and r["speed_error_cm_s"] == 3.0
        and r["size_of"] == "vector"
    ]
    # Case 1A corrects with a tolerance and burns to about zero.
    assert row["with_sunlight"][0] == pytest.approx(OPTICAL["1A"], rel=0.03)
    assert min(OPTICAL.values()) > row["least"]
