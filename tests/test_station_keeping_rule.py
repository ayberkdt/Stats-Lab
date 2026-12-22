"""Checks of the station-keeping rule as functions [EQ-AERO-SKFIX-001]."""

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


@pytest.fixture(autouse=True)
def _path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [str(BENCHMARKS), *sys.path])


def flown(grow: float, dear: float, smallest: float = 0.0) -> float:
    """Return the mean fuel a turn in units of sigma."""
    from station_keeping_rule import burn

    rng = np.random.default_rng(5)
    noise = np.sqrt(grow**2 - 1)
    z, used = np.zeros(20000), 0.0
    for turn in range(200):
        asked = grow * z + noise * rng.standard_normal(z.size)
        u = burn(asked, 1.0, grow, smallest, dear)
        made = np.abs(u[u != 0])
        assert not smallest or made.min() >= smallest
        z = asked - u
        used += np.where(u > 0, u, -dear * u).mean() * (turn >= 50)
    return float(used / 150)


@pytest.mark.parametrize("grow", [1.5, 2.189, 3.0])
@pytest.mark.parametrize("dear", [1.0, 2.0, 3.0])
def test_the_law_gives_the_fuel_of_the_flown_rule(grow: float, dear: float) -> None:
    """The one-line law holds within 2 %."""
    from station_keeping_rule import yearly_fuel

    assert flown(grow, dear) == pytest.approx(yearly_fuel(1.0, grow, 1, dear), rel=0.02)


@pytest.mark.parametrize("ratio", [1.0, 1.5, 3.0, 10.0])
def test_the_root_is_the_place_and_the_fuel_of_the_limit(ratio: float) -> None:
    """The equation for the reach agrees with the maxima of the potential."""
    from station_keeping_dear_side import limit
    from station_keeping_rule import reach

    found = limit(ratio)
    assert reach(ratio) == pytest.approx(found["fuel_per_e_fold"], abs=1e-9)
    assert reach(ratio) == pytest.approx(found["cheap_burns_begin_at"], abs=1e-5)
    assert reach(ratio) / ratio == pytest.approx(found["dear_burns_begin_at"], abs=1e-5)


@pytest.mark.parametrize("ratio", [1.0, 2.0, 3.0, 10.0])
def test_the_limit_agrees_with_the_published_cost_of_two_barriers(
    ratio: float,
) -> None:
    """The mean cost of two reflecting barriers has its minimum at the two places.

    Alvarez (2018), Lemma 2.1, for the drift ``x`` and unit noise, where ``sigma`` is
    ``1 / sqrt(2)``: the density between the barriers is that of the speed measure.
    """
    from scipy.optimize import minimize
    from scipy.special import erfi
    from station_keeping_rule import reach

    def cost(v: np.ndarray) -> float:
        up = np.exp(v[0] ** 2) + ratio * np.exp(v[1] ** 2)
        return float(up / (np.sqrt(np.pi) * (erfi(v[0]) + erfi(v[1]))))

    found = minimize(cost, [1.0, 0.5], method="BFGS", options={"gtol": 1e-9})
    place = reach(ratio) / np.sqrt(2)
    assert found.fun == pytest.approx(place, abs=1e-9)
    assert found.x == pytest.approx([place, place / ratio], abs=1e-5)


@pytest.mark.parametrize("grow", [1.03, 1.5, 4.0, 8.0])
@pytest.mark.parametrize("ratio", [1.0, 3.0, 10.0])
def test_the_places_without_a_fit_are_nearly_the_best(
    grow: float, ratio: float
) -> None:
    """The derived places cost at most 0.3 % more than the best two places."""
    from station_keeping_dear_side import finite

    assert finite(grow, ratio)["excess_rule"] < 0.003


def test_a_shifted_aim_beats_an_aim_at_zero() -> None:
    """With a price of three the shift saves a quarter."""
    from station_keeping_rule import burn

    rng = np.random.default_rng(6)
    grow, totals = 2.189, []
    for price in (1.0, 3.0):
        z, used = np.zeros(20000), 0.0
        for _ in range(100):
            asked = grow * z + np.sqrt(grow**2 - 1) * rng.standard_normal(z.size)
            u = burn(asked, 1.0, grow, dear=price)
            z = asked - u
            used += np.where(u > 0, u, -3 * u).mean()
        totals.append(used)
    assert 1.2 < totals[0] / totals[1] < 1.35


@pytest.mark.parametrize("grow", [1.5, -2.189])
def test_the_error_is_recovered_from_the_asked_burns(grow: float) -> None:
    """No covariance is needed, for either sign of the growth."""
    from station_keeping_rule import burn, observed_sigma

    rng = np.random.default_rng(7)
    sigma, z, asked, made = 0.4, 0.0, [], []
    for _ in range(4000):
        a = grow * z + sigma * np.sqrt(grow**2 - 1) * rng.standard_normal()
        u = float(burn(a, sigma, abs(grow), smallest=0.3))
        z = a - u
        asked.append(a)
        made.append(u)
    assert observed_sigma(asked, made, grow) == pytest.approx(sigma, rel=0.04)


@pytest.mark.parametrize("allowed", [0.1, 0.4, 1.0])
def test_the_setting_leaves_the_allowed_phase_error(allowed: float) -> None:
    """The settled error of the loop in turns is within 1 % of the allowed one."""
    from scipy.linalg import solve_discrete_lyapunov
    from station_keeping_rule import setting

    sigma = 0.0194
    n = setting(allowed, sigma)
    keep, pull = 1 - 2**0.5 / n, 1 / n**2
    loop = np.array([[1 - pull, keep], [-pull, keep]])
    settled = solve_discrete_lyapunov(loop, sigma**2 * np.ones((2, 2)))
    assert np.sqrt(settled[0, 0]) == pytest.approx(allowed, rel=0.01)


def test_values_outside_the_range_are_refused() -> None:
    """The functions refuse what was not tested."""
    from station_keeping_rule import burn

    with pytest.raises(ValueError, match="growth"):
        burn(1.0, 1.0, 0.9)
    with pytest.raises(ValueError, match="dear"):
        burn(1.0, 1.0, 2.0, dear=20.0)
