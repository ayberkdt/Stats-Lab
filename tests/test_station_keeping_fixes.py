"""Checks of the fuel bounds for corrections after fixes [EQ-AERO-SKFIX-001]."""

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


@pytest.mark.parametrize(
    ("small", "fixed"), [(0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (0.0, 0.3)]
)
def test_constant_coefficients_tend_to_the_closed_forms(
    small: float, fixed: float
) -> None:
    """Halving the time step moves the least cost towards that of ADR-0611."""
    import station_keeping_periodic_impulses as study

    rows = [study.limit((step, small, fixed)) for step in (0.08, 0.04)]
    gaps = [r["recursion"] / r["closed_form"] - 1.0 for r in rows]
    assert 0.0 < gaps[1] < gaps[0]
    assert gaps[1] < 0.013


@pytest.mark.parametrize(
    ("every", "small", "tilt"),
    [(1, 0.8, False), (5, 0.0, False), (5, 0.8, False), (5, 0.8, True), (1, 2.0, True)],
)
def test_floor_recursion_and_flight_agree(every: int, small: float, tilt: bool) -> None:
    """The checked floor lies below the flown cost, and both are close."""
    import station_keeping_periodic_impulses as study

    o = study.constant(20, 0.1)
    k = np.arange(20)
    o["effect"] = o["effect"] * (1.0 + 0.6 * np.sin(2.0 * np.pi * k / 20))
    act = study.allowed(o, every)
    law = study.solve(o, act, small, 0.0, 160, tilt=tilt)
    floor = study.checked(o, law)["floor"]
    flown = study.simulated(o, law, 4000, 60, 5)
    assert floor <= law["fuel"] * (1.0 + 1e-9)
    assert floor > 0.97 * law["fuel"]
    assert flown["cost"] > floor - 3.0 * flown["error"]
    assert flown["cost"] == pytest.approx(law["fuel"], abs=5.0 * flown["error"] + 5e-3)


def test_fewer_chances_and_larger_impulses_cost_more() -> None:
    """The least cost is monotone in both limits."""
    import station_keeping_periodic_impulses as study

    o = study.constant(24, 0.1)
    cost = [
        study.solve(o, study.allowed(o, every), small, 0.0, 80)["fuel"]
        for every, small in ((1, 0.0), (1, 1.0), (6, 1.0), (12, 1.0))
    ]
    assert cost == sorted(cost)
    assert cost[-1] > 1.2 * cost[0]


def test_a_tilted_impulse_is_never_dearer() -> None:
    """With a limit on the size of the vector the floor and the cost do not rise."""
    import station_keeping_periodic_impulses as study

    o = study.constant(24, 0.1)
    act = study.allowed(o, 6)
    along = study.solve(o, act, 2.0, 0.0, 120)
    tilted = study.solve(o, act, 2.0, 0.0, 120, tilt=True)
    assert tilted["fuel"] < along["fuel"]
    assert study.checked(o, tilted)["floor"] <= tilted["fuel"] * (1.0 + 1e-9)
    # A floor from the scalar limit is no floor for the vector one.
    assert study.checked(o, along)["floor"] > tilted["fuel"]


def test_two_recursions_agree() -> None:
    """The slope recursion without a smallest impulse and the general one agree."""
    import station_keeping_hours as hours
    import station_keeping_periodic_impulses as study

    o = study.constant(30, 0.05)
    a = hours.least_fuel(o)["fuel"]
    b = study.solve(o, np.ones(30, bool), 0.0, 0.0)["fuel"]
    assert a == pytest.approx(b, rel=5e-3)


def test_dual_price_bounds_a_known_rule() -> None:
    """An adapted price of the state bounds ``E|u| + a E r^2`` in one dimension.

    ``x`` becomes ``g (x + u) + e``. The price is ``p = clip(s x)`` along the path of a
    fixed rule; its conditional mean is computed exactly, so the bound has no other
    error than that of the sample.
    """
    from math import erf, exp, pi, sqrt

    grow, alpha, edge, slope = 1.2, 0.3, 0.7, 1.1
    knots = np.linspace(-6.0, 6.0, 4001)

    def price(x: np.ndarray) -> np.ndarray:
        return np.clip(slope * x, -1.0, 1.0)

    def low(z: float) -> float:
        return z * 0.5 * (1.0 + erf(z / sqrt(2.0))) + exp(-z * z / 2.0) / sqrt(2.0 * pi)

    # E clip(s (g y + e)) from the mean of (z)^+ for a normal variable.
    mean = np.array(
        [
            slope * (low(grow * y + 1 / slope) - low(grow * y - 1 / slope)) - 1.0
            for y in knots
        ]
    )
    rng = np.random.default_rng(4)
    x = np.zeros(20000)
    cost = bound = 0.0
    for k in range(400):
        y = np.clip(x, -edge, edge)
        e = rng.standard_normal(len(x))
        after = grow * y + e
        if k >= 40:
            q = price(x) - grow * np.interp(y, knots, mean)
            cost += np.mean(np.abs(y - x) + alpha * y**2)
            bound += np.mean(price(after) * e - q**2 / (4.0 * alpha))
        x = after
    assert bound < cost
    assert bound > 0.0


def test_trained_floor_stays_feasible() -> None:
    """The velocity part of the price stays in the unit ball for any coefficients."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("numba")
    import station_keeping_frontier as frontier

    rng = np.random.default_rng(0)
    n = 6
    steps = np.array([np.eye(6) + 0.1 * rng.standard_normal((6, 6)) for _ in range(n)])
    steps[:, :3, 3:] += np.eye(3)
    roots = np.array([0.2 * np.eye(6)] * n)
    m = {
        "steps": steps,
        "roots": roots,
        "jumps": roots @ roots,
        "act": np.ones(n, bool),
        "year": 1.0,
    }
    torch.manual_seed(2)
    side = frontier.Floor(m, [0.1, 1.0], "cpu")
    with torch.no_grad():
        for p in side.side.parameters():
            p += 0.5 * torch.randn_like(p)
        a = side.start(500)
        for k in range(60):
            a, _, _ = side.step(k % n, a, torch.randn_like(a))
            assert side.broken(a) <= 1.0


def test_part_across_keeps_neutral_coordinates_bounded() -> None:
    """Without it the position error grows over two years; with it, it does not."""
    import station_keeping_fair as study

    job = ("Earth-Moon L2 halo", 24, 1.0, "impulse rule and side part")
    without, share = (study.fly((*job, v, 24, 3)) for v in (0.0, 0.8))
    assert without["rms_km_last_part"] > 10.0 * share["rms_km_last_part"]
    assert share["rms_km_last_part"] < 1.2 * share["rms_km"]
    # By Theorem 8 the part across costs at most a factor of sqrt(1 + 0.8^2).
    assert share["fuel_m_s_year"] < 1.29 * without["fuel_m_s_year"]
