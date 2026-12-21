"""Test the bounds of station-keeping fuel along orbits.

Four parts, each against an independent calculation:

1. The scaled problem with one changing response. The least fuel comes from an obstacle
   problem for the slope of the cost function (finite differences) and from below from
   a linear programme whose solution is checked between the grid points, too.
2. The fuel for a given accuracy, and the disc for a spiral, by simulation.
3. Periodic orbits of the restricted three-body problem: growth, effect of a
   correction with and without a change of energy, and the bounds.
4. The rule of the upper bound in the full equations of motion, with a six-dimensional
   filter, against corrections to zero once in a revolution and a constant band.

Usage::

    PYTHONPATH=src python benchmarks/station_keeping_bounds.py --output FILE

"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev
from scipy.integrate import solve_ivp
from scipy.linalg import solve_banded
from scipy.optimize import fsolve, linprog

from uncertis.engineering.aerospace import (
    accurate_correction_rate,
    least_correction_rate,
    orbit_correction_bounds,
    spiral_correction_rate,
)

EDGE = 0.9241388730045918
YEAR = 365.25
# Mass ratio, length in km, speed in m/s and time in days of each system.
MOON = (0.012150584269940356, 384400.0, 1024.5, 4.342479844)
SUN = (3.040423398444176e-6, 149597870.7, 29784.69, 58.1324409)
# Guess of x and the speed along y at the start, and the fixed height z there.
ORBITS = {
    "Earth-Moon L2, near the Moon": (MOON, 1.0220, -0.1033, -0.1821),
    "Earth-Moon L2 halo": (MOON, 1.1809, -0.1561, 0.0140),
    "Earth-Moon L1 halo": (MOON, 0.8234, 0.1263, 0.0224),
    "Earth-Moon L1, in the plane": (MOON, 0.8234, 0.1263, 0.0),
    "Sun-Earth L2 halo": (SUN, 1.00756, 0.01253, 0.0027),
    "Sun-Earth L1 halo": (SUN, 0.9888, 0.0089, 0.0008),
}


# 1. The scaled problem ----------------------------------------------------------------


def ripple(period: float, count: int) -> np.ndarray:
    """Return a response that swings by one half around one."""
    return 1.0 + 0.5 * np.cos(2.0 * np.pi * (np.arange(count) + 0.5) / count)


def reach(response: np.ndarray, period: float) -> np.ndarray:
    """Return the best response within reach at each time."""
    n = len(response)
    out, last = np.empty(2 * n), 0.0
    for i in range(2 * n - 1, -1, -1):
        last = max(response[i % n], last * np.exp(-period / n))
        out[i] = last
    return out[:n]


def obstacle(response: np.ndarray, period: float, cells: int, sub: int = 1) -> float:
    """Return the least cost from the slope ``q`` of the cost function.

    ``q_t + q_xx / 2 + x q_x + q = 0`` where ``q`` is below the price, ``q(0) = 0``; the
    cost is the mean of ``q_x(0) / 2``.
    """
    price = 1.0 / reach(response, period)
    n, wide = len(price), 2.6
    x = np.linspace(0.0, wide, cells + 1)
    h, dt = x[1], period / n / sub
    band = np.zeros((3, cells + 1))
    band[0, 2:] = -dt * (0.5 / h**2 + x[1:-1] / (2 * h))
    band[1, 1:-1] = 1.0 - dt * (1.0 - 1.0 / h**2)
    band[2, :-2] = -dt * (0.5 / h**2 - x[1:-1] / (2 * h))
    band[1, 0] = band[1, -1] = 1.0
    q, mean = np.minimum(x, 1.0) * price[0], 0.0
    for _ in range(max(3, int(np.ceil(10.0 / period)))):
        total = 0.0
        for k in range(n - 1, -1, -1):
            for _ in range(sub):
                right = q.copy()
                right[0], right[-1] = 0.0, price[k]
                q = np.minimum(solve_banded((1, 1), band, right), price[k])
                total += (4.0 * q[1] - q[2]) / (4.0 * h)
        mean = total / (n * sub)
    return mean


def refined(response, period: float) -> float:
    """Return ``obstacle`` extrapolated to a vanishing step in time."""
    a = obstacle(response(period, 400), period, 240)
    b = obstacle(response(period, 800), period, 240)
    return 2.0 * b - a


def certified(period: float, waves: int = 5, powers: int = 7) -> float:
    """Return a lower bound that holds between the grid points as well.

    The cost function is a trigonometric sum in time times even polynomials up to
    ``x = 1.6`` and linear beyond. A linear programme finds it. Then the largest error
    of linear interpolation, from bounds of the second derivatives, is subtracted.
    Rounding, near 1e-12, is not.
    """
    wide, w = 1.6, 2.0 * np.pi / period
    basis = [np.eye(2 * powers + 1)[2 * m] for m in range(powers + 1)]
    order = np.r_[0, np.repeat(np.arange(1, waves + 1), 2)]

    def times(t: np.ndarray, d: int = 0) -> np.ndarray:
        parts = [np.full_like(t, float(d == 0))]
        for k in range(1, waves + 1):
            turn = k * w * t + d * np.pi / 2
            parts += [np.cos(turn) * (k * w) ** d, np.sin(turn) * (k * w) ** d]
        return np.array(parts).T

    def places(x: np.ndarray, d: int = 0) -> np.ndarray:
        return (
            np.array(
                [chebyshev.chebval(x / wide, chebyshev.chebder(c, d)) for c in basis]
            ).T
            / wide**d
        )

    def both(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)

    def response(t: np.ndarray) -> np.ndarray:
        return 1.0 + 0.5 * np.cos(w * t)

    t = np.arange(60) * period / 60
    grid = wide * np.sin(np.linspace(0.0, np.pi / 2, 40))
    tt, xx = (a.ravel() for a in np.meshgrid(t, grid))
    end = np.full(60, wide)
    gain = both(times(tt, 1), places(xx)) + both(
        times(tt), 0.5 * places(xx, 2) + xx[:, None] * places(xx, 1)
    )
    slope = both(times(tt), places(xx, 1))
    tail = both(times(t, 1), places(end)) + wide * both(times(t), places(end, 1))
    rise = both(times(t, 1), places(end, 1)) + both(times(t), places(end, 1))
    zero = np.zeros((len(tt), 1))
    rows = [
        np.hstack([-gain, zero + 1.0]),
        np.hstack([slope, zero]),
        np.hstack([-slope, zero]),
        np.hstack([-tail, np.ones((60, 1))]),
        np.hstack([-rise, np.zeros((60, 1))]),
    ]
    price = 1.0 / response(tt)
    limits = [zero[:, 0], price, price, np.zeros(60), np.full(60, -0.03)]
    count = gain.shape[1]
    run = linprog(
        np.r_[np.zeros(count), -1.0],
        A_ub=np.vstack(rows),
        b_ub=np.concatenate(limits),
        bounds=[(None, None)] * (count + 1),
        method="highs",
    )
    a = run.x[:-1].reshape(2 * waves + 1, powers + 1)
    size = np.abs(a)

    def top(dt: int, dx: int) -> float:
        """Return a bound of a derivative of the cost function."""
        peaks = np.array(
            [abs(chebyshev.chebval(1.0, chebyshev.chebder(c, dx))) for c in basis]
        )
        return (
            float((order * w) ** dt @ size @ peaks / wide**dx)
            if dt
            else float(size.sum(0) @ peaks / wide**dx)
        )

    nt, nx = 1500, 6000
    ht, hx = period / nt, wide / nx
    fine_t, fine_x = np.arange(nt + 1) * ht, np.linspace(0.0, wide, nx + 1)

    def field(dt: int, dx: int, x: np.ndarray) -> np.ndarray:
        return times(fine_t, dt) @ a @ places(x, dx).T

    low, steep = np.inf, 0.0
    for part in np.array_split(fine_x, 12):
        g = field(1, 0, part) + 0.5 * field(0, 2, part) + part * field(0, 1, part)
        low = min(low, g.min())
        steep = max(
            steep, (np.abs(field(0, 1, part)) * response(fine_t)[:, None]).max()
        )
    # Second derivatives of the gain and of the slope times the response.
    gain_tt = top(3, 0) + 0.5 * top(2, 2) + wide * top(2, 1)
    gain_xx = top(1, 2) + 0.5 * top(0, 4) + wide * top(0, 3) + 2.0 * top(0, 2)
    low -= (gain_tt * ht**2 + gain_xx * hx**2) / 8.0
    slope_tt = 1.5 * top(2, 1) + 2.0 * 0.5 * w * top(1, 1) + 0.5 * w**2 * top(0, 1)
    steep += (slope_tt * ht**2 + 1.5 * top(0, 3) * hx**2) / 8.0
    edge = np.array([wide])
    tail_low = (field(1, 0, edge) + wide * field(0, 1, edge)).min()
    tail_low -= (top(3, 0) + wide * top(2, 1)) * ht**2 / 8.0
    rise_low = (field(1, 1, edge) + field(0, 1, edge)).min()
    rise_low -= (top(3, 1) + top(2, 1)) * ht**2 / 8.0
    if rise_low < 0.0:
        raise RuntimeError("the cost function falls behind outside the band")
    return min(low, tail_low) / steep


def scaled_case(period: float) -> dict[str, float]:
    """Return the bounds and the least cost for one period of the response."""
    n = 2000
    law = orbit_correction_bounds(
        [period / n] * n, [1.0] * n, [1.0] * n, list(ripple(period, n)), steps=2
    )
    return {
        "period_efolds": period,
        "largest_response_bound": EDGE / 1.5,
        "floor": law.floor,
        "certified": certified(period),
        "least": refined(ripple, period),
        "ceiling": law.ceiling,
    }


# 2. Accuracy and spiral ---------------------------------------------------------------


SHRINKING = (
    ((2.0, 2.0), (-1.5, 3.0), (1.0, 0.1)),
    ((3.0, 1.0), (-1.0, 5.0), (1.0, 0.05)),
    ((2.0, 2.0), (-2.0, 3.5), (1.0, 0.2)),
)


def shrinking_case(case: tuple) -> dict:
    """Return the bounds and the least cost if the deviation shrinks in one part.

    The intensity is one. The deviation is scaled on a fine grid and the obstacle
    problem is solved on the scaled clock.
    """
    d, rate, c = case
    edges, time = np.cumsum((0.0, *d)), np.linspace(0.0, sum(d), 200_001)
    growth = np.interp(time, edges, np.cumsum((0.0, *np.multiply(rate, d))))
    dense = np.exp(-2.0 * growth)
    past = np.r_[0.0, np.cumsum((dense[1:] + dense[:-1]) / 2.0)] * time[1]
    loop = past[-1] / (1.0 - dense[-1])
    size = (loop - past) / dense
    clock = growth - 0.5 * np.log(size / size[0])
    place = np.minimum(np.searchsorted(edges, time, side="right") - 1, len(d) - 1)
    effect = np.array(c)[place] / np.sqrt(2.0 * size)

    def response(period: float, count: int) -> np.ndarray:
        return np.interp((np.arange(count) + 0.5) * period / count, clock, effect)

    laws = [
        orbit_correction_bounds(d, rate, (1.0, 1.0), c, steps=k) for k in (1, 8, 64)
    ]
    return {
        "durations": d,
        "growth_rates": rate,
        "responses": c,
        "least": refined(response, clock[-1]) * clock[-1] / time[-1],
        "floor_1_8_64_cells": [law.floor for law in laws],
        "ceiling_1_8_64_cells": [law.ceiling for law in laws],
    }


def plane_cost(turn: float, edge: float, start: int, dims: int) -> tuple[float, ...]:
    """Return fuel and root mean square of reflection at ``edge`` for unit rates."""
    rng = np.random.default_rng(start)
    n, dt, steps = 4000, 5e-4, 12000
    z = np.zeros((dims, n))
    fuel = square = 0.0
    grow = np.exp(dt)
    c, s = np.cos(turn * dt) * grow, np.sin(turn * dt) * grow
    for k in range(steps):
        z = (
            np.array([c * z[0] - s * z[1], s * z[0] + c * z[1]])
            if dims == 2
            else z * grow
        )
        z = z + np.sqrt(dt) * rng.standard_normal((dims, n))
        r = np.sqrt((z**2).sum(0))
        over = np.maximum(r - edge, 0.0)
        z = z * (1.0 - over / np.maximum(r, 1e-300))
        if k >= steps // 4:
            fuel += over.mean()
            square += (z**2).sum(0).mean()
    counted = steps - steps // 4
    return fuel / (counted * dt), float(np.sqrt(square / counted))


def shifted(edge: float, dt: float = 5e-4) -> float:
    """Return the edge that steps of ``dt`` need to act like the continuous one."""
    return edge - 0.5826 * np.sqrt(dt)


def small_case(kind: tuple[str, float]) -> dict[str, float | str]:
    """Return one comparison of a law with a simulation."""
    name, value = kind
    if name == "accuracy":
        law = accurate_correction_rate(1.0, 1.0, response=1.0, deviation=value)
        fuel, rms = plane_cost(0.0, shifted(law.band), 1, 1)
    else:
        law = spiral_correction_rate(1.0, 1.0, response=1.0)
        fuel, rms = plane_cost(value, shifted(law.band), 2, 2)
    return {
        "case": name,
        "value": value,
        "band": law.band,
        "law": law.rate,
        "simulated": fuel,
        "simulated_rms": rms,
    }


# 3. Orbits ----------------------------------------------------------------------------


def pull(ratio: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the force in the turning frame and its gradient."""
    force, slope = r * [1.0, 1.0, 0.0], np.diag([1.0, 1.0, 0.0])
    for mass, place in ((1.0 - ratio, -ratio), (ratio, 1.0 - ratio)):
        d = r - [place, 0.0, 0.0]
        q = d @ d
        force = force - mass * d / q**1.5
        slope = slope + mass * (3 * np.outer(d, d) / q**2.5 - np.eye(3) / q**1.5)
    return force, slope


def motion(ratio: float, y: np.ndarray) -> np.ndarray:
    """Return the rate of the state and of its transition matrix."""
    force, slope = pull(ratio, y[:3])
    rate = np.r_[y[3:6], force + [2.0 * y[4], -2.0 * y[3], 0.0]]
    if len(y) == 6:
        return rate
    a = np.zeros((6, 6))
    a[:3, 3:], a[3:, :3] = np.eye(3), slope
    a[3, 4], a[4, 3] = 2.0, -2.0
    return np.r_[rate, (a @ y[6:].reshape(6, 6)).ravel()]


def fly(ratio: float, start: np.ndarray, time: float, **more):
    """Integrate the equations of motion."""
    return solve_ivp(
        lambda _, y: motion(ratio, y),
        (0.0, time),
        start,
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        **more,
    )


def closed(name: str) -> tuple[np.ndarray, float]:
    """Return the start and the period of an orbit symmetric about the plane y = 0."""
    (ratio, *_), x, speed, height = ORBITS[name]

    def half(q: np.ndarray) -> tuple[np.ndarray, float]:
        def crossing(t: float, y: np.ndarray) -> float:
            return y[1] * np.sign(speed) if t > 0.2 else 1.0

        crossing.terminal = True  # type: ignore[attr-defined]
        run = fly(ratio, np.array([q[0], 0, height, 0, q[1], 0]), 5.0, events=crossing)
        end = run.y_events[0][0]
        return np.array([end[3], end[5]]), run.t[-1]

    if height == 0.0:
        found = fsolve(lambda v: half(np.array([x, v[0]]))[0][0], [speed], xtol=1e-12)
        q = np.array([x, found[0]])
    else:
        q = fsolve(lambda v: half(v)[0], [x, speed], xtol=1e-12)
    return np.array([q[0], 0, height, 0, q[1], 0]), 2.0 * half(q)[1]


def study(name: str, parts: int = 300) -> dict:
    """Return the growing mode along an orbit on a grid that is finer near a mass."""
    ratio = ORBITS[name][0][0]
    start, period = closed(name)
    run = fly(ratio, np.r_[start, np.eye(6).ravel()], period, dense_output=True)
    t = np.linspace(0.0, period, 20001)
    near = np.linalg.norm(run.sol(t)[:3].T - [1.0 - ratio, 0, 0], axis=1) ** -1.5
    weight = near / near.mean() + 0.5
    grown = np.r_[0.0, np.cumsum(weight[1:] + weight[:-1])]
    t = np.interp(np.linspace(0.0, grown[-1], parts + 1), grown, t)
    y = run.sol(t).T
    phi = y[:, 6:].reshape(-1, 6, 6)
    values, right = np.linalg.eig(phi[-1])
    unstable = int((np.abs(values) > 1.001).sum())
    k = int(np.argmax(np.abs(values)))
    other, left = np.linalg.eig(phi[-1].T)
    p = left[:, int(np.argmax(np.abs(other)))].real
    q = right[:, k].real
    p = p / (p @ q)
    rate = float(np.log(np.abs(values[k])) / period)
    p = np.array(
        [
            np.linalg.solve(a.T, p) * np.exp(rate * b)
            for a, b in zip(phi, t, strict=True)
        ]
    )
    along = y[:, 3:6] / np.linalg.norm(y[:, 3:6], axis=1, keepdims=True)
    aim = p[:, 3:]
    neutral = aim - (aim * along).sum(1, keepdims=True) * along
    steps = np.array([phi[i + 1] @ np.linalg.inv(phi[i]) for i in range(parts)])
    return {
        "ratio": ratio,
        "scale": ORBITS[name][0][1:],
        "period": period,
        "closure": float(np.abs(y[-1, :6] - start).max()),
        "unstable": unstable,
        # A negative multiplier turns the sign of the mode in each revolution. The cost
        # and the rule do not depend on the sign.
        "real": bool(abs(values[k].imag) < 1e-8),
        "multiplier": float(values[k].real),
        "rate": rate,
        "d": np.diff(t),
        "t": t[:-1],
        "state": y[:-1, :6],
        "p": p[:-1],
        "free": aim[:-1],
        "neutral": neutral[:-1],
        "steps": steps,
    }


def knowledge(o: dict, position: float, velocity: float, push: float) -> tuple:
    """Return the intensity of the estimate, the gains and the final variance.

    ``position`` and ``velocity`` are the errors of one measurement per hour along each
    axis, in km and m/s; ``push`` is a random acceleration in m/s^2, new every hour.
    """
    length, speed, day = o["scale"]
    hour = 1.0 / 24.0 / day
    noise = np.r_[
        [(position / length) ** 2 * hour] * 3, [(velocity / speed) ** 2 * hour] * 3
    ]
    kick = (push * 3600.0 / speed) ** 2 / hour
    n = len(o["d"])
    var = np.diag([(1.0 / length) ** 2] * 3 + [(0.01 / speed) ** 2] * 3)
    s, gains = np.zeros(n), np.zeros((n, 6, 6))
    for _ in range(14):
        for k in range(n):
            a, d = o["steps"][k], o["d"][k]
            var = a @ var @ a.T
            var[3:, 3:] += np.eye(3) * kick * d
            gain = var @ np.linalg.inv(var + np.diag(noise / d))
            left = np.eye(6) - gain
            after = left @ var @ left.T + gain @ np.diag(noise / d) @ gain.T
            j = (k + 1) % n
            p = o["p"][j]
            s[j] = np.sqrt(max(p @ (var - after) @ p, 0.0) / d)
            gains[j] = gain
            var = 0.5 * (after + after.T)
    # The step into part j is known at its start; it belongs to the part before.
    return np.roll(s, -1), gains, var, noise, kick


SENSOR = (1.0, 0.01, 1e-7)


def orbit_case(name: str) -> dict:
    """Return the bounds for one orbit, for free and for energy-neutral corrections."""
    o = study(name)
    _, speed, day = o["scale"]
    out = {
        "orbit": name,
        "period_days": o["period"] * day,
        "closure": o["closure"],
        "unstable_multipliers": o["unstable"],
        "multiplier": o["multiplier"],
        "growth_per_period": o["rate"] * o["period"],
    }
    if o["unstable"] != 1 or not o["real"]:
        out["skipped"] = "not one real growing mode"
        return out
    s = knowledge(o, *SENSOR)[0]
    n = len(s)
    unit = speed * YEAR / day
    for kind in ("free", "neutral"):
        c = np.linalg.norm(o[kind], axis=1)
        law = orbit_correction_bounds(list(o["d"]), [o["rate"]] * n, list(s), list(c))
        # The normal form on an even clock, for the obstacle problem.
        h = np.zeros(n)
        last = 0.0
        for _ in range(40):
            for i in range(n - 1, -1, -1):
                a = np.exp(-2.0 * o["rate"] * o["d"][i])
                last = last * a + s[i] ** 2 * (1.0 - a) / (2.0 * o["rate"])
                h[i] = last
        clock = np.r_[0.0, np.cumsum(s**2 * o["d"] / (2.0 * h))]
        total = clock[-1]
        place = clock[:-1]
        effect = c / np.sqrt(2.0 * h)

        def even(_: float, count: int, a=place, b=effect, e=total) -> np.ndarray:
            return np.interp((np.arange(count) + 0.5) * e / count, a, b, period=e)

        out[kind] = {
            "response_ratio": float(c.max() / c.min()),
            "best_place_day": float(o["t"][int(c.argmax())] * day),
            "floor_m_s_year": law.floor * unit,
            "least_m_s_year": refined(even, total) * total / o["period"] * unit,
            "ceiling_m_s_year": law.ceiling * unit,
            "wait_share": float(o["d"][np.array(law.wait)].sum() / o["period"]),
        }
    return out


# 4. The full equations ----------------------------------------------------------------


def flight(
    job: tuple[str, str, float],
    change: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict:
    """Fly one rule in the full equations with a filter for all six coordinates.

    Once in a revolution, at the start of the orbit, each ship sets its clock to the
    estimated time of crossing the plane y = 0. It follows the orbit, not a timetable.
    ``size`` multiplies all errors and disturbances; the linear laws multiply with it. A
    ship farther than a tenth of the unit of length from its place is lost and is no
    longer corrected. ``change`` may turn the corrections into
    others and into those that the engine makes.
    """
    name, rule, size = job
    o = study(name)
    length, speed, day = o["scale"]
    s, gains, var, noise, kick = knowledge(o, *(size * v for v in SENSOR))
    n, ratio = len(s), o["ratio"]
    kind = "free" if rule.startswith("free") else "neutral"
    aim = o[kind]
    c = np.linalg.norm(aim, axis=1)
    law = orbit_correction_bounds(list(o["d"]), [o["rate"]] * n, list(s), list(c))
    act, edge = ~np.array(law.wait), np.array(law.band)
    if rule == "free, all times":
        act = np.ones(n, bool)
    if rule == "constant band":
        mean = np.sqrt((s**2 * o["d"]).sum() / o["period"])
        act = np.ones(n, bool)
        edge = np.full(n, least_correction_rate(o["rate"], mean, response=1.0).band)
    elif rule.startswith("zero"):
        act = np.arange(n) == (0 if rule == "zero, start" else int(c.argmax()))
        edge = np.zeros(n)
        if rule == "zero, schedule":
            # The best interval of scheduled_correction_rate, 0.797 e-folding times.
            stops = max(1, round(o["rate"] * o["period"] / 0.797))
            act = np.zeros(n, bool)
            act[np.searchsorted(o["t"], np.arange(stops) * o["period"] / stops)] = True
    rng = np.random.default_rng(7)
    ships, revs = 40, max(12, int(np.ceil(YEAR / (o["period"] * day))))
    y = rng.multivariate_normal(np.zeros(6), var, ships)
    est = np.zeros((ships, 6))
    fuel, square, count = np.zeros(ships), [], 0

    def rate(z: np.ndarray) -> np.ndarray:
        r = z[:, :3]
        a = r * [1.0, 1.0, 0.0]
        for mass, place in ((1.0 - ratio, -ratio), (ratio, 1.0 - ratio)):
            q = r - [place, 0.0, 0.0]
            a = a - mass * q / (q * q).sum(1, keepdims=True) ** 1.5
        a[:, 0] += 2.0 * z[:, 4]
        a[:, 1] -= 2.0 * z[:, 3]
        return np.hstack([z[:, 3:], a])

    def advance(z: np.ndarray, d: np.ndarray | float) -> np.ndarray:
        for _ in range(2):
            h = d / 2
            a = rate(z)
            b = rate(z + h / 2 * a)
            e = rate(z + h / 2 * b)
            z = z + h / 6 * (a + 2 * b + 2 * e + rate(z + h * e))
        return z

    flow = motion(ratio, o["state"][0])
    lost = np.zeros(ships, bool)
    for rev in range(revs):
        total = 0.0
        shift = -est[:, 1:2] / flow[1]
        y = advance(o["state"][0] + y, shift) - o["state"][0]
        est = est + shift * flow
        for k in range(n):
            d = o["d"][k]
            z = np.vstack([o["state"][k] + y, o["state"][k][None]])
            z = advance(z, d)
            y = z[:-1] - z[-1]
            y[:, 3:] += np.sqrt(kick * d) * rng.standard_normal((ships, 3))
            est = est @ o["steps"][k].T
            seen = y + np.sqrt(noise / d) * rng.standard_normal((ships, 6))
            j = (k + 1) % n
            est = est + (seen - est) @ gains[j].T
            lost |= (np.abs(y[:, :3]) > 0.1).any(1)
            y[lost], est[lost] = 0.0, 0.0
            if act[j]:
                m = est @ o["p"][j]
                u = ((np.clip(m, -edge[j], edge[j]) - m) / c[j] ** 2)[:, None] * aim[j]
                made = u
                if change is not None:
                    u, made = change(est, j, u)
                y[:, 3:] += made
                est[:, 3:] += u
                if rev >= revs // 4:
                    used = np.linalg.norm(made, axis=1)
                    fuel += used
                    count += int((used > 0).sum())
            total += (y[:, :3] ** 2).sum(1).mean() * d
        square.append(np.sqrt(total / o["period"]) * length)
    counted = (revs - revs // 4) * o["period"]
    unit = speed * YEAR / day / size
    return {
        "orbit": name,
        "rule": rule,
        "size": size,
        "revolutions": revs,
        "lost": int(lost.sum()),
        # Without meaning if ships were lost.
        "fuel_over_size_m_s_year": None
        if lost.any()
        else float(fuel.mean() / counted * unit),
        "standard_error": float(fuel.std() / np.sqrt(ships) / counted * unit),
        "p95_m_s_year": float(np.quantile(fuel, 0.95) / counted * unit),
        "corrections_per_year": count / ships / counted * YEAR / day,
        "law_floor": law.floor * unit,
        "law_ceiling": law.ceiling * unit,
        "rms_km_first_and_last_rev": [float(square[0]), float(square[-1])],
    }


# "bounds" is the rule of the upper bound with energy-neutral corrections, "free" the
# one with corrections in the best direction. The others are energy-neutral.
RULES = ("bounds", "constant band", "zero, best", "zero, start", "free")
HALO_RULES = ("bounds", "constant band", "zero, schedule", "free")
NEAR = "Earth-Moon L2, near the Moon"


def main() -> None:
    """Run all parts and print or store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    output = parser.parse_args().output
    small = [("accuracy", v) for v in (0.1, 0.3, 0.5)] + [
        ("spiral", v) for v in (0.0, 2.06)
    ]
    jobs = [
        (a, b, 1.0)
        for a in ("Earth-Moon L2 halo", "Earth-Moon L1 halo")
        for b in HALO_RULES
    ]
    jobs += [(NEAR, b, v) for b in RULES for v in (0.03, 1.0)]
    with ProcessPoolExecutor(5) as pool:
        flights = [pool.submit(flight, j) for j in jobs]
        orbits = [pool.submit(orbit_case, name) for name in ORBITS]
        cases = [pool.submit(small_case, k) for k in small]
        scaled = [
            pool.submit(scaled_case, p) for p in (12.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.25)
        ]
        shrinking = [pool.submit(shrinking_case, k) for k in SHRINKING]
        result = {
            "scaled": [f.result() for f in scaled],
            "shrinking": [f.result() for f in shrinking],
            "small": [f.result() for f in cases],
            "orbits": [f.result() for f in orbits],
            "sensor_km_m_s_m_s2": SENSOR,
            "flights": [f.result() for f in flights],
        }
    text = json.dumps(result, indent=1)
    if output:
        output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
