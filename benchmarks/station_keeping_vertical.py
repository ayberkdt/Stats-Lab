r"""Published station keeping on eight vertical orbits, and burns at shorter distances.

Phung and Shimane (arXiv 2610.10803, October 2026) hold Earth-Moon vertical orbits with
a predictive control that has two chances a revolution (four on L1 1011, whose reference
path is not ballistic). A deviation grows about 20 times
from one chance to the next, three e-folds. The orbits are computed here from their
periods alone; the stability index of the catalogue is a check.

Every chance has one estimate with an error of 10 km and 10 cm/s (three sigma, each
component: the high errors of Table 2 there). That they are independent from chance to
chance is a reading of this file; the study says so only of the components. Burns have
errors of 3 % (three sigma) and 0.03 cm/s. Sunlight, attitude errors and the ephemeris
are left out; the study finds 27.98 m/s a year without the first two and 28.21 with
them.

The one weight was taken from three (0.001, 0.1 and 10) on the orbit L2 1036 with two
chances, where the first loses ships and the last needs 34 m/s a year.

The control: the gain of a linear quadratic regulator with one weight for all orbits and
schedules holds the deviations that do not grow. ``burn all`` uses it as it is;
``rule`` replaces the part of the burn along the direction that acts most on the growing
part by the burn of ``station_keeping_rule``, that is with ``max(1.307 - 0.824
sqrt(ln growth), 0) sigma_M`` left over. The flights are in the full equations of the
restricted three-body problem.

With ``same information`` the errors are multiplied by ``sqrt(n / 2)`` for ``n`` chances
a revolution, so that all fixes of a revolution together tell as much as the two of the
study. ``least`` is the fuel for the growing part alone with two chances.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_vertical.py \
        --output benchmarks/results/station_keeping_vertical.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, fsolve
from station_keeping_rule import OVERSHOOT, reach

MU = 1.215058560962404e-2
LENGTH, SECONDS = 389703.0, 382981.0  # km and s of the catalogue
DAY = SECONDS / 86400
CM_S = LENGTH / SECONDS * 1e5
# Point, number in the catalogue, period in days, stability index, median fuel in m/s a
# year and median of the largest deviation in km (Table 7 there).
ORBITS = (
    (1, 1011, 24.664, 176.463, 375.657, 22359.8),
    (1, 1036, 23.517, 169.600, 28.505, 984.4),
    (1, 1072, 21.109, 177.600, 31.185, 5801.0),
    (1, 1113, 17.814, 263.734, 35.527, 864.6),
    (2, 977, 26.221, 232.332, 31.796, 1333.9),
    (2, 1011, 25.436, 211.665, 30.565, 1190.6),
    (2, 1036, 24.501, 188.426, 28.987, 1127.2),
    (2, 1072, 22.195, 154.993, 26.386, 1077.1),
)
PLACE, SPEED = 10.0 / 3, 10.0 / 3  # km and cm/s, one sigma
WEIGHT = 0.1
YEARS = 5
SHIPS = 60
STEP = 0.004
# Chances a revolution, the rule or all of the burn, same information.
FLIGHTS = (
    (2, False, False),
    (4, False, False),
    (8, False, False),
    (8, True, False),
    (4, False, True),
    (8, False, True),
)


def rate(z: np.ndarray) -> np.ndarray:
    """Return the rate of the states, one column a ship."""
    x, y, h, u, v, w = z
    a = (1 - MU) / ((x + MU) ** 2 + y * y + h * h) ** 1.5
    b = MU / ((x - 1 + MU) ** 2 + y * y + h * h) ** 1.5
    ax = x + 2 * v - a * (x + MU) - b * (x - 1 + MU)
    return np.array([u, v, w, ax, y - 2 * u - (a + b) * y, -(a + b) * h])


def with_map(_: float, s: np.ndarray) -> np.ndarray:
    """Return the rate of a state and of its linear map."""
    x, y, z = s[:3]
    one, two = np.array([x + MU, y, z]), np.array([x - 1 + MU, y, z])
    a, b = (1 - MU) / (one @ one) ** 1.5, MU / (two @ two) ** 1.5
    pull = 3 * a / (one @ one) * np.outer(one, one)
    pull += 3 * b / (two @ two) * np.outer(two, two) - (a + b) * np.eye(3)
    pull[0, 0] += 1
    pull[1, 1] += 1
    m = np.zeros((6, 6))
    m[:3, 3:] = np.eye(3)
    m[3:, :3] = pull
    m[3, 4], m[4, 3] = 2, -2
    return np.r_[rate(s[:6]), (m @ s[6:].reshape(6, 6)).ravel()]


def orbit(point: int, days: float) -> np.ndarray:
    """Return the start of the vertical orbit with a period, on the x axis.

    The family is followed from the point by the speed across the plane. A quarter of a
    period after the start the orbit meets the plane ``y = 0`` at a right angle.
    """

    def end(v: np.ndarray, up: float) -> list[float]:
        start = np.array([v[0], 0, 0, 0, v[1], up])
        e = solve_ivp(
            lambda _, s: rate(s),
            (0, v[2]),
            start,
            method="DOP853",
            rtol=1e-11,
            atol=1e-12,
        ).y[:, -1]
        return [e[1], e[3], e[5]]

    def solve(up: float, guess: np.ndarray) -> np.ndarray | None:
        v, _, flag, _ = fsolve(end, guess, args=(up,), full_output=True, xtol=1e-11)
        good = flag == 1 and np.abs(end(v, up)).max() < 1e-8
        return v if good else None

    def force(x: float) -> float:
        a = (1 - MU) * (x + MU) / abs(x + MU) ** 3
        return x - a - MU * (x - 1 + MU) / abs(x - 1 + MU) ** 3

    side = (1 - MU + 0.05, 1.4) if point == 2 else (0.6, 1 - MU - 0.05)
    place = brentq(force, *side)
    c = (1 - MU) / abs(place + MU) ** 3 + MU / abs(place - 1 + MU) ** 3
    now = np.array([place, 0, np.pi / 2 / np.sqrt(c)])
    up, h, kept = 0.02, 0.02, []
    while h > 1e-5:
        guess = now
        if len(kept) > 1:
            (u0, v0), (u1, v1) = kept[-2:]
            guess = v1 + (v1 - v0) * (up - u1) / (u1 - u0)
        new = solve(up, guess)
        if new is None or abs(new[2] - now[2]) * 4 * DAY > 1.5:
            h /= 2
            up -= h
            continue
        if kept and (kept[-1][1][2] * 4 * DAY - days) * (new[2] * 4 * DAY - days) < 0:
            u0, v0 = kept[-1]

            def miss(u: float, u0=u0, v0=v0, u1=up, v1=new) -> float:
                v = solve(u, v0 + (v1 - v0) * (u - u0) / (u1 - u0))
                return v[2] * 4 * DAY - days

            root = brentq(miss, u0, up, xtol=1e-10)
            v = solve(root, new)
            return np.array([v[0], v[1], root, 4 * v[2]])
        kept.append((up, new))
        now = new
        up += h
        h = min(1.3 * h, 0.03)
    raise RuntimeError(f"period {days} not reached")


def chances(o: np.ndarray, n: int, scale: float) -> dict:
    """Return states, maps, growth and forecast errors at ``n`` chances a period."""
    period = o[3]
    # Two chances lie at the largest heights, as in the study.
    t = (np.arange(n + 1) + (0.5 if n == 2 else 0)) * period / n
    start = np.r_[o[0], 0, 0, 0, o[1], o[2], np.eye(6).ravel()]
    e = solve_ivp(
        with_map,
        (0, t[-1]),
        start,
        method="DOP853",
        rtol=1e-11,
        atol=1e-12,
        t_eval=t,
    ).y
    since = [e[6:, j].reshape(6, 6) for j in range(n + 1)]
    maps = [since[j + 1] @ np.linalg.inv(since[j]) for j in range(n)]
    whole = np.eye(6)
    for m in maps:
        whole = m @ whole
    values, rows = np.linalg.eig(whole.T)
    i = np.argmax(np.abs(values))
    turn = float(values[i].real)
    row = [rows[:, i].real * turn]
    for m in maps[:-1]:
        row.append(row[-1] @ np.linalg.inv(m))
    row = np.array(row)
    size = np.linalg.norm(row[:, 3:], axis=1)
    error = np.hypot(
        np.linalg.norm(row[:, :3], axis=1) * PLACE * scale / LENGTH,
        size * SPEED * scale / CM_S,
    )
    back = np.r_[turn, np.ones(n - 1)]  # the chance before the first lies a turn back
    growth = np.roll(size, 1) * back / size
    asked = np.hypot(np.roll(error, 1) * back / size, error / size)
    return {
        "states": e[:6, :n],
        "maps": maps,
        "index": (turn + 1 / turn) / 2,
        "ways": row[:, 3:] / size[:, None],
        "rows": row / size[:, None],
        "growth": growth,
        "asked": asked,
        "sigma": asked / np.sqrt(growth**2 - 1),
        "wait": period / n,
    }


def gains(maps: list[np.ndarray]) -> list[np.ndarray]:
    """Return the periodic gains of the linear quadratic regulator."""
    n = len(maps)
    state = np.diag([WEIGHT] * 3 + [0.0] * 3)
    act = np.r_[np.zeros((3, 3)), np.eye(3)]
    cost, gain = np.eye(6), [np.eye(3, 6)] * n
    for _ in range(400):
        for k in reversed(range(n)):
            c = maps[k].T @ cost @ maps[k]
            gain[k] = np.linalg.solve(np.eye(3) + act.T @ c @ act, act.T @ c)
            left = np.eye(6) - act @ gain[k]
            cost = left.T @ c @ left + gain[k].T @ gain[k] + state
            cost = (cost + cost.T) / 2
    return gain


def fly(job: tuple) -> dict:
    """Fly one orbit with one schedule and return fuel and largest deviations."""
    o, n, shorten, same = job
    scale = np.sqrt(n / 2) if same else 1.0
    p = chances(o, n, scale)
    gain = gains(p["maps"])
    rng = np.random.default_rng(1)
    z = np.repeat(p["states"][:, :1], SHIPS, 1)
    fuel, far = np.zeros(SHIPS), np.zeros(SHIPS)
    turns = int(YEARS * 365.25 / (o[3] * DAY))
    steps = int(np.ceil(p["wait"] / STEP))
    h = p["wait"] / steps
    for _ in range(turns):
        for k in range(n):
            off = z - p["states"][:, k][:, None]
            far = np.maximum(far, np.linalg.norm(off[:3], axis=0))
            off[:3] += PLACE * scale / LENGTH * rng.standard_normal((3, SHIPS))
            off[3:] += SPEED * scale / CM_S * rng.standard_normal((3, SHIPS))
            burn = -gain[k] @ off
            if shorten:
                way = p["ways"][k]
                a = -(p["rows"][k] @ off)
                place = reach() - OVERSHOOT * np.sqrt(np.log(p["growth"][k]))
                left = max(place, 0) * p["sigma"][k]
                u = np.sign(a) * np.maximum(np.abs(a) - left, 0)
                burn += way[:, None] * (u - way @ burn)
            fuel += np.linalg.norm(burn, axis=0)
            z[3:] += burn * (1 + 0.01 * rng.standard_normal(SHIPS))
            z[3:] += 0.01 / 3**0.5 / CM_S * rng.standard_normal((3, SHIPS))
            for _ in range(steps):
                a = rate(z)
                b = rate(z + h / 2 * a)
                c = rate(z + h / 2 * b)
                z = z + h / 6 * (a + 2 * b + 2 * c + rate(z + h * c))
    fuel *= CM_S / 100 / (turns * o[3] * DAY / 365.25)
    return {
        "chances": n,
        "rule": shorten,
        "same_information": same,
        "days_between": p["wait"] * DAY,
        "growth": [float(p["growth"].min()), float(p["growth"].max())],
        "m_s_year": float(np.median(fuel)),
        "standard_error": float(fuel.std() / SHIPS**0.5),
        "largest_deviation_km": float(np.median(far) * LENGTH),
        "lost": int((~(far * LENGTH < 20000)).sum()),
    }


def main() -> None:
    """Compute the orbits, fly all schedules and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = []
    with ProcessPoolExecutor(args.workers) as pool:
        starts = list(pool.map(orbit, [o[0] for o in ORBITS], [o[2] for o in ORBITS]))
        flown = pool.map(fly, [(s, *f) for s in starts for f in FLIGHTS])
        for (point, number, days, index, fuel, far), s in zip(
            ORBITS, starts, strict=True
        ):
            p = chances(s, 2, 1.0)
            least = (2 / np.pi) ** 0.5 * p["asked"].sum() * CM_S / 100
            row = {
                "point": point,
                "number": number,
                "period_days": days,
                "index_published": index,
                "index": p["index"],
                "published_m_s_year": fuel,
                "published_deviation_km": far,
                "least_two_chances_m_s_year": float(least * 365.25 / days),
                "flights": [next(flown) for _ in FLIGHTS],
            }
            out.append(row)
            print(json.dumps(row), flush=True)
    if args.output:
        text = json.dumps({"ships": SHIPS, "years": YEARS, "orbits": out}, indent=1)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
