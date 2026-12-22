r"""Fly the shifted aim on a Sun-Earth L2 halo orbit where burns to the Sun are dear.

The full equations of the restricted three-body problem with a constant push of sunlight
along the Sun line. Errors and areas are those of ``telescope`` in
``station_keeping_dear_side``: a burn every 21 days, a velocity error of 2/3 cm/s and a
burn error of 1/15 cm/s on each axis (one sigma), a mass of 6200 kg (assumed), and a
sunlit area that is uniform between 105 and 163 square metres, stays for one week or for
three, and is unknown when the burn is planned. A position error of 2 km an axis is
added (assumed). A burn with a part toward the Sun costs ``r`` times its size.

The targeter asks for the burn along the direction that acts most on the growing part;
it makes the velocity along the Sun line zero at a later crossing of the plane ``y =
0``, 60 to 150 days ahead. The rules change the size only:

* ``largest area``: the targeter assumes 163 square metres and all of the burn is made;
* ``burn all``: the mean area, all of the burn;
* ``equal places``: the mean area, the rule of ``station_keeping_rule`` for ``r = 1``;
* ``rule``: the same for the price ``r`` of the burns toward the Sun.

``sigma_M`` and the growth from burn to burn come from the linear map along the orbit,
so nothing is tuned to the flights.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_dear_side_flight.py \
        --output benchmarks/results/station_keeping_dear_side_flight.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import fsolve
from station_keeping_rule import burn as shortened
from station_keeping_rule import yearly_fuel

MU = 3.0404e-6  # Earth and Moon over the whole mass
LENGTH = 1.495978707e8  # km
DAY = 2 * np.pi / 365.25  # one day in units of time
CM_S = LENGTH * 1e5 * DAY / 86400  # cm/s for one unit of velocity
MASS, REFLECT, LIGHT = 6200.0, 1.811, 4.56e-6  # kg, -, N/m^2
AREAS = (105.0, 134.0, 163.0)
STEP = 0.25 * DAY
WEEKS = 3
HEIGHT = 300000.0  # km, height of the halo over the plane at the Sun side
PLACE, SPEED, FAULT = 2.0, 2 / 3, 1 / 15  # km, cm/s, cm/s
RULES = ("largest area", "burn all", "equal places", "rule")
SHIPS = 50
SEEDS = (1, 2, 3, 4)
BURNS = 104  # six years
SKIP = 6


def push(area: np.ndarray | float) -> np.ndarray | float:
    """Return the acceleration by sunlight in units of the problem."""
    metres = LIGHT * REFLECT * np.asarray(area) / MASS
    return metres * 100 * 86400 / DAY / CM_S


def motion(z: np.ndarray, light: np.ndarray | float) -> np.ndarray:
    """Return the rate of the states, one column a ship."""
    x, y, h, u, v, w = z
    a = (1 - MU) / ((x + MU) ** 2 + y * y + h * h) ** 1.5
    b = MU / ((x - 1 + MU) ** 2 + y * y + h * h) ** 1.5
    return np.array(
        [
            u,
            v,
            w,
            x + 2 * v - a * (x + MU) - b * (x - 1 + MU) + light,
            y - 2 * u - (a + b) * y,
            -(a + b) * h,
        ]
    )


def step(z: np.ndarray, h: np.ndarray | float, light: np.ndarray | float) -> np.ndarray:
    """Make one step of the classical method of fourth order."""
    a = motion(z, light)
    b = motion(z + h / 2 * a, light)
    c = motion(z + h / 2 * b, light)
    d = motion(z + h * c, light)
    return z + h / 6 * (a + 2 * b + 2 * c + d)


def go(z: np.ndarray, time: float, light: np.ndarray | float) -> np.ndarray:
    """Carry all states forward by the same time."""
    count = max(int(np.ceil(time / STEP - 1e-9)), 1)
    for _ in range(count):
        z = step(z, time / count, light)
    return z


def crossing(z: np.ndarray, time: float, light: float) -> np.ndarray:
    """Return the states at the crossing of ``y = 0`` near the given time."""
    z = go(z, time, light)
    for _ in range(6):
        z = step(z, np.clip(-z[1] / z[4], -20 * DAY, 20 * DAY), light)
    return z


@lru_cache(maxsize=1)
def halo() -> dict:
    """Return the orbit, its period and the linear numbers at each day."""
    light = float(push(AREAS[1]))

    def start(v: np.ndarray) -> np.ndarray:
        return np.array([v[0], 0, HEIGHT / LENGTH, 0, v[1], 0])[:, None]

    def miss(v: np.ndarray) -> list[float]:
        end = go(start(v), v[2], light)[:, 0]
        return [end[1], end[3] * 10, end[5] * 10]

    guess = [1.0083, 0.0098, 90 * DAY]
    found, _, flag, text = fsolve(miss, guess, full_output=True, xtol=1e-13)
    if flag != 1 or np.abs(miss(found)).max() > 1e-10:
        raise RuntimeError(f"no halo orbit: {text}")
    period = 2 * found[2]
    days = int(round(period / DAY))
    dt = period / days
    z = [start(found)]
    maps = []
    for _ in range(days):
        shift = 1e-7 * np.eye(6)
        ends = go(np.c_[z[-1] + shift, z[-1] - shift, z[-1]], dt, light)
        maps.append((ends[:, :6] - ends[:, 6:12]) / 2e-7)
        z.append(ends[:, 12:])
    whole = np.eye(6)
    for m in maps:
        whole = m @ whole
    values, rows = np.linalg.eig(whole.T)
    i = np.argmax(np.abs(values))
    grow = float(values[i].real)
    # Rows that read off the growing part, larger the earlier the deviation.
    row = [rows[:, i].real * grow]
    for m in reversed(maps):
        row.append(row[-1] @ m)
    row = np.array(row[::-1])
    return {
        "states": np.array([s[:, 0] for s in z]),
        "rows": row,
        "grow": grow,
        "period": period,
        "dt": dt,
        "days": days,
    }


def row_at(o: dict, time: float) -> np.ndarray:
    """Return the row at any time, by straight lines between the days."""
    turns, rest = divmod(time, o["period"])
    i = min(int(rest / o["dt"]), o["days"] - 1)
    part = rest / o["dt"] - i
    row = (1 - part) * o["rows"][i] + part * o["rows"][i + 1]
    return row / o["grow"] ** turns


def plan(weeks: int, first: float) -> dict:
    """Return direction, growth and forecast error of each burn chance."""
    o = halo()
    gap, week = 21 * DAY, 7 * DAY
    times = first + gap * np.arange(BURNS + 1)
    size = np.array([np.linalg.norm(row_at(o, t)[3:]) for t in times])
    way = np.array([row_at(o, t)[3:] for t in times]) / size[:, None]
    # The cheap side is away from the Sun, along x.
    way *= np.sign(way[:, :1])
    grow = size[:-1] / size[1:]
    unit = push(1.0) * (AREAS[2] - AREAS[0]) / 12**0.5
    spread = []
    for k in range(BURNS):
        row = row_at(o, times[k])
        fix = np.linalg.norm(row[:3] * PLACE / LENGTH) ** 2
        fix += np.linalg.norm(row[3:]) ** 2 * (SPEED**2 + FAULT**2) / CM_S**2
        grid = times[k] + (np.arange(21) + 0.5) * DAY
        light = np.array([row_at(o, t)[3] for t in grid]) * DAY * unit
        parts = light.reshape(3, 7).sum(1)
        area = (parts**2).sum() if weeks == 1 else parts.sum() ** 2
        # Read by a burn at the next chance, over the growth.
        s = np.sqrt(fix + area) / size[k + 1] * CM_S
        spread.append(s / np.sqrt(grow[k] ** 2 - 1))
    # The errors before chance k + 1 belong to that chance.
    return {
        "times": times,
        "way": way,
        "grow": np.r_[grow[:1], grow[:-1]],
        "sigma": np.r_[spread[:1], spread[:-1]],
        "week": week,
    }


def fly(job: tuple[int, int, float]) -> list[list[float]]:
    """Return yearly fuel in m/s and share of dear burns of all ships, by rule."""
    weeks, seed, ratio = job
    o = halo()
    rng = np.random.default_rng(seed)
    first = rng.uniform(0, o["period"])
    p = plan(weeks, first)
    n = len(RULES)
    middle = float(push(AREAS[1]))
    start = go(o["states"][0][:, None], first, middle) if first else o["states"][:1].T
    z = np.repeat(start, n * SHIPS, 1)
    used, dear, lost = np.zeros((3, n, SHIPS))
    half = o["period"] / 2
    assumed = np.repeat([push(AREAS[2]), middle, middle, middle], SHIPS)

    def same(size: float) -> np.ndarray:
        """Return the same normal vectors for all rules."""
        return size * np.tile(rng.standard_normal((3, SHIPS)), (1, n))

    for k in range(BURNS):
        time, way = p["times"][k], p["way"][k][:, None]
        known = z.copy()
        known[:3] += same(PLACE / LENGTH)
        known[3:] += same(SPEED / CM_S)
        # Crossings lie at whole halves of the period.
        ahead = (np.floor((time + 60 * DAY) / half) + 1) * half - time
        asked = np.zeros(n * SHIPS)
        for _ in range(6):
            trial = known.copy()
            trial[3:] += way * asked
            more = trial.copy()
            more[3:] += way * 1e-8
            a = crossing(trial, ahead, assumed)[3]
            slope = (crossing(more, ahead, assumed)[3] - a) / 1e-8
            asked = asked - np.clip(a / slope, -20 / CM_S, 20 / CM_S)
        # The asked burn as a deviation: positive if a burn to the cheap side heals it.
        a = (asked * CM_S).reshape(n, SHIPS)
        sigma, grow = p["sigma"][k], p["grow"][k]
        size = np.array(
            [
                a[0],
                a[1],
                shortened(a[2], sigma, grow),
                shortened(a[3], sigma, grow, dear=ratio),
            ]
        )
        if k >= SKIP:
            used += np.where(size > 0, size, -ratio * size)
            dear += size < 0
        z[3:] += way * size.ravel() / CM_S
        z[3:] += (size.ravel() != 0) * same(FAULT / CM_S)
        for i in range(WEEKS):
            if weeks == 1 or i == 0:
                area = np.tile(rng.uniform(AREAS[0], AREAS[2], SHIPS), n)
            z = go(z, p["week"], push(area))
        lost += (np.abs(z[1]).reshape(n, SHIPS) > 0.02) | ~np.isfinite(z[1]).reshape(
            n, SHIPS
        )
    years = (BURNS - SKIP) * 21 / 365.25
    return [
        (used / 100 / years).tolist(),
        (dear / (BURNS - SKIP)).tolist(),
        (lost > 0).tolist(),
    ]


def law(weeks: int, ratio: float) -> dict:
    """Return the yearly fuel by the law, the mean over the places of the burns."""
    fuel, sigma, grow = [], [], []
    for first in np.arange(8) / 8 * halo()["period"]:
        p = plan(weeks, float(first))
        for s, g in zip(p["sigma"], p["grow"], strict=True):
            fuel.append(yearly_fuel(s, g, 365.25 / 21, ratio) / 100)
        sigma += p["sigma"].tolist()
        grow += p["grow"].tolist()
    return {
        "law_m_s_year": float(np.mean(fuel)),
        "sigma_M_cm_s": [float(np.min(sigma)), float(np.max(sigma))],
        "growth": [float(np.min(grow)), float(np.max(grow))],
    }


def main() -> None:
    """Fly all cases and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    o = halo()
    result = {
        "period_days": o["period"] / DAY,
        "multiplier": o["grow"],
        "e_fold_days": o["period"] / DAY / np.log(o["grow"]),
        "ships": SHIPS * len(SEEDS),
        "burns": BURNS - SKIP,
        "cases": [],
    }
    cases = [(w, r) for w in (1, 3) for r in (1.0, 3.0)]
    with ProcessPoolExecutor(args.workers) as pool:
        flown = pool.map(fly, [(w, s, r) for w, r in cases for s in SEEDS])
        for weeks, ratio in cases:
            runs = [next(flown) for _ in SEEDS]
            case = {"weeks_with_one_area": weeks, "ratio": ratio, **law(weeks, ratio)}
            for i, name in enumerate(RULES):
                y = np.concatenate([r[0][i] for r in runs])
                case[name] = {
                    "m_s_year": float(y.mean()),
                    "standard_error": float(y.std() / y.size**0.5),
                    "dear_burns": float(np.mean([r[1][i] for r in runs])),
                    "lost": int(np.sum([r[2][i] for r in runs])),
                }
            result["cases"].append(case)
            print(json.dumps(case), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
