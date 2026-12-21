"""Least fuel with a smallest impulse, a fixed cost and given times of correction.

The growing coordinate ``m`` is constant between the hourly fixes. At given fixes the
rule may correct by ``u``, zero or at least ``smallest`` in size, which costs ``|u| +
fixed`` and changes ``m`` by ``c_k u``. With the waiting time in the list of choices
this is

    F_k(m) = min over u of |u| + fixed [u is not 0] + G_k(m + c_k u),
    G_k(m) = E F_{k+1}(m + e_k) - r_k,

the quasi-variational inequality of the problem in discrete time [EQ-AERO-SKFIX-001].

``solve`` finds ``F`` on a grid. ``checked`` then bounds the least cost of *all* rules
from below, and that of the rule found from above. ``F`` is linear between its places,
so the mean of ``F`` is a closed form, and each inequality is checked on whole cells
with a bound of the bend. The arithmetic is double precision; its error is near 1e-12 of
the values, while the cells leave 1e-5. ``simulated`` flies the rule as an independent
test.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_periodic_impulses.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_hours import hourly, least_fuel, left_noise, mean_size

SMALLEST = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
EVERY = (1, 24, 48, 96)


def constant(period: int, step: float) -> dict:
    """Return the problem with constant coefficients in the scaled units."""
    k = np.arange(period)
    grow = np.exp(step * period)
    # A unit-rate process: innovations over a step, read at the scale of time zero.
    var = (1.0 - np.exp(-2.0 * step)) / 2.0 * np.exp(-2.0 * step * k)
    return {
        "n": period,
        "grow": grow,
        "variance": var,
        "effect": np.exp(-step * k),
        "year": 1.0 / (period * step),
        "hours": step,
        "scale": (1.0, 1.0, 1.0),
    }


def allowed(o: dict, every: int) -> np.ndarray:
    """Return at which fixes a correction is possible, in even spacing of the orbit."""
    count = max(1, round(o["n"] / every))
    out = np.zeros(o["n"], bool)
    out[np.round(np.arange(count) * o["n"] / count).astype(int) % o["n"]] = True
    return out


def grids(o: dict, wide: np.ndarray, cells: int) -> np.ndarray:
    """Return the places of ``F`` for ``m >= 0``; they grow towards the outside."""
    t = np.linspace(0.0, 1.0, cells + 1)
    return wide[:, None] * (0.7 * t + 0.3 * t**3)[None]


def tail(x: np.ndarray, y: np.ndarray, f: np.ndarray, slope: float) -> np.ndarray:
    """Return ``F(|x|)`` with a straight line of ``slope`` beyond the last place."""
    a = np.abs(x)
    return np.interp(a, y, f) + slope * np.maximum(a - y[-1], 0.0)


def kinks_of(y: np.ndarray, f: np.ndarray, slope: float) -> tuple:
    """Return places and sizes of the kinks of ``F`` on the whole line."""
    rise = np.r_[np.diff(f) / np.diff(y), slope]
    size = np.r_[2.0 * rise[0], np.diff(rise)]
    return np.r_[-y[:0:-1], y], np.r_[size[:0:-1], size]


def averaged(x: np.ndarray, y: np.ndarray, f: np.ndarray, slope: float, var: float):
    """Return ``E F(x + e)`` in closed form, ``F`` even and straight between places."""
    # F(z) = base + the sum of w |z - a| / 2.
    a, w = kinks_of(y, f, slope)
    base = f[0] - 0.5 * (np.abs(a) * w).sum()
    return base + 0.5 * mean_size(x[:, None] - a[None], var) @ w, a, w


def best(
    x: np.ndarray,
    value: np.ndarray,
    places: np.ndarray,
    future: np.ndarray,
    c: float,
    smallest: float,
    fixed: float,
    tilt: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the least cost with a correction and its target for each ``x >= 0``.

    With ``tilt`` the smallest impulse limits the size of the whole vector. A tilted
    impulse of the smallest size then moves ``x`` by any amount up to ``c smallest``.
    """
    full = np.r_[-places[:0:-1], places]
    line = np.r_[future[:0:-1], future]
    down = line + full / c * -1.0
    # Towards zero from x: targets z <= x - c smallest; G(z) + (x - z) / c.
    least = np.minimum.accumulate(down)
    where = np.maximum.accumulate(np.where(down <= least, np.arange(len(down)), 0))
    i = np.searchsorted(full, x - c * smallest, side="right") - 1
    ok = i >= 0
    cost = np.where(ok, least[np.maximum(i, 0)] + x / c + fixed, np.inf)
    target = full[where[np.maximum(i, 0)]]
    # A target exactly at the smallest impulse lies between places.
    z = x - c * smallest
    exact = np.interp(np.abs(z), places, future) + smallest + fixed
    better = exact < cost
    cost, target = np.where(better, exact, cost), np.where(better, z, target)
    if tilt:
        # G is even and rises with |z|: the best tilted target is zero.
        home = np.interp(0.0, places, future) + smallest + fixed
        near = (x < c * smallest) & (home < cost)
        cost, target = np.where(near, home, cost), np.where(near, 0.0, target)
    return cost, target


def solve(
    o: dict,
    act: np.ndarray,
    smallest: float,
    fixed: float,
    cells: int = 160,
    turns: int = 4,
    wide: float = 0.0,
    tilt: bool = False,
) -> dict:
    """Return the value function and the rule. ``smallest`` and ``fixed`` are in m/s.

    ``tilt``: the smallest impulse limits the size of the vector, as for an engine that
    can point anywhere, and not the part along the growing mode.
    """
    n, grow = o["n"], abs(o["grow"])
    unit = o["scale"][1]
    small, fixed = smallest / unit, fixed / unit
    c = o["effect"]
    left = np.sqrt(2.0 * left_noise(o))
    reach = np.maximum(3.2 * left, wide * left)
    # Outside all places the rule corrects at the next chance: the slope there.
    later = np.zeros(n)
    last = 0.0
    for _ in range(2):
        last /= grow
        for k in range(n - 1, -1, -1):
            last = max(last, c[k] if act[k] else 0.0)
            later[k] = last
    reach = np.maximum(reach, 2.6 * small * later)
    slope = 1.0 / later
    x = grids(o, reach, cells)
    f = np.minimum(x**2 / left[:, None], x) * slope[:, None]
    g = np.zeros_like(f)
    go = np.zeros_like(f, bool)
    aim = np.zeros_like(f)
    rate = np.zeros(n)
    for _ in range(turns):
        for k in range(n - 1, -1, -1):
            j = (k + 1) % n
            s = grow if j == 0 else 1.0
            mean = averaged(x[k], x[j] / s, f[j], slope[j] * s, o["variance"][k])[0]
            rate[k] = mean[0]
            g[k] = mean - mean[0]
            f[k] = g[k]
            go[k] = False
            if act[k]:
                cost, target = best(x[k], g[k], x[k], g[k], c[k], small, fixed, tilt)
                go[k] = cost < g[k]
                f[k] = np.minimum(g[k], cost)
                aim[k] = target
    return {
        "x": x,
        "f": f,
        "g": g,
        "go": go,
        "aim": aim,
        "slope": slope,
        "rate": rate,
        "small": small,
        "fixed": fixed,
        "act": act,
        "tilt": tilt,
        "fuel": rate.sum() * o["year"],
    }


def checked(o: dict, law: dict, fine: int = 4) -> dict:
    """Bound the least cost from below on whole cells.

    ``F`` and ``G`` from ``solve`` are the values before and after the correction of a
    fix. ``r_k`` is the least of ``E F_{k+1}(z + e) - G_k(z)`` over all ``z``, and
    ``F_k <= G_k`` and ``F_k(x) <= |x - z| / c + fixed + G_k(z)`` for all allowed ``z``.
    A violation ``d`` of the last two is subtracted from ``r_k``, since ``F_k - d`` has
    none and there is one such step at a fix.
    """
    n, grow = o["n"], abs(o["grow"])
    rate, worst = np.zeros(n), 0.0
    for k in range(n):
        j = (k + 1) % n
        s = grow if j == 0 else 1.0
        y, fy = law["x"][j] / s, law["f"][j]
        x, f, g = law["x"][k], law["f"][k], law["g"][k]
        # The slope of the mean far out. The argument beyond the grid needs it to be at
        # least that of F_k, and that of F_k at a chance to be at most 1 / c.
        steep = law["slope"][j] * s
        if steep < law["slope"][k] * (1.0 - 1e-12) or (
            law["act"][k] and law["slope"][k] * o["effect"][k] > 1.0 + 1e-12
        ):
            raise ValueError(f"tail slopes do not allow the check at step {k}")
        t = np.arange(fine) / fine
        grid = np.r_[(x[:-1, None] + np.diff(x)[:, None] * t).ravel(), x[-1]]
        extra = y[-1] + 6.0 * np.sqrt(o["variance"][k])
        if extra > grid[-1]:
            grid = np.r_[grid, np.linspace(grid[-1], extra, 40 * fine)[1:]]
        mean, a, w = averaged(grid, y, fy, steep, o["variance"][k])
        gap = mean - tail(grid, x, g, steep)
        # Bend of the mean: the kinks smoothed by the normal density.
        sd = np.sqrt(o["variance"][k])
        width = np.diff(grid)
        peak = np.zeros(len(width))
        for q in np.array_split(np.arange(len(width)), 8):
            lo, hi = grid[q][:, None], grid[q + 1][:, None]
            far = np.maximum(np.maximum(lo - a[None], a[None] - hi), 0.0) / sd
            peak[q] = np.exp(-(far**2) / 2.0) @ np.maximum(w, 0.0)
        bend = peak / (sd * np.sqrt(2.0 * np.pi))
        # G_k is straight on each cell, so the gap is at least its chord less the bend.
        low = np.minimum(gap[:-1], gap[1:]) - bend * width**2 / 8.0
        # Beyond the grid both are straight up to a mean above the line.
        rate[k] = low.min()
        if law["act"][k]:
            c = o["effect"][k]
            full = np.r_[-x[:0:-1], x]
            line = np.r_[g[:0:-1], g]
            # F and G are straight between places: the excess is largest where x and z
            # are places, or |x - z| is the smallest impulse and one of both is a place.
            # Beyond the last place it does not grow, as G is there steeper than F and F
            # no steeper than 1 / c.
            step = c * law["small"]
            down = np.minimum.accumulate(line - full / c)
            up = np.minimum.accumulate((line + full / c)[::-1])[::-1]
            i = np.searchsorted(full, x - step, side="right") - 1
            low_z = np.where(i >= 0, down[np.maximum(i, 0)], np.inf) + x / c
            i = np.searchsorted(full, x + step, side="left")
            high_z = np.where(i < len(full), up[np.minimum(i, len(full) - 1)], np.inf)
            over = max((f - low_z).max(), (f - high_z + x / c).max())
            for way in (step, -step):
                z = np.r_[x - way, full]
                top = np.r_[x, full + way]
                before = tail(top, x, f, law["slope"][k])
                over = max(over, (before - tail(z, x, g, steep)).max() - law["small"])
            if law["tilt"]:
                # A tilted impulse of the smallest size reaches any z with
                # |x - z| < c small. F - min G over that window is largest where x is a
                # place or a place shifted by c small: in between F is straight and the
                # minimum of G is concave.
                pts = np.unique(np.r_[x, x + step, np.abs(x - step)])
                edge = np.minimum(
                    tail(np.abs(pts - step), x, g, steep), tail(pts + step, x, g, steep)
                )
                lo = np.searchsorted(full, pts - step, side="right")
                hi = np.searchsorted(full, pts + step, side="left")
                inside = np.array(
                    [
                        line[a:b].min() if b > a else np.inf
                        for a, b in zip(lo, hi, strict=True)
                    ]
                )
                window = np.minimum(edge, inside)
                before = tail(pts, x, f, law["slope"][k])
                over = max(over, (before - window).max() - law["small"])
            over = max(over - law["fixed"], (f - g).max())
            if over > 0.0:
                worst = max(worst, over)
                rate[k] -= over
    return {"floor": rate.sum() * o["year"], "largest_excess": worst}


def simulated(o: dict, law: dict, ships: int, revs: int, seed: int) -> dict:
    """Fly the rule. The cost is the fuel and the fixed cost."""
    rng = np.random.default_rng(seed)
    n, grow = o["n"], o["grow"]
    m, cost, fuel = np.zeros(ships), np.zeros(ships), np.zeros(ships)
    count, size = 0, []
    first = revs // 4
    root = np.sqrt(o["variance"])
    for rev in range(revs):
        for k in range(n):
            if law["act"][k]:
                a = np.abs(m)
                x = law["x"][k]
                i = np.searchsorted(x, a)
                go = law["go"][k][np.minimum(i, len(x) - 1)]
                if go.any():
                    c = o["effect"][k]
                    aim = np.interp(a[go], x, law["aim"][k])
                    beyond = a[go] > x[-1]
                    aim[beyond] = law["aim"][k][-1]
                    if law["tilt"]:
                        u = np.maximum(np.abs(a[go] - aim) / c, law["small"])
                    else:
                        aim = np.minimum(aim, a[go] - c * law["small"])
                        u = (a[go] - aim) / c
                    m[go] = np.sign(m[go]) * aim
                    if rev >= first:
                        fuel[go] += u
                        cost[go] += u + law["fixed"]
                        count += int(go.sum())
                        size.append(u)
            m = m + root[k] * rng.standard_normal(ships)
        m = m * grow
    counted = revs - first
    total = cost / counted * o["year"]
    size = np.concatenate(size) if size else np.zeros(1)
    return {
        "cost": float(total.mean()),
        "error": float(total.std(ddof=1) / np.sqrt(ships)),
        "fuel": float(fuel.mean() / counted * o["year"]),
        "corrections_per_year": count / ships / counted * o["year"] / o["scale"][1]
        if o["scale"][1] != 1.0
        else count / ships / counted * o["year"],
        "median_impulse_mm_s": float(np.median(size) * o["scale"][1] * 1e3),
    }


def case(job: tuple) -> dict:
    """Solve, check and fly one setting. The engine can point anywhere."""
    name, every, smallest, fixed, cells = job
    o = hourly(name)
    act = allowed(o, every)
    law = solve(o, act, smallest * 1e-3, fixed * 1e-3, cells, tilt=True)
    low = checked(o, law)
    flown = simulated(o, law, 3000, 30, 3)
    chance = np.flatnonzero(act)
    trigger, target = [], []
    unit = o["effect"] * 1e-3 / o["scale"][1]
    for k in chance[:: max(1, len(chance) // 24)]:
        i = np.flatnonzero(law["go"][k])
        # In mm/s of the correction that would remove the whole deviation.
        trigger.append(float(law["x"][k][i[0]] / unit[k]) if len(i) else None)
        target.append(float(law["aim"][k][i[0]] / unit[k]) if len(i) else None)
    return {
        "orbit": name,
        "hours_between_chances": o["n"] / act.sum() * o["hours"],
        "smallest_mm_s": smallest,
        "fixed_mm_s": fixed,
        "cells": cells,
        "recursion": law["fuel"],
        "floor": low["floor"],
        "largest_excess": low["largest_excess"],
        **flown,
        "hour_of_chance": (chance[:: max(1, len(chance) // 24)] * o["hours"]).tolist(),
        "trigger_mm_s": trigger,
        "target_mm_s": target,
    }


def limit(job: tuple[float, float, float]) -> dict:
    """Compare constant coefficients with the closed forms of ADR-0611."""
    from uncertis.engineering.aerospace import limited_correction_rate

    step, small, fixed = job
    o = constant(round(1.0 / step), step)
    law = solve(o, np.ones(o["n"], bool), small, fixed, 160, 6)
    exact = limited_correction_rate(
        1.0, 1.0, response=1.0, smallest=small, fixed_cost=fixed
    )
    return {
        "step": step,
        "smallest": small,
        "fixed": fixed,
        "recursion": float(law["fuel"]),
        "closed_form": exact.cost,
    }


NAMES = ("Earth-Moon L2 halo", "Earth-Moon L1 halo", "Earth-Moon L2, near the Moon")


def main() -> None:
    """Run all settings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # A large impulse makes kinks of the value function, which need more places.
    jobs = [(a, 24, s, 0.0, 160 if s < 10.0 else 480) for a in NAMES for s in SMALLEST]
    jobs += [
        (a, e, s, 0.0, c)
        for a in NAMES
        for e in EVERY
        if e != 24
        for s, c in ((0.3, 160), (10.0, 480))
    ]
    jobs += [(a, 24, 0.0, f, 160) for a in NAMES[:2] for f in (0.3, 3.0)]
    jobs += [(NAMES[0], 24, 10.0, 0.0, c) for c in (80, 320)]
    tests = [
        (step, *kind)
        for kind in ((0.0, 0.0), (0.5, 0.0), (1.5, 0.0), (0.0, 0.3), (0.5, 0.3))
        for step in (0.04, 0.02, 0.01)
    ]
    with ProcessPoolExecutor(5) as pool:
        near = pool.map(limit, tests)
        rows = list(pool.map(case, jobs))
        result = {
            "limits": list(near),
            "cases": rows,
            "free": {a: least_fuel(hourly(a))["fuel"] for a in NAMES},
        }
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for r in result["limits"]:
        print(r)
    for r in rows:
        print(
            *(round(v, 5) if isinstance(v, float) else v for v in list(r.values())[:13])
        )


if __name__ == "__main__":
    main()
