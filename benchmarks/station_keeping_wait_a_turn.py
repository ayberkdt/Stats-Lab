r"""Orbits on which a deviation changes sides every turn need no burns to the dear side.

On the near-Moon orbits with a negative multiplier ``-g`` the asked burn changes its
sign from one chance to the next. Let a burn to one side cost ``r`` times its size.

*Exact statement.* Take any rule, any noise that does not depend on the burns and any
number of chances; burns have no largest size. A dear burn of size ``u`` can be left out
if the burn of the next chance is changed by ``g u`` to the cheap side: the state after
that chance is the same, and the fuel is not larger if ``r >= g``. (The change adds ``g
u`` of cheap fuel at most; if the next burn was a dear one it becomes smaller.)
Repeating this from the first chance on removes every dear burn but one at the last
chance. So for ``r >= g`` the price ``r`` does not matter, even if it is infinite (if
the growth differs from turn to turn, ``r`` must reach the largest): a ship that can
push to one side only is not lost, and pays the same.

*Rule.* Burn only to the cheap side, down to ``c = (1 - ln g) sigma_M``: the burn is
``max(a - c, 0)`` where ``a`` is the asked burn, positive on the cheap side. ``c`` is a
fit to the best places, not a derived number.

``places`` finds the best ``c`` with the stationary law of the ship on a grid, and
``least`` the least fuel over all rules by dynamic programming. ``flights`` flies the
rule on the orbit of ``station_keeping_shortened_flight`` in the restricted three-body
problem, with the errors of that study.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_wait_a_turn.py \
        --output benchmarks/results/station_keeping_wait_a_turn.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from station_keeping_one_line import best_cut
from station_keeping_radio_year import TURNS_PER_YEAR, apolune, orbit, target, to
from station_keeping_shortened_flight import forward, spread
from station_keeping_smallest_burn import spread as after_noise

GROWTHS = (1.1, 1.3, 1.5, 2.189, 2.6, 3.0, 4.0)
RATIOS = (1.0, 1.5, 2.0, 3.0, 6.0, 1000.0)
CELLS = 700
RULES = ("both sides", "one side", "one side, burn to zero")
SHIPS = 40
FLOWN = 112
SEEDS = (1, 2, 3, 4)


def one_side(grow: float, stop: float) -> float:
    """Return the fuel a turn in ``s`` of ``max(a - stop, 0)`` on the cheap side."""
    low = -8 - grow * abs(stop)
    h = (stop - low) / CELLS
    x = low + (np.arange(CELLS) + 0.5) * h
    rest = np.r_[x, stop]
    ahead = -grow * rest
    move = norm.cdf(x + h / 2 - ahead[:, None]) - norm.cdf(x - h / 2 - ahead[:, None])
    full = np.c_[move, norm.sf(stop - ahead)]
    system = full.T - np.eye(CELLS + 1)
    system[-1] = 1
    law = np.linalg.solve(system, np.eye(CELLS + 1)[-1])
    d = stop - ahead
    return float(law @ (norm.pdf(d) - d * norm.sf(d)))


def least(job: tuple[float, float]) -> dict:
    """Return the least fuel in ``s`` over all rules and if it has dear burns."""
    grow, ratio = job
    points, end = 1201, 18.0
    x = np.linspace(-end, end, points)
    h = x[1] - x[0]
    k = int(7 / h)
    weights = np.exp(-((np.arange(-k, k + 1) * h) ** 2) / 2)
    weights /= weights.sum()
    near = np.abs(x) < 4
    cost = np.abs(x)
    y = -grow * x
    for _ in range(3000):
        mean = after_noise(cost, weights)
        rest = np.interp(y, x, mean)
        # Straight on outside the grid.
        rest += np.maximum(y - end, 0) * (mean[-1] - mean[-2]) / h
        rest += np.maximum(-end - y, 0) * (mean[0] - mean[1]) / h
        cheap = np.minimum.accumulate(rest - x) + x
        dear = np.minimum.accumulate((rest + ratio * x)[::-1])[::-1] - ratio * x
        new = np.minimum(cheap, dear)
        rise = (new - cost)[near]
        # The mean of two steps, since the sign changes every turn.
        cost = 0.5 * (cost + new)
        cost -= cost[points // 2]
        if np.ptp(rise) < 1e-6:
            break
    return {
        "growth": grow,
        "ratio": ratio,
        "least_fuel": float(0.5 * (rise.max() + rise.min())),
        "dear_burns": bool((dear < rest - 1e-7)[near].any()),
    }


def places(grow: float) -> dict:
    """Return the best place of the burns to one side and the loss of the rule."""
    unit = np.sqrt(grow**2 - 1)
    found = minimize_scalar(
        lambda c: one_side(grow, c),
        bounds=(-1.0, 3.0),
        method="bounded",
        options={"xatol": 1e-5},
    )
    both = best_cut(np.log(grow))[0] / unit
    return {
        "growth": grow,
        "best_place_in_sigma_M": float(found.x * unit),
        "place_of_the_rule": float(1 - np.log(grow)),
        "excess_of_the_rule": one_side(grow, (1 - np.log(grow)) / unit) / found.fun - 1,
        "least_fuel": float(found.fun),
        "over_both_sides_equal": float(found.fun / both),
    }


def fly(job: tuple[int, float]) -> list[list[float]]:
    """Return the yearly fuels in m/s of all ships, one list for each rule."""
    seed, sigma = job
    o = orbit()
    cm_s, grow = o["cm_s"], abs(o["grow"])
    here = sigma / np.sqrt(grow**2 - 1) / cm_s
    cut = best_cut(np.log(grow))[1] * here
    stop = (1 - np.log(grow)) * here
    rng = np.random.default_rng(seed)
    start = apolune()
    whole = to(start, "apo", 1)[1][0]
    half = to(start, "peri", 1)[1][0]
    gap = 0.02 * whole
    # The direction of the asked burns, from a small shift of the state.
    shifted = start.copy()
    shifted[3] += 1e-6
    axis = target(shifted, 6)[0][:, 0]
    axis /= np.linalg.norm(axis)
    n = len(RULES)
    rule = np.repeat(np.arange(n), SHIPS)
    z = np.repeat(start, n * SHIPS, 1)
    fuel = np.zeros(n * SHIPS)

    def noise(size: float) -> np.ndarray:
        """Return the same normal vectors for all rules."""
        return size * np.tile(rng.standard_normal((3, SHIPS)), (1, n))

    for _ in range(FLOWN):
        asked = target(z, 6)[0]
        a = axis @ asked
        size = np.choose(
            rule,
            [
                np.sign(a) * np.maximum(np.abs(a) - cut, 0),
                np.maximum(a - stop, 0),
                np.maximum(a, 0),
            ],
        )
        # The burn keeps the asked direction, so its small part across stays asked for.
        burn = asked * size / a
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        z[3:] += burn * (1 + noise(0.005)[0])
        z[3:] += (size > 0) * noise(0.142 / 3 / cm_s) + size * noise(np.pi / 540)
        z[:3] += noise(0.5 / o["length"])
        z[3:] += noise(0.8 / 3 / cm_s)
        z = forward(z, half - gap)
        for wait in (gap, gap, 0.0):
            z[3:] += noise(1 / 3 / cm_s)
            z = forward(z, wait) if wait else z
        z = to(z, "apo", 1)[0]
        z[3:] += noise(1 / 3 / cm_s)
    fuel[~np.isfinite(z).all(0)] = np.nan
    yearly = fuel * o["speed"] * TURNS_PER_YEAR / FLOWN
    return [yearly[rule == i].tolist() for i in range(n)]


def main() -> None:
    """Compute the tables, fly the rules and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sigma = spread()
    grow = abs(orbit()["grow"])
    year = TURNS_PER_YEAR / 100
    with ProcessPoolExecutor(args.workers) as pool:
        flown = pool.map(fly, [(seed, sigma) for seed in SEEDS])
        table = list(pool.map(least, [(g, r) for g in GROWTHS for r in RATIOS]))
        best = list(pool.map(places, GROWTHS))
        flown = list(flown)
    law = {
        "both sides": best_cut(np.log(grow))[0] / np.sqrt(grow**2 - 1),
        "one side": one_side(grow, (1 - np.log(grow)) / np.sqrt(grow**2 - 1)),
        "one side, burn to zero": one_side(grow, 0.0),
    }
    rules = {}
    for i, name in enumerate(RULES):
        y = np.concatenate([f[i] for f in flown])
        kept = y[np.isfinite(y)]
        rules[name] = {
            "mean_m_s_year": float(kept.mean()),
            "standard_error": float(kept.std() / kept.size**0.5),
            "law_m_s_year": float(law[name] * sigma * year),
            "lost": int(y.size - kept.size),
        }
    result = {
        "least": table,
        "places": best,
        "flights": {"ships": SHIPS * len(SEEDS), "turns": FLOWN, "rules": rules},
    }
    for row in (*table, *best, rules):
        print(json.dumps(row))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
