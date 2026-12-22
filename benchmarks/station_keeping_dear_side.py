r"""Least fuel when burns to one side cost more, or cannot be made at all.

The Webb telescope can hardly push toward the Sun: such a burn needs about three times
the size (Petersen, NTRS 20190028877), and its burns are aimed so that the next one is
again away from the Sun (Logan et al., 2024, NTRS 20230018630). How far should the aim
be shifted?

Model: the asked burn ``M`` grows by ``lambda`` a turn and receives normal noise. Fuel
is ``u`` for a burn to the cheap side and ``r u`` for one to the dear side. All places
are in units of ``sigma_M``, the forecast error of the burn after the last fix.

*Limit of many chances.* With ``D`` Dawson's integral take ``W' = 2 D(y) + k
exp(-y^2)``, a solution of ``W''/2 + y W' = 1``. A burn lowers ``W`` by at most ``max
W'`` times its size on the cheap side and ``max(-W')`` on the dear one. If ``k`` is
chosen so that the second is ``r`` times the first, then ``1 / max W'`` is a floor of
the fuel, and burns that hold ``y`` between the two places of the maxima reach it.
There ``W'' = 0``, so ``y W' = 1``: the least fuel per e-fold is ``R sigma_M`` where
``R`` is the place at which the cheap burns begin, and the dear ones begin at ``L = R
/ r``.

*Finite chances.* The best two places are searched with the stationary law of the asked
burn on a grid. ``rule`` is the simple rule: the cut ``t`` of
``station_keeping_one_line`` around an aim shifted by ``(R - L) / 2`` of the limit, and
its fuel predicted by the law times ``R(r) / R(1)``.

*One side only.* The burns stop at ``y = z sigma_M`` before the target. All noise to
come, carried back to now, has the standard deviation ``sigma_M``; so the ship passes to
the side where it cannot be corrected with the chance ``Phi(-z)`` a turn, about, and
the fuel is ``z (lambda - 1) sigma_M`` a turn.

*Dear side and smallest burn at once* (``together``): ``station_keeping_rule.burn`` is
flown and compared with the least cost by dynamic programming on a grid; the smallest
burn is in units of the standard deviation ``s`` of the asked burn after a full one.

*A telescope like Webb* (``telescope``) is an estimate and no flight: one growing
coordinate at the Sun-Earth L2 point with everything along the Sun line. From Dichmann
et al. (ISSFD 2014): a burn every 21 days, a sunlit area between 105 and 163 square
metres that is not known ahead, a coefficient of 1.811, a velocity error of 2 cm/s
(three sigma, one axis of it here) and a burn error of 0.2 cm/s (three sigma). Assumed
here: a mass of 6200 kg, and an area that is uniform between its limits and stays for
one week or for three. A burn toward the Sun costs three times its size.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_dear_side.py \
        --output benchmarks/results/station_keeping_dear_side.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import dawsn
from scipy.stats import norm
from station_keeping_one_line import best_cut
from station_keeping_rule import burn, yearly_fuel
from station_keeping_smallest_burn import spread

RATIOS = (1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0, 100.0)
GROWTHS = (1.1, 1.5, 2.189, 2.6, 4.0)
CHECKED = (1.0, 2.0, 3.0, 10.0)
CELLS = 160
MARGINS = (3.0, 4.0, 5.0)


def top(k: float) -> tuple[float, float]:
    """Return the largest value of ``2 D(y) + k exp(-y^2)`` and its place."""

    def slope(y: float) -> float:
        return -(2 * dawsn(y) + k * np.exp(-y * y))

    grid = np.linspace(-1, 6, 7001)
    i = int(np.argmin(slope(grid)))
    low, high = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    found = minimize_scalar(
        slope, bounds=(low, high), method="bounded", options={"xatol": 1e-12}
    )
    return float(-found.fun), float(found.x)


def limit(ratio: float) -> dict:
    """Return the least fuel per e-fold and the two places of the burns."""

    def miss(k: float) -> float:
        return ratio * top(-k)[0] - top(k)[0]

    k = 0.0 if ratio == 1 else brentq(miss, 0, 2 * ratio, xtol=1e-13)
    slope, cheap = top(-k)
    dear = top(k)[1]
    return {
        "ratio": ratio,
        "fuel_per_e_fold": 2**0.5 / slope,
        "cheap_burns_begin_at": 2**0.5 * cheap,
        "dear_burns_begin_at": 2**0.5 * dear,
        "shift": (cheap - dear) / 2**0.5,
    }


def excess(d: np.ndarray) -> np.ndarray:
    """Return the mean of a standard normal number above ``d``."""
    return norm.pdf(d) - d * norm.sf(d)


def fuel(grow: float, dear: float, cheap: float, ratio: float) -> tuple[float, float]:
    """Return fuel a turn and share of the dear burns; places and fuel in ``s``.

    After a burn the ship is between ``-dear`` and ``cheap``.
    """
    h = (cheap + dear) / CELLS
    x = -dear + (np.arange(CELLS) + 0.5) * h
    rest = np.r_[-dear, x, cheap]
    n = rest.size
    move = np.empty((n, n))
    ahead = grow * rest[:, None]
    move[:, 1:-1] = norm.cdf(x + h / 2 - ahead) - norm.cdf(x - h / 2 - ahead)
    move[:, 0] = norm.cdf(-dear - grow * rest)
    move[:, -1] = norm.sf(cheap - grow * rest)
    system = move.T - np.eye(n)
    system[-1] = 1
    law = np.linalg.solve(system, np.eye(n)[-1])
    one = law @ excess(cheap - grow * rest)
    other = law @ excess(dear + grow * rest)
    return float(one + ratio * other), float(other / (one + other))


def finite(grow: float, ratio: float) -> dict:
    """Return the best places and what the simple rules cost for a finite growth."""
    unit = np.sqrt(grow**2 - 1)  # s in units of sigma_M
    factor, band = best_cut(np.log(grow))
    cut = band / unit
    bound = limit(ratio)
    shift = bound["shift"] / unit

    def total(v: np.ndarray) -> float:
        return fuel(grow, v[0], v[1], ratio)[0] if v[0] + v[1] > 0.01 else 9.0

    found = minimize(
        total,
        [cut - shift, cut + shift],
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-9},
    )
    least, share = fuel(grow, *found.x, ratio)
    predicted = factor / unit * bound["fuel_per_e_fold"] / limit(1.0)["fuel_per_e_fold"]
    whole = (2 / np.pi) ** 0.5 * (1 + ratio) / 2
    return {
        "growth": grow,
        "ratio": ratio,
        "dear_burns_begin_at": float(found.x[0] * unit),
        "cheap_burns_begin_at": float(found.x[1] * unit),
        "shift": float((found.x[1] - found.x[0]) / 2 * unit),
        "fuel_per_e_fold": float(least * unit / np.log(grow)),
        "share_of_dear_burns": share,
        "excess_simple_rule": total([cut - shift, cut + shift]) / least - 1,
        "excess_without_shift": total([cut, cut]) / least - 1,
        "excess_burn_all": float(whole / least - 1),
        "predicted_over_least": float(predicted / least),
    }


def one_side(grow: float, margin: float) -> dict:
    """Return loss and fuel a turn if burns stop at ``margin sigma_M``, one side only.

    The law is that of a ship that is not lost, after many turns.
    """
    unit = np.sqrt(grow**2 - 1)
    stop = margin / unit
    cells = 1500
    h = stop / cells
    x = (np.arange(cells) + 0.5) * h
    rest = np.r_[x, stop]
    move = norm.pdf(x - grow * rest[:, None]) * h
    law = np.r_[np.zeros(cells), 1.0]
    for _ in range(3000):
        new = np.r_[law @ move, law @ norm.sf(stop - grow * rest)]
        new /= new.sum()
        done = np.abs(new - law).sum() < 1e-13
        law = new
        if done:
            break
    lost = float(law @ norm.sf(grow * rest))
    used = float(law @ excess(stop - grow * rest)) * unit
    return {
        "growth": grow,
        "margin": margin,
        "lost_a_turn": lost,
        "lost_over_normal_tail": lost / float(norm.sf(margin)),
        "fuel_a_turn": used,
        "fuel_over_formula": used / (margin * (grow - 1)),
    }


def least(grow: float, smallest: float, ratio: float, points: int = 1201) -> float:
    """Return the least mean fuel a turn in ``s``, by dynamic programming."""
    end = 14 + 4 * smallest
    x = np.linspace(-end, end, points)
    h = x[1] - x[0]
    k = int(8 / h)
    weights = np.exp(-((np.arange(-k, k + 1) * h) ** 2) / 2)
    weights /= weights.sum()
    steps = int(round(smallest / h))
    near = np.abs(x) < 4
    cost = np.abs(x)
    for _ in range(4000):
        ahead = np.interp(grow * x, x, spread(cost, weights))
        ahead = np.where(np.abs(grow * x) > end, 1e6, ahead)
        down, up = np.full(points, 1e6), np.full(points, 1e6)
        down[steps:] = np.minimum.accumulate(ahead - x)[: points - steps]
        rising = np.minimum.accumulate((ahead + ratio * x)[::-1])[::-1]
        up[: points - steps] = rising[steps:]
        new = np.minimum(ahead, np.minimum(down + x, up - ratio * x))
        rise = (new - cost)[near]
        cost = new - new[points // 2]
        if np.ptp(rise) < 1e-7:
            break
    return float(0.5 * (rise.max() + rise.min()))


def together(grow: float, ratio: float) -> list[dict]:
    """Compare the rule with the least fuel for some smallest burns."""
    sigma = 1 / np.sqrt(grow**2 - 1)
    rows = []
    for smallest in (0.0, 0.5, 1.0, 2.0, 2.6):
        rng = np.random.default_rng(1)
        z, used = np.zeros(30000), 0.0
        for turn in range(400):
            asked = grow * z + rng.standard_normal(z.size)
            u = burn(asked, sigma, grow, smallest, ratio)
            z = asked - u
            used += np.where(u > 0, u, -ratio * u).mean() * (turn >= 100)
        best = least(grow, smallest, ratio)
        rows.append(
            {
                "growth": grow,
                "ratio": ratio,
                "smallest_burn": smallest,
                "least_fuel": best,
                "excess_rule": float(used / 300 / best - 1),
            }
        )
    rows[0]["law_over_least"] = (
        yearly_fuel(sigma, grow, 1, ratio) / rows[0]["least_fuel"]
    )
    return rows


def telescope(weeks: int, ships: int = 4000, turns: int = 184) -> dict:
    """Return the yearly fuels in m/s for an area that is kept for some weeks."""
    mu = 3.0404e-6  # mass of Earth and Moon over the whole mass

    def pull(d: float) -> float:
        return 1 - mu + d - (1 - mu) / (1 + d) ** 2 - mu / d**2

    d = brentq(pull, 0.005, 0.02)
    c = (1 - mu) / (1 + d) ** 3 + mu / d**3
    rate = np.sqrt((c - 2 + np.sqrt(9 * c * c - 8 * c)) / 2) * 2 * np.pi / 365.25
    grow, week = np.exp(21 * rate), np.exp(7 * rate)
    # cm/s a day for one square metre
    push = 4.56e-6 * 1.811 / 6200 * 100 * 86400
    kick = push * (1 - 1 / week) / rate  # of one week, seen from its beginning
    parts = kick * (163 - 105) / 12**0.5 * week ** -np.arange(3.0)
    area = np.linalg.norm(parts) if weeks == 1 else parts.sum()
    fix, burn_error = 2 / 3, 0.2 / 3
    # Independent errors of each turn, brought to the next burn, over the growth.
    sigma = grow * np.sqrt(fix**2 + burn_error**2 + area**2) / np.sqrt(grow**2 - 1)
    factor, band = best_cut(np.log(grow))
    shift = limit(3.0)["shift"] * sigma
    largest = push * (163 - 134) / rate

    def cut(a: np.ndarray) -> np.ndarray:
        return np.sign(a) * np.maximum(np.abs(a) - band * sigma, 0)

    rules = {
        "largest_area_assumed": lambda a: a - largest,
        "mean_area_burn_all": lambda a: a,
        "mean_area_with_cut": cut,
        "shift_and_cut": lambda a: cut(a - shift),
    }
    out = {
        "weeks_with_one_area": weeks,
        "e_fold_days": float(1 / rate),
        "sigma_M_cm_s": float(sigma),
        "shift_of_largest_area_in_sigma_M": float(largest / sigma),
    }
    year = 365.25 / 21 / 100
    for name, rule in rules.items():
        rng = np.random.default_rng(0)
        z, used = np.zeros(ships), 0.0
        for _ in range(turns):
            u = rule(z + fix * rng.standard_normal(ships))
            used += np.where(u > 0, u, -3 * u).mean()
            z = z - u + burn_error * rng.standard_normal(ships) * (u != 0)
            areas = rng.uniform(105, 163, (3, ships)) - 134
            for i in range(3):
                z = week * (z + kick * areas[i if weeks == 1 else 0])
        out[name] = float(used / turns * year)
    more = limit(3.0)["fuel_per_e_fold"] / limit(1.0)["fuel_per_e_fold"]
    out["law"] = float(factor * sigma * more * year)
    return out


def main() -> None:
    """Compute the three tables and store them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {
        "limit": [limit(r) for r in RATIOS],
        "finite": [finite(g, r) for g in GROWTHS for r in CHECKED],
        "one_side": [one_side(g, z) for g in GROWTHS for z in MARGINS],
        "together": [
            row
            for g in (1.3, 1.5, 2.189, 2.6, 4.0)
            for r in (1.0, 2.0, 3.0, 6.0)
            for row in together(g, r)
        ],
        "telescope": [telescope(1), telescope(3)],
    }
    for rows in result.values():
        for row in rows:
            print(json.dumps(row))
    if args.output:
        text = json.dumps(result, indent=1) + "\n"
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
