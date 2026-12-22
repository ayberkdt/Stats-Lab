r"""The cut of each turn when the growth changes from turn to turn.

One growing coordinate with the growth ``exp(x_k)`` and the noise variance ``s_k`` of
turn ``k``, repeated without end. The least fuel comes from dynamic programming.
Against it:

* ``formula``: burn down to ``t(x_k) sigma_k``, ``t(x) = 1.307 - 0.824 sqrt(x)``, with
  ``x_k`` the e-folds to the next chance and ``sigma_k`` the forecast error of the turn;
* ``exact_cut``: the same with the best cut for a constant growth ``x_k``;
* ``constant``: one cut for all turns, from the mean growth, and the best of five sizes;
* ``all``: burn everything.

The 55 turns are those of the 9:2 near-Moon orbit in the DE440 model with the Gateway
errors, computed by ``station_keeping_near_moon_ephemeris`` (its mean, least and largest
growth are 0.761, 0.511 and 1.005) and written down here, so that no ephemeris file is
needed. Two sets of random turns are far harsher than any orbit studied.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_changing_growth.py \
        --output benchmarks/results/station_keeping_changing_growth.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_rule import places

YEARS = 0.988173  # length of the 55 turns
E_FOLDS = (
    0.5591,
    0.6845,
    0.9019,
    0.8963,
    0.6249,
    0.6586,
    0.8872,
    0.8867,
    0.6591,
    0.6368,
    0.8799,
    0.9177,
    0.6526,
    0.6021,
    0.8343,
    0.9813,
    0.6780,
    0.5539,
    0.7634,
    1.0053,
    0.7755,
    0.5110,
    0.6899,
    0.9620,
    0.9041,
    0.5316,
    0.6289,
    0.8853,
    0.9685,
    0.6188,
    0.5896,
    0.8315,
    0.9614,
    0.7203,
    0.5822,
    0.8012,
    0.9308,
    0.7667,
    0.5941,
    0.7784,
    0.9390,
    0.7745,
    0.5937,
    0.7336,
    0.9617,
    0.8066,
    0.5648,
    0.6733,
    0.9489,
    0.9060,
    0.5488,
    0.6026,
    0.8729,
    0.9975,
    0.6161,
)
# Noise variance of a turn in the units of the next burn, (cm/s)^2.
NOISE = (
    3.2702,
    2.5915,
    4.1097,
    3.6219,
    3.2937,
    2.7472,
    3.6793,
    4.1296,
    2.8435,
    3.1444,
    3.2633,
    4.5693,
    2.6786,
    3.1062,
    3.2190,
    4.3238,
    3.2970,
    2.5327,
    3.3181,
    3.9328,
    4.1401,
    2.2067,
    3.2038,
    3.8163,
    4.1596,
    2.6797,
    2.7305,
    3.7745,
    3.9617,
    3.4141,
    2.4465,
    3.5815,
    4.0629,
    3.4083,
    2.7669,
    3.1588,
    4.3717,
    3.1178,
    3.1833,
    2.9355,
    4.3100,
    3.3076,
    2.9444,
    3.1012,
    3.8538,
    4.1053,
    2.3953,
    3.2486,
    3.5553,
    4.5043,
    2.4556,
    2.9180,
    3.5093,
    4.1685,
    3.4045,
)
KNOTS = 1501
TURNS = 55
ROUNDS = 3


def spreads(x: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Return ``sigma_M`` of each turn: all later noise carried back to its burn."""
    out, later = np.zeros(len(x)), 0.0
    for _ in range(40):
        for k in range(len(x) - 1, -1, -1):
            later = (later + noise[k]) / np.exp(2 * x[k])
            out[k] = later
    return np.sqrt(out)


def value(
    x: np.ndarray, noise: np.ndarray, top: float, cuts: np.ndarray | None = None
) -> float:
    """Return the mean fuel of one round of turns, least or for given cuts."""
    grid = np.linspace(0, top, KNOTS)
    nodes, weights = np.polynomial.hermite_e.hermegauss(61)
    weights = weights / weights.sum()
    cost = grid.copy()
    total = 0.0
    for _ in range(ROUNDS):
        total = 0.0
        for k in range(len(x) - 1, -1, -1):
            place = np.exp(x[k]) * grid[:, None] + np.sqrt(noise[k]) * nodes
            place = np.abs(place)
            ahead = np.interp(place, grid, cost) + np.maximum(place - top, 0)
            ahead = ahead @ weights
            cut = grid[np.argmin(ahead - grid)] if cuts is None else cuts[k]
            burnt = grid - cut + np.interp(cut, grid, ahead)
            cost = np.where(grid > cut, burnt, ahead)
            total += cost[0]
            cost = cost - cost[0]
    return float(total)


def compare(x: np.ndarray, noise: np.ndarray, top: float) -> dict:
    """Return the least fuel and that of the simple rules, a round of turns."""
    sigma = spreads(x, noise)
    fuel, exact = np.array([best_cut(v) for v in x]).T
    line = np.array([places(np.exp(v))[0] for v in x])
    one = best_cut(x.mean())[1] * np.sqrt((sigma**2).mean())
    flat = {f: value(x, noise, top, np.full(len(x), f * one)) for f in SIZES}
    return {
        "least": value(x, noise, top),
        "law": float(fuel @ sigma),
        "formula": value(x, noise, top, line * sigma),
        "exact_cut": value(x, noise, top, exact * sigma),
        "constant": flat[1.0],
        "constant_best_of_five": min(flat.values()),
        "all": value(x, noise, top, np.zeros(len(x))),
    }


SIZES = (0.7, 0.85, 1.0, 1.15, 1.3)


def main() -> None:
    """Compare the rules on three sets of turns and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assert len(E_FOLDS) == len(NOISE) == TURNS
    found = compare(np.array(E_FOLDS), np.array(NOISE), 12.0)
    out = {"near_moon_m_s_year": {k: v / 100 / YEARS for k, v in found.items()}}
    rng = np.random.default_rng(0)
    for low, high in ((0.1, 1.5), (0.3, 2.0)):
        x, noise = rng.uniform(low, high, TURNS), rng.uniform(0.2, 3, TURNS)
        found = compare(x, noise, 25.0)
        name = f"random_{low}_to_{high}_over_least"
        out[name] = {k: v / found["least"] for k, v in found.items()}
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
