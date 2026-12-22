r"""The rule against the best trigger, and the formula for large growths.

One growing coordinate in units of the forecast error ``sigma_M``: the asked burn
follows ``M' = growth (M - u) + sqrt(growth^2 - 1) Z``. The mean fuel of a given
rule comes from a linear system on a grid, without random numbers.

``trigger``: four rules, for burns of any size and with a smallest burn ``m`` in units
of the spread ``sqrt(growth^2 - 1)`` of the asked burn after a full correction.

* ``all``: burn everything as soon as the burn can be made, ``|M| >= m``;
* ``trigger``: burn everything if ``|M| >= b``, nothing below, with the best ``b >= m``;
* ``rule``: the rule of the study, ``burn`` of ``station_keeping_rule``;
* ``least``: the least fuel of all rules, by dynamic programming.

``growths``: the place ``1.307 - 0.824 sqrt(ln growth)``, zero if that is negative,
against the best place, up to a growth of 50.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_trigger.py \
        --output benchmarks/results/station_keeping_trigger.json

"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut, rate
from station_keeping_rule import OVERSHOOT, burn, reach
from station_keeping_rule_checks import least

GROWTHS = (1.2, 1.5, 2.189, 3.0, 5.0)
SMALLEST = (0.0, 0.5, 1.0, 2.0, 3.0)
LARGE = (1.01, 1.1, 1.5, 2.189, 3.0, 5.0, 8.0, 10.0, 12.4, 15.0, 20.0, 50.0)
POINTS = 1500


def mean_fuel(growth: float, rule: Callable, reach_out: float) -> float:
    """Return the mean fuel a chance of ``rule``, a function of ``|M|``."""
    s = np.sqrt(growth**2 - 1)
    end = growth * reach_out + 9 * s
    h = end / POINTS
    m = (np.arange(POINTS) + 0.5) * h
    made = rule(m)
    rest = growth * (m - made)[:, None]
    move = np.exp(-(((m - rest) / s) ** 2) / 2) + np.exp(-(((m + rest) / s) ** 2) / 2)
    move /= move.sum(1, keepdims=True)
    system = np.zeros((POINTS + 1, POINTS + 1))
    system[:-1, :-1] = np.eye(POINTS) - move
    system[:-1, -1] = 1
    system[-1, 0] = 1
    return float(np.linalg.solve(system, np.r_[made, 0])[-1])


def trigger(job: tuple[float, float]) -> dict:
    """Return the fuel of the four rules in units of ``sigma_M``."""
    growth, share = job
    s = float(np.sqrt(growth**2 - 1))
    m = share * s

    def whole(b: float) -> float:
        return mean_fuel(growth, lambda a: np.where(a >= b, a, 0), b)

    # A coarse search, then a fine one around the best trigger.
    grid = m + np.linspace(0, 3, 31)
    best = grid[int(np.argmin([whole(b) for b in grid]))]
    grid = np.linspace(max(m, best - 0.1), best + 0.1, 21)
    fuels = [whole(b) for b in grid]
    at = int(np.argmin(fuels))
    found = {
        "all": whole(m),
        "trigger": fuels[at],
        "rule": mean_fuel(growth, lambda a: burn(a, 1.0, growth, m), m + 1.3),
        "least": s * least(growth, share, 1.0),
    }
    return {
        "growth": growth,
        "smallest_over_spread": share,
        "best_trigger": float(grid[at]),
        "fuel": found,
        "trigger_against_all": found["trigger"] / found["all"] - 1,
        "rule_against_all": found["rule"] / found["all"] - 1,
        "rule_against_trigger": found["rule"] / found["trigger"] - 1,
        "rule_against_least": found["rule"] / found["least"] - 1,
    }


def large(growth: float) -> dict:
    """Return how good the formula is for one growth."""
    x = float(np.log(growth))
    formula = reach() - OVERSHOOT * x**0.5
    place = max(formula, 0.0)
    fuel, best = best_cut(x)
    # ``rate`` is fuel per e-fold with the cut in units of sqrt(2).
    unit = fuel / rate(x, best / 2**0.5)
    return {
        "growth": growth,
        "e_folds": x,
        "formula": float(formula),
        "place": float(place),
        "best_place": best,
        "excess_of_the_formula": unit * rate(x, max(place, 1e-6) / 2**0.5) / fuel - 1,
        "excess_of_burning_all": unit * rate(x, 1e-6) / fuel - 1,
    }


def main() -> None:
    """Compute both parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = {"growths": [large(g) for g in LARGE]}
    jobs = [(g, m) for g in GROWTHS for m in SMALLEST]
    with ProcessPoolExecutor(args.workers) as pool:
        out["trigger"] = list(pool.map(trigger, jobs))
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
