r"""Forces with a memory, and the first correction of the one-line law.

One growing coordinate, growth rate one, a fix with error one every ``x`` e-folds.

* ``coloured``: a force with memory ``tau`` (e-folds) and size ``sd`` pushes the ship.
  The floor is ``K F(x) sqrt(h)`` with ``h`` the variance of the forecast of the best
  filter. Three filters: ``knows`` has the force in its state, ``white`` replaces it by
  white noise of the same power, ``ignores`` leaves it out. Each flies with the cut of
  its own covariance and with the cut from the observed changes of the asked burn.
* ``expansion``: ``F(x) = 1 + x / 4 + o(x)``; the slope is extrapolated to ``x = 0``.
* ``even_passes``: fuel times the root of the information without disturbances, for even
  passes every ``x`` e-folds, against continuous tracking; and the best distance.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_coloured_noise.py \
        --output benchmarks/results/station_keeping_coloured_noise.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from station_keeping_one_line import K, best_cut

SPACINGS = (0.1, 0.4, 0.8)
MEMORIES = (0.3, 2.0, 10.0)
SIZES = (0.1, 1.0, 5.0)
SHIPS = 6000
SMALL = (0.0025, 0.005, 0.01, 0.02)
EVEN = (0.04, 0.16, 0.32, 0.64, 0.8, 1.0, 1.28, 1.77, 2.5)


def filter_gain(a: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the settled gain and the covariance before a fix of the first state."""
    p = q + 1e-9 * np.eye(len(a))
    for _ in range(4000):
        m = a @ p @ a.T + q
        k = m[:, 0] / (m[0, 0] + 1)
        p = m - np.outer(k, m[0])
    return k, m


def fly(
    rng: np.random.Generator, x: float, force: tuple[float, float], rule: dict
) -> list[float]:
    """Return the fuel per e-fold with the claimed and with the observed cut."""
    grow = np.exp(x)
    _, cut = best_cut(x)
    keep, step = force
    turns, warm = int(120 / x), int(30 / x)
    a, k, weigh = rule["a"], rule["k"], rule["weigh"]
    out = []
    for observed in (False, True):
        s = np.zeros((SHIPS, len(a)))
        z = np.zeros(SHIPS)
        d = rng.standard_normal(SHIPS) * step / np.sqrt(1 - keep**2)
        jumps = np.full(SHIPS, rule["h"] * (grow**2 - 1))
        fuel = 0.0
        for turn in range(turns):
            z = grow * z + (grow - 1) * d
            d = keep * d + step * rng.standard_normal(SHIPS)
            s = s @ a.T
            miss = z + rng.standard_normal(SHIPS) - s[:, 0]
            s += np.outer(miss, k)
            jump = (k @ weigh) * miss
            jumps += x / 15 * (jump**2 - jumps)
            h = jumps / (grow**2 - 1) if observed else rule["h"]
            asked = s @ weigh
            burn = np.sign(asked) * np.maximum(np.abs(asked) - cut * np.sqrt(h), 0)
            z -= burn
            s[:, 0] -= burn
            if turn >= warm:
                fuel += float(np.abs(burn).mean())
        out.append(fuel / (turns - warm) / x)
    return out


def coloured(job: tuple[float, float, float]) -> dict:
    """Return the floor and the fuels of the three filters for one force."""
    x, tau, sd = job
    grow, keep = np.exp(x), np.exp(-x / tau)
    step = sd * np.sqrt(1 - keep**2)
    line = np.array([[grow]])
    power = ((grow - 1) * sd) ** 2 * (1 + keep) / (1 - keep)
    filters = {
        "knows": (
            np.array([[grow, grow - 1], [0, keep]]),
            np.diag([0, step**2]),
            np.array([1, (grow - 1) / (grow - keep)]),
        ),
        "white": (line, np.array([[power]]), np.ones(1)),
        "ignores": (line, np.zeros((1, 1)), np.ones(1)),
    }
    row = {"x": x, "memory": tau, "size": sd}
    rng = np.random.default_rng([int(100 * x), int(100 * tau), int(100 * sd)])
    for name, (a, q, weigh) in filters.items():
        k, m = filter_gain(a, q)
        h = (k @ weigh) ** 2 * (m[0, 0] + 1) / (grow**2 - 1)
        claimed = best_cut(x)[0] / x * np.sqrt(h)
        if name == "knows":
            row["floor"] = float(claimed)
        rule = {"a": a, "k": k, "weigh": weigh, "h": h}
        own, seen = fly(rng, x, (keep, step), rule)
        row[name] = {
            "claimed_floor": float(claimed),
            "own_cut_over_floor": own / row["floor"],
            "observed_cut_over_floor": seen / row["floor"],
        }
    return row


def expansion() -> dict:
    """Return ``(F - 1) / x`` for small ``x`` and its limit."""
    x = np.array(SMALL)
    slope = np.array([(best_cut(v)[0] / (K * v) - 1) / v for v in SMALL])
    # The next term is of the order of the root of x.
    base = np.stack([x**0, x**0.5, x], axis=1)
    return {
        "x": list(SMALL),
        "slope": slope.tolist(),
        "limit": float(np.linalg.lstsq(base, slope, rcond=None)[0][0]),
    }


def even_passes() -> dict:
    """Return fuel times the root of the information against continuous tracking."""

    def share(x: float) -> float:
        return best_cut(x)[0] / (K * x) * np.sqrt(-np.expm1(-2 * x) / (2 * x))

    best = minimize_scalar(share, bounds=(0.4, 1.4), method="bounded")
    return {
        "over_continuous": {str(x): float(share(x)) for x in EVEN},
        "best_distance": float(best.x),
        "best_fuel_root_information": float(2**0.5 * K * best.fun),
    }


def main() -> None:
    """Compute all parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(x, tau, sd) for x in SPACINGS for tau in MEMORIES for sd in SIZES]
    out = {"expansion": expansion(), "even_passes": even_passes()}
    print(json.dumps(out), flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        out["coloured"] = list(pool.map(coloured, jobs))
    for row in out["coloured"]:
        print(json.dumps(row))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
