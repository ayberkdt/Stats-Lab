r"""Least fuel when no burn smaller than ``m`` may be made, and two rules near it.

Model: the asked burn follows ``M' = lambda (M - u) + s w`` with a standard normal
``w`` and the growth ``lambda`` a turn; ``u`` is what the burn does to the growing
coordinate. All burns are in units of ``s``. Two cases:

``straight``
    ``u = 0`` or ``|u| >= m`` at the fuel ``|u|``.
``turned``
    The burn may point away from the best direction, so that any ``u`` up to ``m`` is
    possible at the fuel ``m``. The rest of the burn is at right angles to the growing
    direction and can steer something else, such as the phase.

For both cases the least mean fuel a turn is found by value iteration on a grid. The
rules, with the cut ``t`` of the shortened burn and the asked burn ``a = |M|``:

``skip``
    Published studies: burn ``a`` if ``a >= m``, else nothing.
``straight rule``
    Burn ``max(a - t, m)`` if ``a >= t + 0.6 m``, else nothing.
``turned rule``
    If ``a >= t + m / 2``: for ``a <= m`` a burn of size ``m`` turned so that it takes
    away ``a``, else a burn of ``max(a - t, m)``.

The shares 0.6 and 1/2 were read off the computed optimum, not derived. Rules that
order nothing or at least a smallest amount are known from inventory theory (minimum
order quantity).

Left out: errors of the burn, other directions of the state, and changes of ``s``.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_smallest_burn.py \
        --output benchmarks/results/station_keeping_smallest_burn.json

"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut

GROWTHS = (1.3, 1.5, 2.189, 3.0, 5.0, 8.0)
SMALLEST = (0.25, 0.5, 1.0, 1.5, 2.0, 2.6)
POINTS = 1201
FAR = 1e6


def spread(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Return the mean of ``value`` after the noise, extended by straight lines."""
    k = len(weight) // 2
    left = value[0] + (value[1] - value[0]) * np.arange(-k, 0)
    right = value[-1] + (value[-1] - value[-2]) * np.arange(1, k + 1)
    return np.convolve(np.r_[left, value, right], weight, "valid")


def least(grow: float, m: float, turned: bool, tol: float = 1e-7) -> tuple:
    """Return the least mean fuel a turn and the largest asked burn left alone."""
    reach = 12 + 4 * m
    x = np.linspace(-reach, reach, POINTS)
    h = x[1] - x[0]
    k = int(8 / h)
    weight = np.exp(-((np.arange(-k, k + 1) * h) ** 2) / 2)
    weight /= weight.sum()
    steps = int(round(m / h))
    middle = np.abs(x) < 4
    value = np.abs(x)
    for _ in range(4000):
        # Cost to go when the turn ends at x, before the growth.
        ahead = np.interp(grow * x, x, spread(value, weight))
        ahead = np.where(np.abs(grow * x) > reach, FAR, ahead)
        down = np.full(POINTS, FAR)
        up = np.full(POINTS, FAR)
        low = np.minimum.accumulate(ahead - x)
        high = np.minimum.accumulate((ahead + x)[::-1])[::-1]
        down[steps:] = low[: POINTS - steps]
        up[: POINTS - steps] = high[steps:]
        burn = np.minimum(down + x, up - x)
        if turned:
            wide = np.pad(ahead, steps, constant_values=FAR)
            view = np.lib.stride_tricks.sliding_window_view(wide, 2 * steps + 1)
            burn = np.minimum(burn, view.min(1) + m)
        new = np.minimum(ahead, burn)
        change = (new - value)[middle]
        value = new - new[POINTS // 2]
        if np.ptp(change) < tol:
            break
    else:
        raise RuntimeError("the value iteration did not settle")
    mean = (change.max() + change.min()) / 2
    return float(mean), float(np.abs(x[ahead <= burn]).max())


def fuel(grow: float, rule: Callable, ships: int = 40000, turns: int = 400) -> float:
    """Return the mean fuel a turn of a rule that gives effect and fuel of a burn."""
    rng = np.random.default_rng(1)
    rest = np.zeros(ships)
    total = 0.0
    for turn in range(turns):
        asked = grow * rest + rng.standard_normal(ships)
        effect, paid = rule(np.abs(asked))
        rest = asked - effect * np.sign(asked)
        total += paid.mean() if turn >= 100 else 0.0
    return float(total / (turns - 100))


def row(job: tuple[float, float]) -> dict:
    """Return the least fuels and those of the rules for one growth and one ``m``."""
    grow, m = job
    factor, band = best_cut(np.log(grow))
    scale = np.sqrt(grow**2 - 1)
    t = band / scale

    def skip(a: np.ndarray) -> tuple:
        u = np.where(a >= m, a, 0)
        return u, u

    def straight(a: np.ndarray) -> tuple:
        u = np.where(a >= t + 0.6 * m, np.maximum(a - t, m), 0)
        return u, u

    def turned(a: np.ndarray) -> tuple:
        go = a >= t + m / 2
        u = np.where(a <= m, a, np.maximum(a - t, m)) * go
        return u, np.maximum(u, m) * go

    best, wait = least(grow, m, False)
    best_turned, wait_turned = least(grow, m, True)
    return {
        "growth": grow,
        "smallest": m,
        "cut": float(t),
        "least_without_limit": float(factor / scale),
        "burn_all_without_limit": float((2 / np.pi) ** 0.5),
        "least_straight": best,
        "waits_below_straight": wait,
        "least_turned": best_turned,
        "waits_below_turned": wait_turned,
        "skip": fuel(grow, skip),
        "straight_rule": fuel(grow, straight),
        "turned_rule": fuel(grow, turned),
    }


def main() -> None:
    """Compute the table and store it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(grow, m) for grow in GROWTHS for m in SMALLEST]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for found in pool.map(row, jobs):
            rows.append(found)
            print(json.dumps(found), flush=True)
    if args.output:
        text = json.dumps({"rows": rows}, indent=1) + "\n"
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
