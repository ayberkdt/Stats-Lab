r"""The rule with a dear side and a smallest burn against dynamic programming.

``burn`` of ``station_keeping_rule`` is flown on one growing coordinate and its mean
fuel divided by the least fuel over all rules, for five growths, four prices of the
dear side and five smallest burns. Units: the standard deviation ``s`` of the asked
burn after a full correction, so that ``sigma = s / sqrt(growth^2 - 1)``. The law of
``yearly_fuel`` stands beside it for burns of any size.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_rule_checks.py \
        --output benchmarks/results/station_keeping_rule_checks.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_rule import burn, yearly_fuel

GROWTHS = (1.3, 1.5, 2.189, 2.6, 4.0)
DEAR = (1.0, 2.0, 3.0, 6.0)
SMALLEST = (0.0, 0.5, 1.0, 2.0, 2.6)
STEP = 0.025  # of the grid, each smallest burn is a multiple of it
OUT = 1e6


def least(growth: float, smallest: float, dear: float, step: float = STEP) -> float:
    """Return the least mean fuel a chance by relative value iteration."""
    half = round((14 + 4 * smallest) / step)
    x = np.arange(-half, half + 1) * step
    reach = round(8 / step)
    noise = np.exp(-((np.arange(-reach, reach + 1) * step) ** 2) / 2)
    noise /= noise.sum()
    shift = round(smallest / step)
    near = np.abs(x) < 4
    outside = np.abs(growth * x) > x[-1]
    value = np.abs(x)
    change = value
    for _ in range(4000):
        # Beyond the grid the value goes on as a straight line.
        left = value[0] - (value[1] - value[0]) * np.arange(reach, 0, -1)
        right = value[-1] + (value[-1] - value[-2]) * np.arange(1, reach + 1)
        ahead = np.convolve(np.r_[left, value, right], noise, "valid")
        ahead = np.interp(growth * x, x, ahead)
        ahead[outside] = OUT  # a ship must not be left there
        down, up = np.full(x.size, OUT), np.full(x.size, OUT)
        low = np.minimum.accumulate(ahead - x)
        high = np.minimum.accumulate((ahead + dear * x)[::-1])[::-1]
        down[shift:] = low[: x.size - shift]
        up[: x.size - shift] = high[shift:]
        new = np.minimum(ahead, np.minimum(down + x, up - dear * x))
        change = (new - value)[near]
        value = new - new[half]
        if np.ptp(change) < 1e-7:
            break
    return float(0.5 * (change.max() + change.min()))


def compare(job: tuple[float, float, float]) -> dict:
    """Return the fuel of the rule over the least one."""
    growth, dear, smallest = job
    sigma = 1 / np.sqrt(growth**2 - 1)
    ships, turns, warm = 60000, 400, 100
    rng = np.random.default_rng(1)
    left, fuel = np.zeros(ships), 0.0
    for turn in range(turns):
        asked = growth * left + rng.standard_normal(ships)
        made = burn(asked, sigma, growth, smallest, dear)
        left = asked - made
        if turn >= warm:
            fuel += float(np.where(made > 0, made, -dear * made).mean())
    best = least(growth, smallest, dear)
    row = {"growth": growth, "dear": dear, "smallest_over_s": smallest}
    row |= {"least_fuel": best, "excess": fuel / (turns - warm) / best - 1}
    if not smallest:
        row["law_over_least"] = yearly_fuel(sigma, growth, 1, dear) / best
    return row


def main() -> None:
    """Compare all cases and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = [(g, r, m) for g in GROWTHS for r in DEAR for m in SMALLEST]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(compare, jobs))
        half_step = pool.submit(least, 4.0, 1.0, 3.0, STEP / 2).result()

    def worst(dear: float, smallest: float) -> float:
        return max(
            r["excess"]
            for r in rows
            if r["dear"] <= dear and r["smallest_over_s"] <= smallest
        )

    out = {
        "worst_excess": {
            f"dear up to {d}, smallest burn up to {m} s": worst(d, m)
            for d in (1.0, 3.0, 6.0)
            for m in (0.0, 0.5, 1.0, 2.0, 2.6)
        },
        "growth_4_dear_3_smallest_1_least_with_half_the_step": half_step,
        "rows": rows,
    }
    print(json.dumps(out, indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
