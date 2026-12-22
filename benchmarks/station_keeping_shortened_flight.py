r"""The shortened burn in the setting of an independent package, full equations.

The errors are those of the Gateway set of HaloKeeping.jl (see
``station_keeping_published_checks``): navigation 1.5 km and 0.8 cm/s, four
desaturations of 1 cm/s a turn (3.15 h before perilune, at it, 3.15 h after, and at the
burn), execution 1.5 %, 1 degree and 1.42 mm/s, all three sigma and for each axis. The
burn is computed from the true state and the ship is then moved by the navigation error.
Left out: errors of sunlight and of insertion, and the last desaturation is given at the
burn and not 3.15 h before it.

Three rules fly on the same noise, one burn at each apolune by the crossing targeter:
``zero`` burns all of it, ``shortened`` burns ``|M| - t sigma`` with the cut computed
beforehand from the prices of the errors, ``partial`` burns 0.8 of it. The package
reports 0.829 for the first kind, and 0.732 for its best tuned linear rule.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_shortened_flight.py \
        --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_one_line import best_cut
from station_keeping_published_checks import halokeeping, prices
from station_keeping_radio_year import (
    FLOWN,
    TURNS_PER_YEAR,
    apolune,
    orbit,
    radius,
    step,
    step_size,
    target,
    to,
)

RULES = ("zero", "shortened", "partial")
SHIPS = 60
SEEDS = (1, 2, 3, 4)
SMALLEST = 0.15  # cm/s


def forward(z: np.ndarray, time: float | np.ndarray) -> np.ndarray:
    """Carry all ships forward by the same time."""
    left = np.full(z.shape[1], time)
    while left.max() > 1e-13:
        h = np.minimum(step_size(radius(z)), left)
        z = step(z, h)
        left = left - h
    return z


def spread() -> float:
    """Return the standard deviation of the asked burn in cm/s, for burns to zero."""
    grow = abs(orbit()["grow"])
    known = halokeeping(prices())
    parts = [grow * 0.5 * known["position_price_cm_s_per_km"], grow * 0.8 / 3]
    parts += [grow * 0.142 / 3]
    parts += [p / 3 for p in known["push_prices_at_the_next_burn"]]
    return float(np.linalg.norm(parts))


def fly(job: tuple[int, float]) -> list[list[float]]:
    """Return the yearly fuels in m/s of all ships, one list for each rule."""
    seed, sigma = job
    o = orbit()
    cm_s, grow = o["cm_s"], abs(o["grow"])
    cut = best_cut(np.log(grow))[1] * sigma / np.sqrt(grow**2 - 1) / cm_s
    rng = np.random.default_rng(seed)
    start = apolune()
    whole = to(start, "apo", 1)[1][0]
    half = to(start, "peri", 1)[1][0]
    gap = 0.02 * whole
    rule = np.repeat(np.arange(3), SHIPS)
    z = np.repeat(start, 3 * SHIPS, 1)
    fuel = np.zeros(3 * SHIPS)

    def noise(size: float) -> np.ndarray:
        """Return the same normal vectors for the three rules."""
        return size * np.tile(rng.standard_normal((3, SHIPS)), (1, 3))

    def push() -> None:
        z[3:] += noise(1 / 3 / cm_s)

    for _ in range(FLOWN):
        burn = target(z, 6)[0]
        size = np.linalg.norm(burn, axis=0)
        short = np.maximum(size - cut, 0) / np.maximum(size, 1e-30)
        burn = burn * np.choose(
            rule, [np.ones_like(size), short, np.full_like(size, 0.8)]
        )
        size = np.linalg.norm(burn, axis=0)
        burn = np.where(size * cm_s > SMALLEST, burn, 0.0)
        size = np.linalg.norm(burn, axis=0)
        fuel += size
        z[3:] += burn * (1 + noise(0.005)[0])
        z[3:] += (size > 0) * noise(0.142 / 3 / cm_s) + size * noise(np.pi / 540)
        z[:3] += noise(0.5 / o["length"])
        z[3:] += noise(0.8 / 3 / cm_s)
        z = forward(z, half - gap)
        for wait in (gap, gap, 0.0):
            push()
            z = forward(z, wait) if wait else z
        z = to(z, "apo", 1)[0]
        push()
    yearly = fuel * o["speed"] * TURNS_PER_YEAR / FLOWN
    return [yearly[rule == i].tolist() for i in range(3)]


def main() -> None:
    """Fly all seeds and store mean, error and upper quantile of each rule."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sigma = spread()
    grow = abs(orbit()["grow"])
    year = TURNS_PER_YEAR / 100
    least = best_cut(np.log(grow))[0] / np.sqrt(grow**2 - 1)
    with ProcessPoolExecutor(args.workers) as pool:
        flown = list(pool.map(fly, [(seed, sigma) for seed in SEEDS]))
    result = {
        "ships": SHIPS * len(SEEDS),
        "turns": FLOWN,
        "law_to_zero_m_s_year": (2 / np.pi) ** 0.5 * sigma * year,
        "law_least_m_s_year": least * sigma * year,
        "rules": {},
    }
    for i, name in enumerate(RULES):
        y = np.concatenate([f[i] for f in flown])
        kept = y[np.isfinite(y)]
        result["rules"][name] = {
            "mean_m_s_year": float(kept.mean()),
            "standard_error": float(kept.std() / kept.size**0.5),
            "p99": float(np.quantile(kept, 0.99)),
            "lost": int(y.size - kept.size),
        }
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
