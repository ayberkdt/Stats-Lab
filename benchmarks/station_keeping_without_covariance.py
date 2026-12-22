r"""The shortened burn if no covariance is at hand: learning, health and repair.

One growing coordinate. ``d_k = M_k - lambda (M_before + burn_before)`` is the change of
the asked burn, ``sigma_M = rms(d) / sqrt(lambda^2 - 1)``.

* ``learning``: one year of 56 burns at the growth 2.19, a running mean of ``d^2`` with
  a weight, a wrong first guess, and a doubling of the noise in mid-year. Fuel over
  that with the true ``sigma_M``.
* ``repair``: a slow force that the filter does not know. Correlation of successive
  ``d``, and the fuel over the floor of the best filter if a running mean of ``d``,
  divided by ``lambda - 1``, is added to the asked burn.

Usage::

    PYTHONPATH="src;benchmarks" \
        python benchmarks/station_keeping_without_covariance.py \
        --output benchmarks/results/station_keeping_without_covariance.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station_keeping_coloured_noise import filter_gain
from station_keeping_one_line import best_cut
from station_keeping_rule import places

GROWTH, BURNS = 2.189, 56
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.4)
# Memory in e-folds and size of the force in units of the error of a fix.
FORCES = ((2.0, 1.0), (10.0, 0.1), (10.0, 1.0), (10.0, 5.0), (40.0, 1.0), (40.0, 5.0))


def year(weight: float | None, guess: float, jump: float, ships: int = 40000) -> float:
    """Return the mean fuel of a year; no weight means that ``sigma_M`` is known."""
    rng = np.random.default_rng(4)
    cut = places(GROWTH)[0]
    spread = np.sqrt(GROWTH**2 - 1)
    asked = 0.5 * rng.standard_normal(ships)
    square = np.full(ships, guess**2)
    fuel = 0.0
    for k in range(BURNS):
        size = jump if k >= BURNS // 2 else 1.0
        change = spread * size * rng.standard_normal(ships)
        asked = GROWTH * asked + change
        if weight is None:
            sigma = size
        else:
            square += weight * (change**2 / spread**2 - square)
            sigma = np.sqrt(square)
        burn = np.sign(asked) * np.maximum(np.abs(asked) - cut * sigma, 0)
        asked -= burn
        fuel += float(np.abs(burn).mean())
    return fuel


def learning() -> list[dict]:
    """Return the price of learning for several weights and first guesses."""
    out = []
    for jump in (1.0, 2.0):
        known = year(None, 1.0, jump)
        for weight in (0.05, 0.1, 0.2):
            row = {"noise_grows_by": jump, "weight": weight}
            for guess in (0.5, 1.0, 2.0):
                row[f"first_guess_{guess}"] = year(weight, guess, jump) / known
            out.append(row)
    return out


def repair(job: tuple[float, float, float]) -> dict:
    """Return correlation and fuel over the floor for one unknown force."""
    x, tau, size = job
    grow, keep = np.exp(x), np.exp(-x / tau)
    step = size * np.sqrt(1 - keep**2)
    gain, m = filter_gain(
        np.array([[grow, grow - 1], [0, keep]]), np.diag([0, step**2])
    )
    weigh = np.array([1, (grow - 1) / (grow - keep)])
    fuel, cut = best_cut(x)
    floor = fuel / x * (gain @ weigh) * np.sqrt((m[0, 0] + 1) / (grow**2 - 1))
    blind, m = filter_gain(np.array([[grow]]), np.zeros((1, 1)))
    known = m[0, 0] / (m[0, 0] + 1)
    ships, turns, warm = 4000, int(160 / x), int(50 / x)
    row = {"x": x, "memory": tau, "size": size}
    for weight in WEIGHTS:
        rng = np.random.default_rng(9)
        z = np.zeros(ships)
        force = rng.standard_normal(ships) * size
        state, left, mean = np.zeros(ships), np.zeros(ships), np.zeros(ships)
        last, before = np.zeros(ships), np.zeros(ships)
        square = np.full(ships, known * (grow**2 - 1))
        total = product = power = 0.0
        for turn in range(turns):
            z = grow * z + (grow - 1) * force
            force = keep * force + step * rng.standard_normal(ships)
            state = grow * state
            state += blind[0] * (z + rng.standard_normal(ships) - state)
            change = state - grow * left
            mean += weight * (change - mean)
            asked = state + mean / (grow - 1)
            if turn:
                square += 0.07 * ((asked - grow * last) ** 2 - square)
            sigma = np.sqrt(square / (grow**2 - 1))
            burn = np.sign(asked) * np.maximum(np.abs(asked) - cut * sigma, 0)
            z -= burn
            state -= burn
            left, last = state, asked - burn
            if turn >= warm:
                total += float(np.abs(burn).mean())
                product += float((change * before).mean())
                power += float((change**2).mean())
            before = change
        row[f"fuel_over_floor_weight_{weight}"] = total / (turns - warm) / x / floor
        if not weight:
            row["correlation"] = product / power
    return row


def main() -> None:
    """Compute both parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    out = {"learning": learning()}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(x, *force) for x in (0.4, 0.78) for force in FORCES]
        out["repair"] = list(pool.map(repair, jobs))
    for row in out["learning"] + out["repair"]:
        print(json.dumps(row))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
