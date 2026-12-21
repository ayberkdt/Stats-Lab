"""Compare collision-avoidance policies at equal residual risk.

Usage (from the repository root; NumPy and SciPy required, a few minutes)::

    PYTHONPATH=src python benchmarks/avoidance_policies.py [--output PATH]

One thousand synthetic close approaches differ in the size and growth of their
prediction error. A new prediction arrives every eight hours from 72 to 8 hours
before closest approach. Four policies face the same close approaches:

``fixed_24h``
    one decision at 24 hours;
``best_single``
    one decision at the update of least ``D^2 / t``;
``always_restore``
    at every update, restore the full required distance;
``adaptive``
    the thresholds of :func:`uncertis.engineering.aerospace.avoidance_policy`.

For each policy and close approach the number of standard deviations is tuned
until the collision probability left is the same fraction of the probability
without a manoeuvre. The cost is the expected velocity change alone, for a
displacement of ``3 t`` per unit velocity change. The whole comparison is
repeated with an execution error of five percent of each displacement.

Cost and risk are computed by integrating backwards over the distribution of
the predictions, without random paths. The bootstrap interval is that of the mean
ratio; the quantiles show the spread over the close approaches. A mean of ratios
is not the ratio of the means, so the mean ratios of two pairs of policies do
not divide to that of the third; the geometric means do. The risks agree
to the ``largest_risk_mismatch`` stored with the result. The adaptive thresholds
are computed without the execution error.

The error levels are drawn from ranges chosen by hand and are not fitted to
conjunction messages. Missing are the delay between decision and manoeuvre, a
smallest impulse, the cost of an interrupted mission and the second axis of
the encounter plane.

References:
    [EQ-AERO-AVOID-001], [EQ-AERO-AVOID-002], [EQ-AERO-AVOID-003].

"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from uncertis.engineering.aerospace import PredictionError, avoidance_policy

TIMES = np.arange(72.0, 7.0, -8.0)
BODY = 10.0
RESIDUAL = 0.01
SCENARIOS = 1000
REACH = 9.0
CELLS = 500
POLICIES = ("fixed_24h", "best_single", "always_restore", "adaptive")


def scenario(index: int) -> PredictionError:
    """Return the prediction error of one close approach, in metres and hours."""
    rng = np.random.default_rng([20261221, index])
    fixed = 30.0 * 10.0 ** rng.uniform(0.0, 1.0)
    drift = 2.0 * 20.0 ** rng.uniform(0.0, 1.0)
    forced = 100.0 * 50.0 ** rng.uniform(0.0, 1.0)
    exponent = int(rng.integers(3, 5))
    return PredictionError(fixed, drift, forced**2 / 72.0**exponent, exponent)


def thresholds(
    policy: str, error: PredictionError, stds: np.ndarray, sigmas: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the lower and upper threshold of a policy at every update."""
    zero = np.zeros(TIMES.size)
    if policy == "always_restore":
        return zero, sigmas * stds
    if policy == "adaptive":
        plan = avoidance_policy(TIMES.tolist(), error, sigmas, grid=100)
        return np.array(plan.lower), np.array(plan.upper)
    chosen = (
        int(np.flatnonzero(TIMES == 24.0)[0])
        if policy == "fixed_24h"
        else int(np.argmin(stds**2 / TIMES))
    )
    upper = zero.copy()
    upper[chosen] = sigmas * stds[chosen]
    return zero, upper


class Chain:
    """Distribution of the predictions of one close approach."""

    def __init__(self, stds: np.ndarray) -> None:
        """Tabulate the change of the predicted miss between updates."""
        self.stds = stds
        unit = np.linspace(0.0, REACH, CELLS + 1)
        self.grids = [std * unit for std in stds]
        self.steps = np.sqrt(stds[:-1] ** 2 - stds[1:] ** 2)
        self.kernels = [
            self.kernel(self.grids[j], self.steps[j], j + 1)
            for j in range(stds.size - 1)
        ]

    def kernel(self, start: np.ndarray, spread: np.ndarray, j: int) -> np.ndarray:
        """Return weights that average an even function on grid ``j``."""
        grid = self.grids[j]
        scale = np.broadcast_to(np.asarray(spread, dtype=float), start.shape)
        z = grid[None, :] / scale[:, None]
        x = (start / scale)[:, None]
        density = np.exp(-0.5 * (z - x) ** 2) + np.exp(-0.5 * (z + x) ** 2)
        weights = density * (grid[1] / math.sqrt(2.0 * math.pi)) / scale[:, None]
        weights[:, 0] *= 0.5
        return weights

    def evaluate(
        self, low: np.ndarray, high: np.ndarray, execution: float
    ) -> tuple[float, float]:
        """Return the expected cost and the fraction of the risk that is left."""
        last = self.stds.size - 1
        cost = risk = np.zeros(CELLS + 1)
        for j in range(last, -1, -1):
            grid = self.grids[j]
            act = (grid >= low[j]) & (grid < high[j])
            move = high[j] - grid[act]
            # The execution error becomes known with the next prediction.
            table = np.linspace(0.0, high[j], 17)
            start = np.full(table.size, high[j])
            if j == last:
                spread = np.hypot(self.stds[j], execution * table)
                stay_cost, stay_risk = np.zeros(grid.size), collision(grid, spread[0])
                moved_cost, moved_risk = np.zeros(17), collision(start, spread)
            else:
                spread = np.hypot(self.steps[j], execution * table)
                weights = self.kernel(start, spread, j + 1)
                stay_cost, stay_risk = self.kernels[j] @ cost, self.kernels[j] @ risk
                moved_cost, moved_risk = weights @ cost, weights @ risk
            cost, risk = stay_cost, stay_risk
            cost[act] = np.interp(move, table, moved_cost) + move / (3.0 * TIMES[j])
            risk[act] = np.interp(move, table, moved_risk)
        step = self.grids[0][1]
        return (
            2.0 * step * float(cost.sum() - 0.5 * cost[0]),
            step * float(risk.sum() - 0.5 * risk[0]) / BODY,
        )


def collision(miss: np.ndarray, spread: np.ndarray | float) -> np.ndarray:
    """Return the collision probability for a predicted miss."""
    return ndtr((BODY - miss) / spread) - ndtr((-BODY - miss) / spread)


def compare(index: int) -> list[list[list[float]]]:
    """Return cost, tuned level and risk per execution error and policy."""
    error = scenario(index)
    stds = np.array([error.std(t) for t in TIMES])
    chain = Chain(stds)
    result = []
    for execution in (0.0, 0.05):
        row = []
        for policy in POLICIES:

            def excess(
                sigmas: float, policy: str = policy, execution: float = execution
            ) -> float:
                low, high = thresholds(policy, error, stds, sigmas)
                return math.log(chain.evaluate(low, high, execution)[1] / RESIDUAL)

            level = brentq(excess, 1.0, 5.0, xtol=1e-3)
            low, high = thresholds(policy, error, stds, level)
            cost, left = chain.evaluate(low, high, execution)
            row.append([cost, level, left])
        result.append(row)
    return result


def interval(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    """Return the mean and its 95 percent bootstrap interval."""
    draws = rng.integers(0, values.size, (4000, values.size))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975))
    return [round(float(v), 4) for v in (values.mean(), low, high)]


def main() -> None:
    """Run the comparison and print or store the summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    options = parser.parse_args()
    workers = max(1, min(6, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers) as pool:
        table = np.array(
            list(pool.map(compare, range(options.scenarios), chunksize=10))
        )
    rng = np.random.default_rng(1)
    summary: dict[str, object] = {
        "scenarios": options.scenarios,
        "residual_risk_fraction": RESIDUAL,
        "largest_risk_mismatch": float(np.abs(table[..., 2] / RESIDUAL - 1).max()),
    }
    for e, name in enumerate(("no_execution_error", "execution_error_5_percent")):
        cost = table[:, e, :, 0]
        block: dict[str, object] = {}
        for base in ("fixed_24h", "best_single"):
            reference = cost[:, POLICIES.index(base)]
            for p, policy in enumerate(POLICIES):
                if policy == base or (base, policy) == ("best_single", "fixed_24h"):
                    continue
                ratio = cost[:, p] / reference
                quantiles = np.quantile(ratio, (0.05, 0.5, 0.95))
                block[f"{policy} / {base}"] = {
                    "mean_ratio_and_95_percent_interval": interval(ratio, rng),
                    "geometric_mean_ratio_and_95_percent_interval": [
                        round(math.exp(v), 4) for v in interval(np.log(ratio), rng)
                    ],
                    "quantiles_5_50_95": [round(float(q), 4) for q in quantiles],
                    "share_of_scenarios_costlier": float((ratio > 1.0).mean()),
                }
        block["median_sigmas"] = {
            policy: round(float(np.median(table[:, e, p, 1])), 3)
            for p, policy in enumerate(POLICIES)
        }
        summary[name] = block
    adaptive, single = POLICIES.index("adaptive"), POLICIES.index("best_single")
    ratios = table[:, :, adaptive, 0] / table[:, :, single, 0]
    summary["paired_change_by_execution_error: adaptive / best_single"] = interval(
        ratios[:, 1] - ratios[:, 0], rng
    )
    text = json.dumps(summary, indent=2)
    print(text)
    if options.output is not None:
        options.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
