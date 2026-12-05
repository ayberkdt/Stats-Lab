"""Scan the hedged capital of ``hedged_capital_log_process`` for quasi-convexity in m.

For random data in [0, 1] (400 data sets, seed 1, grid of 401 candidate means) it
reports
the largest quasi-convexity defect ``max_k [v_k - max(min_{j<k} v_j, min_{l>k} v_l)]``
of
the final log capital, for ``combine="max"`` and ``combine="mixture"``, and counts the
non-interval rejection sets at the drawn level. The Lean theorem
``StatsLab.Betting.confidenceSet_ordConnected`` predicts defect 0 for ``"max"``; nothing
is proved for ``"mixture"``. Observational: exit code 0 always.
Run from the repository root:
``PYTHONPATH=src python formal/scripts/check_mixture_quasiconvexity.py``.
"""

from __future__ import annotations

import math
import random

from uncertis.measurement.design.sequential.betting import hedged_capital_log_process

GRID = 400


def defect(vals: list[float]) -> float:
    """Return the largest quasi-convexity defect of a sequence."""
    left = [vals[0]]
    for v in vals[1:]:
        left.append(min(left[-1], v))
    right = vals[:]
    for j in range(len(vals) - 2, -1, -1):
        right[j] = min(right[j + 1], vals[j])
    return max(
        (vals[k] - max(left[k - 1], right[k + 1]) for k in range(1, len(vals) - 1)),
        default=0.0,
    )


def main() -> None:
    """Run the scan and print the summary."""
    rng = random.Random(1)
    worst = {"max": 0.0, "mixture": 0.0}
    non_interval = {"max": 0, "mixture": 0}
    for trial in range(400):
        n = rng.choice([5, 10, 20, 40])
        kind = trial % 4
        if kind == 0:
            x = [rng.random() for _ in range(n)]
        elif kind == 1:
            x = [rng.choice([0.0, 1.0]) for _ in range(n)]
        elif kind == 2:
            x = [min(1.0, max(0.0, rng.gauss(0.3, 0.3))) for _ in range(n)]
        else:
            x = [rng.choice([0.02, 0.98, 0.5]) for _ in range(n)]
        alpha = rng.choice([0.05, 0.2, 0.5])
        theta = rng.choice([0.5, 0.2, 0.8])
        for combine in ("mixture", "max"):
            vals = [
                hedged_capital_log_process(
                    x, j / GRID, alpha, theta=theta, combine=combine
                )[-1]
                for j in range(GRID + 1)
            ]
            worst[combine] = max(worst[combine], defect(vals))
            keep = [v < math.log(1 / alpha) for v in vals]
            idx = [j for j, k in enumerate(keep) if k]
            if idx and not all(keep[idx[0] : idx[-1] + 1]):
                non_interval[combine] += 1
    for combine in ("max", "mixture"):
        print(
            f"{combine}: largest quasi-convexity defect of log K ="
            f" {worst[combine]:.3e},"
            f" non-interval rejection sets = {non_interval[combine]}"
        )


if __name__ == "__main__":
    main()
