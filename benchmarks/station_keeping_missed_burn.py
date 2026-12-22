r"""What missed burns cost, and whether the rule of the study must change.

One growing coordinate, units of the forecast error ``sigma_M`` right after a fix: the
asked burn follows ``a' = growth (a - u) + sqrt(growth^2 - 1) Z``.

* ``random``: every chance fails with probability ``p``, independent of all others and
  not known beforehand. The least mean fuel by dynamic programming, and the excess of
  the usual place ``t = 1.307 - 0.824 sqrt(ln growth)`` and of the same formula with
  ``ln(growth) (1 + p) / (1 - p)``. The factor is ``E N^2 / E N`` for the number ``N``
  of turns from one working chance to the next. The mean fuel is finite only for
  ``p growth < 1``.
* ``gap``: ``k`` chances in a row are left out once. The extra fuel against no gap, for
  the usual places, for the places with the growth up to the next chance before the gap,
  and the least. A burn after the gap is shortened as usual.
* ``published``: AAS 18-388, Table 6, skips one, two or three burns once a year and
  burns all of the asked burn otherwise. If a burn is a share ``c`` of the yearly fuel,
  the extra fuel is ``c (sqrt(1 + growth^2 + ... + growth^(2 k)) - k - 1)``.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_missed_burn.py \
        --output benchmarks/results/station_keeping_missed_burn.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
from station_keeping_rule import OVERSHOOT, reach

GROWTHS = (1.2, 1.5, 2.19, 3.0, 5.0)
CHANCES = (0.0, 0.02, 0.05, 0.1, 0.2)
GAPS = (1, 2, 3)
PUBLISHED = (1.84, 1.84, 1.92, 2.04)  # m/s a year with 0 to 3 burns skipped
BURNS = 56  # chances a year
GATEWAY = 2.19


def place(x: float) -> float:
    """Return the place of the burn for ``x`` e-folds to the next chance."""
    return max(reach() - OVERSHOOT * np.sqrt(x), 0.0)


class Line:
    """The coordinate on a grid, fine near zero and geometric outside."""

    def __init__(self, growth: float) -> None:
        """Build the grid and the chances to move from cell to cell in one turn."""
        half = np.r_[np.linspace(0, 8, 641), np.geomspace(8, 60 * growth, 260)[1:]]
        self.c = np.r_[-half[:0:-1], half]
        self.zero = len(half) - 1
        edges = (self.c[1:] + self.c[:-1]) / 2
        below = norm.cdf((edges - growth * self.c[:, None]) / np.sqrt(growth**2 - 1))
        n = len(self.c)
        self.move = np.diff(np.c_[np.zeros(n), below, np.ones(n)], axis=1)

    def least(self, after: np.ndarray, limit: float = 4.0) -> tuple:
        """Return the least of burn plus ``after`` and the place that reaches it."""
        c = self.c[self.zero :]
        # A place far outside is an artefact of the end of the grid.
        h = np.where(c <= limit, after[self.zero :] - c, np.inf)
        side = c + np.minimum.accumulate(h)
        return np.r_[side[:0:-1], side], float(c[np.argmin(h)])

    def burn(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """Return the burns down to ``t`` and the move of one turn after them."""
        a = np.abs(self.c)
        rest = np.sign(self.c) * np.minimum(a, t)
        j = np.clip(np.searchsorted(self.c, rest) - 1, 0, len(a) - 2)
        f = ((rest - self.c[j]) / (self.c[j + 1] - self.c[j]))[:, None]
        return np.maximum(a - t, 0), (1 - f) * self.move[j] + f * self.move[j + 1]

    def mean(self, t: float, p: float) -> tuple[float, np.ndarray]:
        """Return the mean fuel a turn with place ``t`` and the cost to go."""
        n = len(self.c)
        fuel, move = self.burn(t)
        a = np.zeros((n + 1, n + 1))
        a[:n, :n] = np.eye(n) - (1 - p) * move - p * self.move
        a[:n, n] = 1
        a[n, self.zero] = 1
        found = np.linalg.solve(a, np.r_[(1 - p) * fuel, 0])
        return float(found[-1]), found[:-1]


def least_mean(line: Line, p: float) -> tuple[float, float, np.ndarray]:
    """Return the least mean fuel a turn, its place and the cost to go."""
    v = np.abs(line.c)
    near = v < 8
    for _ in range(20000):
        w = line.move @ v
        w = (w + w[::-1]) / 2
        best, t = line.least(w)
        new = (1 - p) * best + p * w
        g = float(new[line.zero])
        new -= g
        done = np.abs(new - v)[near].max() < 1e-10
        v = new
        if done:
            break
    return g, t, v


def random_misses(growth: float) -> list[dict]:
    """Return the least fuel and the excess of both places for each ``p``."""
    line, x, out = Line(growth), np.log(growth), []
    for p in CHANCES:
        g, t, _ = least_mean(line, p)
        usual, wide = place(x), place(x * (1 + p) / (1 - p))
        out.append(
            {
                "growth": growth,
                "missed": p,
                "least": g,
                "price": g / (out[0]["least"] if out else g),
                "best_place": t,
                "usual_place": usual,
                "usual_excess": line.mean(usual, p)[0] / g - 1,
                "wide_place": wide,
                "wide_excess": line.mean(wide, p)[0] / g - 1,
            }
        )
        print(json.dumps(out[-1]), flush=True)
    return out


def gap(growth: float, k: int) -> dict:
    """Return the extra fuel of one gap of ``k`` chances in units of ``sigma_M``."""
    line, x = Line(growth), np.log(growth)
    usual = place(x)
    g, _, best = least_mean(line, 0.0)
    mean, after = line.mean(usual, 0.0)
    # The law of the asked burn at the last chance before the gap.
    _, move = line.burn(usual)
    n = len(line.c)
    law = np.linalg.lstsq(
        np.r_[move.T - np.eye(n), np.ones((1, n))], np.r_[np.zeros(n), 1], rcond=None
    )[0]

    def skip(v: np.ndarray) -> np.ndarray:
        for _ in range(k + 1):
            v = line.move @ v
        return v

    def with_place(t: float) -> float:
        a = np.abs(line.c)
        rest = np.sign(line.c) * np.minimum(a, t)
        total = np.maximum(a - t, 0) + np.interp(rest, line.c, skip(after))
        return float(law @ (total - after) - (k + 1) * mean)

    found, t = line.least(skip(best))
    return {
        "growth": growth,
        "skipped": k,
        "least_a_turn": g,
        "usual": with_place(usual),
        "place_before": place((k + 1) * x),
        "prepared": with_place(place((k + 1) * x)),
        "best_place_before": t,
        "least": float(law @ (found - best) - (k + 1) * g),
    }


def published() -> list[dict]:
    """Return the published extra fuel and that of the formula, m/s a year."""
    share = PUBLISHED[0] / BURNS
    out = []
    for k, fuel in enumerate(PUBLISHED):
        size = np.sqrt(np.sum(GATEWAY ** (2.0 * np.arange(k + 1))))
        out.append(
            {
                "skipped": k,
                "published_extra": fuel - PUBLISHED[0],
                "formula_extra": float(share * (size - k - 1)),
            }
        )
    return out


def main() -> None:
    """Compute all parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = {
        "random": [r for growth in GROWTHS for r in random_misses(growth)],
        "gap": [gap(growth, k) for growth in GROWTHS[:4] for k in GAPS],
        "published": published(),
    }
    print(json.dumps(out["gap"], indent=1), json.dumps(out["published"], indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
