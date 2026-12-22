r"""What missed burns cost, and whether the rule of the study must change.

One growing coordinate, units of the forecast error ``sigma_M`` right after a fix: the
asked burn follows ``a' = growth (a - u) + sqrt(growth^2 - 1) Z``.

* ``random``: every chance fails with probability ``p``, independent of all others and
  not known beforehand. The least mean fuel by dynamic programming, and the excess of
  the usual place ``t = 1.307 - 0.824 sqrt(ln growth)`` and of the same formula with
  ``ln(growth) (1 + p) / (1 - p)``. The factor is ``E N^2 / E N`` for the number ``N``
  of turns from one working chance to the next. The mean fuel is finite only for
  ``p growth < 1``; other cases are stored as ``null``.
* ``gap``: ``k`` chances in a row are left out once. The extra fuel against no gap, for
  the usual places, for the places with the growth up to the next chance before the gap,
  and the least. A burn after the gap is shortened as usual.
* ``published``: AAS 18-388, Table 6, skips one, two or three burns once a year and
  burns all of the asked burn otherwise. If a burn is a share ``c`` of the yearly fuel,
  the extra fuel is ``c (sqrt(1 + growth^2 + ... + growth^(2 k)) - k - 1)``.
* ``flight``: the near-Moon orbit in the full three-body equations with the errors of
  ``station_keeping_shortened_flight``, one gap in each 14 turns, 240 ships for 56
  turns. Extra fuel of a gap against ships without gaps on the same noise, and the
  number of ``gap`` in cm/s.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_missed_burn.py \
        --output benchmarks/results/station_keeping_missed_burn.json

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import norm
from station_keeping_radio_year import FLOWN, apolune, orbit, target, to
from station_keeping_rule import OVERSHOOT, reach
from station_keeping_shortened_flight import SEEDS, SHIPS, forward, spread

GROWTHS = (1.2, 1.5, 2.19, 3.0, 5.0)
CHANCES = (0.0, 0.02, 0.05, 0.1, 0.2)
GAPS = (1, 2, 3)
PUBLISHED = (1.84, 1.84, 1.92, 2.04)  # m/s a year with 0 to 3 burns skipped
BURNS = 56  # chances a year
GATEWAY = 2.19
EVERY = 14  # turns from one gap to the next in the flight
# Chances left out and whether the burn before is prepared.
KINDS = ((0, False), *((k, ready) for k in GAPS for ready in (False, True)))


def place(x: float) -> float:
    """Return the place of the burn for ``x`` e-folds to the next chance."""
    return max(reach() - OVERSHOOT * np.sqrt(x), 0.0)


class Line:
    """The coordinate on a grid, fine near zero and geometric outside.

    Beyond the grid the cost to go is a straight line. Its slope is one if the next
    chance works, and ``(1 - p) / (1 - p growth)`` if each fails with probability ``p``.
    """

    def __init__(self, growth: float) -> None:
        """Build the grid and the chances to move from cell to cell in one turn."""
        half = np.r_[np.linspace(0, 8, 641), np.geomspace(8, 60 * growth, 260)[1:]]
        self.c = np.r_[-half[:0:-1], half]
        self.zero = len(half) - 1
        edges = (self.c[1:] + self.c[:-1]) / 2
        s = np.sqrt(growth**2 - 1)
        below = norm.cdf((edges - growth * self.c[:, None]) / s)
        n = len(self.c)
        self.growth = growth
        # The mean distance beyond either end after one turn.
        far = (growth * np.abs(self.c)[:, None] * [1, -1] - half[-1]) / s
        self.beyond = s * (norm.pdf(far) + far * norm.cdf(far)).sum(1)
        self.move = np.diff(np.c_[np.zeros(n), below, np.ones(n)], axis=1)

    def turn(self, v: np.ndarray, slope: float = 1.0) -> np.ndarray:
        """Return the mean of ``v`` after one turn, ``slope`` is that at the ends."""
        return self.move @ v + slope * self.beyond

    def slope(self, p: float) -> float:
        """Return the slope of the cost to go far out."""
        return (1 - p) / (1 - p * self.growth)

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
        # The rest after a burn is small, so only failed chances lead beyond the grid.
        known = (1 - p) * fuel + p * self.slope(p) * self.beyond
        found = np.linalg.solve(a, np.r_[known, 0])
        return float(found[-1]), found[:-1]


def least_mean(line: Line, p: float) -> tuple[float, float, np.ndarray]:
    """Return the least mean fuel a turn, its place and the cost to go."""
    v = np.abs(line.c)
    near = v < 8
    for _ in range(20000):
        w = line.turn(v, line.slope(p))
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
        if p * growth >= 1:
            keys = ("least", "price", "best_place", "usual_excess", "wide_excess")
            out.append({"growth": growth, "missed": p} | dict.fromkeys(keys))
            continue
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
        for j in range(k + 1):
            v = line.turn(v, growth**j)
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


def fly(job: tuple[int, float]) -> list[list[float]]:
    """Return the fuel in cm/s of all ships, one list for each of ``KINDS``."""
    seed, sigma = job
    o = orbit()
    cm_s, x = o["cm_s"], np.log(abs(o["grow"]))
    rng = np.random.default_rng(seed)
    start = apolune()
    whole = to(start, "apo", 1)[1][0]
    half = to(start, "peri", 1)[1][0]
    wait = 0.02 * whole
    n = len(KINDS)
    skipped = np.repeat([k for k, _ in KINDS], SHIPS)
    ready = np.repeat([r for _, r in KINDS], SHIPS)
    usual = place(x)
    before = np.array([place((k + 1) * x) for k in skipped])
    z = np.repeat(start, n * SHIPS, 1)
    fuel = np.zeros(n * SHIPS)

    def noise(size: float) -> np.ndarray:
        """Return the same normal vectors for all kinds."""
        return size * np.tile(rng.standard_normal((3, SHIPS)), (1, n))

    for turn in range(FLOWN):
        # The chance before the gap is number 6 of each 14.
        now = turn % EVERY - 6
        t = np.where((now == 0) & ready, before, usual) * sigma / cm_s
        burn = target(z, 6)[0]
        size = np.linalg.norm(burn, axis=0)
        kept = np.maximum(size - t, 0) * ~((now > 0) & (now <= skipped))
        burn = burn * kept / np.maximum(size, 1e-30)
        fuel += kept
        z[3:] += burn * (1 + noise(0.005)[0])
        z[3:] += (kept > 0) * noise(0.142 / 3 / cm_s) + kept * noise(np.pi / 540)
        z[:3] += noise(0.5 / o["length"])
        z[3:] += noise(0.8 / 3 / cm_s)
        z = forward(z, half - wait)
        for h in (wait, wait, 0.0):
            z[3:] += noise(1 / 3 / cm_s)
            z = forward(z, h) if h else z
        z = to(z, "apo", 1)[0]
        z[3:] += noise(1 / 3 / cm_s)
    fuel[~np.isfinite(z).all(0)] = np.nan
    return (fuel * cm_s).reshape(n, SHIPS).tolist()


def flight(workers: int) -> list[dict]:
    """Return the extra fuel of a gap in flight beside that of the line."""
    grow = abs(orbit()["grow"])
    sigma = spread() / np.sqrt(grow**2 - 1)
    with ProcessPoolExecutor(workers) as pool:
        flown = list(pool.map(fly, [(seed, sigma) for seed in SEEDS]))
    fuel = np.concatenate([np.array(f) for f in flown], axis=1)
    gaps = FLOWN // EVERY
    out = []
    for (k, ready), row in zip(KINDS, fuel, strict=True):
        extra = (row - fuel[0]) / gaps
        good = np.isfinite(extra)
        found = {
            "skipped": k,
            "prepared": ready,
            "fuel_cm_s": float(row[good].mean()),
            "extra_a_gap_cm_s": float(extra[good].mean()),
            "standard_error": float(extra[good].std() / good.sum() ** 0.5),
            "lost": int((~good).sum()),
        }
        if k:
            line = gap(grow, k)["prepared" if ready else "usual"]
            found["line_cm_s"] = float(line * sigma)
        out.append(found)
        print(json.dumps(found), flush=True)
    return out


def main() -> None:
    """Compute all parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = {
        "random": [r for growth in GROWTHS for r in random_misses(growth)],
        "gap": [gap(growth, k) for growth in GROWTHS[:4] for k in GAPS],
        "published": published(),
        "flight": flight(args.workers),
    }
    print(json.dumps(out["gap"], indent=1), json.dumps(out["published"], indent=1))
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
