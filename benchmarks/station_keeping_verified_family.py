r"""Bound the fuel of eight halo orbits of one family from the equations of motion on.

The chain is that of ``station_keeping_verified_orbit``; only the orbit changes. The
heights run from the orbit proved there to orbits that pass close to the Moon. Three
settings differ. They decide whether a proof closes, never whether it is right:

* A step between two fixes is divided until the remainder of its Taylor series is small.
  Near the Moon one series of order 36 does not cover an hour well enough.
* The box of the orbit has the half width 1e-34 instead of 1e-45.
* The enclosure of the covariance starts with the relative half width 1e-14.

The starting values below are floating point solutions of the family. Newton's method
refines them and the interval Newton operator proves the orbit, so they need no trust.
The floor uses 48 knots with 8 points each and the ceiling 36 with 6, the better grid of
each kind for the first orbit; every grid gives a proof on its own.

Usage (python-flint is needed here only)::

    uv run --with python-flint --with numpy --with scipy env PYTHONPATH=src;benchmarks \
        python benchmarks/station_keeping_verified_family.py --output FILE

"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import station_keeping_verified_orbit as one
from flint import arb, arb_mat
from scipy.integrate import solve_ivp

SETTLED, RADIUS, GAP = 1e-38, "1e-34", "1e-14"
# Height of the far crossing, starting values of (x, vy, half period) and the number of
# fixes in a revolution, whose spacing is as close as possible to that of the first.
ORBITS = (
    (one.HEIGHT, one.GUESS, one.FIXES),
    ("0.03", ("1.1799915531751395", "-0.16086366369534216", "1.7040744742865404"), 354),
    ("0.06", ("1.1769544936396656", "-0.1737283187620877", "1.6927713560240767"), 352),
    ("0.09", ("1.1711306426107893", "-0.1901372175554679", "1.6727712852568284"), 348),
    ("0.12", ("1.1618306013650688", "-0.2063378561291922", "1.6409782003480746"), 341),
    ("0.15", ("1.1481032101072934", "-0.21943899968170663", "1.58914801788338"), 330),
    ("0.18", ("1.127036822922971", "-0.22552693176356084", "1.4891844823454932"), 310),
    ("0.195", ("1.1086862014412", "-0.22081786123794972", "1.377373046907452"), 286),
)
Whole = one.Step


def unit() -> arb_mat:
    """Return the identity."""
    return arb_mat(6, 6, [int(i == j) for i in range(6) for j in range(6)])


def fine_enough(step: Whole, h: arb) -> bool:
    """Return whether the last terms of the series are far below the orbit's box."""
    power = h.upper() ** one.ORDER
    state = max(float((abs(c).upper() * power).upper()) for c in step.state[-1])
    last = step.flow[-1]
    flow = max(
        float((abs(last[i, j]).upper() * power).upper())
        for i in range(6)
        for j in range(6)
    )
    return state < 1e-42 and flow < 1e-38


class DividedStep:
    """Solution over one step in equal parts, with the interface of ``Step``."""

    most = 1

    def __init__(self, x: list[arb], h: arb, ratio: arb) -> None:
        """Enclose the solution from ``x`` over ``h`` with as few parts as possible."""
        for count in (1, 2, 4, 8, 16, 32, 64):
            self.sub = h / count
            self.parts, self.before = [], []
            y, flow = x, unit()
            try:
                for _ in range(count):
                    s = Whole(y, self.sub, ratio)
                    if not fine_enough(s, self.sub):
                        break
                    self.parts.append(s)
                    self.before.append(flow)
                    y, flow = s.at(self.sub), s.matrix(self.sub) * flow
            except RuntimeError:
                continue
            if len(self.parts) == count:
                DividedStep.most = max(DividedStep.most, count)
                return
        raise RuntimeError("no enclosure of the step")

    def pieces(self, t: arb) -> list[tuple[int, arb]]:
        """Return the parts that ``t`` can fall into, each with its local time."""
        out = []
        for j in range(len(self.parts)):
            low, high = t.lower() - self.sub * j, t.upper() - self.sub * j
            if high < 0 or low > self.sub:
                continue
            a = low.max(arb(0)).lower().max(arb(0))
            b = high.min(self.sub).upper().max(arb(0))
            out.append((j, one.ball(a, b)))
        if not out:
            raise RuntimeError("a time outside the step")
        return out

    def at(self, t: arb) -> list[arb]:
        """Return the state at ``t``, which may be a ball within the step."""
        found = [self.parts[j].at(s) for j, s in self.pieces(t)]
        out = found[0]
        for m in found[1:]:
            out = [a.union(b) for a, b in zip(out, m, strict=True)]
        return out

    def matrix(self, t: arb) -> arb_mat:
        """Return the transition matrix from the start of the step to ``t``."""
        found = [self.parts[j].matrix(s) * self.before[j] for j, s in self.pieces(t)]
        out = found[0]
        for m in found[1:]:
            out = arb_mat(
                [[out[i, k].union(m[i, k]) for k in range(6)] for i in range(6)]
            )
        return out


def scalar_problem(orbit: tuple) -> dict:
    """Run steps 1 to 6 for one orbit and return strings that contain the balls."""
    one.HEIGHT, one.GUESS, one.FIXES = orbit
    one.SETTLED, one.RADIUS, one.GAP = SETTLED, RADIUS, GAP
    one.Step, DividedStep.most = DividedStep, 1
    law = one.chain(one.FIXES)
    out = {"height": orbit[0], "fixes": orbit[2], "proof": law["proof"]}
    out |= {k: one.digits(law[k]) for k in ("period", "grow", "turn")}
    out["covariance_gap"] = law["covariance_gap"]
    out["most_parts_of_a_step"] = DividedStep.most
    out["widest_jump"] = max(float(v.rad() / v.mid()) for v in law["jumps"])
    out["widest_effect"] = max(float((b - a) / a) for a, b in law["effects"])
    out["jumps"] = [one.digits(v) for v in law["jumps"]]
    out["effects"] = [[one.digits(a), one.digits(b)] for a, b in law["effects"]]
    return out


def perilune(height: str, proof: dict, days: float) -> tuple[float, float]:
    """Return the least distance from the Moon's centre in km and its day.

    This describes the orbit to a reader; it is ordinary floating point, not a proof.
    """
    ratio, scale = float(one.RATIO), float(one.LENGTH)
    x, vy = (float(arb(proof[k]).mid()) for k in ("x", "vy"))

    def rate(_t: float, s: np.ndarray) -> list[float]:
        a, b = s[0] + ratio, s[0] - 1.0 + ratio
        side = s[1] ** 2 + s[2] ** 2
        p, q = (1.0 - ratio) * (a * a + side) ** -1.5, ratio * (b * b + side) ** -1.5
        return [
            s[3],
            s[4],
            s[5],
            2.0 * s[4] + s[0] - p * a - q * b,
            -2.0 * s[3] + s[1] - (p + q) * s[1],
            -(p + q) * s[2],
        ]

    times = np.linspace(0.0, days / float(one.DAY), 4001)
    start = [x, 0.0, float(height), 0.0, vy, 0.0]
    path = solve_ivp(
        rate, (0.0, times[-1]), start, "DOP853", times, rtol=1e-12, atol=1e-13
    ).y
    size = np.sqrt((path[0] - 1.0 + ratio) ** 2 + path[1] ** 2 + path[2] ** 2)
    k = int(size.argmin())
    return float(size[k] * scale), days * k / 4000


def fuel(kept: dict, workers: int) -> dict:
    """Return the record of one orbit with its floor and ceiling."""
    law = {
        "period": arb(kept["period"]),
        "grow": arb(kept["grow"]),
        "jumps": [arb(v) for v in kept["jumps"]],
        "effects": [(arb(a), arb(b)) for a, b in kept["effects"]],
    }
    row = {k: v for k, v in kept.items() if k not in ("jumps", "effects")}
    days = law["period"] * arb(one.DAY)
    row["period_days"] = float(days)
    row["hours_between_fixes"] = float(24 * days / kept["fixes"])
    row["height_km"] = float(arb(kept["height"]) * arb(one.LENGTH))
    row["perilune_km"], row["perilune_day"] = perilune(
        kept["height"], kept["proof"], row["period_days"]
    )
    row |= one.bounds(law, 48, 8, workers, (False,))
    row |= one.bounds(law, 36, 6, workers, (True,))
    del row["knots"], row["fine"]
    return row


def main() -> None:
    """Run the chain for all orbits and print or store the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=6, help="processes of step 7")
    args = parser.parse_args()
    clock = time.perf_counter()
    rows = []
    # The orbits need about 200 MB each.
    with ProcessPoolExecutor(min(4, args.workers)) as pool:
        laws = list(pool.map(scalar_problem, ORBITS))
    for kept in laws:
        rows.append(fuel(kept, args.workers))
        print(
            rows[-1]["height"],
            rows[-1]["floor_m_s_year"],
            rows[-1]["ceiling_m_s_year"],
            round(time.perf_counter() - clock),
            flush=True,
        )
    result = {
        "floor_knots_and_points": [48, 8],
        "ceiling_knots_and_points": [36, 6],
        "half_width_of_the_orbit_box": RADIUS,
        "orbits": rows,
        "seconds": round(time.perf_counter() - clock, 1),
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
