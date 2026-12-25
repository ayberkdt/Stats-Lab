r"""Prove that the L2 halo family has an orbit at every height of an interval.

``station_keeping_verified_family`` proves eight orbits. Here the height is a variable:
for every ``z`` between 0.002 and 0.196 length units (769 to 75342 km) the restricted
three-body problem has a periodic orbit that starts at right angles to the plane
``y = 0`` at the height ``z``. The interval is cut into tiles. On one tile with
``z = c + d s`` the start is a polynomial in ``s`` plus a small correction,

    x(s) + r_1 k_1,  vy(s) + r_2 k_2,  half period T(s) + r_3 k_3,   |s|, |k_i| <= 1.

A Taylor model with a proved remainder gives ``R = (y, vx, vz)`` after half a period as
a function of ``s`` and ``k``. If ``k - C(s) R(s, k)`` maps the cube into itself for
every ``s``, Brouwer's theorem gives a fixed point for every ``s``. If ``C(s)`` is also
invertible for every ``s``, then ``R = 0`` there, and by the mirror theorem the orbit
closes. The polynomials come from ordinary floating point and need no trust.

The result says that an orbit exists at each height. It does not say that there is only
one, nor anything about its fuel. The mass ratio is the double nearest to that of
``station_keeping_verified_orbit``.

Usage::

    PYTHONPATH=src python benchmarks/station_keeping_family_existence.py --output FILE

"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from uncertis.numerics.verified import taylor_model_variables, verified_flow_map

RATIO = 0.012150584269940356
LOW, HIGH = 0.002, 0.196
START = (0.014, (1.18070636683794496, -0.15698346626544584, 1.70696408372938604))
DEGREE, ORDER, TOLERANCE = 4, 12, 1e-10
WIDTHS = (5e-6, 1e-5, 2e-5)  # r_1, r_2, r_3
SMALLEST_TILE = 1.2e-4


def rate(_t: float, s: np.ndarray) -> np.ndarray:
    """Return the equations of motion and of the transition matrix in floats."""
    x, y, z, u, v, w = s[:6]
    near, far = x - 1.0 + RATIO, x + RATIO
    side = y * y + z * z
    a = (1.0 - RATIO) * (far * far + side) ** -1.5
    b = RATIO * (near * near + side) ** -1.5
    a5, b5 = a / (far * far + side), b / (near * near + side)
    p, q = np.array([far, y, z]), np.array([near, y, z])
    pull = 3.0 * (a5 * np.outer(p, p) + b5 * np.outer(q, q)) - (a + b) * np.eye(3)
    system = np.zeros((6, 6))
    system[:3, 3:] = np.eye(3)
    system[3:, :3] = pull + np.diag([1.0, 1.0, 0.0])
    system[3, 4], system[4, 3] = 2.0, -2.0
    force = [
        2.0 * v + x - a * far - b * near,
        -2.0 * u + y - (a + b) * y,
        -(a + b) * z,
    ]
    return np.r_[u, v, w, force, (system @ s[6:].reshape(6, 6)).ravel()]


def solve(guess: np.ndarray, height: float) -> np.ndarray:
    """Return ``(x, vy, half period)`` of the orbit at a height by Newton's method."""
    u = np.array(guess, float)
    for _ in range(12):
        start = np.r_[u[0], 0.0, height, 0.0, u[1], 0.0, np.eye(6).ravel()]
        end = solve_ivp(rate, (0.0, u[2]), start, "DOP853", rtol=1e-13, atol=1e-14).y[
            :, -1
        ]
        flow, speed = end[6:].reshape(6, 6), rate(0.0, end)[[1, 3, 5]]
        slope = np.c_[flow[np.ix_([1, 3, 5], [0, 4])], speed]
        step = np.linalg.solve(slope, end[[1, 3, 5]])
        u -= step
        if abs(step).max() < 1e-12:
            return u
    raise RuntimeError("Newton's method did not converge")


def family() -> np.ndarray:
    """Return rows ``(z, x, vy, half period)`` along the family in floats."""
    rows = {START[0]: solve(np.array(START[1]), START[0])}
    for sign in (-1, 1):
        z, step = START[0], 0.0015 * sign
        old = None
        while LOW - 0.0005 < z < HIGH + 0.003:
            ahead = z + step
            guess = rows[z]
            if old is not None:
                guess = guess + (guess - rows[old]) * (ahead - z) / (z - old)
            try:
                found = solve(guess, ahead)
            except (RuntimeError, np.linalg.LinAlgError):
                step /= 2.0
                if abs(step) < 1e-4:
                    raise
                continue
            rows[ahead] = found
            old, z = z, ahead
            step = sign * min(abs(step) * 1.15, 0.006)
    return np.array([[z, *rows[z]] for z in sorted(rows)])


def predictor(table: np.ndarray, c: float, d: float) -> list[np.ndarray]:
    """Return polynomials in ``s`` for the three starting values, lowest power first."""
    s = np.cos(np.pi * (np.arange(4) + 0.5) / 4)
    values = []
    for z in c + d * s:
        guess = np.array([np.interp(z, table[:, 0], table[:, i]) for i in (1, 2, 3)])
        values.append(solve(guess, z))
    values = np.array(values)
    return [np.polyfit(s, values[:, i], 3)[::-1] for i in range(3)]


def motion(_t: object, state: tuple) -> tuple:
    """Return the equations of motion in the time of half a period."""
    x, y, z, u, v, w, half = state
    far, near = x + RATIO, x - 1.0 + RATIO
    side = y * y + z * z
    a = (far * far + side) ** -1.5
    a = a - RATIO * a
    b = RATIO * (near * near + side) ** -1.5
    return (
        half * u,
        half * v,
        half * w,
        half * (2 * v + x - far * a - near * b),
        half * (y - 2 * u - y * a - y * b),
        -(half * z * (a + b)),
        0 * half,
    )


def prove(table: np.ndarray, low: float, high: float) -> dict:
    """Return whether an orbit is proved at every height from ``low`` to ``high``."""
    c, d = (low + high) / 2, (high - low) / 2 * (1 + 1e-6)
    guess = predictor(table, c, d)
    s, *k = taylor_model_variables([(-1, 1)] * 4, DEGREE)

    def poly(p: np.ndarray) -> object:
        out = float(p[-1]) + 0 * s
        for q in p[-2::-1]:
            out = out * s + float(q)
        return out

    x, vy, half = (poly(p) + r * q for p, r, q in zip(guess, WIDTHS, k, strict=True))
    end = verified_flow_map(
        motion,
        [x, 0.0, c + d * s, 0.0, vy, 0.0, half],
        1.0,
        degree=DEGREE,
        order=ORDER,
        tolerance=TOLERANCE,
    ).models
    miss = [end[1], end[3], end[5]]

    def value(point: list[float]) -> np.ndarray:
        return np.array([m.evaluate(point).midpoint for m in miss], float)

    def inverse(place: float) -> np.ndarray:
        h, columns = 0.25, []
        for j in range(3):
            e = [h * (i == j) for i in range(3)]
            up, down = value([place, *e]), value([place, *(-v for v in e)])
            columns.append((up - down) / (2 * h))
        return np.linalg.inv(np.array(columns).T)

    nodes = np.cos(np.pi * (np.arange(5) + 0.5) / 5)
    fit = np.polyfit(nodes, [inverse(q).ravel() for q in nodes], 4)[::-1]
    m = [[poly(fit[:, 3 * i + j]) for j in range(3)] for i in range(3)]
    size = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    ) * float(1 / abs(np.linalg.det(inverse(0.0))))
    size = size.tight_bound()
    worst = 0.0
    for i in range(3):
        image = k[i]
        for j in range(3):
            image = image - m[i][j] * miss[j]
        bound = image.tight_bound()
        worst = max(worst, abs(bound.lo), abs(bound.hi))
    regular = bool(size.lo > 0 or size.hi < 0)
    return {
        "low": low,
        "high": high,
        "proved": bool(regular and worst < 1),
        "largest_image": float(worst),
    }


def attempt(job: tuple) -> dict:
    """Return the outcome of one tile; a failure of the flow counts as not proved."""
    table, low, high = job
    try:
        return prove(table, low, high)
    except (ArithmeticError, RuntimeError, ValueError) as error:
        return {"low": low, "high": high, "proved": False, "error": str(error)[:80]}


def tiles() -> list[float]:
    """Return the first cuts: finer near both ends, where the family bends."""
    out = [LOW]
    while out[-1] < 0.0085:
        out.append(min(out[-1] * 1.35, 0.0085))
    out += [0.0085 + (0.17 - 0.0085) * i / 41 for i in range(1, 42)]
    return out + [0.17 + (HIGH - 0.17) * i / 26 for i in range(1, 27)]


def cover(workers: int) -> tuple[list[dict], list[dict]]:
    """Prove all tiles, halving those that fail; return the proved and the open."""
    table, cuts = family(), tiles()
    done, still_open = [], []
    with ProcessPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(attempt, (table, a, b))
            for a, b in zip(cuts, cuts[1:], strict=False)
        }
        while jobs:
            ready, jobs = wait(jobs, return_when=FIRST_COMPLETED)
            for r in (f.result() for f in ready):
                if r["proved"]:
                    done.append(r)
                elif r["high"] - r["low"] > SMALLEST_TILE:
                    middle = (r["low"] + r["high"]) / 2
                    for a, b in ((r["low"], middle), (middle, r["high"])):
                        jobs.add(pool.submit(attempt, (table, a, b)))
                else:
                    still_open.append(r)
                print(len(done), "proved", len(jobs), "left", r, flush=True)
    return sorted(done, key=lambda r: r["low"]), still_open


def main() -> None:
    """Prove the interval and print or store the tiles."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    clock = time.perf_counter()
    done, still_open = cover(args.workers)
    # Neighbours share their end as the same double, so no height is left out.
    joined = all(a["high"] == b["low"] for a, b in zip(done, done[1:], strict=False))
    ends = bool(done) and done[0]["low"] == LOW and done[-1]["high"] == HIGH
    result = {
        "proved_without_gaps": bool(joined and ends and not still_open),
        "height": [LOW, HIGH],
        "tiles": done,
        "open": still_open,
        "seconds": round(time.perf_counter() - clock, 1),
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(result["proved_without_gaps"], len(done), result["seconds"])


if __name__ == "__main__":
    main()
