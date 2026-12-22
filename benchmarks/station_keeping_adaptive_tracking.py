r"""How much tracking on demand saves against passes at fixed times.

The deviation grows at unit rate. The estimate is ``z``, its variance ``P``; information
costs one unit of fuel for each unit of ``1 / P`` gained, so that the least sum of fuel
and information per e-fold, ``rho``, gives ``fuel * sqrt(information) = 2 (rho/3)^1.5``.
See ``station_keeping_joint_floor`` for the floor under every rule.

* ``adaptive``: dynamic programming over ``r = |z| / sqrt(P)`` and ``p = ln P``. In each
  time step ``h`` both grow, then any amount of information may be taken, one level of
  ``p`` after the other, then any burn is made. Tracking may thus depend on the asked
  burn. The value is computed for several ``h`` and carried to ``h = 0`` by a fit of
  ``c + a sqrt(h) + b h``.
* ``disturbed``: with white noise of power ``q`` on the deviation, the floor over all
  causal rules (a linear programme in floating point, not a certificate) against passes
  at even distances with the shortened burn.

Usage::

    PYTHONPATH="src;benchmarks" python benchmarks/station_keeping_adaptive_tracking.py \
        --output benchmarks/results/station_keeping_adaptive_tracking.json

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline, CubicSpline
from scipy.optimize import linprog, minimize
from station_keeping_one_line import K, best_cut

STEPS = (0.1, 0.05, 0.025, 0.0125, 0.00625)
LOW, HIGH = -2.6, 4.2  # range of ln P
FAR = 5.0  # largest r
POWERS = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0)


def kappa(rho: float) -> float:
    """Return ``fuel * sqrt(information)`` from the least sum at the price one."""
    return float(2 * (rho / 3) ** 1.5)


def look(r: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean over a level of information: ``matrix @ w + slope * v``.

    The variance falls by the factor ``exp(-d)``. ``w`` is even in ``r`` and goes on in
    a straight line of the given slope beyond the last node.
    """
    x, w = np.polynomial.hermite_e.hermegauss(31)
    w = w / w.sum()
    y = np.exp(d / 2) * np.abs(r[:, None] + np.sqrt(-np.expm1(-d)) * x)
    inside = np.minimum(y, r[-1])
    zero = np.zeros(len(r))
    flat = CubicSpline(r, np.eye(len(r)), bc_type=((1, zero), (1, zero)))
    tilt = CubicSpline(r, zero, bc_type=((1, 0.0), (1, 1.0)))
    matrix = np.einsum("ijk,j->ik", flat(inside), w)
    return matrix, (tilt(inside) + y - inside) @ w


def adaptive(h: float, start: tuple | None, fine: int = 1) -> tuple[float, tuple, dict]:
    """Return the least sum a unit of time, the values and the shape of the rule."""
    d = 2 * h  # one step of growth is one level of p
    p = np.arange(LOW, HIGH, d)
    r = np.linspace(0, FAR, fine * round(FAR / min(0.05, np.sqrt(d) / 2)) + 1)
    s = np.exp(p / 2)
    matrix, tail = look(r, d)
    price = np.r_[0, np.exp(-p[:-1]) - np.exp(-p[1:])]
    if start is None:
        w = s[:, None] * (r + 1.0)
    else:
        w = np.array([np.interp(r, start[1], row) for row in start[2]])
        w = np.array([np.interp(p, start[0], col) for col in w.T]).T
    mid = (p > -1.0) & (p < 2.0)
    near = r < 3.0
    rate = np.zeros(1)
    for _ in range(int(60 / h)):
        ahead = np.vstack([w[1:], w[-1:]])
        line = s[:, None] * r
        stop = np.minimum.accumulate(ahead - line, axis=1) + line
        stop[-1] = 1e9  # at the edge of the grid a look is forced
        new = stop.copy()
        for j in range(1, len(p)):
            new[j] = np.minimum(stop[j], matrix @ new[j - 1] + s[j] * tail + price[j])
        rate = (new - w)[mid][:, near] / h
        w = new - new[len(p) // 2, 0]
        if np.ptp(rate) < 2e-5:
            break
    ahead = np.vstack([w[1:], w[-1:]])
    cut = r[np.argmin(ahead - s[:, None] * r, axis=1)]
    tracked = new < stop - 1e-9
    shape = {}
    for size in (1.0, 1.5, 2.0, 3.0):
        j = int(np.argmin(np.abs(p - np.log(size))))
        on = np.flatnonzero(tracked[j])
        shape[str(size)] = {
            "burn_down_to_r": float(cut[j]),
            "track_from_r": float(r[on[0]]) if on.size else None,
        }
    return float(rate.mean()), (p, r, w), shape | {"spread": float(np.ptp(rate))}


class Floor:
    """Linear programme for the floor of fuel plus information with disturbances."""

    def __init__(self, n: int = 13, m: int = 13) -> None:
        """Set up tensor cubic splines on the box of ``s = ln P`` and ``r``."""
        self.n, self.m = n, m

        def knots(a: float, b: float, count: int, crowd: float) -> np.ndarray:
            inner = np.linspace(0, 1, count - 2) ** crowd * (b - a) + a
            return np.r_[[a] * 3, inner, [b] * 3]

        def points(t: np.ndarray) -> np.ndarray:
            u = np.unique(t)
            parts = [np.linspace(a, b, 8) for a, b in zip(u[:-1], u[1:], strict=True)]
            return np.unique(np.concatenate(parts))

        def basis(t: np.ndarray, count: int, x: np.ndarray) -> list[np.ndarray]:
            one = np.eye(count)
            return [
                np.array([BSpline(t, one[i], 3)(x, nu=v) for i in range(count)]).T
                for v in range(3)
            ]

        ts, tr = knots(-1.0, 3.2, n, 1.0), knots(0.0, FAR, m, 1.3)
        self.s, self.r = points(ts), points(tr)
        self.a, self.b = basis(ts, n, self.s), basis(tr, m, self.r)

    def low(self, q: float) -> float:
        """Return the floor for disturbances of power ``q``."""
        a, b = self.a, self.b
        ss, rr = np.repeat(self.s, self.r.size), np.tile(self.r, self.s.size)

        def pair(x: np.ndarray, y: np.ndarray) -> sp.csr_matrix:
            return sp.kron(x, y, format="csr")

        def column(m: sp.csr_matrix, v: float = 0.0) -> sp.csr_matrix:
            return sp.csr_matrix(np.full((m.shape[0], 1), v))

        vs, vr = pair(a[1], b[0]), pair(a[0], b[1])
        turn = sp.diags(rr) @ vr
        info = vs - 0.5 * (pair(a[0], b[2]) + turn)
        push = sp.diags(q * np.exp(-ss)) @ (vs - 0.5 * turn)
        s, r = self.s, self.r
        edge = np.exp(-s) + 0.5 * FAR * np.exp(s / 2)
        rules = [
            (-(2 * vs + push), 1.0, 0 * ss),
            (info, 0.0, np.exp(-ss)),
            (vr, 0.0, np.exp(ss / 2)),
            (-vr[rr > 0], 0.0, 0 * ss[rr > 0]),
            (pair(a[1], b[0][-1:]), 0.0, edge),
            (-pair(a[0][:1], b[2]), 0.0, 0 * r),
        ]
        fixed = [pair(a[0][:1], b[0][:1]), pair(np.eye(self.n), b[1][:1])]
        equal = sp.vstack([sp.hstack([x, column(x)]) for x in fixed])
        found = linprog(
            np.r_[np.zeros(self.n * self.m), -1.0],
            A_ub=sp.vstack(
                [sp.hstack([x, column(x, c)]) for x, c, _ in rules], format="csr"
            ),
            b_ub=np.concatenate([v for _, _, v in rules]),
            A_eq=equal,
            b_eq=np.zeros(equal.shape[0]),
            bounds=(None, None),
            method="highs-ipm",
        )
        return float(found.x[-1])


def even(q: float, table: tuple[np.ndarray, np.ndarray]) -> tuple[float, float]:
    """Return the least sum with even passes and their distance in e-folds."""

    def total(v: np.ndarray) -> float:
        x, p = np.exp(v)
        if not table[0][0] < x < table[0][-1]:
            return 99.0
        before = p * np.exp(2 * x) + q * np.expm1(2 * x) / 2
        fuel = np.interp(x, *table) * np.sqrt(p + q / 2)
        return fuel + (1 / p - 1 / before) / x

    runs = [
        minimize(total, [np.log(x), np.log(p)], method="Nelder-Mead")
        for x in (0.5, 1.0, 1.8)
        for p in (0.3, 1.0)
    ]
    best = min(runs, key=lambda run: run.fun)
    return float(best.fun), float(np.exp(best.x[0]))


def main() -> None:
    """Compute both parts and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=float, nargs="+", default=list(STEPS))
    args = parser.parse_args()
    rows, start = [], None
    for h in args.steps:
        rho, start, shape = adaptive(h, start)
        rows.append({"step": h, "rho": rho, "fuel_root_information": kappa(rho)})
        rows[-1]["rule_at_variance"] = shape
        print(json.dumps(rows[-1]), flush=True)
    h = args.steps[len(args.steps) // 2]
    twice = kappa(adaptive(h, None, 2)[0])
    print("step", h, "with twice the places", twice, flush=True)
    h = np.array([row["step"] for row in rows])[-3:]
    value = np.array([row["fuel_root_information"] for row in rows])[-3:]
    limit = np.linalg.solve(np.stack([h**0, h**0.5, h], 1), value)[0]
    out = {"adaptive": rows, "adaptive_carried_to_step_zero": float(limit)}
    out["middle_step_with_twice_the_places"] = twice
    print("carried to step zero", limit, flush=True)
    x = np.linspace(0.05, 3, 60)
    table = (x, np.array([best_cut(v)[0] / v for v in x]))
    floor = Floor()
    out["disturbed"] = []
    for q in POWERS:
        low = floor.low(q)
        high, gap = even(q, table)
        fuel = K * np.sqrt(q / 2)
        row = {"q": q, "floor": low, "even_passes": high, "distance": gap}
        row |= {"excess": high / low - 1, "fuel_with_perfect_tracking": float(fuel)}
        out["disturbed"].append(row)
        print(json.dumps(row), flush=True)
    if args.output:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
