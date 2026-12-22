r"""A joint floor of fuel and tracking: ``fuel * sqrt(information) >= kappa``.

The deviation grows at unit rate, ``dx = x dt + du``, and is seen through observations
of information rate ``i`` (the reciprocal variance gained per unit of time). The
estimate ``z`` and its variance ``P`` then follow ``dz = z dt + du + P sqrt(i) dW``
and ``dP = (2 P - i P^2) dt``. Let ``r = z / sqrt(P)`` and ``s = ln P``, and let ``V``
be even in ``r`` with

* ``V_s >= rho / 2``,
* ``V_s - (V_rr + r V_r) / 2 <= exp(-s)``,
* ``|V_r| <= exp(s / 2)``.

By Ito's rule ``E[fuel] + E[integral of i] >= rho T - E V(end) + V(start)`` for every
causal rule of tracking and control. So for loops in which the mean of ``V`` stays
bounded from above, mean fuel rate plus mean information rate is at least ``rho``.
Scaling ``x`` then gives ``fuel * sqrt(information) >= kappa = 2 (rho / 3)^(3/2)``.

A certificate is a function ``V`` with the three inequalities. On the box
``s0 <= s <= s1``, ``0 <= r <= R`` it is a tensor cubic spline found by linear
programming; outside the box it is extended explicitly:

* ``r > R``: ``V = V(R, s) + exp(s / 2) (r - R)``;
* ``s < s0``: ``V = rho (s - s0) / 2 + f0(z)``, with ``f0`` the values at ``s = s0``;
* ``s > s1``: the heat extension of the values ``f1(z)`` at ``s = s1`` plus
  ``exp(-s1) - exp(-s)``.

The heat extension needs ``V_rr + r V_r >= rho`` at ``s = s1``. This passes to all
``s > s1``: there ``2 V_s`` is a mean of ``z f1' + exp(s1) f1''`` over a normal law plus
``2 exp(-s)``, and the kink of ``f1`` at ``R`` only adds to it. The part below ``s0``
needs ``f0`` convex and ``rho <= 2 exp(-s0)``.

Inside the box the inequalities are tested on the Bernstein coefficients of each cubic
piece (with tangent lines below the exponentials), so they hold between grid points.
The linear programme works in floating point. Its solution is then taken as a set of
exact rational numbers and every inequality is **tested again in rational arithmetic**,
with rational lower bounds of the exponentials (``exact``). The bound ``rho`` reported
as exact is thus free of rounding; the argument in this text has not been reviewed. Only the
``kappa`` inside ``exact`` counts, and only if ``holds`` is true.

Usage::

    python benchmarks/station_keeping_joint_floor.py --output FILE

"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from math import comb, factorial
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.optimize import linprog

# Numbers of spline functions in s and in r.
SIZES = ((9, 10), (11, 12), (14, 14), (17, 16), (22, 22))
# Crowding of the knots in r towards zero.
CROWD = 1.3
NODES = (np.arange(4) + 0.5) / 4
# Values at the four nodes of a piece to its Bernstein coefficients.
BERNSTEIN = np.linalg.inv(
    np.array(
        [[comb(3, j) * x**j * (1 - x) ** (3 - j) for j in range(4)] for x in NODES]
    )
)


def knots(a: float, b: float, count: int, crowd: float) -> np.ndarray:
    """Return the knots of ``count`` cubic splines on ``[a, b]``."""
    inner = np.linspace(0, 1, count - 2) ** crowd * (b - a) + a
    return np.r_[[a] * 3, inner, [b] * 3]


def basis(t: np.ndarray, count: int, x: np.ndarray) -> list[np.ndarray]:
    """Return values, slopes and curvatures of all splines at ``x``."""
    unit = np.eye(count)
    return [
        np.array([BSpline(t, unit[i], 3)(x, nu=d) for i in range(count)]).T
        for d in range(3)
    ]


def pieces(t: np.ndarray, parts: int) -> tuple:
    """Cut each knot interval into ``parts``.

    Returns the four nodes of every part, the middle of the part at each node and the
    matrix from node values to Bernstein coefficients.
    """
    ends = np.unique(t)
    spans = list(zip(ends[:-1], ends[1:], strict=True))
    left = np.concatenate([np.linspace(a, b, parts + 1)[:-1] for a, b in spans])
    width = np.concatenate([np.full(parts, (b - a) / parts) for a, b in spans])
    nodes = (left[:, None] + width[:, None] * NODES).ravel()
    middles = np.repeat(left + width / 2, 4)
    return nodes, middles, sp.kron(sp.eye(left.size), BERNSTEIN, format="csr")


def rows(
    ks: np.ndarray,
    kr: np.ndarray,
    ns: int,
    nr: int,
    s0: float,
    radius: float,
    parts: int,
) -> list[tuple]:
    """Return the inequalities as ``(matrix, factor of rho, right side)``.

    Each row reads ``matrix @ coefficients + factor * rho <= right side``.
    """
    xs, ms, ws = pieces(ks, parts)
    xr, _, wr = pieces(kr, parts)
    in_s = [sp.csr_matrix(m) for m in basis(ks, ns, xs)]
    in_r = basis(kr, nr, xr)
    one = np.ones(xr.size)

    def tangent(a: float) -> np.ndarray:
        """Return the tangent of ``exp(a s)`` at the middle of each part."""
        return np.exp(a * ms) * (1 + a * (xs - ms))

    def tensor(a: sp.spmatrix, m: np.ndarray) -> sp.spmatrix:
        return sp.kron(ws @ a, sp.csr_matrix(wr @ m), format="csr")

    def side(a: float) -> np.ndarray:
        return np.outer(ws @ tangent(a), one).ravel()

    at_s0 = basis(ks, ns, np.array([s0]))[0]
    at_s1 = basis(ks, ns, np.array([ks[-1]]))[0]
    at_radius = basis(kr, nr, np.array([radius]))[0]
    return [
        # V_s >= rho / 2
        (-tensor(in_s[1], in_r[0]), 0.5, 0 * side(0.5)),
        # V_s - (V_rr + r V_r) / 2 <= exp(-s)
        (
            tensor(in_s[1], in_r[0])
            - 0.5 * tensor(in_s[0], in_r[2] + xr[:, None] * in_r[1]),
            0,
            side(-1.0),
        ),
        # 0 <= V_r <= exp(s / 2)
        (tensor(in_s[0], in_r[1]), 0, side(0.5)),
        (-tensor(in_s[0], in_r[1]), 0, 0 * side(0.5)),
        # V_s(R, s) <= exp(-s) + R exp(s / 2) / 2, for the extension beyond R
        (
            sp.kron(ws @ in_s[1], at_radius, format="csr"),
            0,
            ws @ (tangent(-1.0) + 0.5 * radius * tangent(0.5)),
        ),
        # V is convex in r at s = s0, for the extension below s0
        (-sp.kron(at_s0, wr @ in_r[2], format="csr"), 0, 0 * one),
        # V_rr + r V_r >= rho at s = s1, for the extension above s1
        (
            -sp.kron(at_s1, wr @ (in_r[2] + xr[:, None] * in_r[1]), format="csr"),
            1.0,
            0 * one,
        ),
    ]


def exp_low(x: Fraction) -> Fraction:
    """Return a rational lower bound of ``exp(x)``, close to it for ``|x| <= 4``."""
    if x < 0:
        # The Lagrange remainder bounds exp(-x) from above.
        y, n = -x, 30
        head = sum(y**k / factorial(k) for k in range(n))
        return 1 / (head + y**n / factorial(n) * Fraction(3) ** int(y + 1))
    return sum(x**k / factorial(k) for k in range(30))


def cubic_pieces(t: list[Fraction], coef: list, parts: int) -> list[tuple]:
    """Return ``(a, b, four Bernstein coefficients)`` of a clamped cubic spline.

    ``coef`` holds numbers or rows of numbers. Blossoming in rational arithmetic: the
    coefficient ``j`` on ``[a, b]`` is the blossom at ``3 - j`` times ``a`` and ``j``
    times ``b``.
    """
    out = []
    for i in range(3, len(t) - 4):
        for part in range(parts):
            a = t[i] + (t[i + 1] - t[i]) * Fraction(part, parts)
            b = t[i] + (t[i + 1] - t[i]) * Fraction(part + 1, parts)
            values = []
            for j in range(4):
                points = [a] * (3 - j) + [b] * j
                d = [coef[i - 3 + k] for k in range(4)]
                for level, u in enumerate(points, start=1):
                    for k in range(3, level - 1, -1):
                        low = t[i - 3 + k]
                        w = (u - low) / (t[i + 1 + k - level] - low)
                        d[k] = d[k - 1] * (1 - w) + d[k] * w
                values.append(d[3])
            out.append((a, b, values))
    return out


def raised(c: list, degree: int) -> list:
    """Raise Bernstein coefficients to the given degree."""
    c = list(c)
    while len(c) - 1 < degree:
        n = len(c)
        c = [
            (c[k - 1] * Fraction(k, n) if k else 0 * c[0])
            + (c[k] * Fraction(n - k, n) if k < n else 0 * c[0])
            for k in range(n + 1)
        ]
    return c


def exact(
    coef: np.ndarray, ks: np.ndarray, kr: np.ndarray, rho: Fraction, parts: int
) -> dict:
    """Test all inequalities for ``rho`` in rational arithmetic.

    Returns the least slack of each. The coefficients are first changed so that
    ``V_r(s, 0) = 0`` holds exactly.
    """
    q = np.array([[Fraction(float(v)) for v in row] for row in coef], dtype=object)
    q[:, 1] = q[:, 0]
    ts, tr = [Fraction(float(v)) for v in ks], [Fraction(float(v)) for v in kr]
    radius, half = tr[-1], Fraction(1, 2)
    low = {n: None for n in ("information", "price", "slope", "outer_edge")}

    def note(name: str, value: Fraction) -> None:
        if low.get(name) is None or value < low[name]:
            low[name] = value

    def in_r(values: np.ndarray) -> list[tuple]:
        """Return cubic coefficients in r of the function, slope and generator."""
        found = []
        for a, b, c in cubic_pieces(tr, list(values), parts):
            h = b - a
            first = [3 * (c[k + 1] - c[k]) / h for k in range(3)]
            second = [2 * (first[k + 1] - first[k]) / h for k in range(2)]
            up = raised(first, 3)
            # r times the slope: product of Bernstein forms of degrees 1 and 2.
            ends = (a, b)
            times = [0 * a] * 4
            for m in range(2):
                for k in range(3):
                    times[m + k] += (
                        ends[m] * first[k] * Fraction(comb(2, k), comb(3, m + k))
                    )
            generator = [x + y for x, y in zip(raised(second, 3), times, strict=True)]
            found.append((c, up, generator, raised(second, 3)))
        return found

    for a, b, c in cubic_pieces(ts, list(q), parts):
        h, mid = b - a, (a + b) / 2
        slope_s = raised([3 * (c[k + 1] - c[k]) / h for k in range(3)], 3)
        for j in range(4):
            u = a + h * Fraction(j, 3) - mid
            down = exp_low(-mid) * (1 - u)
            up = exp_low(mid / 2) * (1 + u / 2)
            values = in_r(c[j])
            rates = in_r(slope_s[j])
            for (_, first, generator, _), (rate, _, _, _) in zip(
                values, rates, strict=True
            ):
                for k in range(4):
                    note("information", 2 * rate[k] - rho)
                    note("price", down - rate[k] + half * generator[k])
                    note("slope", min(up - first[k], up + first[k]))
            note("outer_edge", down + half * radius * up - rates[-1][0][3])
    for _, _, _, second in in_r(q[0]):
        note("convex_at_s0", min(second))
    for _, _, generator, _ in in_r(q[-1]):
        note("top", min(generator) - rho)
    note("below_s0", 2 * exp_low(-ts[0]) - rho)
    return {
        "rho": str(rho),
        "least_slacks": {k: float(v) for k, v in low.items()},
        "holds": all(v >= 0 for v in low.values()),
    }


def certify(
    ns: int,
    nr: int,
    s0: float = -1.0,
    s1: float = 3.0,
    radius: float = 5.0,
    margin: float = 1e-6,
    parts: int = 2,
) -> dict:
    """Find ``V`` by linear programming and test it on a finer cut of the pieces."""
    ks, kr = knots(s0, s1, ns, 1.0), knots(0, radius, nr, CROWD)
    size = ns * nr
    system = rows(ks, kr, ns, nr, s0, radius, parts)

    def column(matrix: sp.spmatrix, value: float) -> sp.spmatrix:
        return sp.csr_matrix(np.full((matrix.shape[0], 1), value))

    a_ub = sp.vstack([sp.hstack([a, column(a, c)]) for a, c, _ in system], format="csr")
    b_ub = np.concatenate([v - margin * (i != 3) for i, (_, _, v) in enumerate(system)])
    # V(0, s0) = 0 and V_r(s, 0) = 0.
    at_s0 = basis(ks, ns, np.array([s0]))[0]
    at_zero = basis(kr, nr, np.array([0.0]))
    fixed = [
        sp.kron(at_s0, at_zero[0], format="csr"),
        sp.kron(np.eye(ns), at_zero[1], format="csr"),
    ]
    a_eq = sp.vstack([sp.hstack([a, column(a, 0.0)]) for a in fixed])
    found = linprog(
        np.r_[np.zeros(size), -1.0],
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=np.zeros(a_eq.shape[0]),
        bounds=(None, None),
        method="highs-ipm",
        options={"time_limit": 400},
    )
    if found.x is None:
        raise RuntimeError(found.message)
    coef = found.x[:-1].reshape(ns, nr)
    rho = float(found.x[-1])
    # A round number just below, tested without rounding.
    tested = Fraction(int(rho * 10**5) - 1, 10**5)
    checked = exact(coef, ks, kr, tested, parts)
    return {
        "splines": [ns, nr],
        "box": {"s0": s0, "s1": s1, "R": radius},
        "rho": rho,
        "kappa": float(2 * (rho / 3) ** 1.5),
        "exact": checked | {"kappa": float(2 * (float(tested) / 3) ** 1.5)},
    }


def main() -> None:
    """Certify with each size and store the numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(certify, *zip(*SIZES, strict=True)))
    result = {"arithmetic": "test of the solution: rational", "certificates": found}
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
