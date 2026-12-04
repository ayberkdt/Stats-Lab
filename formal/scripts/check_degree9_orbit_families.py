"""Degree nine: no positive rule in the degree-seven orbit families (numerical).

A union of B_d orbits with non-negative weights is exact to degree nine for N(0, I_d)
exactly when the twelve class equations hold (one per partition h of j <= 4 into at
most d parts: E prod x_i^(2 h_i) = prod (2 h_i - 1)!!). This script offers a linear
programme many orbits on a grid of radii, of the kinds

* origin; all points with k equal non-zero entries, k = 1, 2, 3, 4 and k = d;
* mixed pairs (a, b, 0, ...) and mixed triples (a, a, b, 0, ...), a != b,

and minimises the L1 norm of the relative residuals of the twelve equations over non-
negative orbit weights. A zero optimum would show a positive rule; a clearly positive
optimum shows that no positive combination of these orbits on this grid exists. The
grid is finite, so this is numerical evidence for the radii in the grid range, not a
proof.

Expected output (2026-12-04): minimum L1 residual 0.025 (d = 6), 0.268 (d = 9), 0.460
(d = 12); the residual sits in the classes x^6 (and x^2 y^2 for d = 9, 12). Positive
rules of degree nine exist (the tensor Gauss-Hermite rule with 5^d points is one), so
the obstruction is the orbit family: patterns 3+1 and 2+2 of degree eight differ (15
against 9) and need dense orbits with two magnitudes, whose subsampling needs designs
on magnitude patterns that were not built.

Run: ``python formal/scripts/check_degree9_orbit_families.py`` (needs numpy and
scipy).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.optimize import linprog


def partitions(n: int, largest: int | None = None):
    """Yield the partitions of ``n`` as non-increasing tuples."""
    if n == 0:
        yield ()
        return
    for first in range(min(n, largest or n), 0, -1):
        for rest in partitions(n - first, first):
            yield (first, *rest)


def classes(d: int) -> list[tuple[int, ...]]:
    """Return the half-exponent patterns of the even monomials of degree <= 8."""
    return [h for j in range(5) for h in partitions(j) if len(h) <= d]


def target(h: tuple[int, ...]) -> float:
    """Return the Gaussian moment of the class."""
    return float(math.prod(math.prod(range(2 * x - 1, 0, -2)) for x in h))


def class_moment(entries: tuple[float, ...], h: tuple[int, ...], d: int) -> float:
    """Return the orbit average of prod x_i^(2 h_i) for non-zero entries ``entries``."""
    m = len(h)
    if m == 0:
        return 1.0
    if m > len(entries):
        return 0.0
    total = sum(
        math.prod(entries[t] ** (2 * e) for t, e in zip(tup, h, strict=True))
        for tup in itertools.permutations(range(len(entries)), m)
    )
    return total / math.perm(d, m)


def min_residual(d: int) -> tuple[float, dict]:
    """Return the minimal L1 relative residual and the residual by class."""
    cl = classes(d)
    grid = np.sqrt(np.linspace(0.1, 80, 400))
    mgrid = np.sqrt(np.linspace(0.1, 60, 70))
    cols = [[1.0 if len(h) == 0 else 0.0 for h in cl]]
    for k in (1, 2, 3, 4, d):
        for u in grid:
            cols.append([class_moment((u,) * k, h, d) for h in cl])
    for a in mgrid:
        for b in mgrid:
            if a != b:
                cols.append([class_moment((a, a, b), h, d) for h in cl])
                if b > a:
                    cols.append([class_moment((a, b), h, d) for h in cl])
    t = np.array([target(h) for h in cl])
    a_mat = np.array(cols).T / t[:, None]
    n, m = a_mat.shape[1], len(t)
    res = linprog(
        np.concatenate([np.zeros(n), np.ones(2 * m)]),
        A_eq=np.hstack([a_mat, np.eye(m), -np.eye(m)]),
        b_eq=np.ones(m),
        bounds=[(0, None)] * (n + 2 * m),
        method="highs",
    )
    slack = res.x[n : n + m] - res.x[n + m :]
    return res.fun, {
        h: round(float(s), 4) for h, s in zip(cl, slack, strict=True) if abs(s) > 1e-8
    }


def main() -> None:
    """Print the minimal residual for d = 6, 9, 12."""
    for d in (6, 9, 12):
        value, by_class = min_residual(d)
        print(f"d = {d}: minimum L1 relative residual {value:.3f}; by class {by_class}")


if __name__ == "__main__":
    main()
