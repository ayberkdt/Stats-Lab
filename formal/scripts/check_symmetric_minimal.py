"""Check the rule that attains the bound of ``PositiveRuleSymmetric.card_ge``.

The rule has the ``2d`` points ``±r1 e_i`` with weight ``w1`` and the ``2^d`` points
``(±r2, ..., ±r2)`` with weight ``w2``:

    r1^2 = (d + 2) / 2,  r2^2 = (d + 2) / (d - 2),
    w1 = 4 / (d + 2)^2,  w2 = (d - 2)^2 / (2^d (d + 2)^2).

1. Symbolic (sympy, ``d`` a symbol): the four moment equations of a fully symmetric
   rule of degree five (mass, ``E x_1^2``, ``E x_1^4``, ``E x_1^2 x_2^2``) hold
   identically; odd moments vanish by symmetry.
2. Numerical: for ``d = 3..10`` every monomial of degree at most five is reproduced on
   the expanded points (double precision), and both weights are positive.
3. The inequality ``2^m C(d, m) >= 2^d + 2d`` for ``(d + 2)/3 <= m < d`` (proved in
   Lean for every ``d >= 4``), and its failure at ``d = 3``, ``m = 2`` (``12 < 14``),
   which is why the Lean proof treats ``d = 3`` separately (``card_ge_three_sparse``).
4. The fully symmetric degree-five rule with ``2d^2 + 1`` points (centre, ``±r e_i``,
   ``(±s, ±s, 0, ..., 0)``), ``r^2 = d + 2``, ``s^2 = (d + 2)/2``, weights
   ``2/(d + 2)``, ``(4 - d)/(2 (d + 2)^2)``, ``1/(d + 2)^2``, satisfies the four moment
   equations for symbolic ``d``; its axis weight is negative for ``d > 4``.

Run: ``python formal/scripts/check_symmetric_minimal.py``.
"""

from __future__ import annotations

import itertools
import math
import sys
from math import comb

import sympy as sp


def symbolic() -> bool:
    """Return True when the four moment equations hold for symbolic ``d``."""
    d = sp.symbols("d", positive=True)
    r1s = (d + 2) / 2
    r2s = (d + 2) / (d - 2)
    w1 = 4 / (d + 2) ** 2
    w2 = (d - 2) ** 2 / (2**d * (d + 2) ** 2)
    eqs = [
        2 * d * w1 + 2**d * w2 - 1,  # mass
        2 * r1s * w1 + 2**d * r2s * w2 - 1,  # E x_1^2
        2 * r1s**2 * w1 + 2**d * r2s**2 * w2 - 3,  # E x_1^4
        2**d * r2s**2 * w2 - 1,  # E x_1^2 x_2^2
    ]
    return all(sp.simplify(e) == 0 for e in eqs)


def five_point_family() -> bool:
    """Return True when the ``2d^2 + 1``-point rule is exact for symbolic ``d``."""
    d = sp.symbols("d", positive=True)
    r2, s2 = d + 2, (d + 2) / 2
    w0, w1, w2 = 2 / (d + 2), (4 - d) / (2 * (d + 2) ** 2), 1 / (d + 2) ** 2
    eqs = [
        w0 + 2 * d * w1 + 2 * d * (d - 1) * w2 - 1,  # mass
        2 * r2 * w1 + 4 * (d - 1) * s2 * w2 - 1,  # E x_1^2
        2 * r2**2 * w1 + 4 * (d - 1) * s2**2 * w2 - 3,  # E x_1^4
        4 * s2**2 * w2 - 1,  # E x_1^2 x_2^2
    ]
    return all(sp.simplify(e) == 0 for e in eqs)


def gm(i: int) -> float:
    """Return E X^i for X ~ N(0, 1)."""
    return 0.0 if i % 2 else float(math.prod(range(i - 1, 0, -2)))


def numerical(d: int) -> tuple[int, float, bool]:
    """Return the point count, the largest moment error and weight positivity."""
    r1 = math.sqrt((d + 2) / 2)
    r2 = math.sqrt((d + 2) / (d - 2))
    w1 = 4 / (d + 2) ** 2
    w2 = (d - 2) ** 2 / (2**d * (d + 2) ** 2)
    pts = []
    for i in range(d):
        for s in (1.0, -1.0):
            p = [0.0] * d
            p[i] = s * r1
            pts.append((p, w1))
    pts += [([s * r2 for s in sg], w2) for sg in itertools.product((1, -1), repeat=d)]
    err = 0.0
    for deg in range(6):
        for mono in itertools.combinations_with_replacement(range(d), deg):
            e = [mono.count(i) for i in range(d)]
            val = math.fsum(
                w * math.prod(x**k for x, k in zip(p, e, strict=True)) for p, w in pts
            )
            err = max(err, abs(val - math.prod(gm(k) for k in e)))
    return len(pts), err, w1 > 0 and w2 > 0


def main() -> int:
    """Run the checks; return the exit code."""
    failures = 0
    ok = symbolic()
    print(f"1. moment equations hold for symbolic d: {ok}")
    failures += not ok
    for d in range(3, 11):
        n, err, pos = numerical(d)
        good = n == 2**d + 2 * d and err < 1e-12 and pos
        print(
            f"2. d = {d}: N = {n} (2^d + 2d = {2**d + 2 * d}), "
            f"max moment error {err:.1e}, positive weights {pos}"
        )
        failures += not good
    bad = [
        (d, m)
        for d in range(4, 201)
        for m in range(-(-(d + 2) // 3), d)
        if 2**m * comb(d, m) < 2**d + 2 * d
    ]
    print(
        f"3. 2^m C(d,m) >= 2^d + 2d for d = 4..200: {not bad}; "
        f"d = 3, m = 2 gives {4 * comb(3, 2)} < {2**3 + 6}"
    )
    failures += bool(bad)
    ok = five_point_family()
    print(f"4. 2d^2 + 1 rule with axis weight (4 - d)/(2(d+2)^2) is exact: {ok}")
    failures += not ok
    print("FAILED" if failures else "all checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
