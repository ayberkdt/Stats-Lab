"""Symbolic checks for d = 2 and for the classification of minimal rules (note §C3c).

Notation: a node set closed under sign changes and permutations is a union of orbits of
the hyperoctahedral group B_d. By symmetrisation (note §C3c) the weights may be taken
constant on orbits, so each orbit carries one total weight W > 0.

1. d = 2. The B_2 orbits are the origin (1 point), the axis orbit {±a e_i} (4), the
   diagonal orbit {(±a, ±a)} (4) and the generic orbit {(+-a, +-b), (+-b, +-a)}, a ≠ b,
   a, b ≠ 0 (8). Every union with at most 8 points is listed and shown to admit no
   positive rule exact for the moments of degree <= 4 of N(0, I_2) (mass 1, E x^2 = 1,
   E x^4 = 3, E x^2 y^2 = 1). Two 9-point rules are exhibited. If only the fourth
   moments are required, 8 points suffice.
2. d >= 3, equality case. Nodes {±r1 e_i} and {(±r2, ..., ±r2)} with orbit weights:
   the moment equations of degree <= 4 have exactly one solution with positive radii
   (Stroud 5-3).
3. d = 4. The 24 points (±a, ±a, 0, 0) and their permutations (the D_4 root system)
   satisfy the fourth-moment equations alone with one weight, but not mass and E x^2
   together. So the classification needs the moments of degree 2, while the bound of
   `card_ge` needs only degree 4.

Run: ``python formal/scripts/check_minimal_classification.py``.
"""

from __future__ import annotations

import sys

import sympy as sp

W0, W1, W2, A, B, C = sp.symbols("W0 W1 W2 A B C", positive=True)


def raw_moments_2d(
    orbits: list[tuple[str, sp.Expr, sp.Expr, sp.Expr]],
) -> list[sp.Expr]:
    """Return mass, E x^2, E x^4, E x^2 y^2 of a B_2-invariant rule.

    Each orbit is (kind, total weight, a^2, b^2); kinds: origin, axis, diag, generic.
    """
    m0 = m2 = m4 = m22 = sp.Integer(0)
    for kind, w, p2, q2 in orbits:
        m0 += w
        if kind == "axis":
            m2 += w * p2 / 2
            m4 += w * p2**2 / 2
        elif kind == "diag":
            m2 += w * p2
            m4 += w * p2**2
            m22 += w * p2**2
        elif kind == "generic":
            m2 += w * (p2 + q2) / 2
            m4 += w * (p2**2 + q2**2) / 2
            m22 += w * p2 * q2
    return [m0, m2, m4, m22]


TARGETS = (1, 1, 3, 1)


def positive_solutions(orbits, unknowns) -> list[dict]:
    """Return the solutions of the degree-4 moment system with all unknowns positive."""
    eqs = [m - t for m, t in zip(raw_moments_2d(orbits), TARGETS, strict=True)]
    sols = sp.solve(eqs, unknowns, dict=True)
    return [
        sol
        for sol in sols
        if all(sp.sympify(sol.get(u, u)).is_positive is not False for u in unknowns)
    ]


def check_d2() -> bool:
    """Return True when no union of at most 8 points works and 9 points do."""
    cases = {
        "axis (4)": ([("axis", W1, A, 0)], [W1, A]),
        "diag (4)": ([("diag", W1, A, 0)], [W1, A]),
        "origin + axis (5)": ([("origin", W0, 0, 0), ("axis", W1, A, 0)], [W0, W1, A]),
        "origin + diag (5)": ([("origin", W0, 0, 0), ("diag", W1, A, 0)], [W0, W1, A]),
        "axis + axis (8)": ([("axis", W1, A, 0), ("axis", W2, C, 0)], [W1, W2, A, C]),
        "diag + diag (8)": ([("diag", W1, A, 0), ("diag", W2, C, 0)], [W1, W2, A, C]),
        "axis + diag (8)": ([("axis", W1, A, 0), ("diag", W2, C, 0)], [W1, W2, A, C]),
        "generic (8)": ([("generic", W1, A, B)], [W1, A, B]),
    }
    ok = True
    for name, (orbits, unknowns) in cases.items():
        pos = positive_solutions(orbits, unknowns)
        print(f"1. d = 2, {name}: positive solutions {len(pos)}")
        ok &= not pos
    # Nine points. origin + axis + diag with a^2 = 3, diag radius^2 = 1/(1 - 2/3) = 3.
    w1, w2 = sp.Rational(4, 9), sp.Rational(1, 9)
    w0 = 1 - w1 - w2
    nine_a = raw_moments_2d(
        [
            ("origin", w0, 0, 0),
            ("axis", w1, sp.Integer(3), 0),
            ("diag", w2, sp.Integer(3), 0),
        ]
    )
    good_a = list(nine_a) == list(TARGETS) and min(w0, w1, w2) > 0
    nine_b = raw_moments_2d(
        [
            ("origin", sp.Rational(1, 2), 0, 0),
            ("generic", sp.Rational(1, 2), 2 + sp.sqrt(2), 2 - sp.sqrt(2)),
        ]
    )
    good_b = [sp.simplify(m) for m in nine_b] == list(TARGETS)
    print(f"1. d = 2, origin + axis + diag (9), a^2 = 3: exact, positive {good_a}")
    print(f"1. d = 2, origin + generic (9), a^2, b^2 = 2 +- sqrt 2: exact {good_b}")
    # Fourth moments only: axis + diag with a = c = 1, W1 = 4, W2 = 1 (8 points).
    m = raw_moments_2d([("axis", sp.Integer(4), sp.Integer(1), 0), ("diag", 1, 1, 0)])
    four_only = m[2] == 3 and m[3] == 1
    print(f"1. d = 2, fourth moments only, axis + diag (8): exact {four_only}")
    return ok and good_a and good_b and four_only


def check_equality_case() -> bool:
    """Return True when the two-orbit equality structure has one positive solution."""
    d = sp.symbols("d", positive=True)
    u, v, A, B = sp.symbols("u v A B", positive=True)
    # B = total axis weight / d per coordinate pair: 2 w1 = B; A = 2^d w2.
    eqs = [d * B + A - 1, B * u + A * v - 1, B * u**2 + A * v**2 - 3, A * v**2 - 1]
    ok = True
    for dv in range(3, 11):
        sols = sp.solve([e.subs(d, dv) for e in eqs], [u, v, A, B], dict=True)
        pos = [s for s in sols if all(s[x].is_positive for x in (u, v, A, B))]
        expected = {u: sp.Rational(dv + 2, 2), v: sp.Rational(dv + 2, dv - 2)}
        unique = len(pos) == 1 and all(pos[0][k] == val for k, val in expected.items())
        print(f"2. d = {dv}: positive solutions {len(pos)}, Stroud 5-3 radii {unique}")
        ok &= unique
    return ok


def check_d4_root_system() -> bool:
    """Return True when the D_4 roots satisfy degree 4 alone but not degree <= 4."""
    w, a = sp.symbols("w a", positive=True)
    # 24 points (±a, ±a, 0, 0) and permutations; x_1 non-zero at 12 of them.
    e4 = 12 * w * a**4 - 3  # E x_1^4
    e22 = 4 * w * a**4 - 1  # E x_1^2 x_2^2
    e2 = 12 * w * a**2 - 1  # E x_1^2
    e0 = 24 * w - 1  # mass
    fourth = sp.solve([e4, e22], [w, a], dict=True)
    full = sp.solve([e4, e22, e2, e0], [w, a], dict=True)
    print(
        f"3. d = 4, D_4 roots: fourth moments solvable {bool(fourth)}, "
        f"all moments of degree <= 4 solvable {bool(full)}"
    )
    return bool(fourth) and not full


def main() -> int:
    """Run the checks; return the exit code."""
    ok = check_d2()
    ok &= check_equality_case()
    ok &= check_d4_root_system()
    print("all checks passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
