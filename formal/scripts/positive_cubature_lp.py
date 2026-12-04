"""Fully symmetric Gaussian cubature with positive weights by linear programming.

For ``N(0, I_d)`` and degree ``m = 2s + 1`` a fully symmetric rule (a union of orbits of
the hyperoctahedral group) is exact for every monomial of degree <= m iff it matches the
moments of the classes ``h`` = partitions of ``k = 0..s`` into at most ``d`` parts
(``x^(2h)``; odd monomials vanish by symmetry). For an orbit with generator ``g`` (its
``j`` non-zero entries, sorted) and per-point weight ``w`` the contribution to class
``h``
(``l`` parts) is ``w * A[h, g]`` with

    A[h, g] = 2^j * Stab(h; d) / Stab(g; d) * m_h(g_1^2, ..., g_j^2),

where ``Stab(v; d)`` is the order of the stabiliser of ``v`` padded with zeros to length
``d`` (product of the factorials of the multiplicities, zeros included) and ``m_h`` is
the
monomial symmetric polynomial (zero when ``l > j``). **For fixed radii the equations are
linear in the weights.** With the radii taken from a rational grid ``{i/q : 1 <= i <=
R q}`` and at most ``s`` non-zero entries per generator (the class ``x_1^2 ... x_s^2``
needs ``s``), finding a rule is a linear feasibility problem ``A w = M, w >= 0``:

1. an LP (HiGHS dual simplex) returns a vertex: at most ``#classes`` active orbits;
2. optionally a MILP minimises the number of points (time-limited, gap reported);
3. the active system is re-solved in exact rational arithmetic; the rule is accepted
   only if every weight is exactly positive and every moment equation holds exactly.
   Points and weights are then rational and the rule is certified by integer arithmetic;
4. ``--brute`` re-checks every monomial of degree <= m on the expanded points, exactly.

Prints one JSON line per run (and writes the rule with ``--out``). Requires scipy,
sympy.
Example: ``python formal/scripts/positive_cubature_lp.py --dim 4 --degree 9 --brute``.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
import tracemalloc
from collections import Counter
from fractions import Fraction

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


def partitions(
    k: int, max_parts: int, ceiling: int | None = None
) -> list[tuple[int, ...]]:
    """Return the partitions of k into at most max_parts parts."""
    ceiling = k if ceiling is None else ceiling
    if k == 0:
        return [()]
    if max_parts == 0:
        return []
    out = []
    for part in range(min(k, ceiling), 0, -1):
        for rest in partitions(k - part, max_parts - 1, part):
            out.append((part, *rest))
    return out


def classes(d: int, s: int) -> list[tuple[int, ...]]:
    """Return the moment classes of degree at most 2s+1."""
    return [h for k in range(s + 1) for h in partitions(k, d)]


def gaussian_moment(h: tuple[int, ...]) -> int:
    """Return the moment of the class h."""
    return math.prod(math.factorial(2 * x) // (2**x * math.factorial(x)) for x in h)


def falling(m: int, n: int) -> int:
    """Return the falling factorial m (m-1) ... (m-n+1)."""
    return math.prod(range(m - n + 1, m + 1)) if n <= m else 0


def gen_len(g) -> int:
    """Return the number of non-zero entries of a generator."""
    return sum(m for _, m in g)


def stab_parts(h: tuple[int, ...], d: int) -> int:
    """Return the stabiliser order of a class padded to length d."""
    counts = Counter(h)
    return math.prod(math.factorial(c) for c in counts.values()) * math.factorial(
        d - len(h)
    )


def stab_gen(g, d: int) -> int:
    """Return the stabiliser order of a generator padded to length d."""
    return math.prod(math.factorial(m) for _, m in g) * math.factorial(d - gen_len(g))


def monomial_symmetric(h: tuple[int, ...], g) -> Fraction:
    """``m_h`` at the squares of the generator entries (grouped by value)."""
    if len(h) > gen_len(g):
        return Fraction(0)
    total = Fraction(0)
    groups = range(len(g))
    for assign in itertools.product(groups, repeat=len(h)):
        used = Counter(assign)
        mult = math.prod(falling(g[a][1], n) for a, n in used.items())
        if mult == 0:
            continue
        term = Fraction(mult)
        for part, a in zip(h, assign, strict=True):
            term *= (g[a][0] ** 2) ** part
        total += term
    return total / math.prod(math.factorial(c) for c in Counter(h).values())


def orbit_size(g, d: int) -> int:
    """Return the number of points of an orbit."""
    return 2 ** gen_len(g) * math.factorial(d) // stab_gen(g, d)


def class_value(h: tuple[int, ...], g, d: int) -> Fraction:
    """Return the contribution of an orbit to a class per unit weight."""
    if len(h) > gen_len(g):
        return Fraction(0)
    return Fraction(
        2 ** gen_len(g) * stab_parts(h, d), stab_gen(g, d)
    ) * monomial_symmetric(h, g)


def generators(
    d: int,
    s: int,
    q: int,
    radius: float,
    max_nonzero: int | None = None,
    max_distinct: int | None = None,
):
    """Return generators ``((radius, multiplicity), ...)`` with decreasing radii."""
    grid = [Fraction(i, q) for i in range(int(radius * q), 0, -1)]
    k_max = min(s if max_nonzero is None else max_nonzero, d)
    t_max = k_max if max_distinct is None else max_distinct
    limit = Fraction(radius) ** 2 + Fraction(1, 10**9)
    out = [()]
    for t in range(1, t_max + 1):
        for values in itertools.combinations(grid, t):
            for j in range(t, k_max + 1):
                for cut in itertools.combinations(range(1, j), t - 1):
                    mults = [b - a for a, b in zip((0, *cut), (*cut, j), strict=True)]
                    if (
                        sum(m * v * v for v, m in zip(values, mults, strict=True))
                        <= limit
                    ):
                        out.append(tuple(zip(values, mults, strict=True)))
    return out


def expand(g) -> tuple[Fraction, ...]:
    """Return the entries of a generator."""
    return tuple(v for v, m in g for _ in range(m))


def orbit_points(g, d: int) -> list[tuple[Fraction, ...]]:
    """Return the signed arrangements of a generator."""
    base = (*expand(g), *([Fraction(0)] * (d - gen_len(g))))
    out = []
    for arrangement in set(itertools.permutations(base)):
        idx = [i for i, x in enumerate(arrangement) if x != 0]
        for signs in itertools.product((1, -1), repeat=len(idx)):
            p = list(arrangement)
            for i, sg in zip(idx, signs, strict=True):
                p[i] = sg * p[i]
            out.append(tuple(p))
    return out


def exact_solve(
    a_rows: list[list[Fraction]], rhs: list[Fraction]
) -> list[Fraction] | None:
    """Solve ``A x = b`` exactly (A: rows x cols, full column rank expected)."""
    rows, cols = len(a_rows), len(a_rows[0])
    m = [row[:] + [b] for row, b in zip(a_rows, rhs, strict=True)]
    pivots = []
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if m[i][c] != 0), None)
        if piv is None:
            return None
        m[r], m[piv] = m[piv], m[r]
        inv = 1 / m[r][c]
        m[r] = [x * inv for x in m[r]]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c]
                m[i] = [x - f * y for x, y in zip(m[i], m[r], strict=True)]
        pivots.append(c)
        r += 1
    if any(m[i][cols] != 0 for i in range(r, rows)):
        return None  # inconsistent
    return [m[i][cols] for i in range(cols)]


def brute_check(points, weights, d: int, degree: int) -> int:
    """Return the number of monomials of degree <= ``degree`` matched exactly."""
    count = 0
    for total in range(degree + 1):
        for exps in itertools.product(range(total + 1), repeat=d):
            if sum(exps) != total:
                continue
            value = sum(
                (
                    w
                    * math.prod(
                        (p[i] ** e for i, e in enumerate(exps) if e), start=Fraction(1)
                    )
                    for p, w in zip(points, weights, strict=True)
                ),
                Fraction(0),
            )
            target = math.prod(
                0
                if e % 2
                else math.factorial(e) // (2 ** (e // 2) * math.factorial(e // 2))
                for e in exps
            )
            if value != target:
                raise AssertionError(f"monomial {exps}: {value} != {target}")
            count += 1
    return count


def build(
    d: int,
    degree: int,
    q: int,
    radius: float,
    milp_seconds: float,
    brute: bool,
    max_nonzero: int | None = None,
    max_distinct: int | None = None,
):
    """Build, certify and time one rule."""
    s = (degree - 1) // 2
    tracemalloc.start()
    t0 = time.perf_counter()
    cls = classes(d, s)
    gens = generators(d, s, q, radius, max_nonzero, max_distinct)
    a_exact = [[class_value(h, g, d) for g in gens] for h in cls]
    moments = [Fraction(gaussian_moment(h)) for h in cls]
    a = np.array(
        [
            [float(v) / float(mo) for v in row]
            for row, mo in zip(a_exact, moments, strict=True)
        ]
    )
    b = np.ones(len(cls))
    sizes = np.array([orbit_size(g, d) for g in gens], dtype=float)
    t_setup = time.perf_counter() - t0
    # LP: vertex solution; the cost (mass-weighted orbit size) favours small orbits.
    res = linprog(sizes**2, A_eq=a, b_eq=b, bounds=(0, None), method="highs-ds")
    t_lp = time.perf_counter() - t0 - t_setup
    out = dict(
        dim=d,
        degree=degree,
        q=q,
        radius=radius,
        classes=len(cls),
        candidates=len(gens),
        setup_s=round(t_setup, 3),
        lp_s=round(t_lp, 3),
        lp_status=res.status,
    )
    if res.status != 0:
        out["result"] = "infeasible" if res.status == 2 else f"lp status {res.status}"
        out["peak_mb"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
        tracemalloc.stop()
        return out, None
    w = res.x
    milp_info = None
    milp_support = None
    if milp_seconds > 0:
        n = len(gens)
        ub = 1.0 / sizes
        # variables: w (n), z (n); A w = 1; w - ub z <= 0; min sum sizes z
        c = np.concatenate([np.zeros(n), sizes])
        cons = [LinearConstraint(np.hstack([a, np.zeros_like(a)]), b, b)]
        from scipy.sparse import diags, identity
        from scipy.sparse import hstack as sp_hstack

        cons.append(
            LinearConstraint(sp_hstack([identity(n), diags(-ub)]).tocsr(), -np.inf, 0)
        )
        integrality = np.concatenate([np.zeros(n), np.ones(n)])
        bounds = Bounds(np.zeros(2 * n), np.concatenate([ub, np.ones(n)]))
        t1 = time.perf_counter()
        mres = milp(
            c,
            constraints=cons,
            integrality=integrality,
            bounds=bounds,
            options=dict(time_limit=milp_seconds, mip_rel_gap=1e-6),
        )
        milp_info = dict(
            status=int(mres.status),
            seconds=round(time.perf_counter() - t1, 2),
            message=str(mres.message)[:80],
        )
        if mres.x is not None:
            milp_info["points"] = float(mres.fun)
            milp_info["bound"] = float(getattr(mres, "mip_dual_bound", float("nan")))
            milp_support = [i for i in range(n) if mres.x[n + i] > 0.5]
    candidates_sets = [[i for i in range(len(gens)) if w[i] > 1e-12]]
    if milp_support is not None:
        # re-solve the LP on the MILP support to get an exact vertex of it
        sub = linprog(
            sizes[milp_support] ** 2,
            A_eq=a[:, milp_support],
            b_eq=b,
            bounds=(0, None),
            method="highs-ds",
        )
        if sub.status == 0:
            candidates_sets.insert(
                0,
                [milp_support[k] for k in range(len(milp_support)) if sub.x[k] > 1e-12],
            )
    t2 = time.perf_counter()
    best = None
    for active in candidates_sets:
        sol = exact_solve([[row[i] for i in active] for row in a_exact], moments)
        if sol is None or not all(wt > 0 for wt in sol):
            continue
        pts = sum(orbit_size(gens[i], d) for i in active)
        if best is None or pts < best[0]:
            best = (pts, active, sol)
    out["exact_s"] = round(time.perf_counter() - t2, 3)
    if milp_info:
        out["milp"] = milp_info
    if best is None:
        out["result"] = (
            "no certified rule (exact re-solve singular, inconsistent or not positive)"
        )
        out["peak_mb"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
        tracemalloc.stop()
        return out, None
    _, active, sol = best
    rule = [(gens[i], wt) for i, wt in zip(active, sol, strict=True)]
    positive = all(wt > 0 for _, wt in rule)
    n_points = sum(orbit_size(g, d) for g, _ in rule)
    max_r2 = max((sum(m * v * v for v, m in g) for g, _ in rule), default=Fraction(0))
    out.update(
        result="certified" if positive else "exact solution has a non-positive weight",
        orbits=len(rule),
        points=n_points,
        max_radius=round(math.sqrt(max_r2), 4),
        min_weight=float(min(wt for _, wt in rule)),
        total_s=round(time.perf_counter() - t0, 3),
    )
    if brute and positive:
        pts, wts = [], []
        for g, wt in rule:
            op = orbit_points(g, d)
            pts += op
            wts += [wt] * len(op)
        t3 = time.perf_counter()
        out["brute_monomials"] = brute_check(pts, wts, d, degree)
        out["brute_s"] = round(time.perf_counter() - t3, 2)
    out["peak_mb"] = round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
    tracemalloc.stop()
    return out, rule


def main() -> int:
    """Parse the arguments and build one rule."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--degree", type=int, default=9)
    ap.add_argument("--q", type=int, default=4, help="radius grid step 1/q")
    ap.add_argument("--radius", type=float, default=5.0, help="largest |x| of a node")
    ap.add_argument(
        "--milp", type=float, default=0.0, help="MILP time limit in s (0: off)"
    )
    ap.add_argument("--brute", action="store_true")
    ap.add_argument(
        "--max-nonzero",
        type=int,
        default=None,
        help="largest number of non-zero entries of a generator (default s)",
    )
    ap.add_argument(
        "--max-distinct",
        type=int,
        default=None,
        help="largest number of distinct radii in a generator",
    )
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.degree % 2 == 0 or args.degree < 3:
        ap.error("degree must be odd and at least 3")
    info, rule = build(
        args.dim,
        args.degree,
        args.q,
        args.radius,
        args.milp,
        args.brute,
        args.max_nonzero,
        args.max_distinct,
    )
    info.update(max_nonzero=args.max_nonzero, max_distinct=args.max_distinct)
    print(json.dumps(info))
    if rule is not None and args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                dict(
                    info=info,
                    orbits=[
                        dict(generator=[str(x) for x in expand(g)], weight=str(wt))
                        for g, wt in rule
                    ],
                ),
                fh,
                indent=1,
            )
    return 0 if info.get("result") == "certified" else 1


if __name__ == "__main__":
    sys.exit(main())
