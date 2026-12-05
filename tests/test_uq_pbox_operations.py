"""Tests for p-box operations of monotone functions and dependence bounds.

The roadmap stores no fixture for these results (the nearest one, FX-03-TYPEB,
belongs to the Type B laws used by the earlier p-box tests), so every expected
number is an analytic closed form recomputed here at relative 1e-12, an
exhaustive enumeration written independently of the library, or a seeded
simulation inside a stated number of standard errors:

* the exact distribution functions of the quotient, the minimum and the
  maximum of two uniform variables and of the product of two uniform variables
  under independent, comonotone, countermonotone and Farlie-Gumbel-Morgenstern
  coupling (derived here, with the exact piecewise-linear integral of the
  quotient evaluated by the trapezoid rule on its kinks);
* the pointwise optimality of the dependence-free bounds on discrete laws of
  three and four equal atoms, by enumeration of every permutation (the
  extreme points of the set of couplings) and of every joint table on a
  grid of masses, with and without the quadrant-dependence constraint;
* a seeded set of copulas (Gaussian, Farlie-Gumbel-Morgenstern and mixtures
  of the comonotone, countermonotone and independent couplings) whose
  empirical distribution functions must lie inside the boxes.

References:
    [EQ-MEAS-GUM-050], [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-052],
    [EQ-MEAS-GUM-053], [EQ-MEAS-GUM-044], [EQ-MEAS-GUM-045].

"""

from __future__ import annotations

import itertools
import math
import unittest
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence

from uncertis.distributions import Normal, Triangular, Uniform
from uncertis.foundations import RandomStream
from uncertis.uq import (
    PBox,
    dependency_bounds,
    frechet_cdf_bounds,
    minmax_cdf_bounds,
    pbox_envelope,
    pbox_from_law,
    pbox_maximum,
    pbox_minimum,
    pbox_monotone,
    pbox_negate,
    pbox_product,
    pbox_quotient,
    pbox_sum,
    product_dependency_bounds,
    quotient_dependency_bounds,
)

Func2 = Callable[[float, float], float]
REL = 1e-12


def _quotient(a: float, b: float) -> float:
    """Return ``a / b``.

    Args:
        a: Numerator.
        b: Denominator.

    Returns:
        The quotient.

    References:
        [EQ-MEAS-GUM-050]. The quotient is evaluated.

    """
    return a / b


def _decay(a: float, b: float) -> float:
    """Return ``a exp(-b)``, increasing in ``a`` and decreasing in ``b``.

    Args:
        a: Nonnegative first argument.
        b: Second argument.

    Returns:
        The value.

    References:
        [EQ-MEAS-GUM-051]. The function is evaluated.

    """
    return a * math.exp(-b)


def _sum(a: float, b: float) -> float:
    """Return ``a + b``.

    Args:
        a: First argument.
        b: Second argument.

    Returns:
        The sum.

    References:
        [EQ-MEAS-GUM-051]. The sum is evaluated.

    """
    return a + b


def _product(a: float, b: float) -> float:
    """Return ``a b``.

    Args:
        a: First argument.
        b: Second argument.

    Returns:
        The product.

    References:
        [EQ-MEAS-GUM-051]. The product is evaluated.

    """
    return a * b


def uniform_quotient_cdf(z: float) -> float:
    """Return ``P(X / Y <= z)`` for independent uniform ``X, Y`` on ``[1, 2]``.

    ``P = int_1^2 clip(z y - 1, 0, 1) dy`` evaluated exactly: the integrand is
    piecewise linear with kinks at ``1 / z`` and ``2 / z``, so the trapezoid
    rule on the pieces is exact (derived here; the closed form is the check
    in the tests).

    Args:
        z: Threshold.

    Returns:
        The distribution function.

    References:
        [EQ-MEAS-GUM-050]. The integral is evaluated.

    """
    nodes = sorted({1.0, 2.0} | {v for v in (1.0 / z, 2.0 / z) if 1.0 < v < 2.0})

    def f(y: float) -> float:
        """Return the integrand.

        Args:
            y: Value of ``Y``.

        Returns:
            ``clip(z y - 1, 0, 1)``.

        References:
            [EQ-MEAS-GUM-050]. The integrand is evaluated.

        """
        return min(1.0, max(0.0, z * y - 1.0))

    return math.fsum(
        0.5 * (f(a) + f(b)) * (b - a) for a, b in zip(nodes, nodes[1:], strict=False)
    )


def fgm_product_cdf(s: float, theta: float) -> float:
    """Return ``P(U V <= s)`` for uniform marginals and an FGM copula.

    Derived here from the density ``1 + theta (1 - 2 u)(1 - 2 v)``:
    ``s - s ln s + theta (-s ln s - 3 s + 3 s^2 - 2 s^2 ln s)``.

    Args:
        s: Threshold in ``(0, 1]``.
        theta: Copula parameter in ``[-1, 1]``.

    Returns:
        The distribution function.

    References:
        [EQ-MEAS-GUM-053]. The closed form is evaluated.

    """
    ln = math.log(s)
    return s - s * ln + theta * (-s * ln - 3.0 * s + 3.0 * s * s - 2.0 * s * s * ln)


# ------------------------------------------------------------ copulas


def phi(z: float) -> float:
    """Return the standard normal distribution function.

    Args:
        z: Argument.

    Returns:
        ``Phi(z)``.

    References:
        [EQ-MEAS-GUM-053]. The function is evaluated.

    """
    return Normal(0.0, 1.0).cdf(z)


def draw_copula(
    kind: str, params: Sequence[float], size: int, stream: RandomStream
) -> list[tuple[float, float]]:
    """Draw ``size`` pairs from a copula.

    Args:
        kind: ``"gauss"`` (correlation), ``"fgm"`` (theta) or ``"mix"``
            (weights of the comonotone, countermonotone and independent
            couplings).
        params: Parameters of the copula.
        size: Number of pairs.
        stream: Seed node.

    Returns:
        Pairs ``(u, v)`` of uniform variables.

    References:
        [EQ-MEAS-GUM-053]. Seeded draws; no equation is an expected value.

    """
    g = stream.generator()
    out: list[tuple[float, float]] = []
    for _ in range(size):
        if kind == "gauss":
            rho = params[0]
            z1, z2 = g.gauss(0.0, 1.0), g.gauss(0.0, 1.0)
            out.append((phi(z1), phi(rho * z1 + math.sqrt(1.0 - rho * rho) * z2)))
        elif kind == "fgm":
            u, w = g.random(), g.random()
            a = params[0] * (1.0 - 2.0 * u)
            v = (
                w
                if abs(a) < 1e-14
                else ((1.0 + a) - math.sqrt((1.0 + a) ** 2 - 4.0 * a * w)) / (2.0 * a)
            )
            out.append((u, v))
        else:
            wm, ww, _wi = params
            u, pick, w = g.random(), g.random(), g.random()
            if pick < wm:
                out.append((u, u))
            elif pick < wm + ww:
                out.append((u, 1.0 - u))
            else:
                out.append((u, w))
    return out


# --------------------------------------------------- brute-force helpers


def tables(n: int, k: int) -> Iterator[tuple[tuple[int, ...], ...]]:
    """Yield every ``n x n`` table of nonnegative integers with margins ``k``.

    Args:
        n: Size.
        k: Common row and column sum.

    Yields:
        The tables as tuples of rows.

    References:
        [EQ-MEAS-GUM-051]. Enumeration only; no equation is evaluated.

    """

    def rows(total: int, parts: int) -> Iterator[tuple[int, ...]]:
        """Yield the compositions of ``total`` into ``parts`` parts.

        Args:
            total: The sum.
            parts: Number of parts.

        Yields:
            Tuples of nonnegative integers.

        References:
            [EQ-MEAS-GUM-051]. Enumeration only.

        """
        if parts == 1:
            yield (total,)
            return
        for a in range(total + 1):
            for rest in rows(total - a, parts - 1):
                yield (a, *rest)

    options = list(rows(k, n))

    def rec(
        i: int, colsum: list[int], acc: list[tuple[int, ...]]
    ) -> Iterator[tuple[tuple[int, ...], ...]]:
        """Extend a partial table by one row.

        Args:
            i: Number of rows placed.
            colsum: Column sums so far.
            acc: Rows placed.

        Yields:
            The completed tables.

        References:
            [EQ-MEAS-GUM-051]. Enumeration only.

        """
        if i == n:
            if all(c == k for c in colsum):
                yield tuple(acc)
            return
        for r in options:
            cs = [c + v for c, v in zip(colsum, r, strict=True)]
            if any(c > k for c in cs):
                continue
            yield from rec(i + 1, cs, [*acc, r])

    yield from rec(0, [0] * n, [])


def quadrant_ok(t: Sequence[Sequence[int]], k: int, sign: int) -> bool:
    """Return whether an integer table is positively or negatively dependent.

    Args:
        t: The table (equal margins ``k``).
        k: Margin.
        sign: ``+1`` requires ``H >= F G`` at every grid point, ``-1`` ``<=``.

    Returns:
        ``True`` when the quadrant condition holds at all grid points.

    References:
        [EQ-MEAS-GUM-053]. Integer comparison of ``H / (n k)`` with
        ``(i / n)(j / n)``.

    """
    n = len(t)
    for i in range(n):
        for j in range(n):
            h = sum(t[a][b] for a in range(i + 1) for b in range(j + 1))
            lhs, rhs = h * n, (i + 1) * (j + 1) * k
            if (sign > 0 and lhs < rhs) or (sign < 0 and lhs > rhs):
                return False
    return True


def table_extremes(
    xs: Sequence[float],
    ys: Sequence[float],
    func: Func2,
    points: Sequence[float],
    margins: Sequence[int],
    sign: int,
) -> tuple[list[float], list[float]]:
    """Return the smallest and largest ``P(g <= s)`` over feasible tables.

    Args:
        xs: Sorted atoms of ``X`` (mass ``1 / n`` each).
        ys: Sorted atoms of ``Y``.
        func: The function.
        points: Thresholds.
        margins: Table margins ``k`` (masses ``1 / (n k)``).
        sign: ``0`` all tables, ``+1`` positively and ``-1`` negatively
            quadrant dependent tables only.

    Returns:
        The smallest and the largest probability at each threshold.

    References:
        [EQ-MEAS-GUM-051], [EQ-MEAS-GUM-053]. Enumeration of couplings.

    """
    n = len(xs)
    lo = [2.0] * len(points)
    hi = [-1.0] * len(points)
    vals = [[func(a, b) for b in ys] for a in xs]
    for k in margins:
        for t in tables(n, k):
            if sign and not quadrant_ok(t, k, sign):
                continue
            for m, s in enumerate(points):
                p = sum(
                    t[i][j] for i in range(n) for j in range(n) if vals[i][j] <= s
                ) / (n * k)
                lo[m] = min(lo[m], p)
                hi[m] = max(hi[m], p)
    return lo, hi


def points_around(values: Sequence[float]) -> list[float]:
    """Return every value, every midpoint and a point beyond each end.

    Args:
        values: Values of the function at the atom pairs.

    Returns:
        Sorted thresholds, on and between the values.

    References:
        [EQ-MEAS-GUM-051]. No mathematical equation is evaluated.

    """
    v = sorted(set(values))
    pts = set(v) | {0.5 * (a + b) for a, b in zip(v, v[1:], strict=False)}
    pts |= {v[0] - 1.0, v[-1] + 1.0}
    return sorted(pts)


def _stream() -> RandomStream:
    """Return the seeded root stream of this file.

    Returns:
        The stream.

    References:
        [EQ-MEAS-GUM-053]. No equation is evaluated.

    """
    return RandomStream(20261203)


class IndependentOperationTests(unittest.TestCase):
    """Cell pairing of independent inputs (EQ-MEAS-GUM-050)."""

    def test_pairing_equals_independent_enumeration(self) -> None:
        """Quotient, minimum and maximum equal an explicit cell enumeration."""
        x = PBox((1.0, 1.5, 2.0), (1.4, 2.2, 3.0))
        y = PBox((0.5, 0.9, 1.2, 1.2), (0.8, 1.1, 1.9, 2.5))
        lo_q, hi_q, lo_min, hi_min, lo_max, hi_max = ([] for _ in range(6))
        for a, b in zip(x.lower, x.upper, strict=True):
            for c, d in zip(y.lower, y.upper, strict=True):
                corners = [p / q for p in (a, b) for q in (c, d)]
                lo_q.append(min(corners))
                hi_q.append(max(corners))
                lo_min.append(min(a, c))
                hi_min.append(min(b, d))
                lo_max.append(max(a, c))
                hi_max.append(max(b, d))
        for box, lo, hi in (
            (pbox_quotient(x, y), lo_q, hi_q),
            (pbox_minimum(x, y), lo_min, hi_min),
            (pbox_maximum(x, y), lo_max, hi_max),
        ):
            self.assertEqual(box.lower, tuple(sorted(lo)))
            self.assertEqual(box.upper, tuple(sorted(hi)))

    def test_monotone_reproduces_sum_and_product(self) -> None:
        """The general map equals the existing sum and product p-boxes."""
        x = pbox_from_law(Uniform(1.0, 2.0), 12)
        y = pbox_from_law(Triangular(0.5, 1.0, 1.5), 9)
        self.assertEqual(pbox_monotone(x, y, _sum), pbox_sum(x, y))
        self.assertEqual(pbox_monotone(x, y, _product), pbox_product(x, y))

    def test_decreasing_argument_matches_negation(self) -> None:
        """``g = a - b`` with directions (+1, -1) equals the sum with ``-Y``."""
        x = pbox_from_law(Uniform(0.0, 1.0), 10)
        y = pbox_from_law(Uniform(2.0, 3.0), 8)
        diff = pbox_monotone(x, y, lambda a, b: a - b, directions=(1, -1))
        neg = pbox_sum(x, pbox_negate(y))
        self.assertEqual(diff, neg)

    def test_minimum_and_maximum_of_uniform_pair(self) -> None:
        """Exact laws ``1 - (1 - s)^2`` and ``s^2`` lie inside the bounds."""
        u = pbox_from_law(Uniform(0.0, 1.0), 60)
        mn, mx = pbox_minimum(u, u), pbox_maximum(u, u)
        for k in range(1, 40):
            s = k / 40.0
            lo, up = mn.cdf_bounds(s)
            self.assertLessEqual(lo, 1.0 - (1.0 - s) ** 2 + REL)
            self.assertGreaterEqual(up, 1.0 - (1.0 - s) ** 2 - REL)
            lo, up = mx.cdf_bounds(s)
            self.assertLessEqual(lo, s * s + REL)
            self.assertGreaterEqual(up, s * s - REL)

    def test_quotient_closed_form_and_enclosure(self) -> None:
        """The quotient law of two uniforms on [1, 2] lies in the bounds."""
        for z in (0.55, 0.7, 1.0, 1.4, 1.9):
            closed = 2 * z - 2 + 1 / (2 * z) if z <= 1 else 3 - z / 2 - 2 / z
            self.assertAlmostEqual(uniform_quotient_cdf(z), closed, delta=1e-13)
        n = 50
        box = pbox_quotient(
            pbox_from_law(Uniform(1.0, 2.0), n), pbox_from_law(Uniform(1.0, 2.0), n)
        )
        widest = 0.0
        for k in range(1, 60):
            z = 0.5 + 1.5 * k / 60.0
            lo, up = box.cdf_bounds(z)
            exact = uniform_quotient_cdf(z)
            self.assertLessEqual(lo, exact + REL)
            self.assertGreaterEqual(up, exact - REL)
            widest = max(widest, up - lo)
        self.assertLess(widest, 0.08)

    def test_errors(self) -> None:
        """Invalid operands and functions are refused."""
        pos = pbox_from_law(Uniform(1.0, 2.0), 5)
        zero = pbox_from_law(Uniform(0.0, 1.0), 5)
        inf = PBox((1.0, 2.0), (2.0, math.inf))
        with self.assertRaises(ValueError):
            pbox_quotient(pos, zero)
        with self.assertRaises(ValueError):
            pbox_quotient(zero.__class__((-1.0,), (1.0,)), pos)
        with self.assertRaises(ValueError):
            pbox_monotone(pos, inf, _sum)
        with self.assertRaises(ValueError):
            pbox_monotone(pos, pos, _sum, directions=(1, 2))
        with self.assertRaises(ValueError):
            pbox_monotone(pos, pos, _sum, directions=(1, -1))
        with self.assertRaises(ValueError):
            pbox_monotone(pos, pos, lambda a, b: math.nan)
        with self.assertRaises(ValueError):
            pbox_monotone(pos, pos, _sum, cells=26)


class DependenceBoundTests(unittest.TestCase):
    """Dependence-free bounds of monotone functions (EQ-MEAS-GUM-051)."""

    def test_sum_and_product_equal_the_existing_frechet_bounds(self) -> None:
        """The general bounds reproduce ``frechet_cdf_bounds`` at 1e-12."""
        g = _stream().child("boxes").generator()

        def box(n: int) -> PBox:
            """Return a random p-box on positive values.

            Args:
                n: Number of cells.

            Returns:
                The p-box.

            References:
                [EQ-MEAS-GUM-043]. No equation is evaluated.

            """
            lo = sorted(g.uniform(0.5, 3.0) for _ in range(n))
            up = sorted(a + g.uniform(0.0, 0.3) for a in lo)
            return PBox(tuple(lo), tuple(up))

        worst = 0.0
        for _trial in range(30):
            x, y = box(7), box(6)
            pts = [g.uniform(0.2, 10.0) for _ in range(40)]
            for op, fn in (("sum", _sum), ("product", _product)):
                ref = frechet_cdf_bounds(x, y, pts, operation=op)
                got = dependency_bounds(x, y, pts, fn)
                for a, b in zip(
                    ref.lower + ref.upper, got.lower + got.upper, strict=True
                ):
                    worst = max(worst, abs(a - b))
        self.assertLess(worst, REL)

    def test_uniform_marginals_closed_form_bounds(self) -> None:
        """Uniform sum bounds are ``max(0, s - 1)`` and ``min(1, s)`` up to 1/n."""
        n = 60
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        pts = [k * 0.05 for k in range(41)]
        got = dependency_bounds(u, u, pts, _sum)
        for s, lo, up in zip(pts, got.lower, got.upper, strict=True):
            self.assertLessEqual(lo, max(0.0, s - 1.0) + REL)
            self.assertGreaterEqual(lo, max(0.0, s - 1.0) - 1.0 / n - REL)
            self.assertGreaterEqual(up, min(1.0, s) - REL)
            self.assertLessEqual(up, min(1.0, s) + 1.0 / n + REL)

    def test_pointwise_optimality_on_discrete_laws_by_permutations(self) -> None:
        """On equal atoms the bounds equal the extremes over all permutations."""
        g = _stream().child("atoms").generator()
        cases: list[tuple[str, Func2, tuple[int, int]]] = [
            ("sum", _sum, (1, 1)),
            ("product", _product, (1, 1)),
            ("quotient", _quotient, (1, -1)),
            ("min", min, (1, 1)),
            ("max", max, (1, 1)),
            ("decay", _decay, (1, -1)),
        ]
        checked = 0
        for n in (3, 4):
            for name, fn, dirs in cases:
                for _ in range(6):
                    xs = sorted(round(g.uniform(0.5, 3.0), 2) for _ in range(n))
                    ys = sorted(round(g.uniform(0.5, 3.0), 2) for _ in range(n))
                    pts = points_around([fn(a, b) for a in xs for b in ys])
                    got = dependency_bounds(
                        PBox(tuple(xs), tuple(xs)),
                        PBox(tuple(ys), tuple(ys)),
                        pts,
                        fn,
                        directions=dirs,
                    )
                    for m, s in enumerate(pts):
                        freq = []
                        for perm in itertools.permutations(range(n)):
                            z = sum(1 for i in range(n) if fn(xs[i], ys[perm[i]]) <= s)
                            freq.append(z / n)
                        self.assertAlmostEqual(
                            got.lower[m], min(freq), delta=1e-12, msg=(name, n, s)
                        )
                        self.assertAlmostEqual(
                            got.upper[m], max(freq), delta=1e-12, msg=(name, n, s)
                        )
                        checked += 1
        self.assertGreater(checked, 1000)

    def test_pointwise_optimality_over_all_joint_tables(self) -> None:
        """Permutations are extreme: no table on a finer grid does better."""
        xs, ys = [0.7, 1.3, 2.1], [0.9, 1.1, 2.6]
        for fn, dirs in ((_sum, (1, 1)), (_quotient, (1, -1))):
            pts = points_around([fn(a, b) for a in xs for b in ys])
            got = dependency_bounds(
                PBox(tuple(xs), tuple(xs)),
                PBox(tuple(ys), tuple(ys)),
                pts,
                fn,
                directions=dirs,
            )
            lo, hi = table_extremes(xs, ys, fn, pts, (1, 2, 3, 4), 0)
            for m in range(len(pts)):
                self.assertAlmostEqual(got.lower[m], lo[m], delta=1e-12)
                self.assertAlmostEqual(got.upper[m], hi[m], delta=1e-12)

    def test_bounds_nest_with_independence_and_quadrant_dependence(self) -> None:
        """Independence and quadrant bounds lie inside the dependence-free ones."""
        x = pbox_from_law(Uniform(1.0, 2.0), 30)
        y = pbox_from_law(Triangular(0.5, 1.0, 1.5), 30)
        pts = [0.3 + 0.05 * k for k in range(80)]
        for fn, dirs, indep in (
            (_sum, (1, 1), pbox_sum(x, y)),
            (_product, (1, 1), pbox_product(x, y)),
            (_quotient, (1, -1), pbox_quotient(x, y)),
            (_decay, (1, -1), pbox_monotone(x, y, _decay, directions=(1, -1))),
            (min, (1, 1), pbox_minimum(x, y)),
            (max, (1, 1), pbox_maximum(x, y)),
        ):
            anyb = dependency_bounds(x, y, pts, fn, directions=dirs)
            pq = dependency_bounds(x, y, pts, fn, directions=dirs, dependence="pqd")
            nq = dependency_bounds(x, y, pts, fn, directions=dirs, dependence="nqd")
            for k, s in enumerate(pts):
                lo, up = indep.cdf_bounds(s)
                self.assertGreaterEqual(lo, anyb.lower[k] - REL, (fn, s))
                self.assertLessEqual(up, anyb.upper[k] + REL, (fn, s))
                for tight in (pq, nq):
                    self.assertGreaterEqual(tight.lower[k], anyb.lower[k] - REL)
                    self.assertLessEqual(tight.upper[k], anyb.upper[k] + REL)
            # opposite quadrant sign gives no gain
            useless = nq if dirs == (1, 1) else pq
            self.assertEqual(useless, anyb)

    def test_errors(self) -> None:
        """Invalid options and non-monotone functions are refused."""
        u = pbox_from_law(Uniform(1.0, 2.0), 6)
        inf = PBox((1.0, 2.0), (2.0, math.inf))
        with self.assertRaises(ValueError):
            dependency_bounds(u, u, [1.0], _sum, dependence="weak")
        with self.assertRaises(ValueError):
            dependency_bounds(u, inf, [1.0], _sum)
        with self.assertRaises(ValueError):
            dependency_bounds(u, u, [1.0], _sum, directions=(1, 0))
        with self.assertRaises(ValueError):
            dependency_bounds(u, u, [1.0], lambda a, b: -a - b)
        with self.assertRaises(ValueError):
            quotient_dependency_bounds(u, pbox_from_law(Uniform(0.0, 1.0), 4), [1.0])
        with self.assertRaises(ValueError):
            product_dependency_bounds(PBox((-1.0,), (1.0,)), u, [1.0])


class QuadrantDependenceTests(unittest.TestCase):
    """Bounds under quadrant dependence (EQ-MEAS-GUM-053)."""

    def test_pointwise_optimality_over_quadrant_dependent_tables(self) -> None:
        """On three atoms the quadrant bounds equal the extremes over tables.

        All integer tables with margins 1, 2, 3, 4 and 6 (masses ``1 / (3 k)``)
        that are positively (product, sum) or negatively (quotient) quadrant
        dependent are enumerated.
        """
        g = _stream().child("quadrant").generator()
        cases = (
            (_product, (1, 1), "pqd", 1),
            (_sum, (1, 1), "pqd", 1),
            (_quotient, (1, -1), "nqd", -1),
        )
        checked = 0
        for fn, dirs, dep, sign in cases:
            for _ in range(8):
                xs = sorted(round(g.uniform(0.5, 3.0), 2) for _ in range(3))
                ys = sorted(round(g.uniform(0.5, 3.0), 2) for _ in range(3))
                pts = points_around([fn(a, b) for a in xs for b in ys])
                got = dependency_bounds(
                    PBox(tuple(xs), tuple(xs)),
                    PBox(tuple(ys), tuple(ys)),
                    pts,
                    fn,
                    directions=dirs,
                    dependence=dep,
                )
                lo, hi = table_extremes(xs, ys, fn, pts, (1, 2, 3, 4, 6), sign)
                for m in range(len(pts)):
                    self.assertAlmostEqual(got.lower[m], lo[m], delta=1e-12)
                    self.assertAlmostEqual(got.upper[m], hi[m], delta=1e-12)
                    checked += 1
        self.assertGreater(checked, 300)

    def test_product_bounds_are_tighter_than_without_dependence_information(
        self,
    ) -> None:
        """For two uniforms the positive-dependence band is clearly narrower."""
        n = 60
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        pts = [0.1, 0.25, 0.5]
        anyb = product_dependency_bounds(u, u, pts)
        pq = product_dependency_bounds(u, u, pts, dependence="pqd")
        narrower = 0
        for k, s in enumerate(pts):
            wide = anyb.upper[k] - anyb.lower[k]
            thin = pq.upper[k] - pq.lower[k]
            self.assertLessEqual(thin, wide + REL)
            narrower += thin < wide - 0.05
            exact = s - s * math.log(s)
            self.assertLessEqual(pq.lower[k], exact + REL)
            self.assertGreaterEqual(pq.upper[k], exact - REL)
        self.assertEqual(narrower, len(pts))

    def test_exact_laws_under_quadrant_dependent_couplings(self) -> None:
        """Comonotone, independent and FGM (theta > 0) products lie inside."""
        n = 80
        u = pbox_from_law(Uniform(0.0, 1.0), n)
        pts = [k / 25.0 for k in range(1, 25)]
        pq = product_dependency_bounds(u, u, pts, dependence="pqd")
        for k, s in enumerate(pts):
            laws = [
                math.sqrt(s),  # comonotone, derived here
                s - s * math.log(s),  # independent
                fgm_product_cdf(s, 1.0),
                fgm_product_cdf(s, 0.4),
            ]
            for exact in laws:
                self.assertLessEqual(pq.lower[k], exact + REL, s)
                self.assertGreaterEqual(pq.upper[k], exact - REL, s)

    def test_fgm_product_formula_by_quadrature(self) -> None:
        """The derived FGM product law equals a midpoint quadrature at 1e-8."""
        m = 20000
        for theta in (-1.0, 0.0, 0.7):
            for s in (0.1, 0.5, 0.9):
                # P(UV > s) = int_s^1 int_{s/u}^1 c(u, v) dv du, inner part exact
                total = 0.0
                for i in range(m):
                    uu = s + (1.0 - s) * (i + 0.5) / m
                    v0 = s / uu
                    inner = (1.0 - v0) - theta * (1.0 - 2.0 * uu) * (v0 - v0 * v0)
                    total += inner * (1.0 - s) / m
                self.assertAlmostEqual(
                    1.0 - total, fgm_product_cdf(s, theta), delta=1e-8
                )

    def test_positive_rank_correlation_does_not_imply_quadrant_dependence(
        self,
    ) -> None:
        """A table with Spearman coefficient 0.125 is not positively dependent.

        Three equal atoms per margin and masses ``t / 12``: the correlation of
        the rank scores (the Spearman coefficient for atoms without ties) is
        computed from the table, and the quadrant condition fails.
        """
        t = ((0, 3, 1), (3, 1, 0), (1, 0, 3))
        k, n = 4, 3
        cov = sum(t[i][j] * (i - 1) * (j - 1) for i in range(n) for j in range(n))
        var = sum(k * (i - 1) ** 2 for i in range(n))
        self.assertAlmostEqual(cov / var, 0.125, delta=1e-15)
        self.assertFalse(quadrant_ok(t, k, 1))

    def test_fgm_is_quadrant_dependent_of_the_stated_sign(self) -> None:
        """``C - u v = theta u v (1 - u)(1 - v)`` has the sign of theta."""
        for theta in (-1.0, -0.3, 0.3, 1.0):
            for a in (0.1, 0.5, 0.9):
                for b in (0.2, 0.6):
                    diff = a * b * (1 + theta * (1 - a) * (1 - b)) - a * b
                    self.assertGreaterEqual(theta * diff, -1e-15)

    def test_quotient_exact_laws_under_negative_dependence(self) -> None:
        """Counter-monotone and independent quotients lie in the nqd box."""
        n = 60
        u = pbox_from_law(Uniform(1.0, 2.0), n)
        pts = [0.5 + 1.5 * k / 40.0 for k in range(1, 40)]
        nq = quotient_dependency_bounds(u, u, pts, dependence="nqd")
        for k, z in enumerate(pts):
            counter = (2.0 * z - 1.0) / (1.0 + z)  # Y = 3 - X, derived here
            for exact in (counter, uniform_quotient_cdf(z)):
                self.assertLessEqual(nq.lower[k], exact + REL, z)
                self.assertGreaterEqual(nq.upper[k], exact - REL, z)


class MinMaxTests(unittest.TestCase):
    """Closed-form bounds of the minimum and the maximum (EQ-MEAS-GUM-052)."""

    def test_independent_closed_form_equals_the_pairing_counts(self) -> None:
        """The cdf formulas equal the cell-pair counts exactly."""
        x = PBox((0.1, 0.4, 0.4, 0.9), (0.5, 0.7, 1.1, 1.3))
        y = PBox((0.0, 0.3, 0.8), (0.6, 0.9, 1.5))
        pts = [k / 10.0 for k in range(-2, 18)]
        for op, box in (("min", pbox_minimum(x, y)), ("max", pbox_maximum(x, y))):
            got = minmax_cdf_bounds(x, y, pts, operation=op)
            for k, s in enumerate(pts):
                lo, up = box.cdf_bounds(s)
                self.assertAlmostEqual(got.lower[k], lo, delta=1e-15)
                self.assertAlmostEqual(got.upper[k], up, delta=1e-15)

    def test_extremes_over_couplings_of_discrete_laws(self) -> None:
        """The closed forms equal the enumeration over tables and permutations."""
        xs, ys = [0.5, 1.2, 2.2], [0.8, 1.5, 2.0]
        bx, by = PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys))
        for op, fn in (("min", min), ("max", max)):
            pts = points_around([fn(a, b) for a in xs for b in ys])
            for dep, sign in (("any", 0), ("pqd", 1)):
                got = minmax_cdf_bounds(bx, by, pts, operation=op, dependence=dep)
                lo, hi = table_extremes(xs, ys, fn, pts, (1, 2, 3, 4, 6), sign)
                for m in range(len(pts)):
                    self.assertAlmostEqual(
                        got.lower[m], lo[m], delta=1e-12, msg=(op, dep)
                    )
                    self.assertAlmostEqual(
                        got.upper[m], hi[m], delta=1e-12, msg=(op, dep)
                    )

    def test_uniform_exact_laws(self) -> None:
        """Uniform pair: independent, comonotone and countermonotone laws inside."""
        u = pbox_from_law(Uniform(0.0, 1.0), 100)
        pts = [k / 20.0 for k in range(1, 20)]
        for op in ("min", "max"):
            anyb = minmax_cdf_bounds(u, u, pts, operation=op, dependence="any")
            indep = minmax_cdf_bounds(u, u, pts, operation=op)
            pq = minmax_cdf_bounds(u, u, pts, operation=op, dependence="pqd")
            for k, s in enumerate(pts):
                if op == "min":
                    laws = (1 - (1 - s) ** 2, s, min(1.0, 2 * s))
                else:
                    laws = (s * s, s, max(0.0, 2 * s - 1))
                for exact in laws:
                    self.assertLessEqual(anyb.lower[k], exact + REL)
                    self.assertGreaterEqual(anyb.upper[k], exact - REL)
                self.assertLessEqual(indep.lower[k], laws[0] + REL)
                self.assertGreaterEqual(indep.upper[k], laws[0] - REL)
                for exact in laws[:2]:
                    self.assertLessEqual(pq.lower[k], exact + REL)
                    self.assertGreaterEqual(pq.upper[k], exact - REL)

    def test_errors(self) -> None:
        """Unknown options are refused."""
        u = pbox_from_law(Uniform(0.0, 1.0), 4)
        with self.assertRaises(ValueError):
            minmax_cdf_bounds(u, u, [0.5], operation="median")
        with self.assertRaises(ValueError):
            minmax_cdf_bounds(u, u, [0.5], operation="min", dependence="x")


class SimulatedCopulaTests(unittest.TestCase):
    """Seeded copulas: every empirical distribution function lies inside."""

    SIZE = 20000

    def setUp(self) -> None:
        """Build the marginals, the boxes and the copula list."""
        self.law_x = Uniform(1.0, 2.0)
        self.law_y = Triangular(0.5, 1.0, 1.5)
        self.bx = pbox_from_law(self.law_x, 40)
        self.by = pbox_from_law(self.law_y, 40)
        # (kind, params, class): +1 positive quadrant, -1 negative, 0 none
        self.copulas: list[tuple[str, tuple[float, ...], int]] = [
            ("gauss", (0.8,), 1),
            ("gauss", (0.3,), 1),
            ("gauss", (-0.5,), -1),
            ("gauss", (-0.95,), -1),
            ("fgm", (1.0,), 1),
            ("fgm", (-1.0,), -1),
            ("mix", (0.6, 0.0, 0.4), 1),
            ("mix", (0.0, 0.7, 0.3), -1),
            ("mix", (0.35, 0.35, 0.3), 0),
            ("mix", (0.0, 1.0, 0.0), -1),
        ]
        self.ops: list[tuple[str, Func2, tuple[int, int]]] = [
            ("sum", _sum, (1, 1)),
            ("product", _product, (1, 1)),
            ("quotient", _quotient, (1, -1)),
            ("decay", _decay, (1, -1)),
            ("min", min, (1, 1)),
            ("max", max, (1, 1)),
        ]

    @staticmethod
    def _freq(zs: Sequence[float], pts: Sequence[float]) -> list[float]:
        """Return the empirical distribution function of sorted values.

        Args:
            zs: Sorted values of ``g(X, Y)``.
            pts: Thresholds.

        Returns:
            The frequencies at the thresholds.

        References:
            [EQ-MEAS-GUM-051]. Seeded draws; no equation is an expected value.

        """
        return [bisect_right(zs, s) / len(zs) for s in pts]

    def _sorted_values(
        self, fn: Func2, draws: list[tuple[float, float]]
    ) -> list[float]:
        """Return the sorted values of ``g`` on copula draws.

        Args:
            fn: The function.
            draws: Copula pairs.

        Returns:
            The sorted values.

        References:
            [EQ-MEAS-GUM-051]. Seeded draws; no equation is an expected value.

        """
        return sorted(
            fn(self.law_x.quantile(u), self.law_y.quantile(v)) for u, v in draws
        )

    def test_every_copula_stays_inside_the_dependence_free_bounds(self) -> None:
        """Ten copulas, six operations: no frequency leaves the any-bounds."""
        stream = _stream()
        margins: dict[str, float] = {}
        for ci, (kind, par, _cls) in enumerate(self.copulas):
            draws = draw_copula(kind, par, self.SIZE, stream.child("c", ci))
            for name, fn, dirs in self.ops:
                zs = self._sorted_values(fn, draws)
                pts = [zs[int(q * self.SIZE)] for q in (0.05, 0.2, 0.5, 0.8, 0.95)]
                freq = self._freq(zs, pts)
                box = dependency_bounds(self.bx, self.by, pts, fn, directions=dirs)
                for k, f in enumerate(freq):
                    se = math.sqrt(max(f * (1 - f), 1e-4) / self.SIZE)
                    lo, up = box.lower[k], box.upper[k]
                    self.assertGreaterEqual(f, lo - 4 * se, (kind, par, name, k))
                    self.assertLessEqual(f, up + 4 * se, (kind, par, name, k))
                    if lo > 0.0:
                        margins[name] = min(margins.get(name, 1e9), (f - lo) / se)
                    if up < 1.0:
                        margins[name] = min(margins.get(name, 1e9), (up - f) / se)
        self.assertEqual(set(margins), {n for n, _, _ in self.ops})
        self.assertGreater(min(margins.values()), -4.0)

    def test_quadrant_copulas_stay_inside_the_quadrant_bounds(self) -> None:
        """Copulas of the declared quadrant sign stay inside the tighter boxes."""
        stream = _stream()
        for ci, (kind, par, cls) in enumerate(self.copulas):
            if cls == 0:
                continue
            draws = draw_copula(kind, par, self.SIZE, stream.child("c", ci))
            for name, fn, dirs in self.ops:
                if name in ("min", "max") or (cls > 0) != (dirs[0] * dirs[1] > 0):
                    continue
                zs = self._sorted_values(fn, draws)
                pts = [zs[int(q * self.SIZE)] for q in (0.05, 0.2, 0.5, 0.8, 0.95)]
                freq = self._freq(zs, pts)
                dep = "pqd" if cls > 0 else "nqd"
                box = dependency_bounds(
                    self.bx, self.by, pts, fn, directions=dirs, dependence=dep
                )
                for k, f in enumerate(freq):
                    se = math.sqrt(max(f * (1 - f), 1e-4) / self.SIZE)
                    self.assertGreaterEqual(f, box.lower[k] - 4 * se, (kind, par, name))
                    self.assertLessEqual(f, box.upper[k] + 4 * se, (kind, par, name))

    def test_minmax_bounds_hold_for_every_copula(self) -> None:
        """Minimum and maximum: any-bounds for all, pqd-bounds for positive ones."""
        stream = _stream()
        for ci, (kind, par, cls) in enumerate(self.copulas):
            draws = draw_copula(kind, par, self.SIZE, stream.child("c", ci))
            for op, fn in (("min", min), ("max", max)):
                zs = self._sorted_values(fn, draws)
                pts = [zs[int(q * self.SIZE)] for q in (0.05, 0.3, 0.5, 0.7, 0.95)]
                freq = self._freq(zs, pts)
                deps = ["any"] + (["pqd"] if cls > 0 else [])
                for dep in deps:
                    box = minmax_cdf_bounds(
                        self.bx, self.by, pts, operation=op, dependence=dep
                    )
                    for k, f in enumerate(freq):
                        se = math.sqrt(max(f * (1 - f), 1e-4) / self.SIZE)
                        self.assertGreaterEqual(
                            f, box.lower[k] - 4 * se, (kind, par, op, dep)
                        )
                        self.assertLessEqual(
                            f, box.upper[k] + 4 * se, (kind, par, op, dep)
                        )

    def test_independent_boxes_hold_for_independent_draws(self) -> None:
        """Independent draws stay inside the pairing p-boxes of every operation."""
        stream = _stream().child("indep")
        dx = self.law_x.sample(self.SIZE, seed=stream.child("x"))
        dy = self.law_y.sample(self.SIZE, seed=stream.child("y"))
        for name, fn, dirs in self.ops:
            box = pbox_monotone(self.bx, self.by, fn, directions=dirs, cells=800)
            zs = sorted(fn(a, b) for a, b in zip(dx, dy, strict=True))
            for q in (0.05, 0.2, 0.5, 0.8, 0.95):
                s = zs[int(q * self.SIZE)]
                f = sum(1 for z in zs if z <= s) / self.SIZE
                lo, up = box.cdf_bounds(s)
                se = math.sqrt(max(f * (1 - f), 1e-4) / self.SIZE)
                self.assertGreaterEqual(f, lo - 4 * se, (name, q))
                self.assertLessEqual(f, up + 4 * se, (name, q))

    def test_family_of_shifted_laws_stays_inside_the_quotient_box(self) -> None:
        """Unknown shifts of both inputs: simulated quotients stay inside."""
        xs = [Uniform(1.0, 2.0), Uniform(1.2, 2.2)]
        ys = [Triangular(0.5, 1.0, 1.5), Triangular(0.7, 1.1, 1.7)]
        box = pbox_quotient(pbox_envelope(xs, 40), pbox_envelope(ys, 40), cells=400)
        stream = _stream().child("family")
        for ix, lx in enumerate(xs):
            for iy, ly in enumerate(ys):
                dx = lx.sample(self.SIZE, seed=stream.child("x", ix, iy))
                dy = ly.sample(self.SIZE, seed=stream.child("y", ix, iy))
                zs = sorted(a / b for a, b in zip(dx, dy, strict=True))
                for q in (0.05, 0.3, 0.5, 0.7, 0.95):
                    s = zs[int(q * self.SIZE)]
                    f = sum(1 for z in zs if z <= s) / self.SIZE
                    lo, up = box.cdf_bounds(s)
                    se = math.sqrt(max(f * (1 - f), 1e-4) / self.SIZE)
                    self.assertGreaterEqual(f, lo - 4 * se, (ix, iy, q))
                    self.assertLessEqual(f, up + 4 * se, (ix, iy, q))


if __name__ == "__main__":
    unittest.main()
