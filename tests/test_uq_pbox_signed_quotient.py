"""Tests for dependence-free bounds of a quotient with a sign-changing numerator.

The roadmap stores no fixture for this operation, so no identifier starts
with ``FX-``. The oracles are:

* the existing dependence-free quotient bounds for a nonnegative numerator,
  :func:`uncertis.uq.quotient_dependency_bounds` (finite ends) and
  :func:`uncertis.uq.quotient_dependency_free_bounds` (infinite ends), which
  use a different decomposition of the event (pairs of cell ends of
  ``X / Y``) and must agree with the new bounds;
* the independent quotient of :func:`uncertis.uq.pbox_quotient_infinite`
  (any-sign numerator), which must lie inside the new bounds;
* seeded samples of the pair ``(X, Y)`` under independence, the comonotone and
  the countermonotone copula, Gaussian copulas with ``rho`` in
  ``{-0.9, 0, 0.9}`` and a seeded shuffle of min, compared within 4.5
  binomial standard errors. A simulation is never an expected value;
* brute force written in this file: the minimum and the maximum of
  ``P(X / Y <= z)`` over every permutation (every coupling of two laws of
  ``n`` equally likely atoms, by the Birkhoff-von Neumann theorem), and for
  any atom counts a maximum bipartite matching on ``lcm(n, m)`` sub-atoms
  with the event decided by ``Fraction`` comparisons, against which both the
  bounds and the exact probability of the explicit extremal couplings of
  :func:`uncertis.uq.signed_quotient_extremal_coupling` are compared, also at
  thresholds one ulp from a ratio of two atoms;
* exact point masses, at representable and at inexact quotients.

References:
    [EQ-MEAS-GUM-120], [EQ-MEAS-GUM-121], [EQ-MEAS-GUM-045],
    [EQ-MEAS-GUM-081], [EQ-MEAS-GUM-083].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from bisect import bisect_right
from fractions import Fraction
from statistics import NormalDist

from uncertis.stats.distributions import Exponential, Normal, Uniform
from uncertis.uq import (
    PBox,
    frechet_cdf_bounds,
    pbox_envelope,
    pbox_from_law,
    pbox_from_quantile_bounds,
    pbox_negate,
    pbox_quotient_infinite,
    quotient_dependency_bounds,
    quotient_dependency_free_bounds,
    signed_quotient_cdf_bounds,
    signed_quotient_extremal_coupling,
)

REL = 1e-12
Z_GRID = (-2.0, -0.5, -0.1, 0.0, 0.1, 0.3, 0.6, 1.0, 2.0, 4.0)


def _y_quantile(p: float) -> float:
    """Return the quantile of ``1 + Exponential(1)`` (``+inf`` at 1).

    Args:
        p: Level in ``[0, 1]``.

    Returns:
        The quantile.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    return math.inf if p >= 1.0 else 1.0 - math.log(1.0 - p)


def _y_box(n: int) -> PBox:
    """Return the p-box of ``1 + Exponential(1)`` with ``n`` cells.

    Args:
        n: Number of cells.

    Returns:
        The p-box, first left end 1 and last right end ``+inf``.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    return pbox_from_quantile_bounds(_y_quantile, _y_quantile, n)


def _close(a: float, b: float) -> bool:
    """Return whether two numbers agree at relative 1e-12 (absolute 1e-12).

    Args:
        a: First number.
        b: Second number.

    Returns:
        ``True`` when they agree.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    return abs(a - b) <= REL * max(1.0, abs(a), abs(b))


def _event(x: float, y: float, z: float) -> bool:
    """Decide ``x / y <= z`` for ``y > 0`` exactly on the float values.

    Args:
        x: Numerator value.
        y: Positive divisor value.
        z: Threshold.

    Returns:
        ``True`` if ``x <= z y`` in rational arithmetic.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    return Fraction(x) <= Fraction(z) * Fraction(y)


def _max_matching(adj: list[list[int]], right: int) -> int:
    """Return the size of a maximum bipartite matching (augmenting paths).

    Args:
        adj: ``adj[i]`` lists the right vertices joined to left vertex ``i``.
        right: Number of right vertices.

    Returns:
        The matching size.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    match = [-1] * right

    def try_vertex(u: int, seen: list[bool]) -> bool:
        """Find an augmenting path from the left vertex ``u``.

        Args:
            u: Left vertex.
            seen: Right vertices already tried in this search.

        Returns:
            ``True`` if the matching grew.

        References:
            No mathematical equation is evaluated in the library; test oracle.

        """
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match[v] < 0 or try_vertex(match[v], seen):
                    match[v] = u
                    return True
        return False

    return sum(1 for u in range(len(adj)) if try_vertex(u, [False] * right))


def _exact_range(
    xs: list[float], ys: list[float], z: float
) -> tuple[Fraction, Fraction]:
    """Return the exact minimum and maximum of ``P(X / Y <= z)`` over couplings.

    The laws have equal-weight atoms. With ``N = lcm(n, m)`` sub-atoms a
    coupling is a perfect matching of the complete bipartite graph, so the
    maximum is the largest matching inside the event graph and the minimum is
    ``(N - largest matching inside the complement) / N``.

    Args:
        xs: Atoms of the numerator.
        ys: Positive atoms of the divisor.
        z: Threshold.

    Returns:
        ``(minimum, maximum)`` as fractions.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    n, m = len(xs), len(ys)
    big = n * m // math.gcd(n, m)
    left = [xs[k // (big // n)] for k in range(big)]
    right = [ys[k // (big // m)] for k in range(big)]
    inside = [[j for j in range(big) if _event(a, right[j], z)] for a in left]
    outside = [[j for j in range(big) if not _event(a, right[j], z)] for a in left]
    top = _max_matching(inside, big)
    low = big - _max_matching(outside, big)
    return Fraction(low, big), Fraction(top, big)


def _exact_probability(pairs: tuple[tuple[float, float], ...], z: float) -> Fraction:
    """Return the exact fraction of pairs with ``x / y <= z``.

    Args:
        pairs: Equally likely pairs.
        z: Threshold.

    Returns:
        The fraction.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    return Fraction(sum(1 for a, b in pairs if _event(a, b, z)), len(pairs))


class NonnegativeNumeratorTests(unittest.TestCase):
    """The new bounds equal the existing routes when ``X >= 0``."""

    def test_equals_quotient_dependency_bounds_finite(self) -> None:
        """Finite ends and ``X >= 0``: equal to ``quotient_dependency_bounds``."""
        x = pbox_envelope([Uniform(0.0, 2.0), Uniform(0.2, 2.6)], 9)
        y = pbox_envelope([Uniform(1.0, 3.0), Uniform(1.3, 2.9)], 7)
        grid = [-1.0, 0.0, 0.013, 0.07, 0.21, 0.4, 0.5, 0.77, 1.1, 1.9, 2.3, 5.0]
        new = signed_quotient_cdf_bounds(x, y, grid)
        old = quotient_dependency_bounds(x, y, grid)
        for k, z in enumerate(grid):
            self.assertTrue(_close(new.lower[k], old.lower[k]), msg=f"lower {z}")
            self.assertTrue(_close(new.upper[k], old.upper[k]), msg=f"upper {z}")

    def test_equals_quotient_dependency_free_bounds_infinite(self) -> None:
        """Infinite ends and ``X >= 0``: equal to the infinite-end route."""
        x = pbox_envelope([Exponential(0.8), Exponential(1.3)], 8)
        y = _y_box(6)
        grid = [-0.3, 0.05, 0.19, 0.33, 0.8, 1.4, 2.9, 7.3]
        new = signed_quotient_cdf_bounds(x, y, grid)
        old = quotient_dependency_free_bounds(x, y, grid)
        for k, z in enumerate(grid):
            self.assertTrue(_close(new.lower[k], old.lower[k]), msg=f"lower {z}")
            self.assertTrue(_close(new.upper[k], old.upper[k]), msg=f"upper {z}")

    def test_zero_threshold_with_unbounded_divisor_is_sharper(self) -> None:
        """At ``z = 0`` the new upper bound is the exact ``P(X <= 0)`` bound.

        With a divisor that reaches ``+inf`` it is below the infinite-end
        route, whose cell ratio ``a / inf = 0`` closes the strict inequality.
        """
        x = pbox_envelope([Exponential(0.8), Exponential(1.3)], 8)
        y = _y_box(6)
        new = signed_quotient_cdf_bounds(x, y, [0.0])
        old = quotient_dependency_free_bounds(x, y, [0.0])
        # Only the first left end of the exponential envelope is 0 and every
        # right end is positive, so P(X <= 0) lies between 0 and 1/8.
        self.assertEqual((new.lower[0], new.upper[0]), (0.0, 1.0 / 8.0))
        self.assertEqual(new.lower[0], old.lower[0])
        self.assertLess(new.upper[0], old.upper[0])


def _float_route(x: PBox, y: PBox, z: float) -> tuple[float, float]:
    """Bound ``P(X / Y <= z)`` by the float routine of ``interval_pbox``.

    The scaled divisor ends are always moved one float outward, so the result
    is a valid (possibly wider) bound that the exact bounds must lie inside.

    Args:
        x: P-box of ``X``.
        y: P-box of the positive divisor.
        z: Nonzero threshold.

    Returns:
        ``(lower, upper)`` from ``frechet_cdf_bounds(operation="sum")``.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    c = abs(z)
    lo = tuple(math.nextafter(c * v, 0.0) for v in y.lower)
    hi = tuple(v if math.isinf(v) else math.nextafter(c * v, math.inf) for v in y.upper)
    scaled = PBox(lo, hi)
    b = frechet_cdf_bounds(x, pbox_negate(scaled) if z > 0 else scaled, [0.0])
    return b.lower[0], b.upper[0]


class FloatRouteTests(unittest.TestCase):
    """The exact bounds lie inside the outward-rounded float routine's."""

    def test_inside_the_float_route_and_equal_away_from_ties(self) -> None:
        """Random thresholds: equal; near-tie thresholds: inside."""
        rng = random.Random(5)
        generic = ties = 0
        for n_x, n_y in ((8, 6), (9, 9), (5, 11)):
            x = pbox_envelope([Normal(-0.4, 0.9), Normal(0.5, 1.2)], n_x)
            y = _y_box(n_y)
            for _ in range(40):
                z = rng.uniform(-3.0, 3.0)
                new = signed_quotient_cdf_bounds(x, y, [z])
                old = _float_route(x, y, z)
                self.assertTrue(_close(new.lower[0], old[0]), msg=f"lower {z}")
                self.assertTrue(_close(new.upper[0], old[1]), msg=f"upper {z}")
                generic += 1
            xs = [e for e in x.upper if math.isfinite(e)]
            ys = [e for e in y.lower]
            for a in xs:
                for b in ys:
                    for z in (a / b, math.nextafter(a / b, math.inf)):
                        if z == 0.0:
                            continue
                        new = signed_quotient_cdf_bounds(x, y, [z])
                        old = _float_route(x, y, z)
                        self.assertGreaterEqual(new.lower[0], old[0] - REL)
                        self.assertLessEqual(new.upper[0], old[1] + REL)
                        ties += 1
        self.assertEqual(generic, 120)
        self.assertGreater(ties, 100)


class IndependentInsideTests(unittest.TestCase):
    """The independent quotient of any-sign numerators lies inside the bounds."""

    def test_independent_quotient_inside(self) -> None:
        """``pbox_quotient_infinite`` bounds lie inside the new bounds."""
        x = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 12)
        y = _y_box(10)
        grid = [z for z in Z_GRID if z != 0.0]
        ind = pbox_quotient_infinite(x, y).cdf_table(grid)
        dep = signed_quotient_cdf_bounds(x, y, grid)
        for k, z in enumerate(grid):
            self.assertGreaterEqual(ind.lower[k], dep.lower[k] - REL, msg=f"{z}")
            self.assertLessEqual(ind.upper[k], dep.upper[k] + REL, msg=f"{z}")
        self.assertTrue(any(dep.lower[k] < ind.lower[k] - 1e-3 for k in range(9)))
        # z = 0: the independent route closes a / inf = 0, the new bound is exact
        i0 = pbox_quotient_infinite(x, y).cdf_table([0.0])
        d0 = signed_quotient_cdf_bounds(x, y, [0.0])
        self.assertEqual(i0.lower[0], d0.lower[0])
        self.assertGreater(i0.upper[0], d0.upper[0])

    def test_bounds_nondecreasing_in_threshold(self) -> None:
        """Both bounds are nondecreasing in ``z`` (nested events)."""
        x = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 15)
        y = _y_box(11)
        grid = [-3.0 + 0.1 * i for i in range(80)]
        b = signed_quotient_cdf_bounds(x, y, grid)
        for k in range(1, len(grid)):
            self.assertGreaterEqual(b.lower[k], b.lower[k - 1] - REL)
            self.assertGreaterEqual(b.upper[k], b.upper[k - 1] - REL)
        for lo, up in zip(b.lower, b.upper, strict=True):
            self.assertLessEqual(lo, up + REL)

    def test_zero_threshold_is_the_marginal(self) -> None:
        """``P(X / Y <= 0) = P(X <= 0)`` whatever the dependence."""
        x = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 12)
        b = signed_quotient_cdf_bounds(x, _y_box(5), [0.0])
        # The 12-cell envelope bounds F by floor(12 F_lo) / 12 and
        # (floor(12 F_up) + 1) / 12 (pbox_from_quantile_bounds), with F_lo and
        # F_up the smaller and larger of the two normal distribution
        # functions at 0 (computed here with statistics.NormalDist).
        f1 = NormalDist(-0.5, 0.8).cdf(0.0)
        f2 = NormalDist(0.4, 1.3).cdf(0.0)
        want = (
            math.floor(12 * min(f1, f2)) / 12,
            (math.floor(12 * max(f1, f2)) + 1) / 12,
        )
        self.assertEqual((b.lower[0], b.upper[0]), want)
        # a hand count: atoms -1, 0, 2, 3 have P(X <= 0) = 1/2 and no
        # dependence changes it
        atoms = (-1.0, 0.0, 2.0, 3.0)
        pt = signed_quotient_cdf_bounds(
            PBox(atoms, atoms), PBox((1.0, 2.0), (1.0, 2.0)), [0.0]
        )
        self.assertEqual((pt.lower[0], pt.upper[0]), (0.5, 0.5))

    def test_jump_at_zero_when_the_divisor_reaches_infinity(self) -> None:
        """The bounds are nondecreasing but jump at ``z = 0`` for a divisor to ``+inf``.

        The last divisor cell may lie arbitrarily far out, so for ``z`` just
        above 0 the upper bound exceeds ``P(X <= 0)`` and just below 0 the
        lower bound is below it (12 and 10 cells).
        """
        x = pbox_envelope([Normal(-0.5, 0.8), Normal(0.4, 1.3)], 12)
        b = signed_quotient_cdf_bounds(x, _y_box(10), [-1e-300, 0.0, 1e-300])
        self.assertLess(b.lower[0], b.lower[1])
        self.assertLess(b.upper[1], b.upper[2])
        self.assertLessEqual(b.lower[1], b.lower[2])
        self.assertLessEqual(b.upper[0], b.upper[1])
        self.assertAlmostEqual(b.lower[0], 28.0 / 120.0, places=12)
        self.assertAlmostEqual(b.upper[2], 0.85, places=12)


def _sample_pairs(
    kind: str, count: int, rng: random.Random
) -> list[tuple[float, float]]:
    """Return seeded uniform pairs ``(u, v)`` of one copula.

    Args:
        kind: ``"indep"``, ``"como"``, ``"counter"``, ``"gauss:<rho>"`` or
            ``"shuffle:<k>"``.
        count: Number of pairs.
        rng: Seeded generator.

    Returns:
        The pairs of uniform levels.

    References:
        No mathematical equation is evaluated in the library; test oracle.

    """
    nd = NormalDist()
    out: list[tuple[float, float]] = []
    if kind.startswith("shuffle"):
        k = int(kind.split(":")[1])
        perm = list(range(k))
        rng.shuffle(perm)
        for _ in range(count):
            u = rng.random()
            i = min(int(u * k), k - 1)
            out.append((u, (perm[i] + (u * k - i)) / k))
        return out
    rho = float(kind.split(":")[1]) if kind.startswith("gauss") else 0.0
    s = math.sqrt(1.0 - rho * rho)
    for _ in range(count):
        if kind == "como":
            u = rng.random()
            out.append((u, u))
        elif kind == "counter":
            u = rng.random()
            out.append((u, 1.0 - u))
        elif kind == "indep":
            out.append((rng.random(), rng.random()))
        else:
            a, b = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
            out.append((nd.cdf(a), nd.cdf(rho * a + s * b)))
    return out


class CopulaSimulationTests(unittest.TestCase):
    """Every simulated copula gives a quotient law inside the bounds."""

    def test_copulas_inside_bounds_within_mcse(self) -> None:
        """Seeded samples of ``X / Y`` stay inside the bounds, 4.5 SE slack."""
        n_box, count = 120, 30_000
        x_box = pbox_from_law(Normal(0.4, 1.0), n_box)
        y_box = _y_box(n_box)
        bounds = signed_quotient_cdf_bounds(x_box, y_box, Z_GRID)
        nd = NormalDist(0.4, 1.0)
        kinds = [
            "indep",
            "como",
            "counter",
            "gauss:-0.9",
            "gauss:0",
            "gauss:0.9",
            "shuffle:9",
        ]
        rng = random.Random(20261203)
        reach = 0.0
        for kind in kinds:
            ratios = sorted(
                nd.inv_cdf(min(max(u, 1e-300), 1.0 - 1e-16))
                / _y_quantile(min(max(v, 1e-300), 1.0 - 1e-16))
                for u, v in _sample_pairs(kind, count, rng)
            )
            for k, z in enumerate(Z_GRID):
                p = bisect_right(ratios, z) / count
                se = math.sqrt(max(p * (1.0 - p), 1.0 / count) / count)
                tag = f"{kind} {z}"
                self.assertGreaterEqual(p, bounds.lower[k] - 4.5 * se, msg=tag)
                self.assertLessEqual(p, bounds.upper[k] + 4.5 * se, msg=tag)
                reach = max(reach, bounds.upper[k] - bounds.lower[k])
        widths = [u - lo for lo, u in zip(bounds.lower, bounds.upper, strict=True)]
        self.assertLess(min(widths), 0.5)
        self.assertGreater(reach, 0.0)


class SharpnessTests(unittest.TestCase):
    """Attainment of the bounds by explicit and by enumerated couplings."""

    @staticmethod
    def _atoms(rng: random.Random, n: int) -> tuple[list[float], list[float]]:
        """Return generic atoms of a sign-changing ``X`` and a positive ``Y``.

        Args:
            rng: Seeded generator.
            n: Number of atoms of each.

        Returns:
            The sorted atom lists.

        References:
            No mathematical equation is evaluated in the library; test oracle.

        """
        xs = sorted(rng.gauss(0.3, 1.0) for _ in range(n))
        ys = sorted(1.0 + rng.expovariate(1.0) for _ in range(n))
        return xs, ys

    def test_bounds_equal_min_and_max_over_all_permutations(self) -> None:
        """For ``n`` equal atoms each bound equals the extreme over permutations."""
        rng = random.Random(11)
        zs = (-1.7, -0.6, -0.1, 0.0, 0.05, 0.3, 0.8, 1.9)
        checked = 0
        for _ in range(8):
            xs, ys = self._atoms(rng, 6)
            x, y = PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys))
            b = signed_quotient_cdf_bounds(x, y, zs)
            for k, z in enumerate(zs):
                ok = [[_event(xs[i], ys[j], z) for j in range(6)] for i in range(6)]
                vals = [
                    sum(1 for i in range(6) if ok[i][p[i]]) / 6
                    for p in itertools.permutations(range(6))
                ]
                self.assertTrue(_close(min(vals), b.lower[k]), msg=f"lower {z}")
                self.assertTrue(_close(max(vals), b.upper[k]), msg=f"upper {z}")
                checked += 1
        self.assertEqual(checked, 64)

    def test_explicit_couplings_attain_both_bounds(self) -> None:
        """Couplings recounted exactly equal the bound and an independent optimum.

        The independent optimum is the maximum bipartite matching of
        ``_exact_range`` on ``lcm(n, m)`` sub-atoms, which exists for every
        pair of atom counts.
        """
        rng = random.Random(3)
        built = 0
        for n, m in ((12, 9), (7, 7), (10, 4), (5, 8)):
            xs = sorted(rng.gauss(0.3, 1.0) for _ in range(n))
            ys = sorted(1.0 + rng.expovariate(1.0) for _ in range(m))
            x, y = PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys))
            zs = [-2.1, -0.9, -0.3, 0.07, 0.2, 0.45, 0.9, 1.6, 3.0]
            b = signed_quotient_cdf_bounds(x, y, zs)
            for k, z in enumerate(zs):
                low, top = _exact_range(xs, ys, z)
                self.assertTrue(_close(b.lower[k], float(low)), msg=f"lower {z}")
                self.assertTrue(_close(b.upper[k], float(top)), msg=f"upper {z}")
                for which, value in (("lower", low), ("upper", top)):
                    c = signed_quotient_extremal_coupling(xs, ys, z, bound=which)
                    self.assertEqual(_exact_probability(c.pairs, z), value)
                    self.assertTrue(_close(c.probability, float(value)))
                    big = len(c.pairs)
                    self.assertEqual(
                        sorted(a for a, _ in c.pairs),
                        sorted(v for v in xs for _ in range(big // n)),
                    )
                    self.assertEqual(
                        sorted(b2 for _, b2 in c.pairs),
                        sorted(v for v in ys for _ in range(big // m)),
                    )
                    built += 1
        self.assertEqual(built, 72)

    def test_near_tie_thresholds_are_exact(self) -> None:
        """Thresholds within an ulp of a ratio of two ends give the exact range.

        Atoms are rounded to 0.01 so that ratios repeat, the thresholds are
        the float ratios ``x_i / y_j`` and their float neighbours, and bounds
        and couplings are compared with the exact optimum of ``_exact_range``
        (Fraction comparisons and a maximum matching, both written here).
        """
        rng = random.Random(2026)
        cases = 0
        for _ in range(5):
            xs = sorted(round(rng.gauss(0.2, 1.0), 2) for _ in range(6))
            ys = sorted(round(1.0 + rng.expovariate(0.8), 2) for _ in range(4))
            ratios = sorted({a / b for a in xs for b in ys})
            zs = []
            for r in ratios[:: max(1, len(ratios) // 4)]:
                if r != 0.0:
                    zs += [r, math.nextafter(r, math.inf), math.nextafter(r, -math.inf)]
            x, y = PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys))
            b = signed_quotient_cdf_bounds(x, y, zs)
            for k, z in enumerate(zs):
                low, top = _exact_range(xs, ys, z)
                self.assertTrue(_close(b.lower[k], float(low)), msg=f"lower {z!r}")
                self.assertTrue(_close(b.upper[k], float(top)), msg=f"upper {z!r}")
                for which, value in (("lower", low), ("upper", top)):
                    c = signed_quotient_extremal_coupling(xs, ys, z, bound=which)
                    self.assertEqual(
                        _exact_probability(c.pairs, z), value, msg=f"{which} {z!r}"
                    )
                    self.assertTrue(_close(c.probability, float(value)))
                cases += 1
        self.assertGreaterEqual(cases, 50)

    def test_pbox_bounds_enclose_attained_within_two_over_n(self) -> None:
        """Continuous marginals: p-box bounds enclose the discretised ones.

        The ``n`` atoms are the quantiles at ``(i + 1/2) / n``; each lies in
        its cell, so the discrete laws lie inside the p-boxes and the bounds
        enclose the attained values, by at most ``2 / n`` (each distribution
        function of a cell-based p-box differs from the discrete one by at
        most ``1 / n`` and the Frechet bounds are 1-Lipschitz in each).
        """
        n = 60
        x_box = pbox_from_law(Normal(0.4, 1.0), n)
        y_box = _y_box(n)
        xs = [NormalDist(0.4, 1.0).inv_cdf((i + 0.5) / n) for i in range(n)]
        ys = [_y_quantile((i + 0.5) / n) for i in range(n)]
        zs = [-1.5, -0.4, 0.15, 0.5, 1.2, 2.5]
        b = signed_quotient_cdf_bounds(x_box, y_box, zs)
        for k, z in enumerate(zs):
            lo = signed_quotient_extremal_coupling(xs, ys, z, bound="lower")
            up = signed_quotient_extremal_coupling(xs, ys, z, bound="upper")
            self.assertLessEqual(b.lower[k], lo.probability + REL)
            self.assertLessEqual(lo.probability - b.lower[k], 2.0 / n + REL)
            self.assertGreaterEqual(b.upper[k], up.probability - REL)
            self.assertLessEqual(b.upper[k] - up.probability, 2.0 / n + REL)


class DegenerateTests(unittest.TestCase):
    """Point masses give the exact quotient, at exact and at inexact ties."""

    def test_point_masses_give_indicator(self) -> None:
        """Both marginals point masses with exactly representable quotients."""
        for x0, y0 in ((3.0, 2.0), (-3.0, 2.0), (0.0, 5.0), (-1.0, 0.5), (2.5, 0.5)):
            x = PBox((x0,) * 4, (x0,) * 4)
            y = PBox((y0,) * 3, (y0,) * 3)
            q = x0 / y0
            grid = [q - 1.0, q - 1e-3, q, q + 1e-3, q + 1.0, 0.0, 1.5, -1.5]
            b = signed_quotient_cdf_bounds(x, y, grid)
            for k, z in enumerate(grid):
                want = 1.0 if _event(x0, y0, z) else 0.0
                got = (b.lower[k], b.upper[k])
                self.assertEqual(got, (want, want), msg=f"{x0} {y0} {z}")

    def test_point_masses_at_inexact_ties(self) -> None:
        """Quotients that are not floats: ``z = x0 / y0`` and its neighbours.

        The indicator is decided with exact rational arithmetic on the float
        values (``1.0 / 3.0`` is below 1/3, so ``1 <= (1.0 / 3.0) 3`` is
        false), and the bounds are equal to it, not widened to ``(0, 1)``.
        """
        checked = 0
        false_at_tie = 0
        for x0 in (1.0, 0.1, 0.5, 1.7, 2.9, -0.1, -1.3):
            for y0 in (0.3, 0.7, 1.1, 3.0, 7.0):
                x = PBox((x0,) * 3, (x0,) * 3)
                y = PBox((y0,) * 2, (y0,) * 2)
                q = x0 / y0
                grid = [q, math.nextafter(q, math.inf), math.nextafter(q, -math.inf)]
                b = signed_quotient_cdf_bounds(x, y, grid)
                for k, z in enumerate(grid):
                    want = 1.0 if _event(x0, y0, z) else 0.0
                    got = (b.lower[k], b.upper[k])
                    self.assertEqual(got, (want, want), msg=f"{x0} {y0} {z!r}")
                    checked += 1
                    false_at_tie += k == 0 and want == 0.0
        self.assertEqual(checked, 105)
        self.assertGreater(false_at_tie, 0)
        b = signed_quotient_cdf_bounds(
            PBox((1.0,), (1.0,)), PBox((3.0,), (3.0,)), [1.0 / 3.0]
        )
        self.assertEqual((b.lower[0], b.upper[0]), (0.0, 0.0))

    def test_point_numerator_gives_exact_law_of_the_ratio(self) -> None:
        """A point-mass numerator leaves no dependence: bounds are equal."""
        ys = [1.1, 1.4, 2.0, 2.2, 3.7, 5.3]
        y = PBox(tuple(ys), tuple(ys))
        for x0 in (-2.0, 0.0, 0.9):
            x = PBox((x0,) * 5, (x0,) * 5)
            grid = [-3.0, -1.0, -0.1, 0.0, 0.2, 0.43, 0.7, 1.9]
            b = signed_quotient_cdf_bounds(x, y, grid)
            for k, z in enumerate(grid):
                want = sum(1 for v in ys if _event(x0, v, z)) / len(ys)
                self.assertTrue(_close(b.lower[k], want), msg=f"{x0} {z}")
                self.assertTrue(_close(b.upper[k], want), msg=f"{x0} {z}")


class RefusalTests(unittest.TestCase):
    """Divisors whose support reaches zero and bad thresholds are refused."""

    def setUp(self) -> None:
        """Build a numerator box."""
        self.x = pbox_from_law(Normal(0.0, 1.0), 6)

    def test_divisor_reaching_zero_is_refused(self) -> None:
        """A first left end of zero, below zero or a lognormal-type box fails."""
        for lower in (0.0, -0.5):
            y = PBox((lower, 1.0), (2.0, 3.0))
            with self.assertRaisesRegex(ValueError, "support reaches zero"):
                signed_quotient_cdf_bounds(self.x, y, [0.5])
        y0 = pbox_from_law(Exponential(1.0), 5)
        with self.assertRaisesRegex(ValueError, "support reaches zero"):
            signed_quotient_cdf_bounds(self.x, y0, [0.5])

    def test_infinite_divisor_cell_and_bad_thresholds_are_refused(self) -> None:
        """A divisor at ``+inf`` and a non-finite threshold fail."""
        y = PBox((1.0, math.inf), (2.0, math.inf))
        with self.assertRaisesRegex(ValueError, "concentrated at"):
            signed_quotient_cdf_bounds(self.x, y, [0.5])
        good = PBox((1.0, 2.0), (1.5, 2.5))
        for z in (math.nan, math.inf, -math.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                signed_quotient_cdf_bounds(self.x, good, [z])

    def test_coupling_refusals(self) -> None:
        """Coupling construction refuses z = 0, bad bound names and bad atoms."""
        xs, ys = [-1.0, 0.5, 2.0], [1.0, 2.0]
        with self.assertRaises(ValueError):
            signed_quotient_extremal_coupling(xs, ys, 0.0, bound="lower")
        with self.assertRaises(ValueError):
            signed_quotient_extremal_coupling(xs, ys, 1.0, bound="middle")
        with self.assertRaises(ValueError):
            signed_quotient_extremal_coupling(xs, [0.0, 1.0], 1.0, bound="lower")
        with self.assertRaises(ValueError):
            signed_quotient_extremal_coupling([], ys, 1.0, bound="lower")


if __name__ == "__main__":
    unittest.main()
