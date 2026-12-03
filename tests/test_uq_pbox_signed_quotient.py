"""Tests for dependence-free bounds of a quotient with a sign-changing numerator.

The roadmap stores no fixture for this operation, so no identifier starts
with ``FX-``. The oracles are:

* the existing dependence-free quotient bounds for a nonnegative numerator,
  :func:`probstat.uq.quotient_dependency_bounds` (finite ends) and
  :func:`probstat.uq.quotient_dependency_free_bounds` (infinite ends), which
  use a different decomposition of the event (pairs of cell ends of
  ``X / Y``) and must agree with the new bounds;
* the independent quotient of :func:`probstat.uq.pbox_quotient_infinite`
  (any-sign numerator), which must lie inside the new bounds;
* seeded samples of the pair ``(X, Y)`` under independence, the comonotone and
  the countermonotone copula, Gaussian copulas with ``rho`` in
  ``{-0.9, 0, 0.9}`` and a seeded shuffle of min, compared within 4.5
  binomial standard errors. A simulation is never an expected value;
* brute force written in this file: the minimum and the maximum of
  ``P(X / Y <= z)`` over every permutation (every coupling of two laws of
  ``n`` equally likely atoms, by the Birkhoff-von Neumann theorem), and the
  probability of the explicit extremal couplings of
  :func:`probstat.uq.signed_quotient_extremal_coupling`;
* exact point masses.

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
from statistics import NormalDist

from probstat.distributions import Exponential, Normal, Uniform
from probstat.uq import (
    PBox,
    pbox_envelope,
    pbox_from_law,
    pbox_from_quantile_bounds,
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
        self.assertEqual((new.lower[0], new.upper[0]), x.cdf_bounds(0.0))
        self.assertEqual(new.lower[0], old.lower[0])
        self.assertLess(new.upper[0], old.upper[0])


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
        self.assertEqual((b.lower[0], b.upper[0]), x.cdf_bounds(0.0))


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
                vals = [
                    sum(1 for i in range(6) if xs[i] / ys[p[i]] <= z) / 6
                    for p in itertools.permutations(range(6))
                ]
                self.assertTrue(_close(min(vals), b.lower[k]), msg=f"lower {z}")
                self.assertTrue(_close(max(vals), b.upper[k]), msg=f"upper {z}")
                checked += 1
        self.assertEqual(checked, 64)

    def test_explicit_couplings_attain_both_bounds(self) -> None:
        """The constructed couplings have exactly the bound as probability."""
        rng = random.Random(3)
        built = 0
        for n, m in ((12, 9), (7, 7), (10, 4), (5, 8)):
            xs = sorted(rng.gauss(0.3, 1.0) for _ in range(n))
            ys = sorted(1.0 + rng.expovariate(1.0) for _ in range(m))
            x, y = PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys))
            zs = [-2.1, -0.9, -0.3, 0.07, 0.2, 0.45, 0.9, 1.6, 3.0]
            b = signed_quotient_cdf_bounds(x, y, zs)
            for k, z in enumerate(zs):
                for which, value in (("lower", b.lower[k]), ("upper", b.upper[k])):
                    c = signed_quotient_extremal_coupling(xs, ys, z, bound=which)
                    self.assertTrue(_close(c.probability, value), msg=f"{which} {z}")
                    # the coupling has the right marginals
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
        self.assertGreater(built, 40)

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
    """Point masses give the exact quotient."""

    def test_point_masses_give_indicator(self) -> None:
        """Both marginals point masses: bounds are the indicator of ``x0/y0 <= z``."""
        for x0, y0 in ((3.0, 2.0), (-3.0, 2.0), (0.0, 5.0), (-1.0, 0.5), (2.5, 0.5)):
            x = PBox((x0,) * 4, (x0,) * 4)
            y = PBox((y0,) * 3, (y0,) * 3)
            q = x0 / y0
            grid = [q - 1.0, q - 1e-3, q, q + 1e-3, q + 1.0, 0.0, 1.5, -1.5]
            b = signed_quotient_cdf_bounds(x, y, grid)
            for k, z in enumerate(grid):
                want = 1.0 if q <= z else 0.0
                got = (b.lower[k], b.upper[k])
                self.assertEqual(got, (want, want), msg=f"{x0} {y0} {z}")

    def test_point_numerator_gives_exact_law_of_the_ratio(self) -> None:
        """A point-mass numerator leaves no dependence: bounds are equal."""
        ys = [1.1, 1.4, 2.0, 2.2, 3.7, 5.3]
        y = PBox(tuple(ys), tuple(ys))
        for x0 in (-2.0, 0.0, 0.9):
            x = PBox((x0,) * 5, (x0,) * 5)
            grid = [-3.0, -1.0, -0.1, 0.0, 0.2, 0.43, 0.7, 1.9]
            b = signed_quotient_cdf_bounds(x, y, grid)
            for k, z in enumerate(grid):
                want = sum(1 for v in ys if x0 / v <= z) / len(ys)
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
