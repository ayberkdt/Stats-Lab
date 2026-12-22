"""Overflow at the edge of the double range must end in a truthful outcome.

Three routines that used to raise an undocumented exception, or to name the
wrong reason, when a quantity left the double range:

* ``minimize_bfgs`` with a difference gradient of a very large (or very
  small) objective;
* ``dot`` when a partial sum of the products overflows although the exact
  inner product is representable (or is not representable at all);
* the Riemannian trust-region and L-BFGS solvers that consume ``dot``.

The expected values come from outside the code under test: exact rational
arithmetic (``fractions.Fraction``) for the inner product, the closed form
``f(x) = s (x - 1)**2`` with minimiser ``x = 1`` for the optimizer, and the
documented stop reasons for the manifold solvers.

References:
    [REF-GOLUB-VANLOAN-2013, Section 1.1], [REF-NOCEDAL-WRIGHT-2006,
    Section 8.1]. Each case names the closed form it checks.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from operator import mul
from unittest import mock

from uncertis.numerics.linalg.dense import dot
from uncertis.numerics.optimize.manifold import lbfgs as manifold_lbfgs
from uncertis.numerics.optimize.manifold.embedded import EuclideanSpace, Sphere
from uncertis.numerics.optimize.manifold.lbfgs import riemannian_lbfgs
from uncertis.numerics.optimize.manifold.trust_region import (
    riemannian_trust_region,
)
from uncertis.numerics.optimize.unconstrained.bfgs import minimize_bfgs

_DOUBLE_MAX = Fraction(2) ** 1024 - Fraction(2) ** 970
_OVERFLOW_SCALES = (1e150, 1e155, 1e158, 1e160, 1e170, 1e200, 1e250, 1e300)
_UNDERFLOW_SCALES = (1e-150, 1e-200, 1e-250, 1e-300)


def _rounded(exact: Fraction) -> float:
    """Return the double nearest to ``exact``, or an infinity out of range.

    Round to nearest sends every value of at least ``2**1024 - 2**970`` to
    infinity.
    """
    if exact >= _DOUBLE_MAX:
        return math.inf
    if exact <= -_DOUBLE_MAX:
        return -math.inf
    return float(exact)


def _oracle(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    """Return the exact inner product of two vectors of doubles, rounded once.

    Every product of the vectors used with this oracle is exactly
    representable (small integers times powers of two), so the correctly
    rounded sum of the products is the correctly rounded exact value.
    """
    exact = sum(
        (Fraction(a) * Fraction(b) for a, b in zip(left, right, strict=True)),
        Fraction(0),
    )
    return _rounded(exact)


class DifferenceGradientOverflowTests(unittest.TestCase):
    """``minimize_bfgs`` on ``s (x - 1)**2`` from ``x = 3`` for extreme ``s``."""

    def _run_difference(self, scale: float):
        """Minimise ``scale (x - 1)**2`` with the difference gradient."""
        return minimize_bfgs(lambda p: scale * (p[0] - 1.0) ** 2, [3.0])

    def test_large_scales_end_in_a_result_that_names_its_reason(self) -> None:
        """Scales 1e150..1e300 never raise; the outcome is true to the closed form.

        The minimiser of ``s (x - 1)**2`` is 1. A run that reports convergence
        must sit within 1e-6 of it: at convergence by the difference
        resolution the point is within ``eps |f| / (h |f''|)`` of 1, about
        1e-10. A run that gives up must say that the slope along the search
        direction is not representable, which is the reason once
        ``g . g`` leaves the double range.
        """
        for scale in _OVERFLOW_SCALES:
            with self.subTest(scale=scale):
                result = self._run_difference(scale)
                if result.converged:
                    self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)
                else:
                    self.assertIn("not representable", result.message)

    def test_large_scale_with_exact_gradient_names_its_reason(self) -> None:
        """An exact gradient of scale 1e170 gives up with the true reason."""
        result = minimize_bfgs(
            lambda p: 1e170 * (p[0] - 1.0) ** 2,
            [3.0],
            gradient=lambda p: [2e170 * (p[0] - 1.0)],
        )
        self.assertFalse(result.converged)
        self.assertIn("not representable", result.message)

    def test_unrepresentable_difference_error_is_not_a_convergence(self) -> None:
        """A rounding-error estimate beyond the double range proves nothing.

        With ``typical_scale = 1e-300`` the step at ``x = 0`` is about 1e-305,
        so ``eps |f| / h`` is about 1e309 for ``f = 1e20 (x - 1)**2``. The
        difference quotient at ``x = 0`` is zero, but the minimiser is 1: the
        run must not report convergence at ``x = 0``.
        """
        result = minimize_bfgs(
            lambda p: 1e20 * (p[0] - 1.0) ** 2, [0.0], typical_scale=1e-300
        )
        self.assertFalse(result.converged)
        self.assertIn("not representable", result.message)

    def test_difference_error_that_becomes_unrepresentable_after_a_step(self) -> None:
        """The estimate is tested at the accepted point as well as at the start.

        For ``f = 1e20 (1 + x**2)`` from ``x = 1`` with
        ``typical_scale = 1e-300`` the estimate is a finite 7e9 at the start
        and beyond the double range at the point ``x = 0`` the first step
        reaches (the step shrinks with ``|x|``). The run reports no
        convergence, since no gradient test can be applied there.
        """
        result = minimize_bfgs(
            lambda p: 1e20 * (1.0 + p[0] ** 2), [1.0], typical_scale=1e-300
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 1)
        self.assertIn("not representable", result.message)

    def test_a_step_that_sees_nothing_is_refused(self) -> None:
        """The neighbour ``f = (x - 1)**2``: the estimate is 3.7e289, a number.

        The difference is zero, below that estimate, at a point where the
        slope is ``-2``. A larger displacement shows it (ADR-0615).
        """
        result = minimize_bfgs(lambda p: (p[0] - 1.0) ** 2, [0.0], typical_scale=1e-300)
        self.assertFalse(result.converged)
        self.assertIn("too small to see the slope", result.message)

    def test_moderate_scale_still_converges_to_the_minimiser(self) -> None:
        """Scale 1e150 and the plain scale 1 keep converging to ``x = 1``."""
        for scale in (1.0, 1e150):
            with self.subTest(scale=scale):
                result = self._run_difference(scale)
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)

    def test_tiny_scales_converge_to_the_minimiser(self) -> None:
        """Scales 1e-150..1e-300 reach ``x = 1`` like the scale one (ADR-0615).

        At the start ``x = 3`` the gradient norm ``4 s`` is already far below
        the tolerance 1e-8, which used to end the run there.
        """
        for scale in _UNDERFLOW_SCALES:
            with self.subTest(scale=scale):
                result = self._run_difference(scale)
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)


class DotOverflowTests(unittest.TestCase):
    """``dot`` at the edge of the double range, against exact arithmetic."""

    def test_partial_sum_overflow_of_a_representable_sum(self) -> None:
        """``1e154 * 1e154 + 1e154 * 1e154 - 1e154 * 1e154`` is one product.

        Each product rounds to the same double ``t``; the exact sum of the
        three terms is ``t``, which is representable although a partial sum
        (``2 t``) is not.
        """
        left = (1e154, 1e154, -1e154)
        right = (1e154, 1e154, 1e154)
        term = float(Fraction(1e154) * Fraction(1e154))
        self.assertEqual(dot(left, right), term)
        self.assertTrue(math.isfinite(dot(left, right)))

    def test_unrepresentable_sums_are_infinite_not_an_error(self) -> None:
        """The inner product beyond the double range is an infinity of its sign."""
        three = (1e154,) * 3
        self.assertEqual(dot(three, three), math.inf)
        self.assertEqual(dot(three, tuple(-v for v in three)), -math.inf)
        self.assertEqual(dot((1.5e308,), (1.5e308,)), math.inf)
        self.assertEqual(dot((1.5e308,), (-1.5e308,)), -math.inf)

    def test_cancelling_products_that_are_not_representable(self) -> None:
        """Two products beyond the range that cancel leave the exact rest.

        ``1e300 * 1e300`` is 1e600 and overflows, the opposite term does too;
        the exact inner product is the middle term, ``1``.
        """
        self.assertEqual(
            dot((1e300, 1.0, 1e300), (1e300, 1.0, -1e300)),
            1.0,
        )
        self.assertEqual(dot((1.5e308, 1.5e308), (1.5e308, -1.5e308)), 0.0)

    def test_random_vectors_near_the_range_edge_match_exact_arithmetic(self) -> None:
        """Vectors of small integers times powers of two, against Fraction."""
        rng = random.Random(20260101)
        for trial in range(400):
            size = rng.randint(1, 6)
            left = tuple(
                rng.choice((-1, 1))
                * rng.randint(1, 2**20)
                * 2.0 ** rng.randint(470, 540)
                for _ in range(size)
            )
            right = tuple(
                rng.choice((-1, 1))
                * rng.randint(1, 2**20)
                * 2.0 ** rng.randint(470, 540)
                for _ in range(size)
            )
            with self.subTest(trial=trial):
                self.assertEqual(dot(left, right), _oracle(left, right))

    def test_ordinary_vectors_are_bit_for_bit_the_fsum_of_the_products(self) -> None:
        """Without overflow the result is exactly ``math.fsum`` of the products."""
        rng = random.Random(7)
        for trial in range(300):
            size = rng.randint(0, 8)
            exponent = rng.choice((-300, -20, 0, 20, 150))
            left = tuple(rng.uniform(-1.0, 1.0) * 10.0**exponent for _ in range(size))
            right = tuple(
                rng.uniform(-1.0, 1.0) * 10.0 ** (-exponent // 2) for _ in range(size)
            )
            with self.subTest(trial=trial):
                self.assertEqual(dot(left, right), math.fsum(map(mul, left, right)))

    def test_unequal_lengths_still_raise_value_error(self) -> None:
        """The documented refusal is unchanged."""
        with self.assertRaises(ValueError):
            dot((1.0, 2.0), (1.0,))


class TrustRegionOverflowTests(unittest.TestCase):
    """``riemannian_trust_region`` with a gradient whose inner product overflows."""

    @staticmethod
    def _solve(manifold, gradient, start):
        """Run the solver on a constant objective with a zero Hessian action."""
        size = manifold.ambient_size
        return riemannian_trust_region(
            manifold,
            lambda x: 0.0,
            lambda x: gradient,
            lambda x, v: (0.0,) * size,
            start,
            max_iterations=60,
        )

    def test_euclidean_gradient_with_unrepresentable_square(self) -> None:
        """A gradient of 1e154 per entry ends without an exception or convergence.

        Its norm 1.7e154 is representable, its squared norm is not. The
        objective is constant, so no step decreases it and the radius
        collapses; reporting convergence at a gradient of 1.7e154 would be
        false.
        """
        result = self._solve(EuclideanSpace(3), (1e154,) * 3, (0.0, 0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertNotEqual(result.stop_reason, "gradient")
        self.assertIn(result.stop_reason, ("radius_collapse", "nonfinite"))

    def test_sphere_gradient_with_unrepresentable_inner_product(self) -> None:
        """Sphere gradients whose inner products overflow never raise OverflowError."""
        point = 1.0 / math.sqrt(3.0)
        for gradient, start in (
            ((1.5e308,) * 3, (point,) * 3),
            ((1e154,) * 3, (1.0, 0.0, 0.0)),
            ((1e154,) * 3, (point,) * 3),
        ):
            with self.subTest(gradient=gradient[0], start=start):
                try:
                    result = self._solve(Sphere(3), gradient, start)
                except ValueError:
                    continue
                self.assertFalse(result.converged)

    def test_moderate_gradient_behaves_as_before(self) -> None:
        """A gradient of 1e100 per entry still ends by radius collapse."""
        result = self._solve(EuclideanSpace(3), (1e100,) * 3, (0.0, 0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "radius_collapse")


class LBFGSNonfiniteDirectionTests(unittest.TestCase):
    """The L-BFGS direction is tested for finiteness before it is projected."""

    def test_subnormal_curvature_pair_is_not_stored(self) -> None:
        """A pair with ``<s, y>`` of 1e-310 has no finite ``1 / <s, y>``.

        The first gradient is ``(1e-300, 0)``, the step is ``s = (-1, 0)``, the
        second gradient ``(1e-300 - 1e-310, 1)``, so ``<s, y>`` is the
        subnormal 1e-310 and its reciprocal 1e310 is not a double. The pair
        must be refused at creation instead of poisoning the two-loop
        recursion. The objective is one plus a tiny slope: a tiny objective
        would be measured in its own unit.
        """
        calls: list[int] = []

        def gradient(x):
            """Return the two gradients of the scenario, in call order."""
            calls.append(1)
            return (1e-300, 0.0) if len(calls) == 1 else (1e-300 - 1e-310, 1.0)

        result = riemannian_lbfgs(
            EuclideanSpace(2),
            lambda x: 1.0 + 1e-300 * x[0],
            gradient,
            [0.0, 0.0],
            curvature_threshold=0.0,
            gradient_tolerance=0.0,
            max_iterations=3,
        )
        self.assertEqual(result.pairs_stored, 0)
        self.assertGreaterEqual(result.pairs_skipped, 1)
        self.assertTrue(all(math.isfinite(c) for c in result.x))

    def test_pair_with_a_finite_reciprocal_curvature_is_still_stored(self) -> None:
        """The neighbour: ``<s, y>`` of 1e-300 has the finite reciprocal 1e300."""
        calls: list[int] = []

        def gradient(x):
            """Return the two gradients of the scenario, in call order."""
            calls.append(1)
            return (1e-300, 0.0) if len(calls) == 1 else (1e-300 - 1e-301, 1.0)

        result = riemannian_lbfgs(
            EuclideanSpace(2),
            lambda x: 1e-300 * x[0],
            gradient,
            [0.0, 0.0],
            curvature_threshold=0.0,
            gradient_tolerance=0.0,
            max_iterations=3,
        )
        self.assertGreaterEqual(result.pairs_stored, 1)

    def test_nonfinite_two_loop_direction_resets_the_memory(self) -> None:
        """A direction that is not finite is handled like an unusable one.

        The two-loop recursion is replaced by one that returns ``nan``; the
        run must reset the memory, take steepest-descent steps and still
        reach the minimiser of ``|x|**2 / 2`` (the origin).
        """

        def poisoned(vector, pairs):
            """Return a direction that is not finite."""
            return (math.nan,) * len(vector)

        with mock.patch.object(manifold_lbfgs, "two_loop_direction", poisoned):
            result = riemannian_lbfgs(
                EuclideanSpace(2),
                lambda x: 0.5 * (x[0] ** 2 + x[1] ** 2),
                lambda x: (x[0], x[1]),
                [3.0, -4.0],
                gradient_tolerance=1e-8,
                max_iterations=200,
            )
        self.assertGreaterEqual(result.memory_resets, 1)
        self.assertTrue(result.converged)
        for coordinate in result.x:
            self.assertAlmostEqual(coordinate, 0.0, delta=1e-7)


if __name__ == "__main__":
    unittest.main()
