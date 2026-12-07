"""Implicit propagation must not report a runaway Newton iterate as a solution.

Every expected value is a closed form. ``F = arctan(y)`` has the root 0 and
Newton's map ``y -> y - (1 + y^2) arctan(y)`` moves away from it from any
start with ``|y| > 1.3917...``; ``F = 1/y - x`` has the root ``1 / x`` and
Newton's map ``y -> y (2 - x y)`` diverges to minus infinity from any start
with ``x y > 2``. ``F = y - x`` and ``F = y^3 - x`` are legitimate problems
with a large root (``x`` and ``x^(1/3)``) that must keep converging.

A runaway iterate cannot satisfy the step test: for the map above the step
from ``y`` is ``y (1 - x y)``, so ``|step| / (1 + |y|)`` stays near ``|x y| - 1``
which is larger than one once ``x y > 2``; for ``arctan`` the step is
``(1 + y^2) arctan(y)``, about ``(pi / 2) y^2``. A convergent iterate has
steps that shrink with the error, which is what the test asks for.

References:
    [EQ-MEAS-GUM-005]. Each case names its closed form.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import admath
from uncertis.uq.gum.propagation import ImplicitPropagation, implicit_propagation


def assert_no_valid_covariance(
    case: unittest.TestCase, result: ImplicitPropagation
) -> None:
    """Check that an unresolved result carries nothing that looks like a solution.

    Args:
        case: The running test.
        result: The result under test.

    References:
        [EQ-MEAS-GUM-005]. No mathematical equation is evaluated.

    """
    case.assertFalse(result.converged)
    case.assertIsNone(result.covariance)
    case.assertIsNone(result.standard_uncertainties)
    case.assertIsNone(result.correlation)
    case.assertIsNone(result.jacobian)
    case.assertTrue(result.diagnostic)


class DivergedIterateTests(unittest.TestCase):
    """A Newton sequence that runs away is reported as unresolved."""

    def test_arctan_runaway_is_unresolved(self) -> None:
        """``arctan(y) = 0`` from 2: the root is 0, the iterate goes to 1e20."""
        result = implicit_propagation(
            lambda y, x: [admath.atan(y[0]) + 0.0 * x[0]], [2.0], [1.0], [[0.01]]
        )
        assert_no_valid_covariance(self, result)

    def test_reciprocal_runaway_is_unresolved(self) -> None:
        """``1/y - 0.1`` from 100: ``x y0 = 10 > 2``, the root 10 is never reached."""
        result = implicit_propagation(
            lambda y, x: [1.0 / y[0] - x[0]], [100.0], [0.1], [[1e-4]]
        )
        assert_no_valid_covariance(self, result)

    def test_reciprocal_sweep_of_scales(self) -> None:
        """Starting at ``a / x`` converges to ``1 / x`` for ``a < 2`` only.

        The map is ``y -> y (2 - x y)``, so ``x y`` follows ``e -> 1 - (1 - e)^2``
        and tends to 1 exactly when ``0 < x y0 < 2``.
        """
        for x in (1e-3, 0.1, 1.0, 10.0, 1e3):
            for a in (0.5, 0.8, 1.5):
                with self.subTest(x=x, start=a, kind="converges"):
                    result = implicit_propagation(
                        lambda y, p: [1.0 / y[0] - p[0]], [a / x], [x], [[1e-6]]
                    )
                    self.assertTrue(result.converged)
                    self.assertAlmostEqual(result.estimate[0] * x, 1.0, delta=1e-9)
            for a in (2.5, 8.0, 40.0):
                with self.subTest(x=x, start=a, kind="runs away"):
                    result = implicit_propagation(
                        lambda y, p: [1.0 / y[0] - p[0]], [a / x], [x], [[1e-6]]
                    )
                    assert_no_valid_covariance(self, result)

    def test_arctan_sweep_of_starts(self) -> None:
        """Starts inside ``|y| < 1.39`` converge to 0; outside they do not.

        1.3917452 is the root of ``2 y = (1 + y^2) arctan(y)``, the start from
        which Newton's map on ``arctan`` alternates between ``+y`` and ``-y``.
        """
        for start in (-1.0, -0.5, 0.3, 1.0):
            with self.subTest(start=start):
                result = implicit_propagation(
                    lambda y, x: [admath.atan(y[0]) + 0.0 * x[0]],
                    [start],
                    [1.0],
                    [[0.01]],
                )
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.estimate[0], 0.0, delta=1e-9)
        for start in (-10.0, -3.0, 2.0, 5.0, 100.0):
            with self.subTest(start=start):
                result = implicit_propagation(
                    lambda y, x: [admath.atan(y[0]) + 0.0 * x[0]],
                    [start],
                    [1.0],
                    [[0.01]],
                )
                assert_no_valid_covariance(self, result)


class ConvergingNeighbourTests(unittest.TestCase):
    """Problems that converge keep converging, also with large roots."""

    def test_reciprocal_from_eight_still_converges(self) -> None:
        """``1/y - 0.1`` from 8 reaches the root 10 with ``u = 1`` for ``u(x) = 1e-2``.

        ``y = 1 / x`` so ``dy/dx = -1/x^2 = -100`` and ``u(y) = 100 * 1e-2 = 1``.
        """
        result = implicit_propagation(
            lambda y, x: [1.0 / y[0] - x[0]], [8.0], [0.1], [[1e-4]]
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.estimate[0], 10.0, delta=1e-8)
        assert result.standard_uncertainties is not None
        self.assertAlmostEqual(result.standard_uncertainties[0], 1.0, delta=1e-6)

    def test_linear_with_large_root(self) -> None:
        """``y - x`` with ``x = 1e12`` has the root ``x`` and ``dy/dx = 1``."""
        for x in (1e6, 1e12, 1e100):
            with self.subTest(x=x):
                result = implicit_propagation(
                    lambda y, p: [y[0] - p[0]], [1.0], [x], [[4.0]]
                )
                self.assertTrue(result.converged)
                self.assertEqual(result.estimate[0], x)
                assert result.standard_uncertainties is not None
                self.assertAlmostEqual(
                    result.standard_uncertainties[0], 2.0, delta=1e-12
                )

    def test_cube_with_large_root(self) -> None:
        """``y^3 - x`` with ``x = 1e30`` has the root ``1e10``.

        The derivative is ``dy/dx = 1 / (3 y^2) = 1 / 3e20``.
        """
        for x, start in ((1e30, 2e10), (1e30, 1e9), (1e12, 3e3), (8.0, 1.0)):
            with self.subTest(x=x, start=start):
                root = round(x ** (1.0 / 3.0), 6)
                result = implicit_propagation(
                    lambda y, p: [y[0] ** 3 - p[0]], [start], [x], [[1.0]]
                )
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.estimate[0] / root, 1.0, delta=1e-9)
                assert result.jacobian is not None
                expected = 1.0 / (3.0 * root * root)
                self.assertAlmostEqual(
                    result.jacobian[0][0] / expected, 1.0, delta=1e-8
                )

    def test_double_root_stops_at_the_documented_step_threshold(self) -> None:
        """``y^2 = 0`` from 1 halves ``y`` each step, exactly in binary.

        After ``k`` steps ``y = 2^-k``, the residual ``4^-k`` is within
        ``1e-12 (1 + y)`` from ``k = 20`` (``4^-20 = 9.1e-13``), and the last
        step ``2^-(k+1)`` is within ``sqrt(1e-12) (1 + y) = 1e-6 (1 + y)``
        from ``k = 20`` too (``2^-21 = 4.8e-7``). So the documented criterion
        accepts the iterate after exactly 20 steps; a step threshold equal to
        the residual tolerance would need 39.
        """
        result = implicit_propagation(
            lambda y, x: [y[0] * y[0] + 0.0 * x[0]], [1.0], [0.0], [[1.0]]
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.iterations, 20)
        self.assertEqual(result.estimate, (2.0**-20,))

    def test_square_root_branch(self) -> None:
        """``y^2 - 2`` from 1 converges to ``sqrt(2)`` on the positive branch."""
        result = implicit_propagation(
            lambda y, x: [y[0] * y[0] - x[0]], [1.0], [2.0], [[0.01]]
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.estimate[0], math.sqrt(2.0), delta=1e-12)


class OverflowingStepTests(unittest.TestCase):
    """A step that leaves the double range gives an unresolved result."""

    def test_fourth_power_with_huge_input(self) -> None:
        """``y^4 - 1e300`` from 1e-10: the first step is 2.5e329, not a double."""
        result = implicit_propagation(
            lambda y, x: [y[0] ** 4 - x[0]], [1e-10], [1e300], [[1.0]]
        )
        assert_no_valid_covariance(self, result)
        self.assertIn("double range", result.diagnostic)
        self.assertEqual(result.estimate, (1e-10,))

    def test_fourth_power_sweep(self) -> None:
        """Steps that overflow the double range, or the residual after them."""
        for x in (1e300, 1e250, 1e200):
            with self.subTest(x=x):
                result = implicit_propagation(
                    lambda y, p: [y[0] ** 4 - p[0]], [1e-10], [x], [[1.0]]
                )
                assert_no_valid_covariance(self, result)
                self.assertIn("double range", result.diagnostic)

    def test_linear_with_a_root_near_the_top_of_the_range_converges(self) -> None:
        """``y - 1e300`` has the root 1e300; a finite step must not be refused."""
        result = implicit_propagation(
            lambda y, x: [y[0] - x[0]], [1.0], [1e300], [[1e290]]
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.estimate, (1e300,))
        self.assertEqual(result.diagnostic, "")


if __name__ == "__main__":
    unittest.main()
