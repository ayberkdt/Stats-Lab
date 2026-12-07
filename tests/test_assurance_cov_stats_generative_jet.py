"""Operators and refusals of the Laplacian jet.

Every operator is checked against the derivative of a small explicit function
of two variables at the point ``(1/2, -3/2)``; the expected value, gradient and
Laplacian are derived by hand in each docstring:

* ``x*x + y*y*y`` has gradient ``(2x, 3y^2)`` and Laplacian ``2 + 6y``;
* ``log(x^2 + y^2 + 1)`` with ``s = x^2 + y^2 + 1`` has gradient
  ``(2x/s, 2y/s)`` and Laplacian ``4/s^2``.

Operands outside the supported set must give a ``TypeError`` or an
``AutodiffUnsupportedError`` that names the reason.

References:
    [EQ-GEN-EBM-005], [REF-GRIEWANK-WALTHER-2008, Chapter 13].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import AutodiffUnsupportedError, admath
from uncertis.stats.generative._jet import LaplacianJet

POINT = (0.5, -1.5)
TOLERANCE = 1e-14


class JetCase(unittest.TestCase):
    """Base class with a helper that compares a jet with expected components."""

    def assert_jet(self, jet, value, gradient, laplacian) -> None:
        """Assert the value, gradient and Laplacian of ``jet``.

        The arithmetic involves a handful of products and sums of numbers of
        size one, so ``1e-14`` absolute is a few units in the last place.
        """
        self.assertAlmostEqual(jet.value, value, delta=TOLERANCE)
        self.assertEqual(len(jet.gradient), len(gradient))
        for got, want in zip(jet.gradient, gradient, strict=True):
            self.assertAlmostEqual(got, want, delta=TOLERANCE)
        if laplacian is None:
            self.assertIsNone(jet.laplacian)
        else:
            self.assertAlmostEqual(jet.laplacian, laplacian, delta=TOLERANCE)


class ArithmeticTests(JetCase):
    """Sums, differences, products and quotients with jets and constants."""

    def setUp(self) -> None:
        """Create the two coordinate jets with Laplacians."""
        self.x, self.y = LaplacianJet.seeds(POINT, laplacian=True)

    def test_product_of_jets_follows_the_product_rule(self) -> None:
        """The function f = x x + y y y at (1/2, -3/2).

        Value 1/4 - 27/8 = -25/8, gradient (1, 27/4), Laplacian 2 + 6 (-3/2) = -7.
        """
        x, y = self.x, self.y
        f = x * x + y * y * y
        self.assert_jet(f, 0.25 - 3.375, (1.0, 6.75), -7.0)

    def test_product_in_gradient_only_mode_has_no_laplacian(self) -> None:
        """Without Laplacians the product keeps the gradient and drops the rest."""
        x, y = LaplacianJet.seeds(POINT, laplacian=False)
        f = x * y
        self.assert_jet(f, -0.75, (-1.5, 0.5), None)

    def test_product_with_a_constant_on_either_side(self) -> None:
        """2 x and x 2 both have value 1, gradient (2, 0) and Laplacian 0."""
        self.assert_jet(self.x * 2.0, 1.0, (2.0, 0.0), 0.0)
        self.assert_jet(2.0 * self.x, 1.0, (2.0, 0.0), 0.0)

    def test_sum_with_a_constant(self) -> None:
        """The sum x + 2 is a shift: value 5/2, gradient (1, 0), Laplacian 0."""
        self.assert_jet(self.x + 2.0, 2.5, (1.0, 0.0), 0.0)

    def test_difference_of_jets_and_with_constants(self) -> None:
        """The difference x x - y y has Laplacian 2 - 2 = 0; x - 3 and 3 - x are shifts.

        At (1/2, -3/2): value 1/4 - 9/4 = -2 and gradient (1, 3).
        """
        x, y = self.x, self.y
        self.assert_jet(x * x - y * y, -2.0, (1.0, 3.0), 0.0)
        self.assert_jet(x - 3.0, -2.5, (1.0, 0.0), 0.0)
        self.assert_jet(3.0 - x, 2.5, (-1.0, 0.0), 0.0)

    def test_unary_plus_returns_the_same_jet(self) -> None:
        """The jet of +x is x itself."""
        self.assertIs(+self.x, self.x)

    def test_quotient_by_a_constant(self) -> None:
        """The quotient x / 4 has value 1/8, gradient (1/4, 0) and Laplacian 0."""
        self.assert_jet(self.x / 4.0, 0.125, (0.25, 0.0), 0.0)

    def test_quotient_by_a_jet_is_refused(self) -> None:
        """Only constants can divide a jet."""
        with self.assertRaisesRegex(AutodiffUnsupportedError, "constants only"):
            self.x / self.y

    def test_operands_that_are_not_constants_are_refused(self) -> None:
        """Strings and booleans are not constants of the jet."""
        x = self.x
        for name, action in (
            ("add str", lambda: x + "a"),
            ("add bool", lambda: x + True),
            ("radd str", lambda: "a" + x),
            ("sub str", lambda: x - "a"),
            ("rsub str", lambda: "a" - x),
            ("mul str", lambda: x * "a"),
            ("rmul str", lambda: "a" * x),
        ):
            with self.subTest(case=name):
                with self.assertRaises(TypeError):
                    action()


class ComparisonAndConversionTests(JetCase):
    """Comparisons use the innermost value; ``float`` is refused."""

    def setUp(self) -> None:
        """Create the first coordinate jet (value 1/2)."""
        (self.x, _) = LaplacianJet.seeds(POINT, laplacian=True)

    def test_ordering_against_numbers_and_jets(self) -> None:
        """The value 1/2 is below 1, above 0, and equal to itself."""
        other = LaplacianJet.seeds((1.0, 0.0), laplacian=True)[0]
        self.assertTrue(self.x < 1.0)
        self.assertTrue(self.x <= 0.5)
        self.assertTrue(self.x >= 0.5)
        self.assertTrue(self.x > 0.0)
        self.assertTrue(self.x < other)

    def test_comparison_with_another_type_is_refused(self) -> None:
        """A string cannot be ordered against a jet."""
        with self.assertRaisesRegex(TypeError, "cannot compare"):
            _ = self.x < "a"

    def test_float_conversion_is_refused(self) -> None:
        """``float`` would discard the derivatives."""
        with self.assertRaisesRegex(AutodiffUnsupportedError, "discard"):
            float(self.x)


class ElementaryFunctionTests(JetCase):
    """``admath`` functions dispatch to the jet by the chain rule."""

    def test_logarithm(self) -> None:
        """log(x^2 + y^2 + 1) at (1/2, -3/2): s = 7/2.

        Value log(7/2), gradient (2x/s, 2y/s) = (2/7, -6/7), Laplacian
        4 / s^2 = 16/49.
        """
        x, y = LaplacianJet.seeds(POINT, laplacian=True)
        f = admath.log(x * x + y * y + 1.0)
        self.assert_jet(f, math.log(3.5), (2.0 / 7.0, -6.0 / 7.0), 16.0 / 49.0)

    def test_exponential_in_gradient_only_mode(self) -> None:
        """exp(x y) has value exp(-3/4) and gradient exp(-3/4) (y, x), no Laplacian."""
        x, y = LaplacianJet.seeds(POINT, laplacian=False)
        f = admath.exp(x * y)
        e = math.exp(-0.75)
        self.assert_jet(f, e, (-1.5 * e, 0.5 * e), None)

    def test_unsupported_function_and_extra_arguments(self) -> None:
        """Only tanh, exp, log and log1p of one argument are supported."""
        x, y = LaplacianJet.seeds(POINT, laplacian=True)
        with self.assertRaisesRegex(AutodiffUnsupportedError, "admath.sqrt"):
            admath.sqrt(x)
        with self.assertRaisesRegex(AutodiffUnsupportedError, "admath.exp"):
            x._admath("exp", (x, 2.0))


if __name__ == "__main__":
    unittest.main()
