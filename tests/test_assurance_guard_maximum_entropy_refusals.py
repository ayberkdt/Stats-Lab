"""Refusals of ``maximum_entropy`` must name their true reason.

Three families of input used to be refused with a message about something
else:

* start multipliers that make the density concentrate on one quadrature node
  (a growing exponent, or one so large that every other node underflows) were
  reported as "a constraint function is constant on the support", although
  the constraint function varies;
* a ``scale`` or a target so large that the quadrature overflows reported a
  non-finite ``function(...)`` value or ``abs_tol`` of an internal call.

The expected values come from closed forms: the maximum-entropy law of the
mean ``m`` on ``[0, inf)`` is the exponential law with mean ``m`` (cdf
``1 - exp(-x / m)``), and of the mean ``1/2`` on ``[0, 1]`` the uniform law.
A refusal is judged by its message, which must name the start multipliers or
the argument whose magnitude is out of range.

References:
    [EQ-DIST-MAXENT-001], [REF-COVER-THOMAS-2006, Chapter 12]. The exponential
    and uniform laws are the stated closed forms.

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions.derived.maximum_entropy import (
    MaximumEntropy,
    maximum_entropy,
)


class StartMultiplierRefusalTest(unittest.TestCase):
    """A bad start is refused as a bad start, or the fit succeeds from it."""

    def assert_exponential_or_start_refusal(self, call: object) -> None:
        """Require the exponential law with mean 1, or a refusal naming the start."""
        assert callable(call)
        try:
            law = call()
        except ValueError as error:
            text = str(error)
            self.assertIn("starting multipliers", text)
            self.assertNotIn("constant on the support", text)
            return
        self.assertIsInstance(law, MaximumEntropy)
        for x in (0.25, 1.0, 3.0):
            self.assertAlmostEqual(law.cdf(x), 1.0 - math.exp(-x), places=8)

    def test_growing_exponent_start_on_the_half_line(self) -> None:
        """A start whose density grows with ``x`` is not a constant feature."""
        self.assert_exponential_or_start_refusal(
            lambda: maximum_entropy(0, math.inf, mean=1.0, initial=(-1.0,))
        )

    def test_growing_exponent_start_for_a_custom_constraint(self) -> None:
        """The constraint ``-x`` with target ``-1`` is the same law, same refusal."""
        self.assert_exponential_or_start_refusal(
            lambda: maximum_entropy(
                0, math.inf, constraints=((lambda x: -x, -1.0),), initial=(1.0,)
            )
        )

    def test_overflowing_start_on_a_bounded_support(self) -> None:
        """A start of size 1e308 leaves one node; it is not refused as constant."""
        try:
            law = maximum_entropy(0, 1, mean=0.5, initial=(1e308,))
        except ValueError as error:
            self.assertIn("starting multipliers", str(error))
            self.assertNotIn("constant on the support", str(error))
            return
        for x in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(law.cdf(x), x, places=8)

    def test_growing_starts_of_every_size_are_not_called_constant(self) -> None:
        """Neighbours: a growing start of any size is not called constant."""
        for initial in (-0.5, -1.0, -3.0, -40.0, -1e6, -1e300):
            with self.subTest(initial=initial):
                try:
                    law = maximum_entropy(0, math.inf, mean=1.0, initial=(initial,))
                except ValueError as error:
                    self.assertNotIn("constant on the support", str(error))
                else:
                    self.assertAlmostEqual(law.cdf(1.0), 1.0 - math.exp(-1.0), places=8)

    def test_decaying_starts_still_fit(self) -> None:
        """Decaying starts of several sizes reach the exponential law."""
        for initial in (0.2, 1.0, 5.0):
            with self.subTest(initial=initial):
                law = maximum_entropy(0, math.inf, mean=1.0, initial=(initial,))
                for x in (0.25, 1.0, 3.0):
                    self.assertAlmostEqual(law.cdf(x), 1.0 - math.exp(-x), places=8)

    def test_a_truly_constant_feature_is_still_called_constant(self) -> None:
        """A feature equal to 1 everywhere has no variance, from any start."""
        for initial in (None, (0.7,)):
            with self.subTest(initial=initial):
                with self.assertRaisesRegex(ValueError, "constant on the support"):
                    maximum_entropy(
                        0.0,
                        1.0,
                        constraints=((lambda x: 1.0, 2.0),),
                        initial=initial,
                    )


class OutOfRangeMagnitudeTest(unittest.TestCase):
    """A magnitude the quadrature cannot hold gives a result or a named refusal."""

    def assert_exponential_or_named_refusal(
        self, mean: float, scale: float | None, argument: str
    ) -> None:
        """Require the exponential law of ``mean``, or a refusal naming ``argument``."""
        try:
            law = maximum_entropy(0, math.inf, mean=mean, scale=scale)
        except ValueError as error:
            text = str(error)
            self.assertIn(argument, text)
            self.assertIn("working range", text)
            self.assertNotIn("function(", text)
            self.assertNotIn("abs_tol", text)
            return
        for factor in (0.25, 1.0, 3.0):
            self.assertAlmostEqual(
                law.cdf(factor * mean), 1.0 - math.exp(-factor), places=8
            )

    def test_huge_scale_with_unit_mean(self) -> None:
        """The scale-1 problem with a map scale of 1e302."""
        self.assert_exponential_or_named_refusal(1.0, 1e302, "scale")

    def test_huge_mean(self) -> None:
        """A mean of 1e303 on the half line."""
        self.assert_exponential_or_named_refusal(1e303, None, "mean")

    def test_sweep_of_scales_and_means(self) -> None:
        """Neighbours across magnitudes: a fit or the named refusal at each."""
        for exponent in (-3, 0, 20, 100, 150, 200, 250, 300):
            with self.subTest(mean_exponent=exponent):
                self.assert_exponential_or_named_refusal(10.0**exponent, None, "mean")
        for exponent in (-300, -20, 0, 20, 150, 250, 300):
            with self.subTest(scale_exponent=exponent):
                self.assert_exponential_or_named_refusal(1.0, 10.0**exponent, "scale")

    def test_moderate_magnitudes_still_fit(self) -> None:
        """Values far from the limits are results, never refusals."""
        for mean in (1e-3, 1.0, 1e30):
            with self.subTest(mean=mean):
                law = maximum_entropy(0, math.inf, mean=mean)
                self.assertAlmostEqual(law.cdf(mean), 1.0 - math.exp(-1.0), places=8)


class ExpectRefusalTest(unittest.TestCase):
    """``expect`` refuses a function it cannot integrate with a ValueError."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the exponential law with mean 1 on the half line."""
        cls.law = maximum_entropy(0, math.inf, mean=1.0)

    def assert_refused(self, function: object) -> None:
        """Require a ValueError that names the function passed to expect."""
        assert callable(function)
        with self.assertRaises(ValueError) as caught:
            self.law.expect(function)
        text = str(caught.exception)
        self.assertIn("function passed to expect", text)
        self.assertIn("not finite", text)

    def test_infinite_function(self) -> None:
        """A function returning infinity where the density is positive."""
        self.assert_refused(lambda x: math.inf)

    def test_nan_function(self) -> None:
        """A function returning NaN where the density is positive."""
        self.assert_refused(lambda x: math.nan)

    def test_overflowing_function(self) -> None:
        """A function raising OverflowError at large ``x``."""
        self.assert_refused(lambda x: math.exp(1e3 * (x + 1.0)))

    def test_function_whose_expectation_overflows(self) -> None:
        """A function of size 1e308: finite values, but the quadrature overflows."""
        self.assert_refused(lambda x: 1e308)

    def test_finite_functions_give_the_closed_form(self) -> None:
        """For the exponential law with mean 1: E[X] = 1, E[X^2] = 2, E[1] = 1."""
        for function, expected in ((lambda x: x, 1.0), (lambda x: x * x, 2.0)):
            with self.subTest(expected=expected):
                self.assertAlmostEqual(self.law.expect(function), expected, places=8)
        self.assertAlmostEqual(self.law.expect(lambda x: 1.0), 1.0, places=12)


if __name__ == "__main__":
    unittest.main()
