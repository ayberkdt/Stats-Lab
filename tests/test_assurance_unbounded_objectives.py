"""Minimisers must not report convergence on objectives unbounded below."""

from __future__ import annotations

import unittest

from uncertis.numerics.optimize import minimize_bfgs, minimize_nelder_mead

_REASON_WORDS = ("unbounded", "diverg")


def _names_reason(message: str) -> bool:
    """Return whether a message names divergence or unboundedness.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 3.1]. No equation is evaluated.

    """
    lowered = message.lower()
    return any(word in lowered for word in _REASON_WORDS)


class UnboundedObjectiveTests(unittest.TestCase):
    """Objectives without a minimiser end as not converged."""

    def assert_failed(self, result) -> None:
        """Assert a result is not converged and its message names the reason.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 3.1]. No equation is evaluated.

        """
        self.assertFalse(result.converged, result.message)
        self.assertTrue(_names_reason(result.message), result.message)

    def test_bfgs_linear_analytic_gradient(self) -> None:
        """BFGS on f = x with the analytic gradient is not converged."""
        result = minimize_bfgs(lambda x: x[0], [0.0], gradient=lambda x: [1.0])
        self.assert_failed(result)

    def test_bfgs_linear_two_dimensional_analytic(self) -> None:
        """BFGS on f = x + 2y with the analytic gradient is not converged."""
        result = minimize_bfgs(
            lambda x: x[0] + 2.0 * x[1], [0.0, 0.0], gradient=lambda x: [1.0, 2.0]
        )
        self.assert_failed(result)

    def test_bfgs_linear_two_dimensional_finite_difference(self) -> None:
        """BFGS on f = x + 2y with a finite-difference gradient is not converged."""
        result = minimize_bfgs(lambda x: x[0] + 2.0 * x[1], [0.0, 0.0])
        self.assert_failed(result)

    def test_bfgs_concave_analytic_gradient(self) -> None:
        """BFGS on f = -x^2 from x = 1 with the analytic gradient fails."""
        result = minimize_bfgs(
            lambda x: -(x[0] ** 2), [1.0], gradient=lambda x: [-2.0 * x[0]]
        )
        self.assert_failed(result)

    def test_bfgs_concave_finite_difference_gradient(self) -> None:
        """BFGS on f = -x^2 from x = 1 with a finite-difference gradient fails."""
        result = minimize_bfgs(lambda x: -(x[0] ** 2), [1.0])
        self.assert_failed(result)

    def test_nelder_mead_linear(self) -> None:
        """Nelder-Mead on f = x is not converged."""
        self.assert_failed(minimize_nelder_mead(lambda x: x[0], [0.0]))

    def test_nelder_mead_linear_two_dimensional(self) -> None:
        """Nelder-Mead on f = x + 2y is not converged."""
        result = minimize_nelder_mead(lambda x: x[0] + 2.0 * x[1], [0.0, 0.0])
        self.assert_failed(result)

    def test_nelder_mead_concave(self) -> None:
        """Nelder-Mead on f = -x^2 is not converged."""
        self.assert_failed(minimize_nelder_mead(lambda x: -(x[0] ** 2), [0.0]))


class BoundedControlTests(unittest.TestCase):
    """Bounded problems keep converging to their known minimisers."""

    def check_both(self, function, gradient, start, expected, rel) -> None:
        """Assert BFGS and Nelder-Mead converge to ``expected`` within ``rel``.

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 3.1]. No equation is evaluated.

        """
        for result in (
            minimize_bfgs(function, start, gradient=gradient),
            minimize_bfgs(function, start),
            minimize_nelder_mead(function, start),
        ):
            self.assertTrue(result.converged, result.message)
            for got, want in zip(result.x, expected, strict=True):
                self.assertAlmostEqual(got, want, delta=rel * max(1.0, abs(want)))

    def test_convex_quadratic(self) -> None:
        """A strictly convex quadratic converges to (1, -2)."""
        self.check_both(
            lambda x: (x[0] - 1.0) ** 2 + 3.0 * (x[1] + 2.0) ** 2,
            lambda x: [2.0 * (x[0] - 1.0), 6.0 * (x[1] + 2.0)],
            [0.0, 0.0],
            [1.0, -2.0],
            1e-5,
        )

    def test_rosenbrock(self) -> None:
        """Rosenbrock from (-1.2, 1) converges to (1, 1)."""

        def f(x):
            """Return the Rosenbrock function.

            References:
                [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. No equation is evaluated.

            """
            return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2

        def g(x):
            """Return the Rosenbrock gradient.

            References:
                [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. No equation is evaluated.

            """
            return [
                -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]),
                200.0 * (x[1] - x[0] ** 2),
            ]

        self.check_both(f, g, [-1.2, 1.0], [1.0, 1.0], 1e-4)

    def test_minimiser_at_large_magnitude(self) -> None:
        """A quadratic with its minimiser at 1e8 converges there."""
        self.check_both(
            lambda x: (x[0] - 1e8) ** 2,
            lambda x: [2.0 * (x[0] - 1e8)],
            [0.0],
            [1e8],
            1e-6,
        )

    def test_scaled_quadratics(self) -> None:
        """Quadratics scaled by 1e-6 and 1e6 converge to (2, 3)."""
        for factor in (1e-6, 1e6):
            with self.subTest(factor=factor):
                self.check_both(
                    lambda x, c=factor: c * ((x[0] - 2.0) ** 2 + (x[1] - 3.0) ** 2),
                    lambda x, c=factor: [
                        2.0 * c * (x[0] - 2.0),
                        2.0 * c * (x[1] - 3.0),
                    ],
                    [0.0, 0.0],
                    [2.0, 3.0],
                    1e-3,
                )


if __name__ == "__main__":
    unittest.main()
