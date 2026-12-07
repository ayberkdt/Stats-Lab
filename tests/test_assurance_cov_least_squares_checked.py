"""Guard branches of the checked nonlinear least-squares driver.

The problems are small enough to solve by hand: ``r(x) = (x1 - 1, x2 - 2)``
has the exact zero residual at ``(1, 2)`` and a Jacobian that is the identity;
``r(x) = x^2`` has a degenerate minimum at 0 where the Jacobian column
vanishes; a residual that does not depend on a parameter has an exactly zero
Jacobian column. The driver must say, in words and in flags, when the point
it returns is not an identified minimum or when its covariance cannot be
trusted.

References:
    [REF-NOCEDAL-WRIGHT-2006, Chapter 10] for the Gauss-Newton step and the
    first-order check, [REF-GOLUB-VANLOAN-2013, Section 5.5] for the rank.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.optimize import least_squares
from uncertis.numerics.optimize.least_squares.checked import least_squares_checked


class OptionRefusalTests(unittest.TestCase):
    """Arguments that cannot be accepted."""

    def test_tolerance_none_is_refused(self) -> None:
        """The driver has no default tolerance to fall back to."""
        with self.assertRaisesRegex(ValueError, "tolerance must be a positive"):
            least_squares_checked(lambda x: (x[0] - 1.0,), [0.0], tolerance=None)  # type: ignore[arg-type]


class IdentifiabilityTests(unittest.TestCase):
    """Rank and degrees-of-freedom verdicts on closed-form problems."""

    def test_parameter_without_effect_gives_rank_deficiency(self) -> None:
        """``r = (x1 - 1, x1 - 2, 0 x2)`` has a zero second Jacobian column.

        The rank is 1 of 2, the second parameter is not identified, so the
        covariance must be declared invalid and the rank named in the warning.
        """
        result = least_squares_checked(
            lambda x: (x[0] - 1.0, x[0] - 2.0, 0.0 * x[1]), [0.0, 0.0]
        )
        self.assertEqual(result.jacobian_rank, 1)
        self.assertFalse(result.covariance_valid)
        self.assertIn("rank", result.covariance_reason)
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertTrue(
            any("numerical rank 1 of 2" in w for w in result.evidence.warnings)
        )

    def test_square_system_has_no_degrees_of_freedom(self) -> None:
        """Two residuals for two parameters fit exactly at ``(1, 2)``.

        The point is found, but the standard errors of an exact fit are not
        meaningful, so the covariance verdict is invalid with that reason.
        """
        result = least_squares_checked(lambda x: (x[0] - 1.0, x[1] - 2.0), [0.0, 0.0])
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-8)
        self.assertAlmostEqual(result.x[1], 2.0, delta=1e-8)
        self.assertFalse(result.covariance_valid)
        self.assertIn("no degrees of freedom", result.covariance_reason)

    def test_degenerate_minimum_is_not_a_converged_one(self) -> None:
        """``r = x^2`` has the minimum 0 where the derivative vanishes.

        The solver cannot identify the parameter at the minimum: it reports
        that it did not converge, and the driver repeats that in the covariance
        reason and in a warning instead of calling the point checked.
        """
        result = least_squares_checked(lambda x: (x[0] ** 2, 0.0), [1.0])
        self.assertFalse(result.result.converged)
        self.assertFalse(result.covariance_valid)
        self.assertIn("did not report convergence", result.covariance_reason)
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertTrue(
            any("did not report convergence" in w for w in result.evidence.warnings)
        )


class JacobianFailureTests(unittest.TestCase):
    """A Jacobian that fails only at the returned point."""

    @staticmethod
    def _residual(x: tuple[float, ...]) -> tuple[float, ...]:
        """Return ``(x1 - 1, x2 - 2, x1 + x2 - 3)``, zero at ``(1, 2)``."""
        return (x[0] - 1.0, x[1] - 2.0, x[0] + x[1] - 3.0)

    def _solver_jacobian_calls(self) -> int:
        """Count the Jacobian calls the plain solver makes on this problem."""
        calls = 0

        def jac(x: tuple[float, ...]) -> list[list[float]]:
            """Return the exact Jacobian and count the call."""
            nonlocal calls
            calls += 1
            return [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

        least_squares(self._residual, [0.0, 0.0], jacobian=jac, tolerance=1e-8)
        return calls

    def _checked_with_bad_jacobian(self, bad: object) -> object:
        """Run the driver with a Jacobian that returns ``bad`` after the solve."""
        limit = self._solver_jacobian_calls()
        calls = 0

        def jac(x: tuple[float, ...]) -> object:
            """Return the exact Jacobian for the solver's calls, then ``bad``."""
            nonlocal calls
            calls += 1
            if calls > limit:
                return bad
            return [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

        return least_squares_checked(
            self._residual,
            [0.0, 0.0],
            jacobian=jac,  # type: ignore[arg-type]
            tolerance=1e-8,
        )

    def test_jacobian_of_wrong_shape_at_the_point(self) -> None:
        """Two rows for three residuals cannot be a Jacobian of ``r``."""
        result = self._checked_with_bad_jacobian([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertIsNone(result.gauss_newton_step)
        self.assertIsNone(result.jacobian_rank)
        self.assertFalse(result.covariance_valid)
        self.assertIn("unavailable", result.covariance_reason)
        self.assertTrue(
            any("shape does not match" in w for w in result.evidence.warnings)
        )

    def test_non_finite_jacobian_at_the_point(self) -> None:
        """A nan entry makes the first-order check impossible, not passed."""
        nan = float("nan")
        result = self._checked_with_bad_jacobian([[1.0, 0.0], [0.0, nan], [1.0, 1.0]])
        self.assertEqual(result.evidence.status, "limit_reached")
        self.assertIsNone(result.gauss_newton_step)
        self.assertFalse(result.covariance_valid)
        self.assertTrue(
            any("could not be evaluated" in w for w in result.evidence.warnings)
        )


class RestartTests(unittest.TestCase):
    """The restart loop keeps a restart only when the Gauss-Newton step shrank."""

    def test_loose_tolerance_is_tightened_by_restarts(self) -> None:
        """Rosenbrock's residual ``(10 (y - x^2), 1 - x)`` is zero only at (1, 1).

        With tolerance 0.1 from ``(-2, 2)`` the first solve stops far from the
        root (its Gauss-Newton step is larger than ``0.1``). Each restart that
        reduces the step is kept; the run ends with a checked status at the
        exact root, and every history entry records an improvement.
        """
        result = least_squares_checked(
            lambda x: (10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]),
            [-2.0, 2.0],
            tolerance=0.1,
        )
        history = result.evidence.precision_history
        self.assertGreaterEqual(result.evidence.counts["restarts"], 1)
        self.assertGreater(history[0].error_value, 0.1)
        self.assertTrue(all(step.improved for step in history))
        self.assertEqual(result.evidence.status, "checked")
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-8)
        self.assertAlmostEqual(result.x[1], 1.0, delta=1e-8)


if __name__ == "__main__":
    unittest.main()
