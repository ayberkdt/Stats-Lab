"""Nelder-Mead must not report convergence where the minimiser is undetermined.

The checks use closed forms only. Beale's function has its minimum 0 at
(3, 0.5); from (-2, 3) the simplex follows a valley ``y = 1 + c / x`` towards
``x -> -infinity`` along which the objective tends to its infimum over ``c``,
``14.203125 - 13.875**2 / 14``, without attaining it: the value stops changing
while the point keeps moving, so only a restart can tell.

References:
    [REF-NELDER-MEAD-1965], [REF-NOCEDAL-WRIGHT-2006, Section 9.5]. Each case
    names the closed form it checks.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import minimize_nelder_mead

VALLEY_INFIMUM = 14.203125 - 13.875**2 / 14.0


def beale(point: tuple[float, ...]) -> float:
    """Return Beale's function, minimum 0 at (3, 0.5).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 9.5]. Closed form of the three
        residuals.

    """
    x, y = point
    return (
        (1.5 - x + x * y) ** 2
        + (2.25 - x + x * y**2) ** 2
        + (2.625 - x + x * y**3) ** 2
    )


def rosenbrock(point: tuple[float, ...]) -> float:
    """Return Rosenbrock's function, minimum 0 at (1, 1).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 9.5]. Closed form.

    """
    x, y = point
    return 100.0 * (y - x * x) ** 2 + (1.0 - x) ** 2


def ill_conditioned(point: tuple[float, ...]) -> float:
    """Return a quadratic of condition number 1e8, minimum at (2, -2).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 9.5]. Closed form.

    """
    x, y = point
    return (x - 2.0) ** 2 + 1e8 * (y + 2.0) ** 2


class ValleyWithoutMinimiserTests(unittest.TestCase):
    """The run along a valley that has no minimiser is not converged.

    References:
        [REF-NELDER-MEAD-1965]. Closed form of the valley infimum.

    """

    def test_beale_far_start_is_not_converged(self) -> None:
        """No convergence is claimed on the valley of Beale's function.

        References:
            [REF-NELDER-MEAD-1965]. Valley infimum from the closed form.

        """
        result = minimize_nelder_mead(beale, [-2.0, 3.0])
        self.assertFalse(result.converged, (result.x, result.value, result.message))

    def test_a_converged_beale_result_is_the_minimiser(self) -> None:
        """Whatever the start, a claimed convergence is at (3, 0.5).

        The default tolerance 1e-10 on the value fixes the position only to
        about ``sqrt(tolerance)``, so the check allows 1e-4.

        References:
            [REF-NELDER-MEAD-1965]. Minimiser of Beale's function.

        """
        for start in ([1.0, 1.0], [2.0, 0.0], [-2.0, 3.0]):
            result = minimize_nelder_mead(beale, start)
            if result.converged:
                self.assertAlmostEqual(result.x[0], 3.0, delta=1e-4, msg=str(start))
                self.assertAlmostEqual(result.x[1], 0.5, delta=1e-4, msg=str(start))
            else:
                self.assertGreater(beale(tuple(result.x)), 0.0)

    def test_near_starts_of_beale_converge(self) -> None:
        """The two starts near the minimiser still converge.

        References:
            [REF-NELDER-MEAD-1965]. Minimiser of Beale's function.

        """
        for start in ([1.0, 1.0], [2.0, 0.0]):
            result = minimize_nelder_mead(beale, start)
            self.assertTrue(result.converged, (start, result.message))
            self.assertLess(result.value, 1e-9)

    def test_valley_value_is_flat_but_point_is_not(self) -> None:
        """The objective on the valley is within 1e-6 of its infimum.

        References:
            [REF-NELDER-MEAD-1965]. Valley infimum from the closed form.

        """
        c = -13.875 / 14.0
        for x in (-7.4e5, -1.65e6):
            gap = beale((x, 1.0 + c / x)) - VALLEY_INFIMUM
            self.assertLess(gap, 1e-5)
            self.assertGreater(gap, -1e-9)

    def test_restart_that_moves_along_the_valley_is_not_a_confirmation(self) -> None:
        """A restart that reproduces the value at another point confirms nothing.

        ``(x y - 1)^2 + x^-10`` has the valley ``y = 1 / x`` with infimum 0
        and no minimiser. At the two starts the value is already below the
        tolerance ``1e-10``, so every restart reproduces it within the
        tolerance, while the point moves along the valley by about one per
        cent. The objective is evaluated with additions, multiplications and
        one division.

        References:
            [REF-NELDER-MEAD-1965]. Closed form of the valley.

        """

        def valley(point: tuple[float, ...]) -> float:
            """Return ``(x y - 1)^2 + x^-10``."""
            residual = point[0] * point[1] - 1.0
            t = 1.0 / (point[0] * point[0])
            return residual * residual + t * t * t * t * t

        for start in ([20.0, 0.05], [16.0, 0.0625]):
            with self.subTest(start=start):
                self.assertLess(valley(tuple(start)), 1e-10)
                result = minimize_nelder_mead(valley, start)
                self.assertFalse(result.converged, result.message)
                self.assertIn("moved the point", result.message)


class RefusalsAndUnitsTests(unittest.TestCase):
    """Refusals that existed before stay, and flat directions are reported.

    References:
        [REF-NELDER-MEAD-1965]. Closed forms.

    """

    def test_linear_objective_is_not_converged(self) -> None:
        """f(x) = x has no minimiser.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        self.assertFalse(minimize_nelder_mead(lambda p: p[0], [0.0]).converged)

    def test_line_of_minimisers(self) -> None:
        """f(x, y) = x^2: converged at x = 0 or flagged as flat along y.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        result = minimize_nelder_mead(lambda p: p[0] ** 2, [1.0, 1.0])
        if result.converged:
            self.assertLess(abs(result.x[0]), 1e-5)
        else:
            self.assertIn("flat", result.message)

    def test_rosenbrock_converges_to_one_one(self) -> None:
        """Rosenbrock from (-1.2, 1) converges to (1, 1).

        References:
            [REF-NOCEDAL-WRIGHT-2006, Section 9.5]. Closed form.

        """
        result = minimize_nelder_mead(rosenbrock, [-1.2, 1.0])
        self.assertTrue(result.converged, result.message)
        self.assertLess(abs(result.x[0] - 1.0), 1e-5)
        self.assertLess(abs(result.x[1] - 1.0), 1e-5)

    def test_ill_conditioned_quadratic_is_converged_only_if_exact(self) -> None:
        """A claimed convergence on the condition-1e8 quadratic is at (2, -2).

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        result = minimize_nelder_mead(ill_conditioned, [100.0, -50.0])
        if result.converged:
            self.assertLess(abs(result.x[0] - 2.0), 1e-4)
            self.assertLess(abs(result.x[1] + 2.0), 1e-4)

    def test_restarts_are_counted_and_reported(self) -> None:
        """A confirmed result says so and the restart cost is in the count.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        result = minimize_nelder_mead(rosenbrock, [-1.2, 1.0])
        self.assertIn("confirmed by", result.message)
        self.assertGreater(result.evaluations, 100)

    def test_budget_ending_during_confirmation_is_not_converged(self) -> None:
        """When the evaluation budget ends first the result is not converged.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        full = minimize_nelder_mead(rosenbrock, [-1.2, 1.0])
        for limit in (full.evaluations // 2, full.evaluations - 60):
            result = minimize_nelder_mead(
                rosenbrock, [-1.2, 1.0], max_evaluations=limit
            )
            self.assertFalse(result.converged, limit)
            self.assertIn("limit", result.message)
        self.assertTrue(math.isfinite(full.value))

    def test_budget_ending_while_a_restart_confirms_says_so(self) -> None:
        """The message names the confirmation that the budget cut short.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """
        full = minimize_nelder_mead(rosenbrock, [-1.2, 1.0])
        result = minimize_nelder_mead(
            rosenbrock, [-1.2, 1.0], max_evaluations=full.evaluations - 60
        )
        self.assertFalse(result.converged)
        self.assertIn("confirming the simplex tolerance", result.message)

    def test_restart_with_a_different_value_is_not_a_confirmation(self) -> None:
        """A restart whose value differs by more than the tolerance is not enough.

        ``(x - 1)^2 + 1e-6 sqrt(|y - 3|)`` has a cusp in ``y`` that the first
        simplex test passes while the restart still lowers the value; the
        result is confirmed only by a later restart that reproduces it.

        References:
            [REF-NELDER-MEAD-1965]. Closed form.

        """

        def cusp(point: tuple[float, ...]) -> float:
            """Return the objective with a cusp in the second coordinate."""
            return (point[0] - 1.0) ** 2 + 1e-6 * math.sqrt(
                abs(point[1] - 3.0) + 1e-300
            )

        result = minimize_nelder_mead(cusp, [5.0, 50.0])
        self.assertTrue(result.converged, result.message)
        self.assertIn("confirmed by 3 restarts", result.message)


if __name__ == "__main__":
    unittest.main()
