"""Guard branches of the sequential quadratic programming method.

The problem is ``min x**2 + y**2`` subject to ``x + y = 1``. The Lagrange
conditions ``2x + lambda = 0`` and ``2y + lambda = 0`` with ``x + y = 1`` give
the solution ``(1/2, 1/2)`` and ``lambda = -1``. The helpers of the damped BFGS
update are checked against the formulas of their docstrings: the update is
skipped when ``s'B s`` is not positive, the first scale is ``1`` for a zero
step, and a matrix is positive definite only if it is finite and symmetric
enough for the eigenvalue iteration.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from unittest import mock

from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    minimize_sqp,
)
from uncertis.numerics.optimize.constrained import sqp
from uncertis.numerics.optimize.constrained.nlp import NLPEvaluationError
from uncertis.numerics.optimize.constrained.sqp import (
    _bfgs_update,
    _first_scale,
    _is_positive_definite,
)


def line_problem(scale: float = 1.0, **overrides) -> NonlinearProblem:
    """Return ``min x**2 + y**2`` subject to ``scale (x + y - 1) = 0``."""
    fields = {
        "dimension": 2,
        "objective": lambda x: x[0] ** 2 + x[1] ** 2,
        "gradient": lambda x: (2.0 * x[0], 2.0 * x[1]),
        "hessian": lambda _x: ((2.0, 0.0), (0.0, 2.0)),
        "equality": ConstraintBlock(
            "equality",
            1,
            lambda x: (scale * (x[0] + x[1] - 1.0),),
            jacobian=lambda _x: ((scale, scale),),
            hessian=lambda _x, _w: ((0.0, 0.0), (0.0, 0.0)),
        ),
    }
    fields.update(overrides)
    return NonlinearProblem(**fields)


class SQPArguments(unittest.TestCase):
    """Bad arguments are refused before any evaluation."""

    def test_iteration_limit_must_be_positive(self) -> None:
        """``max_iterations = 0`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            minimize_sqp(line_problem(), (0.0, 0.0), max_iterations=0)

    def test_initial_multiplier_lengths(self) -> None:
        """Two equality multipliers for one equality row are refused."""
        with self.assertRaisesRegex(ValueError, "initial multipliers must match"):
            minimize_sqp(line_problem(), (0.0, 0.0), equality_multipliers0=(0.0, 0.0))


class SQPStartHandling(unittest.TestCase):
    """The start is checked, the derivative check can pass, and budgets hold."""

    def test_derivative_check_that_passes_lets_the_run_continue(self) -> None:
        """With exact derivatives the checked run reaches ``(1/2, 1/2)``.

        The solution of the Lagrange conditions is ``(1/2, 1/2)``; the
        tolerance ``1e-6`` is far above the KKT tolerance ``1e-8`` of a
        problem solved in one quadratic step.
        """
        result = minimize_sqp(line_problem(), (0.0, 0.0), check_derivatives=True)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.equality_multipliers[0], -1.0, delta=1e-6)

    def test_derivative_check_outside_the_domain(self) -> None:
        """A gradient that raises at the start is a ``nonfinite`` start, not a crash."""

        def gradient(_x):
            raise ValueError("outside the domain")

        result = minimize_sqp(
            line_problem(gradient=gradient), (0.0, 0.0), check_derivatives=True
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.x, (0.0, 0.0))
        self.assertTrue(math.isnan(result.value))

    def test_budget_exhausted_at_the_start(self) -> None:
        """One evaluation is not enough to evaluate the start."""
        result = minimize_sqp(line_problem(max_evaluations=1), (0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertEqual(result.iterations, 0)
        self.assertIn("budget exhausted at the start", result.message)

    def test_residual_that_overflows_is_not_a_solution(self) -> None:
        """A multiplier of ``1e308`` times a Jacobian of ``10`` overflows.

        The stationarity residual is infinite at the start, so the run stops
        with ``nonfinite`` at iteration ``0`` and does not report convergence.
        """
        result = minimize_sqp(
            line_problem(scale=10.0), (0.0, 0.0), equality_multipliers0=(1e308,)
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertEqual(result.iterations, 0)
        self.assertIn("not finite", result.message)

    def test_exact_hessian_outside_the_domain(self) -> None:
        """A Hessian callback raising ``ValueError`` stops the run as ``nonfinite``."""

        def hessian(_x):
            raise ValueError("outside the domain")

        result = minimize_sqp(
            line_problem(hessian=hessian), (0.0, 0.0), hessian="exact"
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertIn("Hessian not evaluable", result.message)


class BFGSHelpers(unittest.TestCase):
    """The helpers of the damped BFGS update at their degenerate inputs."""

    def test_zero_step_skips_the_update(self) -> None:
        """``s = 0`` gives ``s'B s = 0``: ``B`` is returned and the update skipped."""
        identity = ((1.0, 0.0), (0.0, 1.0))
        new, damped, skipped = _bfgs_update(identity, (0.0, 0.0), (1.0, 1.0))
        self.assertEqual(new, identity)
        self.assertFalse(damped)
        self.assertTrue(skipped)

    def test_non_finite_curvature_skips_the_update(self) -> None:
        """A nan in ``y`` makes ``s'y`` nan: the update is skipped."""
        identity = ((1.0, 0.0), (0.0, 1.0))
        new, damped, skipped = _bfgs_update(identity, (1.0, 0.0), (math.nan, 1.0))
        self.assertEqual(new, identity)
        self.assertFalse(damped)
        self.assertTrue(skipped)

    def test_first_scale_of_a_zero_step(self) -> None:
        """``s = 0`` leaves the scale of the identity at ``1``."""
        self.assertEqual(_first_scale((0.0, 0.0), (3.0, 4.0)), 1.0)

    def test_matrix_with_a_non_finite_entry_is_not_positive_definite(self) -> None:
        """An infinite entry is refused before any eigenvalue is formed."""
        self.assertFalse(_is_positive_definite(((math.inf, 0.0), (0.0, 1.0))))

    def test_matrix_the_eigenvalue_iteration_cannot_handle(self) -> None:
        """A strongly asymmetric matrix is not accepted as positive definite."""
        self.assertFalse(_is_positive_definite(((1.0, 2.0), (0.0, 1.0))))

    def test_identity_is_positive_definite(self) -> None:
        """The identity has both eigenvalues ``1``."""
        self.assertTrue(_is_positive_definite(((1.0, 0.0), (0.0, 1.0))))


def maratos() -> NonlinearProblem:
    """Return ``min 2 (x**2 + y**2 - 1) - x`` on the unit circle.

    The solution is ``(1, 0)`` with ``lambda = -3/2``: ``(4x - 1, 4y) +
    lambda (2x, 2y) = 0`` gives ``3 + 2 lambda = 0``. Started on the circle
    the full step is rejected by the merit function (Maratos effect), which
    is where the second-order correction is tried.
    """
    return NonlinearProblem(
        2,
        lambda x: 2.0 * (x[0] ** 2 + x[1] ** 2 - 1.0) - x[0],
        lambda x: (4.0 * x[0] - 1.0, 4.0 * x[1]),
        hessian=lambda _x: ((4.0, 0.0), (0.0, 4.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda _x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


MARATOS_START = (math.cos(0.3), math.sin(0.3))


def run_maratos():
    """Run the exact-Hessian method on the Maratos problem from its start."""
    return minimize_sqp(
        maratos(), MARATOS_START, equality_multipliers0=(-1.5,), hessian="exact"
    )


class RefusedSecondOrderCorrection(unittest.TestCase):
    """A correction that cannot be used leaves the plain line search in charge."""

    def _converged_after_refusal(self, result) -> None:
        """Check that the run reaches ``(1, 0)`` with ``lambda = -3/2``."""
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(result.equality_multipliers[0], -1.5, delta=1e-5)
        self.assertGreaterEqual(result.second_order_tried, 1)

    def test_baseline_accepts_a_correction(self) -> None:
        """Without interference the correction is accepted at least once."""
        result = run_maratos()
        self.assertEqual(result.status, "converged")
        self.assertGreaterEqual(result.second_order_accepted, 1)

    def test_correction_subproblem_not_solved(self) -> None:
        """The second quadratic program reports a failure: the step is halved."""
        original = sqp._solve_plain
        calls = []

        def second_fails(*args):
            result = original(*args)
            calls.append(1)
            if len(calls) == 2:
                return dataclasses.replace(result, status="max_iterations")
            return result

        with mock.patch.object(sqp, "_solve_plain", second_fails):
            result = run_maratos()
        self._converged_after_refusal(result)

    def test_corrected_point_outside_the_domain(self) -> None:
        """The corrected point cannot be evaluated: the first trial is halved."""
        original = sqp._evaluate_values
        calls = []

        def second_fails(counted, point):
            calls.append(point)
            if len(calls) == 2:
                raise NLPEvaluationError("outside the domain")
            return original(counted, point)

        with mock.patch.object(sqp, "_evaluate_values", second_fails):
            result = run_maratos()
        self._converged_after_refusal(result)

    def test_corrected_point_without_derivatives(self) -> None:
        """The corrected point passes the merit test but its derivatives fail."""
        original_values = sqp._evaluate_values
        original_all = sqp._evaluate_all
        points = []

        def recording(counted, point):
            points.append(tuple(point))
            return original_values(counted, point)

        def refusing(counted, point, *rest):
            if len(points) >= 2 and tuple(point) == points[1]:
                raise NLPEvaluationError("derivatives not defined here")
            return original_all(counted, point, *rest)

        with (
            mock.patch.object(sqp, "_evaluate_values", recording),
            mock.patch.object(sqp, "_evaluate_all", refusing),
        ):
            result = run_maratos()
        self._converged_after_refusal(result)


if __name__ == "__main__":
    unittest.main()
