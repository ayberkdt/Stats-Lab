"""Guard-branch tests of the constrained optimizers.

Two groups are covered.

``restore_feasibility`` must name the true reason when it gives up: a residual
or Jacobian entry that is not finite is not a damping problem. The cases are
a non-finite value at the entry point and one that first appears at a trial
point; the reasons of the finite neighbours (a stationary violation, a damped
success) are checked on the same routine.

The interior point methods must end with their documented ``"nonfinite"``
status when the Newton step overflows although the gradient and the Hessian
are finite, instead of raising from a linear solve. The model is the quadratic
``f(x) = h x^2 / 2 + g x`` with the callbacks ``f' = g`` (constant) and
``f'' = h``; its Newton step from ``x = 0`` is ``-g / h``, which does not fit in
a float when ``|g| / h`` exceeds about ``1.8e308``. The expected values of the
finite neighbours come from the closed form ``x* = -g / h``. A callback that
returns a non-finite Hessian keeps the outcome its documentation states.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg import from_dense
from uncertis.numerics.optimize import (
    NonlinearProblem,
    minimize_interior_point,
    restore_feasibility,
)
from uncertis.numerics.optimize.constrained.interior_point import _finite_residual
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseNonlinearProblem,
    minimize_interior_point_sparse,
)

NOT_FINITE = "not finite"


def quadratic(gradient: float, curvature: float) -> NonlinearProblem:
    """Return ``min curvature x^2 / 2 + gradient x`` with the exact callbacks."""
    return NonlinearProblem(
        1,
        lambda x: 0.5 * curvature * x[0] ** 2 + gradient * x[0],
        lambda x: (gradient + curvature * x[0],),
        hessian=lambda x: ((curvature,),),
    )


def quadratic_sparse(gradient: float, curvature: float) -> SparseNonlinearProblem:
    """Return the same quadratic as a sparse problem."""
    return SparseNonlinearProblem(
        1,
        lambda x: 0.5 * curvature * x[0] ** 2 + gradient * x[0],
        lambda x: (gradient + curvature * x[0],),
        lambda x: from_dense(((curvature,),)),
    )


def overflowing(gradient: float, curvature: float) -> NonlinearProblem:
    """Return a problem with a constant gradient whose Newton step overflows."""
    return NonlinearProblem(
        1,
        lambda x: 0.0,
        lambda x: (gradient,),
        hessian=lambda x: ((curvature,),),
    )


def overflowing_sparse(gradient: float, curvature: float) -> SparseNonlinearProblem:
    """Return the sparse counterpart of :func:`overflowing`."""
    return SparseNonlinearProblem(
        1,
        lambda x: 0.0,
        lambda x: (gradient,),
        lambda x: from_dense(((curvature,),)),
    )


class RestorationNonFiniteReason(unittest.TestCase):
    """A non-finite residual or Jacobian is reported as such."""

    def assert_nonfinite(self, outcome, x0=(0.0,)) -> None:
        """Check the failure, the untouched entry point and the reason."""
        self.assertFalse(outcome.success)
        self.assertFalse(outcome.stationary)
        self.assertEqual(outcome.x, x0)
        self.assertIn(NOT_FINITE, outcome.reason)
        self.assertNotIn("damping", outcome.reason)
        self.assertNotIn("stationary", outcome.reason)

    def test_entry_point_not_finite(self) -> None:
        """Each of nan and inf, in the residual or in the Jacobian, is named."""
        for bad in (math.nan, math.inf, -math.inf):
            for where, measure in (
                ("jacobian", lambda x, b=bad: ([1.0], [(b,)])),
                ("residual", lambda x, b=bad: ([b], [(1.0,)])),
            ):
                with self.subTest(value=bad, where=where):
                    outcome = restore_feasibility(measure, [0.0], lambda x: False)
                    self.assert_nonfinite(outcome)
                    self.assertEqual((outcome.steps, outcome.rejected), (0, 0))

    def test_not_finite_at_a_later_trial(self) -> None:
        """A value that is finite at the entry and not finite elsewhere is named."""
        for bad in (math.nan, math.inf):
            with self.subTest(value=bad):

                def measure(x, b=bad):
                    if x[0] == 0.0:
                        return [-1.0], [(1.0,)]
                    return [b], [(1.0,)]

                outcome = restore_feasibility(measure, [0.0], lambda x: False)
                self.assert_nonfinite(outcome)
                self.assertGreater(outcome.rejected, 0)
                self.assertEqual(outcome.violation_end, 0.5)

    def test_reason_follows_the_last_rejected_trial(self) -> None:
        """A finite rejected trial after a non-finite one gives the damping reason."""
        calls = [0]

        def measure(x):
            if x[0] == 0.0:
                return [-1.0], [(1.0,)]
            calls[0] += 1
            if calls[0] == 1:
                return [math.nan], [(1.0,)]
            return [5.0], [(1.0,)]

        outcome = restore_feasibility(measure, [0.0], lambda x: False)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.reason, "the damping grew beyond 1e12")

    def test_finite_neighbours_keep_their_reasons(self) -> None:
        """A zero Jacobian is stationary; a linear residual is restored."""
        stuck = restore_feasibility(lambda x: ([1.0], [(0.0,)]), [0.0], lambda x: False)
        self.assertTrue(stuck.stationary)
        self.assertEqual(
            stuck.reason, "the violation is stationary at a positive value"
        )
        for scale in (1e-3, 1.0, 1e3, 1e6):
            for sign in (1.0, -1.0):
                with self.subTest(scale=scale, sign=sign):
                    outcome = restore_feasibility(
                        lambda x, c=sign * scale: ([c * (x[0] - 1.0)], [(c,)]),
                        [0.0],
                        lambda x: abs(x[0] - 1.0) < 1e-3,
                    )
                    self.assertTrue(outcome.success)
                    self.assertAlmostEqual(outcome.x[0], 1.0, delta=1e-3)
                    self.assertEqual(
                        outcome.reason,
                        "an acceptable point with reduced infeasibility was found",
                    )


class InteriorPointOverflowingStep(unittest.TestCase):
    """The dense interior point names an overflowing Newton step."""

    def test_step_overflow_is_nonfinite(self) -> None:
        """``|g| / h`` beyond the float range ends with ``"nonfinite"``."""
        for gradient, curvature in (
            (1e200, 1e-250),
            (-1e200, 1e-250),
            (1e200, 1e-200),
            (-1e200, 1e-200),
            (1e300, 1e-10),
            (-1e300, 1e-10),
        ):
            with self.subTest(gradient=gradient, curvature=curvature):
                result = minimize_interior_point(
                    overflowing(gradient, curvature), (0.0,)
                )
                self.assertFalse(result.converged)
                self.assertEqual(result.status, "nonfinite")
                self.assertEqual(result.x, (0.0,))
                self.assertIn(NOT_FINITE, result.message)

    def test_finite_neighbours_still_converge(self) -> None:
        """The quadratic reaches ``x* = -g / h`` where the step is finite."""
        for gradient in (1.0, -3.0, 1e3):
            for curvature in (1.0, 0.5, 40.0):
                with self.subTest(gradient=gradient, curvature=curvature):
                    result = minimize_interior_point(
                        quadratic(gradient, curvature), (0.0,)
                    )
                    self.assertEqual(result.status, "converged")
                    expected = -gradient / curvature
                    self.assertAlmostEqual(
                        result.x[0], expected, delta=1e-6 * max(1.0, abs(expected))
                    )

    def test_huge_but_representable_step_is_not_a_success(self) -> None:
        """A step of about ``1e300`` is finite and is not reported as converged."""
        result = minimize_interior_point(overflowing(1e200, 1e-100), (0.0,))
        self.assertFalse(result.converged)
        self.assertTrue(all(math.isfinite(v) for v in result.x))

    def test_residual_helper_refuses_overflowing_sums(self) -> None:
        """Finite products whose sum leaves the float range give no residual."""
        self.assertIsNone(_finite_residual((0.0,), ((1e308, 1e308),), (1.0, 1.0)))
        self.assertIsNone(_finite_residual((0.0,), ((1.0, 0.0),), (math.inf, 1.0)))
        self.assertEqual(
            _finite_residual((3.0, 1.0), ((1.0, 1.0), (0.0, 2.0)), (1.0, 0.5)),
            (1.5, 0.0),
        )

    def test_nonfinite_hessian_callback_keeps_its_outcome(self) -> None:
        """A nan or inf Hessian is ``"nonfinite"`` with the callback named."""
        for curvature in (math.nan, math.inf):
            with self.subTest(curvature=curvature):
                result = minimize_interior_point(overflowing(1.0, curvature), (0.0,))
                self.assertEqual(result.status, "nonfinite")
                self.assertIn("Hessian", result.message)

    def test_nonfinite_gradient_callback_keeps_its_outcome(self) -> None:
        """A nan or inf gradient at the start is ``"nonfinite"``."""
        for gradient in (math.nan, math.inf):
            with self.subTest(gradient=gradient):
                result = minimize_interior_point(overflowing(gradient, 1.0), (0.0,))
                self.assertEqual(result.status, "nonfinite")
                self.assertIn("gradient", result.message)


class SparseInteriorPointOverflowingStep(unittest.TestCase):
    """The sparse interior point (direct route) names an overflowing step."""

    def test_step_overflow_is_nonfinite(self) -> None:
        """``|g| / h`` beyond the float range ends with ``"nonfinite"``."""
        for gradient, curvature in (
            (1e200, 1e-250),
            (-1e200, 1e-250),
            (1e200, 1e-200),
            (-1e200, 1e-200),
        ):
            with self.subTest(gradient=gradient, curvature=curvature):
                result = minimize_interior_point_sparse(
                    overflowing_sparse(gradient, curvature), (0.0,)
                )
                self.assertFalse(result.converged)
                self.assertEqual(result.status, "nonfinite")
                self.assertEqual(result.x, (0.0,))
                self.assertIn(NOT_FINITE, result.message)

    def test_finite_neighbours_still_converge(self) -> None:
        """The quadratic reaches ``x* = -g / h`` where the step is finite."""
        for gradient in (1.0, -3.0, 1e3):
            for curvature in (1.0, 0.5, 40.0):
                with self.subTest(gradient=gradient, curvature=curvature):
                    result = minimize_interior_point_sparse(
                        quadratic_sparse(gradient, curvature), (0.0,)
                    )
                    self.assertEqual(result.status, "converged")
                    expected = -gradient / curvature
                    self.assertAlmostEqual(
                        result.x[0], expected, delta=1e-6 * max(1.0, abs(expected))
                    )

    def test_nonfinite_hessian_callback_keeps_its_outcome(self) -> None:
        """A nan or inf Hessian is ``"nonfinite"``."""
        for curvature in (math.nan, math.inf):
            with self.subTest(curvature=curvature):
                result = minimize_interior_point_sparse(
                    overflowing_sparse(1.0, curvature), (0.0,)
                )
                self.assertEqual(result.status, "nonfinite")


if __name__ == "__main__":
    unittest.main()
