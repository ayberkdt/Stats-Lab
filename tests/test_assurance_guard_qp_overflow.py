"""Guard-branch tests: a solution that overflows is reported, not raised.

A quadratic program with finite data can have a solution that no float holds:
``min h x^2 / 2 + q x`` has ``x = -q / h``, which is ``-1e450`` for ``h = 1e-250``
and ``q = 1e200``. The routines below must say so in their documented result
instead of passing the infinity to a validator that complains about the
argument:

* ``solve_equality_qp`` ends with status ``"nonfinite"``, no point and the stop
  reason ``"solution_not_finite"`` on every route;
* ``solve_convex_qp`` ends with status ``"breakdown"`` and the same reason;
* ``minimize_sqp`` ends with its status ``"nonfinite"`` and the last finite
  iterate;
* ``solve_symmetric_indefinite`` raises ``SolutionOverflowError``, a subclass of
  ``ValueError``, for a finite system whose solution overflows;
* the sparse interior point ends with ``"nonfinite"`` on the matrix-free route.

The expected values of the neighbours that stay finite come from closed forms:
``x = -q / h`` for the one-variable quadratic, and the Lagrange conditions
solved by hand for the constrained case (written in the test).
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg import from_dense
from uncertis.numerics.linalg.kkt import (
    SolutionOverflowError,
    solve_symmetric_indefinite,
)
from uncertis.numerics.optimize import (
    NonlinearProblem,
    minimize_sqp,
    solve_convex_qp,
    solve_equality_qp,
)
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseNonlinearProblem,
    minimize_interior_point_sparse,
)

METHODS = ("auto", "kkt", "schur", "nullspace")
OVERFLOWING = ((1e-250, 1e200), (1e-250, -1e200), (1e-200, 1e200), (1e-200, -1e200))


def overflowing_problem(gradient: float, curvature: float) -> NonlinearProblem:
    """Return a problem with a constant gradient whose Newton step overflows."""
    return NonlinearProblem(
        1,
        lambda x: 0.0,
        lambda x: (gradient,),
        hessian=lambda x: ((curvature,),),
    )


def quadratic_problem(gradient: float, curvature: float) -> NonlinearProblem:
    """Return ``min curvature x^2 / 2 + gradient x``."""
    return NonlinearProblem(
        1,
        lambda x: 0.5 * curvature * x[0] ** 2 + gradient * x[0],
        lambda x: (gradient + curvature * x[0],),
        hessian=lambda x: ((curvature,),),
    )


class EqualityQPOverflow(unittest.TestCase):
    """``solve_equality_qp`` names a solution that is not representable."""

    def assert_nonfinite(self, result) -> None:
        """Check status, flags, absence of a point and the reason."""
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)
        self.assertEqual(result.stop_reason, "solution_not_finite")

    def test_unconstrained_sweep(self) -> None:
        """Every route and sign reports the overflow."""
        for curvature, linear in OVERFLOWING:
            for method in METHODS:
                with self.subTest(h=curvature, q=linear, method=method):
                    result = solve_equality_qp(
                        ((curvature,),), (linear,), method=method
                    )
                    self.assert_nonfinite(result)

    def test_constrained(self) -> None:
        """With a row ``x2 = 1`` the free variable ``x1`` still overflows."""
        for method in METHODS:
            with self.subTest(method=method):
                result = solve_equality_qp(
                    ((1e-250, 0.0), (0.0, 1e-250)),
                    (1e200, 0.0),
                    ((0.0, 1.0),),
                    (1.0,),
                    method=method,
                )
                self.assert_nonfinite(result)

    def test_neighbours_keep_their_answers(self) -> None:
        """A step of ``1e300`` and ordinary data are solved as before."""
        for method in METHODS:
            with self.subTest(method=method):
                big = solve_equality_qp(((1e-100,),), (1e200,), method=method)
                self.assertTrue(big.converged)
                self.assertAlmostEqual(big.x[0] / -1e300, 1.0, delta=1e-9)
        # min x1^2 + 2 x2^2 + 2 x1 - 4 x2 with x1 + x2 = 1: the conditions
        # 2 x1 + 2 + l = 0, 4 x2 - 4 + l = 0 give l = -4/3, x = (-1/3, 4/3).
        for method in METHODS:
            with self.subTest(method=method, case="ordinary"):
                result = solve_equality_qp(
                    ((2.0, 0.0), (0.0, 4.0)),
                    (2.0, -4.0),
                    ((1.0, 1.0),),
                    (1.0,),
                    method=method,
                )
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.x[0], -1.0 / 3.0, places=12)
                self.assertAlmostEqual(result.x[1], 4.0 / 3.0, places=12)

    def test_invalid_argument_still_raises(self) -> None:
        """A non-finite argument is still refused with a ValueError."""
        with self.assertRaisesRegex(ValueError, "finite"):
            solve_equality_qp(((1.0,),), (math.nan,))


class ConvexQPOverflow(unittest.TestCase):
    """``solve_convex_qp`` ends with ``"breakdown"`` and the true reason."""

    def test_sweep(self) -> None:
        """With and without an inequality row the overflow is named."""
        for curvature, linear in OVERFLOWING:
            for rows, bound in ((None, None), (((1.0,),), (5.0,))):
                with self.subTest(h=curvature, q=linear, rows=rows):
                    result = solve_convex_qp(
                        ((curvature,),),
                        (linear,),
                        None,
                        None,
                        rows,
                        bound,
                        x0=(0.0,),
                    )
                    self.assertEqual(result.status, "breakdown")
                    self.assertFalse(result.converged)
                    self.assertEqual(result.stop_reason, "solution_not_finite")
                    self.assertIsNone(result.x)

    def test_neighbours(self) -> None:
        """``min x^2/2 - 3x`` with ``x <= 1`` has the solution ``x = 1``."""
        result = solve_convex_qp(((1.0,),), (-3.0,), None, None, ((1.0,),), (1.0,))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 1.0, places=12)
        big = solve_convex_qp(((1e-100,),), (1e200,))
        self.assertTrue(big.converged)
        self.assertAlmostEqual(big.x[0] / -1e300, 1.0, delta=1e-9)


class SQPOverflow(unittest.TestCase):
    """``minimize_sqp`` ends with ``"nonfinite"`` instead of raising."""

    def test_sweep(self) -> None:
        """The overflowing step is reported with the start as last iterate."""
        for curvature, gradient in OVERFLOWING:
            with self.subTest(h=curvature, g=gradient):
                result = minimize_sqp(
                    overflowing_problem(gradient, curvature),
                    (0.0,),
                    hessian="exact",
                )
                self.assertEqual(result.status, "nonfinite")
                self.assertFalse(result.converged)
                self.assertEqual(result.x, (0.0,))
                self.assertIn("not finite", result.message)

    def test_neighbours(self) -> None:
        """The quadratic reaches ``x = -g / h`` where the step is finite."""
        for gradient, curvature in ((1.0, 1.0), (-3.0, 0.5), (1e3, 40.0)):
            with self.subTest(g=gradient, h=curvature):
                result = minimize_sqp(
                    quadratic_problem(gradient, curvature), (0.0,), hessian="exact"
                )
                self.assertEqual(result.status, "converged")
                expected = -gradient / curvature
                self.assertAlmostEqual(
                    result.x[0], expected, delta=1e-6 * max(1.0, abs(expected))
                )


class LinearAlgebraOverflow(unittest.TestCase):
    """The indefinite solve names an overflow with its own subclass."""

    def test_indefinite_solve(self) -> None:
        """A finite system with an overflowing solution raises the subclass."""
        for value in (1e200, -1e200):
            with self.subTest(rhs=value):
                with self.assertRaises(SolutionOverflowError) as caught:
                    solve_symmetric_indefinite(((1e-250,),), (value,))
                self.assertIsInstance(caught.exception, ValueError)
                self.assertIn("not representable", str(caught.exception))

    def test_indefinite_solve_neighbours(self) -> None:
        """``[[2, 1], [1, 3]] x = (3, 5)`` has the solution ``(4/5, 7/5)``."""
        solved = solve_symmetric_indefinite(((2.0, 1.0), (1.0, 3.0)), (3.0, 5.0))
        self.assertAlmostEqual(solved.solution[0], 0.8, places=14)
        self.assertAlmostEqual(solved.solution[1], 1.4, places=14)


class MatrixFreeOverflow(unittest.TestCase):
    """The matrix-free sparse interior point names an overflowing step."""

    def problem(self, gradient: float, curvature: float) -> SparseNonlinearProblem:
        """Return a convex problem with a constant gradient."""
        return SparseNonlinearProblem(
            1,
            lambda x: 0.0,
            lambda x: (gradient,),
            lambda x: from_dense(((curvature,),)),
            convex=True,
        )

    def test_sweep(self) -> None:
        """Each sign, where the preconditioned right-hand side overflows."""
        for curvature, gradient in ((1e-250, 1e200), (1e-250, -1e200), (1e-250, 1e300)):
            with self.subTest(h=curvature, g=gradient):
                result = minimize_interior_point_sparse(
                    self.problem(gradient, curvature), (0.0,), route="matrix_free"
                )
                self.assertEqual(result.status, "nonfinite")
                self.assertFalse(result.converged)
                self.assertEqual(result.x, (0.0,))
                self.assertIn("not finite", result.message)

    def test_neighbours(self) -> None:
        """The quadratic reaches ``x = -g / h`` where the step is finite."""
        for gradient, curvature in ((1.0, 1.0), (-3.0, 0.5)):
            with self.subTest(g=gradient, h=curvature):
                problem = SparseNonlinearProblem(
                    1,
                    lambda x, g=gradient, h=curvature: 0.5 * h * x[0] ** 2 + g * x[0],
                    lambda x, g=gradient, h=curvature: (g + h * x[0],),
                    lambda x, h=curvature: from_dense(((h,),)),
                    convex=True,
                )
                result = minimize_interior_point_sparse(
                    problem, (0.0,), route="matrix_free"
                )
                self.assertEqual(result.status, "converged")
                self.assertAlmostEqual(result.x[0], -gradient / curvature, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
