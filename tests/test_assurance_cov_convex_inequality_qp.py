"""Guard branches of the inequality-constrained convex QP solver.

Expected values come from hand derivations written in each docstring: the
projection of a point on a half plane, exact rational arithmetic for the
certificate checks (``fractions.Fraction``), and the documented statuses for
the refusals. A status other than ``converged`` must carry no point presented
as a solution.

A few private helpers are called directly where their docstring states an
exact contract (a certificate that must be refused, a point that must not be
invented) and no small public problem reaches the refusal.

References:
    [EQ-OPT-QP-001], [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006, Section 16.5]
    for the active-set method.

"""

from __future__ import annotations

import unittest
from fractions import Fraction
from unittest import mock

from uncertis.numerics.optimize.convex import inequality_qp
from uncertis.numerics.optimize.convex.inequality_qp import (
    _Config,
    _farkas_exact,
    _independent_of,
    _recession_exact,
    _reduced_spectrum,
    _solution_unique,
    exact_feasible_point,
    solve_convex_qp,
    verify_infeasibility_certificate,
    verify_recession_direction,
)

I2 = [[1.0, 0.0], [0.0, 1.0]]


class CertificateCheckRefusalTests(unittest.TestCase):
    """The exact checks refuse data and vectors of inconsistent shape."""

    def test_equality_certificate_length(self) -> None:
        """One equality row but two multipliers is refused."""
        with self.assertRaisesRegex(ValueError, "equality data and certificate"):
            verify_infeasibility_certificate([[1.0]], [1.0], None, None, [1.0, 2.0], [])

    def test_equality_rhs_length(self) -> None:
        """One equality row but two right-hand sides is refused."""
        with self.assertRaisesRegex(ValueError, "equality data and certificate"):
            verify_infeasibility_certificate([[1.0]], [1.0, 2.0], None, None, [1.0], [])

    def test_inequality_certificate_length(self) -> None:
        """One inequality row but no multiplier is refused."""
        with self.assertRaisesRegex(ValueError, "inequality data and certificate"):
            verify_infeasibility_certificate(None, None, [[1.0]], [1.0], [], [])

    def test_recession_direction_width(self) -> None:
        """A direction of length 2 against a 1 x 1 Hessian is refused."""
        with self.assertRaisesRegex(ValueError, "one width"):
            verify_recession_direction([[0.0]], [-1.0], None, None, [1.0, 0.0])

    def test_recession_direction_leaving_the_set(self) -> None:
        """``d = 1`` has ``A d = 1 > 0`` on the row ``x <= 0``: not a recession.

        The objective ``-x`` decreases along ``d`` but the direction leaves
        ``{x <= 0}``, so the exact check is ``False``.
        """
        self.assertFalse(
            verify_recession_direction([[0.0]], [-1.0], None, [[1.0]], [Fraction(1)])
        )
        self.assertTrue(
            verify_recession_direction([[0.0]], [-1.0], None, [[-1.0]], [Fraction(1)])
        )


class SolveConvexQPOptionTests(unittest.TestCase):
    """Argument validation of ``solve_convex_qp``."""

    def test_row_scaling_must_be_bool(self) -> None:
        """An integer flag is refused."""
        with self.assertRaisesRegex(TypeError, "row_scaling must be bool"):
            solve_convex_qp(I2, [0.0, 0.0], row_scaling=1)  # type: ignore[arg-type]

    def test_tolerance_must_be_finite(self) -> None:
        """A nan tolerance is refused."""
        with self.assertRaisesRegex(ValueError, "tolerance must be finite"):
            solve_convex_qp(I2, [0.0, 0.0], tolerance=float("nan"))

    def test_negative_tolerance(self) -> None:
        """A negative feasibility tolerance is refused."""
        with self.assertRaisesRegex(ValueError, "feasibility_tolerance must be"):
            solve_convex_qp(I2, [0.0, 0.0], feasibility_tolerance=-1.0)

    def test_equality_data_shape(self) -> None:
        """An equality row of width 3 for two unknowns is refused."""
        with self.assertRaisesRegex(ValueError, "equality data must match"):
            solve_convex_qp(I2, [0.0, 0.0], [[1.0, 0.0, 0.0]], [1.0])

    def test_equality_rhs_without_jacobian(self) -> None:
        """A right-hand side without rows is refused, not ignored."""
        with self.assertRaisesRegex(ValueError, "equality_rhs given without"):
            solve_convex_qp(I2, [0.0, 0.0], None, [1.0])

    def test_inequality_rhs_without_jacobian(self) -> None:
        """A right-hand side without rows is refused, not ignored."""
        with self.assertRaisesRegex(ValueError, "inequality_rhs given without"):
            solve_convex_qp(
                I2, [0.0, 0.0], inequality_jacobian=None, inequality_rhs=[1.0]
            )

    def test_start_of_wrong_length(self) -> None:
        """A start of length 3 for two unknowns is refused."""
        with self.assertRaisesRegex(ValueError, "x0 must match"):
            solve_convex_qp(I2, [0.0, 0.0], x0=[0.0, 0.0, 0.0])


class EqualityRowTests(unittest.TestCase):
    """Zero rows and nearly dependent rows of the equality block."""

    def test_zero_row_with_zero_rhs_is_dropped(self) -> None:
        """The row ``0 x = 0`` holds everywhere; ``x1 = 1`` fixes the point.

        ``min 1/2 |x|^2`` with ``x1 = 1`` has the minimizer ``(1, 0)``.
        """
        result = solve_convex_qp(I2, [0.0, 0.0], [[0.0, 0.0], [1.0, 0.0]], [0.0, 1.0])
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.x, (1.0, 0.0))
        self.assertIn(0, result.dropped_equality_rows)

    def test_rows_equal_to_rounding_are_a_breakdown(self) -> None:
        """Two rows that differ by 1e-14 relative cannot be told apart.

        The equations ``x1 + x2 = 1`` and ``x1 + (1 + 1e-14) x2 = 1`` are
        consistent (``x = (1, 0)``), but the working rows are numerically
        dependent. The solver must say so and return no point.
        """
        result = solve_convex_qp(
            I2, [0.0, 0.0], [[1.0, 1.0], [1.0, 1.0 + 1e-14]], [1.0, 1.0]
        )
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.stop_reason, "dependent_working_rows")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)

    def test_inconsistent_right_hand_side_is_not_projected(self) -> None:
        """Right-hand sides 1 and 2 on rows equal to 1e-14 cannot be projected.

        The least-norm correction needs the Gram matrix of the two rows, whose
        determinant is below the Cholesky pivot test; the solver reports the
        failed projection and returns no point.
        """
        result = solve_convex_qp(
            I2, [0.0, 0.0], [[1.0, 1.0], [1.0, 1.0 + 1e-14]], [1.0, 2.0]
        )
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.stop_reason, "equality_projection_failed")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)


class ExactHelperContractTests(unittest.TestCase):
    """Private helpers whose docstrings promise ``None`` or ``False`` on failure."""

    def test_zero_vector_is_not_a_farkas_certificate(self) -> None:
        """The data ``x = 1`` and ``-x <= -2`` are infeasible (``y = (1, 1)``).

        A computed vector of zeros has an empty support in both passes and
        gives a zero gap, so no certificate may be built from it.
        """
        found = _farkas_exact(
            ((1.0,),), (1.0,), ((-1.0,),), (-2.0,), [0.0], [0.0], "test"
        )
        self.assertIsNone(found)
        good = _farkas_exact(
            ((1.0,),), (1.0,), ((-1.0,),), (-2.0,), [1.0], [1.0], "test"
        )
        self.assertIsNotNone(good)

    def test_zero_direction_is_not_a_recession_direction(self) -> None:
        """The zero vector has ``q'd = 0``, which is not a descent."""
        self.assertIsNone(_recession_exact(((0.0,),), (-1.0,), (), (), (0.0,)))

    def test_direction_with_curvature_is_not_a_recession_direction(self) -> None:
        """For ``H = I`` the only vector with ``H d = 0`` is zero.

        The projection of ``(1, 1)`` on the null space of ``H`` is the zero
        vector, whose exact check fails; nothing may be certified.
        """
        found = _recession_exact(
            ((1.0, 0.0), (0.0, 1.0)), (-1.0, -1.0), (), (), (1.0, 1.0)
        )
        self.assertIsNone(found)

    def test_zero_row_is_not_independent(self) -> None:
        """A zero row adds no direction, with or without earlier rows."""
        self.assertFalse(_independent_of([(1.0, 0.0)], (0.0, 0.0)))
        self.assertFalse(_independent_of([], (0.0, 0.0)))

    def test_dependent_earlier_rows_are_skipped(self) -> None:
        """Rows ``(1, 0)`` and ``(2, 0)`` span one line, the x axis.

        ``(0, 1)`` is outside it, ``(3, 0)`` is on it.
        """
        rows = [(1.0, 0.0), (2.0, 0.0)]
        self.assertTrue(_independent_of(rows, (0.0, 1.0)))
        self.assertFalse(_independent_of(rows, (3.0, 0.0)))

    def test_noexact_feasible_point_for_empty_set(self) -> None:
        """``x <= 0`` and ``-x <= -1`` have no solution; ``None`` is returned.

        With both rows treated as active the projection satisfies only one of
        them, and the equality-only projection violates one exactly.
        """
        found = exact_feasible_point(
            (), (), ((1.0,), (-1.0,)), (0.0, -1.0), (0.5,), [0, 1]
        )
        self.assertIsNone(found)

    def testexact_feasible_point_from_active_row(self) -> None:
        """``10 x <= 1`` at ``x = 0.1`` fails exactly (``0.1`` is above 1/10).

        The projection on the active row gives exactly ``1/10``.
        """
        found = exact_feasible_point((), (), ((10.0,),), (1.0,), (0.1,), [0])
        self.assertEqual(found, (Fraction(1, 10),))

    def test_spectrum_of_more_rows_than_unknowns(self) -> None:
        """Three rows in two unknowns cannot be independent: ``None``."""
        rows = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        self.assertIsNone(_reduced_spectrum(((1.0, 0.0), (0.0, 1.0)), rows, 2))

    def test_spectrum_of_dependent_rows(self) -> None:
        """Two equal rows have no orthonormal complement from the QR: ``None``."""
        rows = [(1.0, 0.0), (1.0, 0.0)]
        self.assertIsNone(_reduced_spectrum(((1.0, 0.0), (0.0, 1.0)), rows, 2))

    def test_uniqueness_is_undecided_for_dependent_strict_rows(self) -> None:
        """Three strictly active rows in two unknowns leave the answer open."""
        cfg = _Config(10, 1e-9, 1e-9, "bland", h_norm=1.0)
        rows = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
        found = _solution_unique(
            ((1.0, 0.0), (0.0, 1.0)),
            (),
            rows,
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            (0, 1, 2),
            2,
            cfg,
        )
        self.assertIsNone(found)


class DegenerateProblemTests(unittest.TestCase):
    """Problems whose numerical structure the solver cannot resolve."""

    def test_nearly_parallel_blocking_rows_are_solved_exactly(self) -> None:
        """Rows ``(3 - 8e-10, 1/2)`` and ``(3/2, 1/4)`` with ``b = 0`` differ by 3e-10.

        ``min 0.0005 x1^2 - 3 x1`` over the cone is ``-4500`` at ``x1 = 3000``
        for every small enough ``x2``. The step first blocks on one row and then
        on a row that the numerical independence test calls dependent. The exact
        iteration can tell them apart (ADR-0616). Without it the run must stop
        with a breakdown naming that row and must return no point.
        """
        rows = [[2.999999999205372, 0.5], [1.5, 0.25]]
        problem = ([[0.001, 0.0], [0.0, 0.0]], [-3.0, 0.0], None, None, rows, [0.0] * 2)
        result = solve_convex_qp(*problem)
        self.assertEqual(result.status, "converged")
        assert result.x is not None and result.objective is not None
        self.assertAlmostEqual(result.x[0], 3000.0, delta=1e-9)
        self.assertAlmostEqual(result.objective, -4500.0, delta=1e-9)
        for row in rows:
            value = row[0] * result.x[0] + row[1] * result.x[1]
            self.assertLessEqual(value, 1e-9)
        with mock.patch.object(inequality_qp, "_EXACT_SIZE", 0):
            result = solve_convex_qp(*problem)
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.stop_reason, "dependent_blocking_row")
        self.assertFalse(result.converged)
        self.assertIsNone(result.x)

    def test_tiny_curvature_is_not_certified_unbounded(self) -> None:
        """``min 1/2 x1^2 + 1/2 1e-12 x2^2 - x2`` is bounded below.

        The minimizer is ``x2 = 1e12``. The curvature of ``x2`` is below the
        solver's zero-curvature threshold, so a ray is found, but ``H d = 0``
        fails exactly and the ray must not become an unboundedness
        certificate; the objective is not claimed to be unbounded.
        """
        result = solve_convex_qp([[1.0, 0.0], [0.0, 1e-12]], [0.0, -1.0])
        self.assertEqual(result.status, "stagnation")
        self.assertEqual(result.stop_reason, "suspected_unbounded")
        self.assertIsNone(result.recession_certificate)
        self.assertIsNone(result.x)
        self.assertFalse(result.converged)

    def test_tiny_curvature_line_minimizer_beyond_the_blocker(self) -> None:
        """With the row ``x2 <= 1`` the same problem has the solution ``(0, 1)``.

        The line minimizer ``1e12`` of the tiny curvature lies beyond the
        blocking row, so the step stops at the row. The multiplier follows from
        ``1e-12 x2 - 1 + nu = 0``: ``nu = 1 - 1e-12``.
        """
        result = solve_convex_qp(
            [[1.0, 0.0], [0.0, 1e-12]], [0.0, -1.0], None, None, [[0.0, 1.0]], [1.0]
        )
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.x, (0.0, 1.0))
        self.assertAlmostEqual(
            result.inequality_multipliers[0], 1.0 - 1e-12, delta=1e-12
        )

    def test_zero_objective_over_a_cone_is_not_unique(self) -> None:
        """``H = 0``, ``q = 0`` and ``x <= 0``: every feasible point is optimal.

        The solution is not unique, so ``solution_unique`` must not be
        ``True``; the weak rows leave the question undecided.
        """
        result = solve_convex_qp(
            [[0.0, 0.0], [0.0, 0.0]],
            [0.0, 0.0],
            None,
            None,
            [[1.0, 0.0], [0.0, 1.0]],
            [0.0, 0.0],
        )
        self.assertEqual(result.status, "converged")
        self.assertIsNot(result.solution_unique, True)

    def test_dual_bound_is_valid_when_reported(self) -> None:
        """The linear program ``min x2`` over two rows has the optimum -2.

        Hand derivation: the rows ``-x1 + 3 x2 <= 0`` and ``x1/2 - 2 x2 <= 1``
        meet at ``(-6, -2)`` with multipliers ``(1, 2)``. The multipliers are
        recovered to about 1e-13, so the stationarity residual may exceed the
        bound's admission threshold; then no bound is reported (``nan``). A
        reported bound must never exceed the optimum.
        """
        result = solve_convex_qp(
            [[0.0, 0.0], [0.0, 0.0]],
            [0.0, 1.0],
            None,
            None,
            [[-1.0, 3.0], [0.5, -2.0]],
            [0.0, 1.0],
        )
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0], -6.0, delta=1e-9)
        self.assertAlmostEqual(result.x[1], -2.0, delta=1e-9)
        self.assertAlmostEqual(result.objective, -2.0, delta=1e-9)
        bound = result.dual_lower_bound
        self.assertTrue(bound != bound or bound <= result.objective + 1e-9)


if __name__ == "__main__":
    unittest.main()
