"""Guard branches of the symmetric indefinite factorization and saddle-point solvers.

Expected values are closed forms written in each docstring: the solution of
``[[2, 1], [1, -3]] x = (1, 2)`` is ``(5/7, -3/7)`` (Cramer's rule, determinant
``-7``), the inertia of a diagonal matrix is the signs of its entries, and
``K = diag(49, 0)`` with right-hand side ``(1, 0)`` is solved by ``(1/49, 0)``
in one Lanczos step because ``K v = 49 v`` for ``v = (1, 0)``.

References:
    [EQ-LINALG-KKT-001], [EQ-LINALG-KKT-002], [EQ-LINALG-KKT-005],
    [REF-GOLUB-VANLOAN-2013]. Every case names the closed form it checks.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg.kkt import (
    NumericallySingularError,
    SaddlePointOperator,
    analyze_equality_constraints,
    assemble_kkt_matrix,
    solve_saddle_point_minres,
    solve_symmetric_indefinite,
    symmetric_indefinite_factorization,
)

INDEFINITE = ((2.0, 1.0), (1.0, -3.0))


class FixedSingularTolerance(unittest.TestCase):
    """A user-given ``singular_tolerance`` replaces the automatic threshold."""

    def test_negative_or_non_finite_tolerance_is_refused(self) -> None:
        """A threshold below zero or not finite has no meaning."""
        for bad in (-1.0, math.nan, math.inf):
            with self.subTest(tolerance=bad):
                with self.assertRaisesRegex(ValueError, "singular_tolerance must be"):
                    symmetric_indefinite_factorization(
                        INDEFINITE, singular_tolerance=bad
                    )

    def test_column_below_the_given_tolerance_is_dropped(self) -> None:
        """``diag(1, 1e-6)`` with threshold ``1e-3`` has one zero pivot.

        Without equilibration the matrix is factored as it stands: the second
        column's largest entry ``1e-6`` is below ``1e-3``, so it is set to
        zero, counted in the inertia as a zero and reported in ``dropped``.
        The reported threshold is the given one.
        """
        factorization = symmetric_indefinite_factorization(
            ((1.0, 0.0), (0.0, 1e-6)), singular_tolerance=1e-3, equilibrate=False
        )
        self.assertEqual(factorization.inertia, (1, 0, 1))
        self.assertEqual(factorization.zero_pivots, 1)
        self.assertEqual(factorization.dropped, 1e-6)
        self.assertEqual(factorization.singular_tolerance, 1e-3)

    def test_zero_tolerance_keeps_every_pivot_and_reads_the_inertia(self) -> None:
        """With threshold 0 nothing is dropped and the inertia is read.

        ``[[2, 1], [1, -3]]`` has one positive and one negative eigenvalue
        (determinant ``-7 < 0``).
        """
        factorization = symmetric_indefinite_factorization(
            INDEFINITE, singular_tolerance=0.0
        )
        self.assertEqual(factorization.inertia, (1, 1, 0))
        self.assertEqual(factorization.zero_pivots, 0)
        self.assertTrue(factorization.inertia_reliable)

    def test_zero_tolerance_with_a_two_by_two_pivot(self) -> None:
        """``[[0, 1], [1, 0]]`` has eigenvalues ``+1`` and ``-1`` (one 2x2 block)."""
        factorization = symmetric_indefinite_factorization(
            ((0.0, 1.0), (1.0, 0.0)), singular_tolerance=0.0
        )
        self.assertEqual(factorization.inertia, (1, 1, 0))
        self.assertEqual(factorization.two_by_two, 1)

    def test_solution_with_zero_tolerance(self) -> None:
        """``[[2, 1], [1, -3]] x = (1, 2)`` gives ``(5/7, -3/7)`` to 1e-15."""
        result = solve_symmetric_indefinite(
            INDEFINITE, (1.0, 2.0), singular_tolerance=0.0, refinement_steps=0
        )
        self.assertAlmostEqual(result.solution[0], 5.0 / 7.0, delta=1e-15)
        self.assertAlmostEqual(result.solution[1], -3.0 / 7.0, delta=1e-15)


class SolveRefusals(unittest.TestCase):
    """The refined solver refuses negative steps and numerically singular systems."""

    def test_negative_refinement_steps_are_refused(self) -> None:
        """A negative number of refinement steps is not a count."""
        with self.assertRaisesRegex(ValueError, "refinement_steps must be non-neg"):
            solve_symmetric_indefinite(INDEFINITE, (1.0, 2.0), refinement_steps=-1)

    def test_enormous_solution_is_reported_as_numerically_singular(self) -> None:
        """``[[1, 1], [1, 1 + 2^-52]]`` has determinant ``2^-52``.

        For ``b = (1, 0)`` the solution is ``(1 + 2^52, -2^52)``, whose size
        times ``||A||`` exceeds ``||b|| / (n eps)``: the implied condition
        number is above the reciprocal of the precision, so a solution is not
        returned. The factorization threshold is set to zero so that the
        pivot test does not refuse the matrix first.
        """
        matrix = ((1.0, 1.0), (1.0, 1.0 + 2.0**-52))
        with self.assertRaisesRegex(NumericallySingularError, "so large"):
            solve_symmetric_indefinite(matrix, (1.0, 0.0), singular_tolerance=0.0)


class AssembleKktRefusals(unittest.TestCase):
    """Shapes and shifts of the assembled KKT matrix are checked."""

    def test_jacobian_columns_must_match_the_hessian(self) -> None:
        """A one-column Jacobian against a 2 x 2 Hessian is refused."""
        with self.assertRaisesRegex(ValueError, "as many columns"):
            assemble_kkt_matrix(((1.0, 0.0), (0.0, 1.0)), ((1.0,),))

    def test_shift_must_be_a_real_number(self) -> None:
        """A string shift is a type error, a negative one a value error."""
        with self.assertRaisesRegex(TypeError, "primal_shift must be a real"):
            assemble_kkt_matrix(((1.0,),), None, primal_shift="1")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "dual_shift must be finite"):
            assemble_kkt_matrix(((1.0,),), ((1.0,),), dual_shift=-1.0)

    def test_hand_assembled_matrix(self) -> None:
        """``[H + delta I, A'; A, -gamma I]`` for ``H = [1]``, ``A = [2]``.

        With ``delta = 3`` and ``gamma = 5`` the matrix is
        ``[[4, 2], [2, -5]]``.
        """
        matrix = assemble_kkt_matrix(
            ((1.0,),), ((2.0,),), primal_shift=3.0, dual_shift=5.0
        )
        self.assertEqual(matrix, ((4.0, 2.0), (2.0, -5.0)))


class SaddlePointSplit(unittest.TestCase):
    """``split`` cuts ``(x, y)`` at ``n`` and checks the total length."""

    def test_split_cuts_at_the_primal_dimension(self) -> None:
        """``(1, 2)`` splits to ``((1,), (2,))`` for one unknown, one constraint."""
        saddle = SaddlePointOperator(((1.0,),), ((1.0,),))
        self.assertEqual(saddle.split((1.0, 2.0)), ((1.0,), (2.0,)))

    def test_split_refuses_a_wrong_length(self) -> None:
        """Three numbers do not fit ``n + m = 2``."""
        saddle = SaddlePointOperator(((1.0,),), ((1.0,),))
        with self.assertRaisesRegex(ValueError, "vector must have length 2"):
            saddle.split((1.0, 2.0, 3.0))


class ConstraintAnalysisTolerances(unittest.TestCase):
    """The certificate tolerance must be a finite non-negative number."""

    def test_negative_certificate_tolerance_is_refused(self) -> None:
        """A negative tolerance cannot bound a residual."""
        with self.assertRaisesRegex(ValueError, "certificate_tolerance must be"):
            analyze_equality_constraints(
                ((1.0, 0.0),), (1.0,), certificate_tolerance=-1.0
            )


class SaddleSolveOutcomes(unittest.TestCase):
    """The saddle solve reports a failed MINRES run by its reason, not as converged."""

    def test_residual_tolerance_must_be_non_negative(self) -> None:
        """A negative acceptance bound is refused before any iteration."""
        saddle = SaddlePointOperator(((1.0,),), ((1.0,),))
        with self.assertRaisesRegex(ValueError, "residual_tolerance must be"):
            solve_saddle_point_minres(saddle, (1.0,), (1.0,), residual_tolerance=-1.0)

    def test_singular_system_with_inconsistent_data_is_a_breakdown(self) -> None:
        """``K = diag(1, 0)`` has no solution for the right-hand side ``(1, 1)``.

        The second equation reads ``0 = 1``. MINRES meets the vanishing
        rotation radius and stops with a breakdown; the result is not
        converged and carries the reason.
        """
        saddle = SaddlePointOperator(((1.0,),), ((0.0,),))
        result = solve_saddle_point_minres(saddle, (1.0,), (1.0,))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.stop_reason, "breakdown")

    def test_recursive_test_that_the_true_residual_contradicts_is_stagnation(
        self,
    ) -> None:
        """``K = diag(49, 0)``, ``rhs = (1, 0)``, ``tolerance = 1e-300``.

        The Lanczos vector is an eigenvector, so the recursive residual is
        exactly zero after one step and passes any tolerance, while the true
        residual of ``x = fl(1/49)`` is ``|1 - 49 fl(1/49)|``,
        about ``1.1e-16``, which is above ``10 * 1e-300``. The run is not
        converged and its status is stagnation.
        """
        saddle = SaddlePointOperator(((49.0,),), ((0.0,),))
        result = solve_saddle_point_minres(saddle, (1.0,), (0.0,), tolerance=1e-300)
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "stagnation")
        self.assertEqual(result.stop_reason, "true_residual_check")
        self.assertAlmostEqual(result.solution[0], 1.0 / 49.0, delta=1e-17)


if __name__ == "__main__":
    unittest.main()
