"""Guard branches of the linear inverse-problem routines.

Expected values are exact small-integer solutions written out in the test
docstrings: the weighted mean ``(1 * 1 + 3 / 4) / (1 + 1/4) = 7/5`` of two
readings with variances 1 and 4, the equality-constrained minimiser
``(3/5, 7/5)`` of ``(x0 - 1)^2 + (x1 - 3)^2 / 4`` on ``x0 + x1 = 2`` and the
non-negative least-squares point ``(0, 1/2)`` whose Karush-Kuhn-Tucker
multipliers are ``(-1/2, 0)``. Refusals are asserted by exception type and a
fragment of the message that names the reason.
"""

from __future__ import annotations

import unittest

from uncertis.inverse.linear.problem import (
    LinearInverseProblem,
    bounded_least_squares,
    equality_constrained_least_squares,
    linear_estimator_analysis,
    nonnegative_least_squares,
    regularized_factorization,
    solve_regularized,
    total_least_squares,
)
from uncertis.numerics.linalg import DiagonalCovariance

_RANK_ONE = [[1.0, 1.0], [1.0, 1.0]]


class ProblemCreationTests(unittest.TestCase):
    """Validation in LinearInverseProblem.create and its helpers."""

    def test_data_must_be_real_numbers(self) -> None:
        """A non-numeric data entry is a TypeError naming the argument."""
        with self.assertRaisesRegex(TypeError, "data must be a sequence of real"):
            LinearInverseProblem.create([[1.0]], ["a"])

    def test_empty_operator_is_refused(self) -> None:
        """A matrix without rows or without columns has no inverse problem."""
        for matrix in ([], [[]]):
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    LinearInverseProblem.create(matrix, [])

    def test_noise_must_be_a_covariance_factor(self) -> None:
        """An object without ``whiten`` and ``dimension`` is a TypeError."""
        with self.assertRaisesRegex(TypeError, "covariance factor"):
            LinearInverseProblem.create([[1.0]], [1.0], noise=object())  # type: ignore[arg-type]

    def test_penalty_columns_must_match(self) -> None:
        """A penalty with the wrong number of columns is refused."""
        with self.assertRaisesRegex(ValueError, "penalty must have as many columns"):
            LinearInverseProblem.create([[1.0]], [1.0], penalty=[[1.0, 0.0]])

    def test_whitened_operator_without_noise_is_the_operator(self) -> None:
        """With no noise model ``W A`` is ``A`` itself."""
        problem = LinearInverseProblem.create([[2.0, 0.0], [0.0, 3.0]], [1.0, 1.0])
        self.assertIs(problem.whitened_operator(), problem.operator)

    def test_whitening_checks_the_noise_dimension_of_a_hand_built_problem(
        self,
    ) -> None:
        """``create`` checks the dimension; the dataclass constructor does not.

        A problem built directly with a 3-dimensional noise for 2 observations
        must still be refused when the whitening is formed.
        """
        good = LinearInverseProblem.create([[1.0], [1.0]], [1.0, 2.0])
        broken = LinearInverseProblem(
            good.operator,
            good.data,
            DiagonalCovariance([1.0, 1.0, 1.0]),
            good.penalty,
            good.reference,
        )
        with self.assertRaisesRegex(ValueError, "noise dimension"):
            broken.whitened_operator()


class RegularizedSolveGuardTests(unittest.TestCase):
    """Argument and size guards of the dense regularized routes."""

    def setUp(self) -> None:
        """Provide a rank-one two-by-two problem."""
        self.problem = LinearInverseProblem.create(_RANK_ONE, [1.0, 2.0])

    def test_problem_type(self) -> None:
        """Anything but a LinearInverseProblem is a TypeError."""
        with self.assertRaisesRegex(TypeError, "LinearInverseProblem"):
            solve_regularized("p", 1.0)  # type: ignore[arg-type]

    def test_regularization_type(self) -> None:
        """A string or boolean ``lambda`` is a TypeError."""
        for bad in ("1", True):
            with self.subTest(regularization=bad):
                with self.assertRaisesRegex(TypeError, "regularization must be"):
                    solve_regularized(self.problem, bad)  # type: ignore[arg-type]

    def test_dense_size_limit(self) -> None:
        """A stack with more entries than ``max_dense_entries`` is not materialized."""
        with self.assertRaisesRegex(ValueError, "too large for a dense route"):
            solve_regularized(self.problem, 1.0, max_dense_entries=3)
        with self.assertRaisesRegex(ValueError, "too large for a dense factor"):
            regularized_factorization(self.problem, 1.0, max_dense_entries=3)

    def test_analysis_guards(self) -> None:
        """Dense analysis refuses oversize, underdetermined or rank-deficient stacks."""
        with self.assertRaisesRegex(ValueError, "too large or underdetermined"):
            linear_estimator_analysis(self.problem, 1.0, max_dense_entries=3)
        wide = LinearInverseProblem.create([[1.0, 1.0]], [1.0])
        with self.assertRaisesRegex(ValueError, "too large or underdetermined"):
            linear_estimator_analysis(wide, 0.0)
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            linear_estimator_analysis(self.problem, 0.0)


class EqualityConstrainedTests(unittest.TestCase):
    """equality_constrained_least_squares with noise and degenerate constraints."""

    def test_weighted_solution_matches_the_lagrange_conditions(self) -> None:
        """Minimise ``(x0 - 1)^2 + (x1 - 3)^2 / 4`` subject to ``x0 + x1 = 2``.

        With ``x1 = 2 - x0`` the stationarity condition is
        ``2 (x0 - 1) + (1 + x0) / 2 = 0``, so ``x0 = 3/5`` and ``x1 = 7/5``.
        The noise variances ``(1, 4)`` enter as the weights ``(1, 1/4)``.
        """
        result = equality_constrained_least_squares(
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 3.0],
            [[1.0, 1.0]],
            [2.0],
            noise=DiagonalCovariance([1.0, 4.0]),
        )
        self.assertAlmostEqual(result.estimate[0], 0.6, delta=1e-12)
        self.assertAlmostEqual(result.estimate[1], 1.4, delta=1e-12)

    def test_noise_dimension_is_checked(self) -> None:
        """A noise model of the wrong dimension is refused."""
        with self.assertRaisesRegex(ValueError, "noise dimension"):
            equality_constrained_least_squares(
                [[1.0, 0.0], [0.0, 1.0]],
                [1.0, 3.0],
                [[1.0, 1.0]],
                [2.0],
                noise=DiagonalCovariance([1.0, 4.0, 9.0]),
            )

    def test_constraints_must_not_be_empty(self) -> None:
        """No constraint rows is not an equality-constrained problem."""
        with self.assertRaisesRegex(ValueError, "constraints must be non-empty"):
            equality_constrained_least_squares([[1.0]], [1.0], [], [])

    def test_underdetermined_reduced_problem(self) -> None:
        """One datum cannot fix the two free directions left by one constraint."""
        with self.assertRaisesRegex(ValueError, "reduced problem is underdetermined"):
            equality_constrained_least_squares(
                [[1.0, 0.0, 0.0]], [1.0], [[0.0, 0.0, 1.0]], [0.0]
            )

    def test_rank_deficient_reduced_problem(self) -> None:
        """Two copies of one equation leave a free direction in the null space.

        ``A = [[1, 0, 0], [1, 0, 0]]`` restricted to ``null([0, 0, 1])`` =
        ``span(e0, e1)`` has the single nonzero column ``(1, 1)``.
        """
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            equality_constrained_least_squares(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [1.0, 1.0],
                [[0.0, 0.0, 1.0]],
                [0.0],
            )


class NonnegativeLeastSquaresTests(unittest.TestCase):
    """nonnegative_least_squares: noise, iteration limit, step-back path."""

    def test_weighted_readings(self) -> None:
        """Two readings 1 and 3 of one quantity with variances 1 and 4.

        The weighted mean is ``(1 + 3/4) / (1 + 1/4) = 7/5``, which is
        positive, so the constraint is inactive.
        """
        result = nonnegative_least_squares(
            [[1.0], [1.0]], [1.0, 3.0], noise=DiagonalCovariance([1.0, 4.0])
        )
        self.assertAlmostEqual(result.estimate[0], 1.4, delta=1e-12)

    def test_noise_dimension_is_checked(self) -> None:
        """A noise model of the wrong dimension is refused."""
        with self.assertRaisesRegex(ValueError, "noise dimension"):
            nonnegative_least_squares(
                [[1.0], [1.0]], [1.0, 3.0], noise=DiagonalCovariance([1.0])
            )

    def test_iteration_limit_must_be_positive(self) -> None:
        """Zero iterations are refused."""
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            nonnegative_least_squares([[1.0]], [1.0], max_iterations=0)

    def test_step_back_to_the_boundary(self) -> None:
        """The active-set method must remove a variable that turns negative.

        ``A = [[1, 1], [2, 1], [1, 0]]`` and ``y = (-1, 2, -2)``. With the
        second column alone ``x_2 = a_2'y / a_2'a_2 = 1/2``; its residual is
        ``(-3/2, 3/2, -2)`` and the dual of the first column is
        ``a_1'(y - a_2 / 2) = -3/2 + 3 - 2 = -1/2 < 0``, so the optimum is
        ``x = (0, 1/2)`` with multipliers ``(-1/2, 0)``. The unconstrained
        least-squares solution has a negative first entry, so the
        non-negativity constraint is what the test exercises.
        """
        result = nonnegative_least_squares(
            [[1.0, 1.0], [2.0, 1.0], [1.0, 0.0]], [-1.0, 2.0, -2.0]
        )
        self.assertEqual(result.status, "optimal")
        self.assertAlmostEqual(result.estimate[0], 0.0, delta=1e-12)
        self.assertAlmostEqual(result.estimate[1], 0.5, delta=1e-12)
        self.assertAlmostEqual(result.multipliers[0], -0.5, delta=1e-12)
        self.assertAlmostEqual(result.multipliers[1], 0.0, delta=1e-12)


class NonnegativeIterationBudgetTests(unittest.TestCase):
    """An exhausted iteration budget is reported, not presented as optimal."""

    def test_one_iteration_is_not_enough(self) -> None:
        """Same data as the step-back case, limited to one outer iteration.

        The duals ``A'y = (1, 1)`` tie and the first column enters alone, so
        the point is ``x = (1/6, 0)`` with objective above the optimum
        ``(1/2) ||y - a_2 / 2||^2 = (1/2)(9/4 + 9/4 + 4) = 17/4``. The result
        must carry ``status == "max_iterations"`` and ``converged == False``.
        """
        result = nonnegative_least_squares(
            [[1.0, 1.0], [2.0, 1.0], [1.0, 0.0]], [-1.0, 2.0, -2.0], max_iterations=1
        )
        self.assertEqual(result.status, "max_iterations")
        self.assertFalse(result.converged)
        self.assertGreater(result.objective, 4.25 + 1e-3)


class BoundedLeastSquaresGuardTests(unittest.TestCase):
    """Bound validation of bounded_least_squares."""

    def setUp(self) -> None:
        """Provide a one-parameter problem."""
        self.problem = LinearInverseProblem.create([[1.0]], [1.0])

    def test_bounds_must_have_length_n(self) -> None:
        """One bound per parameter is required on each side."""
        with self.assertRaisesRegex(ValueError, "bounds must have length n"):
            bounded_least_squares(self.problem, [0.0, 0.0], [1.0])
        with self.assertRaisesRegex(ValueError, "bounds must have length n"):
            bounded_least_squares(self.problem, [0.0], [1.0, 1.0])

    def test_infinite_bounds_on_the_wrong_side_are_infeasible(self) -> None:
        """``lower = +inf`` or ``upper = -inf`` leaves an empty box."""
        inf = float("inf")
        with self.assertRaisesRegex(ValueError, "bounds are infeasible"):
            bounded_least_squares(self.problem, [inf], [inf])
        with self.assertRaisesRegex(ValueError, "bounds are infeasible"):
            bounded_least_squares(self.problem, [-inf], [-inf])

    def test_free_box_gives_the_least_squares_solution(self) -> None:
        """With a box wider than the data the solution is ``y = 1``."""
        result = bounded_least_squares(self.problem, [-5.0], [5.0])
        self.assertAlmostEqual(result.estimate[0], 1.0, delta=1e-6)


class TotalLeastSquaresGuardTests(unittest.TestCase):
    """Shape guard of total_least_squares."""

    def test_empty_matrix(self) -> None:
        """A matrix without rows or columns is refused."""
        for matrix in ([], [[]]):
            with self.subTest(matrix=matrix):
                with self.assertRaisesRegex(ValueError, "matrix must be non-empty"):
                    total_least_squares(matrix, [])


if __name__ == "__main__":
    unittest.main()
