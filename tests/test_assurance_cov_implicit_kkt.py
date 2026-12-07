"""Refusals and degenerate exits of the KKT solution maps.

The fixtures are the ones of the module documentation, with closed forms:

* ``f = (x - t)^2 / 2`` has ``x = t``, ``K = [[1]]``, ``R_theta = [[-1]]`` and
  the derivative ``dx/dt = 1``;
* ``f = |x|^2 / 2`` with ``x1 + x2 = theta`` has ``x = (theta/2, theta/2)``.

A refusal is asserted by exception type and a fragment of its message, a
status exit by the status string and the reason, and in both cases that no
derivative is returned. The closed forms of every derivative that is
returned are written in the docstring of the test.

References:
    [EQ-IMPL-KKT-001], [EQ-IMPL-KKT-002], [EQ-IMPL-KKT-003]. Hand derivations
    are in the docstrings.

"""

from __future__ import annotations

import unittest

from uncertis.numerics import (
    BilevelObjective,
    ImplicitSolutionMap,
    InnerSolution,
    KKTPoint,
    OperatorKKTProblem,
    ParametricKKTProblem,
    SolutionDerivativeInputError,
    classify_active_set,
    finite_difference_study,
    kkt_solution_map,
    operator_kkt_solution_map,
    operator_problem_from_dense,
    regularized_kkt_solution_map,
)
from uncertis.numerics.linalg import CallbackOperator, DenseOperator


def ridge_problem() -> ParametricKKTProblem:
    """Return ``f = (x - t)^2 / 2``: gradient ``x - t``, Hessian 1, mixed -1."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0] - th[0],),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
        lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
    )


def ridge_point(t: float = 0.3) -> KKTPoint:
    """Return the solution ``x = t`` of :func:`ridge_problem`."""
    return KKTPoint(x=(t,), theta=(t,))


def equality_problem() -> ParametricKKTProblem:
    """Return ``f = |x|^2 / 2`` subject to ``x1 + x2 = theta``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0], x[1]),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
        lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
        equality=lambda x, th: (x[0] + x[1] - th[0],),
        equality_jacobian=lambda x, th: ((1.0, 1.0),),
        equality_theta=lambda x, th: ((-1.0,),),
    )


class ImplicitSolutionMapInputs(unittest.TestCase):
    """The generic map refuses malformed matrices and directions."""

    def test_jacobian_must_be_square(self) -> None:
        """A one-row, two-column K is refused as non-square."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "must be square"):
            ImplicitSolutionMap([[1.0, 2.0]], [[1.0]])

    def test_check_jacobian_must_be_square(self) -> None:
        """The independent check matrix has to have the size of K."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "check_jacobian_z"):
            ImplicitSolutionMap([[1.0]], [[1.0]], check_jacobian_z=[[1.0, 2.0]])

    def test_empty_matrix_is_refused(self) -> None:
        """An empty K is refused with the word non-empty."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "non-empty"):
            ImplicitSolutionMap([], [[1.0]])

    def test_theta_block_needs_one_row_per_unknown(self) -> None:
        """R_theta with two rows for a one-unknown K is refused."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "must have 1 rows"):
            ImplicitSolutionMap([[1.0]], [[1.0], [2.0]])

    def test_ragged_matrix_is_refused(self) -> None:
        """Rows of different length are refused."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "rectangular"):
            ImplicitSolutionMap([[1.0, 0.0], [0.0]], [[1.0], [1.0]])

    def test_direction_must_be_a_sequence_of_reals(self) -> None:
        """A string and a list with a string entry are both refused."""
        solution = ImplicitSolutionMap([[2.0]], [[1.0]])
        with self.assertRaisesRegex(
            SolutionDerivativeInputError, "sequence of numbers"
        ):
            solution.tangent_vector("a")  # type: ignore[arg-type]
        with self.assertRaisesRegex(SolutionDerivativeInputError, "real numbers"):
            solution.tangent_vector(["a"])  # type: ignore[list-item]

    def test_asymmetric_matrix_on_the_symmetric_route(self) -> None:
        """The symmetric factorization refuses K = [[1, 2], [0, 1]].

        The map is built, but its status is ``invalid_structure`` with the
        reason naming the matrix, and a tangent request returns that status
        instead of a derivative.
        """
        solution = ImplicitSolutionMap(
            [[1.0, 2.0], [0.0, 1.0]], [[1.0], [1.0]], symmetric=True
        )
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn("not a valid symmetric matrix", solution.reason)
        tangent = solution.tangent_vector((1.0,))
        self.assertEqual(tangent.status, "invalid_structure")
        self.assertIsNone(tangent.dz)

    def test_mismatching_check_matrix_breaks_the_tangent(self) -> None:
        """K = 2 with a check matrix 3 leaves a residual of 1/2 in |dz| 1/2.

        For ``K = [[2]]``, ``R = [[1]]`` and ``d = 1`` the tangent is ``dz =
        -1/2``. Recomputed with the check matrix ``[[3]]`` the residual is
        ``3 (-1/2) + 1 = -1/2``; the scale is ``3 (1/2) + 1 = 5/2``, so the
        scaled residual is ``1/5``, far above the tolerance.
        """
        solution = ImplicitSolutionMap([[2.0]], [[1.0]], check_jacobian_z=[[3.0]])
        tangent = solution.tangent_vector((1.0,))
        self.assertEqual(tangent.status, "breakdown")
        self.assertIsNone(tangent.dz)
        self.assertIn("tangent residual", tangent.reason)
        self.assertAlmostEqual(tangent.certificate.tangent_residual, 0.2, delta=1e-15)

    def test_condition_limit_makes_the_map_singular(self) -> None:
        """K = diag(1, 1e-3) has 1-norm condition 1e3; a limit of 10 refuses it."""
        solution = ImplicitSolutionMap(
            [[1.0, 0.0], [0.0, 1e-3]], [[1.0], [1.0]], max_condition=10.0
        )
        self.assertEqual(solution.status, "singular")
        self.assertIn("exceeds max_condition", solution.reason)
        self.assertIsNone(solution.tangent_vector((1.0,)).dz)


class ActiveSetInputs(unittest.TestCase):
    """The classification refuses a non-positive scale."""

    def test_scales_must_be_positive(self) -> None:
        """A zero dual scale is refused."""
        with self.assertRaisesRegex(
            SolutionDerivativeInputError, "scales must be positive"
        ):
            classify_active_set([-1.0], [0.0], [1.0], [0.0])


class RecordAndCallbackRefusals(unittest.TestCase):
    """A malformed record or callback is refused before any factorization."""

    def test_empty_x_is_refused(self) -> None:
        """A record without a primal point is refused."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "non-empty"):
            kkt_solution_map(ridge_problem(), KKTPoint(x=(), theta=(1.0,)))

    def test_multipliers_without_callables_are_refused(self) -> None:
        """An equality multiplier needs the equality callables, and so for nu."""
        with self.assertRaisesRegex(SolutionDerivativeInputError, "equality callables"):
            kkt_solution_map(
                ridge_problem(),
                KKTPoint(x=(1.0,), theta=(1.0,), equality_multipliers=(1.0,)),
            )
        with self.assertRaisesRegex(
            SolutionDerivativeInputError, "inequality callables"
        ):
            kkt_solution_map(
                ridge_problem(),
                KKTPoint(x=(1.0,), theta=(1.0,), inequality_multipliers=(1.0,)),
            )

    def test_gradient_with_a_string_entry_is_invalid_structure(self) -> None:
        """A callback that returns a string for a number is refused by status."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: ("a",),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
        )
        result = kkt_solution_map(problem, ridge_point())
        self.assertEqual(result.status, "invalid_structure")
        self.assertIn("gradient must return real numbers", result.reason)
        self.assertIsNone(result.jvp((1.0,)).dz)

    def test_hessian_with_the_wrong_row_count_is_invalid_structure(self) -> None:
        """A 2-row Hessian for one primal variable is refused by status."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] - th[0],),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0,), (0.0,)),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
        )
        result = kkt_solution_map(problem, ridge_point())
        self.assertEqual(result.status, "invalid_structure")
        self.assertIn("lagrangian_hessian must return 1 rows", result.reason)

    def test_goal_that_is_not_a_sequence_is_refused(self) -> None:
        """A bare number as ``goal_x`` is an input error, not a nonfinite goal."""
        result = kkt_solution_map(ridge_problem(), ridge_point())
        with self.assertRaisesRegex(
            SolutionDerivativeInputError, "sequence of numbers"
        ):
            result.vjp(2.0)  # type: ignore[arg-type]

    def test_tangent_and_adjoint_above_a_tiny_tolerance_are_refused(self) -> None:
        """With tolerance 1e-300 the rounding residual of a solve is refused.

        The problem is ``f = x' H x / 2 - b' x`` with ``H = [[2.3, 0.7],
        [0.7, 1.9]]`` and ``x1 + 0.37 x2 = theta``, solved at ``x = (0.8,
        0.6)``, multiplier ``0.5`` and ``b = H x + 0.5 (1, 0.37)``. The KKT
        residual of the record is at the rounding level, far below the record
        tolerance, so the map is built; the residual of a recomputed solve is
        a few units of ``1e-17`` (observed ``1.8e-17`` for the tangent), which
        is above 1e-300 and must give status ``breakdown`` and no derivative.
        """
        h = ((2.3, 0.7), (0.7, 1.9))
        a = (1.0, 0.37)
        x0 = (0.8, 0.6)
        lam0 = 0.5
        hx = tuple(sum(h[i][j] * x0[j] for j in range(2)) for i in range(2))
        b = tuple(hx[i] + lam0 * a[i] for i in range(2))
        problem = ParametricKKTProblem(
            gradient=lambda x, t: tuple(
                sum(h[i][j] * x[j] for j in range(2)) - b[i] for i in range(2)
            ),
            lagrangian_hessian=lambda x, lam, nu, t: h,
            lagrangian_mixed=lambda x, lam, nu, t: ((0.0,), (0.0,)),
            equality=lambda x, t: (a[0] * x[0] + a[1] * x[1] - t[0],),
            equality_jacobian=lambda x, t: (a,),
            equality_theta=lambda x, t: ((-1.0,),),
        )
        point = KKTPoint(
            x=x0,
            theta=(a[0] * x0[0] + a[1] * x0[1],),
            equality_multipliers=(lam0,),
        )
        solution = kkt_solution_map(problem, point, tolerance=1e-300)
        self.assertEqual(solution.status, "converged")
        tangent = solution.jvp((1.0,))
        self.assertEqual(tangent.status, "breakdown")
        self.assertIsNone(tangent.dx)
        self.assertIn("exceeds the tolerance", tangent.reason)
        adjoint = solution.vjp((1.0, 0.0))
        self.assertEqual(adjoint.status, "breakdown")
        self.assertIsNone(adjoint.gradient)


def irregular_problem() -> tuple[ParametricKKTProblem, KKTPoint]:
    """Return ``f = x'Hx/2 - b'x`` with ``x1 + 0.37 x2 = theta`` and its record.

    ``H = [[2.3, 0.7], [0.7, 1.9]]``, the record is ``x = (0.8, 0.6)`` with
    multiplier ``0.5`` and ``b = H x + 0.5 (1, 0.37)``. Its KKT residual is at
    rounding level and ``K`` has entries that are not exactly representable,
    so a recomputed residual is not exactly zero.
    """
    h = ((2.3, 0.7), (0.7, 1.9))
    a = (1.0, 0.37)
    x0 = (0.8, 0.6)
    lam0 = 0.5
    hx = tuple(sum(h[i][j] * x0[j] for j in range(2)) for i in range(2))
    b = tuple(hx[i] + lam0 * a[i] for i in range(2))
    problem = ParametricKKTProblem(
        gradient=lambda x, t: tuple(
            sum(h[i][j] * x[j] for j in range(2)) - b[i] for i in range(2)
        ),
        lagrangian_hessian=lambda x, lam, nu, t: h,
        lagrangian_mixed=lambda x, lam, nu, t: ((0.0,), (0.0,)),
        equality=lambda x, t: (a[0] * x[0] + a[1] * x[1] - t[0],),
        equality_jacobian=lambda x, t: (a,),
        equality_theta=lambda x, t: ((-1.0,),),
    )
    point = KKTPoint(
        x=x0, theta=(a[0] * x0[0] + a[1] * x0[1],), equality_multipliers=(lam0,)
    )
    return problem, point


def ridge_inner(theta: tuple[float, ...]) -> InnerSolution:
    """Return the exact inner solution ``x = theta`` of the ridge problem."""
    return InnerSolution(KKTPoint(x=(theta[0],), theta=theta), True, "converged")


class RegularizedRefusals(unittest.TestCase):
    """The regularized map withholds a derivative whose solve fails its test."""

    def test_tiny_tolerance_refuses_every_regularized_solve(self) -> None:
        """A tolerance below the rounding level gives breakdown for all solves.

        The scaled normal-equation residual of a ridge solve on the matrix of
        :func:`irregular_problem` is about ``2e-17``; with the tolerance
        ``1e-300`` the tangent, the adjoint and the dot test must each report
        ``breakdown`` and return no derivative.
        """
        problem, point = irregular_problem()
        solution = regularized_kkt_solution_map(
            problem, point, regularization=1e-6, tolerance=1e-300
        )
        self.assertEqual(solution.solve_status, "converged")
        tangent = solution.jvp((1.0,))
        self.assertEqual(tangent.solve_status, "breakdown")
        self.assertIsNone(tangent.dz)
        self.assertIn("exceeds", tangent.reason)
        adjoint = solution.vjp((1.0, 0.0))
        self.assertEqual(adjoint.solve_status, "breakdown")
        self.assertIsNone(adjoint.gradient)
        check = solution.dot_test()
        self.assertEqual(check.status, "breakdown")
        self.assertIsNone(check.tangent_side)

    def test_record_that_is_not_a_solution_is_refused_everywhere(self) -> None:
        """A point far from the solution has no regularized map and no dot test."""
        problem = ridge_problem()
        far = KKTPoint(x=(5.0,), theta=(0.3,))
        solution = regularized_kkt_solution_map(problem, far, regularization=1e-6)
        self.assertNotEqual(solution.solve_status, "converged")
        self.assertEqual(solution.dot_test().status, solution.solve_status)
        self.assertIsNone(solution.jvp((1.0,)).dz)


class FiniteDifferenceAndBilevelInputs(unittest.TestCase):
    """The study and the bilevel objective refuse malformed callables."""

    def test_solve_must_return_a_fixed_length(self) -> None:
        """A re-solve that changes the length of x is refused."""

        def solve(theta):
            """Return one entry at the base point and two at a perturbed one."""
            return (theta[0],) if theta[0] == 1.0 else (theta[0], theta[0])

        with self.assertRaisesRegex(SolutionDerivativeInputError, "fixed length"):
            finite_difference_study(solve, (1.0,), (1.0,))

    def test_inner_solve_budget_must_be_a_non_negative_integer(self) -> None:
        """Booleans, floats and negative numbers are not budgets."""
        for bad in (True, 1.5, -1):
            with self.subTest(budget=bad):
                with self.assertRaisesRegex(
                    SolutionDerivativeInputError, "max_inner_solves"
                ):
                    BilevelObjective(
                        ridge_inner,
                        ridge_problem(),
                        lambda point: 0.0,
                        lambda point: ((0.0,), (), (), (0.0,)),
                        max_inner_solves=bad,  # type: ignore[arg-type]
                    )

    def test_weak_row_policy_must_be_known(self) -> None:
        """An unknown weak-row policy is refused before the inner solve."""
        objective = BilevelObjective(
            ridge_inner,
            ridge_problem(),
            lambda point: 0.0,
            lambda point: ((0.0,), (), (), (0.0,)),
        )
        with self.assertRaisesRegex(SolutionDerivativeInputError, "weak_rows"):
            objective.approximate((0.3,), regularization=1e-6, weak_rows="both")
        self.assertEqual(objective.inner_solves, 0)

    def test_outer_value_that_is_not_a_real_number(self) -> None:
        """A string outer value gives invalid_structure and no gradient."""
        objective = BilevelObjective(
            ridge_inner,
            ridge_problem(),
            lambda point: "a",  # type: ignore[arg-type,return-value]
            lambda point: ((0.0,), (), (), (0.0,)),
        )
        result = objective.approximate((0.3,), regularization=1e-6)
        self.assertEqual(result.solve_status, "invalid_structure")
        self.assertIn("not a real number", result.reason)
        self.assertIsNone(result.gradient)

    def test_outer_value_that_is_not_finite(self) -> None:
        """An infinite outer value gives nonfinite and no gradient."""
        objective = BilevelObjective(
            ridge_inner,
            ridge_problem(),
            lambda point: float("inf"),
            lambda point: ((0.0,), (), (), (0.0,)),
        )
        result = objective.approximate((0.3,), regularization=1e-6)
        self.assertEqual(result.solve_status, "nonfinite")
        self.assertIsNone(result.gradient)

    def test_outer_gradient_that_is_not_finite(self) -> None:
        """A NaN in the outer gradient gives nonfinite and no gradient."""
        objective = BilevelObjective(
            ridge_inner,
            ridge_problem(),
            lambda point: 0.0,
            lambda point: ((float("nan"),), (), (), (0.0,)),
        )
        result = objective.approximate((0.3,), regularization=1e-6)
        self.assertEqual(result.solve_status, "nonfinite")
        self.assertIn("outer gradient is not finite", result.reason)
        self.assertIsNone(result.gradient)


def two_by_two_problem() -> OperatorKKTProblem:
    """Return ``f = x'diag(1, 3)x/2 - theta (1, 3)'x`` as operators.

    At ``theta = 1`` the solution is ``x = (1, 1)`` with zero gradient, so the
    Newton correction of the record is zero. The tangent is ``dx/dtheta =
    (1, 1)`` because ``H x = theta (1, 3)``.
    """
    e = (1.0, 3.0)
    dense = ParametricKKTProblem(
        gradient=lambda x, t: (x[0] - t[0] * e[0], 3.0 * x[1] - t[0] * e[1]),
        lagrangian_hessian=lambda x, lam, nu, t: ((1.0, 0.0), (0.0, 3.0)),
        lagrangian_mixed=lambda x, lam, nu, t: ((-e[0],), (-e[1],)),
    )
    return operator_problem_from_dense(dense)


def scaled_operator_problem(scale: float) -> OperatorKKTProblem:
    """Return ``f = scale x^2 / 2 - theta x`` with ``H`` as a callback operator."""
    return OperatorKKTProblem(
        gradient=lambda x, t: (scale * x[0] - t[0],),
        lagrangian_hessian=lambda x, lam, nu, t: CallbackOperator(
            (1, 1),
            lambda v: [scale * c for c in v],
            lambda v: [scale * c for c in v],
        ),
        lagrangian_mixed=lambda x, lam, nu, t: DenseOperator(((-1.0,),)),
    )


class OperatorRouteExits(unittest.TestCase):
    """The operator route reports a failed Krylov solve instead of a value."""

    def test_one_iteration_is_not_enough_for_two_distinct_eigenvalues(self) -> None:
        """MINRES on diag(1, 3) needs two iterations; with one it must say so.

        The record is an exact solution, so the Newton correction is the zero
        vector and the map is built. Every later solve stops with
        ``max_iterations`` and returns no derivative, and the dot test reports
        the same status.
        """
        solution = operator_kkt_solution_map(
            two_by_two_problem(), KKTPoint(x=(1.0, 1.0), theta=(1.0,)), max_iterations=1
        )
        self.assertEqual(solution.status, "converged")
        tangent = solution.jvp((1.0,))
        self.assertEqual(tangent.status, "max_iterations")
        self.assertIsNone(tangent.dz)
        adjoint = solution.vjp((1.0, 1.0))
        self.assertEqual(adjoint.status, "max_iterations")
        self.assertIsNone(adjoint.gradient)
        self.assertEqual(solution.dot_test().status, "max_iterations")

    def test_with_room_the_tangent_is_the_closed_form(self) -> None:
        """Without the cap, dx/dtheta = H^-1 (1, 3) = (1, 1).

        The entries are solved to the Krylov tolerance, so the comparison uses
        the solve tolerance ``1e-8`` of the route.
        """
        solution = operator_kkt_solution_map(
            two_by_two_problem(), KKTPoint(x=(1.0, 1.0), theta=(1.0,))
        )
        tangent = solution.jvp((1.0,))
        self.assertEqual(tangent.status, "converged")
        assert tangent.dx is not None
        for got in tangent.dx:
            self.assertAlmostEqual(got, 1.0, delta=1e-8)

    def test_a_product_that_overflows_is_nonfinite(self) -> None:
        """K = 1e-300 turns a direction of 1e10 into a solution of 1e310.

        The solution overflows the float range, which the operator refuses as
        ``nonfinite`` for the tangent and for the adjoint. A goal with an
        infinite entry is refused by name before any solve.
        """
        solution = operator_kkt_solution_map(
            scaled_operator_problem(1e-300), KKTPoint(x=(1.0,), theta=(1e-300,))
        )
        self.assertEqual(solution.status, "converged")
        tangent = solution.jvp((1e10,))
        self.assertEqual(tangent.status, "nonfinite")
        self.assertIsNone(tangent.dz)
        adjoint = solution.vjp((1e10,))
        self.assertEqual(adjoint.status, "nonfinite")
        self.assertIsNone(adjoint.gradient)
        refused = solution.vjp((float("inf"),))
        self.assertEqual(refused.status, "nonfinite")
        self.assertIn("goal_x is not finite", refused.reason)

    def test_record_whose_newton_solve_overflows_is_refused(self) -> None:
        """A gradient of 1e10 against K = 1e-300 cannot be confirmed as a solution."""
        problem = scaled_operator_problem(1e-300)
        problem = OperatorKKTProblem(
            gradient=lambda x, t: (1e10,),
            lagrangian_hessian=problem.lagrangian_hessian,
            lagrangian_mixed=problem.lagrangian_mixed,
        )
        solution = operator_kkt_solution_map(problem, KKTPoint(x=(1.0,), theta=(1.0,)))
        self.assertEqual(solution.status, "breakdown")
        self.assertIn("Newton correction", solution.reason)
        self.assertIsNone(solution.jvp((1.0,)).dz)


class OperatorCallbackRefusals(unittest.TestCase):
    """Malformed operator callbacks are refused by status, not by a crash."""

    def equality_problem(self, jacobian, hessian=None) -> OperatorKKTProblem:
        """Return ``f = x^2/2`` with ``c = x1 - theta`` and the given Jacobian."""
        return OperatorKKTProblem(
            gradient=lambda x, t: (x[0],),
            lagrangian_hessian=hessian
            or (lambda x, lam, nu, t: DenseOperator(((1.0,),))),
            lagrangian_mixed=lambda x, lam, nu, t: DenseOperator(((0.0,),)),
            equality=lambda x, t: (x[0] - t[0],),
            equality_jacobian=jacobian,
            equality_theta=lambda x, t: DenseOperator(((-1.0,),)),
        )

    def record(self) -> KKTPoint:
        """Return the record ``x = 0``, ``theta = 0`` with multiplier 0."""
        return KKTPoint(x=(0.0,), theta=(0.0,), equality_multipliers=(0.0,))

    def test_jacobian_that_is_not_an_operator(self) -> None:
        """A string is not an operator and the reason names the callback."""
        solution = operator_kkt_solution_map(
            self.equality_problem(lambda x, t: "a"), self.record()
        )
        self.assertEqual(solution.status, "invalid_structure")
        self.assertIn(
            "equality_jacobian must return a linear operator", solution.reason
        )

    def test_jacobian_product_that_is_not_finite(self) -> None:
        """A transposed product with NaN is refused as nonfinite."""
        bad = CallbackOperator(
            (1, 1), lambda v: [0.0], lambda v: [float("nan")], name="bad"
        )
        solution = operator_kkt_solution_map(
            self.equality_problem(lambda x, t: bad), self.record()
        )
        self.assertEqual(solution.status, "nonfinite")
        self.assertIn("Jacobian product failed", solution.reason)

    def test_hessian_product_that_is_not_finite(self) -> None:
        """A Hessian whose product is NaN is refused as nonfinite."""
        bad = CallbackOperator(
            (1, 1), lambda v: [float("nan")], lambda v: [float("nan")], name="bad"
        )
        solution = operator_kkt_solution_map(
            self.equality_problem(
                lambda x, t: DenseOperator(((1.0,),)), lambda x, lam, nu, t: bad
            ),
            self.record(),
        )
        self.assertEqual(solution.status, "nonfinite")
        self.assertIn("Hessian product failed", solution.reason)

    def test_jacobian_that_fails_only_when_scaled(self) -> None:
        """A non-inspectable Jacobian whose forward product is NaN is refused.

        The transposed product of the zero multiplier is finite, so the record
        passes its first tests; the norm estimate of the Jacobian then needs
        the forward product, which is not finite.
        """
        bad = CallbackOperator(
            (1, 1), lambda v: [float("nan")], lambda v: [0.0], name="bad"
        )
        solution = operator_kkt_solution_map(
            self.equality_problem(lambda x, t: bad), self.record()
        )
        self.assertEqual(solution.status, "nonfinite")
        self.assertIn("Jacobian product failed", solution.reason)

    def test_zero_jacobian_gives_a_singular_map(self) -> None:
        """A zero constraint Jacobian makes K = [[1, 0], [0, 0]] singular.

        The Jacobian is a callback operator, so its norm is estimated by power
        iteration; for the zero operator every start gives zero and the
        estimate is zero. The singularity of ``K`` is then found by the probe.
        """
        zero = CallbackOperator((1, 1), lambda v: [0.0], lambda v: [0.0], name="zero")
        solution = operator_kkt_solution_map(
            self.equality_problem(lambda x, t: zero), self.record()
        )
        self.assertEqual(solution.status, "singular")
        self.assertIsNone(solution.jvp((1.0,)).dz)

    def test_multiplier_without_callables_is_refused(self) -> None:
        """Equality and inequality multipliers need their callables."""
        problem = two_by_two_problem()
        with self.assertRaisesRegex(SolutionDerivativeInputError, "equality callables"):
            operator_kkt_solution_map(
                problem,
                KKTPoint(x=(1.0, 1.0), theta=(1.0,), equality_multipliers=(1.0,)),
            )
        with self.assertRaisesRegex(
            SolutionDerivativeInputError, "inequality callables"
        ):
            operator_kkt_solution_map(
                problem,
                KKTPoint(x=(1.0, 1.0), theta=(1.0,), inequality_multipliers=(1.0,)),
            )


if __name__ == "__main__":
    unittest.main()
