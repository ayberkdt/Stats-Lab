"""Guard branches of the sparse and matrix-free interior-point method.

Expected values are hand derivations on two small problems:

* ``min x**2 + y**2`` subject to ``x + y = 1``: the Lagrange conditions give
  ``(1/2, 1/2)`` with ``lambda = -1``;
* ``min 0`` subject to ``x + y = 1`` (zero Hessian): any point of the line is
  a solution, so the check is ``x + y = 1`` up to the stopping tolerance
  ``1e-8`` of the residual.

A Hessian ``-1e30`` is beyond the largest primal shift ``1e20``; an objective
that is defined only at the start point leaves every trial point outside the
domain, so the line search must fail twice (once before and once after the
dual reset) and report stagnation.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg import DenseOperator, from_dense
from uncertis.numerics.optimize.constrained import interior_point_sparse as sp
from uncertis.numerics.optimize.constrained.interior_point_sparse import (
    SparseConstraintBlock,
    SparseNonlinearProblem,
    minimize_interior_point_sparse,
)
from uncertis.numerics.optimize.constrained.nlp import NLPEvaluationError


def line_block(jacobian=None, **overrides) -> SparseConstraintBlock:
    """Return the affine equality row ``x + y - 1 = 0``."""
    fields = {
        "kind": "equality",
        "size": 1,
        "value": lambda x: (x[0] + x[1] - 1.0,),
        "jacobian": jacobian or (lambda _x: from_dense(((1.0, 1.0),))),
        "hessian": None,
        "linear": True,
    }
    fields.update(overrides)
    return SparseConstraintBlock(**fields)


def line_problem(**overrides) -> SparseNonlinearProblem:
    """Return ``min x**2 + y**2`` subject to ``x + y = 1``."""
    fields = {
        "dimension": 2,
        "objective": lambda x: x[0] ** 2 + x[1] ** 2,
        "gradient": lambda x: (2.0 * x[0], 2.0 * x[1]),
        "hessian": lambda _x: from_dense(((2.0, 0.0), (0.0, 2.0))),
        "equality": line_block(),
    }
    fields.update(overrides)
    return SparseNonlinearProblem(**fields)


class SparseBlockDeclaration(unittest.TestCase):
    """A sparse block refuses an inconsistent declaration."""

    def test_kind(self) -> None:
        """An unknown kind is refused."""
        with self.assertRaisesRegex(ValueError, "kind must be"):
            line_block(kind="between")

    def test_size(self) -> None:
        """A zero or ``bool`` size is refused."""
        for bad in (0, True, 1.5):
            with self.subTest(size=bad):
                with self.assertRaisesRegex(ValueError, "size must be a positive"):
                    line_block(size=bad)

    def test_callables(self) -> None:
        """A value that is not callable is refused."""
        with self.assertRaisesRegex(ValueError, "value and jacobian must be callables"):
            line_block(value=(0.0,))

    def test_hessian_callable_or_none(self) -> None:
        """A Hessian that is neither callable nor ``None`` is refused."""
        with self.assertRaisesRegex(ValueError, "hessian must be a callable or None"):
            line_block(hessian=3.0)


class SparseProblemDeclaration(unittest.TestCase):
    """A sparse problem refuses inconsistent data."""

    def test_dimension(self) -> None:
        """Dimension ``0`` is refused."""
        with self.assertRaisesRegex(ValueError, "dimension must be a positive"):
            line_problem(dimension=0)

    def test_equality_block_of_the_wrong_kind(self) -> None:
        """An inequality block in the equality slot is refused."""
        with self.assertRaisesRegex(ValueError, "equality must be an equality block"):
            line_problem(equality=line_block(kind="inequality"))

    def test_inequality_block_of_the_wrong_kind(self) -> None:
        """An equality block in the inequality slot is refused."""
        with self.assertRaisesRegex(
            ValueError, "inequality must be an inequality block"
        ):
            line_problem(inequality=line_block())

    def test_bound_lengths(self) -> None:
        """One upper bound for two variables is refused."""
        with self.assertRaisesRegex(ValueError, "bounds must have length"):
            line_problem(upper=(1.0,))

    def test_nan_bound(self) -> None:
        """A nan bound is refused."""
        with self.assertRaisesRegex(ValueError, "bounds must not be NaN"):
            line_problem(lower=(math.nan, 0.0))

    def test_crossed_bounds(self) -> None:
        """A lower bound above its upper bound is refused."""
        with self.assertRaisesRegex(ValueError, "lower bound exceeds"):
            line_problem(lower=(2.0, 0.0), upper=(1.0, 1.0))

    def test_convex_flag_type(self) -> None:
        """``convex`` must be a ``bool``."""
        with self.assertRaisesRegex(ValueError, "convex must be a bool"):
            line_problem(convex=1)

    def test_evaluation_budget(self) -> None:
        """A budget of ``0`` is refused."""
        with self.assertRaisesRegex(ValueError, "max_evaluations must be"):
            line_problem(max_evaluations=0)


class SparseArguments(unittest.TestCase):
    """Bad arguments of the solver are refused before any evaluation."""

    def _refused(self, pattern: str, **options) -> None:
        """Check that the solver refuses ``options``, naming ``pattern``."""
        with self.assertRaisesRegex(ValueError, pattern):
            minimize_interior_point_sparse(line_problem(), (0.0, 0.0), **options)

    def test_tolerance(self) -> None:
        """A zero tolerance is refused by name."""
        self._refused("tolerance must be positive", tolerance=0.0)

    def test_iteration_limit_type(self) -> None:
        """A float iteration limit is a ``TypeError``."""
        with self.assertRaisesRegex(TypeError, "max_iterations must be an integer"):
            minimize_interior_point_sparse(
                line_problem(),
                (0.0, 0.0),
                max_iterations=2.5,  # type: ignore[arg-type]
            )

    def test_iteration_limit_value(self) -> None:
        """An iteration limit of ``0`` is refused by name."""
        self._refused("max_iterations must be positive", max_iterations=0)

    def test_initial_barrier_parameter(self) -> None:
        """A negative ``mu0`` is refused by name."""
        self._refused("mu0 must be positive", mu0=-1.0)

    def test_slack_floor(self) -> None:
        """A zero slack floor is refused by name."""
        self._refused("slack_floor must be positive", slack_floor=0.0)

    def test_linear_tolerance(self) -> None:
        """A nan MINRES tolerance is refused by name."""
        self._refused("linear_tolerance must be positive", linear_tolerance=math.nan)

    def test_linear_residual_tolerance(self) -> None:
        """A zero residual tolerance is refused by name."""
        self._refused(
            "linear_residual_tolerance must be positive", linear_residual_tolerance=0.0
        )

    def test_dual_regularization(self) -> None:
        """A negative dual regularization is refused by name."""
        self._refused("dual_regularization must be finite", dual_regularization=-1.0)

    def test_initial_multiplier_lengths(self) -> None:
        """Two equality multipliers for one equality row are refused."""
        self._refused(
            "initial multipliers must match", equality_multipliers0=(0.0, 0.0)
        )

    def test_initial_inequality_multipliers_must_be_positive(self) -> None:
        """A zero inequality multiplier is refused by name."""
        problem = line_problem(
            inequality=SparseConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] - 5.0,),
                lambda _x: from_dense(((1.0, 0.0),)),
                None,
                True,
            )
        )
        with self.assertRaisesRegex(
            ValueError, "inequality multipliers must be positive"
        ):
            minimize_interior_point_sparse(
                problem, (0.0, 0.0), inequality_multipliers0=(0.0,)
            )


class CallbackShapes(unittest.TestCase):
    """Wrong sizes are caller errors; domain errors are evaluation failures."""

    def test_gradient_of_the_wrong_length(self) -> None:
        """One gradient entry for two variables is a ``ValueError``."""
        problem = line_problem(gradient=lambda _x: (1.0,))
        with self.assertRaisesRegex(ValueError, "gradient must have length 2, got 1"):
            minimize_interior_point_sparse(problem, (0.0, 0.0))

    def test_jacobian_of_the_wrong_shape(self) -> None:
        """A ``2 x 2`` Jacobian for a one-row block is a ``ValueError``."""
        block = line_block(lambda _x: from_dense(((1.0, 1.0), (1.0, 1.0))))
        with self.assertRaisesRegex(ValueError, "jacobian must have shape"):
            minimize_interior_point_sparse(line_problem(equality=block), (0.0, 0.0))

    def test_jacobian_outside_its_domain(self) -> None:
        """A ``ValueError`` from the Jacobian callback is a ``nonfinite`` start."""

        def jacobian(_x):
            raise ValueError("outside the domain")

        result = minimize_interior_point_sparse(
            line_problem(equality=line_block(jacobian)), (0.0, 0.0)
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertIn("outside the domain", result.message)

    def test_jacobian_that_declares_a_failure(self) -> None:
        """An ``NLPEvaluationError`` from the Jacobian is a ``nonfinite`` start."""

        def jacobian(_x):
            raise NLPEvaluationError("not defined here")

        result = minimize_interior_point_sparse(
            line_problem(equality=line_block(jacobian)), (0.0, 0.0)
        )
        self.assertEqual(result.status, "nonfinite")
        self.assertIn("not defined here", result.message)


class SparseRoutes(unittest.TestCase):
    """Matrix formats and operators that the two routes accept or refuse."""

    def test_csc_jacobian_is_accepted_by_the_ldl_route(self) -> None:
        """A CSC Jacobian is converted to CSR and the run reaches ``(1/2, 1/2)``."""
        block = line_block(lambda _x: from_dense(((1.0, 1.0),)).to_csc())
        result = minimize_interior_point_sparse(
            line_problem(equality=block), (0.0, 0.0)
        )
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.equality_multipliers[0], -1.0, delta=1e-6)

    def test_operator_jacobian_is_accepted_by_the_matrix_free_route(self) -> None:
        """A dense operator as equality Jacobian: the same solution, ``convex=True``."""
        block = line_block(lambda _x: DenseOperator(((1.0, 1.0),)))
        result = minimize_interior_point_sparse(
            line_problem(equality=block, convex=True),
            (0.0, 0.0),
            route="matrix_free",
        )
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.5, delta=1e-6)

    def test_operator_jacobian_is_refused_by_the_ldl_route(self) -> None:
        """The LDL route needs entries: an operator is reported ``unsupported``."""
        block = line_block(lambda _x: DenseOperator(((1.0, 1.0),)))
        result = minimize_interior_point_sparse(
            line_problem(equality=block), (0.0, 0.0)
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "unsupported")
        self.assertIn("route='matrix_free'", result.message)

    def test_asymmetric_hessian_is_refused(self) -> None:
        """``[[2, 1], [0, 2]]`` is not symmetric: ``invalid_structure``."""
        problem = line_problem(hessian=lambda _x: from_dense(((2.0, 1.0), (0.0, 2.0))))
        result = minimize_interior_point_sparse(problem, (0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "invalid_structure")
        self.assertIn("Hessian is not symmetric", result.message)

    def test_zero_hessian_gets_a_primal_shift(self) -> None:
        """``min 0`` on ``x + y = 1`` has a zero Hessian: a shift makes it solvable.

        Every point of the line is a solution, so the point must satisfy the
        constraint to the stopping tolerance ``1e-8``.
        """
        problem = line_problem(
            objective=lambda _x: 0.0,
            gradient=lambda _x: (0.0, 0.0),
            hessian=lambda _x: from_dense(((0.0, 0.0), (0.0, 0.0))),
        )
        result = minimize_interior_point_sparse(problem, (0.0, 0.0))
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0] + result.x[1], 1.0, delta=1e-7)

    def test_hessian_beyond_the_largest_shift_is_singular(self) -> None:
        """``-1e30`` cannot be repaired by a shift of at most ``1e20``."""
        problem = SparseNonlinearProblem(
            1,
            lambda x: -0.5e30 * x[0] ** 2,
            lambda x: (-1e30 * x[0],),
            lambda _x: from_dense(((-1e30,),)),
        )
        result = minimize_interior_point_sparse(problem, (1.0,))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "singular")
        self.assertIn("no primal shift", result.message)


class LineSearchFailure(unittest.TestCase):
    """A line search that finds no admissible point reports stagnation."""

    def test_objective_defined_only_at_the_start(self) -> None:
        """Every trial point raises: reset once, fail again, stop with stagnation."""

        def objective(x):
            if x[0] != 0.0 or x[1] != 0.0:
                raise ValueError("outside the domain")
            return 0.0

        problem = SparseNonlinearProblem(
            2,
            objective,
            lambda _x: (1.0, 1.0),
            lambda _x: from_dense(((2.0, 0.0), (0.0, 2.0))),
        )
        result = minimize_interior_point_sparse(problem, (0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "stagnation")
        self.assertIn("after a dual reset", result.message)
        self.assertEqual(result.x, (0.0, 0.0))


class DiagonalOfOperator(unittest.TestCase):
    """``_diagonal_of`` reads a diagonal from a method or an attribute."""

    def test_method(self) -> None:
        """A ``diagonal()`` method is called."""

        class WithMethod:
            """Operator with a diagonal method."""

            def diagonal(self):
                """Return the diagonal."""
                return [1.0, 2.0]

        self.assertEqual(sp._diagonal_of(WithMethod(), 2), [1.0, 2.0])

    def test_attribute(self) -> None:
        """A plain ``diagonal`` attribute is read as it is."""

        class WithAttribute:
            """Operator with a diagonal attribute."""

            diagonal = (3.0, 4.0)

        self.assertEqual(sp._diagonal_of(WithAttribute(), 2), [3.0, 4.0])

    def test_wrong_length_or_missing(self) -> None:
        """A diagonal of the wrong length, or none, gives ``None``."""

        class Short:
            """Operator with a too short diagonal."""

            diagonal = (3.0,)

        self.assertIsNone(sp._diagonal_of(Short(), 2))
        self.assertIsNone(sp._diagonal_of(object(), 2))


if __name__ == "__main__":
    unittest.main()
