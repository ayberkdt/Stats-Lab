"""Guard branches of the nonlinear-program declaration and its evaluator.

The checks drive the declaration and the wrapper with small hand-made
problems: ``f(x, y) = x**2 + y**2`` with a one-row equality block
``x + y - 1`` or a two-row block whose callbacks return the wrong number of
rows or entries. A refusal is checked by its type and by the fragment of the
message that names the cause; a callback that raises ``ValueError`` outside
its domain must come back as ``NLPEvaluationError`` with the failure counted,
while a callback that returns the wrong number of entries is a caller error
and must stay a ``ValueError``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    check_problem_derivatives,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.nlp import (
    CountedProblem,
    NLPEvaluationError,
    NLPKKTResidual,
)


def _value(x):
    """Return the one-row constraint ``x + y - 1``."""
    return (x[0] + x[1] - 1.0,)


def _jacobian(_x):
    """Return the Jacobian ``(1, 1)`` of :func:`_value`."""
    return ((1.0, 1.0),)


def _block(kind="equality", **overrides):
    """Return a valid one-row block of the given kind, with fields overridden."""
    fields = {"kind": kind, "size": 1, "value": _value, "jacobian": _jacobian}
    fields.update(overrides)
    return ConstraintBlock(**fields)


def _problem(**overrides):
    """Return ``min x**2 + y**2`` with fields overridden."""
    fields = {
        "dimension": 2,
        "objective": lambda x: x[0] ** 2 + x[1] ** 2,
        "gradient": lambda x: (2.0 * x[0], 2.0 * x[1]),
    }
    fields.update(overrides)
    return NonlinearProblem(**fields)


class ConstraintBlockDeclaration(unittest.TestCase):
    """A block refuses an inconsistent declaration."""

    def test_size_must_be_an_integer(self) -> None:
        """A float or ``bool`` size is a ``TypeError``."""
        for bad in (1.0, True):
            with self.subTest(size=bad):
                with self.assertRaisesRegex(TypeError, "size must be an integer"):
                    _block(size=bad)

    def test_size_must_be_positive(self) -> None:
        """A block of zero rows is refused."""
        with self.assertRaisesRegex(ValueError, "size must be positive"):
            _block(size=0)

    def test_scale_length(self) -> None:
        """Two row scales for one row are refused by name."""
        with self.assertRaisesRegex(ValueError, "scale must have length 1"):
            _block(scale=(1.0, 2.0))

    def test_scale_must_be_positive(self) -> None:
        """A zero row scale is refused."""
        with self.assertRaisesRegex(ValueError, "scale must be positive and finite"):
            _block(scale=(0.0,))


class ProblemDeclaration(unittest.TestCase):
    """A problem refuses inconsistent data."""

    def test_dimension(self) -> None:
        """Dimension ``0`` is refused."""
        with self.assertRaisesRegex(ValueError, "dimension must be a positive"):
            _problem(dimension=0)

    def test_equality_block_of_the_wrong_kind(self) -> None:
        """An inequality block in the equality slot is refused."""
        with self.assertRaisesRegex(ValueError, "equality must be an equality block"):
            _problem(equality=_block("inequality"))

    def test_inequality_block_of_the_wrong_kind(self) -> None:
        """An equality block in the inequality slot is refused."""
        with self.assertRaisesRegex(
            ValueError, "inequality must be an inequality block"
        ):
            _problem(inequality=_block("equality"))

    def test_bounds_length(self) -> None:
        """One lower bound for two variables is refused."""
        with self.assertRaisesRegex(ValueError, "bounds must have length"):
            _problem(lower=(0.0,))

    def test_nan_bound(self) -> None:
        """A nan bound is refused."""
        with self.assertRaisesRegex(ValueError, "bounds must not be NaN"):
            _problem(upper=(1.0, math.nan))

    def test_objective_scale(self) -> None:
        """A non-positive objective scale is refused."""
        with self.assertRaisesRegex(ValueError, "objective_scale must be positive"):
            _problem(objective_scale=0.0)

    def test_evaluation_budget(self) -> None:
        """A budget of ``0`` (or a ``bool``) is refused."""
        for bad in (0, True):
            with self.subTest(max_evaluations=bad):
                with self.assertRaisesRegex(ValueError, "max_evaluations must be"):
                    _problem(max_evaluations=bad)


class LagrangianHessianInputs(unittest.TestCase):
    """The exact Lagrangian Hessian checks its multipliers and its callbacks."""

    def _with_hessian(self):
        """Return a problem with exact Hessians for ``f`` and an equality block."""
        block = _block("equality", hessian=lambda _x, _w: ((0.0, 0.0), (0.0, 0.0)))
        return _problem(hessian=lambda _x: ((2.0, 0.0), (0.0, 2.0)), equality=block)

    def test_equality_multiplier_length(self) -> None:
        """Two multipliers for one equality row are refused."""
        with self.assertRaisesRegex(ValueError, "equality_multipliers has the wrong"):
            self._with_hessian().lagrangian_hessian((0.0, 0.0), (1.0, 2.0))

    def test_inequality_multiplier_length(self) -> None:
        """One multiplier for no inequality row is refused."""
        with self.assertRaisesRegex(ValueError, "inequality_multipliers has the wrong"):
            self._with_hessian().lagrangian_hessian((0.0, 0.0), (1.0,), (1.0,))

    def test_evaluation_error_passes_through_unchanged(self) -> None:
        """A callback that declares the point infeasible keeps its own message."""

        def hessian(_x):
            raise NLPEvaluationError("log of a nonpositive number")

        problem = _problem(hessian=hessian)
        with self.assertRaisesRegex(NLPEvaluationError, "log of a nonpositive"):
            problem.lagrangian_hessian((0.0, 0.0))

    def test_wrong_shape_from_the_wrapper(self) -> None:
        """A ``1 x 1`` Hessian for two variables is refused by the wrapper."""
        problem = _problem(hessian=lambda _x: ((2.0,),))
        with self.assertRaisesRegex(ValueError, "Hessian must be n x n"):
            CountedProblem(problem).lagrangian_hessian((0.0, 0.0), (), ())

    def test_non_finite_hessian_counts_a_failure(self) -> None:
        """A nan entry is a failure of evaluation, counted once."""
        problem = _problem(hessian=lambda _x: ((math.nan, 0.0), (0.0, 2.0)))
        counted = CountedProblem(problem)
        with self.assertRaisesRegex(NLPEvaluationError, "Hessian is not finite"):
            counted.lagrangian_hessian((0.0, 0.0), (), ())
        self.assertEqual(counted.counts.failures, 1)


class CallbackShapes(unittest.TestCase):
    """Wrong sizes are caller errors; domain errors are evaluation failures."""

    def test_gradient_of_the_wrong_length_is_a_value_error(self) -> None:
        """One entry for two variables is a ``ValueError``, counted as no failure."""
        counted = CountedProblem(_problem(gradient=lambda _x: (1.0,)))
        with self.assertRaisesRegex(ValueError, "gradient must have length 2, got 1"):
            counted.gradient((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 0)

    def test_jacobian_with_too_few_rows(self) -> None:
        """A two-row block whose Jacobian has one row is refused."""
        block = _block("equality", size=2, value=lambda _x: (0.0, 0.0))
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(ValueError, "one row per constraint"):
            counted.equality_jacobian((0.0, 0.0))

    def test_jacobian_callback_outside_its_domain(self) -> None:
        """A ``ValueError`` from the Jacobian callback is one counted failure."""

        def jacobian(_x):
            raise ValueError("outside the domain")

        counted = CountedProblem(_problem(equality=_block(jacobian=jacobian)))
        with self.assertRaisesRegex(NLPEvaluationError, "outside the domain"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 1)

    def test_jacobian_callback_declares_a_failure(self) -> None:
        """An ``NLPEvaluationError`` from the Jacobian callback is counted."""

        def jacobian(_x):
            raise NLPEvaluationError("not defined here")

        counted = CountedProblem(_problem(equality=_block(jacobian=jacobian)))
        with self.assertRaisesRegex(NLPEvaluationError, "not defined here"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 1)

    def test_jacobian_row_of_the_wrong_length(self) -> None:
        """A row of three entries for two variables is a ``ValueError``."""
        block = _block(jacobian=lambda _x: ((1.0, 1.0, 1.0),))
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(ValueError, "jacobian row must have length 2"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 0)

    def test_jvp_outside_its_domain(self) -> None:
        """A ``ValueError`` from a Jacobian-vector product is one counted failure."""

        def jvp(_x, _v):
            raise ValueError("outside the domain")

        block = ConstraintBlock("equality", 1, _value, jvp=jvp)
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(NLPEvaluationError, "outside the domain"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 1)

    def test_jvp_of_the_wrong_length(self) -> None:
        """A product with two entries for a one-row block is a ``ValueError``."""
        block = ConstraintBlock("equality", 1, _value, jvp=lambda _x, _v: (1.0, 1.0))
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(ValueError, "jvp must have length 1"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 0)

    def test_vjp_of_the_wrong_length(self) -> None:
        """A transposed product with three entries is a ``ValueError``."""
        block = ConstraintBlock(
            "equality", 1, _value, vjp=lambda _x, _w: (1.0, 1.0, 1.0)
        )
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(ValueError, "vjp must have length 2"):
            counted.equality_jacobian((0.0, 0.0))

    def test_vjp_outside_its_domain(self) -> None:
        """An ``ArithmeticError`` from a transposed product is a counted failure."""

        def vjp(_x, _w):
            raise ZeroDivisionError("pole")

        block = ConstraintBlock("equality", 1, _value, vjp=vjp)
        counted = CountedProblem(_problem(equality=block))
        with self.assertRaisesRegex(NLPEvaluationError, "pole"):
            counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.failures, 1)


class KKTResidualInputs(unittest.TestCase):
    """The KKT residual and the derivative check refuse wrong lengths."""

    def test_point_length(self) -> None:
        """A point of length 3 for two variables is refused."""
        with self.assertRaisesRegex(ValueError, "x must have length dimension"):
            nlp_kkt_residual(_problem(), (0.0, 0.0, 0.0))

    def test_multiplier_lengths(self) -> None:
        """A multiplier for a problem without constraints is refused."""
        with self.assertRaisesRegex(ValueError, "multiplier lengths must match"):
            nlp_kkt_residual(_problem(), (0.0, 0.0), (1.0,))

    def test_bound_multiplier_length(self) -> None:
        """One lower-bound multiplier for two variables is refused."""
        with self.assertRaisesRegex(ValueError, "bound multipliers must have length"):
            nlp_kkt_residual(_problem(), (0.0, 0.0), lower_multipliers=(0.0,))

    def test_row_scale_must_be_positive(self) -> None:
        """A zero equality row scale is refused."""
        problem = _problem(equality=_block())
        with self.assertRaisesRegex(ValueError, "row scales must be positive"):
            nlp_kkt_residual(problem, (0.0, 0.0), (0.0,), equality_scales=(0.0,))

    def test_derivative_check_point_length(self) -> None:
        """The derivative check refuses a point of the wrong length."""
        with self.assertRaisesRegex(ValueError, "x must have length dimension"):
            check_problem_derivatives(_problem(), (0.0,))


class KKTResidualMaximum(unittest.TestCase):
    """A nan component makes the scaled maximum nan, never a number."""

    def test_nan_component_gives_nan(self) -> None:
        """One nan among finite parts: ``max_scaled`` is nan, not the finite maximum."""
        parts = {
            "stationarity": 0.0,
            "equality_violation": 0.0,
            "inequality_violation": 0.0,
            "dual_sign_violation": 0.0,
            "complementarity": 0.0,
            "scaled_stationarity": 1.0,
            "scaled_equality": math.nan,
            "scaled_inequality": 2.0,
            "scaled_dual_sign": 0.0,
            "scaled_complementarity": 0.0,
            "multiplier_scale": 1.0,
            "complementarity_scale": 1.0,
        }
        self.assertTrue(math.isnan(NLPKKTResidual(**parts).max_scaled))
        parts["scaled_equality"] = 0.5
        self.assertEqual(NLPKKTResidual(**parts).max_scaled, 2.0)


if __name__ == "__main__":
    unittest.main()
