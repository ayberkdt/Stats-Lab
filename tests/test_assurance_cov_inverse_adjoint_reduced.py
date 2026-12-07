"""Refusals and failed-solve exits of the reduced-space adjoint functional.

The reference model is the scalar affine equation ``2 u - m = 0`` with the
goal ``Q = (u - 3)^2 / 2``. With exact ``Fraction`` arithmetic, at ``m = 4``
the state is ``u = 2``, the goal ``J = 1/2``, the adjoint solves ``2 p =
-(u - 3) = 1`` so ``p = 1/2`` and the gradient is ``Q_m + R_m' p = -p =
-1/2``; the tangent for ``dm = 1`` solves ``2 du = 1`` so ``du = 1/2`` and
``dJ = (u - 3) du = -1/2``. Failed solves are produced by replacing one
callback of that model, and each is expected to be reported through the
status of the record (not as a number), as the module documents. The cases
are otherwise refusals, checked by exception type and a fragment of the
message that names the reason.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from fractions import Fraction

from uncertis.inverse import (
    ForwardMapFunctional,
    ReducedFunctional,
    ResidualModel,
    StateObjective,
    StateSolveError,
    affine_residual_model,
    misfit_objective,
)
from uncertis.inverse.adjoint.reduced import SingularStateError

Q = Fraction


def _affine() -> ResidualModel:
    """Return the model ``2 u - m = 0`` in exact arithmetic."""
    return affine_residual_model([[Q(2)]], [[Q(1)]])


def _goal() -> StateObjective:
    """Return ``Q = (u - 3)^2 / 2``."""
    return misfit_objective([[Q(1)]], [Q(3)])


def _functional(
    model: ResidualModel | None = None, **kwargs: object
) -> ReducedFunctional:
    """Return the reduced functional of the reference model."""
    return ReducedFunctional(model or _affine(), _goal(), **kwargs)  # type: ignore[arg-type]


class _Operator:
    """A 1 x 1 operator with ``shape``, ``matvec`` and ``rmatvec`` only."""

    shape = (1, 1)

    def matvec(self, v: list[float]) -> list[float]:
        """Return ``2 v``."""
        return [2.0 * v[0]]

    def rmatvec(self, v: list[float]) -> list[float]:
        """Return ``2 v``."""
        return [2.0 * v[0]]


class AffineModelRefusalTests(unittest.TestCase):
    """Shape checks of :func:`affine_residual_model`."""

    def test_empty_and_ragged_matrices(self) -> None:
        """A matrix needs a row and a column, and rows of equal length."""
        with self.assertRaisesRegex(ValueError, "at least one row"):
            affine_residual_model([], [[1.0]])
        with self.assertRaisesRegex(ValueError, "at least one row"):
            affine_residual_model([[]], [[1.0]])
        with self.assertRaisesRegex(ValueError, "equal length"):
            affine_residual_model([[1.0, 2.0], [3.0]], [[1.0], [2.0]])

    def test_shape_disagreements(self) -> None:
        """A non-square A, a B with another row count, a wrong absolute shape."""
        with self.assertRaisesRegex(ValueError, "must be square"):
            affine_residual_model([[1.0, 2.0]], [[1.0]])
        with self.assertRaisesRegex(ValueError, "as many rows as A"):
            affine_residual_model([[1.0]], [[1.0], [2.0]])
        with self.assertRaisesRegex(ValueError, "shape of A and B"):
            affine_residual_model([[1.0]], [[1.0]], absolute_a=[[1.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "shape of A and B"):
            affine_residual_model([[1.0]], [[1.0]], absolute_b=[[1.0], [1.0]])

    def test_operator_needs_a_solver(self) -> None:
        """An operator A without a solver cannot be solved with."""
        with self.assertRaisesRegex(ValueError, "needs a solver"):
            affine_residual_model(_Operator(), [[1.0]])


class MisfitRefusalTests(unittest.TestCase):
    """Argument checks of :func:`misfit_objective`."""

    def test_weights_and_prior_scale(self) -> None:
        """Weights must be positive and the prior scale a real number."""
        with self.assertRaisesRegex(ValueError, "weights must be positive"):
            misfit_objective([[1.0]], [1.0], weights=[0.0])
        with self.assertRaisesRegex(TypeError, "prior_scale must be a real number"):
            misfit_objective([[1.0]], [1.0], prior_scale=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "prior_scale must be a real number"):
            misfit_objective([[1.0]], [1.0], prior_scale="2")  # type: ignore[arg-type]


class ConstructionTests(unittest.TestCase):
    """Argument checks of :class:`ReducedFunctional`."""

    def test_types_and_sizes(self) -> None:
        """Model and goal types, and non-empty state and parameter spaces."""
        with self.assertRaisesRegex(TypeError, "ResidualModel"):
            ReducedFunctional(object(), _goal())  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "StateObjective"):
            ReducedFunctional(_affine(), object())  # type: ignore[arg-type]
        empty = dataclasses.replace(_affine(), state_size=0)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            ReducedFunctional(empty, _goal())

    def test_tolerances_and_iteration_limit(self) -> None:
        """Tolerances inside their open ranges, an integer iteration limit."""
        for tol in (0.0, 1.0):
            with self.subTest(state_tolerance=tol):
                with self.assertRaisesRegex(ValueError, r"lie in \(0, 1\)"):
                    _functional(state_tolerance=tol)
        with self.assertRaisesRegex(ValueError, "adjoint_tolerance must be positive"):
            _functional(adjoint_tolerance=0.0)
        for limit in (0, True, 2.5):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "integer >= 1"):
                    _functional(max_newton_iterations=limit)

    def test_goal_and_model_must_agree_on_parameter_size(self) -> None:
        """A goal that expects two parameters cannot sit on a one-parameter model."""
        goal = dataclasses.replace(_goal(), parameter_size=2)
        with self.assertRaisesRegex(ValueError, "disagree on parameter_size"):
            ReducedFunctional(_affine(), goal)


class ExactReferenceTests(unittest.TestCase):
    """The reference values, the cache and the counters."""

    def test_value_gradient_and_tangent_in_exact_arithmetic(self) -> None:
        """``J = 1/2``, gradient ``-1/2``, adjoint ``1/2``, tangent ``dJ = -1/2``."""
        functional = _functional()
        record = functional.gradient([Q(4)])
        self.assertTrue(record.converged)
        self.assertEqual(record.state, (Q(2),))
        self.assertEqual(record.value, Q(1, 2))
        self.assertEqual(record.adjoint, (Q(1, 2),))
        self.assertEqual(record.gradient, (Q(-1, 2),))
        tangent = functional.directional_derivative([Q(4)], [Q(1)])
        self.assertTrue(tangent.converged)
        self.assertEqual(tangent.tangent, (Q(1, 2),))
        self.assertEqual(tangent.value, Q(-1, 2))

    def test_reset_counts_keeps_the_cache(self) -> None:
        """Counters go to zero; the cached state still answers the next request."""
        functional = _functional()
        functional.gradient([Q(4)])
        before = functional.counts
        self.assertEqual(before.state_solves, 1)
        self.assertEqual(before.adjoint_solves, 1)
        functional.reset_counts()
        after = functional.counts
        for name in type(after).__slots__:
            self.assertEqual(getattr(after, name), 0, name)
        again = functional.gradient([Q(4)])
        self.assertTrue(again.cache_hit)
        self.assertEqual(functional.counts.state_solves, 0)


class StateSolveFailureTests(unittest.TestCase):
    """The built-in Newton iteration and the verification of external solves."""

    @staticmethod
    def _newton_model(solve: object) -> ResidualModel:
        """Return the scalar equation ``u - m = 0`` with a given ``state_solve``."""
        return ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [u[0] - m[0]],
            state_solve=solve,  # type: ignore[arg-type]
            state_product=lambda u, m, v, t: list(v),
            parameter_transpose_product=lambda u, m, p: [-p[0]],
            initial_state=(0.0,),
        )

    def test_exact_newton_step_converges(self) -> None:
        """With the true Jacobian solve, ``u - m = 0`` ends in one step."""
        model = self._newton_model(lambda u, m, rhs, t: list(rhs))
        result = _functional(model).state([2.0])
        self.assertTrue(result.converged)
        self.assertEqual(result.state, (2.0,))
        self.assertEqual(result.residual_norm, 0.0)

    def test_wrong_residual_length_is_an_error(self) -> None:
        """A residual callback of the wrong length is a programming error."""
        model = dataclasses.replace(
            self._newton_model(lambda u, m, rhs, t: list(rhs)),
            residual=lambda u, m: [u[0] - m[0], 0.0],
        )
        with self.assertRaisesRegex(ValueError, "wrong length"):
            _functional(model).state([2.0])

    def test_nonfinite_step(self) -> None:
        """A step of nan is reported as ``nonfinite`` and refused by ``value``."""
        model = self._newton_model(lambda u, m, rhs, t: [math.nan])
        functional = _functional(model)
        result = functional.state([2.0])
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        with self.assertRaisesRegex(StateSolveError, "not finite"):
            functional.value([2.0])

    def test_wrong_step_length_is_nonfinite(self) -> None:
        """A step of the wrong length cannot be applied."""
        model = self._newton_model(lambda u, m, rhs, t: [0.0, 0.0])
        self.assertEqual(_functional(model).state([2.0]).status, "nonfinite")

    def test_singular_jacobian(self) -> None:
        """A solve that raises ``SingularStateError`` is reported as ``singular``."""

        def solve(u: object, m: object, rhs: object, t: object) -> list[float]:
            """Raise as a singular Jacobian does."""
            raise SingularStateError("R_u is singular")

        result = _functional(self._newton_model(solve)).state([2.0])
        self.assertEqual(result.status, "singular")
        self.assertFalse(result.converged)

    def test_stagnation_when_no_step_reduces_the_residual(self) -> None:
        """A zero step never reduces ``|R| = 2``: the line search gives up."""
        model = self._newton_model(lambda u, m, rhs, t: [0.0])
        result = _functional(model).state([2.0])
        self.assertEqual(result.status, "stagnation")
        self.assertEqual(result.state, (0.0,))
        self.assertEqual(result.residual_norm, 2.0)

    def test_iteration_limit(self) -> None:
        """Half steps halve the residual: after 3 iterations ``|R| = 2 / 8``.

        The test needs ``|R| <= tol * scale`` with ``scale = |R(u_0)| = 2``,
        which ``0.25`` does not meet for the default tolerance 1e-10.
        """
        model = self._newton_model(lambda u, m, rhs, t: [0.5 * rhs[0]])
        result = _functional(model, max_newton_iterations=3).state([2.0])
        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(result.residual_norm, 0.25)
        self.assertEqual(result.iterations, 3)

    def test_external_solver_with_wrong_length_state(self) -> None:
        """A ``solve_state`` that returns two entries for one unknown is refused."""
        model = dataclasses.replace(
            _affine(), solve_state=lambda m, start: [Q(1), Q(2)]
        )
        result = _functional(model).state([Q(4)])
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)

    def test_external_solution_with_a_nonfinite_residual(self) -> None:
        """A returned state at which the residual divides by zero is not accepted."""
        model = ResidualModel(
            state_size=1,
            parameter_size=1,
            residual=lambda u, m: [1.0 / u[0] - m[0]],
            state_solve=lambda u, m, rhs, t: list(rhs),
            state_product=lambda u, m, v, t: list(v),
            parameter_transpose_product=lambda u, m, p: [-p[0]],
            solve_state=lambda m, start: [0.0],
            initial_state=(1.0,),
        )
        result = _functional(model).state([0.5])
        self.assertEqual(result.status, "nonfinite")

    def test_goal_value_must_be_finite(self) -> None:
        """An infinite goal is refused with a message that says so."""
        goal = dataclasses.replace(_goal(), value=lambda u, m: math.inf)
        functional = ReducedFunctional(_affine(), goal)
        with self.assertRaisesRegex(ValueError, "goal value is not finite"):
            functional.value([Q(4)])


class AdjointAndTangentFailureTests(unittest.TestCase):
    """A failed adjoint or tangent solve is flagged on the record."""

    def test_nonfinite_adjoint_solve(self) -> None:
        """An adjoint of nan, or of the wrong length, gives status ``nonfinite``."""
        for bad in ([math.nan], [1.0, 2.0]):
            with self.subTest(adjoint=bad):
                model = dataclasses.replace(
                    _affine(), state_solve=lambda u, m, rhs, t, bad=bad: bad
                )
                record = _functional(model).gradient([Q(4)])
                self.assertEqual(record.status, "nonfinite")
                self.assertFalse(record.converged)

    def test_nonfinite_gradient(self) -> None:
        """An infinite parameter product makes the gradient ``nonfinite``."""
        model = dataclasses.replace(
            _affine(), parameter_transpose_product=lambda u, m, p: [math.inf]
        )
        record = _functional(model).gradient([Q(4)])
        self.assertEqual(record.status, "nonfinite")

    def test_tangent_needs_a_parameter_product(self) -> None:
        """Without ``parameter_product`` the tangent route is not available."""
        model = dataclasses.replace(_affine(), parameter_product=None)
        with self.assertRaisesRegex(ValueError, "no parameter_product"):
            _functional(model).directional_derivative([Q(4)], [Q(1)])

    def test_nonfinite_tangent_solve(self) -> None:
        """A tangent of nan is flagged and its value stays ``nan``."""
        model = dataclasses.replace(
            _affine(), state_solve=lambda u, m, rhs, t: [math.nan]
        )
        result = _functional(model).directional_derivative([Q(4)], [Q(1)])
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)
        self.assertTrue(math.isnan(result.value))


class _Identity:
    """A one-input one-output forward model ``G(x) = x`` with a vjp."""

    output_dimension = 1
    input_dimension = 1

    def __init__(self, scale: float = 1.0) -> None:
        """Store the multiplier ``scale``."""
        self.scale = scale

    def value(self, x: list[float]) -> tuple[float, ...]:
        """Return ``scale x``."""
        return (self.scale * x[0],)

    def vjp(self, x: list[float], w: list[float]) -> tuple[float, ...]:
        """Return ``scale w``."""
        return (self.scale * w[0],)


class ForwardMapAdapterTests(unittest.TestCase):
    """The adapter over a forward model with ``value`` and ``vjp``."""

    def test_invalidate_forces_a_new_solve(self) -> None:
        """After ``invalidate`` the same point is a cache miss again.

        ``J(x) = (x - 1)^2 / (2 * 0.5^2)`` at ``x = 3`` is ``8``.
        """
        functional = ForwardMapFunctional(_Identity(), [1.0], 0.5)
        self.assertEqual(functional.value([3.0]), 8.0)
        functional.value([3.0])
        self.assertEqual(functional.counts.cache_hits, 1)
        functional.invalidate()
        functional.value([3.0])
        self.assertEqual(functional.counts.cache_misses, 2)

    def test_value_refuses_a_nonfinite_functional(self) -> None:
        """An infinite prediction gives a record that is not converged and no value."""
        functional = ForwardMapFunctional(_Identity(math.inf), [1.0], 0.5)
        with self.assertRaisesRegex(ValueError, "not finite"):
            functional.value([3.0])


if __name__ == "__main__":
    unittest.main()
