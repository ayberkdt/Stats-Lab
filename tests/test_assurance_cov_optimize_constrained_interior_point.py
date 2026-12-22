"""Guard branches of the dense primal-dual interior-point method.

Expected values come from hand derivations:

* ``min x**2 + y**2`` subject to ``x + y = 1`` has the solution ``(1/2, 1/2)``
  with ``lambda = -1``;
* a Hessian ``-1e30`` cannot be made positive definite by the largest shift
  ``1e20`` that the factorization tries, so the step must be refused;
* a linear system declared affine that is not (``x**2 - 1``) must give no
  certificate of infeasibility, and a feasible point must give none either;
* the rational helpers are checked on matrices whose null space and solution
  are known by inspection (``[[1, 0], [0, 0]]`` has the null space spanned by
  ``(0, 1)``).
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction
from unittest import mock

from uncertis.numerics.implicit.scaling import VariableScaling
from uncertis.numerics.linalg._rational import project_on_null_space, solve_exact
from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    minimize_interior_point,
)
from uncertis.numerics.optimize.constrained import interior_point as ip
from uncertis.numerics.optimize.constrained.nlp import (
    CountedProblem,
    NLPEvaluationError,
)


def line_problem(**overrides) -> NonlinearProblem:
    """Return ``min x**2 + y**2`` subject to ``x + y - 1 = 0``."""
    fields = {
        "dimension": 2,
        "objective": lambda x: x[0] ** 2 + x[1] ** 2,
        "gradient": lambda x: (2.0 * x[0], 2.0 * x[1]),
        "hessian": lambda _x: ((2.0, 0.0), (0.0, 2.0)),
        "equality": ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] + x[1] - 1.0,),
            jacobian=lambda _x: ((1.0, 1.0),),
            hessian=lambda _x, _w: ((0.0, 0.0), (0.0, 0.0)),
            linear=True,
        ),
    }
    fields.update(overrides)
    return NonlinearProblem(**fields)


def bounded_problem() -> NonlinearProblem:
    """Return ``min (x - 2)**2`` subject to ``x - 1 <= 0`` (solution ``x = 1``)."""
    return NonlinearProblem(
        1,
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: (2.0 * (x[0] - 2.0),),
        hessian=lambda _x: ((2.0,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 1.0,),
            jacobian=lambda _x: ((1.0,),),
            hessian=lambda _x, _w: ((0.0,),),
            linear=True,
        ),
    )


class InteriorPointArguments(unittest.TestCase):
    """Bad arguments are refused before any evaluation."""

    def test_iteration_limit_must_be_positive(self) -> None:
        """``max_iterations = 0`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            minimize_interior_point(line_problem(), (0.0, 0.0), max_iterations=0)

    def test_initial_barrier_parameter(self) -> None:
        """A zero ``mu0`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "mu0 must be positive"):
            minimize_interior_point(line_problem(), (0.0, 0.0), mu0=0.0)

    def test_slack_floor(self) -> None:
        """A negative slack floor is refused by name."""
        with self.assertRaisesRegex(ValueError, "slack_floor must be positive"):
            minimize_interior_point(line_problem(), (0.0, 0.0), slack_floor=-1.0)

    def test_initial_multiplier_lengths(self) -> None:
        """Two equality multipliers for one equality row are refused."""
        with self.assertRaisesRegex(ValueError, "initial multipliers must match"):
            minimize_interior_point(
                line_problem(), (0.0, 0.0), equality_multipliers0=(0.0, 0.0)
            )


class InteriorPointStart(unittest.TestCase):
    """The start is checked, and the derivative check can pass."""

    def test_derivative_check_that_passes_lets_the_run_continue(self) -> None:
        """With exact derivatives the checked run reaches ``(1/2, 1/2)``."""
        result = minimize_interior_point(
            line_problem(), (0.0, 0.0), check_derivatives=True
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 0.5, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.5, delta=1e-6)

    def test_derivative_check_outside_the_domain(self) -> None:
        """A gradient that raises at the start is a ``nonfinite`` start."""

        def gradient(_x):
            raise ValueError("outside the domain")

        result = minimize_interior_point(
            line_problem(gradient=gradient), (0.0, 0.0), check_derivatives=True
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertEqual(result.iterations, 0)

    def test_budget_exhausted_at_the_start(self) -> None:
        """One evaluation is not enough to evaluate the start."""
        result = minimize_interior_point(line_problem(max_evaluations=1), (0.0, 0.0))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "budget_exhausted")
        self.assertIn("budget exhausted at the start", result.message)

    def test_hessian_beyond_the_largest_shift_is_singular(self) -> None:
        """``f = -0.5e30 x**2`` needs a shift above ``1e30``; ``1e20`` is the limit."""
        problem = NonlinearProblem(
            1,
            lambda x: -0.5e30 * x[0] ** 2,
            lambda x: (-1e30 * x[0],),
            hessian=lambda _x: ((-1e30,),),
        )
        result = minimize_interior_point(problem, (1.0,))
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "singular")
        self.assertIn("no diagonal shift", result.message)

    def test_factor_step_raises_when_no_shift_helps(self) -> None:
        """The helper raises its breakdown error for the same Hessian."""
        with self.assertRaises(ip._Breakdown):
            ip._factor_step(((-1e30,),), (), 1, 0, 0.0)


class LinearCertificate(unittest.TestCase):
    """The checked Farkas certificate refuses what it cannot certify."""

    def test_declaration_that_is_not_affine(self) -> None:
        """A block declared linear with ``x**2 - 1`` fails the probe: no certificate."""
        block = ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0],),),
            linear=True,
        )
        problem = NonlinearProblem(1, lambda x: x[0], lambda _x: (1.0,), equality=block)
        self.assertIsNone(ip._linear_certificate(CountedProblem(problem), (0.0,)))

    def test_feasible_point_has_no_certificate(self) -> None:
        """At ``(1/2, 1/2)`` the violation is zero, so there is nothing to certify."""
        counted = CountedProblem(line_problem())
        self.assertIsNone(ip._linear_certificate(counted, (0.5, 0.5)))

    def test_infeasible_system_has_an_exact_certificate(self) -> None:
        """``x - 1 <= 0`` and ``-x + 2 <= 0`` give ``y = (1, 1)``: ``b'y = 1``."""
        block = ConstraintBlock(
            "inequality",
            2,
            lambda x: (x[0] - 1.0, 2.0 - x[0]),
            jacobian=lambda _x: ((1.0,), (-1.0,)),
            linear=True,
        )
        problem = NonlinearProblem(
            1, lambda x: x[0], lambda _x: (1.0,), inequality=block
        )
        certificate = ip._linear_certificate(CountedProblem(problem), (0.0,))
        self.assertIsNotNone(certificate)
        self.assertEqual(certificate.verification, "exact")
        self.assertEqual(certificate.inequality[0], certificate.inequality[1])
        self.assertGreater(certificate.gap, 0.0)


class RationalHelpers(unittest.TestCase):
    """The exact-arithmetic helpers on systems solved by inspection."""

    def test_projection_with_a_zero_column(self) -> None:
        """``{y : (1, 0) y = 0}`` is spanned by ``(0, 1)``."""
        rows = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(0)]]
        vector = [Fraction(5), Fraction(7)]
        self.assertEqual(project_on_null_space(rows, vector), [0, 7])

    def test_inconsistent_system_has_no_solution(self) -> None:
        """``[[1, 1], [1, 1]] z = (1, 2)`` contradicts itself; ``(1, 1)`` does not."""
        gram = [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(1)]]
        self.assertIsNone(solve_exact(gram, [Fraction(1), Fraction(2)]))
        self.assertEqual(solve_exact(gram, [Fraction(1), Fraction(1)]), [1, 0])

    def test_regular_system_is_solved_exactly(self) -> None:
        """``[[2, 0], [0, 4]] z = (1, 1)`` gives ``(1/2, 1/4)``."""
        gram = [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(4)]]
        solution = solve_exact(gram, [Fraction(1), Fraction(1)])
        self.assertEqual(solution, [Fraction(1, 2), Fraction(1, 4)])

    def test_guess_without_support_gives_no_vector(self) -> None:
        """A zero guess selects no row, so no Farkas vector exists."""
        result = ip._exact_farkas_vector(
            [(1.0,), (-1.0,)], [1.0, 2.0], [0.0, 0.0], 0, 1
        )
        self.assertIsNone(result)

    def test_guess_that_is_not_in_the_null_space_is_projected(self) -> None:
        """Rows ``1`` and ``-1``, offsets ``1`` and ``-2``: ``y = (3/2, 3/2)``.

        Null space of ``A' = (1, -1)`` is spanned by ``(1, 1)``; the guess
        ``(2, 1)`` projects to ``((2 + 1) / 2) (1, 1) = (3/2, 3/2)`` and
        ``b'y = 3/2 - 3 = -3/2`` is not positive, so no certificate.
        """
        result = ip._exact_farkas_vector(
            [(1.0,), (-1.0,)], [1.0, -2.0], [2.0, 1.0], 0, 1
        )
        self.assertIsNone(result)

    def test_float_vector_with_a_large_residual_is_refused(self) -> None:
        """Leave ``A'y = 1`` for the single row ``x <= -1``: no certificate."""
        result = ip._verify_certificate([], [], [(1.0,)], [1.0], [], [1.0], 1)
        self.assertIsNone(result)

    def test_negative_inequality_weight_is_refused(self) -> None:
        """A Farkas vector must be nonnegative on inequality rows."""
        result = ip._verify_certificate([], [], [(1.0,)], [1.0], [], [-1.0], 1)
        self.assertIsNone(result)

    def test_rows_that_cancel_give_an_exact_vector(self) -> None:
        """Rows ``0.1`` and ``-0.1`` with ``y = (1, 1)`` cancel exactly.

        The exact projection exists, so the verification is ``exact``.
        """
        certificate = ip._verify_certificate(
            [], [], [(0.1,), (-0.1,)], [1.0, 1.0], [], [1.0, 1.0], 1
        )
        self.assertIsNotNone(certificate)
        self.assertEqual(certificate.verification, "exact")
        self.assertTrue(math.isfinite(certificate.gap))


def maratos() -> NonlinearProblem:
    """Return ``min 2 (x**2 + y**2 - 1) - x`` on the unit circle.

    The solution is ``(1, 0)`` with ``lambda = -3/2``: ``(4x - 1, 4y) +
    lambda (2x, 2y) = 0`` gives ``3 + 2 lambda = 0``. Started on the circle
    the full Newton step is rejected by the merit function (Maratos effect),
    which is where the second-order correction is tried.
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


class RefusedSecondOrderCorrection(unittest.TestCase):
    """A correction that cannot be used leaves the plain iteration in charge."""

    def _check_converged_without_correction(self, result) -> None:
        """Check that the run reaches ``(1, 0)`` with ``lambda = -3/2``."""
        self.assertEqual(result.status, "converged")
        self.assertAlmostEqual(result.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(result.x[1], 0.0, delta=1e-6)
        self.assertAlmostEqual(result.equality_multipliers[0], -1.5, delta=1e-5)
        self.assertGreaterEqual(result.second_order.attempted, 1)
        self.assertEqual(result.second_order.accepted, 0)

    def test_correction_not_available(self) -> None:
        """No corrected point: the first trial is simply halved."""
        with mock.patch.object(ip, "_corrected_step", return_value=None):
            result = minimize_interior_point(
                maratos(),
                MARATOS_START,
                equality_multipliers0=(-1.5,),
                second_order_correction=True,
            )
        self._check_converged_without_correction(result)

    def test_corrected_point_fails_the_merit_test(self) -> None:
        """A corrected point whose objective is ``1e6`` higher is refused."""
        original = ip._corrected_step

        def inflated(*args):
            corrected = original(*args)
            if corrected is None:
                return None
            values = corrected[-1]
            return (*corrected[:-1], (values[0] + 1e6, *values[1:]))

        with mock.patch.object(ip, "_corrected_step", inflated):
            result = minimize_interior_point(
                maratos(),
                MARATOS_START,
                equality_multipliers0=(-1.5,),
                second_order_correction=True,
            )
        self._check_converged_without_correction(result)

    def test_corrected_point_cannot_be_evaluated_completely(self) -> None:
        """A corrected point that passes the merit test but fails its derivatives."""
        original = ip._corrected_step
        evaluate_all = ip._evaluate_all
        corrected_points: list[tuple[float, ...]] = []

        def recording(*args):
            corrected = original(*args)
            if corrected is not None:
                corrected_points.append(tuple(corrected[0]))
            return corrected

        def refusing(counted, point, *rest):
            if tuple(point) in corrected_points:
                raise NLPEvaluationError("derivatives not defined here")
            return evaluate_all(counted, point, *rest)

        with (
            mock.patch.object(ip, "_corrected_step", recording),
            mock.patch.object(ip, "_evaluate_all", refusing),
        ):
            result = minimize_interior_point(
                maratos(),
                MARATOS_START,
                equality_multipliers0=(-1.5,),
                second_order_correction=True,
            )
        self.assertTrue(corrected_points)
        self._check_converged_without_correction(result)


class ScaledRunWithoutUsableStart(unittest.TestCase):
    """A scaled run that stops at the start maps back what it has."""

    def test_bounds_without_slack_rows(self) -> None:
        """The start is outside the domain: no slacks exist to map back."""

        def objective(_x):
            raise ValueError("outside the domain")

        problem = NonlinearProblem(
            1,
            objective,
            lambda _x: (1.0,),
            hessian=lambda _x: ((1.0,),),
            lower=(0.0,),
            upper=(5.0,),
        )
        result = minimize_interior_point(
            problem, (1.0,), variable_scaling=VariableScaling((2.0,))
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "nonfinite")
        self.assertEqual(result.x, (1.0,))
        self.assertEqual(result.slacks, ())


class ViolationSearchBudget(unittest.TestCase):
    """The search for a stationary point of the violation gives up quietly."""

    def test_slowly_decreasing_violation_gives_no_point(self) -> None:
        """``c(x) = exp(-1e-8 x)`` decreases forever and has no stationary point.

        Its infimum ``0`` is never reached and the gradient ``1e-8 c`` stays
        above ``1e-6 c`` times the start Jacobian norm ``1e-8``; the
        Levenberg-Marquardt steps of size ``1e4`` cannot get ``c`` to ``0``
        in 200 steps, so no point is returned.
        """
        block = ConstraintBlock(
            "equality",
            1,
            lambda x: (math.exp(-1e-8 * x[0]),),
            jacobian=lambda x: ((-1e-8 * math.exp(-1e-8 * x[0]),),),
        )
        problem = NonlinearProblem(1, lambda _x: 0.0, lambda _x: (0.0,), equality=block)
        result = ip._violation_stationary_point(
            CountedProblem(problem), (0.0,), (1.0,), (), 1e-8
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
