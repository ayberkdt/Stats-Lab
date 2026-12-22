"""Tests of the variable scaling and the second-order correction (ADR-0461).

``minimize_interior_point(variable_scaling=...)`` runs the iteration in
``z = S^-1 x`` and maps the point, the multipliers, the slacks and the residuals
back; ``minimize_interior_point(second_order_correction=True)`` follows a
rejected first trial point by one corrected step. Rows MR-06-04 and MR-06-03.

Every expected value comes from an independent route written in this file: the
exact solution of a box-constrained quadratic and of an ellipsoid problem, the
closed form of the Maratos step (derived in the ADR and checked here by
evaluating the problem at the recorded trial points), the equations of the
unreduced Newton system with the residual of the corrected step, and exact
``Fraction`` arithmetic for a Farkas vector. Nothing is taken from the module
under test except where a test says that it checks the module's record against
the independent one.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from fractions import Fraction

from uncertis.numerics.implicit.scaling import VariableScaling
from uncertis.numerics.linalg.kkt import (
    assemble_kkt_matrix,
    symmetric_indefinite_factorization,
)
from uncertis.numerics.optimize import (
    ConstraintBlock,
    NLPEvaluationError,
    NonlinearProblem,
    minimize_interior_point,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.filter_line_search import FilterNLPResult
from uncertis.numerics.optimize.constrained.interior_point import (
    InteriorPointResult,
    SecondOrderStatistics,
    VariableScalingReport,
    _corrected_step,
)
from uncertis.numerics.optimize.constrained.nlp import CountedProblem, NLPResult

F = Fraction


def _zero_hessian(n: int):  # type: ignore[no-untyped-def]
    """Return the weighted Hessian callback of an affine constraint block."""
    return lambda x, w: tuple((0.0,) * n for _ in range(n))


def maratos(log: list[tuple[float, float]] | None = None) -> NonlinearProblem:
    """Return ``min 2 (x^2 + y^2 - 1) - x`` subject to ``x^2 + y^2 = 1``.

    The solution is ``(1, 0)`` with ``lambda = -3/2``: ``(3, 0) + lambda (2, 0)
    = 0``. At ``lambda = -3/2`` the Lagrangian Hessian is ``(4 + 2 lambda) I =
    I``. ``log`` collects every point at which the objective is evaluated.
    """

    def objective(x):  # type: ignore[no-untyped-def]
        if log is not None:
            log.append((x[0], x[1]))
        return 2.0 * (x[0] ** 2 + x[1] ** 2 - 1.0) - x[0]

    return NonlinearProblem(
        2,
        objective,
        lambda x: (4.0 * x[0] - 1.0, 4.0 * x[1]),
        hessian=lambda x: ((4.0, 0.0), (0.0, 4.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


def box_problem(a: float, b: float, *, variable_scale: bool) -> NonlinearProblem:
    """Return ``min (1/2) ((x1 - 3a/2)/a)^2 + (1/2) ((x2 + b/2)/b)^2`` on a box.

    The box is ``0 <= x1 <= a`` and ``0 <= x2 <= b``. The unconstrained minimum
    ``(3a/2, -b/2)`` lies outside, so the solution is the corner ``(a, 0)``;
    there ``d f / d x1 = -1/(2a)`` gives ``nu_up[0] = 1/(2a)`` and
    ``d f / d x2 = 1/(2b)`` gives ``nu_lo[1] = 1/(2b)``.
    """
    return NonlinearProblem(
        2,
        lambda x: 0.5 * ((x[0] - 1.5 * a) / a) ** 2 + 0.5 * ((x[1] + 0.5 * b) / b) ** 2,
        lambda x: ((x[0] - 1.5 * a) / a**2, (x[1] + 0.5 * b) / b**2),
        hessian=lambda x: ((1.0 / a**2, 0.0), (0.0, 1.0 / b**2)),
        lower=(0.0, 0.0),
        upper=(a, b),
        variable_scale=(a, b) if variable_scale else None,
    )


def ellipsoid(a: float, b: float, *, products: bool = False) -> NonlinearProblem:
    """Return ``min -(x1/a + x2/b)`` on ``(x1/a)^2 + (x2/b)^2 <= 1``.

    The solution is ``(a, b) / sqrt(2)`` with ``nu = 1/sqrt(2)`` (stationarity
    ``-1/a + nu 2 x1 / a^2 = 0``). With ``products=True`` the block gives
    ``jvp`` and ``vjp`` only.
    """

    def jac(x):  # type: ignore[no-untyped-def]
        return ((2.0 * x[0] / a**2, 2.0 * x[1] / b**2),)

    def jvp(x, v):  # type: ignore[no-untyped-def]
        return (2.0 * x[0] / a**2 * v[0] + 2.0 * x[1] / b**2 * v[1],)

    def vjp(x, w):  # type: ignore[no-untyped-def]
        return (2.0 * x[0] / a**2 * w[0], 2.0 * x[1] / b**2 * w[0])

    block = ConstraintBlock(
        "inequality",
        1,
        lambda x: ((x[0] / a) ** 2 + (x[1] / b) ** 2 - 1.0,),
        jacobian=None if products else jac,
        jvp=jvp if products else None,
        vjp=vjp if products else None,
        hessian=lambda x, w: ((2.0 * w[0] / a**2, 0.0), (0.0, 2.0 * w[0] / b**2)),
    )
    return NonlinearProblem(
        2,
        lambda x: -(x[0] / a + x[1] / b),
        lambda x: (-1.0 / a, -1.0 / b),
        hessian=lambda x: ((0.0, 0.0), (0.0, 0.0)),
        inequality=block,
    )


def affine_target(a: float, b: float) -> NonlinearProblem:
    """Return ``min (x1/a)^2 + (x2/b)^2`` subject to ``x1/a + x2/b = 1``.

    The solution is ``(a/2, b/2)`` with ``lambda = -1`` (stationarity
    ``2 x1 / a^2 + lambda / a = 0`` at ``x1 = a/2``).
    """
    return NonlinearProblem(
        2,
        lambda x: (x[0] / a) ** 2 + (x[1] / b) ** 2,
        lambda x: (2.0 * x[0] / a**2, 2.0 * x[1] / b**2),
        hessian=lambda x: ((2.0 / a**2, 0.0), (0.0, 2.0 / b**2)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] / a + x[1] / b - 1.0,),
            jacobian=lambda x: ((1.0 / a, 1.0 / b),),
            hessian=_zero_hessian(2),
            linear=True,
        ),
    )


class BoxScalingTests(unittest.TestCase):
    """Row MR-06-04: a badly scaled box problem with an exact solution."""

    A, B = 1e6, 1e-6

    def run_case(self, scaled: bool) -> NLPResult:
        """Solve the box problem without a problem scale, optionally scaled."""
        problem = box_problem(self.A, self.B, variable_scale=False)
        scaling = VariableScaling((self.A, self.B)) if scaled else None
        return minimize_interior_point(
            problem, (0.3 * self.A, 0.2 * self.B), variable_scaling=scaling
        )

    def test_scaled_run_agrees_with_the_exact_solution_and_needs_fewer_steps(
        self,
    ) -> None:
        """Both converge; the scaled run takes a handful of steps, the default many."""
        plain, scaled = self.run_case(False), self.run_case(True)
        # The badly scaled run may be only sqrt(tolerance)-accurate: it says so.
        for r, accuracy in ((plain, 1e-6), (scaled, 1e-7)):
            self.assertEqual(r.status, "converged")
            self.assertLess(abs(r.x[0] - self.A) / self.A, accuracy)
            self.assertLess(abs(r.x[1]) / self.B, accuracy)
        self.assertLessEqual(scaled.accepted_steps, 10)
        self.assertGreaterEqual(plain.accepted_steps, 20)
        self.assertGreaterEqual(plain.rejected_steps, 20)
        self.assertEqual(scaled.rejected_steps, 0)

    def test_multipliers_are_mapped_back_to_the_physical_bounds(self) -> None:
        """nu_up[0] = 1/(2a) and nu_lo[1] = 1/(2b): the bound rows were rescaled."""
        r = self.run_case(True)
        self.assertLess(abs(r.upper_multipliers[0] * 2.0 * self.A - 1.0), 1e-4)
        self.assertLess(abs(r.lower_multipliers[1] * 2.0 * self.B - 1.0), 1e-4)
        # The inactive bounds carry only the barrier remainder mu / slack.
        self.assertLessEqual(r.kkt.complementarity, 1e-8)

    def test_slacks_are_physical(self) -> None:
        """The bound slacks are in the units of x: tiny against the box size."""
        r = self.run_case(True)
        self.assertEqual(len(r.slacks), 4)
        # Rows: x1 - a, x2 - b (upper), 0 - x1, 0 - x2 (lower); g + s = 0.
        for slack, size in zip(r.slacks, (self.A, self.B, self.A, self.B), strict=True):
            self.assertGreater(slack, 0.0)
            self.assertLess(slack / size, 2.0)
        self.assertLess(r.slacks[0] / self.A, 1e-6)
        self.assertLess(r.slacks[3] / self.B, 1e-6)
        # The inactive bounds: x2 is at 0 so the upper slack is b, x1 is at a so
        # the lower slack is a (the corner (a, 0) is the exact solution).
        self.assertLess(abs(r.slacks[1] - self.B) / self.B, 1e-6)
        self.assertLess(abs(r.slacks[2] - self.A) / self.A, 1e-6)
        # Every slack is the distance to its bound in the units of x.
        for slack, gap, size in zip(
            r.slacks,
            (self.A - r.x[0], self.B - r.x[1], r.x[0], r.x[1]),
            (self.A, self.B, self.A, self.B),
            strict=True,
        ):
            self.assertAlmostEqual(slack, gap, delta=1e-9 * size)

    def test_residual_record_is_the_original_problems(self) -> None:
        """result.kkt is reproduced by nlp_kkt_residual with the returned data."""
        r = self.run_case(True)
        problem = replace(
            box_problem(self.A, self.B, variable_scale=False),
            variable_scale=(self.A, self.B),
        )
        again = nlp_kkt_residual(
            problem,
            r.x,
            r.equality_multipliers,
            r.inequality_multipliers,
            r.lower_multipliers,
            r.upper_multipliers,
            r.equality_scales,
            r.inequality_scales,
        )
        self.assertEqual(repr(again), repr(r.kkt))
        # Unscaled stationarity written out: df/dx_j + nu_up_j - nu_lo_j.
        a, b = self.A, self.B
        grad = ((r.x[0] - 1.5 * a) / a**2, (r.x[1] + 0.5 * b) / b**2)
        by_hand = max(
            abs(g + u - lo)
            for g, u, lo in zip(
                grad, r.upper_multipliers, r.lower_multipliers, strict=True
            )
        )
        # Terms of size 1/(2b) = 5e5 leave rounding of about 1e-10.
        self.assertAlmostEqual(r.kkt.stationarity, by_hand, delta=1e-9)
        self.assertLessEqual(r.kkt.max_scaled, 1e-8)

    def test_report_holds_the_scaled_and_the_physical_residual(self) -> None:
        """The report keeps z = S^-1 x, the scaled residual and the original one."""
        r = self.run_case(True)
        self.assertIsInstance(r, InteriorPointResult)
        report = r.variable_scaling
        self.assertIsInstance(report, VariableScalingReport)
        assert report is not None
        self.assertEqual(report.scales, (self.A, self.B))
        self.assertEqual(report.z, (r.x[0] / self.A, r.x[1] / self.B))
        self.assertIs(report.physical_kkt, r.kkt)
        assert report.scaled_kkt is not None
        self.assertLessEqual(report.scaled_kkt.max_scaled, 1e-8)
        # The scaled residual is in the units of z: its unscaled stationarity is
        # S times the physical one (grad_z = S grad_x), componentwise.
        a, b = self.A, self.B
        grad = ((r.x[0] - 1.5 * a) / a**2, (r.x[1] + 0.5 * b) / b**2)
        expected = max(
            scale * abs(g + u - lo)
            for scale, g, u, lo in zip(
                report.scales,
                grad,
                r.upper_multipliers,
                r.lower_multipliers,
                strict=True,
            )
        )
        self.assertAlmostEqual(report.scaled_kkt.stationarity, expected, delta=1e-9)
        self.assertEqual(report.scaled_iterations, r.accepted_steps)
        self.assertIsNone(r.second_order)

    def test_unknown_original_residual_is_not_a_converged_result(self) -> None:
        """A callback that fails only on the final original-space evaluation.

        The gradient callback counts its calls. A first run records the total;
        its last call is the evaluation that maps the residual back to the
        original problem. A second run raises on that call only.
        The scaled residual is within tolerance, but the original one is
        unknown, so the status is ``"stagnation"``, not ``"converged"``, and
        the message says why.
        """
        calls = [0]
        limit: list[float] = [math.inf]
        base = box_problem(self.A, self.B, variable_scale=False)

        def gradient(x):  # type: ignore[no-untyped-def]
            calls[0] += 1
            if calls[0] > limit[0]:
                raise NLPEvaluationError("gradient unavailable")
            return base.gradient(x)

        problem = replace(base, gradient=gradient)
        scaling = VariableScaling((self.A, self.B))
        start = (0.3 * self.A, 0.2 * self.B)
        reference = minimize_interior_point(problem, start, variable_scaling=scaling)
        self.assertEqual(reference.status, "converged")
        total = calls[0]  # the last call is the one at the original point
        limit[0] = total - 1
        calls[0] = 0
        failing = minimize_interior_point(problem, start, variable_scaling=scaling)
        self.assertEqual(calls[0], total)
        self.assertEqual(failing.status, "stagnation")
        self.assertFalse(failing.converged)
        self.assertIn("original residual", failing.message)
        self.assertIn("gradient unavailable", failing.message)
        self.assertEqual(failing.x, reference.x)

    def test_problem_variable_scale_is_the_alternative_without_the_option(self) -> None:
        """Measured, not claimed in general: variable_scale = S needs few steps too.

        The method is affine invariant up to its absolute thresholds, so the gain
        of the option is the scale it carries, not a different Newton step.
        """
        plain = minimize_interior_point(
            box_problem(self.A, self.B, variable_scale=True),
            (0.3 * self.A, 0.2 * self.B),
        )
        scaled = self.run_case(True)
        self.assertEqual(plain.status, "converged")
        self.assertLessEqual(plain.accepted_steps, 10)
        self.assertLessEqual(scaled.accepted_steps, 10)


class ConstraintScalingTests(unittest.TestCase):
    """Constraint blocks in the scaled variables: multipliers do not change."""

    def check_ellipsoid(self, problem: NonlinearProblem, a: float, b: float) -> None:
        """Solve with and without the option and compare with the closed form."""
        start = (0.3 * a, 0.2 * b)
        plain = minimize_interior_point(problem, start)
        scaled = minimize_interior_point(
            problem, start, variable_scaling=VariableScaling((a, b))
        )
        for r in (plain, scaled):
            self.assertEqual(r.status, "converged")
            self.assertLess(abs(r.x[0] - a / math.sqrt(2.0)) / a, 1e-7)
            self.assertLess(abs(r.x[1] - b / math.sqrt(2.0)) / b, 1e-7)
            self.assertLess(
                abs(r.inequality_multipliers[0] - 1.0 / math.sqrt(2.0)), 1e-6
            )
        self.assertLess(
            abs(scaled.inequality_multipliers[0] - plain.inequality_multipliers[0]),
            1e-6,
        )

    def test_dense_jacobian_block(self) -> None:
        """A row of the inequality block: nu = 1/sqrt(2) in both variables."""
        self.check_ellipsoid(ellipsoid(1e3, 1e-3), 1e3, 1e-3)

    def test_product_block_gives_the_same_solution(self) -> None:
        """A block given by jvp and vjp is scaled by J (S v) and S J' w."""
        self.check_ellipsoid(ellipsoid(1e3, 1e-3, products=True), 1e3, 1e-3)

    def test_equality_block_and_residual_agree_with_the_scaled_run(self) -> None:
        """The equality multiplier is -1 at (a/2, b/2); the two residual records agree.

        There is no bound row, so the multiplier scale of the two residuals is
        the same and the scaled residual of the iteration equals the residual of
        the original problem with variable_scale = S.
        """
        a, b = 1e4, 1e-4
        r = minimize_interior_point(
            affine_target(a, b),
            (0.2 * a, 0.9 * b),
            variable_scaling=VariableScaling((a, b)),
        )
        self.assertEqual(r.status, "converged")
        self.assertLess(abs(r.x[0] - a / 2.0) / a, 1e-7)
        self.assertLess(abs(r.x[1] - b / 2.0) / b, 1e-7)
        self.assertLess(abs(r.equality_multipliers[0] + 1.0), 1e-6)
        assert r.variable_scaling is not None
        assert r.variable_scaling.scaled_kkt is not None
        scaled = r.variable_scaling.scaled_kkt
        assert r.kkt is not None
        self.assertAlmostEqual(
            scaled.scaled_stationarity, r.kkt.scaled_stationarity, delta=1e-12
        )
        self.assertAlmostEqual(
            scaled.scaled_equality, r.kkt.scaled_equality, delta=1e-12
        )
        # Unscaled: stationarity in z is S times the one in x, componentwise;
        # the physical one is written out by hand (df/dx_j + lambda dc/dx_j).
        grad = (2.0 * r.x[0] / a**2, 2.0 * r.x[1] / b**2)
        jac = (1.0 / a, 1.0 / b)
        by_hand = max(
            scale * abs(g + r.equality_multipliers[0] * j)
            for scale, g, j in zip((a, b), grad, jac, strict=True)
        )
        self.assertAlmostEqual(scaled.stationarity, by_hand, delta=1e-9)
        self.assertLessEqual(scaled.stationarity, 1e-6)

    def test_unit_scales_reproduce_the_default_run(self) -> None:
        """S = I changes nothing: same iterates, same history (a pin of the map)."""
        problem = ellipsoid(1.0, 2.0)
        plain = minimize_interior_point(problem, (0.3, 0.4))
        unit = minimize_interior_point(
            problem, (0.3, 0.4), variable_scaling=VariableScaling((1.0, 1.0))
        )
        self.assertEqual(unit.x, plain.x)
        self.assertEqual(repr(unit.history), repr(plain.history))
        self.assertEqual(unit.inequality_multipliers, plain.inequality_multipliers)
        self.assertEqual(unit.status, plain.status)

    def test_power_of_two_scales_keep_the_existing_fixtures(self) -> None:
        """A start on the ellipsoid scaled by (1/2, 4) reaches the same optimum."""
        a, b = 2.0, 3.0
        problem = ellipsoid(a, b)
        plain = minimize_interior_point(problem, (0.5, 0.5))
        scaled = minimize_interior_point(
            problem, (0.5, 0.5), variable_scaling=VariableScaling((0.5, 4.0))
        )
        self.assertEqual(scaled.status, "converged")
        for u, v in zip(plain.x, scaled.x, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-7)

    def test_farkas_vector_is_checked_on_the_original_rows(self) -> None:
        """-0.1 x + 0.1 <= 0 and 0.3 x <= 0 stay certified under scaling.

        The scaled rows are ``J S`` in floats, so the vector found there proves
        nothing about the original rows; the module checks one on them. Here
        y = (0.3, 0.1) annihilates the stored floats: F(-0.1) F(0.3) + F(0.3)
        F(0.1) = 0.
        """
        row = NonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (2.0 * x[0],),
            hessian=lambda x: ((2.0,),),
            inequality=ConstraintBlock(
                "inequality",
                2,
                lambda x: (-0.1 * x[0] + 0.1, 0.3 * x[0]),
                jacobian=lambda x: ((-0.1,), (0.3,)),
                hessian=_zero_hessian(1),
                linear=True,
            ),
        )
        r = minimize_interior_point(
            row, (0.5,), variable_scaling=VariableScaling((3.0,))
        )
        self.assertEqual(r.status, "infeasible_certified")
        self.assertFalse(r.converged)
        self.assertIn("exact rational", r.message)
        self.assertNotIn("evidence only", r.message)
        cert = r.certificate
        assert cert is not None
        self.assertEqual(cert.verification, "exact")
        y = list(cert.exact_inequality)
        a = [F(-0.1), F(0.3)]
        b = [F(0.1), F(0)]
        self.assertTrue(all(v >= 0 for v in y))
        self.assertEqual(sum(ai * yi for ai, yi in zip(a, y, strict=True)), 0)
        self.assertGreater(sum(bi * yi for bi, yi in zip(b, y, strict=True)), 0)

    def test_arguments_are_checked(self) -> None:
        """Wrong type, wrong dimension and the filter route are refused."""
        problem = ellipsoid(1.0, 1.0)
        with self.assertRaises(TypeError):
            minimize_interior_point(problem, (0.1, 0.1), variable_scaling=(1.0, 1.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_interior_point(
                problem, (0.1, 0.1), variable_scaling=VariableScaling((1.0,))
            )
        with self.assertRaises(ValueError):
            minimize_interior_point(
                problem,
                (0.1, 0.1),
                variable_scaling=VariableScaling((1.0, 1.0)),
                globalization="filter",
            )
        with self.assertRaises(ValueError):
            minimize_interior_point(
                problem,
                (0.1, 0.1),
                second_order_correction=True,
                globalization="filter",
            )
        with self.assertRaises(TypeError):
            minimize_interior_point(
                problem,
                (0.1, 0.1),
                second_order_correction=1,  # type: ignore[arg-type]
            )

    def test_unusable_start_is_reported_in_the_original_variables(self) -> None:
        """A start outside the domain gives the status of the scaled run."""
        problem = NonlinearProblem(
            1,
            lambda x: -math.log(x[0]),
            lambda x: (-1.0 / x[0],),
            hessian=lambda x: ((1.0 / x[0] ** 2,),),
        )
        r = minimize_interior_point(
            problem, (-1.0,), variable_scaling=VariableScaling((10.0,))
        )
        self.assertEqual(r.status, "nonfinite")
        self.assertEqual(r.x, (-1.0,))
        self.assertFalse(r.converged)


class MaratosTests(unittest.TestCase):
    """Row MR-06-03: the Maratos effect and the second-order correction.

    From ``x = (cos t, sin t)`` with the exact multiplier ``-3/2`` the step of
    the Newton system is ``p = (sin^2 t, -sin t cos t)`` (derived in the ADR:
    ``p`` is tangent, ``grad f . tau = sin t``). Then ``|x + p|^2 = 1 + sin^2 t``,
    so ``c(x + p) = sin^2 t`` and ``f(x + p) - f(x) = sin^2 t``: the l1 merit
    ``f + rho |c|`` rises by ``(1 + rho) sin^2 t`` for every ``rho >= 0``.
    """

    ANGLES = (0.1, 0.3, 0.8)

    def run_angle(self, t: float, soc: bool):  # type: ignore[no-untyped-def]
        """Return (result, evaluated points) from the unit-circle point at t."""
        log: list[tuple[float, float]] = []
        r = minimize_interior_point(
            maratos(log),
            (math.cos(t), math.sin(t)),
            equality_multipliers0=(-1.5,),
            second_order_correction=soc,
        )
        return r, log

    def test_the_full_step_raises_the_merit_function(self) -> None:
        """The first trial point is x + p and f, c rise as derived."""
        t = 0.3
        r, log = self.run_angle(t, False)
        x0, trial = log[0], log[1]
        s2 = math.sin(t) ** 2
        self.assertAlmostEqual(trial[0], math.cos(t) + s2, delta=1e-12)
        self.assertAlmostEqual(
            trial[1], math.sin(t) - math.sin(t) * math.cos(t), delta=1e-12
        )
        f = lambda p: 2.0 * (p[0] ** 2 + p[1] ** 2 - 1.0) - p[0]  # noqa: E731
        c = lambda p: p[0] ** 2 + p[1] ** 2 - 1.0  # noqa: E731
        self.assertAlmostEqual(f(trial) - f(x0), s2, delta=1e-12)
        self.assertAlmostEqual(c(trial) - c(x0), s2, delta=1e-12)
        for rho in (0.0, 1.0, 10.0, 1e3):
            self.assertGreater(f(trial) + rho * abs(c(trial)), f(x0) + rho * abs(c(x0)))
        # The module's own record: the first iteration did not take the full step.
        first = r.history[0]
        self.assertLess(first.primal_step, 1.0)
        self.assertGreaterEqual(first.trials, 2)

    def test_the_corrected_step_has_the_derived_closed_form(self) -> None:
        """The second trial point is x + p - (sin^2 t / 2) x and it is accepted."""
        t = 0.3
        r, log = self.run_angle(t, True)
        x0, full, corrected = log[0], log[1], log[2]
        s2 = math.sin(t) ** 2
        self.assertAlmostEqual(full[0], math.cos(t) + s2, delta=1e-12)
        # c_soc = c(x) + c(x + p) = sin^2 t; 2 x . d = -c_soc and d is p plus a
        # normal part: d = p - (sin^2 t / 2) x (|x| = 1, so Jc = 2 x').
        want = (
            x0[0] + s2 - 0.5 * s2 * x0[0],
            x0[1] - math.sin(t) * math.cos(t) - 0.5 * s2 * x0[1],
        )
        self.assertAlmostEqual(corrected[0], want[0], delta=1e-10)
        self.assertAlmostEqual(corrected[1], want[1], delta=1e-10)
        c = lambda p: p[0] ** 2 + p[1] ** 2 - 1.0  # noqa: E731
        self.assertLess(abs(c(corrected)), abs(c(full)) / 10.0)
        first = r.history[0]
        self.assertEqual(first.primal_step, 1.0)
        self.assertEqual(first.trials, 2)
        # The full step x + p (the second evaluated point) was evaluated and
        # refused by the merit test; the corrected point replaced it.
        self.assertEqual(r.rejected_steps, 1)
        self.assertEqual(r.second_order, SecondOrderStatistics(1, 1))

    def test_accepted_step_count_changes_as_the_correction_predicts(self) -> None:
        """Without it: damped early steps and rejections; with it: unit steps."""
        for t in self.ANGLES:
            plain, _ = self.run_angle(t, False)
            fixed, _ = self.run_angle(t, True)
            for r in (plain, fixed):
                self.assertEqual(r.status, "converged")
                self.assertLess(abs(r.x[0] - 1.0), 1e-7)
                self.assertLess(abs(r.x[1]), 1e-7)
                self.assertLess(abs(r.equality_multipliers[0] + 1.5), 1e-6)
            self.assertGreaterEqual(plain.rejected_steps, 3, t)
            self.assertLess(fixed.accepted_steps, plain.accepted_steps, t)
            self.assertLessEqual(plain.history[0].primal_step, 0.5)
            self.assertTrue(
                all(h.primal_step == 1.0 for h in fixed.history if h.accepted), t
            )
            assert fixed.second_order is not None
            self.assertEqual(fixed.second_order.attempted, 1)
            self.assertEqual(fixed.second_order.accepted, 1)
            # One rejected trial per corrected step: the first trial, which
            # the corrected point replaced; no other trial was refused.
            self.assertEqual(fixed.rejected_steps, fixed.second_order.accepted, t)

    def test_inequality_form_of_the_problem_in_slack_form(self) -> None:
        """``1 - x^2 - y^2 <= 0`` has the same solution with ``nu = 3/2``.

        ``(3, 0) + nu (-2, 0) = 0``. The correction acts on the slack rows here
        (``g + s``), and the counts drop as in the equality form.
        """
        inequality = NonlinearProblem(
            2,
            lambda x: 2.0 * (x[0] ** 2 + x[1] ** 2 - 1.0) - x[0],
            lambda x: (4.0 * x[0] - 1.0, 4.0 * x[1]),
            hessian=lambda x: ((4.0, 0.0), (0.0, 4.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (1.0 - x[0] ** 2 - x[1] ** 2,),
                jacobian=lambda x: ((-2.0 * x[0], -2.0 * x[1]),),
                hessian=lambda x, w: ((-2.0 * w[0], 0.0), (0.0, -2.0 * w[0])),
            ),
        )
        for t in (0.3, 0.8):
            start = (math.cos(t), math.sin(t))
            plain = minimize_interior_point(inequality, start)
            fixed = minimize_interior_point(
                inequality, start, second_order_correction=True
            )
            for r in (plain, fixed):
                self.assertEqual(r.status, "converged", t)
                self.assertLess(abs(r.x[0] - 1.0), 1e-7)
                self.assertLess(abs(r.x[1]), 1e-7)
                self.assertLess(abs(r.inequality_multipliers[0] - 1.5), 1e-6)
            self.assertGreaterEqual(plain.rejected_steps, 3, t)
            self.assertLess(fixed.accepted_steps, plain.accepted_steps, t)
            assert fixed.second_order is not None
            self.assertGreaterEqual(fixed.second_order.accepted, 1)
            self.assertEqual(fixed.rejected_steps, fixed.second_order.accepted, t)

    def test_default_path_is_untouched_when_no_trial_is_rejected(self) -> None:
        """No rejected first trial: the option adds a record and nothing else."""
        problem = ellipsoid(1.0, 2.0)
        plain = minimize_interior_point(problem, (0.3, 0.4))
        fixed = minimize_interior_point(
            problem, (0.3, 0.4), second_order_correction=True
        )
        self.assertNotIsInstance(plain, InteriorPointResult)
        self.assertNotIsInstance(plain, FilterNLPResult)
        self.assertIsInstance(fixed, InteriorPointResult)
        self.assertEqual(plain.x, fixed.x)
        self.assertEqual(repr(plain.history), repr(fixed.history))
        self.assertEqual(fixed.second_order, SecondOrderStatistics(0, 0))

    def test_scaling_and_correction_combine(self) -> None:
        """Maratos in scaled variables: both records are present, same answer."""
        t = 0.3
        r = minimize_interior_point(
            maratos(),
            (math.cos(t), math.sin(t)),
            equality_multipliers0=(-1.5,),
            second_order_correction=True,
            variable_scaling=VariableScaling((1.0, 1.0)),
        )
        self.assertEqual(r.status, "converged")
        assert isinstance(r, InteriorPointResult)
        self.assertIsNotNone(r.variable_scaling)
        self.assertIsNotNone(r.second_order)
        self.assertLess(abs(r.x[0] - 1.0), 1e-7)


class CorrectedStepEquationTests(unittest.TestCase):
    """The corrected step solves the unreduced Newton system with ``r_soc``."""

    @staticmethod
    def counted() -> CountedProblem:
        """Return a problem with one equality row and one inequality row."""
        return CountedProblem(
            NonlinearProblem(
                2,
                lambda x: x[0] ** 2 + 2.0 * x[1] ** 2,
                lambda x: (2.0 * x[0], 4.0 * x[1]),
                equality=ConstraintBlock(
                    "equality",
                    1,
                    lambda x: (x[0] + x[1] - 0.5,),
                    jacobian=lambda x: ((1.0, 1.0),),
                ),
                inequality=ConstraintBlock(
                    "inequality",
                    1,
                    lambda x: (x[0] - 2.0 * x[1] - 1.0,),
                    jacobian=lambda x: ((1.0, -2.0),),
                ),
            )
        )

    def test_unreduced_equations_hold_with_the_corrected_residual(self) -> None:
        """Both a full step and a step cut by the fraction to the boundary.

        The second case has a weak dual (small nu), so the slack follows the
        residual and the corrected step would drive it through zero: ``alpha_p < 1``
        and the returned point is ``x + alpha_p dx``.
        """
        full = self.check_unreduced((0.6,), (0.8,), (-0.5,), (0.31,), (-0.4,), (0.55,))
        cut = self.check_unreduced((0.3,), (0.01,), (-0.5,), (0.31,), (2.0,), (0.3,))
        self.assertEqual(full, 1.0)
        self.assertLess(cut, 1.0)

    def check_unreduced(
        self,
        s: tuple[float, ...],
        nu: tuple[float, ...],
        g_hat: tuple[float, ...],
        c_trial: tuple[float, ...],
        g_trial: tuple[float, ...],
        s_trial: tuple[float, ...],
    ) -> float:
        """Check the four unreduced equations written out here; return alpha_p.

        ``W dx + Jc' dlam + Jg' dnu = -r_d``, ``Jc dx = -c_soc``,
        ``Jg dx + ds = -g_soc`` and ``nu ds + s dnu = -(s nu - mu)``, with ``ds``
        taken from the corrected slack ``s2``.
        """
        w = ((3.0, 0.5), (0.5, 2.0))
        jc = ((1.0, 1.0),)
        jg = ((1.0, -2.0),)
        mu = 0.1
        lam = (0.3,)
        grad = (0.7, -0.2)
        c_hat = (0.2,)
        r_g = tuple(a + b for a, b in zip(g_hat, s, strict=True))
        rd = tuple(grad[i] + jc[0][i] * lam[0] + jg[0][i] * nu[0] for i in range(2))
        sigma = (nu[0] / s[0],)
        h_tilde = tuple(
            tuple(w[i][j] + sigma[0] * jg[0][i] * jg[0][j] for j in range(2))
            for i in range(2)
        )
        weights = ((nu[0] * g_hat[0] + mu) / s[0],)
        rhs = (
            -rd[0] - jg[0][0] * weights[0],
            -rd[1] - jg[0][1] * weights[0],
            -c_hat[0],
        )
        matrix = assemble_kkt_matrix(h_tilde, jc, primal_shift=0.0, dual_shift=0.0)
        fact = symmetric_indefinite_factorization(matrix)
        alpha = 0.5
        # Arbitrary trial residuals (not affine in alpha): the check is the algebra.
        out = _corrected_step(
            self.counted(),
            fact,
            matrix,
            rhs,
            sigma,
            jg,
            c_hat,
            r_g,
            alpha,
            c_trial,
            g_trial,
            s_trial,
            s,
            nu,
            mu,
            0.99,
            (0.1, 0.2),
        )
        assert out is not None
        x2, s2, a_p, a_d, dlam, dnu, _values = out
        dx = tuple((u - v) / a_p for u, v in zip(x2, (0.1, 0.2), strict=True))
        ds = ((s2[0] - s[0]) / a_p,)
        c_soc = alpha * c_hat[0] + c_trial[0]
        g_soc = alpha * r_g[0] + (g_trial[0] + s_trial[0])
        for i in range(2):
            lhs = (
                sum(w[i][j] * dx[j] for j in range(2))
                + jc[0][i] * dlam[0]
                + jg[0][i] * dnu[0]
            )
            self.assertAlmostEqual(lhs, -rd[i], delta=1e-10)
        self.assertAlmostEqual(
            sum(jc[0][j] * dx[j] for j in range(2)), -c_soc, delta=1e-10
        )
        self.assertAlmostEqual(
            sum(jg[0][j] * dx[j] for j in range(2)) + ds[0], -g_soc, delta=1e-10
        )
        self.assertAlmostEqual(
            nu[0] * ds[0] + s[0] * dnu[0], -(s[0] * nu[0] - mu), delta=1e-10
        )
        self.assertGreater(a_p, 0.0)
        self.assertGreater(a_d, 0.0)
        self.assertLessEqual(a_p, 1.0)
        return a_p

    def test_the_correction_vanishes_for_affine_rows(self) -> None:
        """r_trial = (1 - alpha) r gives r_soc = r: the corrected step is the step."""
        h = ((2.0, 0.0), (0.0, 1.0))
        jc = ((1.0, 1.0),)
        matrix = assemble_kkt_matrix(h, jc, primal_shift=0.0, dual_shift=0.0)
        fact = symmetric_indefinite_factorization(matrix)
        c_hat = (0.5,)
        rhs = (-0.4, 0.3, -c_hat[0])
        x = (0.5, 0.5)
        step = fact.solve(rhs)
        alpha = 0.5
        x_trial = tuple(a + alpha * b for a, b in zip(x, step[:2], strict=True))
        c_trial = (x_trial[0] + x_trial[1] - 0.5,)
        self.assertAlmostEqual(c_trial[0], (1.0 - alpha) * c_hat[0], delta=1e-14)
        out = _corrected_step(
            self.counted(),
            fact,
            matrix,
            rhs,
            (),
            (),
            c_hat,
            (),
            alpha,
            c_trial,
            (),
            (),
            (),
            (),
            0.1,
            0.99,
            x,
        )
        assert out is not None
        x2, _s2, a_p, _a_d, dlam, _dnu, _values = out
        self.assertEqual(a_p, 1.0)
        for u, v in zip(
            x2, tuple(a + b for a, b in zip(x, step[:2], strict=True)), strict=True
        ):
            self.assertAlmostEqual(u, v, delta=1e-14)
        self.assertAlmostEqual(dlam[0], step[2], delta=1e-14)
        # A nonlinear row: the same call with c_trial moved by 0.1 changes the step.
        moved = _corrected_step(
            self.counted(), fact, matrix, rhs, (), (), c_hat, (), alpha,
            (c_trial[0] + 0.1,), (), (), (), (), 0.1, 0.99, x,
        )  # fmt: skip
        assert moved is not None
        self.assertGreater(abs(moved[0][0] - x2[0]) + abs(moved[0][1] - x2[1]), 1e-3)


if __name__ == "__main__":
    unittest.main()
