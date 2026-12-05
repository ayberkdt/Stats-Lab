"""Tests for derivatives of KKT points of parametric optimization problems.

Fixtures MI-31 to MI-36 take their expected values from the independent
oracle module ``math_infra_oracles`` (exact ``fractions.Fraction`` arithmetic)
and from closed forms recomputed in this file; none comes from the module
under test. Re-solves for the finite-difference studies use closed-form
solution maps written here.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from fractions import Fraction
from unittest import mock

import math_infra_oracles as oracles

from probstat.numerics import (
    CONDITION_METHOD,
    BilevelObjective,
    ImplicitSolutionMap,
    InnerSolution,
    KKTPoint,
    ParametricKKTProblem,
    SolutionDerivativeInputError,
    classify_active_set,
    finite_difference_study,
    kkt_solution_map,
    residual_implicit_tangent,
)

NAN = float("nan")


def floats(values):
    """Return a tuple of floats from an iterable of numbers.

    Args:
        values: Numbers or fractions.

    Returns:
        Tuple of floats.

    """
    return tuple(float(v) for v in values)


def assert_close(case, got, want, tol=1e-12):
    """Assert two sequences agree entrywise to ``tol`` (absolute, scaled by 1).

    Args:
        case: The test case.
        got: Computed sequence.
        want: Expected sequence.
        tol: Tolerance.

    """
    case.assertEqual(len(got), len(want))
    for a, b in zip(got, want, strict=True):
        case.assertLessEqual(abs(a - float(b)), tol * max(1.0, abs(float(b))), (a, b))


# ---------------------------------------------------------------------------
# Problem builders (callbacks written from the hand derivations of the ADR)
# ---------------------------------------------------------------------------


def ridge_problem():
    """Return MI-31: ``f = (x - t)^2 / 2 + l x^2 / 2`` with ``theta = (t, l)``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: ((x[0] - th[0]) + th[1] * x[0],),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0 + th[1],),),
        lagrangian_mixed=lambda x, lam, nu, th: ((-1.0, x[0]),),
    )


def equality_problem():
    """Return MI-32: ``f = |x|^2 / 2`` with ``x1 + x2 = theta``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0], x[1]),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
        lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
        equality=lambda x, th: (x[0] + x[1] - th[0],),
        equality_jacobian=lambda x, th: ((1.0, 1.0),),
        equality_theta=lambda x, th: ((-1.0,),),
    )


def bound_problem(row_scale=1.0):
    """Return MI-33: ``f = (x - t)^2 / 2`` with ``g = -row_scale * x <= 0``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0] - th[0],),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
        lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
        inequality=lambda x, th: (-row_scale * x[0],),
        inequality_jacobian=lambda x, th: ((-row_scale,),),
        inequality_theta=lambda x, th: ((0.0,),),
    )


def quartic_problem():
    """Return MI-34: ``f = (x - t)^4``; gradient, Hessian and mixed vanish."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (4.0 * (x[0] - th[0]) ** 3,),
        lagrangian_hessian=lambda x, lam, nu, th: ((12.0 * (x[0] - th[0]) ** 2,),),
        lagrangian_mixed=lambda x, lam, nu, th: ((-12.0 * (x[0] - th[0]) ** 2,),),
    )


def circle_problem():
    """Return MI-35: ``f = |x - (t, 0)|^2 / 2`` with ``g = |x|^2 - 1 <= 0``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0] - th[0], x[1]),
        lagrangian_hessian=lambda x, lam, nu, th: (
            (1.0 + 2.0 * nu[0], 0.0),
            (0.0, 1.0 + 2.0 * nu[0]),
        ),
        lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,), (0.0,)),
        inequality=lambda x, th: (x[0] ** 2 + x[1] ** 2 - 1.0,),
        inequality_jacobian=lambda x, th: ((2.0 * x[0], 2.0 * x[1]),),
        inequality_theta=lambda x, th: ((0.0,),),
    )


def reciprocal_problem():
    """Return ``f = x^2 / 2`` with ``theta x - 1 = 0``: ``x = 1/theta``.

    The multiplier is ``-1/theta^2`` and the mixed derivative of the Lagrangian
    gradient is ``lambda`` (the constraint term), which a hand derivation of
    ``d/dtheta (x + lambda theta)`` gives.
    """
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0],),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
        lagrangian_mixed=lambda x, lam, nu, th: ((lam[0],),),
        equality=lambda x, th: (th[0] * x[0] - 1.0,),
        equality_jacobian=lambda x, th: ((th[0],),),
        equality_theta=lambda x, th: ((x[0],),),
    )


def mixed_problem():
    """Return ``f = |x|^2 / 2``, ``x1 + x2 = theta`` and ``x1 <= 1``."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0], x[1]),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
        lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
        equality=lambda x, th: (x[0] + x[1] - th[0],),
        equality_jacobian=lambda x, th: ((1.0, 1.0),),
        equality_theta=lambda x, th: ((-1.0,),),
        inequality=lambda x, th: (x[0] - 1.0,),
        inequality_jacobian=lambda x, th: ((1.0, 0.0),),
        inequality_theta=lambda x, th: ((0.0,),),
    )


def bound_point(theta, row_scale=1.0):
    """Return the exact record of MI-33 at ``theta``."""
    x = max(theta, 0.0)
    return KKTPoint((x,), (theta,), (), ((x - theta) / row_scale,))


class MI31RidgeTests(unittest.TestCase):
    """MI-31: unconstrained ridge solution map and an outer goal."""

    def setUp(self):
        """Evaluate the oracle and the record at ``theta = 2, lambda = 1/2``."""
        self.o = oracles.mi_31()
        theta, lam = float(self.o["theta"]), float(self.o["lambda"])
        self.x = float(self.o["x"])
        self.point = KKTPoint((self.x,), (theta, lam))
        self.map = kkt_solution_map(ridge_problem(), self.point)

    def test_mi_31_tangent_matches_the_exact_derivatives(self):
        """MI-31: dx/dtheta = 2/3 and dx/dlambda = -8/9 (exact fractions)."""
        self.assertEqual(self.map.status, "converged", self.map.reason)
        d_theta = self.map.jvp((1.0, 0.0))
        d_lambda = self.map.jvp((0.0, 1.0))
        assert_close(self, d_theta.dx, (self.o["dx_dtheta"],))
        assert_close(self, d_lambda.dx, (self.o["dx_dlambda"],))
        self.assertEqual(d_theta.dlambda, ())
        self.assertEqual(d_theta.dnu, ())

    def test_mi_31_outer_gradient_matches_the_chain_rule(self):
        """MI-31: dQ/dtheta = 2/9 and dQ/dlambda = -8/27 by one adjoint solve."""
        y = float(self.o["y"])
        result = self.map.vjp((self.x - y,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.gradient, self.o["outer_gradient"])
        # One factorization serves the tangent and the adjoint solves.
        self.map.jvp((1.0, 0.0))
        self.assertEqual(self.map.certificate.factorizations, 1)
        cert = self.map.certificate
        self.assertGreaterEqual(cert.solves, 2)
        # The condition estimate and the Newton-correction test are counted
        # apart from the solves of the derivatives.
        self.assertGreater(cert.auxiliary_solves, 0)

    def test_mi_31_explicit_theta_dependence_of_the_goal(self):
        """MI-31: with y = theta/2 the chain rule adds -(x - y) dy/dtheta."""
        theta = float(self.o["theta"])
        y = theta / 2.0
        result = self.map.vjp((self.x - y,), goal_theta=(-(self.x - y) * 0.5, 0.0))
        dx_dtheta = float(self.o["dx_dtheta"])
        expected_theta = (float(self.o["x"]) - y) * (dx_dtheta - 0.5)
        self.assertAlmostEqual(result.gradient[0], expected_theta, places=14)

    def test_mi_31_certificate_fields(self):
        """The certificate reports inertia, a condition estimate and no shift."""
        cert = self.map.jvp((1.0, 0.0)).certificate
        self.assertEqual(cert.status, "converged")
        self.assertEqual(cert.inertia, (1, 0, 0))
        self.assertTrue(cert.second_order_sufficient)
        self.assertEqual(cert.regularization, 0.0)
        self.assertAlmostEqual(cert.condition_estimate, 1.0, places=12)  # K = (3/2)
        self.assertIn("lower bound", cert.condition_method)
        self.assertLessEqual(cert.tangent_residual, 1e-14)
        self.assertIsNone(cert.stationarity)  # no constraint terms: Newton test

    def test_mi_31_finite_difference_study_and_plateau(self):
        """MI-31: re-solves on the grid reproduce the derivative; plateau reported."""
        solution = self.o["solution"]
        study = finite_difference_study(
            lambda th: (float(solution(Fraction(th[0]), Fraction(th[1]))),),
            (2.0, 0.5),
            (1.0, 0.0),
            reference=self.map.jvp((1.0, 0.0)).dx,
        )
        self.assertTrue(study.agrees)
        self.assertTrue(study.branch_consistent)
        self.assertEqual(len(study.rows), 7)
        self.assertEqual(study.rows[0].relative_step, 1e-1)
        self.assertEqual(study.rows[-1].relative_step, 1e-7)
        self.assertIn(study.best_step, study.plateau_steps)
        # The central quotient of a rational map has error h^2 f''' / 6 at the
        # coarse end and rounding at the fine end: the plateau is not empty
        # and the coarsest step is not better than the best.
        self.assertLessEqual(study.best_error, study.rows[0].error)

    def test_mi_31_taylor_slope_of_the_corrected_objective(self):
        """The first-order corrected outer value has remainder slope 2."""
        solution = self.o["solution"]
        theta0 = (2.0, 0.5)
        direction = (0.7, -0.3)
        y = 1.0

        def outer(th):
            x = float(solution(Fraction(th[0]), Fraction(th[1])))
            return (x - y) ** 2 / 2.0

        gradient = self.map.vjp((self.x - y,)).gradient
        slope_1 = sum(g * d for g, d in zip(gradient, direction, strict=True))
        remainders = []
        for h in (1e-2, 1e-3):
            th = tuple(t + h * d for t, d in zip(theta0, direction, strict=True))
            remainders.append(abs(outer(th) - outer(theta0) - h * slope_1))
        rate = math.log10(remainders[0] / remainders[1])
        self.assertGreater(rate, 1.9)
        self.assertLess(rate, 2.1)


class MI32EqualityTests(unittest.TestCase):
    """MI-32: equality-constrained problem, derivative (1/2, 1/2, -1/2)."""

    def test_mi_32_tangent_and_constraint_derivative(self):
        """MI-32: dx = (1/2, 1/2), dlambda = -1/2 and dx1 + dx2 = 1."""
        o = oracles.mi_32()
        theta = float(o["theta"])
        point = KKTPoint(floats(o["x"]), (theta,), (float(o["multiplier"]),))
        solution_map = kkt_solution_map(equality_problem(), point)
        self.assertEqual(solution_map.status, "converged", solution_map.reason)
        result = solution_map.jvp((1.0,))
        assert_close(self, result.dz, o["dz_dtheta"])
        assert_close(self, result.dx, o["dz_dtheta"][:2])
        assert_close(self, result.dlambda, o["dz_dtheta"][2:])
        self.assertAlmostEqual(result.dx[0] + result.dx[1], 1.0, places=14)
        # K of the module equals the oracle's K entry by entry.
        k = solution_map.inner._k
        for row, expected in zip(k, o["kkt_matrix"], strict=True):
            assert_close(self, row, expected)
        self.assertEqual(result.certificate.inertia, (2, 1, 0))

    def test_mi_32_adjoint_of_the_multiplier(self):
        """Goal Q = lambda: dQ/dtheta = -1/2 by one transpose solve."""
        o = oracles.mi_32()
        point = KKTPoint(
            floats(o["x"]), (float(o["theta"]),), (float(o["multiplier"]),)
        )
        solution_map = kkt_solution_map(equality_problem(), point)
        result = solution_map.vjp((0.0, 0.0), goal_lambda=(1.0,))
        self.assertEqual(result.status, "converged")
        assert_close(self, result.gradient, (Fraction(-1, 2),))

    def test_dot_test_of_the_kkt_map(self):
        """The tangent and adjoint solves satisfy <w, J d> = <J' w, d>."""
        o = oracles.mi_32()
        point = KKTPoint(
            floats(o["x"]), (float(o["theta"]),), (float(o["multiplier"]),)
        )
        result = kkt_solution_map(equality_problem(), point).dot_test()
        self.assertEqual(result.status, "converged")
        self.assertLessEqual(result.scaled_difference, 1e-14)

    def test_equality_and_inequality_together(self):
        """Equality plus bound at theta = 3: dz = (0, 1, -1, 1).

        The problem is min |x|^2/2 with x1 + x2 = theta and x1 <= 1.

        Hand derivation: x = (1, 2), lambda = -2, nu = 1 and
        K dz = (0, 0, 1, 0) gives dx = (0, 1), dlambda = -1, dnu = 1.
        """
        point = KKTPoint((1.0, 2.0), (3.0,), (-2.0,), (1.0,))
        solution_map = kkt_solution_map(mixed_problem(), point)
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dx, (0, 1))
        assert_close(self, result.dlambda, (-1,))
        assert_close(self, result.dnu, (1,))
        # Switch at theta = 2: the multiplier is zero and x1 = 1.
        weak = kkt_solution_map(
            mixed_problem(), KKTPoint((1.0, 1.0), (2.0,), (-1.0,), (0.0,))
        )
        self.assertEqual(weak.status, "nondifferentiable")

    def test_constraint_term_in_the_mixed_derivative(self):
        """The problem theta x = 1 at theta = 2: dx = -1/4, dlambda = 1/4.

        The hand derivation: K = [[1, 2], [2, 0]], R_theta = (lambda, x) =
        (-1/4, 1/2); the second row gives dx = -x/theta = -1/4 and the first
        gives dlambda = (-lambda - dx)/theta = 1/4.
        """
        point = KKTPoint((0.5,), (2.0,), (-0.25,))
        solution_map = kkt_solution_map(reciprocal_problem(), point)
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dx, (Fraction(-1, 4),))
        assert_close(self, result.dlambda, (Fraction(1, 4),))

        def solve(th):
            x = Fraction(1) / Fraction(th[0])
            return (float(x), float(-x * x))

        study = finite_difference_study(
            solve, (2.0,), (1.0,), reference=(*result.dx, *result.dlambda)
        )
        self.assertTrue(study.agrees)

    def test_finite_difference_study_detects_a_missing_mixed_term(self):
        """A mixed derivative without the multiplier term is caught by re-solves."""
        wrong = replace(
            reciprocal_problem(),
            lagrangian_mixed=lambda x, lam, nu, th: ((0.0,),),
        )
        result = kkt_solution_map(wrong, KKTPoint((0.5,), (2.0,), (-0.25,))).jvp((1.0,))

        def solve(th):
            x = Fraction(1) / Fraction(th[0])
            return (float(x), float(-x * x))

        study = finite_difference_study(
            solve, (2.0,), (1.0,), reference=(*result.dx, *result.dlambda)
        )
        self.assertFalse(study.agrees)
        self.assertGreater(study.best_error, 0.1)


class MI33BoundTests(unittest.TestCase):
    """MI-33: ``min (x - theta)^2 / 2`` subject to ``x >= 0``."""

    def test_mi_33_positive_theta_inactive(self):
        """MI-33: theta = 2 gives derivative 1 and multiplier 0."""
        o = oracles.mi_33()
        x, nu = o["solution"](Fraction(2))
        solution_map = kkt_solution_map(
            bound_problem(), KKTPoint((float(x),), (2.0,), (), (float(nu),))
        )
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged")
        assert_close(self, result.dx, (o["derivative_positive_theta"],))
        assert_close(self, result.dnu, (0,))
        self.assertEqual(solution_map.classification.inactive, (0,))

    def test_mi_33_negative_theta_active(self):
        """MI-33: theta = -3 gives dx = 0, nu = 3 and dnu/dtheta = -1."""
        o = oracles.mi_33()
        x, nu = o["solution"](Fraction(-3))
        self.assertEqual(nu, 3)
        solution_map = kkt_solution_map(
            bound_problem(), KKTPoint((float(x),), (-3.0,), (), (float(nu),))
        )
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dx, (o["derivative_negative_theta"],))
        assert_close(self, result.dnu, (o["multiplier_derivative_negative_theta"],))
        self.assertEqual(solution_map.classification.active, (0,))

    def test_mi_33_refusal_at_the_kink(self):
        """MI-33: theta = 0 is weakly active and returns no derivative."""
        o = oracles.mi_33()
        self.assertFalse(o["classical_derivative_at_zero_exists"])
        solution_map = kkt_solution_map(bound_problem(), bound_point(0.0))
        self.assertEqual(solution_map.status, "nondifferentiable")
        self.assertEqual(solution_map.classification.weakly_active, (0,))
        for result in (
            solution_map.jvp((1.0,)),
            solution_map.vjp((1.0,)),
        ):
            self.assertEqual(result.status, "nondifferentiable")
        self.assertIsNone(solution_map.jvp((1.0,)).dx)
        self.assertIsNone(solution_map.vjp((1.0,)).gradient)
        self.assertEqual(solution_map.dot_test().status, "nondifferentiable")

    def test_mi_33_near_the_kink_depends_on_the_tolerance(self):
        """A margin inside the tolerance is refused; outside it is classified."""
        # theta = 1e-12: inactive by 1e-12 with nu = 0, weakly active.
        self.assertEqual(
            kkt_solution_map(bound_problem(), bound_point(1e-12)).status,
            "nondifferentiable",
        )
        # theta = -1e-12: nu = 1e-12 is the whole stationarity term, so it is
        # strictly active relative to its own scale (no unit floor).
        tiny = kkt_solution_map(bound_problem(), bound_point(-1e-12))
        self.assertEqual(tiny.status, "converged")
        assert_close(self, tiny.jvp((1.0,)).dnu, (-1,))
        # 1e-4 is outside the default 1e-8 tolerance on both sides.
        self.assertEqual(
            kkt_solution_map(bound_problem(), bound_point(1e-4)).status, "converged"
        )
        self.assertEqual(
            kkt_solution_map(bound_problem(), bound_point(-1e-4)).status, "converged"
        )
        # A looser tolerance turns the same point into a refusal.
        loose = kkt_solution_map(
            bound_problem(), bound_point(1e-4), active_tolerance=1e-3
        )
        self.assertEqual(loose.status, "nondifferentiable")

    def test_mi_33_one_sided_values_by_resolve_at_the_kink(self):
        """Re-solves at theta = 0 give one-sided quotients 1 and 0: a kink."""
        o = oracles.mi_33()

        def solve(th):
            return (float(o["solution"](Fraction(th[0]))[0]),)

        study = finite_difference_study(solve, (0.0,), (1.0,))
        for row in study.rows:
            self.assertAlmostEqual(row.forward[0], float(o["right_derivative_at_zero"]))
            self.assertAlmostEqual(row.backward[0], float(o["left_derivative_at_zero"]))
            self.assertAlmostEqual(row.one_sided_gap, 1.0)
        self.assertIsNone(study.agrees)

    def test_existing_residual_route_differentiates_another_map(self):
        """The residual F = u - theta has derivative 1 at theta = 0: not a defect.

        ``residual_implicit_tangent`` differentiates the root of the smooth
        equation it is given (``u = theta``, ``F_u = 1``); the solution map of
        the bound-constrained problem, ``max(theta, 0)``, is not the root of
        that equation, so the kink is not part of what the residual encodes.
        The KKT module refuses the same point because it checks complementarity.
        """
        result = residual_implicit_tangent(
            lambda u, th: [u[0] - th[0]], [0.0], [1.0], u=[0.0]
        )
        self.assertEqual(result.tangent, (1.0,))
        self.assertEqual(
            kkt_solution_map(bound_problem(), bound_point(0.0)).status,
            "nondifferentiable",
        )

    def test_row_scaling_maps_multipliers_back(self):
        """Rows scaled by 1e6 and 1e-6: dx unchanged, dnu scaled inversely."""
        for scale in (1e6, 1.0, 1e-6):
            solution_map = kkt_solution_map(
                bound_problem(scale), bound_point(-3.0, scale)
            )
            self.assertEqual(
                solution_map.status, "converged", (scale, solution_map.reason)
            )
            result = solution_map.jvp((1.0,))
            assert_close(self, result.dx, (0,))
            # g = -s x gives nu = (x - theta)/s = 3/s and dnu/dtheta = -1/s.
            self.assertAlmostEqual(result.dnu[0] * scale, -1.0, places=9)
            weak = kkt_solution_map(bound_problem(scale), bound_point(0.0, scale))
            self.assertEqual(weak.status, "nondifferentiable", scale)

    def test_bilevel_refuses_at_the_kink_and_differentiates_elsewhere(self):
        """The outer gradient is returned for theta = -3 and refused at 0."""

        def inner(th):
            return InnerSolution(bound_point(th[0]), True, "converged")

        outer = BilevelObjective(
            inner,
            bound_problem(),
            lambda p: (p.x[0] - 1.0) ** 2 / 2.0,
            lambda p: ((p.x[0] - 1.0,), (), (0.0,), (0.0,)),
        )
        away = outer((-3.0,))
        self.assertEqual(away.status, "converged", away.reason)
        # x = 0 for theta < 0, so dQ/dtheta = (x - 1) dx/dtheta = 0.
        self.assertAlmostEqual(away.gradient[0], 0.0, places=14)
        self.assertAlmostEqual(away.value, 0.5, places=14)
        kink = outer((0.0,))
        self.assertEqual(kink.status, "nondifferentiable")
        self.assertIsNone(kink.gradient)
        self.assertIsNone(kink.value)


class ActiveConstraintParameterTests(unittest.TestCase):
    """Constraints that depend on theta; tiny inactive multipliers."""

    def test_active_constraint_depending_on_theta(self):
        """The problem (x - 1)^2/2 with x <= theta: dx = 1, dnu = -1 at theta = 1/2.

        Hand derivation: x = theta, nu = 1 - theta > 0 for theta < 1; with
        K = [[1, 1], [1, 0]] and R_theta = (0, -1), K dz = (0, 1) gives dx = 1
        and dnu = -dx = -1.
        """
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] - 1.0,),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((0.0,),),
            inequality=lambda x, th: (x[0] - th[0],),
            inequality_jacobian=lambda x, th: ((1.0,),),
            inequality_theta=lambda x, th: ((-1.0,),),
        )
        solution_map = kkt_solution_map(problem, KKTPoint((0.5,), (0.5,), (), (0.5,)))
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dx, (1,))
        assert_close(self, result.dnu, (-1,))
        # theta = 1 is the switch: nu = 0 and g = 0.
        weak = kkt_solution_map(problem, KKTPoint((1.0,), (1.0,), (), (0.0,)))
        self.assertEqual(weak.status, "nondifferentiable")

    def test_inactive_multipliers_reach_the_callbacks_as_exact_zeros(self):
        """A multiplier of 1e-12 on an inactive row is passed to the Hessian as 0."""
        seen = []

        def hessian(x, lam, nu, th):
            seen.append(nu)
            return ((1.0 + 2.0 * nu[0], 0.0), (0.0, 1.0 + 2.0 * nu[0]))

        problem = replace(circle_problem(), lagrangian_hessian=hessian)
        # theta = 1/2: x = (1/2, 0) inactive; a multiplier below the tolerance.
        point = KKTPoint((0.5, 0.0), (0.5 + 1e-12,), (), (1e-12,))
        solution_map = kkt_solution_map(
            problem, point, kkt_tolerance=1e-3, dual_scales=(1.0,)
        )
        self.assertEqual(solution_map.status, "converged", solution_map.reason)
        self.assertEqual(seen, [(0.0,)])
        assert_close(self, solution_map.jvp((1.0,)).dx, (1, 0))


class MI34SingularTests(unittest.TestCase):
    """MI-34: ``min (x - theta)^4`` has a smooth solution and a singular system."""

    def test_mi_34_refused_as_singular_not_as_impossible(self):
        """MI-34: x = theta, f'' = 0: status singular, no derivative returned."""
        o = oracles.mi_34()
        self.assertEqual(o["true_derivative"], 1)
        self.assertEqual(o["hessian_at_solution"], 0)
        solution_map = kkt_solution_map(quartic_problem(), KKTPoint((1.5,), (1.5,)))
        self.assertEqual(solution_map.status, "singular")
        self.assertNotEqual(solution_map.status, "nondifferentiable")
        self.assertIn(
            "does not show that the solution map is not smooth", solution_map.reason
        )
        self.assertIsNone(solution_map.jvp((1.0,)).dx)
        self.assertIsNone(solution_map.vjp((1.0,)).gradient)
        self.assertEqual(solution_map.certificate.inertia, (0, 0, 1))

    def test_mi_34_the_true_derivative_is_one_by_resolve(self):
        """Re-solves of the quartic (x* = theta) give 1 even though K is singular."""
        o = oracles.mi_34()
        study = finite_difference_study(
            lambda th: (float(o["solution"](Fraction(th[0]))),),
            (1.5,),
            (1.0,),
            reference=(1.0,),
        )
        self.assertTrue(study.agrees)

    def test_dependent_constraint_gradients_are_singular(self):
        """Two copies of x1 + x2 = theta: LICQ fails and K is singular."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0], x[1]),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
            lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
            equality=lambda x, th: (x[0] + x[1] - th[0], x[0] + x[1] - th[0]),
            equality_jacobian=lambda x, th: ((1.0, 1.0), (1.0, 1.0)),
            equality_theta=lambda x, th: ((-1.0,), (-1.0,)),
        )
        point = KKTPoint((1.5, 1.5), (3.0,), (-0.75, -0.75))
        self.assertEqual(kkt_solution_map(problem, point).status, "singular")

    def test_more_active_rows_than_unknowns_is_singular(self):
        """Three active rows in one unknown: singular, not a derivative."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] - th[0],),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
            inequality=lambda x, th: (-x[0], -2.0 * x[0], -3.0 * x[0]),
            inequality_jacobian=lambda x, th: ((-1.0,), (-2.0,), (-3.0,)),
            inequality_theta=lambda x, th: ((0.0,), (0.0,), (0.0,)),
        )
        # x = 0, theta = -6: stationarity -6 - (nu1 + 2 nu2 + 3 nu3) = 0
        # with nu = (1, 1, 1) is consistent: 1 + 2 + 3 = 6.
        point = KKTPoint((0.0,), (-6.0,), (), (1.0, 1.0, 1.0))
        solution_map = kkt_solution_map(problem, point)
        self.assertEqual(solution_map.status, "singular")


class MI35CircleTests(unittest.TestCase):
    """MI-35: projection onto the unit disc, the multiplier map and the switch."""

    def test_mi_35_active_branch(self):
        """MI-35: theta = 3/2: x = (1, 0), nu = 1/4, dx = 0, dnu = 1/2."""
        o = oracles.mi_35()
        theta = float(o["theta_active"])
        point = KKTPoint(
            floats(o["x_active"]), (theta,), (), (float(o["multiplier_active"]),)
        )
        solution_map = kkt_solution_map(circle_problem(), point)
        self.assertEqual(solution_map.status, "converged", solution_map.reason)
        result = solution_map.jvp((1.0,))
        assert_close(self, result.dx, o["dx_dtheta_active"])
        assert_close(self, result.dnu, (o["dmultiplier_dtheta_active"],))
        # Lagrangian Hessian is (1 + 2 nu) I = 3/2 I, active Jacobian (2, 0).
        self.assertEqual(result.certificate.inertia, (2, 1, 0))
        self.assertTrue(result.certificate.second_order_sufficient)
        adjoint = solution_map.vjp((0.0, 0.0), goal_nu=(1.0,))
        assert_close(self, adjoint.gradient, (o["dmultiplier_dtheta_active"],))

    def test_mi_35_inactive_branch(self):
        """MI-35: theta = 1/2 is inactive: dx = (1, 0) and dnu = 0."""
        o = oracles.mi_35()
        x, nu = o["solution"](Fraction(1, 2))
        point = KKTPoint(floats(x), (0.5,), (), (float(nu),))
        solution_map = kkt_solution_map(circle_problem(), point)
        result = solution_map.jvp((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dx, o["dx_dtheta_inactive"])
        assert_close(self, result.dnu, (0,))

    def test_mi_35_switch_is_refused(self):
        """MI-35: at theta = 1 the constraint is weakly active: refused."""
        o = oracles.mi_35()
        x, nu = o["solution"](o["switch_theta"] + Fraction(1, 1))  # theta = 2
        self.assertEqual(nu, Fraction(1, 2))
        point = KKTPoint((1.0, 0.0), (float(o["switch_theta"]),), (), (0.0,))
        solution_map = kkt_solution_map(circle_problem(), point)
        self.assertEqual(solution_map.status, "nondifferentiable")
        self.assertIsNone(solution_map.jvp((1.0,)).dx)

    def test_mi_35_resolve_study_and_branch_labels(self):
        """Re-solves agree on the active branch; crossing the switch is flagged."""
        o = oracles.mi_35()

        def solve(th):
            x, nu = o["solution"](Fraction(th[0]))
            return (*floats(x), float(nu))

        def label(th, _x):
            return th[0] > 1.0

        theta = 1.5
        point = KKTPoint(
            floats(o["x_active"]), (theta,), (), (float(o["multiplier_active"]),)
        )
        result = kkt_solution_map(circle_problem(), point).jvp((1.0,))
        study = finite_difference_study(
            solve, (theta,), (1.0,), reference=(*result.dx, *result.dnu), branch=label
        )
        self.assertTrue(study.agrees)
        self.assertTrue(study.branch_consistent)
        # Near the switch the larger steps cross it: excluded and reported.
        near = finite_difference_study(
            solve, (1.05,), (1.0,), reference=(0.0, 0.0, 0.5), branch=label
        )
        self.assertFalse(near.branch_consistent)
        self.assertFalse(near.rows[0].accepted)
        self.assertTrue(near.rows[-1].accepted)


class MI36NonsymmetricTests(unittest.TestCase):
    """MI-36: ``R(z, theta) = A(theta) z - b`` with a nonsymmetric ``A``."""

    def setUp(self):
        """Build the map from the oracle data at theta = 2."""
        self.o = oracles.mi_36()
        z = floats(self.o["z"])
        a_theta = self.o["matrix_derivative"]
        self.r_theta = tuple(
            (sum(float(a_theta[i][j]) * z[j] for j in range(2)),) for i in range(2)
        )
        self.matrix = tuple(floats(row) for row in self.o["matrix"])
        self.map = ImplicitSolutionMap(self.matrix, self.r_theta)

    def test_mi_36_tangent_matches_the_exact_solution_derivative(self):
        """MI-36: dz/dtheta = (-9/16, 3/16)."""
        result = self.map.tangent_vector((1.0,))
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.dz, self.o["dz_dtheta"])

    def test_mi_36_adjoint_gradient_and_dot_test(self):
        """MI-36: goal w'z has derivative -3/8 and the dot test holds."""
        w = floats(self.o["goal_weights"])
        result = self.map.adjoint_vector(w)
        self.assertEqual(result.status, "converged", result.reason)
        assert_close(self, result.adjoint, self.o["adjoint"])
        # Adjoint gradient of z -> w'z is -R_theta' a = w' dz.
        assert_close(self, [-g for g in result.gradient], (-self.o["goal_derivative"],))
        dot = self.map.dot_test()
        self.assertEqual(dot.status, "converged")
        self.assertLessEqual(dot.scaled_difference, 1e-14)

    def test_mi_36_analytic_resolve(self):
        """MI-36: re-solving A(theta) z = b on the grid reproduces dz/dtheta."""

        def solve(th):
            z = oracles.solve(self.o["matrix_function"](Fraction(th[0])), self.o["b"])
            return floats(z)

        study = finite_difference_study(
            solve, (2.0,), (1.0,), reference=self.map.tangent_vector((1.0,)).dz
        )
        self.assertTrue(study.agrees)

    def test_mi_36_wrong_transpose_is_detected(self):
        """A transpose solve with A in place of A' fails the residual and dot tests."""
        w = floats(self.o["goal_weights"])
        with mock.patch.object(
            ImplicitSolutionMap, "_transposed", lambda self: self._k
        ):
            wrong = self.map.adjoint_vector(w)
            self.assertEqual(wrong.status, "breakdown")
            self.assertIsNone(wrong.gradient)
            self.assertIn("adjoint residual", wrong.reason)
            self.assertEqual(self.map.dot_test().status, "breakdown")
        # With the residual gate opened, the dot test alone still detects it.
        permissive = ImplicitSolutionMap(self.matrix, self.r_theta, tolerance=1e30)
        with mock.patch.object(
            ImplicitSolutionMap, "_transposed", lambda self: self._k
        ):
            wrong = permissive.adjoint_vector(w)
            self.assertEqual(wrong.status, "converged")
            assert_close(
                self,
                wrong.adjoint,
                oracles.solve(self.o["matrix"], self.o["goal_weights"]),
            )
            dot = permissive.dot_test(tolerance=1e-9)
            self.assertEqual(dot.status, "breakdown")
            self.assertGreater(dot.scaled_difference, 1e-3)
        # The wrong-transpose gradient is the oracle's wrong value.
        self.assertNotEqual(
            self.o["wrong_transpose_goal_derivative"], self.o["goal_derivative"]
        )

    def test_mi_36_matches_the_existing_residual_route(self):
        """The existing residual tangent agrees with the dense map on MI-36."""
        b = floats(self.o["b"])

        def residual(z, th):
            return [2.0 * z[0] + th[0] * z[1] - b[0], z[0] + 3.0 * z[1] - b[1]]

        existing = residual_implicit_tangent(
            residual, [2.0], [1.0], u=floats(self.o["z"]), tolerance=1e-9
        )
        assert_close(self, existing.tangent, self.o["dz_dtheta"], 1e-9)

    def test_singular_nonsymmetric_matrix_is_refused(self):
        """A rank-one matrix is refused with status singular."""
        refused = ImplicitSolutionMap(((1.0, 2.0), (2.0, 4.0)), ((1.0,), (1.0,)))
        self.assertEqual(refused.status, "singular")
        self.assertIsNone(refused.tangent_vector((1.0,)).dz)
        self.assertIsNone(refused.adjoint_vector((1.0, 0.0)).gradient)


class RecordChecksTests(unittest.TestCase):
    """Refusals of malformed or unconverged records."""

    def test_unconverged_record_is_not_differentiated(self):
        """An iterate with stationarity 1e-3 is refused as unsupported."""
        solution_map = kkt_solution_map(
            ridge_problem(), KKTPoint((4.0 / 3.0 + 1e-3,), (2.0, 0.5))
        )
        self.assertEqual(solution_map.status, "unsupported")
        self.assertIn("Newton correction", solution_map.reason)
        self.assertIsNone(solution_map.jvp((1.0, 0.0)).dx)

    def test_violated_constraint_and_negative_multiplier(self):
        """A violated bound and a negative multiplier fail the record test."""
        violated = kkt_solution_map(
            bound_problem(), KKTPoint((-1.0,), (-1.0,), (), (0.0,))
        )
        self.assertEqual(violated.status, "unsupported")
        negative = kkt_solution_map(
            bound_problem(), KKTPoint((0.0,), (3.0,), (), (-3.0,))
        )
        self.assertEqual(negative.status, "unsupported")
        self.assertIn("dual sign", negative.reason)

    def test_inactive_constraint_with_a_multiplier(self):
        """The point x = 2, nu = 2, theta = 0 is stationary; complementarity fails."""
        record = KKTPoint((2.0,), (0.0,), (), (2.0,))
        solution_map = kkt_solution_map(bound_problem(), record)
        self.assertEqual(solution_map.status, "unsupported")
        self.assertIn("complementarity", solution_map.reason)

    def test_nan_gradient_is_refused_as_nonfinite(self):
        """A NaN gradient at a finite point is refused, never differentiated."""
        problem = replace(ridge_problem(), gradient=lambda x, th: (NAN,))
        solution_map = kkt_solution_map(problem, KKTPoint((4.0 / 3.0,), (2.0, 0.5)))
        self.assertEqual(solution_map.status, "nonfinite")
        self.assertIsNone(solution_map.jvp((1.0, 0.0)).dx)
        hessian_nan = replace(
            ridge_problem(), lagrangian_hessian=lambda x, lam, nu, th: ((NAN,),)
        )
        refused = kkt_solution_map(hessian_nan, KKTPoint((4.0 / 3.0,), (2.0, 0.5)))
        self.assertEqual(refused.status, "nonfinite")

    def test_wrong_callback_shape(self):
        """A Jacobian of the wrong shape is an invalid structure."""
        problem = replace(equality_problem(), equality_jacobian=lambda x, th: ((1.0,),))
        point = KKTPoint((1.5, 1.5), (3.0,), (-1.5,))
        self.assertEqual(kkt_solution_map(problem, point).status, "invalid_structure")

    def test_asymmetric_lagrangian_hessian(self):
        """An asymmetric Hessian block is refused, not symmetrised."""
        problem = replace(
            equality_problem(),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.5), (0.0, 1.0)),
        )
        point = KKTPoint((1.5, 1.5), (3.0,), (-1.5,))
        solution_map = kkt_solution_map(problem, point)
        self.assertEqual(solution_map.status, "invalid_structure")
        self.assertIn("not symmetric", solution_map.reason)

    def test_saddle_point_needs_an_explicit_opt_in(self):
        """A maximizer of f = -(x - theta)^2/2 is refused unless opted in."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (-(x[0] - th[0]),),
            lagrangian_hessian=lambda x, lam, nu, th: ((-1.0,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((1.0,),),
        )
        point = KKTPoint((2.0,), (2.0,))
        refused = kkt_solution_map(problem, point)
        self.assertEqual(refused.status, "unsupported")
        self.assertIn("not a strict local minimizer", refused.reason)
        allowed = kkt_solution_map(problem, point, require_second_order=False)
        self.assertEqual(allowed.status, "converged")
        assert_close(self, allowed.jvp((1.0,)).dx, (1,))
        self.assertFalse(allowed.jvp((1.0,)).certificate.second_order_sufficient)

    def test_input_errors_are_raised(self):
        """Malformed arguments raise, numerical refusals do not."""
        solution_map = kkt_solution_map(
            ridge_problem(), KKTPoint((4.0 / 3.0,), (2.0, 0.5))
        )
        with self.assertRaises(SolutionDerivativeInputError):
            solution_map.jvp((1.0,))
        with self.assertRaises(SolutionDerivativeInputError):
            solution_map.vjp((1.0, 2.0))
        with self.assertRaises(SolutionDerivativeInputError):
            kkt_solution_map(ridge_problem(), KKTPoint((NAN,), (2.0, 0.5)))
        with self.assertRaises(SolutionDerivativeInputError):
            kkt_solution_map(
                ridge_problem(), KKTPoint((1.0,), (2.0, 0.5)), tolerance=0.0
            )
        with self.assertRaises(SolutionDerivativeInputError):
            classify_active_set((0.0,), (0.0, 1.0), (1.0,), (1.0,))

    def test_classification_table(self):
        """classify_active_set labels each row from its scaled margins."""
        result = classify_active_set(
            (0.0, -2.0, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0), (1.0,) * 4, (1.0,) * 4
        )
        self.assertEqual(result.active, (0,))
        self.assertEqual(result.inactive, (1,))
        self.assertEqual(result.weakly_active, (2, 3))
        self.assertEqual(result.status, "nondifferentiable")
        self.assertEqual(result.primal_margins, (-0.0, 2.0, -0.0, -0.0))
        # Violated, negative multiplier and broken complementarity are
        # structurally invalid.
        bad = classify_active_set(
            (1.0, 0.0, -2.0), (0.0, -1.0, 1.0), (1.0,) * 3, (1.0,) * 3
        )
        self.assertEqual(bad.status, "invalid_structure")
        for word in ("violated", "negative multiplier", "complementarity"):
            self.assertIn(word, bad.reason)
        self.assertIn("may have different one-sided derivatives", result.reason)


class ConditionEstimateTests(unittest.TestCase):
    """The condition estimate is a labelled lower bound."""

    def test_estimate_is_a_lower_bound_and_close_on_a_small_matrix(self):
        """MI-32's K: estimate at most the exact 1-norm condition, within a factor n."""
        o = oracles.mi_32()
        k = o["kkt_matrix"]
        inverse = oracles.inverse(k)

        def norm_one(m):
            return max(sum(abs(m[i][j]) for i in range(len(m))) for j in range(len(m)))

        exact = float(norm_one(k) * norm_one(inverse))
        point = KKTPoint(
            floats(o["x"]), (float(o["theta"]),), (float(o["multiplier"]),)
        )
        cert = kkt_solution_map(equality_problem(), point).certificate
        self.assertLessEqual(cert.condition_estimate, exact * (1 + 1e-9))
        self.assertGreaterEqual(cert.condition_estimate, exact / 3.0)
        self.assertEqual(cert.condition_method, CONDITION_METHOD)
        self.assertNotIn("Hager", cert.condition_method)


class BilevelTests(unittest.TestCase):
    """The bilevel wrapper differentiates only converged inner solves."""

    def setUp(self):
        """Build the ridge bilevel problem of MI-31 with a closed-form inner solve."""
        self.o = oracles.mi_31()
        self.y = float(self.o["y"])
        self.calls = 0

        def inner(th):
            self.calls += 1
            return InnerSolution(
                KKTPoint((th[0] / (1.0 + th[1]),), th), True, "converged", 3
            )

        self.inner = inner
        self.outer = BilevelObjective(
            inner,
            ridge_problem(),
            lambda p: (p.x[0] - self.y) ** 2 / 2.0,
            lambda p: ((p.x[0] - self.y,), (), (), (0.0, 0.0)),
        )

    def test_mi_31_value_and_gradient(self):
        """MI-31: Q = 1/18, gradient (2/9, -8/27) through the inner solve."""
        result = self.outer((2.0, 0.5))
        self.assertEqual(result.status, "converged", result.reason)
        self.assertAlmostEqual(result.value, float(self.o["outer_value"]), places=14)
        assert_close(self, result.gradient, self.o["outer_gradient"])
        self.assertEqual((result.inner_solves, result.adjoint_solves), (1, 1))

    def test_gradient_against_central_differences_of_the_outer_value(self):
        """The outer gradient agrees with differences of the bilevel value."""
        theta = (2.0, 0.5)
        gradient = self.outer(theta).gradient
        for j in range(2):
            h = 1e-5
            plus = list(theta)
            minus = list(theta)
            plus[j] += h
            minus[j] -= h
            fd = (self.outer(tuple(plus)).value - self.outer(tuple(minus)).value) / (
                2 * h
            )
            self.assertAlmostEqual(gradient[j], fd, places=8)

    def test_unconverged_inner_solve_is_never_differentiated(self):
        """A failed inner status is propagated and the outer gradient is not called."""
        called = []

        def stalled(th):
            return InnerSolution(KKTPoint((0.1,), th), False, "max_iterations")

        outer = BilevelObjective(
            stalled,
            ridge_problem(),
            lambda p: 0.0,
            lambda p: called.append(1) or ((0.0,), (), (), (0.0, 0.0)),
        )
        result = outer((2.0, 0.5))
        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(result.inner_status, "max_iterations")
        self.assertIsNone(result.gradient)
        self.assertEqual(called, [])
        # A solver that says converged=False but status converged is inconsistent.
        odd = BilevelObjective(
            lambda th: InnerSolution(KKTPoint((1.0,), th), False, "converged"),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(odd((2.0, 0.5)).status, "invalid_structure")

    def test_inaccurate_inner_point_is_refused(self):
        """An inner solution off by 1e-3 does not pass the KKT record check."""
        outer = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((th[0] / (1.0 + th[1]) + 1e-3,), th), True, "converged"
            ),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(outer((2.0, 0.5)).status, "unsupported")

    def test_budget_is_enforced_and_counts_are_separate(self):
        """The nested budget stops the third inner solve and counts adjoints."""
        limited = BilevelObjective(
            self.inner,
            ridge_problem(),
            lambda p: (p.x[0] - self.y) ** 2 / 2.0,
            lambda p: ((p.x[0] - self.y,), (), (), (0.0, 0.0)),
            max_inner_solves=2,
        )
        limited((2.0, 0.5))
        limited((2.1, 0.5))
        third = limited((2.2, 0.5))
        self.assertEqual(third.status, "budget_exhausted")
        self.assertEqual((third.inner_solves, third.adjoint_solves), (2, 2))

    def test_nonfinite_outer_values_are_refused(self):
        """A NaN outer value or gradient is refused as nonfinite."""
        bad_value = BilevelObjective(
            self.inner,
            ridge_problem(),
            lambda p: NAN,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(bad_value((2.0, 0.5)).status, "nonfinite")
        bad_gradient = BilevelObjective(
            self.inner,
            ridge_problem(),
            lambda p: 1.0,
            lambda p: ((NAN,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(bad_gradient((2.0, 0.5)).status, "nonfinite")


class FiniteDifferenceHelperTests(unittest.TestCase):
    """Argument handling and acceptance hooks of the re-solve helper."""

    def test_grid_scaling_follows_theta_and_direction(self):
        """The step is s max(1, |theta|) / |d| for the default grid."""
        study = finite_difference_study(lambda th: (th[0],), (10.0,), (2.0,))
        for row in study.rows:
            self.assertAlmostEqual(row.step, row.relative_step * 10.0 / 2.0)

    def test_unaccepted_resolves_are_excluded(self):
        """A re-solve that fails the acceptance test removes its row."""
        study = finite_difference_study(
            lambda th: (th[0] ** 2,),
            (1.0,),
            (1.0,),
            reference=(2.0,),
            accept=lambda th, x: abs(th[0] - 1.0) < 0.05,
        )
        flags = [row.accepted for row in study.rows]
        self.assertEqual(flags, [False, True, True, True, True, True, True])
        self.assertTrue(study.agrees)
        self.assertEqual(study.plateau_steps[0] < 1e-1, True)

    def test_rejected_base_excludes_every_row(self):
        """If the base solve is not accepted no step can be used."""
        study = finite_difference_study(
            lambda th: (th[0] ** 2,),
            (1.0,),
            (1.0,),
            reference=(2.0,),
            accept=lambda th, x: False,
        )
        self.assertIsNone(study.best_step)
        self.assertIsNone(study.agrees)

    def test_malformed_arguments(self):
        """A zero direction or a non-positive step raises."""
        with self.assertRaises(SolutionDerivativeInputError):
            finite_difference_study(lambda th: (th[0],), (1.0,), (0.0,))
        with self.assertRaises(SolutionDerivativeInputError):
            finite_difference_study(lambda th: (th[0],), (1.0,), (1.0,), steps=(0.0,))


class ReviewRepairTests(unittest.TestCase):
    """Repairs after review: record gate, scaling, reliability, plumbing."""

    def test_small_scale_objective_with_a_far_record_is_refused(self):
        """Objective 1e-9 (x^4/4 + x^2/2 - theta x): x = 1.5 is far from x = 1."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (1e-9 * (x[0] ** 3 + x[0] - th[0]),),
            lagrangian_hessian=lambda x, lam, nu, th: ((1e-9 * (3 * x[0] ** 2 + 1),),),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1e-9,),),
        )
        far = kkt_solution_map(problem, KKTPoint((1.5,), (2.0,)))
        self.assertEqual(far.status, "unsupported")
        self.assertIn("Newton correction", far.reason)
        # The exact solution x = 1 has dx/dtheta = 1/(3 x^2 + 1) = 1/4.
        exact = kkt_solution_map(problem, KKTPoint((1.0,), (2.0,)))
        self.assertEqual(exact.status, "converged", exact.reason)
        assert_close(self, exact.jvp((1.0,)).dx, (0.25,))

    def test_cube_root_map_and_inexact_quartic_records_are_refused(self):
        """The cubic at theta = 0 and MI-34 off by 1e-3 are refused."""
        cubic = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] ** 3 - th[0],),
            lagrangian_hessian=lambda x, lam, nu, th: ((3 * x[0] ** 2,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
        )
        self.assertEqual(
            kkt_solution_map(cubic, KKTPoint((1e-3,), (0.0,))).status, "unsupported"
        )
        self.assertEqual(
            kkt_solution_map(quartic_problem(), KKTPoint((1.501,), (1.5,))).status,
            "unsupported",
        )

    def test_objective_scaling_does_not_change_the_classification(self):
        """MI-33 at theta = -3 with f scaled by 1e-10 and 1e10 keeps dx and dnu."""
        for factor in (1e-10, 1.0, 1e10):
            problem = ParametricKKTProblem(
                gradient=lambda x, th, c=factor: (c * (x[0] - th[0]),),
                lagrangian_hessian=lambda x, lam, nu, th, c=factor: ((c,),),
                lagrangian_mixed=lambda x, lam, nu, th, c=factor: ((-c,),),
                inequality=lambda x, th: (-x[0],),
                inequality_jacobian=lambda x, th: ((-1.0,),),
                inequality_theta=lambda x, th: ((0.0,),),
            )
            record = KKTPoint((0.0,), (-3.0,), (), (3.0 * factor,))
            result = kkt_solution_map(problem, record).jvp((1.0,))
            self.assertEqual(result.status, "converged", (factor, result.reason))
            assert_close(self, result.dx, (0,))
            self.assertAlmostEqual(result.dnu[0] / factor, -1.0, places=9)
            weak = kkt_solution_map(problem, KKTPoint((0.0,), (0.0,), (), (0.0,)))
            self.assertEqual(weak.status, "nondifferentiable", factor)

    def test_weak_activity_does_not_claim_a_kink(self):
        """The row g = x - theta is weakly active everywhere; the map is smooth."""
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] - th[0],),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0,),),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,),),
            inequality=lambda x, th: (x[0] - th[0],),
            inequality_jacobian=lambda x, th: ((1.0,),),
            inequality_theta=lambda x, th: ((-1.0,),),
        )
        refused = kkt_solution_map(problem, KKTPoint((2.0,), (2.0,), (), (0.0,)))
        self.assertEqual(refused.status, "nondifferentiable")
        self.assertIn("not certified", refused.reason)
        self.assertNotIn("different one-sided derivatives there and", refused.reason)

    def test_unreliable_inertia_blocks_the_second_order_claim(self):
        """A near-singular Hessian with unreliable inertia is refused by default."""
        eps = 1e-13
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (
                x[0] + (1 - eps) * x[1] - th[0],
                (1 - eps) * x[0] + x[1],
            ),
            lagrangian_hessian=lambda x, lam, nu, th: (
                (1.0, 1 - eps),
                (1 - eps, 1.0),
            ),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,), (0.0,)),
        )
        # Exact solution of H x = (theta, 0).
        theta = 1.0
        det = 1.0 - (1 - eps) ** 2
        point = KKTPoint((theta / det, -(1 - eps) * theta / det), (theta,))
        refused = kkt_solution_map(problem, point)
        self.assertEqual(refused.certificate.inertia_reliable, False)
        self.assertIsNone(refused.certificate.second_order_sufficient)
        self.assertEqual(refused.status, "unsupported", refused.reason)
        self.assertIn("not reliable", refused.reason)
        allowed = kkt_solution_map(problem, point, require_second_order=False)
        self.assertIsNone(allowed.certificate.second_order_sufficient)

    def test_complementarity_is_enforced_against_the_tolerance(self):
        """The record x = 1e-8, nu = 3 + 1e-8, dual scale 1e-6: complementarity 3e-2."""
        record = KKTPoint((1e-8,), (-3.0,), (), (3.0 + 1e-8,))
        refused = kkt_solution_map(bound_problem(), record, dual_scales=(1e-6,))
        self.assertEqual(refused.status, "unsupported")
        self.assertGreater(refused.certificate.complementarity, 1e-2)
        self.assertIn("complementarity", refused.reason)

    def test_bilevel_refuses_a_record_at_another_theta(self):
        """The inner record must be at the requested parameters."""
        outer = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((2.0 / 1.5,), (2.0, 0.5)), True, "converged"
            ),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        result = outer((5.0, 3.0))
        self.assertEqual(result.status, "invalid_structure")
        self.assertIn("requested", result.reason)
        self.assertIsNone(result.gradient)

    def test_nan_goal_in_vjp_is_nonfinite_not_an_exception(self):
        """A NaN goal passed to vjp returns status nonfinite."""
        solution_map = kkt_solution_map(
            ridge_problem(), KKTPoint((4.0 / 3.0,), (2.0, 0.5))
        )
        for kwargs in (
            {"goal_x": (NAN,)},
            {"goal_x": (1.0,), "goal_theta": (0.0, NAN)},
        ):
            result = solution_map.vjp(**kwargs)
            self.assertEqual(result.status, "nonfinite")
            self.assertIsNone(result.gradient)
        with self.assertRaises(SolutionDerivativeInputError):
            solution_map.vjp((1.0, 2.0))

    def test_nonfinite_constraint_callbacks(self):
        """NaN in a constraint value, Jacobian or mixed callback is nonfinite."""
        point = KKTPoint((1.5, 1.5), (3.0,), (-1.5,))
        for field, value in (
            ("equality", lambda x, th: (NAN,)),
            ("equality_jacobian", lambda x, th: ((NAN, 1.0),)),
            ("equality_theta", lambda x, th: ((NAN,),)),
            ("lagrangian_mixed", lambda x, lam, nu, th: ((NAN,), (0.0,))),
        ):
            problem = replace(equality_problem(), **{field: value})
            self.assertEqual(
                kkt_solution_map(problem, point).status, "nonfinite", field
            )

    def test_bilevel_plumbing(self):
        """Scales and tolerance pass through; type errors are invalid_structure."""

        def inner(th):
            return InnerSolution(bound_point(th[0], 1e6), True, "converged")

        def build(**options):
            return BilevelObjective(
                inner,
                bound_problem(1e6),
                lambda p: p.x[0],
                lambda p: ((1.0,), (), (0.0,), (0.0,)),
                **options,
            )

        ok = build(primal_scales=(1.0,), dual_scales=(3e-6,), tolerance=1e-9)((-3.0,))
        self.assertEqual(ok.status, "converged", ok.reason)
        text = BilevelObjective(
            inner,
            bound_problem(1e6),
            lambda p: "oops",
            lambda p: ((1.0,), (), (0.0,), (0.0,)),
        )((-3.0,))
        self.assertEqual(text.status, "invalid_structure")
        short = BilevelObjective(
            inner, bound_problem(1e6), lambda p: 1.0, lambda p: ((1.0,), ())
        )((-3.0,))
        self.assertEqual(short.status, "invalid_structure")
        wrong_length = BilevelObjective(
            inner,
            bound_problem(1e6),
            lambda p: 1.0,
            lambda p: ((1.0, 2.0), (), (0.0,), (0.0,)),
        )((-3.0,))
        self.assertEqual(wrong_length.status, "invalid_structure")

    def test_condition_limit_refuses_an_ill_conditioned_map(self):
        """[[1, 2], [2, 4 + 1e-13]] has a huge condition estimate; the limit refuses."""
        matrix = ((1.0, 2.0), (2.0, 4.0 + 1e-13))
        free = ImplicitSolutionMap(matrix, ((1.0,), (1.0,)))
        self.assertEqual(free.status, "converged")
        self.assertGreater(free.condition_estimate, 1e12)
        limited = ImplicitSolutionMap(matrix, ((1.0,), (1.0,)), max_condition=1e10)
        self.assertEqual(limited.status, "singular")
        self.assertIn("max_condition", limited.reason)
        self.assertIsNone(limited.tangent_vector((1.0,)).dz)
        point = KKTPoint((4.0 / 3.0,), (2.0, 0.5))
        self.assertEqual(
            kkt_solution_map(ridge_problem(), point, max_condition=0.5).status,
            "singular",
        )
        self.assertEqual(
            kkt_solution_map(ridge_problem(), point, max_condition=10.0).status,
            "converged",
        )

    def test_solve_counts_include_refinement_and_separate_the_estimator(self):
        """Solves count every solve with the factors; estimator solves apart."""
        solution_map = ImplicitSolutionMap(
            ((2.0, 1.0), (1.0, 3.0)), ((1.0,), (0.0,)), symmetric=True
        )
        self.assertEqual(solution_map.solves, 0)
        self.assertGreater(solution_map.auxiliary_solves, 0)
        before = solution_map.solves
        solution_map.tangent_vector((1.0,))
        self.assertGreaterEqual(solution_map.solves, before + 1)
        self.assertEqual(solution_map.factorizations, 1)

    def test_adjoint_residual_uses_the_one_norm_of_k(self):
        """A nonsymmetric K with a large first column passes with a correct adjoint."""
        matrix = ((1.0, 0.0), (1e6, 1.0))
        solution_map = ImplicitSolutionMap(matrix, ((1.0,), (0.0,)))
        result = solution_map.adjoint_vector((1.0, 1.0))
        self.assertEqual(result.status, "converged", result.reason)
        self.assertLessEqual(result.certificate.adjoint_residual, 1e-15)

    def test_noise_level_multiplier_does_not_fail_the_stationarity_test(self):
        """Regular point with an equality multiplier of 1e-13 or 2e-9 is accepted.

        ``min (x0 - p)^2 + (x1 - 1)^2`` with ``x0 = 0.4``: ``lambda = 2 (p -
        0.4)``, ``dx/dp = 0``, ``dlambda/dp = 2``. The relative stationarity
        ratio of two noise-level quantities used to refuse it.
        """
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (2 * (x[0] - th[0]), 2 * (x[1] - 1)),
            lagrangian_hessian=lambda x, lam, nu, th: ((2.0, 0.0), (0.0, 2.0)),
            lagrangian_mixed=lambda x, lam, nu, th: ((-2.0,), (0.0,)),
            equality=lambda x, th: (x[0] - 0.4,),
            equality_jacobian=lambda x, th: ((1.0, 0.0),),
            equality_theta=lambda x, th: ((0.0,),),
        )
        for p in (0.4, 0.4 + 1e-9):
            lam = 2 * (p - 0.4)
            record = KKTPoint((0.4 + 3e-14, 1.0 - 3e-14), (p,), (-6.25e-13 + lam,), ())
            solution_map = kkt_solution_map(problem, record)
            self.assertEqual(solution_map.status, "converged", solution_map.reason)
            tangent = solution_map.jvp((1.0,))
            assert_close(self, tangent.dx, (0.0, 0.0), 1e-9)
            assert_close(self, tangent.dlambda, (2.0,), 1e-9)
        # a gradient of ordinary size still gets the relative test
        far = KKTPoint((0.4, 1.0), (0.4,), (5.0,), ())
        self.assertEqual(kkt_solution_map(problem, far).status, "unsupported")


if __name__ == "__main__":
    unittest.main()
