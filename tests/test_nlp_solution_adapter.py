"""Tests of the adapter from a nonlinear-program result to the solution map (ADR-0429).

Expected values come from independent routes: exact ``Fraction`` solves of the
linearized KKT system written here (``math_infra_oracles.solve``), closed forms
derived in the ADR and recomputed here, and ``nlp_kkt_residual`` of the
optimization package for the recomputed KKT record. Re-solves use the
interior-point solver from a fixed cold start.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import replace
from fractions import Fraction as F

import math_infra_oracles as oracles

from uncertis.numerics import (
    NLPGoal,
    ParametricNLP,
    SolutionDerivativeInputError,
    check_parameter_derivatives,
    nlp_solution_map,
    resolve_check,
)
from uncertis.numerics.implicit.nlp_adapter import _Evaluator, _scaled_kkt
from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    minimize_interior_point,
    nlp_kkt_residual,
)


def zero_hessian(n):
    """Return a weighted-Hessian callback of an affine row block."""
    return lambda x, w: tuple((0.0,) * n for _ in range(n))


def solve_ipm(problem, x0, tol=1e-11):
    """Solve from the start ``x0`` with a tight tolerance."""
    return minimize_interior_point(problem, x0, tolerance=tol, max_iterations=300)


# ---------------------------------------------------------------------------
# Problem families
# ---------------------------------------------------------------------------


def family_a() -> ParametricNLP:
    """``min (x - p)^2`` subject to ``x - 1 <= 0``."""

    def build(theta):
        p = theta[0]
        return NonlinearProblem(
            1,
            lambda x: (x[0] - p) ** 2,
            lambda x: (2.0 * (x[0] - p),),
            hessian=lambda x: ((2.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] - 1.0,),
                jacobian=lambda x: ((1.0,),),
                hessian=zero_hessian(1),
            ),
        )

    return ParametricNLP(build, 1, lambda x, th: ((-2.0,),))


def family_b() -> ParametricNLP:
    """MI-25 with the objective ``(x - a)^2 + (y - b)^2``, ``theta = (a, b)``."""

    def build(theta):
        a, b = theta
        return NonlinearProblem(
            2,
            lambda x: (x[0] - a) ** 2 + (x[1] - b) ** 2,
            lambda x: (2.0 * (x[0] - a), 2.0 * (x[1] - b)),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
                jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
                hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
            ),
        )

    return ParametricNLP(build, 2, lambda x, th: ((-2.0, 0.0), (0.0, -2.0)))


Q = ((4, 1, 0), (1, 3, 1), (0, 1, 2))
Q_VEC = (1, -2, 3)
B_MAT = ((1, 2), (0, -1), (3, 1))
A_MAT = ((1, 1, 1), (0, 1, -1))
R_VEC = (1, 2)
C_MAT = ((1, 0), (0, 3))


def family_c() -> ParametricNLP:
    """Equality-constrained quadratic with parameters in the gradient and ``c``."""

    def build(theta):
        lin = [
            Q_VEC[i] + sum(B_MAT[i][k] * theta[k] for k in range(2)) for i in range(3)
        ]

        def grad(x):
            return tuple(
                sum(Q[i][j] * x[j] for j in range(3)) + lin[i] for i in range(3)
            )

        def con(x):
            return tuple(
                sum(A_MAT[r][j] * x[j] for j in range(3))
                - R_VEC[r]
                - sum(C_MAT[r][k] * theta[k] for k in range(2))
                for r in range(2)
            )

        return NonlinearProblem(
            3,
            lambda x: (
                0.5 * sum(x[i] * g for i, g in enumerate(grad(x)))
                + 0.5 * sum(lin[i] * x[i] for i in range(3))
            ),
            grad,
            hessian=lambda x: tuple(tuple(float(v) for v in r) for r in Q),
            equality=ConstraintBlock(
                "equality",
                2,
                con,
                jacobian=lambda x: tuple(tuple(float(v) for v in r) for r in A_MAT),
                hessian=zero_hessian(3),
            ),
        )

    return ParametricNLP(
        build,
        2,
        lambda x, th: tuple(tuple(float(v) for v in r) for r in B_MAT),
        equality_theta=lambda x, th: tuple(tuple(-float(v) for v in r) for r in C_MAT),
    )


def exact_c(theta):
    """Return exact ``(x, lambda, dx, dlambda)`` of family C in Fractions."""
    th = tuple(F(v) for v in theta)
    n, m = 3, 2
    k = [[F(0)] * (n + m) for _ in range(n + m)]
    for i in range(n):
        for j in range(n):
            k[i][j] = F(Q[i][j])
    for r in range(m):
        for j in range(n):
            k[n + r][j] = F(A_MAT[r][j])
            k[j][n + r] = F(A_MAT[r][j])
    kk = tuple(tuple(r) for r in k)
    rhs = tuple(
        [
            -(F(Q_VEC[i]) + sum(F(B_MAT[i][a]) * th[a] for a in range(2)))
            for i in range(n)
        ]
        + [
            F(R_VEC[r]) + sum(F(C_MAT[r][a]) * th[a] for a in range(2))
            for r in range(m)
        ]
    )
    z = oracles.solve(kk, rhs)
    cols = []
    for a in range(2):
        d = tuple(
            [-F(B_MAT[i][a]) for i in range(n)] + [F(C_MAT[r][a]) for r in range(m)]
        )
        cols.append(oracles.solve(kk, d))
    return z[:n], z[n:], cols


def family_d(with_mixed=True) -> ParametricNLP:
    """``min |x|^2 / 2`` subject to ``theta x1 + x2 - 1 = 0``."""

    def build(theta):
        t = theta[0]
        return NonlinearProblem(
            2,
            lambda x: 0.5 * (x[0] ** 2 + x[1] ** 2),
            lambda x: (x[0], x[1]),
            hessian=lambda x: ((1.0, 0.0), (0.0, 1.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (t * x[0] + x[1] - 1.0,),
                jacobian=lambda x: ((t, 1.0),),
                hessian=zero_hessian(2),
            ),
        )

    return ParametricNLP(
        build,
        1,
        lambda x, th: ((0.0,), (0.0,)),
        equality_theta=lambda x, th: ((x[0],),),
        equality_mixed=(lambda x, w, th: ((w[0],), (0.0,))) if with_mixed else None,
    )


def family_e() -> ParametricNLP:
    """``min (x - p)^2`` with the bounds ``0 <= x <= 1`` (no constraint block)."""

    def build(theta):
        p = theta[0]
        return NonlinearProblem(
            1,
            lambda x: (x[0] - p) ** 2,
            lambda x: (2.0 * (x[0] - p),),
            hessian=lambda x: ((2.0,),),
            lower=(0.0,),
            upper=(1.0,),
        )

    return ParametricNLP(build, 1, lambda x, th: ((-2.0,),))


def edge_result(family):
    """Return a solver result of family A at p = 1 (to be edited by a test)."""
    return solve_ipm(family.build((1.0,)), (3.0,))


def adapt(family, theta, x0, **options):
    """Solve and build the map; return ``(map, result)``."""
    result = solve_ipm(family.build(tuple(theta)), x0)
    return nlp_solution_map(family, tuple(theta), result, **options), result


def close(case, got, want, tol=1e-7):
    """Assert two sequences agree entrywise."""
    case.assertEqual(len(got), len(want))
    for a, b in zip(got, want, strict=True):
        case.assertAlmostEqual(a, float(b), delta=tol)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class FixtureTests(unittest.TestCase):
    """Closed forms and exact solves of the linearized KKT systems."""

    def test_weakly_active_inequality_switch(self) -> None:
        """``min (x - p)^2``, ``x <= 1``: dx/dp = 1 below, 0 above, refused at 1."""
        fam = family_a()
        below, _ = adapt(fam, (0.4,), (3.0,))
        self.assertEqual((below.status, below.reason_code), ("converged", "ok"))
        close(self, below.jvp((1.0,)).dx, (1.0,))
        above, res = adapt(fam, (2.5,), (0.0,))
        self.assertEqual(above.status, "converged")
        t = above.jvp((1.0,))
        close(self, t.dx, (0.0,))
        close(self, t.dinequality_multipliers, (2.0,))  # nu = 2 (p - 1)
        close(self, above.vjp(NLPGoal((0.0,), inequality=(1.0,))).gradient, (2.0,))
        close(
            self,
            above.vjp(NLPGoal((1.0,), inequality=(3.0,), theta=(0.5,))).gradient,
            (6.5,),
        )
        self.assertAlmostEqual(res.inequality_multipliers[0], 3.0, delta=1e-6)
        self.assertEqual(above.report.active, ("g[0]",))
        edge, _ = adapt(fam, (1.0,), (3.0,))
        self.assertEqual(edge.status, "nondifferentiable")
        self.assertEqual(edge.reason_code, "weakly_active")
        self.assertEqual(edge.report.weakly_active, ("g[0]",))
        self.assertIsNone(edge.jvp((1.0,)).dx)
        # an exactly weakly active record (x = 1, nu = 0), not a solver output
        exact = replace(edge_result(fam), x=(1.0,), inequality_multipliers=(0.0,))
        pure = nlp_solution_map(fam, (1.0,), exact)
        self.assertEqual(
            (pure.status, pure.reason_code), ("nondifferentiable", "weakly_active")
        )
        self.assertEqual(pure.report.weakly_active, ("g[0]",))
        # a point 1e-3 beyond the switch is far above the margins: regular
        near, _ = adapt(fam, (1.001,), (3.0,))
        self.assertEqual(near.status, "converged")
        close(self, near.jvp((1.0,)).dx, (0.0,))

    def test_mi25_with_parameter_in_the_objective(self) -> None:
        """MI-25 at theta = (2, 0) and (3, 4): projection onto the unit disc."""
        fam = family_b()
        for theta, r in (((2.0, 0.0), F(2)), ((3.0, 4.0), F(5))):
            th = tuple(F(v) for v in theta)
            z = tuple(v / r for v in th)
            nu = r - 1
            # exact solve of the linearized KKT system (independent route)
            h = 2 + 2 * nu
            kk = ((h, F(0), 2 * z[0]), (F(0), h, 2 * z[1]), (2 * z[0], 2 * z[1], F(0)))
            exact = []
            for k in range(2):
                rhs = (F(2) if k == 0 else F(0), F(2) if k == 1 else F(0), F(0))
                exact.append(oracles.solve(kk, rhs))
            # closed form (I - z z') / r and d nu = z
            for k in range(2):
                for i in range(2):
                    clo = ((1 if i == k else 0) - z[i] * z[k]) / r
                    self.assertEqual(exact[k][i], clo)
                self.assertEqual(exact[k][2], z[k])
            m, res = adapt(fam, theta, (0.0, 0.5))
            self.assertEqual(m.status, "converged", m.reason)
            for k in range(2):
                t = m.jvp(tuple(1.0 if i == k else 0.0 for i in range(2)))
                close(self, t.dx, exact[k][:2])
                close(self, t.dinequality_multipliers, (exact[k][2],))
            self.assertAlmostEqual(res.inequality_multipliers[0], float(nu), delta=1e-6)
        self.assertEqual(m.certificate.second_order_sufficient, True)
        self.assertTrue(m.dot_test().status == "converged")

    def test_equality_quadratic_exact_fraction_sensitivity(self) -> None:
        """Family C: dx and dlambda equal the exact solve; four routes agree."""
        fam = family_c()
        theta = (0.5, -1.0)
        m, _ = adapt(fam, theta, (0.0, 0.0, 0.0))
        self.assertEqual(m.status, "converged", m.reason)
        x, lam, cols = exact_c(theta)
        for k in range(2):
            t = m.jvp(tuple(1.0 if i == k else 0.0 for i in range(2)))
            close(self, t.dx, cols[k][:3], 1e-9)
            close(self, t.dequality_multipliers, cols[k][3:], 1e-9)
        want = tuple(tuple(cols[k][i] for k in range(2)) for i in range(3))
        for route in ("jvp", "vjp"):
            jac = m.primal_jacobian(route)
            self.assertEqual(jac.status, "converged")
            self.assertEqual((len(jac.matrix), len(jac.matrix[0])), (3, 2))
            for got, row in zip(jac.matrix, want, strict=True):
                close(self, got, row, 1e-9)
        # goal in the multipliers: Q = 2 lambda_0 - lambda_1, explicit theta term
        adj = m.vjp(NLPGoal((0.0,) * 3, equality=(2.0, -1.0), theta=(0.25, 0.0)))
        for k in range(2):
            want_k = F(2) * cols[k][3] - cols[k][4] + (F(1, 4) if k == 0 else 0)
            self.assertAlmostEqual(adj.gradient[k], float(want_k), delta=1e-9)

    def test_jacobian_that_depends_on_the_parameter(self) -> None:
        """Family D: dx = (1 - t^2, -2 t) / (1 + t^2)^2, dlambda = 2 t / (1 + t^2)^2."""
        t = F(2)
        den = (1 + t * t) ** 2
        want = ((1 - t * t) / den, -2 * t / den)
        self.assertEqual(want, (F(-3, 25), F(-4, 25)))
        # exact KKT solve as the second route
        kk = ((F(1), F(0), t), (F(0), F(1), F(1)), (t, F(1), F(0)))
        x = (t / (1 + t * t), F(1) / (1 + t * t))
        lam = -F(1) / (1 + t * t)
        rhs = (-lam, F(0), -x[0])  # -R_theta, R_theta = (lambda, 0, x1)
        dz = oracles.solve(kk, rhs)
        self.assertEqual(dz[:2], want)
        m, res = adapt(family_d(), (2.0,), (0.0, 0.0))
        self.assertEqual(m.status, "converged", m.reason)
        self.assertAlmostEqual(res.equality_multipliers[0], float(lam), delta=1e-8)
        tan = m.jvp((1.0,))
        close(self, tan.dx, want, 1e-8)
        close(self, tan.dequality_multipliers, (dz[2],), 1e-8)
        self.assertAlmostEqual(dz[2], float(2 * t / den), places=12)

    def test_bound_multipliers_layout(self) -> None:
        """Family E: upper and lower bound multipliers and their derivatives."""
        fam = family_e()
        up, _ = adapt(fam, (3.0,), (0.5,))
        self.assertEqual(up.status, "converged", up.reason)
        t = up.jvp((1.0,))
        close(self, t.dx, (0.0,))
        close(self, t.dupper_multipliers, (2.0,))
        close(self, t.dlower_multipliers, (0.0,))
        self.assertEqual(up.report.active, ("upper[0]",))
        self.assertEqual(up.report.inactive, ("lower[0]",))
        close(self, up.vjp(NLPGoal((0.0,), upper=(1.0,))).gradient, (2.0,))
        close(self, up.vjp(NLPGoal((0.0,), lower=(1.0,))).gradient, (0.0,))
        lo, _ = adapt(fam, (-1.0,), (0.5,))
        t = lo.jvp((1.0,))
        close(self, t.dlower_multipliers, (-2.0,))
        close(self, t.dupper_multipliers, (0.0,))
        close(self, lo.vjp(NLPGoal((0.0,), lower=(1.0,))).gradient, (-2.0,))
        mid, _ = adapt(fam, (0.5,), (0.2,))
        close(self, mid.jvp((1.0,)).dx, (1.0,))
        weak, _ = adapt(fam, (1.0,), (0.5,))
        self.assertEqual(weak.reason_code, "weakly_active")
        self.assertEqual(weak.report.weakly_active, ("upper[0]",))


# ---------------------------------------------------------------------------
# Batched directions and counts
# ---------------------------------------------------------------------------


class BatchedTests(unittest.TestCase):
    """One factorization, column-by-column equality, counts apart from evaluations."""

    def test_batched_equals_single_solves_with_one_factorization(self) -> None:
        """jvp_many and vjp_many equal fresh single maps; counts are as stated."""
        fam = family_c()
        theta = (0.5, -1.0)
        m, res = adapt(fam, theta, (0.0, 0.0, 0.0))
        before = m.counts
        self.assertEqual(before.factorizations, 1)
        self.assertGreater(before.evaluations, 0)
        dirs = [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (-2.0, 0.5), (0.3, 0.7)]
        batch = m.jvp_many(dirs)
        self.assertEqual(batch.status, "converged")
        self.assertEqual(batch.factorizations, 0)
        after = m.counts
        self.assertEqual(after.factorizations, 1)
        self.assertEqual(after.evaluations, before.evaluations)
        self.assertEqual(after.solves - before.solves, batch.solves)
        self.assertGreaterEqual(batch.solves, len(dirs))
        per_solve = 0
        total_fact = 0
        for d, got in zip(dirs, batch.tangents, strict=True):
            single, _ = adapt(fam, theta, (0.0, 0.0, 0.0))
            s0 = single.counts.solves
            one = single.jvp(d)
            per_solve += single.counts.solves - s0
            total_fact += single.counts.factorizations
            self.assertEqual(one.dx, got.dx)
            self.assertEqual(one.dequality_multipliers, got.dequality_multipliers)
        self.assertEqual(per_solve, batch.solves)
        self.assertEqual(total_fact, len(dirs))  # naive: one per direction
        goals = [
            NLPGoal((1.0, 0.0, 0.0)),
            NLPGoal((0.0, 1.0, 2.0), equality=(1.0, 0.0)),
        ]
        adj = m.vjp_many(goals)
        self.assertEqual((adj.status, adj.factorizations), ("converged", 0))
        self.assertEqual(m.counts.factorizations, 1)
        self.assertEqual(m.counts.evaluations, before.evaluations)
        for g, got in zip(goals, adj.adjoints, strict=True):
            self.assertEqual(m.vjp(g).gradient, got.gradient)

    def test_refused_map_does_nothing(self) -> None:
        """A refused map answers every batch with its refusal and no solve."""
        m, _ = adapt(family_a(), (1.0,), (3.0,))
        batch = m.jvp_many([(1.0,), (2.0,)])
        self.assertEqual(batch.status, "nondifferentiable")
        self.assertEqual((batch.factorizations, batch.solves), (0, 0))
        self.assertEqual(m.vjp_many([NLPGoal((1.0,))]).status, "nondifferentiable")
        self.assertEqual(m.primal_jacobian("vjp").status, "nondifferentiable")
        with self.assertRaises(SolutionDerivativeInputError):
            m.jvp((1.0, 2.0))
        good, _ = adapt(family_a(), (0.4,), (3.0,))
        with self.assertRaises(SolutionDerivativeInputError):
            good.jvp((1.0, 2.0))
        with self.assertRaises(SolutionDerivativeInputError):
            good.vjp(NLPGoal((1.0, 2.0)))
        with self.assertRaises(SolutionDerivativeInputError):
            good.primal_jacobian("nope")


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


class GateTests(unittest.TestCase):
    """Every refusal has a named reason and a status of the common list."""

    def setUp(self) -> None:
        """Build one good result of family B."""
        self.fam = family_b()
        self.theta = (3.0, 4.0)
        self.result = solve_ipm(self.fam.build(self.theta), (0.0, 0.5))

    def test_good_result_passes(self) -> None:
        """The unmodified result is accepted."""
        m = nlp_solution_map(self.fam, self.theta, self.result)
        self.assertEqual((m.status, m.reason_code), ("converged", "ok"))

    def test_not_converged(self) -> None:
        """A solver status other than converged is propagated, never success."""
        for status in ("max_iterations", "stagnation", "budget_exhausted"):
            r = replace(self.result, status=status, converged=False)
            m = nlp_solution_map(self.fam, self.theta, r)
            self.assertEqual((m.status, m.reason_code), (status, "not_converged"))
            self.assertIsNone(m.jvp((1.0, 0.0)).dx)
        r = replace(self.result, converged=False)
        m = nlp_solution_map(self.fam, self.theta, r)
        self.assertEqual(
            (m.status, m.reason_code), ("invalid_structure", "not_converged")
        )

    def test_kkt_residual(self) -> None:
        """A point off the solution by 1e-3 fails the recomputed residual."""
        x = (self.result.x[0] + 1e-3, self.result.x[1])
        m = nlp_solution_map(self.fam, self.theta, replace(self.result, x=x))
        self.assertEqual((m.status, m.reason_code), ("unsupported", "kkt_residual"))
        self.assertGreater(m.report.kkt.max_scaled, 1e-6)
        # the stated threshold decides: a loose one accepts the same record
        loose = nlp_solution_map(
            self.fam, self.theta, replace(self.result, x=x), kkt_threshold=1e-1
        )
        # the recomputed gate passes, and the map still refuses the point: its
        # constraint is violated by 1e-3 (classification of the rows)
        self.assertEqual(
            (loose.status, loose.reason_code),
            ("invalid_structure", "map_invalid_structure"),
        )

    def test_multiplier_sign(self) -> None:
        """A negative inequality multiplier is refused before the residual."""
        r = replace(self.result, inequality_multipliers=(-0.5,))
        m = nlp_solution_map(self.fam, self.theta, r)
        self.assertEqual(
            (m.status, m.reason_code), ("invalid_structure", "multiplier_sign")
        )
        self.assertLess(m.report.min_scaled_multiplier, 0.0)

    def test_nonfinite(self) -> None:
        """NaN in the result and NaN or domain errors in callbacks never succeed."""
        r = replace(self.result, x=(math.nan, 0.0))
        m = nlp_solution_map(self.fam, self.theta, r)
        self.assertEqual((m.status, m.reason_code), ("nonfinite", "nonfinite_result"))
        bad = replace(
            self.fam, gradient_theta=lambda x, th: ((math.nan, 0.0), (0.0, 0.0))
        )
        m = nlp_solution_map(bad, self.theta, self.result)
        self.assertEqual((m.status, m.reason_code), ("nonfinite", "nonfinite_products"))

        def raising(x, th):
            raise ValueError("outside the domain")

        m = nlp_solution_map(
            replace(self.fam, gradient_theta=raising), self.theta, self.result
        )
        self.assertEqual((m.status, m.reason_code), ("nonfinite", "nonfinite_products"))
        # a problem whose own gradient is NaN at the result
        base = self.fam.build

        def nan_build(theta):
            p = base(theta)
            return replace(p, gradient=lambda x: (math.nan, 0.0))

        m = nlp_solution_map(
            replace(self.fam, build=nan_build), self.theta, self.result
        )
        self.assertEqual((m.status, m.reason_code), ("nonfinite", "nonfinite_products"))

    def test_no_exact_hessian(self) -> None:
        """Without the exact Lagrangian Hessian the derivative is not approximated."""
        base = self.fam.build
        fam = replace(self.fam, build=lambda th: replace(base(th), hessian=None))
        m = nlp_solution_map(fam, self.theta, self.result)
        self.assertEqual((m.status, m.reason_code), ("unsupported", "no_exact_hessian"))

    def test_second_order_and_input_errors(self) -> None:
        """A saddle is refused by the map; malformed arguments raise."""
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(self.fam, (1.0,), self.result)
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(self.fam, self.theta, self.result, kkt_threshold=-1.0)

        def build(theta):
            return NonlinearProblem(
                1,
                lambda x: -(x[0] ** 2) / 2 + theta[0] * x[0],
                lambda x: (-x[0] + theta[0],),
                hessian=lambda x: ((-1.0,),),
                lower=(-5.0,),
                upper=(5.0,),
            )

        fam = ParametricNLP(build, 1, lambda x, th: ((1.0,),))
        res = solve_ipm(build((0.0,)), (0.0,))
        res = replace(res, status="converged", converged=True, x=(0.0,))
        m = nlp_solution_map(fam, (0.0,), res)
        self.assertEqual(m.status, "unsupported")
        self.assertEqual(m.reason_code, "map_unsupported")

    def test_recomputed_residual_matches_the_optimization_package(self) -> None:
        """The record equals nlp_kkt_residual, also with row-norm scaling."""
        for scaling in ("none", "row_norm"):
            r = minimize_interior_point(
                self.fam.build(self.theta),
                (0.0, 0.5),
                tolerance=1e-10,
                constraint_scaling=scaling,
            )
            m = nlp_solution_map(self.fam, self.theta, r)
            ref = nlp_kkt_residual(
                self.fam.build(self.theta),
                r.x,
                r.equality_multipliers,
                r.inequality_multipliers,
                r.lower_multipliers,
                r.upper_multipliers,
                r.equality_scales,
                r.inequality_scales,
            )
            rec = m.report.kkt
            for a, b in (
                (rec.stationarity, ref.stationarity),
                (rec.scaled_stationarity, ref.scaled_stationarity),
                (rec.scaled_stationarity_relative, ref.scaled_stationarity_relative),
                (rec.scaled_equality, ref.scaled_equality),
                (rec.scaled_inequality, ref.scaled_inequality),
                (rec.scaled_dual_sign, ref.scaled_dual_sign),
                (rec.scaled_complementarity, ref.scaled_complementarity),
                (rec.max_scaled, ref.max_scaled),
            ):
                self.assertAlmostEqual(a, b, delta=1e-12 + 1e-9 * abs(b))
            self.assertEqual(m.status, "converged", (scaling, m.reason))
            close(self, m.jvp((1.0, 0.0)).dx, (16 / 125, -12 / 125))

    def test_singular_map_is_refused_with_the_map_status(self) -> None:
        """Dependent equality rows: the KKT matrix is singular, status singular."""

        def build(theta):
            return NonlinearProblem(
                2,
                lambda x: x[0] ** 2 + x[1] ** 2,
                lambda x: (2 * x[0], 2 * x[1]),
                hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
                equality=ConstraintBlock(
                    "equality",
                    2,
                    lambda x: (x[0] + x[1] - theta[0], x[0] + x[1] - theta[0]),
                    jacobian=lambda x: ((1.0, 1.0), (1.0, 1.0)),
                    hessian=zero_hessian(2),
                ),
            )

        fam = ParametricNLP(
            build,
            1,
            lambda x, th: ((0.0,), (0.0,)),
            equality_theta=lambda x, th: ((-1.0,), (-1.0,)),
        )
        res = replace(
            solve_ipm(build((1.0,)), (0.0, 0.0)),
            x=(0.5, 0.5),
            equality_multipliers=(-0.5, -0.5),
            status="converged",
            converged=True,
        )
        m = nlp_solution_map(fam, (1.0,), res)
        self.assertEqual(m.status, "singular")
        self.assertEqual(m.reason_code, "map_singular")
        self.assertIsNone(m.jvp((1.0,)).dx)


# ---------------------------------------------------------------------------
# Callback check and re-solve check
# ---------------------------------------------------------------------------


class ResolveTests(unittest.TestCase):
    """Parameter-callback check and cold-start re-solve study."""

    def test_parameter_callbacks_are_checked(self) -> None:
        """A missing mixed term and a wrong sign are detected, correct data pass."""
        good = check_parameter_derivatives(family_d(), (2.0,), (0.4, 0.2), (-0.2,), ())
        self.assertTrue(good.ok, good)
        bad = check_parameter_derivatives(
            family_d(with_mixed=False), (2.0,), (0.4, 0.2), (-0.2,), ()
        )
        self.assertFalse(bad.ok)
        self.assertGreater(bad.lagrangian_error, 0.05)
        self.assertLess(bad.gradient_error, 1e-6)
        wrong = replace(
            family_b(), gradient_theta=lambda x, th: ((2.0, 0.0), (0.0, -2.0))
        )
        self.assertGreater(
            check_parameter_derivatives(
                wrong, (3.0, 4.0), (0.6, 0.8), (), (1.0,)
            ).gradient_error,
            0.1,
        )
        self.assertTrue(
            check_parameter_derivatives(
                family_c(), (0.5, -1.0), (0.1, 0.2, 0.3), (0.0, 0.0), ()
            ).ok
        )

    def test_resolve_check_cold_start_and_branch(self) -> None:
        """MI-25 family: re-solves from one cold start agree on a plateau."""
        fam = family_b()
        theta = (3.0, 4.0)
        m, _ = adapt(fam, theta, (0.0, 0.5))
        starts = []

        def solver(problem, start):
            starts.append(tuple(start))
            return solve_ipm(problem, start, 1e-12)

        steps = (1e-1, 1e-2, 1e-3, 1e-4)
        check = resolve_check(
            m, fam, theta, solver, (0.0, 0.5), (1.0, -0.5), steps=steps, tolerance=1e-5
        )
        self.assertEqual(check.status, "converged", check.reason)
        self.assertEqual(check.resolves, 2 * len(steps) + 1)
        self.assertEqual(set(starts), {(0.0, 0.5)})
        self.assertTrue(check.branch_consistent)
        self.assertEqual(check.base_branch, ("a:g[0]",))
        self.assertLess(check.study.best_error, 1e-5)
        self.assertIn(check.study.best_step, steps)

    def test_resolve_check_detects_a_wrong_derivative(self) -> None:
        """Without the mixed term the implicit derivative is wrong: breakdown."""
        fam = family_d(with_mixed=False)
        m, _ = adapt(fam, (2.0,), (0.0, 0.0))
        self.assertEqual(m.status, "converged")
        good_fam = family_d()
        check = resolve_check(
            m,
            fam,
            (2.0,),
            lambda p, s: solve_ipm(p, s, 1e-12),
            (0.0, 0.0),
            (1.0,),
            steps=(1e-2, 1e-3, 1e-4),
        )
        self.assertEqual(check.status, "breakdown")
        m2, _ = adapt(good_fam, (2.0,), (0.0, 0.0))
        ok = resolve_check(
            m2,
            good_fam,
            (2.0,),
            lambda p, s: solve_ipm(p, s, 1e-12),
            (0.0, 0.0),
            (1.0,),
            steps=(1e-2, 1e-3, 1e-4),
        )
        self.assertEqual(ok.status, "converged", ok.reason)

    def test_resolve_check_excludes_a_branch_change(self) -> None:
        """Near the switch the large steps change the active set and are excluded."""
        fam = family_a()
        m, _ = adapt(fam, (1.05,), (3.0,))
        self.assertEqual(m.status, "converged")
        check = resolve_check(
            m,
            fam,
            (1.05,),
            lambda p, s: solve_ipm(p, s, 1e-12),
            (3.0,),
            (1.0,),
            steps=(1.0, 1e-1, 1e-2, 1e-3),
        )
        self.assertFalse(check.branch_consistent)
        self.assertFalse(check.study.rows[0].accepted)
        self.assertTrue(check.study.rows[-1].accepted)
        self.assertEqual(check.status, "converged", check.reason)
        refused, _ = adapt(fam, (1.0,), (3.0,))
        out = resolve_check(
            refused, fam, (1.0,), lambda p, s: solve_ipm(p, s), (3.0,), (1.0,)
        )
        self.assertEqual((out.status, out.resolves), ("nondifferentiable", 0))


# ---------------------------------------------------------------------------
# Review fixes: families G (all row kinds, scales) and H (inequality in theta)
# ---------------------------------------------------------------------------


def family_g(rhs=1.2) -> ParametricNLP:
    """Equality (scale 0.5), inequality (scale 4), mixed bounds, scaled variables."""
    inf = math.inf

    def build(th):
        a, b = th
        return NonlinearProblem(
            3,
            lambda x: (
                (x[0] - a) ** 2
                + 2 * (x[1] - b) ** 2
                + (x[2] - 1) ** 2
                + 0.5 * x[0] * x[1]
            ),
            lambda x: (
                2 * (x[0] - a) + 0.5 * x[1],
                4 * (x[1] - b) + 0.5 * x[0],
                2 * (x[2] - 1),
            ),
            hessian=lambda x: ((2.0, 0.5, 0.0), (0.5, 4.0, 0.0), (0.0, 0.0, 2.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (x[0] + x[1] + x[2] - rhs,),
                jacobian=lambda x: ((1.0, 1.0, 1.0),),
                hessian=zero_hessian(3),
                scale=(0.5,),
            ),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + x[1] ** 2 - 1,),
                jacobian=lambda x: ((2 * x[0], 2 * x[1], 0.0),),
                hessian=lambda x, w: (
                    (2 * w[0], 0.0, 0.0),
                    (0.0, 2 * w[0], 0.0),
                    (0.0, 0.0, 0.0),
                ),
                scale=(4.0,),
            ),
            lower=(-10.0, -inf, -10.0),
            upper=(10.0, 10.0, 0.5),
            variable_scale=(2.0, 0.5, 1.0),
            objective_scale=3.0,
        )

    return ParametricNLP(build, 2, lambda x, th: ((-2.0, 0.0), (0.0, -4.0), (0.0, 0.0)))


def family_h() -> ParametricNLP:
    """``f = (x0-2)^2 + (x1-1)^2``, ``g = x0^2 + s x1^2 - 1 - s / 10``, theta = (s,)."""

    def build(th):
        s_ = th[0]
        return NonlinearProblem(
            2,
            lambda x: (x[0] - 2) ** 2 + (x[1] - 1) ** 2,
            lambda x: (2 * (x[0] - 2), 2 * (x[1] - 1)),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + s_ * x[1] ** 2 - 1 - s_ / 10,),
                jacobian=lambda x: ((2 * x[0], 2 * s_ * x[1]),),
                hessian=lambda x, w: ((2 * w[0], 0.0), (0.0, 2 * s_ * w[0])),
            ),
        )

    return ParametricNLP(
        build,
        1,
        lambda x, th: ((0.0,), (0.0,)),
        inequality_theta=lambda x, th: ((x[1] ** 2 - 0.1,),),
        inequality_mixed=lambda x, w, th: ((0.0,), (2 * x[1] * w[0],)),
    )


class _Protocol:
    """A protocol-only problem: any object with the attributes is accepted."""

    def __init__(self, problem, lower, upper):
        self._p = problem
        self.lower = lower
        self.upper = upper

    def __getattr__(self, name):
        return getattr(self._p, name)


class ReviewFixTests(unittest.TestCase):
    """Defects D1 to D4 of the review and the widened comparisons."""

    def test_tiny_equality_multiplier_is_regular(self) -> None:
        """D1: lambda = 2 (p - 0.4) of 1e-13 and 2e-9 is not a stationarity failure."""

        def build(th):
            p = th[0]
            return NonlinearProblem(
                2,
                lambda x: (x[0] - p) ** 2 + (x[1] - 1) ** 2,
                lambda x: (2 * (x[0] - p), 2 * (x[1] - 1)),
                hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
                equality=ConstraintBlock(
                    "equality",
                    1,
                    lambda x: (x[0] - 0.4,),
                    jacobian=lambda x: ((1.0, 0.0),),
                    hessian=zero_hessian(2),
                ),
                inequality=ConstraintBlock(
                    "inequality",
                    1,
                    lambda x: (x[0] + x[1] - 3.0,),
                    jacobian=lambda x: ((1.0, 1.0),),
                    hessian=zero_hessian(2),
                ),
            )

        fam = ParametricNLP(build, 1, lambda x, th: ((-2.0,), (0.0,)))
        for p in (0.4, 0.4 + 1e-9, 0.41):
            m, res = adapt(fam, (p,), (0.0, 0.0))
            self.assertEqual(m.status, "converged", (p, m.reason))
            t = m.jvp((1.0,))
            close(self, t.dx, (0.0, 0.0), 1e-6)
            close(self, t.dequality_multipliers, (2.0,), 1e-6)  # lambda = 2 (p - 0.4)

    def test_single_margin_tolerance(self) -> None:
        """D2: one threshold for both margins; the effective rule is stated."""
        fam = family_a()
        p = 1.0 + 2e-7
        res = replace(edge_result(fam), x=(1.0,), inequality_multipliers=(4e-7,))
        loose = nlp_solution_map(fam, (p,), res)
        self.assertEqual(
            (loose.status, loose.reason_code), ("nondifferentiable", "weakly_active")
        )
        tight = nlp_solution_map(fam, (p,), res, margin_tolerance=1e-8)
        self.assertEqual(tight.status, "converged", tight.reason)
        self.assertEqual(tight.report.active, ("g[0]",))
        close(self, tight.jvp((1.0,)).dx, (0.0,))
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(fam, (p,), res, margin_tolerance=0.0)

    def test_one_sided_bounds_of_a_protocol_problem(self) -> None:
        """D3: each side is normalised on its own; wrong length raises."""
        fam = family_e()
        base = fam.build

        def build(th):
            return _Protocol(base(th), (0.0,), None)

        one_sided = replace(fam, build=build)
        res = replace(
            solve_ipm(base((0.0,)), (0.5,)),
            x=(0.0,),
            inequality_scales=(),
            lower_multipliers=(0.0,),
            upper_multipliers=(0.0,),
        )
        weak = nlp_solution_map(one_sided, (0.0,), res)
        self.assertEqual(
            (weak.status, weak.reason_code), ("nondifferentiable", "weakly_active")
        )
        self.assertEqual(weak.report.weakly_active, ("lower[0]",))
        res = replace(
            solve_ipm(base((-1.0,)), (0.5,)),
            x=(0.0,),
            inequality_scales=(),
            lower_multipliers=(2.0,),
            upper_multipliers=(0.0,),
        )
        act = nlp_solution_map(one_sided, (-1.0,), res)
        self.assertEqual(act.status, "converged", act.reason)
        close(self, act.jvp((1.0,)).dlower_multipliers, (-2.0,))
        bad = replace(fam, build=lambda th: _Protocol(base(th), (0.0, 0.0), None))
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(bad, (0.0,), res)

    def test_result_scales_of_the_wrong_length_raise(self) -> None:
        """D4: empty scales mean defaults, any other wrong length is an error."""
        fam = family_a()
        res = solve_ipm(fam.build((0.4,)), (3.0,))
        ok = nlp_solution_map(fam, (0.4,), replace(res, inequality_scales=()))
        self.assertEqual(ok.status, "converged")
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(fam, (0.4,), replace(res, inequality_scales=(1.0, 7.0)))
        with self.assertRaises(SolutionDerivativeInputError):
            nlp_solution_map(fam, (0.4,), replace(res, equality_scales=(1.0,)))

    def test_sign_gate_precedes_the_callbacks(self) -> None:
        """The gate order: a negative multiplier wins over a NaN parameter callback."""
        fam = family_b()
        res = solve_ipm(fam.build((3.0, 4.0)), (0.0, 0.5))
        bad = replace(fam, gradient_theta=lambda x, th: ((math.nan, 0.0), (0.0, 0.0)))
        m = nlp_solution_map(
            bad, (3.0, 4.0), replace(res, inequality_multipliers=(-0.5,))
        )
        self.assertEqual(m.reason_code, "multiplier_sign")

    def test_residual_matches_for_all_row_kinds_and_scales(self) -> None:
        """Equality rows, both bound sides, all scales, both scaling modes."""
        for rhs, th in ((1.2, (3.0, 1.0)), (1.2, (0.5, 0.2))):
            fam = family_g(rhs)
            for scaling in ("none", "row_norm"):
                r = minimize_interior_point(
                    fam.build(th),
                    (0.0, 0.0, 0.0),
                    tolerance=1e-11,
                    constraint_scaling=scaling,
                    max_iterations=300,
                )
                self.assertEqual(r.status, "converged")
                m = nlp_solution_map(fam, th, r)
                self.assertEqual(m.status, "converged", (th, scaling, m.reason))
                self.assertEqual(m.report.kkt.max_scaled, r.kkt.max_scaled)
                # a point away from the solution: O(1) residuals on every row kind
                x = (r.x[0] + 0.3, r.x[1] - 0.2, r.x[2] + 0.4)
                lam = tuple(v + 0.7 for v in r.equality_multipliers)
                nu_user = tuple(v + 0.5 for v in r.inequality_multipliers)
                lo = (0.4, 0.0, 0.9)
                up = (0.2, 0.6, 0.3)
                ref = nlp_kkt_residual(
                    fam.build(th),
                    x,
                    lam,
                    nu_user,
                    lo,
                    up,
                    r.equality_scales,
                    r.inequality_scales,
                )
                ev = _Evaluator(fam.build(th))
                nu = ev.stack(nu_user, lo, up)
                rec = _scaled_kkt(
                    ev, x, lam, nu, tuple(r.equality_scales), tuple(r.inequality_scales)
                )[0]
                for name in (
                    "stationarity",
                    "equality_violation",
                    "inequality_violation",
                    "dual_sign_violation",
                    "complementarity",
                    "scaled_stationarity",
                    "scaled_stationarity_relative",
                    "scaled_equality",
                    "scaled_inequality",
                    "scaled_dual_sign",
                    "scaled_complementarity",
                ):
                    self.assertAlmostEqual(
                        getattr(rec, name),
                        getattr(ref, name),
                        delta=1e-12 * max(1.0, abs(getattr(ref, name))),
                        msg=(th, scaling, name),
                    )
                self.assertGreater(rec.scaled_equality, 1e-3)
                self.assertGreater(rec.scaled_complementarity, 1e-3)

    def test_inequality_callbacks_are_checked(self) -> None:
        """A wrong inequality_theta and a wrong inequality_mixed are detected."""
        fam = family_h()
        args = ((1.5,), (0.7, 0.4), (), (0.8,))
        self.assertTrue(check_parameter_derivatives(fam, *args).ok)
        wrong_theta = replace(
            fam, inequality_theta=lambda x, th: ((-(x[1] ** 2) + 0.1,),)
        )
        chk = check_parameter_derivatives(wrong_theta, *args)
        self.assertFalse(chk.ok)
        self.assertGreater(chk.inequality_error, 0.1)
        no_mixed = replace(fam, inequality_mixed=None)
        chk = check_parameter_derivatives(no_mixed, *args)
        self.assertFalse(chk.ok)
        self.assertGreater(chk.lagrangian_error, 0.1)
        self.assertLess(chk.inequality_error, 1e-6)

    def test_batched_with_inequality_and_bound_rows(self) -> None:
        """jvp_many and vjp_many on family G (upper bound active): layout and counts."""
        fam = family_g(1.2)
        th = (0.5, 0.2)
        m, _ = adapt(fam, th, (0.0, 0.0, 0.0))
        self.assertEqual(m.status, "converged", m.reason)
        self.assertEqual(m.report.active, ("upper[2]",))
        before = m.counts
        dirs = [(1.0, 0.0), (0.0, 1.0), (1.0, -2.0)]
        batch = m.jvp_many(dirs)
        self.assertEqual((batch.status, batch.factorizations), ("converged", 0))
        for d, t in zip(dirs, batch.tangents, strict=True):
            single, _ = adapt(fam, th, (0.0, 0.0, 0.0))
            one = single.jvp(d)
            self.assertEqual(one.dx, t.dx)
            self.assertEqual(one.dupper_multipliers, t.dupper_multipliers)
            self.assertEqual(one.dinequality_multipliers, t.dinequality_multipliers)
            self.assertEqual(t.dlower_multipliers, (0.0, 0.0, 0.0))
            self.assertEqual(t.dinequality_multipliers, (0.0,))
        self.assertTrue(
            any(abs(t.dupper_multipliers[2]) > 1e-3 for t in batch.tangents)
        )
        goals = [NLPGoal((0.0,) * 3, upper=(0.0, 0.0, 1.0)), NLPGoal((1.0, 0.0, 0.0))]
        adj = m.vjp_many(goals)
        self.assertEqual((adj.status, adj.factorizations), ("converged", 0))
        # the upper-multiplier goal gives the dupper[2] column of the tangents
        for k, d in enumerate(((1.0, 0.0), (0.0, 1.0))):
            t = m.jvp(d)
            self.assertAlmostEqual(
                adj.adjoints[0].gradient[k], t.dupper_multipliers[2], places=9
            )
            self.assertAlmostEqual(adj.adjoints[1].gradient[k], t.dx[0], places=9)
        for route in ("jvp", "vjp"):
            j = m.primal_jacobian(route)
            self.assertEqual((len(j.matrix), len(j.matrix[0])), (3, 2))
        self.assertEqual(m.counts.factorizations, 1)
        self.assertEqual(m.counts.evaluations, before.evaluations)
        self.assertEqual(m.dot_test().status, "converged")


if __name__ == "__main__":
    unittest.main()
