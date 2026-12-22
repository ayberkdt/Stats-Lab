"""Tests of the nonlinear-programming model and the interior-point method (ADR-0421).

Fixtures MI-23 to MI-30 of the mathematical-infrastructure specification.
Every expected value comes from an independent route: closed forms derived in
the ADR and checked here in exact ``Fraction`` arithmetic (the exact point is
substituted into the KKT conditions), an enumeration of all active sets of
small convex quadratic programs in ``Fraction`` (KKT systems solved by exact
elimination), an exact Farkas check of a certificate, or a KKT residual that
is recomputed in this file from the returned point and multipliers. Nothing
is taken from the modules under test, except where a test says that it checks
the module's own record against the independent one.
"""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
from fractions import Fraction

import math_infra_oracles as oracles

from uncertis.numerics.optimize import (
    ConstraintBlock,
    NonlinearProblem,
    check_problem_derivatives,
    minimize_interior_point,
    nlp_kkt_residual,
)
from uncertis.numerics.optimize.constrained.interior_point import _verify_certificate
from uncertis.numerics.optimize.constrained.nlp import (
    CountedProblem,
    NLPEvaluationError,
)

F = Fraction
TOL = 1e-8


# ---------------------------------------------------------------------------
# Problem builders (data of the fixtures)
# ---------------------------------------------------------------------------


def zero_hessian(n: int):
    """Return a Hessian callback of weighted curvature zero (affine rows)."""
    return lambda x, w: tuple((0.0,) * n for _ in range(n))


def mi23() -> NonlinearProblem:
    """MI-23: min (x - 2)^2 subject to x - 1 <= 0."""
    return NonlinearProblem(
        1,
        lambda x: (x[0] - 2.0) ** 2,
        lambda x: (2.0 * (x[0] - 2.0),),
        hessian=lambda x: ((2.0,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 1.0,),
            jacobian=lambda x: ((1.0,),),
            hessian=zero_hessian(1),
            linear=True,
        ),
    )


def mi24() -> NonlinearProblem:
    """MI-24: min x^2 + y^2 subject to x + y - 1 = 0."""
    return NonlinearProblem(
        2,
        lambda x: x[0] ** 2 + x[1] ** 2,
        lambda x: (2.0 * x[0], 2.0 * x[1]),
        hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] + x[1] - 1.0,),
            jacobian=lambda x: ((1.0, 1.0),),
            hessian=zero_hessian(2),
            linear=True,
        ),
    )


def mi25() -> NonlinearProblem:
    """MI-25: min (x - 2)^2 + y^2 subject to x^2 + y^2 - 1 <= 0."""
    return NonlinearProblem(
        2,
        lambda x: (x[0] - 2.0) ** 2 + x[1] ** 2,
        lambda x: (2.0 * (x[0] - 2.0), 2.0 * x[1]),
        hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
            hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
        ),
    )


def mi26() -> NonlinearProblem:
    """MI-26: min x^2 subject to x^2 - 1 = 0."""
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2 - 1.0,),
            jacobian=lambda x: ((2.0 * x[0],),),
            hessian=lambda x, w: ((2.0 * w[0],),),
        ),
    )


def mi27() -> NonlinearProblem:
    """MI-27: min x^2 subject to 1 - x <= 0 and x <= 0 (infeasible)."""
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        inequality=ConstraintBlock(
            "inequality",
            2,
            lambda x: (1.0 - x[0], x[0]),
            jacobian=lambda x: ((-1.0,), (1.0,)),
            hessian=zero_hessian(1),
            linear=True,
        ),
    )


def mi28() -> NonlinearProblem:
    """MI-28: min x^2 subject to x^2 = 0 (singular Jacobian at the solution)."""
    return NonlinearProblem(
        1,
        lambda x: x[0] ** 2,
        lambda x: (2.0 * x[0],),
        hessian=lambda x: ((2.0,),),
        equality=ConstraintBlock(
            "equality",
            1,
            lambda x: (x[0] ** 2,),
            jacobian=lambda x: ((2.0 * x[0],),),
            hessian=lambda x, w: ((2.0 * w[0],),),
        ),
    )


def mi29(bound_as_row: bool = True) -> NonlinearProblem:
    """MI-29: min -log x on 0 < x <= 2 (the domain of the objective is x > 0)."""
    kwargs: dict = {}
    if bound_as_row:
        kwargs["inequality"] = ConstraintBlock(
            "inequality",
            1,
            lambda x: (x[0] - 2.0,),
            jacobian=lambda x: ((1.0,),),
            hessian=zero_hessian(1),
            linear=True,
        )
    else:
        kwargs["upper"] = (2.0,)
    return NonlinearProblem(
        1,
        lambda x: -math.log(x[0]),
        lambda x: (-1.0 / x[0],),
        hessian=lambda x: ((1.0 / x[0] ** 2,),),
        **kwargs,
    )


def mi30(scale: float = 1.0) -> NonlinearProblem:
    """MI-30: redundant equalities, a weakly active bound, rows scaled by ``scale``.

    The data of the oracle ``mi_30``: min x1^2 / 2 + (x2 - 1)^2 / 2 subject to
    x1 + x2 = 1 (twice, the second row multiplied by ``scale``) and x1 >= 0.
    The unconstrained minimizer, (0, 1), is feasible and sits on the bound with
    a zero multiplier.
    """
    return NonlinearProblem(
        2,
        lambda x: 0.5 * x[0] ** 2 + 0.5 * (x[1] - 1.0) ** 2,
        lambda x: (x[0], x[1] - 1.0),
        hessian=lambda x: ((1.0, 0.0), (0.0, 1.0)),
        equality=ConstraintBlock(
            "equality",
            2,
            lambda x: (x[0] + x[1] - 1.0, scale * (x[0] + x[1] - 1.0)),
            jacobian=lambda x: ((1.0, 1.0), (scale, scale)),
            hessian=zero_hessian(2),
            linear=True,
        ),
        lower=(0.0, -math.inf),
    )


def tiny_row(scale: float) -> NonlinearProblem:
    """Min x subject to scale * (1 - x) <= 0: the solution x = 1, nu = 1 / scale."""
    return NonlinearProblem(
        1,
        lambda x: x[0],
        lambda x: (1.0,),
        hessian=lambda x: ((0.0,),),
        inequality=ConstraintBlock(
            "inequality",
            1,
            lambda x: (scale * (1.0 - x[0]),),
            jacobian=lambda x: ((-scale,),),
            hessian=zero_hessian(1),
            linear=True,
        ),
    )


# ---------------------------------------------------------------------------
# Independent oracles
# ---------------------------------------------------------------------------


def exact_solve(
    matrix: list[list[Fraction]], rhs: list[Fraction]
) -> list[Fraction] | None:
    """Solve a square system exactly by Gaussian elimination; None if singular."""
    n = len(matrix)
    a = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = next((i for i in range(k, n) if a[i][k] != 0), None)
        if pivot is None:
            return None
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            a[i] = [u - factor * v for u, v in zip(a[i], a[k], strict=True)]
    x = [F(0)] * n
    for k in range(n - 1, -1, -1):
        tail = sum((a[k][j] * x[j] for j in range(k + 1, n)), F(0))
        x[k] = (a[k][n] - tail) / a[k][k]
    return x


def enumerate_qp(h, q, a_eq, b_eq, a_in, b_in):
    """Return (x, nu, objective) of a strictly convex QP by active-set enumeration.

    Every subset ``S`` of the inequality rows is tried: the equality-constrained
    problem with the rows of ``S`` as equalities is solved exactly; a subset
    passes when its multipliers are nonnegative and every inequality holds.
    ``L = f + lambda'(A_eq x - b_eq) + nu'(A_in x - b_in)``.
    """
    n, me, mi = len(h), len(a_eq), len(a_in)
    found = []
    for mask in range(1 << mi):
        rows = [i for i in range(mi) if mask >> i & 1]
        size = n + me + len(rows)
        mat = [[F(0)] * size for _ in range(size)]
        rhs = [F(0)] * size
        for i in range(n):
            for j in range(n):
                mat[i][j] = F(h[i][j])
            rhs[i] = -F(q[i])
        constraint_rows = [(a_eq[i], b_eq[i]) for i in range(me)] + [
            (a_in[i], b_in[i]) for i in rows
        ]
        for k, (row, b) in enumerate(constraint_rows):
            for j in range(n):
                mat[n + k][j] = F(row[j])
                mat[j][n + k] = F(row[j])
            rhs[n + k] = F(b)
        sol = exact_solve(mat, rhs)
        if sol is None:
            continue
        x = sol[:n]
        nu_s = sol[n + me :]
        if any(v < 0 for v in nu_s):
            continue
        if any(
            sum((F(a_in[i][j]) * x[j] for j in range(n)), F(0)) > F(b_in[i])
            for i in range(mi)
        ):
            continue
        nu = [F(0)] * mi
        for k, i in enumerate(rows):
            nu[i] = nu_s[k]
        objective = sum(
            (F(1, 2) * x[i] * F(h[i][j]) * x[j] for i in range(n) for j in range(n)),
            F(0),
        ) + sum((F(q[i]) * x[i] for i in range(n)), F(0))
        found.append((x, nu, objective))
    return found


def exact_residual(grad, jac_eq, lam, c, jac_in, nu, g):
    """Return exact (stationarity, |c|, [g]_+, [-nu]_+, |nu g|) maximum norms."""
    n = len(grad)
    stat = max(
        abs(
            F(grad[j])
            + sum((F(jac_eq[i][j]) * F(lam[i]) for i in range(len(lam))), F(0))
            + sum((F(jac_in[i][j]) * F(nu[i]) for i in range(len(nu))), F(0))
        )
        for j in range(n)
    )
    return (
        stat,
        max((abs(F(v)) for v in c), default=F(0)),
        max((max(F(v), F(0)) for v in g), default=F(0)),
        max((max(-F(v), F(0)) for v in nu), default=F(0)),
        max((abs(F(a) * F(b)) for a, b in zip(nu, g, strict=True)), default=F(0)),
    )


class FixtureOracleTests(unittest.TestCase):
    """The expected values of MI-23 to MI-26 and MI-29 satisfy the KKT conditions."""

    def test_exact_kkt_points_of_the_closed_forms(self) -> None:
        """MI-23 to MI-26 and MI-29: exact substitution in Fraction arithmetic."""
        # MI-23: f' = 2 (x - 2) = -2, g' = 1: nu = 2, f = 1.
        x, nu = F(1), F(2)
        self.assertEqual(2 * (x - 2) + nu, 0)
        self.assertEqual((x - 2) ** 2, 1)
        # MI-24: (1/2, 1/2): 2x + lambda = 0 -> lambda = -1, both coordinates.
        half = F(1, 2)
        self.assertEqual((2 * half - 1, 2 * half - 1), (0, 0))
        self.assertEqual(half + half - 1, 0)
        # MI-25: (1, 0): (-2, 0) + nu (2, 0) = 0 -> nu = 1; Hessian 2I + 2 nu I.
        self.assertEqual(2 * (F(1) - 2) + 2 * F(1), 0)
        self.assertEqual([[2 + 2 * F(1), 0], [0, 2 + 2 * F(1)]], [[4, 0], [0, 4]])
        # MI-26: both roots: 2 x + lambda 2 x = 0 -> lambda = -1, Hessian 0.
        for root in (F(1), F(-1)):
            self.assertEqual(root**2, 1)
            self.assertEqual(2 * root + (-1) * 2 * root, 0)
        self.assertEqual(2 + 2 * (-1), 0)
        # MI-29: -1/x + nu = 0 at x = 2: nu = 1/2.
        self.assertEqual(-F(1, 2) + F(1, 2), 0)


class ProblemModelTests(unittest.TestCase):
    """The problem model, the counters and the residual function."""

    def test_lagrangian_hessian_of_mi25_is_two_plus_two_nu(self) -> None:
        """MI-25: the exact Lagrangian Hessian is 2I + 2 nu I at the solution."""
        problem = mi25()
        for nu in (1.0, 0.5, 3.0):
            h = problem.lagrangian_hessian((1.0, 0.0), (), (nu,))
            self.assertEqual(h, ((2.0 + 2.0 * nu, 0.0), (0.0, 2.0 + 2.0 * nu)))

    def test_missing_hessian_is_refused_not_approximated(self) -> None:
        """Without exact callbacks the Lagrangian Hessian does not exist."""
        problem = NonlinearProblem(
            1, lambda x: x[0] ** 2, lambda x: (2.0 * x[0],), hessian=None
        )
        self.assertFalse(problem.has_exact_hessian)
        with self.assertRaises(ValueError):
            problem.lagrangian_hessian((1.0,))
        result = minimize_interior_point(problem, (1.0,))
        self.assertEqual(result.status, "unsupported")
        self.assertFalse(result.converged)

    def test_sign_convention_residual_at_the_exact_points(self) -> None:
        """MI-23 to MI-25: zero residual at the exact multipliers; wrong sign seen."""
        r = nlp_kkt_residual(mi23(), (1.0,), (), (2.0,))
        self.assertEqual((r.stationarity, r.complementarity), (0.0, 0.0))
        wrong = nlp_kkt_residual(mi23(), (1.0,), (), (-2.0,))
        self.assertEqual(wrong.stationarity, 4.0)
        self.assertEqual(wrong.dual_sign_violation, 2.0)
        r = nlp_kkt_residual(mi24(), (0.5, 0.5), (-1.0,), ())
        self.assertEqual(r.max_unscaled, 0.0)
        self.assertEqual(
            nlp_kkt_residual(mi24(), (0.5, 0.5), (1.0,), ()).stationarity, 2.0
        )
        r = nlp_kkt_residual(mi25(), (1.0, 0.0), (), (1.0,))
        self.assertEqual(r.max_unscaled, 0.0)

    def test_bound_multiplier_sign(self) -> None:
        """MI-29 as a bound: nu_up = 1/2 closes stationarity, nu_lo = 1/2 does not."""
        problem = mi29(bound_as_row=False)
        good = nlp_kkt_residual(problem, (2.0,), (), (), None, (0.5,))
        self.assertEqual((good.stationarity, good.complementarity), (0.0, 0.0))
        both = NonlinearProblem(
            1,
            problem.objective,
            problem.gradient,
            hessian=problem.hessian,
            lower=(0.25,),
            upper=(2.0,),
        )
        bad = nlp_kkt_residual(both, (2.0,), (), (), (0.5,), None)
        self.assertEqual(bad.stationarity, 1.0)

    def test_dense_jacobian_from_products_matches_the_callback(self) -> None:
        """A block given by jvp (or vjp) forms the same dense Jacobian."""
        rows = ((1.0, 2.0), (3.0, -1.0))

        def jvp(x, v):
            return tuple(sum(a * b for a, b in zip(r, v, strict=True)) for r in rows)

        def vjp(x, w):
            return tuple(sum(rows[i][j] * w[i] for i in range(2)) for j in range(2))

        def value(x):
            return tuple(sum(a * b for a, b in zip(r, x, strict=True)) for r in rows)

        for kwargs in ({"jvp": jvp}, {"vjp": vjp}, {"jacobian": lambda x: rows}):
            block = ConstraintBlock("equality", 2, value, **kwargs)
            problem = NonlinearProblem(
                2, lambda x: 0.0, lambda x: (0.0, 0.0), equality=block
            )
            counted = CountedProblem(problem)
            self.assertEqual(counted.equality_jacobian((0.3, 0.4)), rows)
        counted = CountedProblem(
            NonlinearProblem(
                2,
                lambda x: 0.0,
                lambda x: (0.0, 0.0),
                equality=ConstraintBlock("equality", 2, value, jvp=jvp),
            )
        )
        counted.equality_jacobian((0.0, 0.0))
        self.assertEqual(counted.counts.products, 2)

    def test_invalid_declarations_are_refused(self) -> None:
        """Bad kinds, sizes, scales, bounds and missing Jacobian sources raise."""
        value = lambda x: (x[0],)  # noqa: E731
        with self.assertRaises(ValueError):
            ConstraintBlock("both", 1, value, jacobian=lambda x: ((1.0,),))
        with self.assertRaises(ValueError):
            ConstraintBlock("equality", 1, value)
        with self.assertRaises(ValueError):
            ConstraintBlock(
                "equality", 1, value, jacobian=lambda x: ((1.0,),), scale=(0.0,)
            )
        with self.assertRaises(ValueError):
            NonlinearProblem(
                1, lambda x: 0.0, lambda x: (0.0,), lower=(2.0,), upper=(1.0,)
            )
        with self.assertRaises(ValueError):
            NonlinearProblem(1, lambda x: 0.0, lambda x: (0.0,), variable_scale=(-1.0,))

    def test_budget_counts_every_callback(self) -> None:
        """A budget stops the counted problem; counts add up by kind."""
        counted = CountedProblem(
            NonlinearProblem(
                1,
                lambda x: x[0],
                lambda x: (1.0,),
                hessian=lambda x: ((0.0,),),
                max_evaluations=2,
            )
        )
        counted.objective((1.0,))
        counted.gradient((1.0,))
        self.assertEqual(counted.counts.total, 2)
        with self.assertRaises(Exception) as caught:
            counted.objective((1.0,))
        self.assertEqual(type(caught.exception).__name__, "BudgetExhaustedError")

    def test_domain_errors_become_evaluation_errors(self) -> None:
        """Log of a negative number, a division by zero and NaN are domain failures."""
        counted = CountedProblem(mi29())
        with self.assertRaises(NLPEvaluationError):
            counted.objective((-1.0,))
        nan_problem = NonlinearProblem(1, lambda x: math.nan, lambda x: (0.0,))
        with self.assertRaises(NLPEvaluationError):
            CountedProblem(nan_problem).objective((1.0,))
        zero = NonlinearProblem(1, lambda x: 1.0 / x[0], lambda x: (0.0,))
        with self.assertRaises(NLPEvaluationError):
            CountedProblem(zero).objective((0.0,))
        self.assertEqual(counted.counts.failures, 1)

    def test_derivative_check_detects_wrong_gradient_hessian_and_jacobian(self) -> None:
        """Deliberately wrong sign, asymmetric Hessian and wrong Jacobian are caught."""
        self.assertTrue(check_problem_derivatives(mi25(), (0.3, 0.4)).ok)
        self.assertTrue(check_problem_derivatives(mi26(), (0.7,)).ok)
        flipped = NonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (-2.0 * x[0],),
            hessian=lambda x: ((2.0,),),
        )
        self.assertFalse(check_problem_derivatives(flipped, (0.7,)).ok)
        asym = NonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            hessian=lambda x: ((2.0, 0.5), (0.0, 2.0)),
        )
        check = check_problem_derivatives(asym, (0.3, 0.4))
        self.assertFalse(check.ok)
        self.assertEqual(check.hessian_asymmetry, 0.5)
        wrong_jac = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            equality=ConstraintBlock(
                "equality", 1, lambda x: (x[0] ** 2,), jacobian=lambda x: ((x[0],),)
            ),
        )
        self.assertGreater(
            check_problem_derivatives(wrong_jac, (0.9,)).equality_error, 0.1
        )


# ---------------------------------------------------------------------------
# Fixtures MI-23 to MI-30
# ---------------------------------------------------------------------------


class FixtureTests(unittest.TestCase):
    """MI-23 to MI-29 against their closed forms; the residual is recomputed here."""

    def assert_independent_kkt(self, result, problem_data, tol: float = 5e-8) -> None:
        """Recompute the KKT residual in exact arithmetic from the returned values."""
        grad, jac_eq, c, jac_in, g = problem_data
        stat, eq, ineq, sign, comp = exact_residual(
            grad,
            jac_eq,
            result.equality_multipliers,
            c,
            jac_in,
            result.inequality_multipliers,
            g,
        )
        for value in (stat, eq, ineq, sign, comp):
            self.assertLessEqual(value, F(tol))

    def test_mi23_active_inequality(self) -> None:
        """MI-23: x = 1, nu = 2, objective 1, from feasible and infeasible starts."""
        o = oracles.mi_23()
        for x0 in (0.0, 5.0, -3.0):
            r = minimize_interior_point(mi23(), (x0,))
            self.assertEqual((r.status, r.converged), ("converged", True), x0)
            self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-6)
            self.assertAlmostEqual(
                r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
            )
            self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-6)
            x = r.x[0]
            self.assert_independent_kkt(
                r, ((2.0 * (x - 2.0),), (), (), ((1.0,),), (x - 1.0,))
            )
            self.assertGreater(r.inequality_multipliers[0], 0.0)

    def test_mi24_equality_multiplier_sign(self) -> None:
        """MI-24: (1/2, 1/2) and lambda = -1 (L = f + lambda c), also from far away."""
        o = oracles.mi_24()
        for x0 in ((3.0, -2.0), (0.0, 0.0), (-40.0, 25.0)):
            r = minimize_interior_point(mi24(), x0)
            self.assertEqual(r.status, "converged", x0)
            self.assertAlmostEqual(r.x[0], float(o["x"][0]), delta=1e-7)
            self.assertAlmostEqual(r.x[1], float(o["x"][1]), delta=1e-7)
            self.assertAlmostEqual(
                r.equality_multipliers[0], float(o["multiplier"]), delta=1e-7
            )
            x, y = r.x
            self.assert_independent_kkt(
                r, ((2 * x, 2 * y), ((1.0, 1.0),), (x + y - 1.0,), (), ())
            )

    def test_mi25_nonlinear_active_constraint(self) -> None:
        """MI-25: (1, 0), nu = 1; the Lagrangian Hessian there is 2I + 2 nu I = 4I."""
        o = oracles.mi_25()
        for x0 in ((0.0, 0.5), (3.0, 3.0), (-1.0, -0.4)):
            r = minimize_interior_point(mi25(), x0)
            self.assertEqual(r.status, "converged", x0)
            self.assertAlmostEqual(r.x[0], float(o["x"][0]), delta=1e-6)
            self.assertAlmostEqual(r.x[1], float(o["x"][1]), delta=1e-6)
            self.assertAlmostEqual(
                r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
            )
            self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-5)
            x, y = r.x
            self.assert_independent_kkt(
                r,
                (
                    (2 * (x - 2), 2 * y),
                    (),
                    (),
                    ((2 * x, 2 * y),),
                    (x * x + y * y - 1.0,),
                ),
            )
            h = mi25().lagrangian_hessian(r.x, (), r.inequality_multipliers)
            nu = r.inequality_multipliers[0]
            self.assertEqual(h, ((2.0 + 2.0 * nu, 0.0), (0.0, 2.0 + 2.0 * nu)))
            self.assertAlmostEqual(
                h[0][0], float(o["lagrangian_hessian"][0][0]), delta=1e-5
            )

    def test_mi26_two_local_roots_no_uniqueness_claim(self) -> None:
        """MI-26: roots +-1 from different starts; no uniqueness is asserted."""
        o = oracles.mi_26()
        self.assertEqual(set(o["local_solutions"]), {-1, 1})
        roots = {}
        for x0 in (0.5, 2.0, -0.5, -3.0):
            r = minimize_interior_point(mi26(), (x0,))
            self.assertEqual(r.status, "converged", x0)
            self.assertAlmostEqual(abs(r.x[0]), 1.0, delta=1e-6)
            self.assertAlmostEqual(
                r.equality_multipliers[0], float(o["multiplier"]), delta=1e-6
            )
            self.assertAlmostEqual(r.value, float(o["value"]), delta=1e-6)
            roots[x0] = math.copysign(1.0, r.x[0])
        self.assertEqual(roots[0.5], 1.0)
        self.assertEqual(roots[-0.5], -1.0)
        self.assertEqual(roots[2.0], 1.0)
        self.assertEqual(roots[-3.0], -1.0)

    def test_mi27_infeasible_pair_has_a_checked_certificate(self) -> None:
        """MI-27: x >= 1 and x <= 0: exact Farkas certificate, checked in Fraction."""
        r = minimize_interior_point(mi27(), (0.5,))
        self.assertEqual(r.status, "infeasible_certified")
        self.assertFalse(r.converged)
        cert = r.certificate
        # The oracle certificate is (1, 1); ours is a positive multiple of it.
        o = oracles.mi_27()
        self.assertEqual(
            cert.inequality[0] * float(o["certificate"][1]),
            cert.inequality[1] * float(o["certificate"][0]),
        )
        self.assertIsNotNone(cert)
        self.assertEqual(cert.verification, "exact")
        y = [F(v) for v in cert.inequality]
        a = [F(-1), F(1)]  # rows of 1 - x and x
        b = [F(1), F(0)]
        self.assertTrue(all(v >= 0 for v in y))
        self.assertEqual(sum(ai * yi for ai, yi in zip(a, y, strict=True)), 0)
        self.assertGreater(sum(bi * yi for bi, yi in zip(b, y, strict=True)), 0)
        self.assertEqual(
            cert.gap, float(sum(bi * yi for bi, yi in zip(b, y, strict=True)))
        )
        # Derivation: a feasible x gives y1 (1 - x) + y2 x <= 0; y1 = y2 gives 1 <= 0.

    def test_mi27_equality_pair_and_exact_certificate_of_non_dyadic_data(self) -> None:
        """Equalities x = 1, x = 2; non-dyadic rows get an exact rational vector."""
        two = NonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (2.0 * x[0],),
            hessian=lambda x: ((2.0,),),
            equality=ConstraintBlock(
                "equality",
                2,
                lambda x: (x[0] - 1.0, x[0] - 2.0),
                jacobian=lambda x: ((1.0,), (1.0,)),
                hessian=zero_hessian(1),
                linear=True,
            ),
        )
        r = minimize_interior_point(two, (0.0,))
        self.assertEqual(r.status, "infeasible_certified")
        y = [F(v) for v in r.certificate.equality]
        self.assertEqual(y[0] + y[1], 0)
        self.assertGreater(-y[0] * 1 - y[1] * 2, 0)
        # Non-dyadic data: -0.1 x + 0.1 <= 0 and 0.3 x <= 0. On the stored floats
        # y = (0.3, 0.1) annihilates A exactly: -F(0.1) F(0.3) + F(0.3) F(0.1) = 0.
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
                hessian=zero_hessian(1),
                linear=True,
            ),
        )
        r = minimize_interior_point(row, (0.5,))
        self.assertEqual(r.status, "infeasible_certified")
        self.assertEqual(r.certificate.verification, "exact")
        a = [F(-0.1), F(0.3)]
        b = [F(0.1), F(0)]
        y = list(r.certificate.exact_inequality)
        # The exact vector is a positive multiple of (0.3, 0.1), and annihilates A.
        self.assertEqual(y[0] * F(0.1), y[1] * F(0.3))
        self.assertTrue(all(v >= 0 for v in y))
        self.assertEqual(sum(ai * yi for ai, yi in zip(a, y, strict=True)), 0)
        self.assertGreater(sum(bi * yi for bi, yi in zip(b, y, strict=True)), 0)

    def test_feasible_linear_system_gets_no_certificate(self) -> None:
        """Two nearly parallel rows have a feasible set; no exact certificate exists.

        x + y + 1 <= 0 and -x - (1 + d) y <= 0 are satisfied by y = 2 / d' and
        x = -y - 1 (d' = (1 + d) - 1 in exact arithmetic on the stored floats).
        A vector with A'y of the order 1e-10 would "prove" infeasibility only in
        a box; it must not give ``infeasible_certified``.
        """
        for d in (1e-10, 1e-11, 1e-12):
            c = F(1.0 + d)
            self.assertGreater(c, 1)
            y = 2 / (c - 1)
            x = -y - 1
            self.assertEqual(x + y + 1, 0)  # row 1 is exactly 0 <= 0
            self.assertLess(-x - c * y, 0)  # row 2 is exactly -1 <= 0
            problem = NonlinearProblem(
                2,
                lambda v: 0.0,
                lambda v: (0.0, 0.0),
                hessian=lambda v: ((0.0, 0.0), (0.0, 0.0)),
                inequality=ConstraintBlock(
                    "inequality",
                    2,
                    lambda v, d=d: (
                        v[0] + v[1] + 1.0,
                        -v[0] - (1.0 + d) * v[1],
                    ),
                    jacobian=lambda v, d=d: ((1.0, 1.0), (-1.0, -(1.0 + d))),
                    hessian=zero_hessian(2),
                    linear=True,
                ),
            )
            r = minimize_interior_point(problem, (0.0, 0.0), max_iterations=50)
            self.assertNotEqual(r.status, "infeasible_certified", d)
            if r.certificate is not None:
                self.assertEqual(r.certificate.verification, "compensated", d)
                self.assertEqual(r.status, "suspected_infeasible", d)
                # The box in which the evidence excludes a feasible point is finite
                # and far smaller than the norm of the actual feasible points.
                self.assertLess(r.certificate.box_radius, float(max(abs(x), y)))
        # A feasible system of full rank: no vector at all.
        r = minimize_interior_point(mi23(), (4.0,), max_iterations=1)
        self.assertEqual(r.status, "max_iterations")
        self.assertIsNone(r.certificate)

    def test_tampered_certificates_are_refused(self) -> None:
        """Negative y_in and a nonpositive gap are refused; the rest is projected."""
        a_in = ((-1.0,), (1.0,))
        b_in = (1.0, 0.0)
        ok = _verify_certificate((), (), a_in, b_in, [], [1.0, 1.0], 1)
        self.assertIsNotNone(ok)
        self.assertEqual(ok.verification, "exact")
        self.assertIsNone(_verify_certificate((), (), a_in, b_in, [], [1.0, -1.0], 1))
        # [1, 2] does not annihilate A; the exact projection on the null space of
        # A' is (3/2, 3/2), which does, and only that is returned.
        proj = _verify_certificate((), (), a_in, b_in, [], [1.0, 2.0], 1)
        self.assertEqual(proj.exact_inequality, (F(3, 2), F(3, 2)))
        self.assertEqual(
            sum(F(a[0]) * y for a, y in zip(a_in, proj.exact_inequality, strict=True)),
            0,
        )
        self.assertIsNone(
            _verify_certificate((), (), a_in, (0.0, 0.0), [], [1.0, 1.0], 1)
        )
        self.assertIsNone(
            _verify_certificate((), (), a_in, (-1.0, 0.0), [], [1.0, 1.0], 1)
        )
        # A negative y_in annihilates A and has a positive gap, and is refused.
        self.assertIsNone(
            _verify_certificate((), (), a_in, (-1.0, 0.0), [], [-1.0, -1.0], 1)
        )
        # A row whose projected entry would be negative leaves the support: the
        # guess (1, 2, 1e-6) projects to (4/3, 5/3, -1/3); without row 3 it is
        # (3/2, 3/2).
        three = _verify_certificate(
            (), (), ((-1.0,), (1.0,), (1.0,)), (1.0, 0.0, 0.0), [], [1.0, 2.0, 1e-6], 1
        )
        self.assertEqual(three.exact_inequality, (F(3, 2), F(3, 2), F(0)))
        # A null space of dimension zero: no exact vector, and nothing compensated.
        slanted = ((1.0, 1.0), (-1.0, -(1.0 + 1e-10)))
        evidence = _verify_certificate((), (), slanted, (1.0, 0.0), [], [1.0, 1.0], 2)
        self.assertEqual(evidence.verification, "compensated")
        self.assertLess(evidence.box_radius, 1e11)

    def test_nonlinear_infeasibility_is_only_suspected(self) -> None:
        """x^2 + 1 <= 0 has no linear certificate: suspected, not certified."""
        problem = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            hessian=lambda x: ((0.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + 1.0,),
                jacobian=lambda x: ((2.0 * x[0],),),
                hessian=lambda x, w: ((2.0 * w[0],),),
            ),
        )
        r = minimize_interior_point(problem, (1.0,))
        self.assertEqual(r.status, "suspected_infeasible")
        self.assertIsNone(r.certificate)
        self.assertFalse(r.converged)
        self.assertGreater(r.infeasibility, 0.5)

    def test_mi28_singular_jacobian_is_reported(self) -> None:
        """MI-28: x -> 0, the active Jacobian 2x vanishes; LICQ reported as failing."""
        o = oracles.mi_28()
        self.assertEqual(o["jacobian_rank"], 0)
        self.assertTrue(o["stationarity_for_any_multiplier"])
        r = minimize_interior_point(mi28(), (1.0,))
        # The status is converged (c = x^2 <= tolerance holds at |x| ~ 1e-4), and
        # the result says that LICQ fails, so the point is only sqrt(tol)-accurate.
        self.assertEqual(r.status, "converged")
        self.assertIn("LICQ fails", r.message)
        self.assertAlmostEqual(r.x[0], float(o["x"]), delta=2e-4)
        self.assertGreater(abs(r.x[0]), 1e-8)
        self.assertEqual(r.diagnostics.licq, "fails")
        self.assertLess(r.diagnostics.active_sigma_min, 1e-3)
        self.assertEqual(r.diagnostics.derivative_claim, "none")
        # Stationarity holds for ANY multiplier at x = 0: the value is not determined.
        residual = nlp_kkt_residual(mi28(), (0.0,), (5.0,), ())
        self.assertEqual(residual.stationarity, 0.0)
        # The closed form: Newton halves x each step, so the iterate is 2^-k.
        self.assertEqual(math.frexp(r.x[0])[0], 0.5)

    def test_mi29_trial_outside_the_domain_is_rejected(self) -> None:
        """MI-29: -log x on 0 < x <= 2; trials with x <= 0 are rejected."""
        o = oracles.mi_29()
        r = minimize_interior_point(
            mi29(), (1.99,), inequality_multipliers0=(1e-6,), mu0=10.0
        )
        self.assertEqual(r.status, "converged")
        self.assertGreaterEqual(r.counts.failures, 1)
        self.assertGreaterEqual(r.rejected_steps, r.counts.failures)
        self.assertAlmostEqual(r.x[0], float(o["x"]), delta=1e-6)
        self.assertAlmostEqual(
            r.inequality_multipliers[0], float(o["multiplier"]), delta=1e-6
        )
        self.assertAlmostEqual(r.value, o["value_float"], delta=1e-6)
        self.assertTrue(all(x > 0 for x in r.x))
        # The same problem with the bound as a bound: upper multiplier 1/2.
        b = minimize_interior_point(mi29(False), (1.99,), mu0=10.0)
        self.assertEqual(b.status, "converged")
        self.assertAlmostEqual(b.upper_multipliers[0], 0.5, delta=1e-6)
        self.assertEqual(b.lower_multipliers, (0.0,))
        # Ordinary start: no rejection needed.
        c = minimize_interior_point(mi29(), (1.0,))
        self.assertEqual(c.status, "converged")
        self.assertAlmostEqual(c.x[0], 2.0, delta=1e-6)

    def test_mi30_redundant_rows_weak_bound_and_row_scaling(self) -> None:
        """MI-30: duplicated equality, weakly active bound, rows scaled by 1e-6."""
        oracle = oracles.mi_30()
        expected = tuple(float(v) for v in oracle["x"])
        self.assertEqual(expected, (0.0, 1.0))
        self.assertEqual(oracle["bound_multiplier"], 0)
        for scale in (1.0, float(oracle["row_scale"])):
            for mode in ("none", "row_norm"):
                r = minimize_interior_point(
                    mi30(scale), (2.0, 3.0), constraint_scaling=mode
                )
                self.assertEqual(r.status, "converged", (scale, mode))
                # The weak bound limits the accuracy to about sqrt(mu).
                self.assertAlmostEqual(r.x[0], expected[0], delta=1e-3)
                self.assertAlmostEqual(r.x[1], expected[1], delta=1e-3)
                self.assertAlmostEqual(r.value, 0.0, delta=1e-6)
                d = r.diagnostics
                self.assertEqual(d.weakly_active, ("lower[0]",))
                self.assertFalse(d.strict_complementarity)
                self.assertEqual(d.licq, "fails")
                self.assertLess(d.active_rank, d.active_rows)
                self.assertGreater(d.regularization_events, 0)
                self.assertGreater(d.max_dual_shift, 0.0)
                self.assertAlmostEqual(
                    d.row_norm_spread, 1.0 / scale, delta=1e-9 / scale
                )
                # Independent stationarity of the returned multipliers (problem
                # units): only lambda_1 + scale lambda_2 is determined.
                lam = r.equality_multipliers
                x, y = r.x
                lo = r.lower_multipliers[0]
                combined = lam[0] + scale * lam[1]
                s1 = x + combined - lo
                s2 = (y - 1.0) + combined
                self.assertLess(max(abs(s1), abs(s2)), 5e-8)
                self.assertLess(abs(lo), 1e-3)
                # The family of the oracle: every member satisfies stationarity.
                for l1, l2 in oracle["multiplier_family"]:
                    self.assertEqual(l1 + oracle["row_scale"] * l2, 0)

    def test_tiny_row_needs_scaling(self) -> None:
        """A row of size 1e-6: row_norm recovers nu = 1e6; a loose tolerance misleads.

        min x subject to 1e-6 (1 - x) <= 0 has x = 1 and nu = 1e6 (stationarity
        1 - 1e-6 nu = 0). With the tolerance 1e-3 and the row in its own units
        the multiplier of size 1e6 makes the complementarity divisor s_c = 1e4,
        and the point x = -0.47 (1.47 from the solution, raw complementarity
        1.47) passes; with rows divided by their norm it cannot.
        """
        tiny = tiny_row(1e-6)
        scaled = minimize_interior_point(tiny, (3.0,), constraint_scaling="row_norm")
        self.assertEqual(scaled.status, "converged")
        self.assertAlmostEqual(scaled.x[0], 1.0, delta=1e-5)
        # The stopping rule guarantees |1 - 1e-6 nu| <= tolerance (stationarity).
        self.assertAlmostEqual(scaled.inequality_multipliers[0], 1e6, delta=1.01e-2)
        self.assertEqual(scaled.diagnostics.row_norm_spread, 1.0)
        plain = minimize_interior_point(tiny, (3.0,))
        self.assertEqual(plain.status, "converged")
        self.assertAlmostEqual(plain.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(plain.inequality_multipliers[0], 1e6, delta=1.01e-2)
        loose = minimize_interior_point(tiny, (3.0,), tolerance=1e-3)
        self.assertEqual(loose.status, "converged")
        self.assertGreater(abs(loose.x[0] - 1.0), 1.0)
        # Stationarity decides the multiplier: |1 - 1e-6 nu| <= 1e-3.
        self.assertAlmostEqual(loose.inequality_multipliers[0], 1e6, delta=1.01e3)
        self.assertLessEqual(loose.kkt.scaled_complementarity, 1e-3)
        self.assertGreater(loose.kkt.complementarity, 1.0)
        self.assertAlmostEqual(loose.kkt.complementarity_scale, 1e4, delta=1.0)
        # The raw residual is returned next to the scaled one: it exposes the gap.
        self.assertGreater(
            loose.kkt.complementarity, 1e3 * loose.kkt.scaled_complementarity
        )
        rescaled = minimize_interior_point(
            tiny, (3.0,), tolerance=1e-3, constraint_scaling="row_norm"
        )
        self.assertEqual(rescaled.status, "converged")
        self.assertLess(abs(rescaled.x[0] - 1.0), 0.05)
        unit = minimize_interior_point(tiny_row(1.0), (3.0,))
        self.assertEqual(unit.status, "converged")
        self.assertAlmostEqual(unit.inequality_multipliers[0], 1.0, delta=1e-6)


# ---------------------------------------------------------------------------
# Enumeration oracle on small convex QPs
# ---------------------------------------------------------------------------


def random_qp(seed: int, push: int = 1):
    """Return integer data of a strictly convex QP that is feasible at x = 0.

    ``push`` multiplies the linear term and drives the minimizer into the rows.
    """
    rng = random.Random(seed)
    n = 3
    b_mat = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
    h = [
        [
            sum(b_mat[k][i] * b_mat[k][j] for k in range(n)) + (1 if i == j else 0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    q = [push * rng.randint(-8, 8) for _ in range(n)]
    a_in = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(4)]
    b_in = [rng.randint(1, 4) for _ in range(4)]
    a_eq = [[rng.randint(-2, 2) for _ in range(n)]]
    return h, q, a_eq, [0], a_in, b_in


def qp_problem(h, q, a_eq, b_eq, a_in, b_in) -> NonlinearProblem:
    """Pose a QP as a NonlinearProblem (the Hessian callbacks are constants)."""
    n = len(h)

    def value(x):
        hx = [sum(h[i][j] * x[j] for j in range(n)) for i in range(n)]
        return 0.5 * sum(x[i] * hx[i] for i in range(n)) + sum(
            q[i] * x[i] for i in range(n)
        )

    def gradient(x):
        return tuple(sum(h[i][j] * x[j] for j in range(n)) + q[i] for i in range(n))

    def affine(rows, rhs):
        return lambda x: tuple(
            sum(r[j] * x[j] for j in range(n)) - b
            for r, b in zip(rows, rhs, strict=True)
        )

    return NonlinearProblem(
        n,
        value,
        gradient,
        hessian=lambda x: tuple(tuple(float(v) for v in row) for row in h),
        equality=ConstraintBlock(
            "equality",
            len(a_eq),
            affine(a_eq, b_eq),
            jacobian=lambda x: tuple(tuple(float(v) for v in r) for r in a_eq),
            hessian=zero_hessian(n),
            linear=True,
        ),
        inequality=ConstraintBlock(
            "inequality",
            len(a_in),
            affine(a_in, b_in),
            jacobian=lambda x: tuple(tuple(float(v) for v in r) for r in a_in),
            hessian=zero_hessian(n),
            linear=True,
        ),
    )


class QuadraticProgramEnumerationTests(unittest.TestCase):
    """The method on convex QPs against the exact enumeration of the active sets."""

    def test_twenty_random_qps_against_exact_enumeration(self) -> None:
        """x, nu, lambda and the objective agree with the exact KKT point."""
        checked = 0
        for seed in range(20):
            data = random_qp(seed)
            h, q, a_eq, b_eq, a_in, b_in = data
            exact = enumerate_qp(*data)
            self.assertGreaterEqual(len(exact), 1, seed)
            x_exact, nu_exact, objective = exact[0]
            result = minimize_interior_point(qp_problem(*data), (2.0, -3.0, 1.5))
            self.assertEqual(result.status, "converged", seed)
            for a, b in zip(result.x, x_exact, strict=True):
                self.assertAlmostEqual(a, float(b), delta=2e-6, msg=seed)
            self.assertAlmostEqual(result.value, float(objective), delta=2e-6, msg=seed)
            for a, b in zip(result.inequality_multipliers, nu_exact, strict=True):
                self.assertAlmostEqual(a, float(b), delta=2e-5, msg=seed)
            # The equality multiplier from the exact stationarity (unique if A_eq != 0):
            grad = [
                sum(F(h[i][j]) * x_exact[j] for j in range(3)) + F(q[i])
                for i in range(3)
            ]
            resid = [
                grad[j] + sum(F(a_in[i][j]) * nu_exact[i] for i in range(4))
                for j in range(3)
            ]
            row = a_eq[0]
            if any(row):
                j = next(j for j in range(3) if row[j] != 0)
                lam = -resid[j] / F(row[j])
                self.assertAlmostEqual(
                    result.equality_multipliers[0], float(lam), delta=2e-5
                )
            checked += 1
        self.assertEqual(checked, 20)

    def test_instances_with_two_or_more_active_rows(self) -> None:
        """Pushed instances have 2 or 3 active rows (and a degenerate pair)."""
        checked = 0
        counts = set()
        for seed in range(200):
            data = random_qp(seed, push=6)
            exact = enumerate_qp(*data)
            if not exact:
                continue
            x_exact, nu_exact, objective = exact[0]
            active = sum(1 for v in nu_exact if v > 0)
            if active < 2:
                continue
            result = minimize_interior_point(qp_problem(*data), (2.0, -3.0, 1.5))
            self.assertEqual(result.status, "converged", seed)
            for a, b in zip(result.x, x_exact, strict=True):
                self.assertAlmostEqual(a, float(b), delta=2e-5, msg=seed)
            # With three active rows the multipliers need not be unique: the
            # returned ones are checked in exact arithmetic at the exact point.
            h, q, a_eq, b_eq, a_in, b_in = data
            grad = [
                sum(F(h[i][j]) * x_exact[j] for j in range(3)) + F(q[i])
                for i in range(3)
            ]
            g_exact = [
                sum(F(a_in[i][j]) * x_exact[j] for j in range(3)) - F(b_in[i])
                for i in range(4)
            ]
            stat, _, _, sign, comp = exact_residual(
                grad,
                a_eq,
                result.equality_multipliers,
                [0],
                a_in,
                result.inequality_multipliers,
                g_exact,
            )
            self.assertLess(stat, F(1, 10**4), seed)
            self.assertEqual(sign, 0, seed)
            self.assertLess(comp, F(1, 10**4), seed)
            self.assertAlmostEqual(result.value, float(objective), delta=2e-4, msg=seed)
            counts.add(active)
            checked += 1
            if checked == 12:
                break
        self.assertEqual(checked, 12)
        self.assertTrue(counts <= {2, 3, 4} and min(counts) >= 2)

    def test_some_instances_have_active_and_inactive_rows(self) -> None:
        """The random set exercises active and inactive rows (0 or 1 active row)."""
        active_counts = set()
        for seed in range(20):
            _, nu, _ = enumerate_qp(*random_qp(seed))[0]
            active_counts.add(sum(1 for v in nu if v > 0))
        self.assertEqual(active_counts, {0, 1})


class ReviewFixTests(unittest.TestCase):
    """Stopping rule under row and objective scales, merit model, callbacks, records."""

    @staticmethod
    def small_row(e: float, scale: tuple[float, ...] | None = None):
        """Min (x - 2)^2 subject to e (x - 1) <= 0: x = 1 and nu = 2 / e."""
        return NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (e * (x[0] - 1.0),),
                jacobian=lambda x: ((e,),),
                hessian=zero_hessian(1),
                scale=scale,
            ),
        )

    def test_divisors_use_the_multipliers_of_the_scaled_problem(self) -> None:
        """At x = 0.99, nu = 1e11 of a 1e-12 row (scale 1e12) the residual is 1.92."""
        problem = self.small_row(1e-12, scale=(1e12,))
        r = nlp_kkt_residual(problem, (0.99,), (), (1e11,))
        # Independent: grad = 2 (0.99 - 2) = -2.02, nu g' = 1e11 * 1e-12 = 0.1.
        self.assertAlmostEqual(r.stationarity, 1.92, places=9)
        # nu_hat = nu / t = 0.1, so s_d = 1 and nothing divides the residual away.
        self.assertEqual(r.multiplier_scale, 1.0)
        self.assertAlmostEqual(r.scaled_stationarity, 1.92, places=9)
        self.assertGreater(r.max_scaled, 1.9)

    def test_tiny_rows_never_converge_far_from_the_solution(self) -> None:
        """E = 1e-12, 1e-11, 1e-10 with row_norm and with the block scale."""
        for e, x0 in ((1e-12, 0.0), (1e-12, -3.0), (1e-11, 0.5), (1e-10, 0.0)):
            for mode in ("row_norm", "block"):
                scale = (1.0 / e,) if mode == "block" else None
                problem = self.small_row(e, scale=scale)
                r = minimize_interior_point(
                    problem,
                    (x0,),
                    constraint_scaling="row_norm" if mode == "row_norm" else "none",
                )
                if r.status == "converged":
                    self.assertAlmostEqual(r.x[0], 1.0, delta=1e-6, msg=(e, mode))
                    nu = r.inequality_multipliers[0]
                    self.assertAlmostEqual(nu * e, 2.0, delta=1e-6, msg=(e, mode))
                    # Stationarity in the units of the problem is small as well.
                    self.assertLess(r.kkt.stationarity, 1e-6)
                else:
                    self.assertNotEqual(r.status, "infeasible_certified")

    def test_gradient_relative_bound_on_the_raw_stationarity(self) -> None:
        """A raw residual as large as the gradient is not converged (huge nu)."""
        problem = self.small_row(1e-12)
        # nu = 1e11 (the solution has 2e12): raw stationarity 1.92 vs |grad| 2.02.
        r = nlp_kkt_residual(problem, (0.99,), (), (1e11,))
        self.assertGreater(r.scaled_stationarity_relative, 0.5)
        self.assertGreater(r.max_scaled, 0.5)
        # At the solution both vanish.
        r = nlp_kkt_residual(problem, (1.0,), (), (2e12,))
        self.assertLess(r.max_scaled, 1e-12)

    def test_objective_scale_scales_every_component(self) -> None:
        """Min 1e-10 (x - 2)^2 s.t. x <= 1: omega = 1e10 reaches x = 1."""

        def build(omega: float) -> NonlinearProblem:
            return NonlinearProblem(
                1,
                lambda x: 1e-10 * (x[0] - 2.0) ** 2,
                lambda x: (2e-10 * (x[0] - 2.0),),
                hessian=lambda x: ((2e-10,),),
                upper=(1.0,),
                objective_scale=omega,
            )

        r = minimize_interior_point(build(1e10), (-3.0,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(r.upper_multipliers[0], 2e-10, delta=1e-17)
        # The scaled components carry omega: complementarity |nu g| omega.
        point = nlp_kkt_residual(build(1e10), (0.5,), (), (), None, (2e-10,))
        self.assertAlmostEqual(point.complementarity, 1e-10, delta=1e-20)
        self.assertAlmostEqual(point.scaled_complementarity, 1.0, delta=1e-9)
        self.assertGreater(point.max_scaled, 0.9)
        unscaled = nlp_kkt_residual(build(1.0), (0.5,), (), (), None, (2e-10,))
        self.assertLess(unscaled.max_scaled, 1e-8)
        # Without a stated scale the run measures the objective itself (ADR-0615).
        plain = minimize_interior_point(build(1.0), (-3.0,))
        self.assertEqual(plain.status, "converged")
        self.assertGreater(plain.objective_scale, 1e7)
        self.assertAlmostEqual(plain.x[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(plain.upper_multipliers[0], 2e-10, delta=1e-17)
        # A stated scale is kept, and a vacuous stationarity test says so.
        vacuous = minimize_interior_point(build(0.5), (-3.0,))
        self.assertIn("objective_scale", vacuous.message)
        self.assertGreater(abs(vacuous.x[0] - 1.0), 1.0)

    def test_objective_scale_reaches_the_hessian(self) -> None:
        """F = 1e6 (x - 2)^2 with omega = 1e-6: Newton needs omega W, not W."""
        problem = NonlinearProblem(
            1,
            lambda x: 1e6 * (x[0] - 2.0) ** 2,
            lambda x: (2e6 * (x[0] - 2.0),),
            hessian=lambda x: ((2e6,),),
            upper=(10.0,),
            objective_scale=1e-6,
        )
        r = minimize_interior_point(problem, (0.0,), max_iterations=25)
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)

    def test_merit_model_is_not_clipped(self) -> None:
        """A negative decrease of the linearised violation raises the model."""
        from uncertis.numerics.optimize.constrained.interior_point import _merit_model

        self.assertEqual(_merit_model(-1.0, 2.0, -3.0), 5.0)
        self.assertEqual(_merit_model(-1.0, 2.0, 0.5), -2.0)

    def test_a_nonnegative_model_is_not_line_searched(self) -> None:
        """A step whose merit model is not negative is a failed line search."""
        from unittest import mock

        with mock.patch(
            "uncertis.numerics.optimize.constrained.interior_point._merit_model",
            return_value=1.0,
        ):
            r = minimize_interior_point(mi23(), (0.0,), max_iterations=20)
        self.assertEqual(r.status, "stagnation")
        self.assertEqual(r.dual_resets, 1)
        self.assertEqual(r.accepted_steps, 0)
        self.assertTrue(all(rec.trials == 0 and not rec.accepted for rec in r.history))
        self.assertIn("no descent", r.message)

    def test_hessian_callback_domain_error_is_a_failed_evaluation(self) -> None:
        """log(x - 0.5) in the Hessian at x = 0 gives nonfinite, not a crash."""
        problem = NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0 + 0.0 * math.log(x[0] - 0.5),),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] - 1.0,),
                jacobian=lambda x: ((1.0,),),
                hessian=zero_hessian(1),
            ),
        )
        r = minimize_interior_point(problem, (0.0,))
        self.assertEqual(r.status, "nonfinite")
        self.assertFalse(r.converged)
        self.assertEqual(r.counts.failures, 1)
        with self.assertRaises(NLPEvaluationError):
            problem.lagrangian_hessian((0.0,), (), (1.0,))

    def test_result_record_conventions(self) -> None:
        """Short stop_reason labels, a Euclidean gradient_norm, the row scales."""
        r = minimize_interior_point(mi24(), (0.0, 0.0))
        self.assertEqual((r.status, r.stop_reason), ("converged", "kkt"))
        lam = r.equality_multipliers[0]
        expected = math.hypot(2.0 * r.x[0] + lam, 2.0 * r.x[1] + lam)
        self.assertAlmostEqual(r.gradient_norm, expected, places=14)
        self.assertLessEqual(
            r.gradient_norm, math.sqrt(2.0) * r.kkt.stationarity + 1e-300
        )
        self.assertEqual(
            minimize_interior_point(mi25(), (0.0, 0.5), max_iterations=2).stop_reason,
            "max_iterations",
        )
        self.assertEqual(
            minimize_interior_point(mi27(), (0.5,)).stop_reason, "certificate"
        )
        self.assertEqual(
            minimize_interior_point(
                NonlinearProblem(1, lambda x: x[0], lambda x: (1.0,)), (0.0,)
            ).stop_reason,
            "unsupported",
        )
        self.assertIn(r.diagnostics.licq, ("holds", "fails"))

    def test_row_scales_of_a_result_reproduce_its_kkt_record(self) -> None:
        """nlp_kkt_residual with the returned row scales equals result.kkt."""
        tiny = tiny_row(1e-6)
        r = minimize_interior_point(tiny, (3.0,), constraint_scaling="row_norm")
        self.assertEqual(r.inequality_scales, (1e6,))
        again = nlp_kkt_residual(
            tiny,
            r.x,
            r.equality_multipliers,
            r.inequality_multipliers,
            r.lower_multipliers,
            r.upper_multipliers,
            equality_scales=r.equality_scales,
            inequality_scales=r.inequality_scales,
        )
        self.assertEqual(repr(again), repr(r.kkt))
        default = nlp_kkt_residual(tiny, r.x, (), r.inequality_multipliers, None, None)
        # The default scales divide by s_d = 1e4 (nu = 1e6), the returned ones by 1.
        self.assertEqual(again.multiplier_scale, 1.0)
        self.assertAlmostEqual(default.multiplier_scale, 1e4, delta=1.0)
        with self.assertRaises(ValueError):
            nlp_kkt_residual(tiny, r.x, (), (1.0,), inequality_scales=(1.0, 1.0))

    def test_dual_shift_only_for_a_rank_deficient_jacobian(self) -> None:
        """Full-rank Jc and an indefinite Hessian: delta only; redundant rows: gamma."""
        problem = NonlinearProblem(
            2,
            lambda x: -5.0 * x[0] ** 2 + 0.5 * x[1] ** 2,
            lambda x: (-10.0 * x[0], x[1]),
            hessian=lambda x: ((-10.0, 0.0), (0.0, 1.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (x[0] + x[1] - 1.0,),
                jacobian=lambda x: ((1.0, 1.0),),
                hessian=zero_hessian(2),
                linear=True,
            ),
            lower=(-3.0, -3.0),
            upper=(3.0, 3.0),
        )
        r = minimize_interior_point(problem, (0.0, 1.0))
        self.assertEqual(r.status, "converged")
        self.assertGreater(r.diagnostics.max_primal_shift, 0.0)
        self.assertEqual(r.diagnostics.max_dual_shift, 0.0)
        self.assertTrue(all(rec.dual_shift == 0.0 for rec in r.history))
        redundant = minimize_interior_point(mi30(), (0.5, 0.5))
        self.assertGreater(redundant.diagnostics.max_dual_shift, 0.0)

    def test_a_saddle_is_a_first_order_point_and_says_so(self) -> None:
        """Min -x1 x2 on x1^2 + 4 x2^2 <= 8 from the saddle (0, 0)."""
        problem = NonlinearProblem(
            2,
            lambda x: -x[0] * x[1],
            lambda x: (-x[1], -x[0]),
            hessian=lambda x: ((0.0, -1.0), (-1.0, 0.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + 4.0 * x[1] ** 2 - 8.0,),
                jacobian=lambda x: ((2.0 * x[0], 8.0 * x[1]),),
                hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 8.0 * w[0])),
            ),
        )
        r = minimize_interior_point(problem, (0.0, 0.0))
        self.assertEqual(r.status, "converged")
        self.assertIn("first-order", r.message)
        self.assertIn("no second-order", r.message)
        # The point (0, 0) has f = 0, worse than the KKT points (+-2, +-1), f = -2,
        # and the Hessian of the Lagrangian there (nu = 0) is indefinite.
        self.assertLess(abs(r.value), 1e-6)
        self.assertLess(-2.0, r.value)
        self.assertLess(r.inequality_multipliers[0], 1e-6)


# ---------------------------------------------------------------------------
# Globalisation, failure semantics and diagnostics
# ---------------------------------------------------------------------------


class FailureSemanticsTests(unittest.TestCase):
    """Budgets, limits, bad callbacks and the status vocabulary."""

    STATUSES = {
        "converged",
        "max_iterations",
        "budget_exhausted",
        "stagnation",
        "nonfinite",
        "singular",
        "invalid_structure",
        "unsupported",
        "infeasible_certified",
        "suspected_infeasible",
    }

    def test_iteration_limit_is_not_success(self) -> None:
        """A limit of two iterations: max_iterations, not converged, finite x."""
        r = minimize_interior_point(mi25(), (0.0, 0.5), max_iterations=2)
        self.assertEqual(r.status, "max_iterations")
        self.assertFalse(r.converged)
        self.assertTrue(all(math.isfinite(v) for v in r.x))
        self.assertGreater(r.kkt.max_scaled, TOL)
        self.assertIn(r.status, self.STATUSES)

    def test_budget_exhausted_keeps_the_last_valid_state(self) -> None:
        """A small evaluation budget stops cleanly; the budget is never exceeded."""
        base = mi25()
        for budget in (6, 12, 20):
            problem = NonlinearProblem(
                base.dimension,
                base.objective,
                base.gradient,
                hessian=base.hessian,
                inequality=base.inequality,
                max_evaluations=budget,
            )
            r = minimize_interior_point(problem, (0.0, 0.5))
            self.assertEqual(r.status, "budget_exhausted", budget)
            self.assertFalse(r.converged)
            self.assertLessEqual(r.counts.total, budget)
            self.assertEqual(r.evaluations, r.counts.total)
            self.assertTrue(all(math.isfinite(v) for v in r.x))
        # The budget of the full solve is adequate and then the solve converges.
        full = minimize_interior_point(mi25(), (0.0, 0.5))
        self.assertEqual(full.status, "converged")
        enough = NonlinearProblem(
            base.dimension,
            base.objective,
            base.gradient,
            hessian=base.hessian,
            inequality=base.inequality,
            max_evaluations=full.counts.total,
        )
        self.assertEqual(
            minimize_interior_point(enough, (0.0, 0.5)).status, "converged"
        )

    def test_start_outside_the_domain_is_nonfinite(self) -> None:
        """A start where the objective raises: nonfinite, never converged."""
        r = minimize_interior_point(mi29(), (-1.0,))
        self.assertEqual(r.status, "nonfinite")
        self.assertFalse(r.converged)
        self.assertEqual(r.x, (-1.0,))

    def test_nan_objective_trial_is_rejected_and_state_kept(self) -> None:
        """A NaN objective beyond x = 1.5 rejects trials; the iterate never crosses."""
        problem = NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2 if x[0] <= 1.5 else math.nan,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0,),),
            upper=(1.5,),
        )
        r = minimize_interior_point(problem, (0.0,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 1.5, delta=1e-6)
        self.assertAlmostEqual(r.upper_multipliers[0], 1.0, delta=1e-6)
        self.assertLessEqual(r.x[0], 1.5 + 1e-7)

    def test_asymmetric_hessian_and_derivative_check(self) -> None:
        """An asymmetric Hessian is invalid_structure; so is a wrong gradient."""
        asym = NonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            hessian=lambda x: ((2.0, 0.5), (0.0, 2.0)),
            lower=(-1.0, -1.0),
        )
        r = minimize_interior_point(asym, (0.3, 0.2))
        self.assertEqual(r.status, "invalid_structure")
        self.assertFalse(r.converged)
        flipped = NonlinearProblem(
            1,
            lambda x: x[0] ** 2,
            lambda x: (-2.0 * x[0],),
            hessian=lambda x: ((2.0,),),
            lower=(-1.0,),
        )
        checked = minimize_interior_point(flipped, (0.5,), check_derivatives=True)
        self.assertEqual(checked.status, "invalid_structure")

    def test_wrong_multiplier_sign_in_the_problem_is_not_hidden(self) -> None:
        """A constraint written as -g <= 0 (wrong direction) gives a different point."""
        wrong = NonlinearProblem(
            1,
            lambda x: (x[0] - 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 2.0),),
            hessian=lambda x: ((2.0,),),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (1.0 - x[0],),
                jacobian=lambda x: ((-1.0,),),
                hessian=zero_hessian(1),
            ),
        )
        r = minimize_interior_point(wrong, (3.0,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)
        self.assertAlmostEqual(r.inequality_multipliers[0], 0.0, delta=1e-6)

    def test_converged_means_the_original_residual_not_the_barrier(self) -> None:
        """Convergence is decided on the original residual, recomputed here."""
        r = minimize_interior_point(mi23(), (0.0,))
        self.assertEqual(r.status, "converged")
        self.assertLessEqual(r.kkt.max_scaled, TOL)
        recomputed = nlp_kkt_residual(
            mi23(), r.x, r.equality_multipliers, r.inequality_multipliers
        )
        self.assertLessEqual(recomputed.max_scaled, 2 * TOL)
        # Every recorded iterate before the last had a scaled KKT residual
        # above the tolerance: nothing stopped on a smaller barrier measure.
        self.assertTrue(all(rec.kkt_residual > TOL for rec in r.history))
        # History semantics.
        self.assertEqual(len(r.history), r.accepted_steps)
        self.assertTrue(all(rec.accepted for rec in r.history))
        mus = [rec.mu for rec in r.history]
        self.assertEqual(mus, sorted(mus, reverse=True))
        self.assertLess(r.mu, 1e-7)

    def test_linear_objective_on_a_disc_from_infeasible_starts(self) -> None:
        """Minimize -x - 2y on the unit disc: x = (1, 2) / sqrt 5, nu = sqrt 5 / 2.

        Derivation: stationarity (-1, -2) + 2 nu (x, y) = 0 puts x on the ray
        through (1, 2); the active row gives |x| = 1; nu = 1 / (2 x_1) = sqrt 5 / 2.
        The starts are far outside the disc: the merit function has to count
        the decrease of the violation (a previous version counted only the
        equality part and stalled at a step of 1e-12).
        """
        root = math.sqrt(5.0)
        problem = NonlinearProblem(
            2,
            lambda x: -x[0] - 2.0 * x[1],
            lambda x: (-1.0, -2.0),
            hessian=lambda x: ((0.0, 0.0), (0.0, 0.0)),
            inequality=ConstraintBlock(
                "inequality",
                1,
                lambda x: (x[0] ** 2 + x[1] ** 2 - 1.0,),
                jacobian=lambda x: ((2.0 * x[0], 2.0 * x[1]),),
                hessian=lambda x, w: ((2.0 * w[0], 0.0), (0.0, 2.0 * w[0])),
            ),
        )
        for start in ((10.0, 10.0), (30.0, -20.0), (-5.0, 8.0), (3.0, 0.0)):
            r = minimize_interior_point(problem, start)
            self.assertEqual(r.status, "converged", start)
            self.assertAlmostEqual(r.x[0], 1.0 / root, delta=1e-6)
            self.assertAlmostEqual(r.x[1], 2.0 / root, delta=1e-6)
            self.assertAlmostEqual(r.inequality_multipliers[0], root / 2.0, delta=1e-6)
            self.assertAlmostEqual(r.value, -root, delta=1e-6)

    def test_hyperbola_from_seeded_starts(self) -> None:
        """Minimize x^2 + y^2 subject to x y = 1: all twelve seeded starts converge.

        Closed form: x^2 + y^2 >= 2 |x y| = 2 with equality at |x| = |y| = 1 of
        the same sign (a global minimum, two of them); stationarity 2 x + lambda
        y = 0 at x = y gives lambda = -2. The starts are the stream of
        ``random.Random(1)``; a method without the penalty term of the merit
        function failed one of them.
        """
        problem = NonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (x[0] * x[1] - 1.0,),
                jacobian=lambda x: ((x[1], x[0]),),
                hessian=lambda x, w: ((0.0, w[0]), (w[0], 0.0)),
            ),
        )
        rng = random.Random(1)
        for _ in range(12):
            start = (rng.uniform(-6.0, 6.0), rng.uniform(-6.0, 6.0))
            r = minimize_interior_point(problem, start, max_iterations=100)
            self.assertEqual(r.status, "converged", start)
            self.assertAlmostEqual(abs(r.x[0]), 1.0, delta=1e-6)
            self.assertAlmostEqual(r.x[0], r.x[1], delta=1e-6)
            self.assertAlmostEqual(r.equality_multipliers[0], -2.0, delta=1e-6)
            self.assertAlmostEqual(r.value, 2.0, delta=1e-6)

    def test_indefinite_hessian_gets_a_recorded_shift(self) -> None:
        """Min -x^2 on [-1, 2]: negative curvature at the start needs a primal shift."""
        problem = NonlinearProblem(
            1,
            lambda x: -(x[0] ** 2),
            lambda x: (-2.0 * x[0],),
            hessian=lambda x: ((-2.0,),),
            lower=(-1.0,),
            upper=(2.0,),
        )
        r = minimize_interior_point(problem, (0.5,))
        self.assertEqual(r.status, "converged")
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)
        self.assertEqual(r.diagnostics.max_dual_shift, 0.0)
        self.assertGreater(r.diagnostics.max_primal_shift, 0.0)
        self.assertGreater(r.diagnostics.regularization_events, 0)
        self.assertTrue(any(rec.primal_shift > 0 for rec in r.history))
        # The point is a KKT point of the ORIGINAL problem (shifts are not in it).
        check = nlp_kkt_residual(
            problem, r.x, (), (), r.lower_multipliers, r.upper_multipliers
        )
        self.assertLessEqual(check.max_scaled, 2 * TOL)

    def test_determinism(self) -> None:
        """Two runs give identical records (compared by repr: no NaN equality)."""
        a = minimize_interior_point(mi25(), (0.0, 0.5))
        b = minimize_interior_point(mi25(), (0.0, 0.5))
        self.assertEqual(repr(a), repr(b))

    def test_argument_validation(self) -> None:
        """Bad tolerances, starts and multipliers raise."""
        with self.assertRaises(ValueError):
            minimize_interior_point(mi23(), (0.0,), tolerance=0.0)
        with self.assertRaises(ValueError):
            minimize_interior_point(mi23(), (0.0, 1.0))
        with self.assertRaises(ValueError):
            minimize_interior_point(mi23(), (0.0,), inequality_multipliers0=(-1.0,))
        with self.assertRaises(TypeError):
            minimize_interior_point(mi23(), (0.0,), max_iterations=2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            minimize_interior_point(mi23(), (0.0,), constraint_scaling="auto")  # type: ignore[arg-type]


class ScalingTests(unittest.TestCase):
    """Scales and the unscaled residual components."""

    def test_scaled_stationarity_matches_the_definition(self) -> None:
        """Scaled stationarity is omega s_j |r_j| / s_d (formula written here)."""
        problem = NonlinearProblem(
            2,
            lambda x: x[0] ** 2 + x[1] ** 2,
            lambda x: (2.0 * x[0], 2.0 * x[1]),
            variable_scale=(10.0, 0.1),
            objective_scale=3.0,
        )
        r = nlp_kkt_residual(problem, (1.0, 2.0))
        self.assertEqual(r.stationarity, 4.0)
        self.assertEqual(r.scaled_stationarity, max(3.0 * 10.0 * 2.0, 3.0 * 0.1 * 4.0))
        # Large multipliers raise s_d = max(1, (|lam| + |nu|) / (100 (m + p))).
        big = NonlinearProblem(
            1,
            lambda x: x[0],
            lambda x: (1.0,),
            equality=ConstraintBlock(
                "equality", 1, lambda x: (x[0],), jacobian=lambda x: ((1.0,),)
            ),
        )
        r = nlp_kkt_residual(big, (0.0,), (-1.0 + 1e-3,))
        self.assertAlmostEqual(r.stationarity, 1e-3, places=15)
        self.assertEqual(r.multiplier_scale, 1.0)
        r = nlp_kkt_residual(big, (0.0,), (-1000.0,))
        self.assertEqual(r.multiplier_scale, 10.0)
        self.assertEqual(r.scaled_stationarity, 999.0 / 10.0)

    def test_constraint_scale_enters_the_scaled_violation_only(self) -> None:
        """Scaled violation is t |c|; the unscaled one is |c|."""
        problem = NonlinearProblem(
            1,
            lambda x: 0.0,
            lambda x: (0.0,),
            equality=ConstraintBlock(
                "equality",
                1,
                lambda x: (1e-6 * x[0],),
                jacobian=lambda x: ((1e-6,),),
                scale=(1e6,),
            ),
        )
        r = nlp_kkt_residual(problem, (2.0,), (0.0,))
        self.assertAlmostEqual(r.equality_violation, 2e-6, places=18)
        self.assertAlmostEqual(r.scaled_equality, 2.0, places=12)

    def test_bound_multipliers_are_separate_from_the_user_rows(self) -> None:
        """Bound multipliers are returned in their own fields, not in nu."""
        problem = NonlinearProblem(
            2,
            lambda x: (x[0] - 3.0) ** 2 + (x[1] + 2.0) ** 2,
            lambda x: (2.0 * (x[0] - 3.0), 2.0 * (x[1] + 2.0)),
            hessian=lambda x: ((2.0, 0.0), (0.0, 2.0)),
            lower=(-math.inf, -1.0),
            upper=(2.0, math.inf),
        )
        # The second start violates both bounds (an infeasible start).
        for start in ((0.0, 0.0), (5.0, -7.0)):
            r = minimize_interior_point(problem, start)
            self.assertEqual(r.status, "converged", start)
            self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)
        # x <= 2 active: nu_up = -2 (x - 3) = 2; y >= -1 active: nu_lo = 2 (y + 2) = 2.
        self.assertAlmostEqual(r.x[0], 2.0, delta=1e-6)
        self.assertAlmostEqual(r.x[1], -1.0, delta=1e-6)
        self.assertAlmostEqual(r.upper_multipliers[0], 2.0, delta=1e-6)
        self.assertAlmostEqual(r.lower_multipliers[1], 2.0, delta=1e-6)
        self.assertEqual((r.lower_multipliers[0], r.upper_multipliers[1]), (0.0, 0.0))
        self.assertEqual(r.inequality_multipliers, ())
        self.assertEqual(
            set(r.diagnostics.active_inequalities), {"upper[0]", "lower[1]"}
        )


@unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is not installed")
class OptionalScipyComparison(unittest.TestCase):
    """A comparison with SciPy's SLSQP; never the oracle of record."""

    def test_mi25_against_slsqp(self) -> None:
        """The two solvers agree on the MI-25 point within a loose tolerance."""
        import numpy as np
        from scipy.optimize import NonlinearConstraint, minimize

        constraint = NonlinearConstraint(lambda z: z[0] ** 2 + z[1] ** 2, -np.inf, 1.0)
        reference = minimize(
            lambda z: (z[0] - 2.0) ** 2 + z[1] ** 2,
            np.array([0.0, 0.5]),
            method="SLSQP",
            constraints=[constraint],
        )
        ours = minimize_interior_point(mi25(), (0.0, 0.5))
        self.assertEqual(ours.status, "converged")
        self.assertAlmostEqual(ours.x[0], float(reference.x[0]), delta=1e-4)
        self.assertAlmostEqual(ours.x[1], float(reference.x[1]), delta=1e-4)


if __name__ == "__main__":
    unittest.main()
