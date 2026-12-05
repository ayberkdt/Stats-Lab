"""Tests of the regularized approximation and the operator route (ADR-0449).

Part 1, the opt-in Tikhonov-regularized approximation of the bilevel
derivative: it tends to the certified derivative as the ridge parameter goes
to zero (rate and envelope checked against exact ``Fraction`` solves), exists
where the certified route refuses, and is never labelled certified.

Part 2, the operator route of the solution-derivative certificate: tangent and
adjoint by MINRES on a KKT operator. It agrees with the dense route on the
fixtures MI-31 to MI-35, refuses where the dense route refuses, accepts a
solve only on a blockwise residual, and runs at ``n = 10^4`` under the
no-dense guard against an independent sparse Cholesky route.

Expected values come from ``math_infra_oracles`` (exact fractions), closed
forms written here and, at ``n = 10^4``, from free-variable elimination with
``sparse_cholesky``; none comes from the module under test.
"""

from __future__ import annotations

import math
import random
import types
import unittest
from contextlib import contextmanager
from fractions import Fraction
from unittest import mock

import math_infra_oracles as oracles
from linalg_helpers import no_dense_guard
from test_solution_derivatives import (
    bound_point,
    bound_problem,
    circle_problem,
    equality_problem,
    quartic_problem,
    ridge_problem,
)

from uncertis.numerics import (
    OPERATOR_NOT_ESTABLISHED,
    OPERATOR_SINGULAR_WITNESS,
    REGULARIZED_LABEL,
    ApproximateBilevelResult,
    BilevelObjective,
    BilevelResult,
    InnerSolution,
    KKTPoint,
    OperatorDerivativeCertificate,
    OperatorKKTProblem,
    ParametricKKTProblem,
    RegularizedDerivativeCertificate,
    SolutionDerivativeInputError,
    kkt_solution_map,
    operator_kkt_solution_map,
    operator_problem_from_dense,
    regularized_kkt_solution_map,
)
from uncertis.numerics.implicit import kkt as sd
from uncertis.numerics.linalg import (
    DenseOperator,
    ScaledOperator,
    from_triplets,
    sparse_cholesky,
    sparse_poisson_1d,
)

Q = Fraction


@contextmanager
def no_dense_assembly():
    """Make every dense KKT entry point of the module raise if it is called.

    ``no_dense_guard`` sees only ``materialize``; the module never calls it. The
    dense assembler ``_block_kkt``, the dense LU, the dense QR and the stacked
    ridge builder are the ways a dense ``K`` could be formed or factored here;
    a call of any of them inside the block fails the test.
    """

    def forbidden(*args, **kwargs):
        raise AssertionError("a dense KKT routine was called on the operator route")

    with (
        mock.patch.object(sd, "_block_kkt", forbidden),
        mock.patch.object(sd, "lu_solve", forbidden),
        mock.patch.object(sd, "householder_qr", forbidden),
        mock.patch.object(sd, "_stacked_ridge", forbidden),
    ):
        yield


def inf_norm(values):
    """Return the maximum absolute entry."""
    return max(abs(v) for v in values)


def exact_tikhonov(k, r, alpha):
    """Return ``-(K'K + alpha I)^-1 K' r`` in exact fractions (independent route)."""
    kt = oracles.transpose(k)
    gram = oracles.mat_mul(kt, k)
    n = len(k)
    shifted = tuple(
        tuple(gram[i][j] + (alpha if i == j else 0) for j in range(n)) for i in range(n)
    )
    return tuple(-v for v in oracles.solve(shifted, oracles.mat_vec(kt, r)))


def duplicated_rows_problem():
    """Return ``min |x|^2/2`` with ``x1 + x2 = theta`` stated twice (no LICQ)."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0], x[1]),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
        lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
        equality=lambda x, th: (x[0] + x[1] - th[0], x[0] + x[1] - th[0]),
        equality_jacobian=lambda x, th: ((1.0, 1.0), (1.0, 1.0)),
        equality_theta=lambda x, th: ((-1.0,), (-1.0,)),
    )


# ---------------------------------------------------------------------------
# Part 1: regularized approximation
# ---------------------------------------------------------------------------


class RegularizedRateTests(unittest.TestCase):
    """The regularized derivative tends to the certified one at a known rate."""

    def setUp(self):
        """Build MI-32 (equality) and its exact Fraction data."""
        self.o = oracles.mi_32()
        theta = float(self.o["theta"])
        self.point = KKTPoint((theta / 2, theta / 2), (theta,), (-theta / 2,))
        self.k = self.o["kkt_matrix"]
        self.r = self.o["residual_theta"]
        self.exact = self.o["dz_dtheta"]

    def test_matches_the_exact_tikhonov_solution(self):
        """MI-32: dz_alpha equals -(K'K + alpha I)^-1 K' R_theta for several alpha."""
        for alpha in (Q(1, 10), Q(1, 1000), Q(1, 10**6)):
            rmap = regularized_kkt_solution_map(
                equality_problem(), self.point, regularization=float(alpha)
            )
            self.assertEqual(rmap.solve_status, "converged", rmap.reason)
            got = rmap.jvp((1.0,)).dz
            want = exact_tikhonov(self.k, self.r, alpha)
            for g, w in zip(got, want, strict=True):
                self.assertLessEqual(abs(g - float(w)), 1e-12, (alpha, g, w))

    def test_error_is_linear_in_alpha_and_inside_the_envelope(self):
        """The error is ~ alpha K^-3 r: ratio 2 under halving, below the bound."""
        inv = oracles.inverse(self.k)
        inv_f = math.sqrt(sum(float(v) ** 2 for row in inv for v in row))
        r_norm = math.sqrt(sum(float(v) ** 2 for v in self.r))
        errors = {}
        for j in range(3, 9):
            alpha = Q(1, 10**j)
            dz = exact_tikhonov(self.k, self.r, alpha)
            errors[j] = inf_norm(
                [float(a - b) for a, b in zip(dz, self.exact, strict=True)]
            )
            self.assertLessEqual(errors[j], float(alpha) * inv_f**3 * r_norm)
        # alpha divided by ten divides the error by ten (linear rate).
        for j in range(3, 8):
            ratio = errors[j] / errors[j + 1]
            self.assertGreater(ratio, 9.5)
            self.assertLess(ratio, 10.5)
        # The module reproduces that error and reports it as exact_difference.
        for j in (3, 5, 7):
            rmap = regularized_kkt_solution_map(
                equality_problem(), self.point, regularization=10.0**-j
            )
            tangent = rmap.jvp((1.0,))
            self.assertAlmostEqual(tangent.exact_difference, errors[j], delta=1e-10)
            self.assertEqual(len(tangent.exact_dz), 3)

    def test_ill_conditioned_k_is_solved_without_squaring_the_condition(self):
        """cond(K) = 1e7 with alpha = 1e-16: error 1e-8 relative to exact fractions.

        ``K = R diag(1, 1e-7) R'`` with a rotation of tangent 3/4. Forming
        ``K'K + alpha I`` and solving it by LU gave a relative error of 1e-3
        against the exact Tikhonov solution (reviewer measurement); the stacked
        QR does not square the condition number.
        """
        c, s = Fraction(4, 5), Fraction(3, 5)
        eps = Fraction(1, 10**7)
        d = (Fraction(1), eps)
        rot = ((c, -s), (s, c))
        exact_k = [
            [sum(rot[i][t] * d[t] * rot[j][t] for t in range(2)) for j in range(2)]
            for i in range(2)
        ]
        kf = tuple(tuple(float(v) for v in row) for row in exact_k)
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (
                kf[0][0] * x[0] + kf[0][1] * x[1] - th[0],
                kf[1][0] * x[0] + kf[1][1] * x[1],
            ),
            lagrangian_hessian=lambda x, lam, nu, th: kf,
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,), (0.0,)),
        )
        for alpha in (1e-8, 1e-16):
            reg = regularized_kkt_solution_map(
                problem, KKTPoint((0.0, 0.0), (0.0,)), regularization=alpha
            )
            self.assertEqual(reg.solve_status, "converged", reg.reason)
            got = reg.jvp((1.0,)).dz
            k_used = [[Q(v) for v in row] for row in kf]
            want = exact_tikhonov(k_used, (Q(-1), Q(0)), Q(alpha))
            scale = max(abs(float(w)) for w in want)
            error = max(abs(g - float(w)) for g, w in zip(got, want, strict=True))
            self.assertLessEqual(error / scale, 1e-8, alpha)

    def test_ridge_scalar_closed_form(self):
        """MI-31: dx_alpha/dtheta = K/(K^2 + alpha) with K = 1 + lambda."""
        o = oracles.mi_31()
        theta, lam = float(o["theta"]), float(o["lambda"])
        point = KKTPoint((float(o["x"]),), (theta, lam))
        k = 1 + o["lambda"]
        for alpha in (Q(1, 100), Q(1, 10**6)):
            rmap = regularized_kkt_solution_map(
                ridge_problem(), point, regularization=float(alpha)
            )
            got = rmap.jvp((1.0, 0.0)).dx[0]
            want = float(k / (k * k + alpha))
            self.assertLessEqual(abs(got - want), 1e-14)
        # And the adjoint: a goal gradient with the same closed form.
        rmap = regularized_kkt_solution_map(ridge_problem(), point, regularization=0.01)
        goal = rmap.vjp((1.0,))
        self.assertAlmostEqual(
            goal.gradient[0], float(k / (k * k + Q(1, 100))), places=14
        )

    def test_dot_test_holds_exactly_for_the_regularized_pair(self):
        """<w, J d> = <J' w, d> for the regularized J, also with an inequality row."""
        rmap = regularized_kkt_solution_map(
            equality_problem(), self.point, regularization=1e-3
        )
        self.assertEqual(rmap.dot_test().status, "converged")
        mixed = regularized_kkt_solution_map(
            circle_problem(),
            KKTPoint((1.0, 0.0), (3.0,), (), (1.0,)),
            regularization=1e-3,
        )
        self.assertEqual(mixed.solve_status, "converged", mixed.reason)
        self.assertEqual(mixed.dot_test().status, "converged")

    def test_difference_to_the_exact_gradient_is_reported(self):
        """The vjp reports both gradients and their difference where one exists."""
        rmap = regularized_kkt_solution_map(
            equality_problem(), self.point, regularization=1e-4
        )
        goal = rmap.vjp((1.0, 0.0), (1.0,))
        exact = kkt_solution_map(equality_problem(), self.point).vjp((1.0, 0.0), (1.0,))
        self.assertEqual(goal.exact_gradient, exact.gradient)
        self.assertAlmostEqual(
            goal.exact_difference, abs(goal.gradient[0] - exact.gradient[0]), places=15
        )
        self.assertGreater(goal.exact_difference, 0.0)
        self.assertLess(goal.exact_difference, 1e-3)


class RegularizedNeverCertifiedTests(unittest.TestCase):
    """The regularized result never carries the certified label."""

    def test_no_status_field_and_certified_is_false(self):
        """Results have solve_status, not status; certified is False everywhere."""
        point = KKTPoint((1.5, 1.5), (3.0,), (-1.5,))
        rmap = regularized_kkt_solution_map(
            equality_problem(), point, regularization=1e-6
        )
        tangent = rmap.jvp((1.0,))
        adjoint = rmap.vjp((1.0, 0.0), (0.0,))
        for item in (rmap, tangent, adjoint):
            self.assertIs(item.certified, False)
            self.assertFalse(hasattr(item, "status"))
        self.assertIs(tangent.certificate.certified, False)
        self.assertEqual(tangent.certificate.label, REGULARIZED_LABEL)
        self.assertEqual(tangent.certificate.regularization, 1e-6)
        self.assertIn("approximation", tangent.certificate.derivative_source)
        self.assertNotIsInstance(
            tangent.certificate,
            type(kkt_solution_map(equality_problem(), point).certificate),
        )

    def test_a_certified_flag_cannot_be_set(self):
        """Constructing a regularized certificate with certified=True is refused."""
        with self.assertRaises(ValueError):
            RegularizedDerivativeCertificate(
                1e-3, "active", (), (), "converged", certified=True
            )

    def test_inputs_are_validated(self):
        """A non-positive ridge parameter and an unknown policy are caller errors."""
        point = bound_point(1.0)
        for alpha in (0.0, -1.0, float("nan"), True, "x"):
            with self.assertRaises(SolutionDerivativeInputError):
                regularized_kkt_solution_map(
                    bound_problem(), point, regularization=alpha
                )
        with self.assertRaises(SolutionDerivativeInputError):
            regularized_kkt_solution_map(
                bound_problem(), point, regularization=1e-3, weak_rows="both"
            )

    def test_a_record_that_is_not_a_solution_is_refused(self):
        """Regularization cannot repair a record that is not a KKT point."""
        far = regularized_kkt_solution_map(
            quartic_problem(), KKTPoint((5.0,), (1.0,)), regularization=1e-6
        )
        self.assertEqual(far.solve_status, "unsupported")
        self.assertIsNone(far.jvp((1.0,)).dz)
        self.assertIsNone(far.vjp((1.0,)).gradient)
        # An inequality that is violated is refused as well.
        violated = regularized_kkt_solution_map(
            bound_problem(), KKTPoint((-1.0,), (0.5,), (), (0.0,)), regularization=1e-6
        )
        self.assertNotEqual(violated.solve_status, "converged")
        # A NaN goal is nonfinite, not an exception.
        good = regularized_kkt_solution_map(
            bound_problem(), bound_point(1.0), regularization=1e-6
        )
        self.assertEqual(good.vjp((float("nan"),)).solve_status, "nonfinite")


def flat_problem():
    """Return ``f = (x1 + x2 - theta)^2 / 2``: ``H`` is singular everywhere."""
    return ParametricKKTProblem(
        gradient=lambda x, th: (x[0] + x[1] - th[0], x[0] + x[1] - th[0]),
        lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 1.0), (1.0, 1.0)),
        lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,), (-1.0,)),
    )


class RegularizedNonKKTRecordTests(unittest.TestCase):
    """Records that are not KKT points are refused when the Newton test is skipped.

    The certified route stops before its Newton-correction test and, with no
    constraint term, has no scaled stationarity test (reviewer cases).
    """

    def test_bound_problem_non_stationary_weak_row(self):
        """MI-33 at x = 0, nu = 0, theta = 5: the gradient is -5, not stationary."""
        point = KKTPoint((0.0,), (5.0,), (), (0.0,))
        self.assertEqual(
            kkt_solution_map(bound_problem(), point).status, "nondifferentiable"
        )
        for policy in ("active", "inactive"):
            with self.subTest(policy=policy):
                reg = regularized_kkt_solution_map(
                    bound_problem(), point, regularization=1e-8, weak_rows=policy
                )
                self.assertEqual(reg.solve_status, "unsupported", reg.reason)
                self.assertIsNone(reg.jvp((1.0,)).dz)

    def test_bilevel_approximate_refuses_the_same_record(self):
        """BilevelObjective.approximate on that record is refused, no gradient."""
        objective = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((0.0,), th, (), (0.0,)), True, "converged"
            ),
            bound_problem(),
            lambda p: p.x[0],
            lambda p: ((1.0,), (), (0.0,), (0.0,)),
        )
        result = objective.approximate((5.0,), regularization=1e-8)
        self.assertEqual(result.solve_status, "unsupported", result.reason)
        self.assertIsNone(result.gradient)
        self.assertFalse(result.certified)

    def test_singular_hessian_non_solution(self):
        """A singular Hessian with gradient (0.5, 0.5): x1 + x2 = 2.5, not 2."""
        point = KKTPoint((1.0, 1.5), (2.0,))
        self.assertEqual(kkt_solution_map(flat_problem(), point).status, "singular")
        reg = regularized_kkt_solution_map(flat_problem(), point, regularization=1e-6)
        self.assertEqual(reg.solve_status, "unsupported", reg.reason)

    def test_rounding_level_residual_at_a_degenerate_point_is_accepted(self):
        """A weakly active row with stationarity residual 1e-12 at |grad f| scale 1e3.

        ``f = x'Hx/2 - t'x``, ``H = [[2, 1], [1, 2]]``, ``x1 >= 0``, record
        ``x = (0, 1000)``, ``nu = 0``, ``t = (1000 - e, 2000)``: the residual is
        ``e`` in the first row, rounding level against ``|H| |x| = 3000``. Both
        weak-row policies must accept it (the multiplier limit is in multiplier
        units, not the primal floor); the genuine non-KKT records of the
        neighbouring tests are still refused.
        """
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (
                2.0 * x[0] + x[1] - th[0],
                x[0] + 2.0 * x[1] - th[1],
            ),
            lagrangian_hessian=lambda x, lam, nu, th: ((2.0, 1.0), (1.0, 2.0)),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0, 0.0), (0.0, -1.0)),
            inequality=lambda x, th: (-x[0],),
            inequality_jacobian=lambda x, th: ((-1.0, 0.0),),
            inequality_theta=lambda x, th: ((0.0, 0.0),),
        )
        for residual in (0.0, 1e-12, 1e-10):
            point = KKTPoint((0.0, 1000.0), (1000.0 - residual, 2000.0), (), (0.0,))
            self.assertEqual(
                kkt_solution_map(problem, point).status, "nondifferentiable"
            )
            for policy in ("active", "inactive"):
                with self.subTest(residual=residual, policy=policy):
                    reg = regularized_kkt_solution_map(
                        problem, point, regularization=1e-8, weak_rows=policy
                    )
                    self.assertEqual(reg.solve_status, "converged", reg.reason)

    def test_huge_hessian_entry_off_the_active_row_does_not_hide_a_residual(self):
        """``H = diag(1, S)``, ``x1 >= 0``, record ``x = (0, 1)``, ``nu = 0``.

        The gradient in row 1 is ``-g``: the true solution is the interior
        point ``x1 = g``, so the record is not a KKT point. The coordinate that
        carries ``S`` is touched by no active row and must not enlarge the
        multiplier limit (a global ``|H|_inf |x|_inf`` accepted these records at
        alpha 1e-12).
        """
        for scale, g in ((1e8, 0.5), (1e10, 50.0), (1.0, 0.5)):
            problem = ParametricKKTProblem(
                gradient=lambda x, th, s=scale, g=g: (x[0] - g, s * (x[1] - 1.0)),
                lagrangian_hessian=lambda x, lam, nu, th, s=scale: (
                    (1.0, 0.0),
                    (0.0, s),
                ),
                lagrangian_mixed=lambda x, lam, nu, th: ((-1.0,), (0.0,)),
                inequality=lambda x, th: (-x[0],),
                inequality_jacobian=lambda x, th: ((-1.0, 0.0),),
                inequality_theta=lambda x, th: ((0.0,),),
            )
            point = KKTPoint((0.0, 1.0), (0.0,), (), (0.0,))
            self.assertEqual(
                kkt_solution_map(problem, point).status, "nondifferentiable"
            )
            for policy in ("active", "inactive"):
                for alpha in (1e-6, 1e-12):
                    with self.subTest(scale=scale, policy=policy, alpha=alpha):
                        reg = regularized_kkt_solution_map(
                            problem, point, regularization=alpha, weak_rows=policy
                        )
                        self.assertEqual(reg.solve_status, "unsupported", reg.reason)

    def test_true_solutions_of_the_same_problems_are_still_differentiated(self):
        """The closeness test does not refuse genuine degenerate solutions."""
        on_set = regularized_kkt_solution_map(
            flat_problem(), KKTPoint((1.0, 1.0), (2.0,)), regularization=1e-6
        )
        self.assertEqual(on_set.solve_status, "converged", on_set.reason)
        # Minimum-norm direction of x1 + x2 = theta: (1/2, 1/2).
        dz = on_set.jvp((1.0,)).dz
        self.assertLessEqual(abs(dz[0] - 0.5) + abs(dz[1] - 0.5), 1e-4)
        kink = regularized_kkt_solution_map(
            bound_problem(), KKTPoint((0.0,), (0.0,), (), (0.0,)), regularization=1e-8
        )
        self.assertEqual(kink.solve_status, "converged", kink.reason)


class RegularizedDegenerateTests(unittest.TestCase):
    """Where the certified route refuses, the regularized one exists and says so."""

    def test_weakly_active_bound_both_sides(self):
        """MI-33 at theta = 0: certified refuses; the two policies give 0 and 1."""
        o = oracles.mi_33()
        point = bound_point(0.0)
        certified = kkt_solution_map(bound_problem(), point)
        self.assertEqual(certified.status, "nondifferentiable")
        left = regularized_kkt_solution_map(
            bound_problem(), point, regularization=1e-10, weak_rows="active"
        )
        right = regularized_kkt_solution_map(
            bound_problem(), point, regularization=1e-10, weak_rows="inactive"
        )
        for rmap in (left, right):
            self.assertEqual(rmap.solve_status, "converged", rmap.reason)
            self.assertIs(rmap.certified, False)
            self.assertEqual(rmap.certificate.exact_status, "nondifferentiable")
            self.assertEqual(rmap.certificate.weakly_active, (0,))
            self.assertIsNone(rmap.jvp((1.0,)).exact_difference)
        # Active: the bound acts as x = 0, the derivative of theta < 0 side.
        self.assertEqual(left.certificate.active, (0,))
        self.assertAlmostEqual(
            left.jvp((1.0,)).dx[0], float(o["left_derivative_at_zero"]), places=8
        )
        # Inactive: the derivative of the theta > 0 side.
        self.assertEqual(right.certificate.active, ())
        self.assertAlmostEqual(
            right.jvp((1.0,)).dx[0], float(o["right_derivative_at_zero"]), places=8
        )
        self.assertEqual(left.certificate.weak_rows, "active")
        self.assertEqual(right.certificate.weak_rows, "inactive")

    def test_circle_switch_point(self):
        """MI-35 at theta = 1: the two policies give the two one-sided derivatives."""
        o = oracles.mi_35()
        point = KKTPoint((1.0, 0.0), (1.0,), (), (0.0,))
        self.assertEqual(
            kkt_solution_map(circle_problem(), point).status, "nondifferentiable"
        )
        active = regularized_kkt_solution_map(
            circle_problem(), point, regularization=1e-10, weak_rows="active"
        )
        inactive = regularized_kkt_solution_map(
            circle_problem(), point, regularization=1e-10, weak_rows="inactive"
        )
        for got, want in (
            (active.jvp((1.0,)).dx, o["dx_dtheta_active"]),
            (inactive.jvp((1.0,)).dx, o["dx_dtheta_inactive"]),
        ):
            for g, w in zip(got, want, strict=True):
                self.assertAlmostEqual(g, float(w), places=7)

    def test_singular_quartic_exists_but_can_be_wrong(self):
        """MI-34: K = 0; the regularized derivative exists (0), the truth is 1."""
        o = oracles.mi_34()
        point = KKTPoint((1.0,), (1.0,))
        self.assertEqual(kkt_solution_map(quartic_problem(), point).status, "singular")
        rmap = regularized_kkt_solution_map(
            quartic_problem(), point, regularization=1e-8
        )
        self.assertEqual(rmap.solve_status, "converged")
        self.assertEqual(rmap.certificate.exact_status, "singular")
        tangent = rmap.jvp((1.0,))
        # R_theta = 0 at the solution, so the regularized solve returns 0: an
        # approximation that is wrong against the true derivative 1, which is
        # why it is labelled uncertified.
        self.assertEqual(tangent.dx[0], 0.0)
        self.assertEqual(float(o["true_derivative"]), 1.0)
        self.assertIs(tangent.certified, False)

    def test_dependent_constraint_rows(self):
        """A duplicated row: certified refuses; regularized gives (1/2, 1/2)."""
        point = KKTPoint((1.0, 1.0), (2.0,), (-0.5, -0.5))
        self.assertEqual(
            kkt_solution_map(duplicated_rows_problem(), point).status, "singular"
        )
        rmap = regularized_kkt_solution_map(
            duplicated_rows_problem(), point, regularization=1e-12
        )
        self.assertEqual(rmap.solve_status, "converged", rmap.reason)
        dx = rmap.jvp((1.0,)).dx
        self.assertAlmostEqual(dx[0], 0.5, places=6)
        self.assertAlmostEqual(dx[1], 0.5, places=6)


class ApproximateBilevelTests(unittest.TestCase):
    """BilevelObjective.approximate is opt-in; the ordinary call is unchanged."""

    def setUp(self):
        """Ridge bilevel problem of MI-31 and the bound problem at the kink."""
        self.o = oracles.mi_31()
        self.y = float(self.o["y"])
        self.ridge = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((th[0] / (1.0 + th[1]),), th), True, "converged", 3
            ),
            ridge_problem(),
            lambda p: (p.x[0] - self.y) ** 2 / 2.0,
            lambda p: ((p.x[0] - self.y,), (), (), (0.0, 0.0)),
        )
        self.bound = BilevelObjective(
            lambda th: InnerSolution(bound_point(th[0]), True, "converged"),
            bound_problem(),
            lambda p: (p.x[0] - 1.0) ** 2 / 2.0,
            lambda p: ((p.x[0] - 1.0,), (), (0.0,), (0.0,)),
        )

    def test_regular_case_reports_the_difference(self):
        """MI-31: approximate gradient tends to (2/9, -8/27); difference is reported."""
        exact = self.ridge((2.0, 0.5))
        self.assertIs(type(exact), BilevelResult)
        previous = None
        for alpha in (1e-1, 1e-3, 1e-5):
            result = self.ridge.approximate((2.0, 0.5), regularization=alpha)
            self.assertIsInstance(result, ApproximateBilevelResult)
            self.assertEqual(result.solve_status, "converged", result.reason)
            self.assertEqual(result.exact_status, "converged")
            self.assertEqual(result.regularization, alpha)
            self.assertIs(result.certified, False)
            self.assertFalse(hasattr(result, "status"))
            self.assertEqual(result.exact_gradient, exact.gradient)
            difference = max(
                abs(a - b) for a, b in zip(result.gradient, exact.gradient, strict=True)
            )
            self.assertAlmostEqual(result.gradient_difference, difference, places=15)
            if previous is not None:
                self.assertLess(difference, previous / 50.0)
            previous = difference
        self.assertLess(previous, 1e-4)
        self.assertEqual(self.ridge.regularized_solves, 3)

    def test_degenerate_case_exists_only_as_an_approximation(self):
        """At the kink the ordinary call refuses; approximate stays uncertified."""
        refused = self.bound((0.0,))
        self.assertEqual(refused.status, "nondifferentiable")
        self.assertIsNone(refused.gradient)
        approx = self.bound.approximate((0.0,), regularization=1e-8)
        self.assertEqual(approx.solve_status, "converged", approx.reason)
        self.assertEqual(approx.exact_status, "nondifferentiable")
        self.assertIsNone(approx.exact_gradient)
        self.assertIsNone(approx.gradient_difference)
        self.assertIs(approx.certified, False)
        self.assertEqual(approx.certificate.weakly_active, (0,))
        # (x - 1) dx/dtheta with x = 0 and the active-side derivative 0.
        self.assertAlmostEqual(approx.gradient[0], 0.0, places=6)
        right = self.bound.approximate(
            (0.0,), regularization=1e-8, weak_rows="inactive"
        )
        self.assertAlmostEqual(right.gradient[0], -1.0, places=6)

    def test_unconverged_inner_solve_is_never_differentiated(self):
        """Inner status, budget and a mismatched record behave as in the plain call."""
        called = []
        stalled = BilevelObjective(
            lambda th: InnerSolution(KKTPoint((0.1,), th), False, "max_iterations"),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: called.append(1) or ((0.0,), (), (), (0.0, 0.0)),
        )
        result = stalled.approximate((2.0, 0.5), regularization=1e-3)
        self.assertEqual(result.solve_status, "max_iterations")
        self.assertIsNone(result.gradient)
        self.assertEqual(called, [])
        limited = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((th[0] / (1.0 + th[1]),), th), True, "converged"
            ),
            ridge_problem(),
            lambda p: p.x[0],
            lambda p: ((1.0,), (), (), (0.0, 0.0)),
            max_inner_solves=1,
        )
        limited((2.0, 0.5))
        again = limited.approximate((2.0, 0.5), regularization=1e-3)
        self.assertEqual(again.solve_status, "budget_exhausted")
        wrong = BilevelObjective(
            lambda th: InnerSolution(KKTPoint((1.0,), (9.0, 0.5)), True, "converged"),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(
            wrong.approximate((2.0, 0.5), regularization=1e-3).solve_status,
            "invalid_structure",
        )

    def test_not_a_solution_is_refused(self):
        """An inaccurate inner point is not differentiated by the approximation."""
        off = BilevelObjective(
            lambda th: InnerSolution(
                KKTPoint((th[0] / (1.0 + th[1]) + 1e-3,), th), True, "converged"
            ),
            ridge_problem(),
            lambda p: 0.0,
            lambda p: ((0.0,), (), (), (0.0, 0.0)),
        )
        self.assertEqual(
            off.approximate((2.0, 0.5), regularization=1e-3).solve_status, "unsupported"
        )


# ---------------------------------------------------------------------------
# Part 2: operator route
# ---------------------------------------------------------------------------


class OperatorParityTests(unittest.TestCase):
    """The operator route agrees with the dense route on MI-31 to MI-35."""

    TOL = 1e-8

    def both(self, problem, point, **kwargs):
        """Return the dense and the operator map of one record."""
        dense = kkt_solution_map(problem, point, **kwargs)
        oper = operator_kkt_solution_map(operator_problem_from_dense(problem), point)
        return dense, oper

    def test_mi_31_ridge(self):
        """MI-31: dx/dtheta = 2/3, dx/dlambda = -8/9; gradient (2/9, -8/27); K = 3/2."""
        o = oracles.mi_31()
        point = KKTPoint((float(o["x"]),), (float(o["theta"]), float(o["lambda"])))
        dense, oper = self.both(ridge_problem(), point)
        self.assertEqual(oper.status, "converged", oper.reason)
        for d, want in (((1.0, 0.0), o["dx_dtheta"]), ((0.0, 1.0), o["dx_dlambda"])):
            got = oper.jvp(d)
            self.assertEqual(got.status, "converged")
            self.assertLessEqual(abs(got.dx[0] - float(want)), self.TOL)
            self.assertLessEqual(abs(got.dx[0] - dense.jvp(d).dx[0]), self.TOL)
        y = float(o["y"])
        grad = oper.vjp((float(o["x"]) - y,))
        for g, w in zip(grad.gradient, o["outer_gradient"], strict=True):
            self.assertLessEqual(abs(g - float(w)), self.TOL)
        cert = oper.jvp((1.0, 0.0)).certificate
        self.assertIsInstance(cert, OperatorDerivativeCertificate)
        self.assertEqual(cert.status, "converged")
        self.assertIsNone(cert.inertia)
        self.assertIsNone(cert.second_order_sufficient)
        self.assertEqual(cert.factorizations, 0)
        self.assertEqual(cert.regularization, 0.0)
        self.assertEqual(cert.krylov_method, "minres")
        self.assertGreater(cert.krylov_iterations, 0)
        self.assertGreater(cert.kkt_products, 0)
        self.assertGreater(cert.check_products, 0)
        self.assertLessEqual(cert.tangent_residual, 1e-12)
        # K = (3/2) is 1 x 1: sigma_max = sigma_min = 3/2, condition 1.
        self.assertAlmostEqual(cert.sigma_max_lower, 1.5, places=12)
        self.assertAlmostEqual(cert.sigma_min_upper, 1.5, places=12)
        self.assertAlmostEqual(cert.condition_estimate, 1.0, places=12)
        self.assertFalse(cert.singular_witness)
        self.assertIn("lower bound", cert.condition_method)
        self.assertTrue(any("second-order" in s for s in cert.assumptions))

    def test_mi_32_equality_with_extreme_singular_values(self):
        """MI-32: (1/2, 1/2, -1/2); K has |eigenvalues| 1, 1, 2 so cond_2 = 2."""
        o = oracles.mi_32()
        theta = float(o["theta"])
        point = KKTPoint((theta / 2, theta / 2), (theta,), (-theta / 2,))
        dense, oper = self.both(equality_problem(), point)
        self.assertEqual(oper.status, "converged", oper.reason)
        tangent = oper.jvp((1.0,))
        for g, w in zip(tangent.dz, o["dz_dtheta"], strict=True):
            self.assertLessEqual(abs(g - float(w)), self.TOL)
        self.assertLessEqual(abs(tangent.dx[0] + tangent.dx[1] - 1.0), self.TOL)
        # The estimates are bounds against the exact spectrum of K (eigenvalues
        # of [[1,0,1],[0,1,1],[1,1,0]] are 1, 2, -1: characteristic polynomial
        # (1 - t)(t^2 - t - 2)).
        cert = tangent.certificate
        self.assertLessEqual(cert.sigma_max_lower, 2.0 + 1e-12)
        self.assertGreaterEqual(cert.sigma_min_upper, 1.0 - 1e-12)
        self.assertLessEqual(cert.condition_estimate, 2.0 + 1e-9)
        self.assertGreaterEqual(cert.condition_estimate, 1.0)
        # No witness: nonsingularity is not established and no rank bound is
        # claimed (the certificate has no value meaning "established").
        self.assertIsNone(cert.rank_upper_bound)
        self.assertEqual(cert.nonsingularity, OPERATOR_NOT_ESTABLISHED)
        # K^2 has two distinct eigenvalues (1 and 4): the Krylov space stops at 2.
        self.assertEqual(cert.probe_steps_run, 2)
        # Adjoint and the dot identity.
        adjoint = oper.vjp((1.0, 0.0), (1.0,))
        want = dense.vjp((1.0, 0.0), (1.0,))
        self.assertLessEqual(abs(adjoint.gradient[0] - want.gradient[0]), self.TOL)
        self.assertEqual(oper.dot_test().status, "converged")

    def test_opaque_jacobians_are_not_refused(self):
        """Jacobians whose row norms cannot be read still give a converged map.

        A plain class with ``shape``, ``matvec`` and ``rmatvec`` has no row
        norms; the blockwise scale then uses a power-iteration estimate of
        ``|J|_2``. The result agrees with the dense route (MI-32 equality and
        MI-33 active bound).
        """

        class Opaque:
            """Operator that only exposes the products."""

            def __init__(self, inner):
                self.inner = inner
                self.shape = inner.shape

            def matvec(self, vector):
                return self.inner.matvec(vector)

            def rmatvec(self, vector):
                return self.inner.rmatvec(vector)

        def opaque(problem):
            base = operator_problem_from_dense(problem)
            return OperatorKKTProblem(
                gradient=base.gradient,
                lagrangian_hessian=base.lagrangian_hessian,
                lagrangian_mixed=base.lagrangian_mixed,
                equality=base.equality,
                equality_jacobian=(
                    None
                    if base.equality_jacobian is None
                    else lambda x, th: Opaque(base.equality_jacobian(x, th))
                ),
                equality_theta=base.equality_theta,
                inequality=base.inequality,
                inequality_jacobian=(
                    None
                    if base.inequality_jacobian is None
                    else lambda x, th: Opaque(base.inequality_jacobian(x, th))
                ),
                inequality_theta=base.inequality_theta,
            )

        # A generic equality problem whose record has rounding noise in the
        # constraint (the Newton right-hand side is not exactly zero), solved in
        # fractions: the case that an unreadable row norm must not refuse.
        generic = ParametricKKTProblem(
            gradient=lambda x, th: (
                x[0] + 0.5 * x[1] - th[0],
                3.0 * x[1] + 0.5 * x[0] - th[1],
            ),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.5), (0.5, 3.0)),
            lagrangian_mixed=lambda x, lam, nu, th: ((-1.0, 0.0), (0.0, -1.0)),
            equality=lambda x, th: (x[0] + 2.0 * x[1] - th[1],),
            equality_jacobian=lambda x, th: ((1.0, 2.0),),
            equality_theta=lambda x, th: ((0.0, -1.0),),
        )
        kkt = [
            [Q(1), Q(1, 2), Q(1)],
            [Q(1, 2), Q(3), Q(2)],
            [Q(1), Q(2), Q(0)],
        ]
        z = [float(v) for v in oracles.solve(kkt, [Q(1), Q(2), Q(2)])]
        for problem, point, direction in (
            (equality_problem(), KKTPoint((1.5, 1.5), (3.0,), (-1.5,)), (1.0,)),
            (bound_problem(), bound_point(-1.5), (1.0,)),
            (generic, KKTPoint((z[0], z[1]), (1.0, 2.0), (z[2],)), (1.0, 0.5)),
        ):
            dense = kkt_solution_map(problem, point)
            oper = operator_kkt_solution_map(opaque(problem), point)
            self.assertEqual(oper.status, "converged", oper.reason)
            self.assertEqual(
                oper.certificate.scale_source[:4], "unit", oper.certificate.scale_source
            )
            want = dense.jvp(direction)
            got = oper.jvp(direction)
            self.assertEqual(got.status, "converged", got.reason)
            for g, w in zip(got.dz, want.dz, strict=True):
                self.assertLessEqual(abs(g - w), self.TOL)
            self.assertEqual(oper.dot_test().status, "converged")

    def test_power_iteration_restarts_from_a_start_with_a_zero_product(self):
        """A start vector with ``J v0 = 0`` exactly is replaced, not returned as 0."""
        rng = random.Random(12345)
        v0 = sd._unit_random(2, random.Random(12345))
        row = DenseOperator(((v0[1], -v0[0]),))
        self.assertEqual(row.matvec(v0), (0.0,))
        estimate = sd._two_norm_estimate(row, rng)
        self.assertLessEqual(abs(estimate - 1.0), 1e-9)

    def test_opaque_jacobian_with_a_cancelling_start_vector_converges(self):
        """The reviewer case: the seeded start ``v0`` is orthogonal to ``J``.

        The builder draws two vector pairs for the Hessian symmetry probe from
        ``Random(0)`` before the Jacobian estimate; the start vector is
        reproduced here and ``J = (v0[1], -v0[0])`` gives ``J v0 = 0`` exactly.
        Opaque and dense versions must both converge and agree.
        """
        rng = random.Random(0)
        for _ in range(2):
            sd._unit_random(2, rng)
            sd._unit_random(2, rng)
        v0 = sd._unit_random(2, rng)
        jrow = (v0[1], -v0[0])
        theta = (1.0, 0.3)
        lam = (theta[0] * jrow[0] - theta[1]) / (jrow[0] ** 2 + jrow[1] ** 2)
        x = (theta[0] - lam * jrow[0], -lam * jrow[1])

        class Opaque:
            """Operator that only exposes the products."""

            def __init__(self, inner):
                self.inner = inner
                self.shape = inner.shape

            def matvec(self, vector):
                return self.inner.matvec(vector)

            def rmatvec(self, vector):
                return self.inner.rmatvec(vector)

        def problem(wrap):
            return OperatorKKTProblem(
                gradient=lambda x_, th: (x_[0] - th[0], x_[1]),
                lagrangian_hessian=lambda x_, lm, nu, th: DenseOperator(
                    ((1.0, 0.0), (0.0, 1.0))
                ),
                lagrangian_mixed=lambda x_, lm, nu, th: DenseOperator(
                    ((-1.0, 0.0), (0.0, 0.0))
                ),
                equality=lambda x_, th: (jrow[0] * x_[0] + jrow[1] * x_[1] - th[1],),
                equality_jacobian=lambda x_, th: wrap(DenseOperator((jrow,))),
                equality_theta=lambda x_, th: DenseOperator(((0.0, -1.0),)),
            )

        point = KKTPoint(x, theta, (lam,))
        results = [
            operator_kkt_solution_map(problem(wrap), point, probe_steps=0)
            for wrap in (lambda op: op, Opaque)
        ]
        for oper in results:
            self.assertEqual(oper.status, "converged", oper.reason)
        dense_t = results[0].jvp((1.0, 0.0))
        opaque_t = results[1].jvp((1.0, 0.0))
        for a, b in zip(dense_t.dz, opaque_t.dz, strict=True):
            self.assertLessEqual(abs(a - b), 1e-8)

    def test_mi_33_bound_active_inactive_and_kink(self):
        """MI-33: derivatives 1 (inactive), (0, -1) (active); refusal at the kink."""
        o = oracles.mi_33()
        inactive = operator_kkt_solution_map(
            operator_problem_from_dense(bound_problem()), bound_point(1.5)
        )
        self.assertAlmostEqual(
            inactive.jvp((1.0,)).dx[0], float(o["derivative_positive_theta"]), places=8
        )
        active = operator_kkt_solution_map(
            operator_problem_from_dense(bound_problem()), bound_point(-1.5)
        )
        tangent = active.jvp((1.0,))
        self.assertAlmostEqual(
            tangent.dx[0], float(o["derivative_negative_theta"]), places=8
        )
        self.assertAlmostEqual(
            tangent.dnu[0], float(o["multiplier_derivative_negative_theta"]), places=8
        )
        self.assertEqual(active.certificate.active, (0,))
        kink = operator_kkt_solution_map(
            operator_problem_from_dense(bound_problem()), bound_point(0.0)
        )
        self.assertEqual(kink.status, "nondifferentiable")
        self.assertIsNone(kink.jvp((1.0,)).dz)
        self.assertEqual(kink.certificate.weakly_active, (0,))
        self.assertIsNone(kink.vjp((1.0,)).gradient)

    def test_mi_35_circle(self):
        """MI-35 at theta = 3/2: dx = (0, 0), dnu = 1/2; refusal at the switch."""
        o = oracles.mi_35()
        theta = float(o["theta_active"])
        x = tuple(float(v) for v in o["x_active"])
        nu = float(o["multiplier_active"])
        point = KKTPoint(x, (theta,), (), (nu,))
        dense, oper = self.both(circle_problem(), point)
        self.assertEqual(oper.status, "converged", oper.reason)
        tangent = oper.jvp((1.0,))
        for g, w in zip(tangent.dx, o["dx_dtheta_active"], strict=True):
            self.assertLessEqual(abs(g - float(w)), self.TOL)
        self.assertLessEqual(
            abs(tangent.dnu[0] - float(o["dmultiplier_dtheta_active"])), self.TOL
        )
        self.assertLessEqual(abs(tangent.dnu[0] - dense.jvp((1.0,)).dnu[0]), self.TOL)
        switch = operator_kkt_solution_map(
            operator_problem_from_dense(circle_problem()),
            KKTPoint((1.0, 0.0), (1.0,), (), (0.0,)),
        )
        self.assertEqual(switch.status, "nondifferentiable")

    def test_status_parity_on_refusals(self):
        """Wrong records get the status of the dense route."""
        cases = {
            "unsupported": (quartic_problem(), KKTPoint((5.0,), (1.0,))),
            "singular": (quartic_problem(), KKTPoint((1.0,), (1.0,))),
            "negative multiplier": (
                bound_problem(),
                KKTPoint((1.0,), (1.0,), (), (-1.0,)),
            ),
        }
        for expected, (problem, point) in cases.items():
            dense, oper = self.both(problem, point)
            self.assertNotEqual(oper.status, "converged")
            self.assertEqual(oper.status, dense.status, (expected, oper.reason))
            if expected in ("unsupported", "singular"):
                self.assertEqual(oper.status, expected, (expected, oper.reason))
            self.assertIsNone(oper.jvp(tuple(0.0 for _ in point.theta)).dz)

    def test_dependent_rows_are_a_singularity_witness(self):
        """A duplicated equality row: refused as singular, rank bound N - 1."""
        point = KKTPoint((1.0, 1.0), (2.0,), (-0.5, -0.5))
        oper = operator_kkt_solution_map(
            operator_problem_from_dense(duplicated_rows_problem()), point
        )
        self.assertEqual(oper.status, "singular", oper.reason)
        cert = oper.certificate
        self.assertTrue(cert.singular_witness)
        self.assertEqual(cert.rank_upper_bound, 3)  # N = 4
        self.assertEqual(cert.nonsingularity, OPERATOR_SINGULAR_WITNESS)
        self.assertLessEqual(cert.sigma_min_upper, 1e-10 * cert.sigma_max_lower)
        self.assertIsNone(oper.jvp((1.0,)).dz)
        self.assertIsNone(oper.vjp((1.0, 0.0)).gradient)
        self.assertEqual(oper.dot_test().status, "singular")

    def test_condition_limit_refuses(self):
        """max_condition below the lower bound refuses as singular (conservatively)."""
        o = oracles.mi_32()
        theta = float(o["theta"])
        point = KKTPoint((theta / 2, theta / 2), (theta,), (-theta / 2,))
        problem = operator_problem_from_dense(equality_problem())
        refused = operator_kkt_solution_map(problem, point, max_condition=1.0)
        self.assertEqual(refused.status, "singular")
        accepted = operator_kkt_solution_map(problem, point, max_condition=10.0)
        self.assertEqual(accepted.status, "converged")

    def test_probe_can_be_skipped_and_the_certificate_says_so(self):
        """probe_steps=0: no singularity test, no condition estimate, stated."""
        o = oracles.mi_32()
        theta = float(o["theta"])
        point = KKTPoint((theta / 2, theta / 2), (theta,), (-theta / 2,))
        oper = operator_kkt_solution_map(
            operator_problem_from_dense(equality_problem()),
            point,
            probe_steps=0,
        )
        self.assertEqual(oper.status, "converged")
        cert = oper.jvp((1.0,)).certificate
        self.assertIsNone(cert.singular_witness)
        self.assertIsNone(cert.condition_estimate)
        self.assertEqual(cert.condition_method, "none")


class OperatorSolveHonestyTests(unittest.TestCase):
    """A solve is accepted only on a blockwise residual, never on a stop label."""

    def setUp(self):
        """MI-32 record as an operator problem."""
        theta = 3.0
        self.point = KKTPoint((theta / 2, theta / 2), (theta,), (-theta / 2,))
        self.problem = operator_problem_from_dense(equality_problem())

    def chain_problem(self, size=40):
        """Return an unconstrained operator problem ``min x'Qx/2 - theta w'x``.

        ``Q`` is the shifted Poisson matrix, so MINRES needs many iterations;
        the record and the exact tangent ``Q^-1 w`` come from a sparse
        Cholesky factor (an independent route).
        """
        q = sparse_poisson_1d(size).shift_diagonal(1.0)
        w = [1.0 + 0.1 * i for i in range(size)]
        fac = sparse_cholesky(q)
        x = fac.solve([2.0 * wi for wi in w])
        mixed = from_triplets((size, 1), [(i, 0, -w[i]) for i in range(size)])
        problem = OperatorKKTProblem(
            gradient=lambda x_, th: tuple(
                s - th[0] * wi for s, wi in zip(q.matvec(x_), w, strict=True)
            ),
            lagrangian_hessian=lambda x_, lam, nu, th: q,
            lagrangian_mixed=lambda x_, lam, nu, th: mixed,
        )
        return problem, KKTPoint(tuple(x), (2.0,)), fac.solve(w)

    def test_loose_krylov_tolerance_is_not_trusted(self):
        """A MINRES that stops at 0.5 relative residual gives no derivative."""
        problem, point, exact = self.chain_problem()
        good = operator_kkt_solution_map(problem, point)
        self.assertEqual(good.status, "converged", good.reason)
        for g, w in zip(good.jvp((1.0,)).dx, exact, strict=True):
            self.assertLessEqual(abs(g - w), 1e-8)
        loose = operator_kkt_solution_map(
            problem,
            point,
            krylov_tolerance=0.5,
            probe_steps=0,
        )
        # Either the Newton test of the record or the tangent solve fails its
        # blockwise residual; neither returns a derivative as converged.
        if loose.status == "converged":
            tangent = loose.jvp((1.0,))
            self.assertEqual(tangent.status, "breakdown")
            self.assertIsNone(tangent.dz)
            self.assertGreater(tangent.certificate.tangent_residual, 1e-8)
            self.assertIsNone(loose.vjp(tuple(0.0 for _ in point.x)).gradient)
        else:
            self.assertEqual(loose.status, "breakdown")

    def test_false_convergence_label_is_caught_by_the_blockwise_residual(self):
        """A Krylov result labelled converged with a wrong vector is refused."""
        problem, point, _ = self.chain_problem()
        self.assert_liar_refused(problem, point, 1)
        # MI-32 has an equality block: a wrong multiplier part is caught too.
        self.assert_liar_refused(self.problem, self.point, 1)

    def assert_liar_refused(self, problem, point, theta_size):
        """Patch the Krylov call to shift its solution; the tangent is refused."""
        oper = operator_kkt_solution_map(problem, point, probe_steps=0)
        self.assertEqual(oper.status, "converged", oper.reason)
        real = oper._krylov

        def liar(rhs, *, auxiliary=False):
            res, status, reason = real(rhs, auxiliary=auxiliary)
            wrong = [v + 0.25 for v in res.solution]
            fake = types.SimpleNamespace(solution=wrong, iterations=res.iterations)
            return fake, status, reason

        oper._krylov = liar
        tangent = oper.jvp((1.0,) * theta_size)
        self.assertEqual(tangent.status, "breakdown")
        self.assertIsNone(tangent.dx)
        self.assertGreater(tangent.certificate.tangent_residual, 1e-3)

    def test_constraint_block_residual_is_checked_on_its_own(self):
        """A shift that leaves the stationarity row intact still fails the Jc block.

        MI-32 has ``H = I`` and ``Jc = (1, 1)``; moving ``x`` by ``(-c, -c)`` and
        ``lambda`` by ``+c`` keeps ``H x + Jc' lambda`` unchanged but breaks
        ``Jc x``.
        """
        oper = operator_kkt_solution_map(self.problem, self.point, probe_steps=0)
        real = oper._krylov

        def liar(rhs, *, auxiliary=False):
            res, status, reason = real(rhs, auxiliary=auxiliary)
            wrong = list(res.solution)
            wrong[0] -= 0.5
            wrong[1] -= 0.5
            wrong[2] += 0.5
            fake = types.SimpleNamespace(solution=wrong, iterations=res.iterations)
            return fake, status, reason

        oper._krylov = liar
        tangent = oper.jvp((1.0,))
        self.assertEqual(tangent.status, "breakdown")
        self.assertIsNone(tangent.dx)

    @staticmethod
    def shifted_map(problem, point, shift):
        """Return an operator map whose Krylov results are shifted by ``shift``."""
        oper = operator_kkt_solution_map(
            operator_problem_from_dense(problem), point, probe_steps=0
        )
        real = oper._krylov

        def liar(rhs, *, auxiliary=False):
            res, status, reason = real(rhs, auxiliary=auxiliary)
            wrong = [v + dv for v, dv in zip(res.solution, shift, strict=True)]
            fake = types.SimpleNamespace(solution=wrong, iterations=res.iterations)
            return fake, status, reason

        honest = oper.jvp((1.0,))
        oper._krylov = liar
        return oper, honest

    def test_constraint_block_is_judged_on_its_own_scale(self):
        """A 2e-6 constraint error under a 1e6 stationarity term is refused.

        ``H = 1e6 I`` and ``Jc = (1, 1)``: the stationarity rows carry terms of
        size 1e6 (the multiplier derivative), the constraint row of size 1.
        A shift ``(-1e-6, -1e-6, +1)`` of ``(dx, dlambda)`` leaves the
        stationarity rows intact and puts 2e-6 into the constraint row. Against
        the largest block scale (normwise) that is 2e-12 and was accepted; on
        its own scale it is about 1e-6, above the tolerance 1e-8.
        """
        big = 1e6
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (big * x[0], big * x[1]),
            lagrangian_hessian=lambda x, lam, nu, th: ((big, 0.0), (0.0, big)),
            lagrangian_mixed=lambda x, lam, nu, th: ((0.0,), (0.0,)),
            equality=lambda x, th: (x[0] + x[1] - th[0],),
            equality_jacobian=lambda x, th: ((1.0, 1.0),),
            equality_theta=lambda x, th: ((-1.0,),),
        )
        point = KKTPoint((1.0, 1.0), (2.0,), (-big,))
        oper, honest = self.shifted_map(problem, point, (-1e-6, -1e-6, 1.0))
        self.assertEqual(honest.status, "converged", honest.reason)
        self.assertLessEqual(abs(honest.dx[0] + honest.dx[1] - 1.0), 1e-8)
        tangent = oper.jvp((1.0,))
        self.assertEqual(tangent.status, "breakdown", tangent.reason)
        self.assertIsNone(tangent.dx)
        self.assertGreater(tangent.certificate.tangent_residual, 1e-8)

    def test_a_small_error_in_a_huge_solution_is_accepted_as_a_documented_limit(self):
        """The test is a backward-error test: 0.008 in a 5e5-sized solution passes.

        MI-32 geometry with a stationarity parameter term of size 1e6: the
        solution entries are about 5e5, so ``|J|_inf |x|_inf`` is 5e5 and a
        constraint-row error of 0.008 is a relative backward error of about 1.6e-8,
        below the tolerance 1e-7 used here. The quantity ``d(x1 + x2)`` then
        has an absolute error of 0.008 against its true value 1 (reviewer
        case). It is the acceptance tolerance that admits this: an accepted
        solve is guaranteed only to about ``tol |J| |x|``; a rounding-level
        solve would be off by about 2e-10. The case also passes at the default
        tolerance 1e-8.
        """
        big = 1e6
        problem = ParametricKKTProblem(
            gradient=lambda x, th: (x[0] - big * th[0], x[1] + big * th[0]),
            lagrangian_hessian=lambda x, lam, nu, th: ((1.0, 0.0), (0.0, 1.0)),
            lagrangian_mixed=lambda x, lam, nu, th: ((-big, 0.0), (big, 0.0)),
            equality=lambda x, th: (x[0] + x[1] - th[1],),
            equality_jacobian=lambda x, th: ((1.0, 1.0),),
            equality_theta=lambda x, th: ((0.0, -1.0),),
        )
        point = KKTPoint((1.0, 1.0), (0.0, 2.0), (-1.0,))
        oper = operator_kkt_solution_map(
            operator_problem_from_dense(problem),
            point,
            probe_steps=0,
            tolerance=1e-7,
        )
        real = oper._krylov

        def liar(rhs, *, auxiliary=False):
            res, status, reason = real(rhs, auxiliary=auxiliary)
            wrong = list(res.solution)
            wrong[0] -= 0.004
            wrong[1] -= 0.004
            wrong[2] += 0.004
            fake = types.SimpleNamespace(solution=wrong, iterations=res.iterations)
            return fake, status, reason

        oper._krylov = liar
        tangent = oper.jvp((1.0, 1.0))
        self.assertEqual(tangent.status, "converged", tangent.reason)
        self.assertGreater(abs(tangent.dx[0] + tangent.dx[1] - 1.0), 5e-3)

    def test_iteration_cap_is_a_refusal(self):
        """max_iterations=3 cannot solve a 40-unknown system: no derivative."""
        problem, point, _ = self.chain_problem()
        capped = operator_kkt_solution_map(
            problem, point, max_iterations=3, probe_steps=0
        )
        if capped.status == "converged":
            tangent = capped.jvp((1.0,))
            self.assertIn(tangent.status, ("max_iterations", "breakdown"))
            self.assertIsNone(tangent.dz)
        else:
            self.assertIn(capped.status, ("max_iterations", "breakdown"))

    def test_nonfinite_product_is_refused(self):
        """An operator that returns NaN gives nonfinite, not a derivative."""

        class Bad:
            shape = (2, 2)

            def matvec(self, v):
                return [float("nan")] * 2

            def rmatvec(self, v):
                return [float("nan")] * 2

        problem = OperatorKKTProblem(
            gradient=lambda x, th: (x[0], x[1]),
            lagrangian_hessian=lambda x, lam, nu, th: Bad(),
            lagrangian_mixed=lambda x, lam, nu, th: DenseOperator(((0.0,), (0.0,))),
        )
        oper = operator_kkt_solution_map(problem, KKTPoint((0.0, 0.0), (1.0,)))
        self.assertEqual(oper.status, "nonfinite")
        self.assertIsNone(oper.jvp((1.0,)).dz)

    def test_malformed_callbacks_are_refusals(self):
        """A misshaped or asymmetric Hessian or a failing callback is refused."""
        mixed = lambda x, lam, nu, th: DenseOperator(((0.0,), (0.0,)))  # noqa: E731
        wrong_shape = OperatorKKTProblem(
            gradient=lambda x, th: (x[0], x[1]),
            lagrangian_hessian=lambda x, lam, nu, th: DenseOperator(((1.0,),)),
            lagrangian_mixed=mixed,
        )
        asymmetric = OperatorKKTProblem(
            gradient=lambda x, th: (x[0], x[1]),
            lagrangian_hessian=lambda x, lam, nu, th: DenseOperator(
                ((1.0, 2.0), (0.0, 1.0))
            ),
            lagrangian_mixed=mixed,
        )

        def failing(x, lam, nu, th):
            raise ValueError("no hessian here")

        broken = OperatorKKTProblem(
            gradient=lambda x, th: (x[0], x[1]),
            lagrangian_hessian=failing,
            lagrangian_mixed=mixed,
        )
        point = KKTPoint((0.0, 0.0), (1.0,))
        for problem in (wrong_shape, asymmetric, broken):
            self.assertEqual(
                operator_kkt_solution_map(problem, point).status, "invalid_structure"
            )

    def test_inputs_are_validated(self):
        """Malformed tolerances and counts are caller errors."""
        for kwargs in (
            {"tolerance": 0.0},
            {"singular_tolerance": -1.0},
            {"probe_steps": -1},
            {"probe_steps": 1.5},
            {"max_iterations": 0},
            {"max_condition": 0.0},
        ):
            with self.assertRaises(SolutionDerivativeInputError):
                operator_kkt_solution_map(self.problem, self.point, **kwargs)
        with self.assertRaises(SolutionDerivativeInputError):
            operator_kkt_solution_map(self.problem, KKTPoint((), (1.0,)))
        oper = operator_kkt_solution_map(self.problem, self.point)
        with self.assertRaises(SolutionDerivativeInputError):
            oper.jvp((1.0, 2.0))

    def test_preconditioner_is_accepted(self):
        """An SPD preconditioner (a scaled identity) leaves the derivative unchanged."""
        plain = operator_kkt_solution_map(self.problem, self.point)
        scaled = operator_kkt_solution_map(
            self.problem,
            self.point,
            preconditioner=ScaledOperator(
                DenseOperator(((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))), 0.5
            ),
        )
        self.assertEqual(scaled.status, "converged", scaled.reason)
        self.assertTrue(scaled.certificate.preconditioned)
        for a, b in zip(plain.jvp((1.0,)).dz, scaled.jvp((1.0,)).dz, strict=True):
            self.assertLessEqual(abs(a - b), 1e-8)


class OperatorLargeSystemTests(unittest.TestCase):
    """n = 10^4 under the no-dense guard, against a sparse Cholesky reference.

    ``min x'Qx/2 - theta1 w'x`` with ``Q = tridiag(-1, 3, -1)``, one dense
    equality row ``a'x = theta2`` and the bounds ``x_i >= l_i + beta theta1``
    on every tenth variable (active) and on every tenth variable shifted by
    five (inactive, far below the solution). The active set fixes
    ``x_S = l_S + beta theta1``; the free variables solve ``Q_FF x_F = ...``
    with the equality multiplier by a two-solve Schur step. The reference
    solves with ``sparse_cholesky`` of ``Q_FF`` and plain dot products, not
    with any code of the module under test.
    """

    N = 10_000
    BETA = 0.25

    @classmethod
    def setUpClass(cls):
        """Build the record, the operator problem and the reference solver."""
        n = cls.N
        cls.Q = sparse_poisson_1d(n).shift_diagonal(1.0)
        cls.w = [1.0 + 0.001 * (i % 7) for i in range(n)]
        cls.a = [(1.0 + 0.01 * (i % 5)) / math.sqrt(n) for i in range(n)]
        cls.S = list(range(0, n, 10))
        cls.T = list(range(5, n, 10))
        sset = set(cls.S)
        cls.F = [i for i in range(n) if i not in sset]
        cls.rows = cls.S + cls.T
        cls.lower = [1.3] * len(cls.S) + [-10.0] * len(cls.T)
        cls.chol = sparse_cholesky(cls.Q.submatrix(cls.F, cls.F))
        assert cls.chol.converged
        cls.aF = [cls.a[i] for i in cls.F]
        cls.aS = [cls.a[i] for i in cls.S]
        cls.v = cls.chol.solve(cls.aF)
        cls.theta = (1.0, 1.02 * math.fsum(cls.a))
        x, lam, nu = cls.base_solution(cls.theta)
        cls.x, cls.lam, cls.nu_rows = x, lam, nu
        cls.problem = cls.build_problem()
        nu_full = tuple(nu)
        cls.point = KKTPoint(tuple(x), cls.theta, (lam,), nu_full)

    @classmethod
    def base_solution(cls, theta):
        """Return ``(x, lambda, nu_rows)`` of the KKT point at ``theta``."""
        n = cls.N
        th1, th2 = theta
        xs = [cls.lower[r] + cls.BETA * th1 for r in range(len(cls.S))]
        x = [0.0] * n
        for i, value in zip(cls.S, xs, strict=True):
            x[i] = value
        qx = cls.Q.matvec(x)
        rhs = [th1 * cls.w[i] - qx[i] for i in cls.F]
        u = cls.chol.solve(rhs)
        lam = (
            math.fsum(p * q for p, q in zip(cls.aF, u, strict=True))
            + math.fsum(p * q for p, q in zip(cls.aS, xs, strict=True))
            - th2
        ) / math.fsum(p * q for p, q in zip(cls.aF, cls.v, strict=True))
        for i, ui, vi in zip(cls.F, u, cls.v, strict=True):
            x[i] = ui - lam * vi
        qx = cls.Q.matvec(x)
        nu = [qx[i] - th1 * cls.w[i] + lam * cls.a[i] for i in cls.S]
        return x, lam, nu + [0.0] * len(cls.T)

    @classmethod
    def build_problem(cls):
        """Return the operator problem (sparse blocks only)."""
        n, q = cls.N, len(cls.rows)
        jc = from_triplets((1, n), [(0, j, cls.a[j]) for j in range(n)])
        jg = from_triplets((q, n), [(r, i, -1.0) for r, i in enumerate(cls.rows)])
        mixed = from_triplets((n, 2), [(i, 0, -cls.w[i]) for i in range(n)])
        c_theta = from_triplets((1, 2), [(0, 1, -1.0)])
        g_theta = from_triplets((q, 2), [(r, 0, cls.BETA) for r in range(q)])
        return OperatorKKTProblem(
            gradient=lambda x, th: tuple(
                s - th[0] * wi for s, wi in zip(cls.Q.matvec(x), cls.w, strict=True)
            ),
            lagrangian_hessian=lambda x, lam, nu, th: cls.Q,
            lagrangian_mixed=lambda x, lam, nu, th: mixed,
            equality=lambda x, th: (
                math.fsum(p * q for p, q in zip(cls.a, x, strict=True)) - th[1],
            ),
            equality_jacobian=lambda x, th: jc,
            equality_theta=lambda x, th: c_theta,
            inequality=lambda x, th: tuple(
                cls.lower[r] + cls.BETA * th[0] - x[i] for r, i in enumerate(cls.rows)
            ),
            inequality_jacobian=lambda x, th: jg,
            inequality_theta=lambda x, th: g_theta,
        )

    @classmethod
    def reference_tangent(cls, d):
        """Return ``(dx, dlambda, dnu_rows)`` for ``d theta`` by elimination."""
        n = cls.N
        d1, d2 = d
        dxs = [cls.BETA * d1] * len(cls.S)
        dx = [0.0] * n
        for i, value in zip(cls.S, dxs, strict=True):
            dx[i] = value
        qd = cls.Q.matvec(dx)
        u = cls.chol.solve([d1 * cls.w[i] - qd[i] for i in cls.F])
        dlam = (
            math.fsum(p * q for p, q in zip(cls.aF, u, strict=True))
            + math.fsum(p * q for p, q in zip(cls.aS, dxs, strict=True))
            - d2
        ) / math.fsum(p * q for p, q in zip(cls.aF, cls.v, strict=True))
        for i, ui, vi in zip(cls.F, u, cls.v, strict=True):
            dx[i] = ui - dlam * vi
        qd = cls.Q.matvec(dx)
        dnu = [qd[i] - d1 * cls.w[i] + dlam * cls.a[i] for i in cls.S]
        return dx, dlam, dnu + [0.0] * len(cls.T)

    def test_record_is_a_strict_kkt_point(self):
        """The record has strictly positive multipliers and slack elsewhere."""
        self.assertGreater(min(self.nu_rows[: len(self.S)]), 0.5)
        self.assertGreater(min(self.x[i] for i in self.F), -10.0 + 1.0)

    def test_tangent_and_adjoint_agree_with_the_sparse_cholesky_reference(self):
        """At order 10^4: dx, dlambda, dnu, goal gradient within 1e-7; no dense."""
        with no_dense_guard() as guard, no_dense_assembly():
            # 10 probe steps: the probe is not the subject here (the default 30
            # costs about 7 s at this order) and its bounds are valid at any depth.
            oper = operator_kkt_solution_map(self.problem, self.point, probe_steps=10)
            self.assertEqual(oper.status, "converged", oper.reason)
            d = (0.7, -0.4)
            tangent = oper.jvp(d)
            self.assertEqual(tangent.status, "converged", tangent.reason)
            c = [math.sin(0.001 * i) for i in range(self.N)]
            adjoint = oper.vjp(c)
            self.assertEqual(adjoint.status, "converged", adjoint.reason)
            dot = oper.dot_test()
        self.assertEqual(guard.refused, [])
        self.assertTrue(guard.patched_modules)
        dx, dlam, dnu = self.reference_tangent(d)
        self.assertLessEqual(
            inf_norm([p - q for p, q in zip(tangent.dx, dx, strict=True)]), 1e-7
        )
        self.assertLessEqual(abs(tangent.dlambda[0] - dlam), 1e-7)
        self.assertLessEqual(
            inf_norm([p - q for p, q in zip(tangent.dnu, dnu, strict=True)]), 1e-7
        )
        # Goal Q = c'x: the gradient is c'dx for the unit directions (reference).
        for j in range(2):
            unit = tuple(1.0 if k == j else 0.0 for k in range(2))
            ref = math.fsum(
                p * q for p, q in zip(c, self.reference_tangent(unit)[0], strict=True)
            )
            self.assertLessEqual(
                abs(adjoint.gradient[j] - ref), 1e-7 * max(1.0, abs(ref))
            )
        self.assertEqual(dot.status, "converged")
        cert = tangent.certificate
        self.assertEqual(cert.status, "converged")
        self.assertEqual(cert.factorizations, 0)
        self.assertEqual(len(cert.active), len(self.S))
        self.assertLessEqual(cert.tangent_residual, 1e-8)
        self.assertEqual(cert.scale_source, "row norms of the Jacobians")
        # The witness did not fire. The condition value is only a lower bound:
        # it is recorded as a sanity check for this construction, not as
        # evidence that K has no small singular value.
        self.assertFalse(cert.singular_witness)
        self.assertEqual(cert.nonsingularity, OPERATOR_NOT_ESTABLISHED)
        self.assertLess(cert.condition_estimate, 1e4)
        self.assertGreater(cert.krylov_iterations, 0)


class OperatorDependentRowsTests(OperatorLargeSystemTests):
    """A duplicated active bound row at order 332 (``N = 300``): K is singular.

    The probe is an upper bound of ``sigma_min`` built from Ritz vectors; at the
    default 30 steps it misses the null vector here, and the route then returns
    ``"converged"`` with ``nonsingularity == "not established"``. The tests pin
    that miss and the depth that finds it (measured: ``sigma_min_upper`` 0.066
    after 30 steps, 3e-5 after 60, 6e-11 after 100). The needed depth depends
    on the spectral gap above the null value of ``K^2``, not on the order.
    """

    N = 300

    def duplicated(self):
        """Return ``(problem, point, order)`` with one active row stated twice."""
        n = self.N
        rows = self.rows + [self.rows[0]]
        jg = from_triplets((len(rows), n), [(r, i, -1.0) for r, i in enumerate(rows)])
        g_theta = from_triplets(
            (len(rows), 2), [(r, 0, self.BETA) for r in range(len(rows))]
        )
        lower = [*self.lower, self.lower[0]]
        base = self.problem
        problem = OperatorKKTProblem(
            gradient=base.gradient,
            lagrangian_hessian=base.lagrangian_hessian,
            lagrangian_mixed=base.lagrangian_mixed,
            equality=base.equality,
            equality_jacobian=base.equality_jacobian,
            equality_theta=base.equality_theta,
            inequality=lambda x, th: tuple(
                lower[r] + self.BETA * th[0] - x[i] for r, i in enumerate(rows)
            ),
            inequality_jacobian=lambda x, th: jg,
            inequality_theta=lambda x, th: g_theta,
        )
        nu = list(self.nu_rows) + [self.nu_rows[0] / 2.0]
        nu[0] = nu[0] / 2.0
        point = KKTPoint(tuple(self.x), self.theta, (self.lam,), tuple(nu))
        return problem, point, n + 1 + len(self.S) + 1

    def test_default_depth_misses_a_singular_k_and_says_so(self):
        """At 30 steps the singular K is not found: converged, but not established."""
        problem, point, _ = self.duplicated()
        with no_dense_guard() as guard, no_dense_assembly():
            oper = operator_kkt_solution_map(problem, point)
        self.assertEqual(guard.refused, [])
        cert = oper.certificate
        self.assertEqual(oper.status, "converged", oper.reason)
        self.assertFalse(cert.singular_witness)
        self.assertEqual(cert.nonsingularity, OPERATOR_NOT_ESTABLISHED)
        self.assertIsNone(cert.rank_upper_bound)
        self.assertEqual(cert.probe_steps_run, 30)
        self.assertGreater(cert.sigma_min_upper, 1e-3 * cert.sigma_max_lower)
        # The miss is real: K is singular. The two copies share the multiplier,
        # so only the sum of their derivatives is determined.
        tangent = oper.jvp((1.0, 0.0))
        self.assertEqual(tangent.status, "converged")
        dx, _, dnu = self.reference_tangent((1.0, 0.0))
        self.assertLessEqual(
            inf_norm([p - q for p, q in zip(tangent.dx, dx, strict=True)]), 1e-6
        )
        self.assertLessEqual(abs(tangent.dnu[0] + tangent.dnu[-1] - dnu[0]), 1e-6)

    def test_a_deeper_probe_finds_the_null_vector(self):
        """With 100 steps the witness fires and the route refuses as singular."""
        problem, point, size = self.duplicated()
        with no_dense_guard() as guard, no_dense_assembly():
            oper = operator_kkt_solution_map(problem, point, probe_steps=100)
        self.assertEqual(guard.refused, [])
        self.assertEqual(oper.status, "singular", oper.reason)
        cert = oper.certificate
        self.assertTrue(cert.singular_witness)
        self.assertEqual(cert.nonsingularity, OPERATOR_SINGULAR_WITNESS)
        self.assertEqual(cert.rank_upper_bound, size - 1)
        self.assertEqual(cert.probe_steps_run, 100)
        self.assertLess(cert.probe_steps_run, size)
        self.assertLessEqual(cert.sigma_min_upper, 1e-10 * cert.sigma_max_lower)
        self.assertIsNone(oper.jvp((1.0, 0.0)).dz)
        self.assertIsNone(oper.vjp([1.0] * self.N).gradient)

    def test_the_same_construction_without_the_copy_has_no_witness(self):
        """The regular problem is converged, with no witness, at 40 steps."""
        regular = operator_kkt_solution_map(self.problem, self.point, probe_steps=40)
        self.assertEqual(regular.status, "converged", regular.reason)
        self.assertFalse(regular.certificate.singular_witness)


class OperatorDependentRowsExactRegimeTests(OperatorDependentRowsTests):
    """The same at ``N = 60`` (order 68): 100 steps exhaust the Krylov space.

    Here the probe runs 68 steps (capped at the order) and is exact in exact
    arithmetic; this is the regime of the original test, shown separately from
    the ``steps << order`` regimes of the neighbouring classes.
    """

    N = 60

    def test_a_deeper_probe_finds_the_null_vector(self):
        """The capped probe (68 steps for order 68) finds the witness."""
        problem, point, size = self.duplicated()
        oper = operator_kkt_solution_map(problem, point, probe_steps=100)
        self.assertEqual(oper.status, "singular", oper.reason)
        self.assertEqual(oper.certificate.probe_steps_run, size)
        self.assertEqual(oper.certificate.rank_upper_bound, size - 1)


class OperatorProbeDepthTests(unittest.TestCase):
    """The witness with ``steps`` far below the order, and the probe bounds."""

    def clustered(self, copies):
        """Return a problem ``min |x|^2/2, sum(x) = theta`` stated ``copies`` times.

        ``K = [[I, J'], [J, 0]]`` with ``J`` the all-ones rows has five or fewer
        distinct values of ``K^2`` (order 1000 + copies), so a handful of
        Lanczos steps is exact: the depth needed is far below the order.
        """
        n = 1000
        hess = from_triplets((n, n), [(i, i, 1.0) for i in range(n)])
        mixed = from_triplets((n, 1), [(0, 0, 0.0)])
        jc = from_triplets(
            (copies, n), [(r, i, 1.0) for r in range(copies) for i in range(n)]
        )
        c_theta = from_triplets((copies, 1), [(r, 0, -1.0) for r in range(copies)])
        problem = OperatorKKTProblem(
            gradient=lambda x, th: tuple(x),
            lagrangian_hessian=lambda x, lam, nu, th: hess,
            lagrangian_mixed=lambda x, lam, nu, th: mixed,
            equality=lambda x, th: (math.fsum(x) - th[0],) * copies,
            equality_jacobian=lambda x, th: jc,
            equality_theta=lambda x, th: c_theta,
        )
        theta = 2.0
        point = KKTPoint((theta / n,) * n, (theta,), (-theta / (n * copies),) * copies)
        return problem, point, n + copies

    def test_witness_with_steps_far_below_the_order(self):
        """Order 1002, 20 Lanczos steps: the duplicated row is a witness."""
        problem, point, size = self.clustered(2)
        with no_dense_guard() as guard, no_dense_assembly():
            oper = operator_kkt_solution_map(problem, point, probe_steps=20)
        self.assertEqual(guard.refused, [])
        self.assertEqual(oper.status, "singular", oper.reason)
        cert = oper.certificate
        self.assertTrue(cert.singular_witness)
        self.assertEqual(cert.rank_upper_bound, size - 1)
        # The Krylov space of K^2 here has dimension 4: the run stops early.
        self.assertLessEqual(cert.probe_steps_run, 20)
        self.assertLess(cert.probe_steps_run, size // 10)
        self.assertLessEqual(cert.sigma_min_upper, 1e-10 * cert.sigma_max_lower)

    def test_single_row_has_no_witness_at_the_same_depth(self):
        """One copy of the row: K nonsingular, no witness, nothing established."""
        problem, point, size = self.clustered(1)
        oper = operator_kkt_solution_map(problem, point, probe_steps=20)
        self.assertEqual(oper.status, "converged", oper.reason)
        cert = oper.certificate
        self.assertFalse(cert.singular_witness)
        self.assertEqual(cert.nonsingularity, OPERATOR_NOT_ESTABLISHED)
        self.assertIsNone(cert.rank_upper_bound)
        # dx = theta/n each stays: d(sum x)/d theta = 1 (exact, closed form).
        self.assertLessEqual(abs(sum(oper.jvp((1.0,)).dx) - 1.0), 1e-7)

    def test_probe_bounds_hold_against_an_exact_spectrum_of_order_40(self):
        """sigma_max_lower <= sigma_max and sigma_min_upper >= sigma_min, every depth.

        ``K = P diag(s) P`` with the reflector ``P = I - 2 u u'`` (``|u| = 1``)
        has eigenvalues ``s_i`` (signs alternate) and singular values ``|s_i|``
        exactly; at full depth the bounds become tight.
        """
        size = 40
        values = [(-1.0) ** i * (0.25 + 0.1 * i) for i in range(size)]
        u = [math.sin(1.0 + i) for i in range(size)]
        norm = math.sqrt(sum(t * t for t in u))
        u = [t / norm for t in u]

        def reflect(v):
            dot = sum(a * b for a, b in zip(u, v, strict=True))
            return [a - 2.0 * dot * b for a, b in zip(v, u, strict=True)]

        rows = []
        for j in range(size):
            column = reflect([float(i == j) for i in range(size)])
            column = reflect([s * c for s, c in zip(values, column, strict=True)])
            rows.append(column)
        operator = DenseOperator(tuple(tuple(r) for r in rows))
        sigma = sorted(abs(v) for v in values)
        for seed in (0, 1, 7):
            for steps in (1, 5, 10, 25, 40):
                upper, lower, run = sd._extreme_singular_probe(operator, steps, seed)
                label = (seed, steps)
                self.assertEqual(run, steps, label)
                self.assertLessEqual(upper, sigma[-1] * (1 + 1e-12), label)
                self.assertGreaterEqual(lower, sigma[0] * (1 - 1e-12), label)
                self.assertGreaterEqual(upper, lower, label)
            self.assertLessEqual(upper - sigma[-1], 1e-9)
            self.assertLessEqual(lower - sigma[0], 1e-9)


if __name__ == "__main__":
    unittest.main()
