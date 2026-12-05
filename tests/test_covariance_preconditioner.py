"""Tests for the prior preconditioners and the attached backward error (ADR-0438).

Expected values come from routes that do not use the module under test: exact
``fractions.Fraction`` matrices and a Fraction conjugate-gradient loop written
in this file, closed forms (the spectral norm of a 2 x 2 symmetric matrix),
and the library's own covariance factors only as INPUTS. Ledger rows
MR-03-23 (preconditioner from covariance objects) and MR-03-15 (normwise
backward error attached to a Krylov result). [EQ-LINALG-COVPRE-001],
[EQ-LINALG-COVPRE-002].
"""

from __future__ import annotations

import dataclasses
import math
import random
import unittest
from fractions import Fraction

from uncertis.inverse import GaussNewtonOperator
from uncertis.numerics.linalg import (
    CallbackOperator,
    CovarianceFactorView,
    DenseCovariance,
    DenseMatrixCovariance,
    DenseOperator,
    DiagonalCovariance,
    IdentityOperator,
    KrylovResult,
    LowRankPlusDiagonalCovariance,
    PreconditionedKrylovResult,
    PriorPreconditioner,
    SplitPriorPreconditioning,
    attach_backward_error,
    conjugate_gradient,
    lsqr,
    prior_preconditioned_misfit,
    prior_preconditioner,
    solve_prior_preconditioned,
    split_prior_preconditioning,
)

# J (2 x 3), R = diag(4, 1) through standard deviations (2, 1), and the
# covariance C = L L' with L lower triangular (so L is not symmetric: a wrong
# transpose changes the operator).
J_ROWS = ((1, 2, 0), (0, 1, 1))
R_STDS = (2.0, 1.0)
L_ROWS = ((2, 0, 0), (1, 2, 0), (0, 1, 1))


def _matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def _transpose(a):
    return [list(col) for col in zip(*a, strict=True)]


def _fractions(rows):
    return [[Fraction(x) for x in row] for row in rows]


def _inverse(a):
    """Exact inverse by Gauss-Jordan elimination over the rationals."""
    n = len(a)
    m = [list(a[i]) + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        pivot = m[c][c]
        m[c] = [x / pivot for x in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                f = m[r][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c], strict=True)]
    return [row[n:] for row in m]


def _matvec_exact(a, x):
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def _columns(operator):
    n = operator.shape[1]
    cols = []
    for j in range(n):
        e = [0.0] * n
        e[j] = 1.0
        cols.append([Fraction(v) for v in operator.matvec(e)])
    return _transpose(cols)


def _exact_misfit():
    """``I + L'J'R^-1 J L`` in exact rational arithmetic."""
    j = _fractions(J_ROWS)
    ll = _fractions(L_ROWS)
    r_inv = [[Fraction(0)] * 2 for _ in range(2)]
    for i, s in enumerate(R_STDS):
        r_inv[i][i] = 1 / Fraction(s) ** 2
    jl = _matmul(j, ll)
    k = _matmul(_transpose(jl), _matmul(r_inv, jl))
    return [[k[i][c] + int(i == c) for c in range(3)] for i in range(3)], r_inv


def _fraction_cg(a, b, limit):
    """Conjugate gradients in exact arithmetic; returns (x, steps)."""
    n = len(b)
    x = [Fraction(0)] * n
    r = list(b)
    p = list(r)
    rs = sum(v * v for v in r)
    steps = 0
    while rs != 0 and steps < limit:
        ap = _matvec_exact(a, p)
        alpha = rs / sum(u * v for u, v in zip(p, ap, strict=True))
        x = [xi + alpha * pi for xi, pi in zip(x, p, strict=True)]
        r = [ri - alpha * api for ri, api in zip(r, ap, strict=True)]
        rs_new = sum(v * v for v in r)
        p = [ri + (rs_new / rs) * pi for ri, pi in zip(r, p, strict=True)]
        rs = rs_new
        steps += 1
    return x, steps


class SplitFormTests(unittest.TestCase):
    """The prior-preconditioned operator equals ``I + C^1/2' J' R^-1 J C^1/2``."""

    def setUp(self):
        """Build J, R and a nonsymmetric factor L of C."""
        self.j = DenseOperator([[float(x) for x in row] for row in J_ROWS])
        self.noise = DiagonalCovariance.from_standard_deviations(R_STDS)
        self.prior = DenseCovariance.from_factor(
            [[float(x) for x in r] for r in L_ROWS]
        )

    def test_misfit_operator_equals_identity_plus_data_term_exactly(self):
        """MR-03-23: exact Fraction check of ``I + L'J'R^-1 J L`` (nonsymmetric L)."""
        expected, _ = _exact_misfit()
        operator = prior_preconditioned_misfit(self.j, self.noise, self.prior)
        self.assertEqual(operator.shape, (3, 3))
        self.assertEqual(_columns(operator), expected)
        # symmetric
        self.assertEqual(expected, _transpose(expected))

    def test_split_of_the_hessian_equals_the_misfit_form(self):
        """``L'(J'R^-1 J + C^-1)L = I + L'J'R^-1 J L`` for the Gauss-Newton operator."""
        expected, _ = _exact_misfit()
        hessian = GaussNewtonOperator(self.j, noise=self.noise, prior=self.prior)
        split = split_prior_preconditioning(hessian, self.prior)
        self.assertEqual(split.factor_source, "factor")
        got = _columns(split)
        for i in range(3):
            for k in range(3):
                self.assertAlmostEqual(float(got[i][k]), float(expected[i][k]), 12)
        # H was applied once per column
        self.assertEqual(split.hessian_counts.forward, 3)
        self.assertEqual(split.factor_applications, 6)

    def test_diagonal_prior_is_exact(self):
        """A diagonal prior with power-of-two deviations gives exact entries."""
        prior = DiagonalCovariance.from_standard_deviations((1.0, 2.0, 4.0))
        hessian = GaussNewtonOperator(self.j, noise=self.noise, prior=prior)
        got = _columns(split_prior_preconditioning(hessian, prior))
        j = _fractions(J_ROWS)
        s = [Fraction(1), Fraction(2), Fraction(4)]
        r_inv = [Fraction(1, 4), Fraction(1)]
        for a in range(3):
            for b in range(3):
                data = sum(r_inv[i] * j[i][a] * j[i][b] for i in range(2))
                self.assertEqual(got[a][b], s[a] * s[b] * data + int(a == b))

    def test_covariance_like_prior_uses_a_dense_cholesky_factor(self):
        """A positive definite covariance-like prior gives the same operator."""
        dense = [[4.0, 2.0, 0.0], [2.0, 5.0, 2.0], [0.0, 2.0, 2.0]]
        like = DenseMatrixCovariance(dense)
        low_rank = LowRankPlusDiagonalCovariance([1.0, 1.0, 1.0], [[1.0], [1.0], [0.0]])
        for prior, matrix in (
            (like, dense),
            (low_rank, [[2, 1, 0], [1, 2, 0], [0, 0, 1]]),
        ):
            split = SplitPriorPreconditioning(IdentityOperator(3), prior)
            self.assertEqual(split.factor_source, "dense_cholesky")
            # L L' = C entrywise: recover(transform_rhs(e_j)) = L (L' e_j) = C e_j
            for j in range(3):
                e = [float(i == j) for i in range(3)]
                column = split.recover(split.transform_rhs(e))
                for i in range(3):
                    self.assertAlmostEqual(column[i], float(matrix[i][j]), 13)

    def test_factor_view_uses_the_wrapped_factor(self):
        """A CovarianceFactorView is not densified: its own factor is used."""
        base = DiagonalCovariance.from_standard_deviations((1.0, 2.0, 4.0))
        split = SplitPriorPreconditioning(
            IdentityOperator(3), CovarianceFactorView(base)
        )
        self.assertEqual(split.factor_source, "factor")
        self.assertEqual(tuple(split.recover([1.0, 1.0, 1.0])), (1.0, 2.0, 4.0))

    def test_split_solution_matches_exact_solve(self):
        """The split solution x = L y gives the Fraction solve of H x = b."""
        hessian = GaussNewtonOperator(self.j, noise=self.noise, prior=self.prior)
        b = [1.0, -2.0, 3.0]
        outcome = solve_prior_preconditioned(hessian, b, self.prior, tolerance=1e-13)
        # exact H = J'R^-1 J + C^-1
        j = _fractions(J_ROWS)
        _, r_inv = _exact_misfit()
        data = _matmul(_transpose(j), _matmul(r_inv, j))
        ll = _fractions(L_ROWS)
        c = _matmul(ll, _transpose(ll))
        c_inv = _inverse(c)
        h = [[data[a][k] + c_inv[a][k] for k in range(3)] for a in range(3)]
        exact = _matvec_exact(_inverse(h), [Fraction(v) for v in b])
        for got, want in zip(outcome.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), 10)
        self.assertEqual(outcome.form, "split")
        self.assertLess(outcome.original_relative_residual, 1e-9)

    def test_left_and_split_forms_agree(self):
        """Both forms give the same solution (the step counts: see CgStepBoundTests)."""
        hessian = GaussNewtonOperator(self.j, noise=self.noise, prior=self.prior)
        b = [1.0, -2.0, 3.0]
        left = solve_prior_preconditioned(
            hessian, b, self.prior, form="left", tolerance=1e-13
        )
        split = solve_prior_preconditioned(
            hessian, b, self.prior, form="split", tolerance=1e-13
        )
        for u, v in zip(left.solution, split.solution, strict=True):
            self.assertAlmostEqual(u, v, 9)
        self.assertLessEqual(abs(left.krylov.iterations - split.krylov.iterations), 1)
        self.assertLessEqual(left.krylov.iterations, 3)
        # H applications are counted: one per CG step plus the start residual
        # and the final residual check
        self.assertEqual(split.hessian_products, split.krylov.counts.forward)
        self.assertEqual(left.hessian_products, left.krylov.counts.forward)

    def test_initial_guess_of_the_split_form(self):
        """A start x0 enters the split system as y0 = L^-1 x0."""
        hessian = GaussNewtonOperator(self.j, noise=self.noise, prior=self.prior)
        b = [1.0, -2.0, 3.0]
        cold = solve_prior_preconditioned(hessian, b, self.prior, tolerance=1e-13)
        warm = solve_prior_preconditioned(
            hessian, b, self.prior, tolerance=1e-13, initial=cold.solution
        )
        # the start is already the solution: no more than one step is needed
        self.assertLessEqual(warm.krylov.iterations, 1)
        self.assertLess(warm.original_relative_residual, 1e-12)
        for u, v in zip(warm.solution, cold.solution, strict=True):
            self.assertAlmostEqual(u, v, 9)


class CgStepBoundTests(unittest.TestCase):
    """CG on the prior-preconditioned operator stops within ``rank(J) + 1`` steps."""

    # n = 5 > rank(J) + 1 = 3, a dense nonsymmetric factor of C
    J5 = ((1, 2, 0, 0, 1), (0, 1, 1, 3, 0))
    L5 = (
        (1, 0, 0, 0, 0),
        (2, 1, 0, 0, 0),
        (0, -1, 2, 0, 0),
        (1, 0, 1, 1, 0),
        (0, 3, 0, -2, 1),
    )

    def test_exact_arithmetic_termination(self):
        """Fraction CG on I + K takes exactly 3 = rank + 1 steps when n = 5."""
        j = _fractions(self.J5)
        ll = _fractions(self.L5)
        r_inv = [[Fraction(1, 4), Fraction(0)], [Fraction(0), Fraction(1)]]
        jl = _matmul(j, ll)
        k = _matmul(_transpose(jl), _matmul(r_inv, jl))
        expected = [[k[i][c] + int(i == c) for c in range(5)] for i in range(5)]
        for b in ([1, 2, 3, 4, 5], [1, -1, 0, 2, 7]):
            rhs = [Fraction(v) for v in b]
            x, steps = _fraction_cg(expected, rhs, limit=10)
            self.assertEqual(steps, 3)
            self.assertEqual(_matvec_exact(expected, x), rhs)
        # the unpreconditioned Hessian does not end in 3 steps
        c_inv = _inverse(_matmul(ll, _transpose(ll)))
        data = _matmul(_transpose(j), _matmul(r_inv, j))
        h = [[data[a][c] + c_inv[a][c] for c in range(5)] for a in range(5)]
        _, plain_steps = _fraction_cg(h, [Fraction(v) for v in (1, 2, 3, 4, 5)], 20)
        self.assertGreater(plain_steps, 3)
        operator = prior_preconditioned_misfit(
            DenseOperator([[float(v) for v in row] for row in self.J5]),
            DiagonalCovariance.from_standard_deviations(R_STDS),
            DenseCovariance.from_factor([[float(v) for v in r] for r in self.L5]),
        )
        self.assertEqual(_columns(operator), expected)
        self.assertEqual(operator.max_distinct_eigenvalues, 3)

    def test_distinct_eigenvalue_bound_never_exceeds_n(self):
        """With m >= n the bound is n, not n + 1."""
        tall = prior_preconditioned_misfit(
            DenseOperator([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            DiagonalCovariance([1.0, 1.0, 1.0]),
            DiagonalCovariance([1.0, 1.0]),
        )
        self.assertEqual(tall.max_distinct_eigenvalues, 2)

    def test_both_forms_take_about_rank_plus_one_steps(self):
        """N = 40, rank(J) = 4, dense prior: left and split end in ~5 steps."""
        rng = random.Random(3)
        n, m = 40, 4
        rows = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(m)]
        j = DenseOperator(rows)
        noise = DiagonalCovariance.from_standard_deviations([0.5, 1.0, 1.5, 2.0])
        prior = DenseCovariance(
            [[math.exp(-abs(a - c) / 8.0) for c in range(n)] for a in range(n)]
        )
        hessian = GaussNewtonOperator(j, noise=noise, prior=prior)
        b = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        split = solve_prior_preconditioned(hessian, b, prior, tolerance=1e-9)
        left = solve_prior_preconditioned(
            hessian, b, prior, form="left", tolerance=1e-9
        )
        plain = conjugate_gradient(hessian, b, tolerance=1e-9)
        for run in (split, left):
            self.assertEqual(run.krylov.stop_reason, "residual_tolerance")
            self.assertLessEqual(run.krylov.iterations, m + 1 + 2)
            self.assertLess(run.original_relative_residual, 1e-6)
            self.assertGreater(plain.iterations, 4 * run.krylov.iterations)
        self.assertIsInstance(left.krylov, PreconditionedKrylovResult)
        self.assertGreater(left.krylov.preconditioner_applications, 0)
        for u, v in zip(left.solution, split.solution, strict=True):
            self.assertAlmostEqual(u, v, 6)

    def test_floating_point_termination_with_margin(self):
        """A 30-parameter problem with rank(J) = 3: 4 steps, one of margin allowed."""
        rng = random.Random(7)
        n, m = 30, 3
        rows = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(m)]
        j = DenseOperator(rows)
        noise = DiagonalCovariance.from_standard_deviations([0.5, 1.0, 2.0])
        prior = DiagonalCovariance.from_standard_deviations(
            [1.0 + 0.1 * i for i in range(n)]
        )
        b = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        misfit = prior_preconditioned_misfit(j, noise, prior)
        run = conjugate_gradient(misfit, b, tolerance=1e-8)
        self.assertEqual(run.stop_reason, "residual_tolerance")
        self.assertLessEqual(run.iterations, m + 1 + 1)
        # the same data through the unpreconditioned Hessian needs far more steps
        hessian = GaussNewtonOperator(j, noise=noise, prior=prior)
        plain = conjugate_gradient(hessian, b, tolerance=1e-8)
        self.assertGreater(plain.iterations, 4 * run.iterations)
        # and the split solver reaches the same x with the small count
        outcome = solve_prior_preconditioned(hessian, b, prior, tolerance=1e-8)
        self.assertLessEqual(outcome.krylov.iterations, m + 1 + 1)
        self.assertLess(outcome.original_relative_residual, 1e-6)


class RefusalTests(unittest.TestCase):
    """A covariance that is only positive semidefinite has no prior form."""

    def test_semidefinite_covariances_are_refused(self):
        """Check: semidefinite covariances are refused."""
        psd = DenseMatrixCovariance([[1.0, 0.0], [0.0, 0.0]])
        self.assertFalse(psd.is_positive_definite)
        low_rank = LowRankPlusDiagonalCovariance([0.0, 0.0], [[1.0], [1.0]])
        self.assertFalse(low_rank.is_positive_definite)
        j = DenseOperator([[1.0, 2.0]])
        noise = DiagonalCovariance([1.0])
        for prior in (psd, low_rank):
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                split_prior_preconditioning(IdentityOperator(2), prior)
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                prior_preconditioner(prior)
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                prior_preconditioned_misfit(j, noise, prior)
            with self.assertRaisesRegex(ValueError, "semidefinite"):
                solve_prior_preconditioned(IdentityOperator(2), [1.0, 1.0], prior)

    def test_other_refusals(self):
        """Check: other refusals."""
        with self.assertRaises(TypeError):
            prior_preconditioner(object())
        with self.assertRaises(TypeError):
            split_prior_preconditioning(IdentityOperator(2), [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "dimension"):
            split_prior_preconditioning(IdentityOperator(3), DiagonalCovariance([1.0]))
        with self.assertRaisesRegex(ValueError, "square"):
            split_prior_preconditioning(
                DenseOperator([[1.0, 2.0]]), DiagonalCovariance([1.0])
            )
        with self.assertRaisesRegex(ValueError, "form"):
            solve_prior_preconditioned(
                IdentityOperator(1), [1.0], DiagonalCovariance([1.0]), form="right"
            )
        with self.assertRaisesRegex(ValueError, "noise has dimension"):
            prior_preconditioned_misfit(
                DenseOperator([[1.0, 2.0]]),
                DiagonalCovariance([1.0, 1.0]),
                DiagonalCovariance([1.0, 1.0]),
            )
        self.assertIsInstance(
            prior_preconditioner(DiagonalCovariance([2.0, 3.0])), PriorPreconditioner
        )

    def test_left_preconditioner_applies_the_covariance(self):
        """``P v = C v``: for C = diag(4, 9) the product is exact."""
        p = prior_preconditioner(
            DiagonalCovariance.from_standard_deviations((2.0, 3.0))
        )
        self.assertEqual(tuple(p.matvec([1.0, 1.0])), (4.0, 9.0))
        self.assertEqual(tuple(p.rmatvec([1.0, 1.0])), (4.0, 9.0))


class BackwardErrorTests(unittest.TestCase):
    """The attached backward error equals an independent computation."""

    # A = [[2, 1], [1, 3]]: eigenvalues (5 +- sqrt 5) / 2, spectral norm the larger.
    A = ((2.0, 1.0), (1.0, 3.0))
    NORM = (5.0 + math.sqrt(5.0)) / 2.0

    def _independent_eta(self, b, x, norm):
        residual = [
            Fraction(b[i])
            - sum(Fraction(self.A[i][j]) * Fraction(x[j]) for j in range(2))
            for i in range(2)
        ]
        rn = math.sqrt(float(sum(r * r for r in residual)))
        xn = math.sqrt(sum(v * v for v in x))
        bn = math.sqrt(sum(v * v for v in b))
        return rn / (norm * xn + bn), rn

    def test_given_norm_equals_the_independent_value(self):
        """Check: given norm equals the independent value."""
        op = DenseOperator([list(r) for r in self.A])
        b = [1.0, 2.0]
        result = conjugate_gradient(op, b, tolerance=1e-3, max_iterations=1)
        attached = attach_backward_error(op, b, result, operator_norm=self.NORM)
        eta, rn = self._independent_eta(b, result.solution, self.NORM)
        self.assertGreater(eta, 1e-3)  # a one-step iterate is not accurate
        self.assertAlmostEqual(attached.eta / eta, 1.0, 12)
        self.assertAlmostEqual(attached.backward_error.residual_norm / rn, 1.0, 12)
        self.assertEqual(attached.backward_error.operator_norm_source, "given")
        self.assertIs(attached.result, result)
        self.assertEqual(attached.status, result.status)
        self.assertEqual(attached.solution, result.solution)
        # one extra forward product, none with the transpose
        self.assertEqual(attached.backward_error.counts.forward, 1)
        self.assertEqual(attached.backward_error.counts.transpose, 0)

    def test_estimated_norm_leans_high(self):
        """The power-iteration norm is a lower bound, so eta is not below the exact."""
        op = DenseOperator([list(r) for r in self.A])
        b = [1.0, 2.0]
        result = conjugate_gradient(op, b, tolerance=1e-3, max_iterations=1)
        attached = attach_backward_error(op, b, result)
        eta, _ = self._independent_eta(b, result.solution, self.NORM)
        self.assertEqual(attached.backward_error.operator_norm_source, "estimate")
        self.assertGreaterEqual(attached.eta, eta * (1.0 - 1e-12))
        self.assertAlmostEqual(attached.eta / eta, 1.0, 5)

    def test_status_is_never_upgraded(self):
        """Check: status is never upgraded."""
        op = DenseOperator([list(r) for r in self.A])
        b = [1.0, 2.0]
        stopped = conjugate_gradient(op, b, tolerance=1e-14, max_iterations=1)
        self.assertEqual(stopped.status, "max_iterations")
        attached = attach_backward_error(op, b, stopped, operator_norm=self.NORM)
        self.assertEqual(attached.status, "max_iterations")
        # even a threshold above eta does not make a stopped run acceptable
        self.assertFalse(attached.accepts(1.0))
        done = conjugate_gradient(op, b, tolerance=1e-12)
        good = attach_backward_error(op, b, done, operator_norm=self.NORM)
        self.assertEqual(good.status, "converged")
        self.assertTrue(good.accepts(1e-10))
        self.assertFalse(good.accepts(0.0))
        self.assertLess(good.recursive_residual_gap, 1e-6)
        # the gap formula is pinned: shift the solver's figure by a known amount
        shifted = dataclasses.replace(done, residual_norm=done.residual_norm + 0.5)
        gap = attach_backward_error(
            op, b, shifted, operator_norm=self.NORM
        ).recursive_residual_gap
        scale = max(good.backward_error.residual_norm, good.backward_error.data_norm)
        self.assertAlmostEqual(gap * scale, 0.5, 9)
        with self.assertRaises(ValueError):
            good.accepts(-1.0)

    def test_a_given_solution_overrides_the_result(self):
        """Judging a recovered x of a transformed system, not the solver's y."""
        op = DenseOperator([list(r) for r in self.A])
        b = [1.0, 2.0]
        result = conjugate_gradient(op, b, tolerance=1e-12)
        wrong = [0.0, 0.0]
        attached = attach_backward_error(
            op, b, result, solution=wrong, operator_norm=self.NORM
        )
        # x = 0: eta = ||b|| / (0 + ||b||) = 1
        self.assertAlmostEqual(attached.eta, 1.0, 14)
        self.assertIsNone(attached.recursive_residual_gap)

    def test_split_solution_backward_error_is_on_the_original_system(self):
        """The reported eta of the split form uses H, b and x, not L'HL, L'b, y."""
        j = DenseOperator([[float(v) for v in row] for row in J_ROWS])
        noise = DiagonalCovariance.from_standard_deviations(R_STDS)
        prior = DenseCovariance.from_factor([[float(v) for v in r] for r in L_ROWS])
        hessian = GaussNewtonOperator(j, noise=noise, prior=prior)
        b = [1.0, -2.0, 3.0]
        outcome = solve_prior_preconditioned(
            hessian, b, prior, tolerance=1e-4, max_iterations=1, operator_norm=10.0
        )
        x = outcome.solution
        # independent H x in Fractions
        jf = _fractions(J_ROWS)
        _, r_inv = _exact_misfit()
        data = _matmul(_transpose(jf), _matmul(r_inv, jf))
        llf = _fractions(L_ROWS)
        c_inv = _inverse(_matmul(llf, _transpose(llf)))
        h = [[data[a][k] + c_inv[a][k] for k in range(3)] for a in range(3)]
        hx = _matvec_exact(h, [Fraction(v) for v in x])
        res = math.sqrt(float(sum((Fraction(b[i]) - hx[i]) ** 2 for i in range(3))))
        bn = math.sqrt(sum(v * v for v in b))
        xn = math.sqrt(sum(v * v for v in x))
        self.assertAlmostEqual(outcome.backward_error.residual_norm / res, 1.0, 10)
        self.assertAlmostEqual(
            outcome.backward_error.eta / (res / (10.0 * xn + bn)), 1.0, 10
        )
        self.assertAlmostEqual(outcome.original_relative_residual, res / bn, 10)
        self.assertIsNone(outcome.original_residual_ok)
        self.assertEqual(outcome.status, "max_iterations")

    def test_original_tolerance_flag(self):
        """Check: original tolerance flag."""
        j = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        prior = DiagonalCovariance([1.0, 4.0])
        hessian = GaussNewtonOperator(
            j, noise=DiagonalCovariance([1.0, 1.0]), prior=prior
        )
        loose = solve_prior_preconditioned(
            hessian, [1.0, 1.0], prior, tolerance=1e-12, original_tolerance=1e-9
        )
        self.assertTrue(loose.original_residual_ok)
        with self.assertRaises(ValueError):
            solve_prior_preconditioned(
                hessian, [1.0, 1.0], prior, original_tolerance=-1.0
            )

    def test_least_squares_result_carries_the_caveat(self):
        """Eta of A x = b is not a least-squares measure for an inconsistent system."""
        tall = DenseOperator([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        b = [1.0, 1.0, 0.0]
        result = lsqr(tall, b)
        attached = attach_backward_error(tall, b, result)
        self.assertTrue(attached.least_squares_caveat)
        self.assertGreater(attached.eta, 0.3)  # exact LS solution, eta ~ 0.52
        self.assertFalse(attached.accepts(1e-6))
        square = DenseOperator([list(r) for r in self.A])
        cg = conjugate_gradient(square, [1.0, 2.0])
        self.assertFalse(
            attach_backward_error(square, [1.0, 2.0], cg).least_squares_caveat
        )

    def test_original_tolerance_is_validated_before_the_solve(self):
        """A bad original_tolerance costs no operator product."""
        from uncertis.numerics.linalg import CountingOperator

        hessian = CountingOperator(IdentityOperator(2))
        for bad in (math.nan, -1.0, math.inf):
            with self.assertRaises(ValueError):
                solve_prior_preconditioned(
                    hessian,
                    [1.0, 1.0],
                    DiagonalCovariance([1.0, 1.0]),
                    original_tolerance=bad,
                )
        self.assertEqual(hessian.counts.forward, 0)

    def test_noise_refusal_names_the_noise(self):
        """A semidefinite noise covariance is refused with a message about R."""
        psd = DenseMatrixCovariance([[1.0, 0.0], [0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, r"noise covariance is only.*R\^-1"):
            prior_preconditioned_misfit(
                DenseOperator([[1.0, 2.0], [3.0, 4.0]]),
                psd,
                DiagonalCovariance([1.0, 1.0]),
            )

    def test_type_and_value_checks(self):
        """Check: type and value checks."""
        op = DenseOperator([list(r) for r in self.A])
        with self.assertRaises(TypeError):
            attach_backward_error(op, [1.0, 2.0], object())  # type: ignore[arg-type]
        result = conjugate_gradient(op, [1.0, 2.0])
        self.assertIsInstance(result, KrylovResult)
        with self.assertRaises(ValueError):
            attach_backward_error(op, [1.0, 2.0], result, solution=[1.0])
        with self.assertRaises(ValueError):
            attach_backward_error(op, [1.0, 2.0], result, operator_norm=-1.0)


class CallbackHessianTests(unittest.TestCase):
    """A matrix-free Hessian works as well as a Gauss-Newton operator."""

    def test_callback_hessian_with_split_form(self):
        """Check: callback hessian with split form."""
        h = [[5.0, 1.0], [1.0, 3.0]]

        def apply(v):
            return tuple(sum(h[i][k] * v[k] for k in range(2)) for i in range(2))

        op = CallbackOperator((2, 2), apply, apply, name="H")
        prior = DenseCovariance([[0.25, 0.0], [0.0, 0.5]])
        outcome = solve_prior_preconditioned(op, [1.0, 2.0], prior, tolerance=1e-13)
        x = outcome.solution
        # H x = b exactly: x = H^-1 b with det = 14
        self.assertAlmostEqual(x[0], (3.0 * 1.0 - 1.0 * 2.0) / 14.0, 10)
        self.assertAlmostEqual(x[1], (5.0 * 2.0 - 1.0 * 1.0) / 14.0, 10)
        self.assertIsInstance(
            split_prior_preconditioning(op, prior), SplitPriorPreconditioning
        )


if __name__ == "__main__":
    unittest.main()
