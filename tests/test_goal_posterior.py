"""Tests of the Gauss-Newton operator and the goal posterior variance (ADR-0424).

Every expected value comes from a route that does not use the code under test:
exact ``Fraction`` arithmetic written in this file (an exact inverse of the
dense Hessian ``J' Gamma^-1 J + C0^-1``), the closed forms of fixture MI-41 and
of a Householder-rotated diagonal Hessian with a known spectrum, a tridiagonal
Thomas solve for the large run, and a quadrature of a nonlinear posterior.
Fixture MI-41 is read from ``math_infra_oracles``, which imports nothing from
``probstat``.
"""

from __future__ import annotations

import math
import os
import tracemalloc
import unittest
from fractions import Fraction

import math_infra_oracles as oracles
from linalg_helpers import no_dense_guard

from probstat import inverse
from probstat.inverse import (
    GaussNewtonOperator,
    goal_posterior_covariance,
)
from probstat.linalg import (
    BlockDiagonalCovariance,
    CallbackOperator,
    DenseCovariance,
    DenseOperator,
    DiagonalCovariance,
    DiagonalOperator,
    ScaledIdentityCovariance,
)

F = Fraction


def exact_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse by Gauss-Jordan elimination with row swaps."""
    n = len(matrix)
    work = [
        list(row) + [F(int(i == j)) for j in range(n)] for i, row in enumerate(matrix)
    ]
    for col in range(n):
        pivot = next(r for r in range(col, n) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    x - factor * y for x, y in zip(work[r], work[col], strict=True)
                ]
    return [row[n:] for row in work]


def transposed(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the transpose."""
    return [list(column) for column in zip(*a, strict=True)]


def product(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact product of two matrices."""
    columns = transposed(b)
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), F(0)) for col in columns]
        for row in a
    ]


def quadratic(c: list[Fraction], a: list[list[Fraction]]) -> Fraction:
    """Return ``c' A c`` exactly."""
    return sum(
        (c[i] * a[i][j] * c[j] for i in range(len(c)) for j in range(len(c))), F(0)
    )


def fractions_of(rows: object) -> list[list[Fraction]]:
    """Return a nested sequence of floats or integers as exact Fractions."""
    return [[F(x) for x in row] for row in rows]  # type: ignore[attr-defined]


def exact_hessian(
    jacobian: list[list[Fraction]],
    noise: list[list[Fraction]],
    prior: list[list[Fraction]],
) -> list[list[Fraction]]:
    """Return ``J' Gamma^-1 J + C0^-1`` exactly."""
    middle = product(transposed(jacobian), product(exact_inverse(noise), jacobian))
    precision = exact_inverse(prior)
    n = len(prior)
    return [[middle[i][j] + precision[i][j] for j in range(n)] for i in range(n)]


# A dense 4 x 3 problem whose entries are exactly representable floats.
J_DENSE = [[2, -1, 0], [1, 3, 1], [0, 1, -2], [1, 0, 1]]
NOISE_DIAG = [1.0, 2.0, 0.5, 4.0]
PRIOR_DENSE = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
GOAL_DENSE = [1.0, -2.0, 0.5]


def dense_problem(forward_model: str = "linear") -> GaussNewtonOperator:
    """Return the Gauss-Newton operator of the dense 4 x 3 problem."""
    return GaussNewtonOperator(
        DenseOperator(J_DENSE),
        noise=DiagonalCovariance(NOISE_DIAG),
        prior=DenseCovariance(PRIOR_DENSE),
        forward_model=forward_model,  # type: ignore[arg-type]
    )


def dense_exact_variance() -> Fraction:
    """Return ``c' H^-1 c`` of the dense problem in exact arithmetic."""
    h = exact_hessian(
        fractions_of(J_DENSE),
        [[F(NOISE_DIAG[i]) if i == j else F(0) for j in range(4)] for i in range(4)],
        fractions_of(PRIOR_DENSE),
    )
    return quadratic([F(x) for x in GOAL_DENSE], exact_inverse(h))


class OperatorTests(unittest.TestCase):
    """The operator ``H`` against the exact dense Hessian."""

    def test_columns_equal_exact_hessian(self) -> None:
        """H e_j equals the exact column of J' Gamma^-1 J + C0^-1 (dense case)."""
        hessian = dense_problem()
        exact = exact_hessian(
            fractions_of(J_DENSE),
            [
                [F(NOISE_DIAG[i]) if i == j else F(0) for j in range(4)]
                for i in range(4)
            ],
            fractions_of(PRIOR_DENSE),
        )
        for j in range(3):
            unit = [1.0 if i == j else 0.0 for i in range(3)]
            column = hessian.matvec(unit)
            for i in range(3):
                self.assertAlmostEqual(column[i], float(exact[i][j]), places=13)

    def test_symmetric_and_positive(self) -> None:
        """Symmetry u'Hw = w'Hu and v'Hv > 0 for a few vectors (probe, not a proof)."""
        hessian = dense_problem()
        u = (1.0, -2.0, 0.5)
        w = (0.25, 3.0, -1.0)
        left = sum(a * b for a, b in zip(u, hessian.matvec(w), strict=True))
        right = sum(a * b for a, b in zip(w, hessian.matvec(u), strict=True))
        self.assertAlmostEqual(left, right, places=12)
        self.assertEqual(hessian.matvec(u), hessian.rmatvec(u))
        for v in (u, w, (1.0, 1.0, 1.0)):
            self.assertGreater(
                sum(a * b for a, b in zip(v, hessian.matvec(v), strict=True)), 0.0
            )

    def test_precision_operator_prior_gives_same_operator(self) -> None:
        """A diagonal prior as covariance or as a precision operator agree."""
        jac = DenseOperator([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
        noise = DiagonalCovariance([1.0, 0.5, 2.0])
        by_cov = GaussNewtonOperator(
            jac, noise=noise, prior=DiagonalCovariance([4.0, 0.25])
        )
        by_prec = GaussNewtonOperator(
            jac, noise=noise, prior_precision=DiagonalOperator([0.25, 4.0])
        )
        for v in ((1.0, 0.0), (0.0, 1.0), (2.0, -3.0)):
            for a, b in zip(by_cov.matvec(v), by_prec.matvec(v), strict=True):
                self.assertAlmostEqual(a, b, places=14)

    def test_jacobian_products_are_counted_separately(self) -> None:
        """One application of H costs one J product and one J' product."""
        hessian = dense_problem()
        hessian.matvec((1.0, 0.0, 0.0))
        hessian.matvec((0.0, 1.0, 0.0))
        counts = hessian.jacobian_counts
        self.assertEqual((counts.forward, counts.transpose), (2, 2))
        self.assertEqual(hessian.applications, 2)


class Mi41Tests(unittest.TestCase):
    """Fixture MI-41: linear Gaussian posterior with a goal."""

    def setUp(self) -> None:
        """Build the MI-41 operator: G = I, C0 = diag(4, 9), Gamma = I."""
        self.fixture = oracles.fixture("MI-41")
        self.hessian = GaussNewtonOperator(
            DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            noise=DiagonalCovariance([1.0, 1.0]),
            prior=DiagonalCovariance([4.0, 9.0]),
            forward_model="linear",
        )
        self.goal = (1.0, 2.0)

    def test_hessian_is_posterior_precision(self) -> None:
        """MI-41: H = diag(5/4, 10/9) from the fixture."""
        precision = self.fixture["posterior_precision"]
        for j in range(2):
            unit = [float(i == j) for i in range(2)]
            column = self.hessian.matvec(unit)
            for i in range(2):
                self.assertAlmostEqual(column[i], float(precision[i][j]), places=14)  # type: ignore[index]

    def test_goal_variance_is_22_over_5(self) -> None:
        """MI-41: c' H^-1 c = 4.4 by CG, MINRES and the full-rank low-rank route."""
        exact = float(self.fixture["goal_variance"])  # type: ignore[arg-type]
        self.assertEqual(self.fixture["goal_variance"], F(22, 5))
        for method in ("cg", "minres"):
            result = goal_posterior_covariance(self.hessian, self.goal, method=method)  # type: ignore[arg-type]
            self.assertTrue(result.converged, method)
            self.assertEqual(result.status, "converged")
            self.assertEqual(result.label, "exact_linear_gaussian")
            self.assertAlmostEqual(result.variance, exact, places=12)
            self.assertLessEqual(
                abs(result.variance - exact), result.error_bound + 1e-15
            )
            self.assertEqual(result.error_bound_basis, "residual_certified")
            # c' C0 c = 4 + 4 * 9 = 40
            self.assertAlmostEqual(result.prior_variance, 40.0, places=12)
        low = goal_posterior_covariance(
            self.hessian, self.goal, method="low_rank", rank=2
        )
        self.assertAlmostEqual(low.variance, exact, places=10)
        self.assertAlmostEqual(low.error_bound, 0.0, places=10)
        self.assertEqual(low.rank, 2)
        # whitened eigenvalues (4, 9): the smallest retained one is 4
        self.assertAlmostEqual(low.smallest_retained_eigenvalue, 4.0, places=8)

    def test_whitened_eigenvalues_give_the_fixture_information_gain(self) -> None:
        """The existing information route reproduces the fixture's (ln 50)/2."""
        info = inverse.prior_whitened_information(
            DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            DiagonalCovariance([1.0, 1.0]),
            DiagonalCovariance([4.0, 9.0]).factor_operator(),
        )
        self.assertAlmostEqual(
            info.mutual_information,
            float(self.fixture["information_gain_float"]),  # type: ignore[arg-type]
            places=12,
        )


class DenseExactTests(unittest.TestCase):
    """A dense 4 x 3 problem against the exact Fraction inverse."""

    def test_cg_and_minres_agree_with_exact_value_within_the_bound(self) -> None:
        """Both Krylov routes land within tolerance and inside the stated bound."""
        exact = float(dense_exact_variance())
        for method in ("cg", "minres"):
            result = goal_posterior_covariance(
                dense_problem(),
                GOAL_DENSE,
                method=method,  # type: ignore[arg-type]
                smallest_eigenvalue_lower_bound=1.0 / 9.0,  # 1 / trace(C0)
            )
            self.assertTrue(result.converged, method)
            self.assertAlmostEqual(result.variance, exact, places=10)
            self.assertLessEqual(
                abs(result.variance - exact), result.error_bound + 1e-14
            )

    def test_bound_contains_a_deliberately_inexact_result(self) -> None:
        """One CG iteration misses the value; the reported bound still covers it."""
        exact = float(dense_exact_variance())
        result = goal_posterior_covariance(
            dense_problem(),
            GOAL_DENSE,
            method="cg",
            max_iterations=1,
            smallest_eigenvalue_lower_bound=1.0 / 9.0,
        )
        self.assertEqual(result.status, "max_iterations")
        self.assertFalse(result.converged)
        actual = abs(result.variance - exact)
        self.assertGreater(actual, 1e-6)
        self.assertLessEqual(actual, result.error_bound)
        # the bound is informative, not astronomically loose
        self.assertLess(result.error_bound, 1e3 * actual)
        lo, hi = result.interval
        self.assertLessEqual(lo, exact)
        self.assertGreaterEqual(hi, exact)

    def test_bound_formula_from_an_exact_residual(self) -> None:
        """error_bound = ||c - H x|| ||c|| / ell with the residual of the result."""
        ell = 1.0 / 9.0
        result = goal_posterior_covariance(
            dense_problem(),
            GOAL_DENSE,
            max_iterations=1,
            smallest_eigenvalue_lower_bound=ell,
        )
        h = exact_hessian(
            fractions_of(J_DENSE),
            [
                [F(NOISE_DIAG[i]) if i == j else F(0) for j in range(4)]
                for i in range(4)
            ],
            fractions_of(PRIOR_DENSE),
        )
        x = [F(v) for v in result.solution]
        c = [F(v) for v in GOAL_DENSE]
        residual = [
            c[i] - sum((h[i][j] * x[j] for j in range(3)), F(0)) for i in range(3)
        ]
        r_norm = math.sqrt(float(sum((v * v for v in residual), F(0))))
        c_norm = math.sqrt(float(sum((v * v for v in c), F(0))))
        self.assertAlmostEqual(result.error_bound, r_norm * c_norm / ell, delta=1e-9)
        self.assertAlmostEqual(result.relative_residual, r_norm / c_norm, delta=1e-9)

    def test_no_bound_without_a_lower_eigenvalue_bound(self) -> None:
        """A dense prior gives no automatic bound: the field is nan, not zero."""
        result = goal_posterior_covariance(dense_problem(), GOAL_DENSE)
        self.assertTrue(math.isnan(result.error_bound))
        self.assertEqual(result.error_bound_basis, "unavailable")
        self.assertLess(result.relative_residual, 1e-8)

    def test_goal_vector_prior_variance_and_counts(self) -> None:
        """The value c' C0 c of the dense prior and the product counts of one solve."""
        c = [F(x) for x in GOAL_DENSE]
        prior = fractions_of(PRIOR_DENSE)
        result = goal_posterior_covariance(dense_problem(), GOAL_DENSE)
        self.assertAlmostEqual(
            result.prior_variance, float(quadratic(c, prior)), places=12
        )
        self.assertEqual(result.jacobian_counts.forward, result.hessian_applications)
        self.assertEqual(result.jacobian_counts.transpose, result.hessian_applications)
        self.assertGreaterEqual(result.hessian_applications, result.iterations)

    def test_zero_goal_gives_zero_variance(self) -> None:
        """A zero goal c = 0 gives variance 0 (stop reason zero_rhs) without error."""
        result = goal_posterior_covariance(dense_problem(), (0.0, 0.0, 0.0))
        self.assertEqual(result.variance, 0.0)
        self.assertEqual(result.status, "converged")

    def test_indefinite_hessian_is_not_reported_as_success(self) -> None:
        """A negative-definite H (invalid prior precision) never maps to converged."""
        bad = GaussNewtonOperator(
            DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_precision=DiagonalOperator([-5.0, -5.0]),
        )
        result = goal_posterior_covariance(bad, (1.0, 1.0), method="cg")
        self.assertEqual(result.status, "breakdown")
        self.assertFalse(result.converged)


class LowRankTests(unittest.TestCase):
    """Low-rank route on a Hessian with a known spectrum."""

    N = 10
    D = [10.0, 5.0, 3.0, 2.0, 1.0, 0.5, 0.25, 0.0, 0.0, 0.0]
    U = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]  # u'u = 4, so Q = I - u u'/2 is dyadic
    GOAL = [1.0, -1.0, 2.0, 0.5, -0.5, 1.0, 0.0, 1.5, -2.0, 1.0]

    def rotation(self) -> list[list[Fraction]]:
        """Return the exact Householder matrix Q = I - u u' / 2."""
        n = self.N
        return [
            [F(int(i == j)) - F(self.U[i] * self.U[j], 2) for j in range(n)]
            for i in range(n)
        ]

    def hessian(self) -> GaussNewtonOperator:
        """Return H = J'J + I with J = diag(D) Q (so K'K = Q' D^2 Q)."""
        q = self.rotation()
        rows = [
            [float(self.D[i] * q[i][j]) for j in range(self.N)] for i in range(self.N)
        ]
        return GaussNewtonOperator(
            DenseOperator(rows),
            noise=DiagonalCovariance([1.0] * self.N),
            prior=DiagonalCovariance([1.0] * self.N),
            forward_model="linear",
        )

    def test_truncated_variance_and_bound_against_exact_spectrum(self) -> None:
        """v_lr, the exact variance and the truncation bound from the known spectrum."""
        n = self.N
        q = self.rotation()
        goal = [F(x) for x in self.GOAL]
        lam = [F(d).limit_denominator(64) ** 2 for d in self.D]
        # exact leading eigenpairs: eigenvector k of K'K is row k of Q
        coeff = [sum((q[k][j] * goal[j] for j in range(n)), F(0)) for k in range(n)]
        prior_variance = sum((x * x for x in goal), F(0))
        rank = 4
        retained = sum(
            (lam[k] / (1 + lam[k]) * coeff[k] ** 2 for k in range(rank)), F(0)
        )
        expected_lr = prior_variance - retained
        exact_variance = prior_variance - sum(
            (lam[k] / (1 + lam[k]) * coeff[k] ** 2 for k in range(n)), F(0)
        )
        outside = prior_variance - sum((coeff[k] ** 2 for k in range(rank)), F(0))
        tau = lam[rank - 1] / (1 + lam[rank - 1])
        expected_bound = tau * outside
        # the exact variance by an independent exact inverse of H = J'J + I
        j_exact = [[F(self.D[i]) * q[i][c] for c in range(n)] for i in range(n)]
        h = exact_hessian(j_exact, oracles_identity(n), oracles_identity(n))
        self.assertEqual(quadratic(goal, exact_inverse(h)), exact_variance)

        result = goal_posterior_covariance(
            self.hessian(), self.GOAL, method="low_rank", rank=rank
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.rank, rank)
        self.assertAlmostEqual(result.variance, float(expected_lr), places=8)
        self.assertAlmostEqual(
            result.smallest_retained_eigenvalue, float(lam[rank - 1]), places=8
        )
        self.assertAlmostEqual(result.error_bound, float(expected_bound), places=8)
        excess = float(expected_lr - exact_variance)
        self.assertGreater(excess, 0.0)
        self.assertLessEqual(excess, result.error_bound + 1e-9)
        self.assertGreaterEqual(float(exact_variance), result.interval[0] - 1e-9)
        self.assertLessEqual(float(exact_variance), result.interval[1] + 1e-9)
        self.assertEqual(result.error_bound_basis, "truncation_exact_pairs_assumed")
        self.assertAlmostEqual(result.prior_variance, float(prior_variance), places=10)

    def test_full_rank_removes_the_excess(self) -> None:
        """Keeping every nonzero eigenpair reproduces the exact variance."""
        q = self.rotation()
        goal = [F(x) for x in self.GOAL]
        coeff = [
            sum((q[k][j] * goal[j] for j in range(self.N)), F(0)) for k in range(self.N)
        ]
        lam = [F(d).limit_denominator(64) ** 2 for d in self.D]
        exact = sum((x * x for x in goal), F(0)) - sum(
            (lam[k] / (1 + lam[k]) * coeff[k] ** 2 for k in range(self.N)), F(0)
        )
        result = goal_posterior_covariance(
            self.hessian(), self.GOAL, method="low_rank", rank=7
        )
        self.assertAlmostEqual(result.variance, float(exact), places=8)

    def test_krylov_routes_agree_with_exact_value(self) -> None:
        """CG and MINRES give the exact variance of the same Hessian."""
        q = self.rotation()
        goal = [F(x) for x in self.GOAL]
        j_exact = [
            [F(self.D[i]) * q[i][c] for c in range(self.N)] for i in range(self.N)
        ]
        h = exact_hessian(j_exact, oracles_identity(self.N), oracles_identity(self.N))
        exact = float(quadratic(goal, exact_inverse(h)))
        for method in ("cg", "minres"):
            result = goal_posterior_covariance(self.hessian(), self.GOAL, method=method)  # type: ignore[arg-type]
            self.assertAlmostEqual(result.variance, exact, places=8)
            self.assertLessEqual(
                abs(result.variance - exact), result.error_bound + 1e-12
            )

    def test_low_rank_needs_factor_prior_and_rank(self) -> None:
        """The low-rank route refuses a precision-only prior and a missing rank."""
        precision_only = GaussNewtonOperator(
            DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_precision=DiagonalOperator([1.0, 1.0]),
        )
        with self.assertRaises(ValueError):
            goal_posterior_covariance(
                precision_only, (1.0, 1.0), method="low_rank", rank=1
            )
        with self.assertRaises(ValueError):
            goal_posterior_covariance(self.hessian(), self.GOAL, method="low_rank")
        with self.assertRaises(ValueError):
            goal_posterior_covariance(
                self.hessian(), self.GOAL, method="low_rank", rank=0
            )

    def test_block_and_scaled_identity_covariances_are_accepted(self) -> None:
        """Other covariance factor types run through the same operator."""
        jac = DenseOperator([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]])
        noise = BlockDiagonalCovariance([ScaledIdentityCovariance(2, 0.5)])
        prior = ScaledIdentityCovariance(3, 2.0)
        hessian = GaussNewtonOperator(
            jac, noise=noise, prior=prior, forward_model="linear"
        )
        h = exact_hessian(
            [[F(1), F(0), F(2)], [F(0), F(1), F(-1)]],
            [[F(1, 2), F(0)], [F(0), F(1, 2)]],
            [[F(2), F(0), F(0)], [F(0), F(2), F(0)], [F(0), F(0), F(2)]],
        )
        goal = [F(1), F(2), F(-1)]
        result = goal_posterior_covariance(hessian, [1.0, 2.0, -1.0])
        self.assertAlmostEqual(
            result.variance, float(quadratic(goal, exact_inverse(h))), places=10
        )
        self.assertEqual(
            result.error_bound_basis, "residual_certified"
        )  # 1 / 2 lower bound


def oracles_identity(n: int) -> list[list[Fraction]]:
    """Return the exact identity matrix of order ``n``."""
    return [[F(int(i == j)) for j in range(n)] for i in range(n)]


class LabelTests(unittest.TestCase):
    """The Laplace label of a nonlinear forward map."""

    def test_nonlinear_label_and_gauss_newton_value(self) -> None:
        """G(m) = m^2 at m = 1: GN variance is 4/17 and labelled an approximation."""
        # J = [2], Gamma = 1, C0 = 4: H = 4 + 1/4 = 17/4
        hessian = GaussNewtonOperator(
            DenseOperator([[2.0]]),
            noise=DiagonalCovariance([1.0]),
            prior=DiagonalCovariance([4.0]),
        )
        result = goal_posterior_covariance(hessian, (1.0,))
        self.assertEqual(result.label, "gauss_newton_laplace_approximation")
        self.assertAlmostEqual(result.variance, float(F(4, 17)), places=12)

    def test_laplace_value_differs_from_the_quadrature_posterior(self) -> None:
        """The exact posterior variance of m^2 = y by quadrature is far from 4/17."""
        # posterior density ~ exp(-(1 - m^2)^2 / 2 - m^2 / 8), bimodal at +-1
        n = 40001
        lo, hi = -8.0, 8.0
        step = (hi - lo) / (n - 1)
        grid = [lo + i * step for i in range(n)]
        weights = [math.exp(-((1.0 - m * m) ** 2) / 2.0 - m * m / 8.0) for m in grid]
        total = math.fsum(weights)
        mean = math.fsum(w * m for w, m in zip(weights, grid, strict=True)) / total
        variance = (
            math.fsum(w * (m - mean) ** 2 for w, m in zip(weights, grid, strict=True))
            / total
        )
        self.assertGreater(variance, 3.0 * float(F(4, 17)))
        hessian = GaussNewtonOperator(
            DenseOperator([[2.0]]),
            noise=DiagonalCovariance([1.0]),
            prior=DiagonalCovariance([4.0]),
            forward_model="linear",
        )
        self.assertEqual(hessian.label, "exact_linear_gaussian")

    def test_default_label_is_the_safe_one(self) -> None:
        """Without a declaration the label says Laplace approximation."""
        hessian = GaussNewtonOperator(
            DenseOperator([[1.0]]),
            noise=DiagonalCovariance([1.0]),
            prior=DiagonalCovariance([1.0]),
        )
        self.assertEqual(hessian.forward_model, "linearized")


class ValidationTests(unittest.TestCase):
    """Argument checking."""

    def make(self, **kw: object) -> GaussNewtonOperator:
        """Build a 2 x 2 operator, overriding keyword arguments."""
        args: dict[str, object] = {
            "noise": DiagonalCovariance([1.0, 1.0]),
            "prior": DiagonalCovariance([1.0, 1.0]),
        }
        args.update(kw)
        return GaussNewtonOperator(DenseOperator([[1.0, 0.0], [0.0, 1.0]]), **args)  # type: ignore[arg-type]

    def test_constructor_refusals(self) -> None:
        """Dimension, prior description and label errors are refused."""
        with self.assertRaises(ValueError):
            self.make(noise=DiagonalCovariance([1.0]))
        with self.assertRaises(ValueError):
            self.make(prior=DiagonalCovariance([1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            self.make(prior=None)
        with self.assertRaises(ValueError):
            self.make(prior_precision=DiagonalOperator([1.0, 1.0]))
        with self.assertRaises(ValueError):
            self.make(forward_model="exact")
        with self.assertRaises(TypeError):
            self.make(noise=3.0)
        with self.assertRaises(ValueError):
            self.make(prior=None, prior_precision=DiagonalOperator([1.0, 1.0, 1.0]))

    def test_call_refusals(self) -> None:
        """Wrong goal length, tolerance, method and operator type are refused."""
        hessian = self.make()
        with self.assertRaises(ValueError):
            goal_posterior_covariance(hessian, (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            goal_posterior_covariance(hessian, (1.0, 2.0), tolerance=0.0)
        with self.assertRaises(ValueError):
            goal_posterior_covariance(hessian, (1.0, 2.0), method="lu")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            goal_posterior_covariance(DenseOperator([[1.0]]), (1.0,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            goal_posterior_covariance(
                hessian, (1.0, 2.0), smallest_eigenvalue_lower_bound=-1.0
            )


def tridiagonal_solve(
    lower: list[float], diag: list[float], upper: list[float], rhs: list[float]
) -> list[float]:
    """Solve a tridiagonal system by the Thomas algorithm (independent route)."""
    n = len(diag)
    c = [0.0] * n
    d = [0.0] * n
    c[0] = upper[0] / diag[0] if n > 1 else 0.0
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denominator = diag[i] - lower[i - 1] * c[i - 1]
        c[i] = upper[i] / denominator if i < n - 1 else 0.0
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denominator
    x = [0.0] * n
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


class LargeNoDenseTests(unittest.TestCase):
    """n = 10^4 with a first-difference Jacobian: nothing dense is built."""

    def run_case(self, n: int, *, measure_memory: bool) -> int:
        """Run CG on H = D'D + I (D the first difference) and check everything."""
        m = n - 1

        def forward(v: tuple[float, ...]) -> list[float]:
            """Return D v, the first differences."""
            return [v[i + 1] - v[i] for i in range(m)]

        def adjoint(w: tuple[float, ...]) -> list[float]:
            """Return D' w."""
            out = [0.0] * n
            for i in range(m):
                out[i] -= w[i]
                out[i + 1] += w[i]
            return out

        jacobian = CallbackOperator((m, n), forward, adjoint, name="first difference")
        hessian = GaussNewtonOperator(
            jacobian,
            noise=DiagonalCovariance([1.0] * m),
            prior=DiagonalCovariance([1.0] * n),
            forward_model="linear",
        )
        goal = [math.sin(0.001 * i) + (1.0 if i == n // 2 else 0.0) for i in range(n)]
        # H = D'D + I is tridiagonal: diagonal 3 inside and 2 at the two ends
        # (D'D has diagonal 1 at the ends, 2 inside), off-diagonal -1.
        diag = [3.0] * n
        diag[0] = 2.0
        diag[-1] = 2.0
        off = [-1.0] * (n - 1)
        reference = tridiagonal_solve(off, diag, off, goal)
        expected = math.fsum(a * b for a, b in zip(goal, reference, strict=True))

        if measure_memory:
            tracemalloc.start()
        try:
            with no_dense_guard() as record:
                result = goal_posterior_covariance(hessian, goal, tolerance=1e-10)
            peak = tracemalloc.get_traced_memory()[1] if measure_memory else 0
        finally:
            if measure_memory:
                tracemalloc.stop()
        self.assertEqual(record.refused, [])
        self.assertEqual(record.calls, [])
        if measure_memory:
            # a dense n x n float array alone would need 8 n^2 bytes
            self.assertLess(peak, 8 * n * n / 20)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.variance, expected, delta=1e-7 * abs(expected))
        self.assertLessEqual(abs(result.variance - expected), result.error_bound)
        # the work is a handful of products, not n of them
        self.assertEqual(result.jacobian_counts.forward, result.hessian_applications)
        self.assertEqual(result.jacobian_counts.transpose, result.hessian_applications)
        self.assertLess(result.hessian_applications, 200)
        self.assertLess(result.hessian_applications, n // 20)
        return peak

    def test_ten_thousand_unknowns(self) -> None:
        """With n = 10^4: no materialize call, exact value, few products."""
        self.run_case(10_000, measure_memory=False)

    def test_memory_stays_far_below_a_dense_matrix(self) -> None:
        """With n = 2000 under tracemalloc: peak below 1/20 of one dense n x n array."""
        peak = self.run_case(2_000, measure_memory=True)
        self.assertGreater(peak, 0)

    @unittest.skipUnless(os.environ.get("PROBSTAT_SLOW") == "1", "slow tier")
    def test_memory_at_ten_thousand_unknowns(self) -> None:
        """Slow tier: the memory check of the n = 10^4 run."""
        self.run_case(10_000, measure_memory=True)


if __name__ == "__main__":
    unittest.main()
