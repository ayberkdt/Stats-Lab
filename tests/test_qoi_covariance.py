"""Tests of the posterior covariance of a few quantities of interest (ADR-0362).

Every reference comes from a route that does not use the code under test: the
data-space formula ``C0 - C0 A' S^-1 A C0`` in exact ``Fraction`` arithmetic or
in plain lists (the code under test works in prior-whitened coordinates with
conjugate gradients), an eigendecomposition of the dense ``K'K`` made here, and
the closed forms of the AF-05 fixture.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from fractions import Fraction
from unittest import mock

import engineering_oracles as oracle

from uncertis import inverse
from uncertis.inverse.gaussian import qoi_covariance
from uncertis.numerics import linalg

Q = Fraction


# ---------------------------------------------------------------------------
# Exact dense reference (independent of the code under test)
# ---------------------------------------------------------------------------


def fmat(rows):
    """Return a matrix of Fractions."""
    return [[Q(x) for x in row] for row in rows]


def tr(a):
    """Return the transpose."""
    return [list(col) for col in zip(*a, strict=True)]


def mm(a, b):
    """Return the product of two Fraction matrices."""
    bt = tr(b)
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), Q(0)) for col in bt]
        for row in a
    ]


def inv(a):
    """Return the inverse by Gauss-Jordan elimination in exact arithmetic."""
    n = len(a)
    work = [list(row) + [Q(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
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


def sub(a, b):
    """Return ``a - b``."""
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def posterior_covariance(a, p, gamma):
    """Return ``C0 - C0 A' S^-1 A C0`` with ``C0 = P P'``, ``S = A C0 A' + Gamma``."""
    c0 = mm(p, tr(p))
    s = [
        [x + y for x, y in zip(r, t, strict=True)]
        for r, t in zip(mm(mm(a, c0), tr(a)), gamma, strict=True)
    ]
    gain = mm(mm(c0, tr(a)), inv(s))
    return sub(c0, mm(gain, mm(a, c0)))


def qoi_reference(g, cov):
    """Return the exact ``G C G'`` as floats."""
    full = mm(mm(g, cov), tr(g))
    return [[float(x) for x in row] for row in full]


def max_diff(left, right):
    """Return the largest entrywise absolute difference of two matrices."""
    return max(
        abs(a - b)
        for lr, rr in zip(left, right, strict=True)
        for a, b in zip(lr, rr, strict=True)
    )


# ---------------------------------------------------------------------------
# A small dense case with distinct spectrum (rational entries)
# ---------------------------------------------------------------------------

A_SMALL = [
    [3, 1, 0, 2, -1, 0],
    [0, 2, 1, 0, 1, 1],
    [1, 0, 4, 1, 0, -1],
    [2, -1, 0, 3, 1, 0],
    [0, 1, 1, 0, 2, 1],
    [1, 1, 0, -1, 0, 3],
    [-1, 0, 2, 1, 1, 0],
]
P_SMALL = [
    [2, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0],
    [0, 1, 3, 0, 0, 0],
    [1, 0, 1, 2, 0, 0],
    [0, 0, 1, 1, 1, 0],
    [1, 0, 0, 1, 0, 2],
]
GAMMA_SMALL = [
    [4 if i == j else (1 if abs(i - j) == 1 else 0) for j in range(7)] for i in range(7)
]
G_SMALL = [
    [1, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, -1],
    [1, 1, 1, 1, 1, 1],
]


def small_arguments():
    """Return the keyword arguments of the small problem."""
    return {
        "noise": linalg.DenseCovariance(
            tuple(tuple(float(x) for x in r) for r in GAMMA_SMALL)
        ),
        "prior_factor": tuple(tuple(float(x) for x in r) for r in P_SMALL),
    }


def small_dense_a():
    """Return ``A`` as float rows."""
    return tuple(tuple(float(x) for x in r) for r in A_SMALL)


def small_exact():
    """Return the exact QoI covariance of the small problem as floats."""
    cov = posterior_covariance(fmat(A_SMALL), fmat(P_SMALL), fmat(GAMMA_SMALL))
    return qoi_reference(fmat(G_SMALL), cov)


def small_eigenpairs():
    """Return ``(lambda, v)`` of ``K'K = P' A' Gamma^-1 A P``, descending, in floats.

    The matrix is assembled in exact arithmetic and diagonalized by the
    library's Jacobi routine; the new code is not involved.
    """
    h = mm(
        mm(tr(fmat(P_SMALL)), tr(fmat(A_SMALL))),
        mm(inv(fmat(GAMMA_SMALL)), mm(fmat(A_SMALL), fmat(P_SMALL))),
    )
    values, vectors = linalg.symmetric_eigen(
        tuple(tuple(float(x) for x in r) for r in h)
    )
    order = sorted(range(len(values)), key=lambda i: -values[i])
    return (
        [values[i] for i in order],
        [tuple(vectors[row][i] for row in range(len(values))) for i in order],
    )


# ---------------------------------------------------------------------------
# AF-05 and the exact route
# ---------------------------------------------------------------------------


class ExactRouteTest(unittest.TestCase):
    """The CG route against exact dense references."""

    def test_af_05_goal_variances_and_cross_covariance(self) -> None:
        """AF-05: theta1, theta2 and their sum; covariance diag(3/5, 1)."""
        fx = oracle.fixture("AF-05")
        goals = ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
        result = inverse.qoi_posterior_covariance(
            ((1.0, 0.0), (1.0, 0.0)),
            noise=linalg.DenseCovariance(((2.0, 1.0), (1.0, 2.0))),
            prior_factor=linalg.DenseCovariance(((1.0, 0.0), (0.0, 1.0))),
            qoi=goals,
        )
        variances = fx["goal_variances"]  # type: ignore[index]
        for i, name in enumerate(("theta1", "theta2", "sum")):
            self.assertAlmostEqual(
                result.latent_covariance[i][i],
                float(variances[name]),
                delta=1e-12,  # type: ignore[index]
            )
        # Cross covariances from diag(3/5, 1): theta1-theta2 = 0, theta1-sum = 3/5.
        self.assertAlmostEqual(result.latent_covariance[0][1], 0.0, delta=1e-12)
        self.assertAlmostEqual(result.latent_covariance[0][2], 0.6, delta=1e-12)
        self.assertAlmostEqual(result.latent_covariance[1][2], 1.0, delta=1e-12)
        self.assertEqual(
            result.prior_covariance, ((1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 2.0))
        )
        self.assertIsNone(result.predicted_measurement_covariance)

    def test_small_case_against_exact_fractions(self) -> None:
        """A 7 x 6 problem with a dense prior factor and a dense noise matrix."""
        expected = small_exact()
        result = inverse.qoi_posterior_covariance(
            small_dense_a(),
            qoi=tuple(tuple(float(x) for x in r) for r in G_SMALL),
            **small_arguments(),
        )
        # CG on I + K'K with the requested 1e-10 relative residual; entries are O(1-30).
        self.assertLess(max_diff(result.latent_covariance, expected), 1e-8)
        self.assertEqual(len(result.latent_covariance), 3)
        for i in range(3):
            for j in range(3):
                self.assertEqual(
                    result.latent_covariance[i][j], result.latent_covariance[j][i]
                )
        # The latent covariance is below the prior covariance in the diagonal.
        for i in range(3):
            self.assertLess(
                result.latent_covariance[i][i], result.prior_covariance[i][i]
            )

    def test_accounting_is_consistent(self) -> None:
        """Counts, iterations and residuals describe the q solves."""
        result = inverse.qoi_posterior_covariance(
            small_dense_a(),
            qoi=tuple(tuple(float(x) for x in r) for r in G_SMALL),
            **small_arguments(),
        )
        self.assertEqual(result.solves, 3)
        self.assertEqual(len(result.iterations), 3)
        self.assertTrue(all(1 <= k <= 6 + 1 for k in result.iterations))
        self.assertTrue(
            all(r <= 10 * result.tolerance for r in result.relative_residuals)
        )
        self.assertEqual(set(result.stop_reasons), {"residual_tolerance"})
        # Every application of I + K'K is one A and one A' application.
        self.assertEqual(result.forward_counts.forward, result.precision_applications)
        self.assertEqual(result.forward_counts.transpose, result.precision_applications)
        # Per solve: the iterations, the start residual and the final true residual.
        self.assertEqual(
            result.precision_applications, sum(k + 2 for k in result.iterations)
        )
        self.assertEqual(result.qoi_counts.transpose, 3)
        self.assertEqual(result.qoi_counts.forward, 0)
        self.assertEqual(
            result.factor_counts.transpose, result.precision_applications + 3
        )
        self.assertEqual(result.factor_counts.forward, result.precision_applications)

    def test_predicted_measurement_covariance_adds_the_new_noise(self) -> None:
        """Latent and predicted matrices differ by R_new; dense posterior agrees."""
        g = tuple(tuple(float(x) for x in r) for r in G_SMALL)
        r_new = ((2.0, 0.5, 0.0), (0.5, 3.0, 0.25), (0.0, 0.25, 1.0))
        result = inverse.qoi_posterior_covariance(
            small_dense_a(), qoi=g, new_noise=r_new, **small_arguments()
        )
        assert result.predicted_measurement_covariance is not None
        expected = small_exact()
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    result.predicted_measurement_covariance[i][j],
                    expected[i][j] + r_new[i][j],
                    delta=1e-8,
                )
                self.assertAlmostEqual(
                    result.predicted_measurement_covariance[i][j]
                    - result.latent_covariance[i][j],
                    r_new[i][j],
                    delta=1e-12,
                )
        # Cross-check against the existing dense posterior's predictive.
        dense = inverse.linear_gaussian_posterior(
            small_dense_a(),
            (0.0,) * 7,
            noise=small_arguments()["noise"],
            prior_factor=small_arguments()["prior_factor"],
            method="parameter_space",
        )
        predictive = dense.predictive(g, noise=linalg.DenseCovariance(r_new))
        self.assertLess(
            max_diff(predictive.covariance, result.predicted_measurement_covariance),
            1e-8,
        )
        # A covariance factor is accepted as well.
        factor_result = inverse.qoi_posterior_covariance(
            small_dense_a(),
            qoi=g,
            new_noise=linalg.DiagonalCovariance([1.0, 2.0, 3.0]),
            **small_arguments(),
        )
        assert factor_result.predicted_measurement_covariance is not None
        self.assertAlmostEqual(
            factor_result.predicted_measurement_covariance[1][1]
            - factor_result.latent_covariance[1][1],
            2.0,
            delta=1e-12,
        )

    def test_rank_deficient_prior_on_its_supported_subspace(self) -> None:
        """A 6 x 3 prior factor: C0 is singular; a row outside its range has 0."""
        p = [[1, 0, 0], [1, 1, 0], [0, 2, 1], [0, 0, 1], [1, 0, 2], [0, 1, 0]]
        gamma = [
            [3 if i == j else (1 if abs(i - j) == 1 else 0) for j in range(7)]
            for i in range(7)
        ]
        # Third row of g is orthogonal to every column of P: its prior variance is 0.
        g = [[1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0], [1, -1, 0, 0, 0, 1]]
        self.assertEqual(
            [sum(gi * pi[k] for gi, pi in zip(g[2], p, strict=True)) for k in range(3)],
            [0, 0, 0],
        )
        cov = posterior_covariance(fmat(A_SMALL), fmat(p), fmat(gamma))
        expected = qoi_reference(fmat(g), cov)
        result = inverse.qoi_posterior_covariance(
            small_dense_a(),
            noise=linalg.DenseCovariance(
                tuple(tuple(float(x) for x in r) for r in gamma)
            ),
            prior_factor=tuple(tuple(float(x) for x in r) for r in p),
            qoi=tuple(tuple(float(x) for x in r) for r in g),
        )
        self.assertLess(max_diff(result.latent_covariance, expected), 1e-8)
        self.assertEqual(result.latent_covariance[2], (0.0, 0.0, 0.0))
        self.assertEqual(result.stop_reasons[2], "zero_rhs")
        self.assertEqual(result.relative_residuals[2], 0.0)
        # Low rank on the same case: exact once the rank covers 3 directions.
        lr = inverse.low_rank_posterior(
            small_dense_a(),
            (0.0,) * 7,
            noise=linalg.DenseCovariance(
                tuple(tuple(float(x) for x in r) for r in gamma)
            ),
            prior_factor=tuple(tuple(float(x) for x in r) for r in p),
            rank=3,
            method="lanczos",
        )
        low = inverse.qoi_low_rank_covariance(
            lr, qoi=tuple(tuple(float(x) for x in r) for r in g)
        )
        self.assertLess(max_diff(low.latent_covariance, expected), 1e-10)

    def test_linearized_problem_through_a_jacobian_pair(self) -> None:
        """A Jacobian given as jvp/vjp callbacks gives the Gauss-Newton posterior."""
        a = small_dense_a()

        def jvp(v):
            return [sum(r * x for r, x in zip(row, v, strict=True)) for row in a]

        def vjp(u):
            return [sum(a[i][j] * u[i] for i in range(7)) for j in range(6)]

        operator = inverse.jvp_vjp_operator(jvp, vjp, (7, 6))
        g = tuple(tuple(float(x) for x in r) for r in G_SMALL)
        result = inverse.qoi_posterior_covariance(operator, qoi=g, **small_arguments())
        self.assertLess(max_diff(result.latent_covariance, small_exact()), 1e-8)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class RefusalTest(unittest.TestCase):
    """Bad input and failed solves raise instead of returning a value."""

    def call(self, **overrides):
        """Call the exact route on the small problem with overrides."""
        arguments = {
            "operator": small_dense_a(),
            "qoi": tuple(tuple(float(x) for x in r) for r in G_SMALL),
            **small_arguments(),
        }
        arguments.update(overrides)
        return inverse.qoi_posterior_covariance(arguments.pop("operator"), **arguments)

    def test_zero_quantities_are_refused(self) -> None:
        """Q = 0 as an empty matrix and as a zero-row operator."""
        with self.assertRaises(ValueError):
            self.call(qoi=())
        with self.assertRaises(ValueError):
            self.call(
                qoi=linalg.CallbackOperator((0, 6), lambda v: (), lambda u: (0.0,) * 6)
            )

    def test_dimension_mismatches_are_refused(self) -> None:
        """Qoi columns, noise dimension, prior rows and new-noise size."""
        with self.assertRaises(ValueError):
            self.call(qoi=((1.0, 0.0, 0.0),))
        with self.assertRaises(ValueError):
            self.call(noise=linalg.DiagonalCovariance([1.0] * 5))
        with self.assertRaises(ValueError):
            self.call(prior_factor=((1.0, 0.0),) * 5)
        with self.assertRaises(ValueError):
            self.call(new_noise=((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(TypeError):
            self.call(new_noise="noise")
        with self.assertRaises(ValueError):
            self.call(new_noise=((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    def test_tolerance_is_validated(self) -> None:
        """A non-positive, non-finite or non-numeric tolerance raises."""
        for bad in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(tolerance=bad), self.assertRaises(ValueError):
                self.call(tolerance=bad)
        with self.assertRaises(TypeError):
            self.call(tolerance="1e-8")

    def test_a_wrong_adjoint_makes_the_precision_indefinite(self) -> None:
        """Rmatvec = -A' gives I - K'K = -8 I for A = 3 I: curvature < 0."""
        wrong = linalg.CallbackOperator(
            (2, 2),
            lambda v: [3.0 * x for x in v],
            lambda u: [-3.0 * x for x in u],
        )
        with self.assertRaisesRegex(ValueError, "non-positive curvature"):
            inverse.qoi_posterior_covariance(
                wrong,
                noise=linalg.DiagonalCovariance([1.0, 1.0]),
                prior_factor=linalg.DiagonalCovariance([1.0, 1.0]),
                qoi=((1.0, 0.0),),
            )

    def test_a_scaled_transpose_gives_a_wrong_matrix_without_an_error(self) -> None:
        """Documents a limit: rmatvec = 2 A' keeps I + 2 K'K SPD, so nothing raises.

        The exact matrix is (I + A'A)^-1 = [[4, -1], [-1, 6]] / 23 (Fractions);
        the call returns (I + 2 A'A)^-1 instead. ``linalg.adjoint_test`` is the
        check that catches the faulty pair.
        """
        a = ((2.0, 1.0), (0.0, 1.0), (1.0, -1.0))

        def forward(v):
            """Return A v."""
            return [sum(r * x for r, x in zip(row, v, strict=True)) for row in a]

        def doubled_transpose(u):
            """Return 2 A' u (wrong by a factor 2)."""
            return [2.0 * sum(a[i][j] * u[i] for i in range(3)) for j in range(2)]

        wrong = linalg.CallbackOperator((3, 2), forward, doubled_transpose)
        result = inverse.qoi_posterior_covariance(
            wrong,
            noise=linalg.DiagonalCovariance([1.0] * 3),
            prior_factor=linalg.DiagonalCovariance([1.0, 1.0]),
            qoi=((1.0, 0.0), (0.0, 1.0)),
        )
        exact = [[Q(4, 23), Q(-1, 23)], [Q(-1, 23), Q(6, 23)]]
        self.assertGreater(
            abs(result.latent_covariance[0][0] - float(exact[0][0])), 0.05
        )
        # (I + 2 A'A)^-1 = [[7, -2], [-2, 11]] / 73 (A'A = [[5, 1], [1, 3]]).
        self.assertAlmostEqual(result.latent_covariance[0][0], 7 / 73, delta=1e-8)
        self.assertFalse(
            linalg.adjoint_test(wrong, (1.0, 2.0), (1.0, -1.0, 0.5)).passed
        )

    def test_an_exhausted_iteration_budget_is_refused(self) -> None:
        """One iteration cannot solve a 6-dimensional system; no matrix is returned."""
        with self.assertRaisesRegex(ValueError, "no convergence"):
            self.call(max_iterations=1, tolerance=1e-12)

    def test_a_failed_true_residual_check_is_refused(self) -> None:
        """A solver claiming convergence with a large true residual is refused."""
        real = qoi_covariance.conjugate_gradient

        def liar(*args, **kwargs):
            """Return a converged result whose recomputed residual is large."""
            result = real(*args, **kwargs)
            return dataclasses.replace(
                result, true_residual_norm=1.0 + 100.0 * result.true_residual_norm
            )

        with (
            mock.patch.object(qoi_covariance, "conjugate_gradient", liar),
            self.assertRaisesRegex(ValueError, "true relative residual"),
        ):
            self.call()

    def test_the_true_residual_is_recomputed_from_the_returned_solution(self) -> None:
        """The reported residual equals ||b - (I + K'K) w|| / ||b|| recomputed here."""
        captured = []
        real = qoi_covariance.conjugate_gradient

        def spy(operator, rhs, **kwargs):
            """Record the system and its result."""
            result = real(operator, rhs, **kwargs)
            captured.append((operator, rhs, result))
            return result

        with mock.patch.object(qoi_covariance, "conjugate_gradient", spy):
            result = self.call()
        for (operator, rhs, solved), reported in zip(
            captured, result.relative_residuals, strict=True
        ):
            applied = operator.matvec(solved.solution)
            true = math.sqrt(
                math.fsum((b - a) ** 2 for b, a in zip(rhs, applied, strict=True))
            )
            self.assertAlmostEqual(
                true / math.sqrt(math.fsum(b * b for b in rhs)), reported, delta=1e-15
            )


# ---------------------------------------------------------------------------
# Low rank: every rank, the bound and the monotone error
# ---------------------------------------------------------------------------


def exact_pairs_posterior(rank):
    """Return a LowRankGaussianPosterior holding the exact leading eigenpairs."""
    values, vectors = small_eigenpairs()
    p = linalg.require_operator(tuple(tuple(float(x) for x in r) for r in P_SMALL))
    return inverse.LowRankGaussianPosterior(
        mean=(0.0,) * 6,
        whitened_mean=(0.0,) * 6,
        eigenvalues=tuple(values[:rank]),
        eigenvectors=tuple(vectors[:rank]),
        rank=rank,
        method="lanczos",
        residual_norms=(0.0,) * rank,
        information_gain=0.0,
        effective_dimension=0.0,
        smallest_retained_eigenvalue=values[rank - 1],
        counts=linalg.OperatorCounts(0, 0),
        prior_mean=(0.0,) * 6,
        prior_factor=p,
    )


class LowRankRouteTest(unittest.TestCase):
    """The truncated matrix and its derived bound on the small case."""

    def setUp(self) -> None:
        """Load the exact reference and the QoI matrix."""
        self.expected = small_exact()
        self.g = tuple(tuple(float(x) for x in r) for r in G_SMALL)

    def sweep(self, make):
        """Return the list of low-rank results for ranks 1 to 6."""
        return [
            inverse.qoi_low_rank_covariance(make(k), qoi=self.g) for k in range(1, 7)
        ]

    def check_sweep(self, results, slack):
        """Assert upper bound, bound holds, monotone error, full rank exact."""
        previous = [math.inf] * 3
        for k, low in enumerate(results, start=1):
            self.assertEqual(low.rank, k)
            errors = [
                low.latent_covariance[i][i] - self.expected[i][i] for i in range(3)
            ]
            for i in range(3):
                with self.subTest(rank=k, quoi=i):
                    # Upper bound of the exact variance, and the derived bound.
                    self.assertGreaterEqual(errors[i], -slack)
                    self.assertLessEqual(errors[i], low.variance_error_bound[i] + slack)
                    # Monotone non-increasing in the rank.
                    self.assertLessEqual(errors[i], previous[i] + slack)
            previous = errors
            # Matrix form: bound - error is positive semidefinite.
            difference = [
                [
                    low.error_bound_matrix[i][j]
                    - (low.latent_covariance[i][j] - self.expected[i][j])
                    for j in range(3)
                ]
                for i in range(3)
            ]
            self.assertGreaterEqual(
                min(linalg.symmetric_eigen(tuple(map(tuple, difference)))[0]), -slack
            )
            error_matrix = tuple(
                tuple(
                    low.latent_covariance[i][j] - self.expected[i][j] for j in range(3)
                )
                for i in range(3)
            )
            self.assertGreaterEqual(
                min(linalg.symmetric_eigen(error_matrix)[0]), -slack
            )
        self.assertLess(max_diff(results[-1].latent_covariance, self.expected), slack)

    def test_exact_leading_eigenpairs_every_rank(self) -> None:
        """With eigenpairs from a dense eigendecomposition the bound is rigorous."""
        results = self.sweep(exact_pairs_posterior)
        # Entries are O(1-30); the slack is several ulps of the largest entry.
        self.check_sweep(results, 1e-11)
        # The omitted part is sum_{k>r} s_k (B'v_k)(B'v_k)'; recompute it.
        values, vectors = small_eigenpairs()
        p = fmat(P_SMALL)
        b = [
            [
                float(sum(p[row][col] * Q(self.g[i][row]) for row in range(6)))
                for col in range(6)
            ]
            for i in range(3)
        ]
        for k, low in enumerate(results, start=1):
            for i in range(3):
                for j in range(3):
                    omitted = math.fsum(
                        values[t]
                        / (1.0 + values[t])
                        * math.fsum(
                            x * y for x, y in zip(vectors[t], b[i], strict=True)
                        )
                        * math.fsum(
                            x * y for x, y in zip(vectors[t], b[j], strict=True)
                        )
                        for t in range(k, 6)
                    )
                    self.assertAlmostEqual(
                        low.latent_covariance[i][j] - self.expected[i][j],
                        omitted,
                        delta=1e-11,
                    )

    def test_computed_eigenpairs_every_rank(self) -> None:
        """Lanczos spanning the full space gives the same ranks."""

        def make(k):
            """Return the posterior of rank k from the library's eigensolver."""
            return inverse.low_rank_posterior(
                small_dense_a(),
                (0.0,) * 7,
                rank=k,
                method="lanczos",
                **small_arguments(),
            )

        results = self.sweep(make)
        for low in results:
            self.assertLess(low.max_residual_norm, 1e-9)
        self.check_sweep(results, 1e-9)

    def test_randomized_eigenpairs_reach_the_exact_matrix_at_full_rank(self) -> None:
        """The randomized eigensolver with full sampling reproduces the exact matrix."""
        post = inverse.low_rank_posterior(
            small_dense_a(),
            (0.0,) * 7,
            rank=6,
            oversampling=2,
            power_iterations=3,
            **small_arguments(),
        )
        low = inverse.qoi_low_rank_covariance(post, qoi=self.g)
        self.assertEqual(low.rank, 6)
        self.assertLess(max_diff(low.latent_covariance, self.expected), 1e-8)

    def test_matrix_free_lis_input(self) -> None:
        """A MatrixFreeLIS above a threshold gives a QoI covariance below the bound."""
        lis = inverse.matrix_free_lis(
            [small_dense_a()],
            noise=small_arguments()["noise"],
            prior_factor=small_arguments()["prior_factor"],
            threshold=1.0,
            method="lanczos",
        )
        self.assertTrue(lis.converged)
        self.assertGreaterEqual(lis.rank, 1)
        low = inverse.qoi_low_rank_covariance(lis, qoi=self.g)
        self.assertEqual(low.rank, lis.rank)
        for i in range(3):
            error = low.latent_covariance[i][i] - self.expected[i][i]
            self.assertGreaterEqual(error, -1e-9)
            self.assertLessEqual(error, low.variance_error_bound[i] + 1e-9)
        # The eigenvalues above the threshold, recomputed densely.
        values, _ = small_eigenpairs()
        self.assertEqual(lis.rank, sum(1 for v in values if v > 1.0))

    def test_predicted_measurement_covariance_and_reporting(self) -> None:
        """The predicted matrix adds R_new; rank and bound are reported."""
        r_new = ((1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0))
        low = inverse.qoi_low_rank_covariance(
            exact_pairs_posterior(3), qoi=self.g, new_noise=r_new
        )
        values, _ = small_eigenpairs()
        self.assertEqual(low.rank, 3)
        self.assertEqual(low.smallest_retained_eigenvalue, values[2])
        self.assertAlmostEqual(
            low.omitted_shrinkage_bound, values[2] / (1.0 + values[2]), delta=1e-15
        )
        assert low.predicted_measurement_covariance is not None
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    low.predicted_measurement_covariance[i][j]
                    - low.latent_covariance[i][j],
                    r_new[i][j],
                    delta=1e-12,
                )
        self.assertEqual(low.qoi_counts.transpose, 3)
        self.assertEqual(low.factor_counts.transpose, 3)

    def test_a_lis_of_several_jacobians_is_refused(self) -> None:
        """An averaged Hessian is not the Hessian of one posterior."""
        lis = inverse.matrix_free_lis(
            [small_dense_a(), small_dense_a()],
            noise=small_arguments()["noise"],
            prior_factor=small_arguments()["prior_factor"],
            threshold=1.0,
            method="lanczos",
        )
        self.assertEqual(lis.point_count, 2)
        with self.assertRaisesRegex(ValueError, "several Jacobians"):
            inverse.qoi_low_rank_covariance(lis, qoi=self.g)

    def test_refusals(self) -> None:
        """Wrong type, undecided LIS, rank zero, q = 0 and a dimension mismatch."""
        with self.assertRaises(TypeError):
            inverse.qoi_low_rank_covariance("posterior", qoi=self.g)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            inverse.qoi_low_rank_covariance(exact_pairs_posterior(2), qoi=())
        with self.assertRaises(ValueError):
            inverse.qoi_low_rank_covariance(exact_pairs_posterior(2), qoi=((1.0, 0.0),))
        lis = inverse.matrix_free_lis(
            [small_dense_a()],
            noise=small_arguments()["noise"],
            prior_factor=small_arguments()["prior_factor"],
            threshold=1.0,
            method="lanczos",
        )
        with self.assertRaisesRegex(ValueError, "not decided"):
            inverse.qoi_low_rank_covariance(
                dataclasses.replace(lis, converged=False), qoi=self.g
            )
        with self.assertRaisesRegex(ValueError, "no retained direction"):
            inverse.qoi_low_rank_covariance(
                dataclasses.replace(lis, rank=0), qoi=self.g
            )


class LeadingPairsAssumptionTest(unittest.TestCase):
    """The bound needs the LEADING eigenpairs; small residuals do not show it."""

    def test_lanczos_that_misses_a_repeated_eigenvalue_exceeds_the_bound(self) -> None:
        """Eigenvalues (5, 5, 0.9^k): Lanczos keeps one 5, the bound is exceeded.

        With identity noise and prior, A = diag(sqrt(d)) and K'K = diag(d); the
        exact posterior variance of x_i is 1/(1 + d_i), a closed form.
        """
        n = 60
        d = [5.0, 5.0] + [0.9**k for k in range(n - 2)]
        a = tuple(
            tuple(math.sqrt(d[i]) if i == j else 0.0 for j in range(n))
            for i in range(n)
        )
        unit = linalg.DiagonalCovariance([1.0] * n)
        g = tuple(tuple(float(i == j) for j in range(n)) for i in range(2))
        post = inverse.low_rank_posterior(
            a,
            (0.0,) * n,
            noise=unit,
            prior_factor=unit,
            rank=2,
            method="lanczos",
            oversampling=10,
        )
        low = inverse.qoi_low_rank_covariance(post, qoi=g)
        # The second retained eigenvalue is near 1, not 5: a copy of 5 was missed.
        self.assertLess(low.smallest_retained_eigenvalue, 1.5)
        # Yet the residuals are small, so they do not certify the bound.
        self.assertLess(low.max_residual_norm, 1e-2)
        exact = 1.0 / 6.0
        excess = low.latent_covariance[1][1] - exact
        self.assertGreater(excess, low.variance_error_bound[1] + 0.1)

    def test_the_documents_state_the_assumption(self) -> None:
        """The docstrings, the equation record and the ADR name the leading pairs."""
        from pathlib import Path

        for text in (
            qoi_covariance.__doc__,
            inverse.qoi_low_rank_covariance.__doc__,
            inverse.QoILowRankCovariance.__doc__,
        ):
            self.assertIn("leading", text or "")
        root = Path(__file__).resolve().parents[1]
        registry = (root / "docs" / "equation-registry.md").read_text(encoding="utf-8")
        start = registry.index("### EQ-INV-LG-011")
        self.assertIn("leading eigenpairs", registry[start : start + 2500])
        adr = next((root / "docs" / "adr").glob("ADR-0362-*.md"))
        text = adr.read_text(encoding="utf-8")
        self.assertIn("small residual does not", text)
        self.assertNotIn("holds only up to their residuals", text)


# ---------------------------------------------------------------------------
# A larger case without any n x n object
# ---------------------------------------------------------------------------


class DenseConversion(AssertionError):
    """Raised by the sentinel when an operator is applied to a unit vector."""


def guarded(shape, forward, transpose):
    """Return an operator that raises if a unit vector is applied (materialization)."""

    def refuse_unit(vector):
        """Raise when ``vector`` looks like a column of the identity."""
        if (
            len(vector) > 2
            and sum(1 for x in vector if x != 0.0) == 1
            and max(vector) == 1.0
        ):
            raise DenseConversion("unit vector applied: dense conversion")

    def apply_forward(v):
        """Apply the forward action."""
        refuse_unit(v)
        return forward(v)

    def apply_transpose(u):
        """Apply the transpose action."""
        refuse_unit(u)
        return transpose(u)

    return linalg.CallbackOperator(
        shape, apply_forward, apply_transpose, name="sentinel"
    )


def deconvolution_problem(n, m, width=4.0, noise_sd=0.02, *, guard=True):
    """Return ``(A, P, noise, sample_indices)``: blurred point readings, Brownian prior.

    ``A`` samples ``m`` points of a Gaussian blur of the length-``n`` signal;
    ``P`` is the scaled cumulative sum, so ``C0 = P P'`` has entries
    ``min(i, j)/n``. Both are written out here, not taken from the library.
    """
    kernel = [math.exp(-0.5 * (k / width) ** 2) for k in range(-9, 10)]
    total = sum(kernel)
    kernel = [k / total for k in kernel]
    step = n // m
    indices = [step // 2 + step * j for j in range(m)]

    def forward(x):
        """Return the blurred values at the sample points."""
        return [
            math.fsum(kernel[k] * x[i - k + 9] for k in range(19) if 0 <= i - k + 9 < n)
            for i in indices
        ]

    def transpose(y):
        """Return ``A'y``."""
        out = [0.0] * n
        for i, value in zip(indices, y, strict=True):
            for k in range(19):
                j = i - k + 9
                if 0 <= j < n:
                    out[j] += kernel[k] * value
        return out

    scale = 1.0 / math.sqrt(n)

    def cumulative(v):
        """Return the scaled running sum."""
        total_ = 0.0
        out = []
        for x in v:
            total_ += x
            out.append(scale * total_)
        return out

    def reverse_cumulative(v):
        """Return the transpose of the scaled running sum."""
        total_ = 0.0
        out = []
        for x in reversed(v):
            total_ += x
            out.append(scale * total_)
        return out[::-1]

    if guard:
        a = guarded((m, n), forward, transpose)
        p = guarded((n, n), cumulative, reverse_cumulative)
    else:
        a = linalg.CallbackOperator((m, n), forward, transpose)
        p = linalg.CallbackOperator((n, n), cumulative, reverse_cumulative)
    noise = linalg.DiagonalCovariance([noise_sd**2] * m)
    return a, p, noise, indices


def data_space_reference(a, p, noise_variance, g, n, m):
    """Return ``G (C0 - C0 A' S^-1 A C0) G'`` by the data-space formula in plain lists.

    ``S = A C0 A' + sigma^2 I`` is assembled with ``m`` applications and
    solved by Gauss-Jordan; ``C0`` is applied as ``P P'``.
    """

    def c0(v):
        """Return ``P P' v``."""
        return p.matvec(p.rmatvec(v))

    columns = []
    for j in range(m):
        e = [0.0] * m
        e[j] = 1.0
        columns.append(a.matvec(c0(a.rmatvec(e))))
    s = [
        [columns[j][i] + (noise_variance if i == j else 0.0) for j in range(m)]
        for i in range(m)
    ]
    ac0g = [a.matvec(c0(list(row))) for row in g]
    prior = [
        [math.fsum(x * y for x, y in zip(gi, c0(list(gj)), strict=True)) for gj in g]
        for gi in g
    ]
    # Solve S X = (A C0 g_j) for every j by Gaussian elimination with partial pivoting.
    q = len(g)
    solved = []
    for j in range(q):
        aug = [row[:] + [ac0g[j][i]] for i, row in enumerate(s)]
        for col in range(m):
            pivot = max(range(col, m), key=lambda r: abs(aug[r][col]))
            aug[col], aug[pivot] = aug[pivot], aug[col]
            for r in range(col + 1, m):
                f = aug[r][col] / aug[col][col]
                aug[r] = [x - f * y for x, y in zip(aug[r], aug[col], strict=True)]
        x = [0.0] * m
        for r in range(m - 1, -1, -1):
            x[r] = (aug[r][m] - sum(aug[r][c] * x[c] for c in range(r + 1, m))) / aug[
                r
            ][r]
        solved.append(x)
    return [
        [
            prior[i][j]
            - math.fsum(u * v for u, v in zip(ac0g[i], solved[j], strict=True))
            for j in range(q)
        ]
        for i in range(q)
    ]


class LargerCaseTest(unittest.TestCase):
    """n = 1000, q = 4: no dense conversion, solve counts, exact versus low rank."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the problem and run both routes once."""
        cls.n, cls.m = 1000, 40
        cls.a, cls.p, cls.noise, _ = deconvolution_problem(cls.n, cls.m)
        # Local averages over 51 grid points at three locations, and the mean.
        cls.g = [
            [1.0 / 51 if abs(j - i) <= 25 else 0.0 for j in range(cls.n)]
            for i in (100, 500, 900)
        ]
        cls.g.append([1.0 / cls.n] * cls.n)
        cls.exact = inverse.qoi_posterior_covariance(
            cls.a, noise=cls.noise, prior_factor=cls.p, qoi=cls.g, tolerance=1e-10
        )
        # The reference applies A' to the m unit vectors of the data space (m = 40),
        # which is legitimate, so it uses unguarded copies of the same operators.
        plain_a, plain_p, _, _ = deconvolution_problem(cls.n, cls.m, guard=False)
        cls.reference = data_space_reference(
            plain_a, plain_p, 0.02**2, cls.g, cls.n, cls.m
        )

    def test_no_dense_conversion_and_the_counts_are_reported(self) -> None:
        """The sentinels did not fire; four solves with their iterations."""
        result = self.exact
        self.assertEqual(result.solves, 4)
        self.assertEqual(len(result.iterations), 4)
        self.assertTrue(all(5 <= k < 400 for k in result.iterations))
        self.assertTrue(
            all(r <= 10 * result.tolerance for r in result.relative_residuals)
        )
        self.assertEqual(
            result.precision_applications, sum(k + 2 for k in result.iterations)
        )
        self.assertEqual(result.forward_counts.forward, result.precision_applications)
        # An operator application is a vector; far fewer than n of them were used.
        self.assertLess(result.forward_counts.forward, self.n // 2)
        self.assertEqual((result.dimension, result.factor_columns), (1000, 1000))

    def test_the_sentinel_does_fire_on_materialization(self) -> None:
        """Materializing the guarded operator raises: the guard is not vacuous."""
        with self.assertRaises(DenseConversion):
            linalg.materialize(self.p, max_entries=10**7)

    def test_exact_route_against_the_data_space_formula(self) -> None:
        """CG result against the plain-list data-space reference."""
        # Stopping rule: an error of 1e-10 ||b|| in w gives at most 1e-10 ||b||^2
        # (||b||^2 = prior variance < 0.5 here, smallest eigenvalue of I + K'K is 1).
        self.assertLess(max_diff(self.exact.latent_covariance, self.reference), 1e-9)
        for i in range(4):
            self.assertLess(
                self.exact.latent_covariance[i][i], self.exact.prior_covariance[i][i]
            )

    def test_low_rank_agrees_within_the_stated_bound(self) -> None:
        """Ranks 8, 16, 24: upper bound, bound holds, error shrinks with the rank."""
        previous = [math.inf] * 4
        for rank in (8, 16, 24):
            post = inverse.low_rank_posterior(
                self.a,
                (0.0,) * self.m,
                noise=self.noise,
                prior_factor=self.p,
                rank=rank,
                method="lanczos",
                oversampling=30,
            )
            low = inverse.qoi_low_rank_covariance(post, qoi=self.g)
            self.assertLess(low.max_residual_norm, 1e-9)
            for i in range(4):
                with self.subTest(rank=rank, quoi=i):
                    error = (
                        low.latent_covariance[i][i] - self.exact.latent_covariance[i][i]
                    )
                    # Exact route tolerance (~1e-10 relative), variances ~0.1.
                    self.assertGreaterEqual(error, -1e-8)
                    self.assertLessEqual(error, low.variance_error_bound[i] + 1e-8)
                    self.assertLess(error, previous[i])
                    previous[i] = error
            self.assertEqual(low.rank, rank)
            self.assertEqual(low.qoi_counts.transpose, 4)

    def test_full_rank_low_rank_equals_the_exact_matrix(self) -> None:
        """The data have 40 degrees of freedom: rank 40 reproduces the exact matrix."""
        post = inverse.low_rank_posterior(
            self.a,
            (0.0,) * self.m,
            noise=self.noise,
            prior_factor=self.p,
            rank=40,
            method="lanczos",
            oversampling=30,
        )
        low = inverse.qoi_low_rank_covariance(post, qoi=self.g)
        self.assertLess(
            max_diff(low.latent_covariance, self.exact.latent_covariance), 1e-8
        )
        # The omitted spectrum is exactly zero here, so the bound is valid but loose:
        # it is built from lambda_40, not from the true omitted eigenvalues.
        self.assertGreater(low.variance_error_bound[0], 1e-6)


if __name__ == "__main__":
    unittest.main()
