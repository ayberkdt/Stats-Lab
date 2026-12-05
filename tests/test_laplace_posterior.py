"""Tests of the Laplace posterior covariance, sampling and information gain (ADR-0444).

Every expected value comes from a route that does not use the code under test:
exact ``Fraction`` arithmetic written in this file, fixture MI-41 read from
``math_infra_oracles`` (which imports nothing from ``uncertis``), a spectrum
fixed by construction (a diagonal matrix rotated by a Householder reflector),
the Sherman-Morrison identity for the large run, and a one-dimensional
quadrature of a nonlinear posterior. The importance-sampling tests assert
bands whose width is stated in the test; they do not depend on the last bits
of ``exp`` or ``log``.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import math_infra_oracles as oracles
from linalg_helpers import no_dense_guard

from uncertis import inverse
from uncertis.inverse import (
    CallbackForward,
    GaussNewtonOperator,
    ImportanceCorrection,
    LowRankLaplacePosterior,
    NoiseModel,
    NonlinearBayesProblem,
    compute_map,
    goal_posterior_covariance,
    laplace_approximation,
    laplace_importance_correction,
    low_rank_laplace_posterior,
    low_rank_posterior,
    posterior_covariance_action,
)
from uncertis.inverse.benchmarks.inference_comparison import (
    build_problem,
    laplace_fit,
    model_spec,
    synthetic_expansion_data,
)
from uncertis.measurement.design import (
    BayesianDesignProblem,
    laplace_information_gain,
    linear_gaussian_information_gain,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    DenseOperator,
    DiagonalCovariance,
    DiagonalOperator,
    ScaledIdentityCovariance,
)
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

F = Fraction


def mi41_hessian(label: str = "linear") -> GaussNewtonOperator:
    """Return the Gauss-Newton operator of fixture MI-41 (G = I)."""
    return GaussNewtonOperator(
        DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
        noise=DiagonalCovariance([1.0, 1.0]),
        prior=DiagonalCovariance([4.0, 9.0]),
        forward_model=label,  # type: ignore[arg-type]
    )


def householder(vector: list[float]) -> list[list[float]]:
    """Return the reflector ``I - 2 w w' / w'w`` as a dense matrix."""
    n = len(vector)
    norm2 = sum(v * v for v in vector)
    return [
        [
            (1.0 if i == j else 0.0) - 2.0 * vector[i] * vector[j] / norm2
            for j in range(n)
        ]
        for i in range(n)
    ]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the matrix product."""
    return [
        [math.fsum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def exact_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse by Gauss-Jordan elimination in Fraction."""
    n = len(matrix)
    work = [
        [F(x) for x in row] + [F(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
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


def unit(size: int, index: int) -> tuple[float, ...]:
    """Return the ``index``-th unit vector."""
    return tuple(1.0 if i == index else 0.0 for i in range(size))


def covariance_matrix(action, size: int) -> list[list[float]]:
    """Return the matrix of a symmetric action from its unit-vector columns."""
    columns = [action(unit(size, j)) for j in range(size)]
    return [[columns[j][i] for j in range(size)] for i in range(size)]


class Mi41Tests(unittest.TestCase):
    """Fixture MI-41 (document 08): G = I, Gamma0 = diag(4, 9), Gamma_e = I."""

    def test_fixture_values_in_fraction(self) -> None:
        """The oracle itself: H = diag(5/4, 10/9), covariance diag(4/5, 9/10), 22/5."""
        fixture = oracles.mi_41()
        precision = [F(1, 4) + 1, F(1, 9) + 1]
        self.assertEqual(precision, [F(5, 4), F(10, 9)])
        covariance = [1 / p for p in precision]
        self.assertEqual(covariance, [F(4, 5), F(9, 10)])
        self.assertEqual(covariance[0] + 4 * covariance[1], F(22, 5))
        self.assertEqual(fixture["goal_variance"], F(22, 5))
        self.assertEqual(float(F(22, 5)), 4.4)

    def test_cg_action_gives_the_exact_covariance(self) -> None:
        """H^-1 e_j by conjugate gradients equals the exact diag(4/5, 9/10)."""
        hessian = mi41_hessian()
        for index, exact in enumerate((F(4, 5), F(9, 10))):
            result = posterior_covariance_action(hessian, unit(2, index))
            self.assertTrue(result.converged)
            self.assertEqual(result.status, "converged")
            self.assertAlmostEqual(result.solution[index], float(exact), places=12)
            self.assertAlmostEqual(result.solution[1 - index], 0.0, places=12)
            self.assertEqual(result.label, "exact_linear_gaussian")

    def test_goal_variance_through_the_action(self) -> None:
        """C' H^-1 c = 22/5 for c = (1, 2), also against goal_posterior_covariance."""
        hessian = mi41_hessian()
        goal = (1.0, 2.0)
        result = posterior_covariance_action(hessian, goal)
        variance = sum(a * b for a, b in zip(goal, result.solution, strict=True))
        self.assertAlmostEqual(variance, 4.4, places=10)
        existing = goal_posterior_covariance(mi41_hessian(), goal)
        self.assertAlmostEqual(variance, existing.variance, places=10)

    def test_low_rank_is_exact_at_the_data_dimension(self) -> None:
        """Rank 2 = data dimension: every method reproduces diag(4/5, 9/10)."""
        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        for method in ("dense", "randomized", "lanczos"):
            lp = low_rank_laplace_posterior(
                jacobian,
                noise=DiagonalCovariance([1.0, 1.0]),
                prior_factor=DiagonalCovariance([4.0, 9.0]),
                rank=2,
                method=method,  # type: ignore[arg-type]
                forward_model="linear",
            )
            self.assertTrue(lp.complete, method)
            self.assertEqual(lp.rank, 2)
            self.assertEqual(lp.label, "exact_linear_gaussian")
            if method == "dense":
                self.assertEqual(lp.truncation_coefficient, 0.0)
            else:
                self.assertTrue(math.isnan(lp.truncation_coefficient))
            for got, want in zip(lp.eigenvalues, (9.0, 4.0), strict=True):
                self.assertAlmostEqual(got, want, places=9, msg=method)
            matrix = covariance_matrix(lp.covariance_action, 2)
            for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
                want = float(oracles.mi_41()["posterior_covariance"][i][j])  # type: ignore[index]
                self.assertAlmostEqual(matrix[i][j], want, places=9, msg=method)

    def test_information_gain_is_half_log_fifty(self) -> None:
        """1/2 sum log(1 + lambda) = (ln 50)/2; exact only from the dense route."""
        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        want = float(oracles.mi_41()["information_gain_float"])  # type: ignore[arg-type]
        self.assertAlmostEqual(want, math.log(50.0) / 2.0, places=14)
        kinds = {}
        for method in ("dense", "randomized", "lanczos"):
            lp = low_rank_laplace_posterior(
                jacobian,
                noise=DiagonalCovariance([1.0, 1.0]),
                prior_factor=DiagonalCovariance([4.0, 9.0]),
                rank=2,
                method=method,  # type: ignore[arg-type]
            )
            gain = lp.information_gain()
            self.assertAlmostEqual(gain.value, want, places=9, msg=method)
            kinds[method] = gain.kind
        self.assertEqual(kinds["dense"], "exact")
        self.assertEqual(kinds["randomized"], "lower_bound")
        self.assertEqual(kinds["lanczos"], "lower_bound")

    def test_samples_have_the_posterior_covariance(self) -> None:
        """40000 draws: sample covariance within 5 standard errors of diag(0.8, 0.9).

        The standard error of a sample variance is ``sigma^2 sqrt(2/N)`` and
        that of the cross covariance ``sqrt(sigma_1^2 sigma_2^2 / N)``.
        """
        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        lp = low_rank_laplace_posterior(
            jacobian,
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_factor=DiagonalCovariance([4.0, 9.0]),
            rank=2,
            method="dense",
            mean=(0.5, -1.0),
        )
        count = 40000
        draws = lp.sample(count, seed=11)
        mean = [math.fsum(d[i] for d in draws) / count for i in range(2)]
        self.assertAlmostEqual(mean[0], 0.5, delta=5.0 * math.sqrt(0.8 / count))
        self.assertAlmostEqual(mean[1], -1.0, delta=5.0 * math.sqrt(0.9 / count))
        cov = [
            [
                math.fsum((d[i] - mean[i]) * (d[j] - mean[j]) for d in draws)
                / (count - 1)
                for j in range(2)
            ]
            for i in range(2)
        ]
        self.assertAlmostEqual(cov[0][0], 0.8, delta=5.0 * 0.8 * math.sqrt(2 / count))
        self.assertAlmostEqual(cov[1][1], 0.9, delta=5.0 * 0.9 * math.sqrt(2 / count))
        self.assertAlmostEqual(cov[0][1], 0.0, delta=5.0 * math.sqrt(0.8 * 0.9 / count))

    def test_agrees_with_the_existing_low_rank_posterior(self) -> None:
        """Same eigenvalues and information gain as inverse.low_rank_posterior."""
        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        existing = low_rank_posterior(
            jacobian,
            (0.0, 0.0),
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_factor=DiagonalCovariance([4.0, 9.0]).factor_operator(),
            rank=2,
            method="lanczos",
        )
        mine = low_rank_laplace_posterior(
            jacobian,
            noise=DiagonalCovariance([1.0, 1.0]),
            prior_factor=DiagonalCovariance([4.0, 9.0]),
            rank=2,
            method="dense",
        )
        for a, b in zip(existing.eigenvalues, mine.eigenvalues, strict=True):
            self.assertAlmostEqual(a, b, places=9)
        self.assertAlmostEqual(
            existing.information_gain, mine.information_gain().value, places=9
        )


class CovarianceActionTests(unittest.TestCase):
    """Conjugate gradients on the Gauss-Newton operator."""

    @staticmethod
    def dense_case() -> tuple[GaussNewtonOperator, list[list[Fraction]]]:
        """Return a 3-parameter operator and its exact Hessian in Fraction."""
        jac = [[F(1), F(2), F(0)], [F(0), F(1), F(-1)]]
        noise = [F(1, 2), F(2)]
        prior = [F(2), F(1), F(3)]
        hess = [
            [
                sum(jac[k][i] * jac[k][j] / noise[k] for k in range(2))
                + (1 / prior[i] if i == j else 0)
                for j in range(3)
            ]
            for i in range(3)
        ]
        operator = GaussNewtonOperator(
            DenseOperator([[float(x) for x in row] for row in jac]),
            noise=DiagonalCovariance([float(x) for x in noise]),
            prior=DiagonalCovariance([float(x) for x in prior]),
        )
        return operator, hess

    @staticmethod
    def exact_solve(
        matrix: list[list[Fraction]], rhs: list[Fraction]
    ) -> list[Fraction]:
        """Solve a small system by Gaussian elimination in Fraction."""
        n = len(matrix)
        work = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
        for col in range(n):
            pivot = next(r for r in range(col, n) if work[r][col] != 0)
            work[col], work[pivot] = work[pivot], work[col]
            work[col] = [x / work[col][col] for x in work[col]]
            for r in range(n):
                if r != col and work[r][col] != 0:
                    factor = work[r][col]
                    work[r] = [
                        x - factor * y for x, y in zip(work[r], work[col], strict=True)
                    ]
        return [row[n] for row in work]

    def test_solution_and_error_bound_against_fraction(self) -> None:
        """The CG solution matches the exact solve; the bound exceeds the true error."""
        operator, hess = self.dense_case()
        rhs = [F(1), F(-2), F(5, 3)]
        exact = self.exact_solve(hess, rhs)
        result = posterior_covariance_action(
            operator, [float(x) for x in rhs], tolerance=1e-8
        )
        self.assertEqual(result.status, "converged")
        error = math.sqrt(
            sum(
                (float(e) - s) ** 2 for e, s in zip(exact, result.solution, strict=True)
            )
        )
        self.assertLess(error, 1e-7)
        self.assertIsNotNone(result.error_bound)
        assert result.error_bound is not None
        self.assertGreaterEqual(result.error_bound, error)
        self.assertEqual(result.label, "gauss_newton_laplace_approximation")
        # lambda_min(H) >= min 1/prior = 1/3: the bound is residual * 3
        self.assertAlmostEqual(
            result.error_bound / result.residual_norm, 3.0, delta=1e-9
        )

    def test_residual_is_recomputed_from_the_iterate(self) -> None:
        """residual_norm equals ||v - H x|| computed here in Fraction."""
        operator, hess = self.dense_case()
        rhs = [F(1), F(-2), F(5, 3)]
        result = posterior_covariance_action(operator, [float(x) for x in rhs])
        x = [F(s) for s in result.solution]
        residual = [rhs[i] - sum(hess[i][j] * x[j] for j in range(3)) for i in range(3)]
        norm = math.sqrt(float(sum(r * r for r in residual)))
        self.assertAlmostEqual(result.residual_norm, norm, delta=1e-12)
        self.assertAlmostEqual(
            result.relative_residual,
            result.residual_norm / math.sqrt(float(sum(r * r for r in rhs))),
            places=14,
        )

    def test_unreachable_tolerance_is_never_success(self) -> None:
        """A tolerance below rounding or a cap of one iteration is not 'converged'."""
        operator, _ = self.dense_case()
        rhs = (1.0, -2.0, 1.5)
        tiny = posterior_covariance_action(operator, rhs, tolerance=1e-300)
        self.assertFalse(tiny.converged)
        self.assertNotEqual(tiny.status, "converged")
        capped = posterior_covariance_action(
            operator, rhs, max_iterations=1, preconditioner="none"
        )
        self.assertFalse(capped.converged)
        self.assertEqual(capped.status, "max_iterations")
        self.assertEqual(capped.iterations, 1)

    def test_prior_preconditioner_terminates_within_data_dimension_plus_one(
        self,
    ) -> None:
        """N = 40, m = 3: preconditioned CG needs at most m + 1 iterations."""
        n, m = 40, 3
        rows = [[math.sin(0.3 * (i + 1) * (j + 1)) for j in range(n)] for i in range(m)]
        prior = [1.0 + 0.5 * math.cos(j) ** 2 for j in range(n)]

        def build() -> GaussNewtonOperator:
            """Return a fresh operator (fresh counters)."""
            return GaussNewtonOperator(
                DenseOperator(rows),
                noise=DiagonalCovariance([1.0, 0.5, 2.0]),
                prior=DiagonalCovariance(prior),
            )

        rhs = tuple(math.cos(0.7 * j) for j in range(n))
        with_prior = posterior_covariance_action(build(), rhs, preconditioner="prior")
        plain = posterior_covariance_action(build(), rhs, preconditioner="none")
        self.assertTrue(with_prior.converged)
        self.assertTrue(with_prior.preconditioned)
        self.assertFalse(plain.preconditioned)
        self.assertLessEqual(with_prior.iterations, m + 1)
        self.assertTrue(plain.converged)
        self.assertGreater(plain.iterations, with_prior.iterations)
        for a, b in zip(with_prior.solution, plain.solution, strict=True):
            self.assertAlmostEqual(a, b, places=8)

    def test_counts_are_reported_per_call(self) -> None:
        """Hessian applications and Jacobian products of this call only."""
        operator = mi41_hessian()
        first = posterior_covariance_action(operator, (1.0, 2.0))
        second = posterior_covariance_action(operator, (1.0, 2.0))
        self.assertEqual(first.hessian_applications, second.hessian_applications)
        self.assertEqual(first.jacobian_counts, second.jacobian_counts)
        self.assertEqual(first.jacobian_counts.forward, first.hessian_applications)
        self.assertEqual(first.jacobian_counts.transpose, first.hessian_applications)
        self.assertEqual(operator.applications, 2 * first.hessian_applications)

    def test_success_needs_the_recomputed_residual(self) -> None:
        """If only the final residual product is corrupted, the run is not success.

        The conjugate gradient solver sees clean products and reports
        convergence; the recomputed residual is the extra last application.
        """

        class Corrupted(GaussNewtonOperator):
            """Adds a perturbation from application number ``limit`` on."""

            limit = 10**9

            def _forward(self, vector):  # type: ignore[no-untyped-def]
                out = super()._forward(vector)
                if self._applications >= self.limit:
                    return tuple(o + 1e-3 for o in out)
                return out

        def build(limit: int) -> Corrupted:
            """Return the MI-41 operator with the corruption limit set."""
            op = Corrupted(
                DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
                noise=DiagonalCovariance([1.0, 1.0]),
                prior=DiagonalCovariance([4.0, 9.0]),
            )
            op.limit = limit
            return op

        clean = posterior_covariance_action(build(10**9), (1.0, 2.0))
        self.assertTrue(clean.converged)
        bad = posterior_covariance_action(build(clean.hessian_applications), (1.0, 2.0))
        self.assertFalse(bad.converged)
        self.assertEqual(bad.status, "stagnation")
        self.assertEqual(bad.iterations, clean.iterations)
        self.assertGreater(bad.relative_residual, 1e-5)

    def test_zero_vector_and_refusals(self) -> None:
        """The zero vector is solved exactly; bad arguments are refused."""
        operator = mi41_hessian()
        zero = posterior_covariance_action(operator, (0.0, 0.0))
        self.assertEqual(zero.solution, (0.0, 0.0))
        self.assertTrue(zero.converged)
        self.assertEqual(zero.hessian_applications, 0)
        with self.assertRaises(ValueError):
            posterior_covariance_action(operator, (1.0,))
        with self.assertRaises(ValueError):
            posterior_covariance_action(operator, (1.0, 1.0), tolerance=0.0)
        with self.assertRaises(ValueError):
            posterior_covariance_action(operator, (1.0, 1.0), preconditioner="x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            posterior_covariance_action(DenseOperator([[1.0]]), (1.0,))  # type: ignore[arg-type]
        by_precision = GaussNewtonOperator(
            DenseOperator([[1.0]]),
            noise=DiagonalCovariance([1.0]),
            prior_precision=DiagonalOperator([2.0]),
        )
        with self.assertRaises(ValueError):
            posterior_covariance_action(by_precision, (1.0,), preconditioner="prior")
        auto = posterior_covariance_action(by_precision, (3.0,))
        self.assertFalse(auto.preconditioned)
        self.assertAlmostEqual(auto.solution[0], 1.0, places=12)  # 3 / (1 + 2)


class SymmetryProbeTests(unittest.TestCase):
    """The error bound assumes J' is the adjoint of J: a wrong adjoint is refused."""

    def test_wrong_adjoint_is_refused(self) -> None:
        """Rmatvec of a 2 x 2 Jacobian that is not the transpose raises ValueError."""
        wrong = CallbackOperator(
            (2, 2),
            lambda x: (x[0] + 2.0 * x[1], x[1]),
            lambda y: (y[0], y[1]),  # the transpose would be (y0, 2 y0 + y1)
            name="wrong adjoint",
        )
        hessian = GaussNewtonOperator(
            wrong,
            noise=DiagonalCovariance([1.0, 1.0]),
            prior=DiagonalCovariance([1.0, 1.0]),
        )
        with self.assertRaises(ValueError):
            posterior_covariance_action(hessian, (1.0, 1.0))


class LargeNoDenseTests(unittest.TestCase):
    """n = 10^4 under the no-dense guard, against Sherman-Morrison."""

    def test_rank_one_data_term_n_10000(self) -> None:
        """H = D + a a'/g; H^-1 v = D^-1 v - D^-1 a (a' D^-1 v) / (g + a' D^-1 a)."""
        n = 10000
        precision = [1.0 + (i % 7) for i in range(n)]
        prior = [1.0 / p for p in precision]
        gamma = 0.5
        ones = CallbackOperator(
            (1, n),
            lambda x: (math.fsum(x),),
            lambda y: (y[0],) * n,
            name="row of ones",
        )
        hessian = GaussNewtonOperator(
            ones, noise=DiagonalCovariance([gamma]), prior=DiagonalCovariance(prior)
        )
        rhs = tuple(math.sin(0.001 * i) for i in range(n))
        with no_dense_guard() as guard:
            result = posterior_covariance_action(hessian, rhs, tolerance=1e-10)
        self.assertEqual(guard.refused, [])
        self.assertTrue(result.converged)
        inv = [1.0 / p for p in precision]
        denominator = gamma + math.fsum(inv)
        s = math.fsum(i * v for i, v in zip(inv, rhs, strict=True))
        expected = [inv[i] * rhs[i] - inv[i] * s / denominator for i in range(n)]
        worst = max(abs(a - b) for a, b in zip(result.solution, expected, strict=True))
        self.assertLess(worst, 1e-8)
        self.assertLessEqual(result.iterations, 3)  # identity + rank one


class LowRankTests(unittest.TestCase):
    """Low-rank Laplace posterior on a spectrum fixed by construction."""

    EIGENVALUES = (9.0, 6.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1)

    def build(self, rank: int, method: str, **kw: object) -> LowRankLaplacePosterior:
        """Return the posterior of ``J = diag(s) Q`` with ``K'K = Q' diag(s^2) Q``."""
        size = len(self.EIGENVALUES)
        q = householder([1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, -0.5])
        s = [math.sqrt(v) for v in self.EIGENVALUES]
        j = [[s[i] * q[i][c] for c in range(size)] for i in range(size)]
        return low_rank_laplace_posterior(
            DenseOperator(j),
            noise=ScaledIdentityCovariance(size, 1.0),
            prior_factor=ScaledIdentityCovariance(size, 1.0),
            rank=rank,
            method=method,  # type: ignore[arg-type]
            **kw,  # type: ignore[arg-type]
        )

    def exact_covariance(self) -> list[list[float]]:
        """Return ``(I + K'K)^-1 = Q'diag(1/(1+s^2))Q`` from the construction."""
        size = len(self.EIGENVALUES)
        q = householder([1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, -0.5])
        inv = [1.0 / (1.0 + v) for v in self.EIGENVALUES]
        return [
            [
                math.fsum(q[k][i] * inv[k] * q[k][j] for k in range(size))
                for j in range(size)
            ]
            for i in range(size)
        ]

    def test_all_methods_recover_the_spectrum(self) -> None:
        """The leading five eigenvalues equal the constructed ones."""
        for method in ("dense", "randomized", "lanczos"):
            lp = self.build(5, method)
            self.assertEqual(lp.rank, 5, method)
            self.assertFalse(lp.complete)
            for got, want in zip(lp.eigenvalues, self.EIGENVALUES[:5], strict=True):
                self.assertAlmostEqual(got, want, places=7, msg=method)
            self.assertLess(max(lp.residual_norms), 1e-6, method)

    def test_full_rank_covariance_is_exact(self) -> None:
        """Rank 8 = min(m, r): the covariance equals the constructed inverse."""
        lp = self.build(8, "dense")
        self.assertTrue(lp.complete)
        got = covariance_matrix(lp.covariance_action, 8)
        want = self.exact_covariance()
        for i in range(8):
            for j in range(8):
                self.assertAlmostEqual(got[i][j], want[i][j], places=11)

    def test_truncation_error_is_positive_and_below_the_coefficient(self) -> None:
        """0 <= Gamma_approx - Gamma <= (lambda_k/(1+lambda_k)) P P' (here P = I)."""
        lp = self.build(3, "dense")
        approx = covariance_matrix(lp.covariance_action, 8)
        exact = self.exact_covariance()
        gap = [[approx[i][j] - exact[i][j] for j in range(8)] for i in range(8)]
        # eigenvalues of the gap: d_i = lambda_i/(1+lambda_i) for i >= 4th (constructed)
        trace = sum(gap[i][i] for i in range(8))
        want_trace = sum(v / (1.0 + v) for v in self.EIGENVALUES[3:])
        self.assertAlmostEqual(trace, want_trace, places=10)
        coefficient = lp.truncation_coefficient
        self.assertAlmostEqual(coefficient, 4.0 / 5.0, places=10)
        # PSD of the gap and of coefficient * I - gap, by x' M x for the unit vectors
        # and for random-looking directions
        for direction in (
            [1.0, -1.0, 0.5, 2.0, 0.0, 1.0, -2.0, 0.3],
            [0.2, 0.4, -0.6, 0.8, -1.0, 1.2, -1.4, 1.6],
            [1.0] * 8,
        ):
            norm2 = sum(x * x for x in direction)
            quad = sum(
                direction[i] * gap[i][j] * direction[j]
                for i in range(8)
                for j in range(8)
            )
            self.assertGreaterEqual(quad, -1e-12)
            self.assertLessEqual(quad, coefficient * norm2 + 1e-12)

    def test_information_gain_status_and_ordering(self) -> None:
        """Dense full rank is exact; every truncated value is a lower bound."""
        total = 0.5 * math.fsum(math.log1p(v) for v in self.EIGENVALUES)
        full = self.build(8, "dense").information_gain()
        self.assertEqual(full.kind, "exact")
        self.assertAlmostEqual(full.value, total, places=11)
        for method in ("dense", "randomized", "lanczos"):
            gain = self.build(4, method).information_gain()
            self.assertEqual(gain.kind, "lower_bound", method)
            self.assertLessEqual(gain.value, total + 1e-9, method)
            self.assertAlmostEqual(
                gain.value,
                0.5 * math.fsum(math.log1p(v) for v in self.EIGENVALUES[:4]),
                places=6,
            )
        # without oversampling or power passes the iterative values are Ritz
        # (or sketch) values: below the exact leading ones, still lower bounds
        for method in ("randomized", "lanczos"):
            rough = self.build(
                3, method, oversampling=0, power_iterations=0
            ).information_gain()
            self.assertEqual(rough.kind, "lower_bound", method)
            self.assertLessEqual(
                rough.value,
                0.5 * math.fsum(math.log1p(v) for v in self.EIGENVALUES[:3]) + 1e-9,
                method,
            )
        # fewer pairs, smaller bound
        values = [self.build(k, "dense").information_gain().value for k in (1, 2, 4, 8)]
        self.assertEqual(values, sorted(values))

    def test_ritz_values_never_exceed_the_true_ones(self) -> None:
        """Randomized and Lanczos values lie below the constructed eigenvalues."""
        for method in ("randomized", "lanczos"):
            for steps in (1, 2, 3):
                lp = self.build(steps, method, oversampling=0, power_iterations=0)
                for got, want in zip(lp.eigenvalues, self.EIGENVALUES, strict=False):
                    self.assertLessEqual(got, want + 1e-9, (method, steps))

    def test_square_root_reproduces_the_covariance(self) -> None:
        """R R' = P (I - V D V') P' for R = P S^1/2, column by column."""
        lp = self.build(5, "dense")
        size = 8
        root_columns = [lp.square_root_action(unit(size, j)) for j in range(size)]
        product = [
            [
                math.fsum(root_columns[k][i] * root_columns[k][j] for k in range(size))
                for j in range(size)
            ]
            for i in range(size)
        ]
        action = covariance_matrix(lp.covariance_action, size)
        for i in range(size):
            for j in range(size):
                self.assertAlmostEqual(product[i][j], action[i][j], places=11)

    def test_precision_action_inverts_the_whitened_covariance(self) -> None:
        """(I + V Lambda V') (I - V D V') z = z."""
        lp = self.build(5, "dense")
        z = (1.0, -2.0, 0.5, 0.0, 3.0, -1.0, 0.25, 2.0)
        shrunk = list(z)  # S z = z - sum_i lambda_i/(1 + lambda_i) (v_i . z) v_i
        for lam, vec in zip(lp.eigenvalues, lp.eigenvectors, strict=True):
            c = lam / (1.0 + lam) * sum(a * b for a, b in zip(vec, z, strict=True))
            shrunk = [a - c * b for a, b in zip(shrunk, vec, strict=True)]
        back = lp.whitened_precision_action(shrunk)
        for a, b in zip(back, z, strict=True):
            self.assertAlmostEqual(a, b, places=11)

    def test_full_rank_low_rank_matches_the_cg_route_with_identity_prior(self) -> None:
        """Full-rank low-rank covariance action equals H^-1 v by conjugate gradients."""
        size = 8
        q = householder([1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 0.25, -0.5])
        s = [math.sqrt(v) for v in self.EIGENVALUES]
        j = [[s[i] * q[i][c] for c in range(size)] for i in range(size)]
        hessian = GaussNewtonOperator(
            DenseOperator(j),
            noise=ScaledIdentityCovariance(size, 1.0),
            prior=ScaledIdentityCovariance(size, 1.0),
        )
        lp = self.build(8, "randomized")
        rhs = (1.0, 0.5, -1.0, 2.0, 0.0, -0.25, 1.5, -2.0)
        cg = posterior_covariance_action(hessian, rhs)
        for a, b in zip(lp.covariance_action(rhs), cg.solution, strict=True):
            self.assertAlmostEqual(a, b, places=7)

    def test_lanczos_misses_repeated_eigenvalues_and_says_so(self) -> None:
        """K'K = 2 I (r = 3): Lanczos finds one pair and is not 'complete'."""
        jacobian = DenseOperator(
            [
                [math.sqrt(2.0), 0.0, 0.0],
                [0.0, math.sqrt(2.0), 0.0],
                [0.0, 0.0, math.sqrt(2.0)],
            ]
        )
        common = {
            "noise": ScaledIdentityCovariance(3, 1.0),
            "prior_factor": ScaledIdentityCovariance(3, 1.0),
            "rank": 3,
        }
        lanczos = low_rank_laplace_posterior(jacobian, method="lanczos", **common)  # type: ignore[arg-type]
        self.assertLess(lanczos.rank, 3)
        self.assertTrue(lanczos.fewer_pairs_than_requested)
        self.assertFalse(lanczos.complete)
        self.assertTrue(math.isnan(lanczos.truncation_coefficient))
        for method in ("dense", "randomized"):
            other = low_rank_laplace_posterior(jacobian, method=method, **common)  # type: ignore[arg-type]
            self.assertTrue(other.complete, method)
            for value in other.eigenvalues:
                self.assertAlmostEqual(value, 2.0, places=9)

    def test_repeated_eigenvalue_can_keep_the_rank_and_still_be_wrong(self) -> None:
        """K'K = diag(5, 5, 1), rank 2: Lanczos returns (5, 1), not the leading pair.

        The returned pairs are exact eigenpairs, the rank is as requested, and
        the covariance error in the missed direction (0.788 on the diagonal,
        the case of ADR-0362) exceeds the coefficient d_2 = 0.5 that the pairs
        would suggest; hence the coefficient is nan off the dense route. The
        randomized and dense routes return (5, 5).
        """
        jacobian = DenseOperator(
            [[math.sqrt(5.0), 0.0, 0.0], [0.0, math.sqrt(5.0), 0.0], [0.0, 0.0, 1.0]]
        )
        common = {
            "noise": ScaledIdentityCovariance(3, 1.0),
            "prior_factor": ScaledIdentityCovariance(3, 1.0),
            "rank": 2,
        }
        lanczos = low_rank_laplace_posterior(jacobian, method="lanczos", **common)  # type: ignore[arg-type]
        self.assertEqual(lanczos.rank, 2)
        self.assertFalse(lanczos.fewer_pairs_than_requested)
        self.assertFalse(lanczos.complete)
        self.assertTrue(math.isnan(lanczos.truncation_coefficient))
        self.assertAlmostEqual(lanczos.eigenvalues[0], 5.0, places=8)
        self.assertAlmostEqual(lanczos.eigenvalues[1], 1.0, places=8)
        self.assertLess(max(lanczos.residual_norms), 1e-8)
        # exact covariance diag(1/6, 1/6, 1/2); the excess sits in a 5-direction
        got = covariance_matrix(lanczos.covariance_action, 3)
        excess = max(got[i][i] - (1.0 / 6.0 if i < 2 else 0.5) for i in range(3))
        self.assertGreater(excess, 0.7)
        self.assertGreater(excess, 0.5)  # above d_2 = 1/2
        # the information gain is still a lower bound, flagged as one
        exact = 0.5 * (2.0 * math.log(6.0) + math.log(2.0))
        gain = lanczos.information_gain()
        self.assertEqual(gain.kind, "lower_bound")
        self.assertLess(gain.value, exact)
        for method in ("dense", "randomized"):
            good = low_rank_laplace_posterior(jacobian, method=method, **common)  # type: ignore[arg-type]
            self.assertAlmostEqual(good.eigenvalues[0], 5.0, places=8)
            self.assertAlmostEqual(good.eigenvalues[1], 5.0, places=8)
        dense = low_rank_laplace_posterior(jacobian, method="dense", **common)  # type: ignore[arg-type]
        self.assertAlmostEqual(dense.truncation_coefficient, 5.0 / 6.0, places=9)

    def test_non_diagonal_and_non_square_prior_factors(self) -> None:
        """Lower-triangular 4 x 4 and 4 x 2 prior factors against exact Fractions.

        With Gamma0 = P P' (case A, invertible) the posterior covariance is
        H^-1, H = Gamma0^-1 + J' Gamma^-1 J; with a 4 x 2 factor (case B) it is
        P (I + P'J'Gamma^-1 J P)^-1 P'. A swap of P and P' would change both.
        """
        jac = [[1, 2, 0, -1], [0, 1, 3, 1], [2, 0, 1, 1]]
        noise_sd = [F(1, 2), F(1), F(3, 2)]
        lower = [
            [1, 0, 0, 0],
            [F(1, 2), 1, 0, 0],
            [0, F(1, 3), 2, 0],
            [1, 0, F(-1, 2), 1],
        ]
        tall = [[1, 0], [F(1, 2), 1], [0, 2], [-1, F(1, 3)]]

        def transpose(a: list[list[Fraction]]) -> list[list[Fraction]]:
            """Return the transpose."""
            return [list(r) for r in zip(*a, strict=True)]

        def product(a, b):  # type: ignore[no-untyped-def]
            """Return the exact matrix product."""
            return [
                [
                    sum(F(a[i][k]) * F(b[k][j]) for k in range(len(b)))
                    for j in range(len(b[0]))
                ]
                for i in range(len(a))
            ]

        winv = [
            [F(1) / noise_sd[i] ** 2 if i == j else F(0) for j in range(3)]
            for i in range(3)
        ]
        jtwj = product(transpose(jac), product(winv, jac))
        gamma0 = product(lower, transpose(lower))
        precision = [
            [jtwj[i][j] + exact_inverse(gamma0)[i][j] for j in range(4)]
            for i in range(4)
        ]
        want_a = exact_inverse(precision)
        k_t = product(transpose(tall), product(jtwj, tall))
        small = [[k_t[i][j] + (1 if i == j else 0) for j in range(2)] for i in range(2)]
        want_b = product(tall, product(exact_inverse(small), transpose(tall)))
        jacobian = DenseOperator([[float(x) for x in row] for row in jac])
        noise = DiagonalCovariance([float(x * x) for x in noise_sd])
        for factor, want, rank in ((lower, want_a, 3), (tall, want_b, 2)):
            op = DenseOperator([[float(x) for x in row] for row in factor])
            for method in ("dense", "randomized", "lanczos"):
                lp = low_rank_laplace_posterior(
                    jacobian,
                    noise=noise,
                    prior_factor=op,
                    rank=rank,
                    method=method,  # type: ignore[arg-type]
                )
                self.assertTrue(lp.complete or method == "lanczos", method)
                got = covariance_matrix(lp.covariance_action, 4)
                for i in range(4):
                    for j in range(4):
                        self.assertAlmostEqual(
                            got[i][j], float(want[i][j]), places=9, msg=(method, rank)
                        )
                root = [
                    lp.square_root_action(unit(op.shape[1], j))
                    for j in range(op.shape[1])
                ]
                for i in range(4):
                    for j in range(4):
                        rr = math.fsum(
                            root[k][i] * root[k][j] for k in range(len(root))
                        )
                        self.assertAlmostEqual(rr, float(want[i][j]), places=9)

    def test_foreign_noise_is_refused_on_every_route(self) -> None:
        """A noise object with whiten methods that is not a library covariance."""

        class Foreign:
            """Duck-typed noise that the library covariance check refuses."""

            dimension = 2

            def whiten(self, v):  # type: ignore[no-untyped-def]
                return v

            def whiten_transpose(self, v):  # type: ignore[no-untyped-def]
                return v

        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        for method in ("dense", "randomized", "lanczos"):
            with self.assertRaises(TypeError, msg=method):
                low_rank_laplace_posterior(
                    jacobian,
                    noise=Foreign(),
                    prior_factor=DiagonalCovariance([1.0, 1.0]),
                    rank=1,
                    method=method,  # type: ignore[arg-type]
                )

    def test_refusals(self) -> None:
        """Invalid arguments are rejected, not repaired."""
        jacobian = DenseOperator([[1.0, 0.0], [0.0, 1.0]])
        common = {
            "noise": DiagonalCovariance([1.0, 1.0]),
            "prior_factor": DiagonalCovariance([1.0, 1.0]),
        }
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(jacobian, rank=3, **common)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(jacobian, rank=0, **common)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(jacobian, rank=1, method="x", **common)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            low_rank_laplace_posterior(jacobian, rank=1.5, **common)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(
                jacobian,
                rank=1,
                noise=DiagonalCovariance([1.0]),
                prior_factor=DiagonalCovariance([1.0, 1.0]),
            )
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(
                jacobian,
                rank=1,
                noise=DiagonalCovariance([1.0, 1.0]),
                prior_factor=DiagonalCovariance([1.0, 1.0, 1.0]),
            )
        lp = low_rank_laplace_posterior(jacobian, rank=1, method="dense", **common)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lp.covariance_action((1.0,))
        with self.assertRaises(ValueError):
            lp.square_root_action((1.0,))
        with self.assertRaises(ValueError):
            lp.sample(0)
        with self.assertRaises(ValueError):
            low_rank_laplace_posterior(
                jacobian,
                rank=1,
                mean=(1.0,),
                method="dense",
                **common,  # type: ignore[arg-type]
            )


class InformationGainComparisonTests(unittest.TestCase):
    """Against design.linear_gaussian_information_gain and laplace_information_gain."""

    JACOBIAN = ((1.0, -1.0), (1.0, 0.5), (1.0, 1.0))
    PRIOR_VARIANCES = (1.0, 4.0)

    def test_matches_the_design_closed_form(self) -> None:
        """1/2 log det(I + Sigma J'J / sd^2) for the straight-line design."""
        for sd in (0.3, 1.5):
            want = linear_gaussian_information_gain(
                self.JACOBIAN,
                [[1.0, 0.0], [0.0, 4.0]],
                noise_variances=[sd * sd] * 3,
            )
            lp = low_rank_laplace_posterior(
                DenseOperator(self.JACOBIAN),
                noise=ScaledIdentityCovariance(3, sd * sd),
                prior_factor=DiagonalCovariance(self.PRIOR_VARIANCES),
                rank=2,
                method="dense",
            )
            gain = lp.information_gain()
            self.assertEqual(gain.kind, "exact")
            self.assertAlmostEqual(gain.value, want, places=10)

    def test_matches_the_prior_averaged_laplace_gain_for_a_linear_model(self) -> None:
        """For a linear model laplace_information_gain is exact and equals ours."""
        sd = 1.5
        prior = JointInput.independent(
            RandomInput("a", Normal(0.0, 1.0)), RandomInput("b", Normal(0.0, 2.0))
        )
        model = ProbabilisticModel(
            prior,
            lambda p: {"y": p["a"] + p["b"] * p["x"]},
            (QuantityOfInterest("y", "y"),),
        )
        problem = BayesianDesignProblem(
            model, (NoiseModel("y", standard_deviation=sd),)
        )
        design = ({"x": -1.0}, {"x": 0.5}, {"x": 1.0})
        theirs = laplace_information_gain(problem, design, samples=4, seed=1)
        lp = low_rank_laplace_posterior(
            DenseOperator(self.JACOBIAN),
            noise=ScaledIdentityCovariance(3, sd * sd),
            prior_factor=DiagonalCovariance(self.PRIOR_VARIANCES),
            rank=2,
            method="dense",
        )
        self.assertAlmostEqual(lp.information_gain().value, theirs.value, delta=1e-8)


class LaplaceFitComparisonTests(unittest.TestCase):
    """Covariance of inverse.benchmark_inference.laplace_fit from the same Jacobian."""

    def test_cpl_expansion_problem(self) -> None:
        """Covariance and log det H at the fitted MAP agree with laplace_fit."""
        data = synthetic_expansion_data("cpl", count=10)
        problem = build_problem(model_spec("cpl"), data)
        fit = laplace_fit(problem)
        self.assertTrue(fit.converged)
        forward = problem.forward
        assert forward is not None
        theta = tuple(fit.theta_map)
        m, n = forward.output_dimension, forward.input_dimension
        jacobian = CallbackOperator(
            (m, n),
            lambda v: tuple(forward.jvp(theta, v)),
            lambda w: tuple(forward.vjp(theta, w)),
            name="expansion Jacobian",
        )
        prior = DiagonalCovariance([s * s for s in problem.spec.prior_sd])
        lp = low_rank_laplace_posterior(
            jacobian, noise=problem.noise, prior_factor=prior, rank=n, method="dense"
        )
        covariance = covariance_matrix(lp.covariance_action, n)
        for i in range(n):
            for j in range(n):
                self.assertAlmostEqual(
                    covariance[i][j], fit.covariance[i][j], delta=1e-8
                )
        self.assertAlmostEqual(
            2.0 * lp.information_gain().value, fit.log_det_hessian, delta=1e-9
        )


class LaplaceApproximationComparisonTests(unittest.TestCase):
    """Against inverse.laplace_approximation on a 2-D nonlinear problem."""

    def test_same_eigenpairs_covariance_and_evidence(self) -> None:
        """Non-diagonal prior factor; evidence differs by a stated constant.

        ``laplace_approximation`` normalizes: ``log p(y) = c - (r/2) log 2 pi +
        log Z`` with ``c = log_likelihood_constant`` and ``Z`` our
        ``exp(log_evidence_laplace)``.
        """

        def value(x: tuple[float, ...]) -> tuple[float, float]:
            """Return the forward map."""
            return (x[0] + 0.5 * x[1] ** 2, x[1] + 0.3 * x[0] * x[1])

        def jac(x: tuple[float, ...]) -> list[list[float]]:
            """Return its Jacobian."""
            return [[1.0, x[1]], [0.3 * x[1], 1.0 + 0.3 * x[0]]]

        factor = DenseOperator([[1.0, 0.0], [0.5, 1.0]])
        noise = DiagonalCovariance([0.25, 0.25])
        problem = NonlinearBayesProblem(
            CallbackForward(2, 2, value, jacobian=jac),
            (0.5, 0.4),
            noise=noise,
            prior_factor=factor,
        )
        mode = compute_map(problem)
        self.assertTrue(mode.converged)
        existing = laplace_approximation(problem, threshold=1e-8, map_estimate=mode)
        mine = low_rank_laplace_posterior(
            problem.jacobian_operator(mode.whitened),
            noise=noise,
            prior_factor=factor,
            rank=2,
            method="dense",
        )
        self.assertEqual(existing.rank, 2)
        for a, b in zip(existing.eigenvalues, mine.eigenvalues, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-7 * max(1.0, a))
        for vector in ((1.0, 2.0), (-0.5, 1.5)):
            for a, b in zip(
                existing.covariance_action(vector),
                mine.covariance_action(vector),
                strict=True,
            ):
                self.assertAlmostEqual(a, b, places=8)
        probe = (0.3, -1.2)
        for a, b in zip(
            existing.whitened_precision_action(probe),
            mine.whitened_precision_action(probe),
            strict=True,
        ):
            self.assertAlmostEqual(a, b, places=8)
        result = laplace_importance_correction(
            lambda m: value(m),
            (0.5, 0.4),
            noise=noise,
            prior_mean=(0.0, 0.0),
            laplace=mine,
            whitened_mode=mode.whitened,
            functionals=[lambda m: m[0]],
            samples=400,
            seed=3,
        )
        expected = (
            problem.log_likelihood_constant
            - math.log(2.0 * math.pi)
            + result.log_evidence_laplace
        )
        self.assertAlmostEqual(existing.log_evidence, expected, places=7)


class ImportanceCorrectionTests(unittest.TestCase):
    """Self-normalized importance sampling around the Laplace Gaussian."""

    @staticmethod
    def quadrature(y: float) -> tuple[float, float, float]:
        """Return ``(Z_m, E[m^2], E[m])`` of ``exp(-(m^2-y)^2/2 - m^2/8)`` on a grid."""
        n = 40001
        lo, hi = -9.0, 9.0
        step = (hi - lo) / (n - 1)
        grid = [lo + i * step for i in range(n)]
        weights = [math.exp(-((y - m * m) ** 2) / 2.0 - m * m / 8.0) for m in grid]
        total = math.fsum(weights)
        second = (
            math.fsum(w * m * m for w, m in zip(weights, grid, strict=True)) / total
        )
        first = math.fsum(w * m for w, m in zip(weights, grid, strict=True)) / total
        return total * step, second, first

    @staticmethod
    def laplace_at(y: float) -> tuple[LowRankLaplacePosterior, float]:
        """Return the Laplace posterior of G(m) = m^2, prior N(0, 4), unit noise."""
        mode = math.sqrt(y - 1.0 / 8.0)  # 2 m (m^2 - y) + m / 4 = 0
        lp = low_rank_laplace_posterior(
            DenseOperator([[2.0 * mode]]),
            noise=DiagonalCovariance([1.0]),
            prior_factor=DiagonalCovariance([4.0]),
            rank=1,
            method="dense",
        )
        return lp, mode

    def test_quadratic_forward_map_against_quadrature(self) -> None:
        """G(m) = m^2, y = 0.3: E[m^2] within 5 SE of quadrature; Laplace is far off.

        Band: five delta-method standard errors plus 0.005 for the quadrature
        grid. The Laplace value is the Gauss-Newton Gaussian expectation
        ``m*^2 + 1/H`` and must differ from the quadrature by more than 0.4.
        """
        y = 0.3
        evidence, second, first = self.quadrature(y)
        lp, mode = self.laplace_at(y)
        result = laplace_importance_correction(
            lambda m: (m[0] ** 2,),
            (y,),
            noise=DiagonalCovariance([1.0]),
            prior_mean=(0.0,),
            laplace=lp,
            whitened_mode=(mode / 2.0,),
            functionals=[lambda m: m[0] ** 2, lambda m: m[0]],
            samples=20000,
            seed=1,
        )
        self.assertIsInstance(result, ImportanceCorrection)
        self.assertEqual(result.label, "importance_sampling_estimate")
        self.assertEqual(result.failed, 0)
        self.assertLess(
            abs(result.estimates[0] - second),
            5.0 * result.standard_errors[0] + 0.005,
        )
        self.assertLess(
            abs(result.estimates[1] - first), 5.0 * result.standard_errors[1] + 0.005
        )
        hessian = 4.0 * mode**2 + 0.25
        laplace_value = mode**2 + 1.0 / hessian
        self.assertGreater(abs(laplace_value - second), 0.4)
        self.assertAlmostEqual(result.laplace_estimates[0], laplace_value, delta=0.1)
        self.assertGreater(abs(result.laplace_estimates[0] - second), 0.4)
        # the evidence of exp(-Phi(z)) is that of the m-coordinates divided by
        # the prior scale 2 (m = 2 z)
        # Monte Carlo standard error of log mean(w): the relative standard
        # error of mean(w) is sqrt((N/ESS - 1)/N); band = 5 of them plus 0.003
        # for the quadrature grid
        relative = math.sqrt((1.0 / result.ess_fraction - 1.0) / result.samples)
        self.assertLess(relative, 0.01)
        self.assertAlmostEqual(
            result.log_evidence,
            math.log(evidence / 2.0),
            delta=5.0 * relative + 0.003,
        )
        self.assertGreater(abs(result.log_evidence_laplace - result.log_evidence), 0.05)
        self.assertGreater(result.ess_fraction, 0.3)
        self.assertIsNone(result.warning)
        self.assertEqual(result.evaluations, 20001)

    def test_linear_model_has_constant_weights(self) -> None:
        """For a linear G the proposal is the posterior: ESS = N, estimate exact."""
        # G(m) = 2 m, y = 3/2, prior N(1/2, 4), noise variance 1 (Fraction):
        # H = 4 + 1/4 and H mean = J' y + prior_mean / 4
        h = F(4) + F(1, 4)
        mean = (2 * F(3, 2) + F(1, 2) / 4) / h
        jac = DenseOperator([[2.0]])
        lp = low_rank_laplace_posterior(
            jac,
            noise=DiagonalCovariance([1.0]),
            prior_factor=DiagonalCovariance([4.0]),
            rank=1,
            method="dense",
            forward_model="linear",
        )
        z_mode = (float(mean) - 0.5) / 2.0
        result = laplace_importance_correction(
            lambda m: (2.0 * m[0],),
            (1.5,),
            noise=DiagonalCovariance([1.0]),
            prior_mean=(0.5,),
            laplace=lp,
            whitened_mode=(z_mode,),
            functionals=[lambda m: m[0]],
            samples=200,
            seed=5,
        )
        self.assertAlmostEqual(result.effective_sample_size, 200.0, places=6)
        # constant weights: the estimate is the plain sample mean of 200 draws of
        # variance 1/H = 4/17, so the standard error is sqrt((4/17)/200)
        sigma = math.sqrt(4.0 / 17.0 / 200.0)
        self.assertAlmostEqual(result.standard_errors[0], sigma, delta=0.3 * sigma)
        self.assertLess(abs(result.estimates[0] - float(mean)), 5.0 * sigma)
        self.assertAlmostEqual(
            result.estimates[0], result.laplace_estimates[0], places=12
        )
        self.assertAlmostEqual(result.max_weight_fraction, 1.0 / 200.0, places=9)
        # for a linear model the Laplace evidence is exact
        self.assertAlmostEqual(
            result.log_evidence, result.log_evidence_laplace, places=10
        )

    def test_unimodal_proposal_at_one_mode_of_a_bimodal_target(self) -> None:
        """Documented limit: y = 4 has modes at +-2; the mean estimate is ~ +1.9, not 0.

        The weights look healthy (large effective sample size, no warning), so
        the diagnostic does not catch a missed mode; the quadrature mean is 0.
        """
        y = 4.0
        _, _, first = self.quadrature(y)
        self.assertAlmostEqual(first, 0.0, places=9)
        lp, mode = self.laplace_at(y)
        result = laplace_importance_correction(
            lambda m: (m[0] ** 2,),
            (y,),
            noise=DiagonalCovariance([1.0]),
            prior_mean=(0.0,),
            laplace=lp,
            whitened_mode=(mode / 2.0,),
            functionals=[lambda m: m[0]],
            samples=5000,
            seed=3,
        )
        self.assertGreater(result.estimates[0], 1.5)
        self.assertGreater(result.estimates[0], 50.0 * result.standard_errors[0])
        self.assertGreater(result.ess_fraction, 0.5)
        self.assertIsNone(result.warning)

    def test_failed_evaluations_are_counted_not_hidden(self) -> None:
        """A forward map that raises for m < -0.5 gives weight zero and a count."""

        def forward(m: tuple[float, ...]) -> tuple[float, ...]:
            """Return m^2, failing on one side."""
            if m[0] < -0.5:
                raise ValueError("outside the domain")
            return (m[0] ** 2,)

        lp, mode = self.laplace_at(0.3)
        result = laplace_importance_correction(
            forward,
            (0.3,),
            noise=DiagonalCovariance([1.0]),
            prior_mean=(0.0,),
            laplace=lp,
            whitened_mode=(mode / 2.0,),
            functionals=[lambda m: m[0]],
            samples=2000,
            seed=2,
        )
        self.assertGreater(result.failed, 0)
        self.assertLess(result.failed, 2000)
        # the surviving target lives on m >= -0.5, so its mean is positive
        self.assertGreater(result.estimates[0], 0.1)

    def test_low_ess_sets_a_warning(self) -> None:
        """A far-off mode gives a small effective sample size and a warning."""
        lp, _ = self.laplace_at(0.3)
        result = laplace_importance_correction(
            lambda m: (m[0] ** 2,),
            (0.3,),
            noise=DiagonalCovariance([1.0]),
            prior_mean=(0.0,),
            laplace=lp,
            whitened_mode=(4.0,),
            functionals=[lambda m: m[0]],
            samples=500,
            seed=2,
            ess_threshold=0.5,
        )
        self.assertLess(result.ess_fraction, 0.5)
        self.assertIsNotNone(result.warning)

    def test_refusals(self) -> None:
        """Invalid arguments are rejected."""
        lp, mode = self.laplace_at(0.3)
        common = {
            "noise": DiagonalCovariance([1.0]),
            "prior_mean": (0.0,),
            "laplace": lp,
            "whitened_mode": (mode / 2.0,),
        }

        def forward(m: tuple[float, ...]) -> tuple[float, ...]:
            """Return m^2."""
            return (m[0] ** 2,)

        with self.assertRaises(ValueError):
            laplace_importance_correction(
                forward,
                (0.3,),
                functionals=[],
                samples=10,
                **common,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            laplace_importance_correction(
                forward,
                (0.3,),
                functionals=[lambda m: m[0]],
                samples=1,
                **common,  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            laplace_importance_correction(
                forward,
                (0.3, 1.0),
                functionals=[lambda m: m[0]],
                samples=10,
                **common,  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            laplace_importance_correction(
                forward,
                (0.3,),
                functionals=[lambda m: m[0]],
                samples=10,
                noise=DiagonalCovariance([1.0]),
                prior_mean=(0.0,),
                laplace="x",  # type: ignore[arg-type]
                whitened_mode=(0.0,),
            )
        with self.assertRaises(ValueError):
            laplace_importance_correction(
                lambda m: (float("nan"),),
                (0.3,),
                functionals=[lambda m: m[0]],
                samples=10,
                **common,  # type: ignore[arg-type]
            )


class ExportTests(unittest.TestCase):
    """Public names and the stability registration."""

    def test_names_are_exported_and_registered(self) -> None:
        """Every public name is on the package; the module is experimental."""
        from uncertis.core.stability import MODULE_STABILITY

        for name in (
            "ImportanceCorrection",
            "LowRankLaplacePosterior",
            "PosteriorCovarianceAction",
            "SpectralInformationGain",
            "laplace_importance_correction",
            "low_rank_laplace_posterior",
            "posterior_covariance_action",
        ):
            self.assertTrue(hasattr(inverse, name), name)
            self.assertIn(name, inverse.__all__)
        self.assertEqual(MODULE_STABILITY["inverse.gaussian.laplace"], "experimental")


if __name__ == "__main__":
    unittest.main()
