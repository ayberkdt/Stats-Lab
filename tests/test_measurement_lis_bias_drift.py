"""Tests for the likelihood-informed subspace and the multi-rate bias scenario.

Work package wp11j of the measurement roadmap has no stored fixture, so no
``FX-`` identifier is used. Every expected number is a closed form recomputed
in the test or comes from an independent dense route:

* ``dense posterior``: the direct inverse of ``H + Gamma^-1`` and the normal
  equations, compared with the low-rank update of the subspace at rank ``n``;
* ``pencil``: the generalized eigenvalues of the pair
  ``(Gamma_r, Gamma_post)`` from dense Cholesky factors, compared with the
  closed forms of the truncation error;
* ``stacked conditioning``: the Gaussian conditioning of all states of the
  augmented bias model on all readings with one stacked covariance matrix,
  compared with the Kalman filter and smoother;
* seeded simulation, within a few Monte Carlo standard errors.

Test names start with ``wp11j``.

References:
    [EQ-MEAS-FUS-070], [EQ-MEAS-FUS-071], [EQ-MEAS-FUS-072],
    [EQ-MEAS-FUS-073].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    BiasDriftModel,
    LikelihoodInformedSubspace,
    likelihood_informed_subspace_linear,
)
from uncertis.numerics.linalg import (
    add,
    cholesky,
    inverse_spd,
    log_det_spd,
    matmul,
    matvec,
    solve_lower,
    solve_spd,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.linalg.dense import Matrix, Vector

REL = 1e-10
Z95 = 1.959963984540054


def max_abs_diff(a: Matrix, b: Matrix) -> float:
    """Return the largest absolute entry difference of two matrices.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        The maximum of ``|a_ij - b_ij|``.

    References:
        No mathematical equation is evaluated.

    """
    return max(
        abs(x - y)
        for ra, rb in zip(a, b, strict=True)
        for x, y in zip(ra, rb, strict=True)
    )


def scale_of(a: Matrix) -> float:
    """Return the largest absolute entry of a matrix.

    Args:
        a: A matrix.

    Returns:
        The maximum of ``|a_ij|``.

    References:
        No mathematical equation is evaluated.

    """
    return max(abs(x) for row in a for x in row)


def random_spd(n: int, seed: int, ridge: float) -> Matrix:
    """Return a seeded symmetric positive-definite matrix.

    Args:
        n: Dimension.
        seed: Seed.
        ridge: Added to the diagonal.

    Returns:
        ``A A' / n + ridge I`` for a seeded Gaussian ``A``.

    References:
        No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    a = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    return tuple(
        tuple(
            sum(a[i][k] * a[j][k] for k in range(n)) / n + (ridge if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )


G4 = (
    (1.0, 0.5, 0.2, 0.1),
    (0.0, 1.0, 0.4, 0.3),
    (0.2, 0.1, 0.05, 0.02),
)
SIGMA3 = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.0), (0.0, 0.0, 0.0625))
GAMMA4 = tuple(
    tuple(0.8 ** abs(i - j) * (1.5 if i == j == 2 else 1.0) for j in range(4))
    for i in range(4)
)
M0 = (0.1, -0.2, 0.3, 0.0)


def dense_posterior(g: Matrix, sigma: Matrix, gamma: Matrix) -> tuple[Matrix, Matrix]:
    """Return the data-misfit Hessian and the dense posterior covariance.

    Args:
        g: Forward matrix.
        sigma: Noise covariance.
        gamma: Prior covariance.

    Returns:
        ``(H, (H + Gamma^-1)^-1)`` from direct inverses.

    References:
        [EQ-MEAS-FUS-070].

    """
    h = matmul(matmul(transpose(g), inverse_spd(sigma)), g)
    return h, inverse_spd(add(h, inverse_spd(gamma)))


def pencil_eigenvalues(a: Matrix, b: Matrix) -> Vector:
    """Return the generalized eigenvalues of ``(a, b)`` for ``b`` positive definite.

    Args:
        a: Symmetric matrix.
        b: Symmetric positive-definite matrix.

    Returns:
        The eigenvalues of ``L^-1 a L^-T`` with ``b = L L'``, ascending.

    References:
        No mathematical equation is evaluated.

    """
    lower = cholesky(b)
    n = len(a)
    cols = [solve_lower(lower, tuple(a[i][j] for i in range(n))) for j in range(n)]
    # left = L^-1 a; its rows are the columns of (L^-1 a)', and L^-1 (L^-1 a)'
    # is L^-1 a L^-T.
    left = tuple(tuple(cols[j][i] for j in range(n)) for i in range(n))
    cols2 = [solve_lower(lower, left[j]) for j in range(n)]
    final = tuple(tuple(cols2[j][i] for j in range(n)) for i in range(n))
    sym = tuple(
        tuple(0.5 * (final[i][j] + final[j][i]) for j in range(n)) for i in range(n)
    )
    values, _ = symmetric_eigen(sym)
    return values


class SubspaceTests(unittest.TestCase):
    """Likelihood-informed subspace of a linear-Gaussian problem."""

    def setUp(self) -> None:
        """Build the 3 x 4 problem (rank-deficient forward map)."""
        self.lis = likelihood_informed_subspace_linear(G4, SIGMA3, GAMMA4, M0)
        self.h, self.post = dense_posterior(G4, SIGMA3, GAMMA4)

    def test_wp11j_full_rank_is_dense_posterior(self) -> None:
        """Dense posterior: rank n equals ``(H + Gamma^-1)^-1`` at 1e-10."""
        full = self.lis.posterior_covariance()
        self.assertLess(max_abs_diff(full, self.post), REL * scale_of(self.post))
        same = self.lis.posterior_covariance(4)
        self.assertEqual(full, same)

    def test_wp11j_generalized_eigenproblem(self) -> None:
        """``H v = lambda Gamma^-1 v`` and ``v' Gamma^-1 w = delta`` at 1e-10."""
        lis = self.lis
        gamma_inv = inverse_spd(GAMMA4)
        self.assertEqual(list(lis.eigenvalues), sorted(lis.eigenvalues, reverse=True))
        self.assertTrue(all(lam >= 0.0 for lam in lis.eigenvalues))
        for i, v in enumerate(lis.directions):
            hv = matvec(self.h, v)
            gv = matvec(gamma_inv, v)
            for a, b in zip(hv, gv, strict=True):
                self.assertAlmostEqual(a, lis.eigenvalues[i] * b, delta=1e-10)
            for j, w in enumerate(lis.directions):
                inner = sum(x * y for x, y in zip(gv, w, strict=True))
                self.assertAlmostEqual(inner, 1.0 if i == j else 0.0, delta=1e-10)

    def test_wp11j_eigenvalues_trace_and_determinant(self) -> None:
        """Trace and determinant identities for the eigenvalues, 1e-10.

        ``sum lambda = tr(Gamma H)`` and
        ``sum ln(1 + lambda) = ln det Gamma - ln det Gamma_post``.
        """
        lam = self.lis.eigenvalues
        gh = matmul(GAMMA4, self.h)
        trace = sum(gh[i][i] for i in range(4))
        self.assertAlmostEqual(sum(lam), trace, delta=REL * trace)
        logdet = log_det_spd(GAMMA4) - log_det_spd(self.post)
        self.assertAlmostEqual(
            sum(math.log1p(v) for v in lam), logdet, delta=REL * abs(logdet)
        )

    def test_wp11j_rank_deficient_forward_has_null_direction(self) -> None:
        """A 3 x 4 forward map has at most three positive eigenvalues."""
        lam = self.lis.eigenvalues
        self.assertEqual(len(lam), 4)
        self.assertLess(lam[3], 1e-12)
        self.assertGreater(lam[2], 1e-4)

    def test_wp11j_diagonal_closed_form(self) -> None:
        """``G = I``, ``Sigma = s2 I``, diagonal prior: ``lambda_i = g_i / s2``."""
        g_diag = (0.5, 2.0, 0.1, 1.3)
        s2 = 0.25
        lis = likelihood_informed_subspace_linear(
            tuple(tuple(1.0 if i == j else 0.0 for j in range(4)) for i in range(4)),
            tuple(tuple(s2 if i == j else 0.0 for j in range(4)) for i in range(4)),
            tuple(
                tuple(g_diag[i] if i == j else 0.0 for j in range(4)) for i in range(4)
            ),
        )
        expected = sorted((g / s2 for g in g_diag), reverse=True)
        for a, b in zip(lis.eigenvalues, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12 * b)
        # Resolution of parameter j is g_j / (g_j + s2).
        for j, res in enumerate(lis.resolution()):
            self.assertAlmostEqual(res, g_diag[j] / (g_diag[j] + s2), delta=1e-12)

    def test_wp11j_posterior_mean_full_rank(self) -> None:
        """Posterior mean at rank n equals the normal equations, 1e-10."""
        y = (0.7, -0.4, 0.15)
        mean = self.lis.posterior_mean(y)
        precision = add(self.h, inverse_spd(GAMMA4))
        rhs_data = matvec(transpose(G4), solve_spd(SIGMA3, y))
        rhs_prior = matvec(inverse_spd(GAMMA4), M0)
        rhs = tuple(a + b for a, b in zip(rhs_data, rhs_prior, strict=True))
        expected = solve_spd(precision, rhs)
        for a, b in zip(mean, expected, strict=True):
            self.assertAlmostEqual(a, b, delta=REL)
        # Rank 0 uses the prior covariance as the gain: m_0 + Gamma G' S^-1 r.
        prior_gain = matvec(
            GAMMA4,
            matvec(
                transpose(G4),
                solve_spd(
                    SIGMA3, tuple(a - b for a, b in zip(y, matvec(G4, M0), strict=True))
                ),
            ),
        )
        rank0 = self.lis.posterior_mean(y, 0)
        for a, b, c in zip(rank0, M0, prior_gain, strict=True):
            self.assertAlmostEqual(a, b + c, delta=REL)

    def test_wp11j_truncation_error_against_pencil(self) -> None:
        """Truncation error: trace, Loewner, Foerstner against dense pencils."""
        post = self.post
        for r in range(5):
            gamma_r = self.lis.posterior_covariance(r)
            err = self.lis.truncation_error(r)
            diff = tuple(
                tuple(gamma_r[i][j] - post[i][j] for j in range(4)) for i in range(4)
            )
            self.assertAlmostEqual(
                err.trace, sum(diff[i][i] for i in range(4)), delta=1e-10
            )
            mu = pencil_eigenvalues(gamma_r, post)
            self.assertGreaterEqual(min(mu), 1.0 - 1e-9)
            self.assertAlmostEqual(
                err.relative_loewner, max(mu) - 1.0, delta=1e-9 * (1.0 + max(mu))
            )
            forstner = math.sqrt(sum(math.log(v) ** 2 for v in mu))
            self.assertAlmostEqual(
                err.forstner, forstner, delta=1e-9 * (1.0 + forstner)
            )
            lo, _ = symmetric_eigen(diff)
            self.assertGreaterEqual(lo[0], -1e-12)

    def test_wp11j_error_decreases_with_rank(self) -> None:
        """The three error measures decrease with the rank and vanish at n."""
        errors = self.lis.truncation_errors()
        self.assertEqual(len(errors), 5)
        for a, b in zip(errors, errors[1:], strict=False):
            self.assertGreaterEqual(a.trace, b.trace)
            self.assertGreaterEqual(a.relative_loewner, b.relative_loewner)
            self.assertGreaterEqual(a.forstner, b.forstner)
        self.assertEqual(errors[-1].trace, 0.0)
        self.assertEqual(errors[-1].forstner, 0.0)
        self.assertEqual(self.lis.rank_for_forstner(0.0), 4)
        self.assertEqual(self.lis.rank_for_forstner(1e9), 0)
        r = self.lis.rank_for_forstner(1e-2)
        self.assertEqual(r, 2)
        self.assertLessEqual(errors[r].forstner, 1e-2)
        self.assertGreater(errors[r - 1].forstner, 1e-2)

    def test_wp11j_averaging_kernel(self) -> None:
        """Averaging kernel ``A = I - Gamma_post Gamma^-1 = Gamma_post H``, 1e-10."""
        a = self.lis.averaging_kernel()
        gamma_inv = inverse_spd(GAMMA4)
        left = tuple(
            tuple((1.0 if i == j else 0.0) - v for j, v in enumerate(row))
            for i, row in enumerate(matmul(self.post, gamma_inv))
        )
        right = matmul(self.post, self.h)
        self.assertLess(max_abs_diff(a, left), 1e-10)
        self.assertLess(max_abs_diff(a, right), 1e-10)
        for r in (0, 1, 2, 3):
            ar = self.lis.averaging_kernel(r)
            gr = self.lis.posterior_covariance(r)
            dense = tuple(
                tuple((1.0 if i == j else 0.0) - v for j, v in enumerate(row))
                for i, row in enumerate(matmul(gr, gamma_inv))
            )
            self.assertLess(max_abs_diff(ar, dense), 1e-10)
        trace = sum(a[i][i] for i in range(4))
        self.assertAlmostEqual(trace, sum(self.lis.reductions()), delta=1e-10)

    def test_wp11j_averaging_kernel_is_noise_free_response(self) -> None:
        """Noise-free data ``G x`` give ``m_0 + A (x - m_0)``, 1e-10."""
        x = (1.2, -0.7, 0.4, 2.0)
        y = matvec(G4, x)
        mean = self.lis.posterior_mean(y)
        a = self.lis.averaging_kernel()
        shift = matvec(a, tuple(u - m for u, m in zip(x, M0, strict=True)))
        for got, base, s in zip(mean, M0, shift, strict=True):
            self.assertAlmostEqual(got, base + s, delta=1e-10)

    def test_wp11j_larger_random_problem(self) -> None:
        """A seeded 12-parameter problem: full rank equals the dense posterior."""
        n, m = 12, 7
        rng = random.Random(11)
        g = tuple(tuple(rng.gauss(0.0, 1.0) for _ in range(n)) for _ in range(m))
        sigma = random_spd(m, 12, 0.3)
        gamma = random_spd(n, 13, 0.2)
        lis = likelihood_informed_subspace_linear(g, sigma, gamma)
        _, post = dense_posterior(g, sigma, gamma)
        self.assertLess(
            max_abs_diff(lis.posterior_covariance(), post), REL * scale_of(post)
        )
        positive = [lam for lam in lis.eigenvalues if lam > 1e-9]
        self.assertEqual(len(positive), m)
        # With the seven leading directions the covariance is already exact.
        self.assertLess(
            max_abs_diff(lis.posterior_covariance(m), post), REL * scale_of(post)
        )

    def test_wp11j_posterior_error_by_simulation(self) -> None:
        """Seeded draws: mean squared error equals ``tr(Gamma_post)`` (MCSE)."""
        rng = random.Random(5)
        lower = cholesky(GAMMA4)
        lower_noise = cholesky(SIGMA3)
        lis = self.lis
        n_draws = 3000
        sq = []
        for _ in range(n_draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(4)]
            x = tuple(
                M0[i] + sum(lower[i][k] * z[k] for k in range(4)) for i in range(4)
            )
            e = [rng.gauss(0.0, 1.0) for _ in range(3)]
            noise = tuple(
                sum(lower_noise[i][k] * e[k] for k in range(3)) for i in range(3)
            )
            y = tuple(a + b for a, b in zip(matvec(G4, x), noise, strict=True))
            mean = lis.posterior_mean(y)
            sq.append(sum((a - b) ** 2 for a, b in zip(mean, x, strict=True)))
        avg = sum(sq) / n_draws
        var = sum((v - avg) ** 2 for v in sq) / (n_draws - 1)
        mcse = math.sqrt(var / n_draws)
        trace = sum(self.post[i][i] for i in range(4))
        self.assertLess(abs(avg - trace), 4.0 * mcse)

    def test_wp11j_invalid_arguments(self) -> None:
        """Shape, definiteness and rank errors are refused."""
        with self.assertRaises(ValueError):
            likelihood_informed_subspace_linear(G4, ((1.0,),), GAMMA4)
        with self.assertRaises(ValueError):
            likelihood_informed_subspace_linear(G4, SIGMA3, ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            likelihood_informed_subspace_linear(
                G4, SIGMA3, ((1.0, 2.0, 0.0, 0.0),) + GAMMA4[1:]
            )
        indefinite = (
            (1.0, 2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        with self.assertRaises(ValueError):
            likelihood_informed_subspace_linear(G4, SIGMA3, indefinite)
        with self.assertRaises(ValueError):
            likelihood_informed_subspace_linear(G4, SIGMA3, GAMMA4, (0.0,))
        with self.assertRaises(ValueError):
            self.lis.posterior_covariance(5)
        with self.assertRaises(ValueError):
            self.lis.averaging_kernel(-1)
        with self.assertRaises(ValueError):
            self.lis.posterior_mean((1.0, 2.0))
        with self.assertRaises(ValueError):
            self.lis.rank_for_forstner(-1.0)
        self.assertIsInstance(self.lis, LikelihoodInformedSubspace)


def stacked_conditioning(
    model: BiasDriftModel,
    fast_t: list[float],
    fast_v: list[float],
    ref_t: list[float],
    ref_v: list[float],
) -> tuple[list[float], list[Matrix], list[Vector], float]:
    """Condition all states of the bias model on all readings densely.

    Args:
        model: The model.
        fast_t: Times of fast readings.
        fast_v: Fast readings.
        ref_t: Times of reference readings.
        ref_v: Reference readings.

    Returns:
        The distinct times (initial time first), the posterior ``2 x 2``
        covariance of ``(x, b)`` at each time, the posterior mean at each
        time and the log density of the readings.

    References:
        [EQ-MEAS-FUS-073].

    """
    times = [model.initial_time, *sorted(set(fast_t) | set(ref_t))]
    k_count = len(times)
    dim = 2 * k_count
    prior_var = (model.quantity_prior_variance, model.bias_prior_variance)
    rates = (model.quantity_rate, model.drift_rate)
    cov = [[0.0] * dim for _ in range(dim)]
    for k in range(k_count):
        for ell in range(k_count):
            low = min(k, ell)
            for c in range(2):
                cov[2 * k + c][2 * ell + c] = prior_var[c] + rates[c] * (
                    times[low] - times[0]
                )
    mu = [model.quantity_prior_mean, model.bias_prior_mean] * k_count
    rows: list[list[float]] = []
    noise: list[float] = []
    data: list[float] = []
    for t, v in zip(fast_t, fast_v, strict=True):
        row = [0.0] * dim
        k = times.index(t)
        row[2 * k] = 1.0
        row[2 * k + 1] = 1.0
        rows.append(row)
        noise.append(model.fast_variance)
        data.append(v)
    for t, v in zip(ref_t, ref_v, strict=True):
        row = [0.0] * dim
        row[2 * times.index(t)] = 1.0
        rows.append(row)
        noise.append(model.reference_variance)
        data.append(v)
    c_mat = tuple(tuple(r) for r in cov)
    h_mat = tuple(tuple(r) for r in rows)
    ch = matmul(c_mat, transpose(h_mat))
    s_mat = add(
        matmul(h_mat, ch),
        tuple(
            tuple(noise[i] if i == j else 0.0 for j in range(len(noise)))
            for i in range(len(noise))
        ),
    )
    s_mat = tuple(
        tuple(0.5 * (s_mat[i][j] + s_mat[j][i]) for j in range(len(noise)))
        for i in range(len(noise))
    )
    resid = tuple(d - h for d, h in zip(data, matvec(h_mat, tuple(mu)), strict=True))
    weighted = solve_spd(s_mat, resid)
    post_mean = tuple(m + s for m, s in zip(mu, matvec(ch, weighted), strict=True))
    s_inv = inverse_spd(s_mat)
    post_cov = add(c_mat, matmul(matmul(ch, s_inv), transpose(ch)), scale=-1.0)
    loglik = -0.5 * (
        len(data) * math.log(2.0 * math.pi)
        + log_det_spd(s_mat)
        + sum(a * b for a, b in zip(resid, weighted, strict=True))
    )
    blocks = [
        tuple(tuple(post_cov[2 * k + a][2 * k + b] for b in range(2)) for a in range(2))
        for k in range(k_count)
    ]
    means = [(post_mean[2 * k], post_mean[2 * k + 1]) for k in range(k_count)]
    return times, blocks, means, loglik


class BiasDriftTests(unittest.TestCase):
    """The multi-rate bias and drift scenario."""

    def check_equal_to_stacked(
        self,
        model: BiasDriftModel,
        fast_t: list[float],
        fast_v: list[float],
        ref_t: list[float],
        ref_v: list[float],
    ) -> None:
        """Compare the smoother with the stacked conditioning at 1e-10.

        Args:
            model: The model.
            fast_t: Times of fast readings.
            fast_v: Fast readings.
            ref_t: Times of reference readings.
            ref_v: Reference readings.

        References:
            [EQ-MEAS-FUS-073].

        """
        fused = model.fuse(fast_t, fast_v, ref_t, ref_v)
        times, blocks, means, loglik = stacked_conditioning(
            model, fast_t, fast_v, ref_t, ref_v
        )
        self.assertEqual(list(fused.times), times)
        for k in range(len(times)):
            self.assertAlmostEqual(fused.quantity_mean[k], means[k][0], delta=1e-10)
            self.assertAlmostEqual(fused.bias_mean[k], means[k][1], delta=1e-10)
            self.assertLess(max_abs_diff(fused.covariance[k], blocks[k]), 1e-10)
            self.assertAlmostEqual(
                fused.quantity_variance[k], blocks[k][0][0], delta=1e-10
            )
            self.assertAlmostEqual(fused.bias_variance[k], blocks[k][1][1], delta=1e-10)
        self.assertAlmostEqual(fused.log_likelihood, loglik, delta=1e-10 * abs(loglik))
        # The filter at the last time has seen every reading.
        self.assertAlmostEqual(
            fused.filtered_bias_mean[-1], fused.bias_mean[-1], delta=1e-12
        )
        self.assertAlmostEqual(
            fused.filtered_quantity_variance[-1],
            fused.quantity_variance[-1],
            delta=1e-12,
        )

    def test_wp11j_regular_grid_equals_stacked_conditioning(self) -> None:
        """Regular grid, drifting bias and quantity: smoother = dense, 1e-10."""
        model = BiasDriftModel(0.0004, 0.004, 0.04, 0.0025, 0.2, 1.0, -0.1, 0.25)
        rec = model.simulate(24, 1.0, 6, 21)
        self.check_equal_to_stacked(
            model,
            list(rec.fast_times),
            list(rec.fast_values),
            list(rec.reference_times),
            list(rec.reference_values),
        )

    def test_wp11j_irregular_times_and_offset_reference(self) -> None:
        """Irregular fast times, reference between ticks, nonzero start time."""
        model = BiasDriftModel(
            0.001, 0.01, 0.05, 0.003, 1.0, 0.5, 0.3, 0.2, initial_time=2.0
        )
        rng = random.Random(8)
        fast_t = [2.0 + 0.3 * k + 0.1 * rng.random() for k in range(1, 15)]
        fast_v = [1.0 + 0.3 * rng.gauss(0.0, 1.0) for _ in fast_t]
        ref_t = [fast_t[3] + 0.05, fast_t[8] + 0.07, fast_t[13]]
        ref_v = [0.9, 1.1, 1.05]
        self.check_equal_to_stacked(model, fast_t, fast_v, ref_t, ref_v)

    def test_wp11j_constant_quantity_and_constant_bias(self) -> None:
        """Both rates zero: the same agreement with singular process covariance."""
        model = BiasDriftModel(0.0, 0.0, 0.04, 0.0025, 0.0, 1.0, 0.0, 0.25)
        rec = model.simulate(20, 0.5, 5, 4)
        self.check_equal_to_stacked(
            model,
            list(rec.fast_times),
            list(rec.fast_values),
            list(rec.reference_times),
            list(rec.reference_values),
        )

    def test_wp11j_constant_closed_form_without_reference(self) -> None:
        """Fast readings only, constants: closed form for ``x`` at rel 1e-12.

        With ``u = x + b`` observed ``n`` times, ``u | y`` has variance
        ``1 / (1 / (px + pb) + n / r)`` and ``x`` follows by the regression
        of ``x`` on ``u`` with slope ``px / (px + pb)``.
        """
        px, pb, r, mx, mb = 0.8, 0.3, 0.09, 0.4, -0.2
        model = BiasDriftModel(0.0, 0.0, r, 0.01, mx, px, mb, pb)
        rng = random.Random(2)
        values = [1.0 + 0.3 * rng.gauss(0.0, 1.0) for _ in range(7)]
        times = [float(k) for k in range(1, 8)]
        fused = model.fuse(times, values, [], [])
        n = len(values)
        pu = px + pb
        gain = pu / (pu + r / n)
        ubar = sum(values) / n
        ux = mx + mb
        u_post = ux + gain * (ubar - ux)
        u_var = 1.0 / (1.0 / pu + n / r)
        slope = px / pu
        x_mean = mx + slope * (u_post - ux)
        x_var = px - slope * slope * (pu - u_var)
        self.assertAlmostEqual(fused.quantity_mean[-1], x_mean, delta=1e-12)
        self.assertAlmostEqual(fused.quantity_variance[-1], x_var, delta=1e-12)
        self.assertAlmostEqual(
            fused.bias_mean[-1], mb + (pb / pu) * (u_post - ux), delta=1e-12
        )

    def test_wp11j_reference_anchors_the_bias(self) -> None:
        """Without the reference the bias variance stays near its prior."""
        model = BiasDriftModel(0.0, 0.004, 0.04, 0.0025, 0.0, 1.0, 0.0, 0.25)
        rec = model.simulate(40, 1.0, 10, 17)
        with_ref = model.fuse(
            rec.fast_times, rec.fast_values, rec.reference_times, rec.reference_values
        )
        without = model.fuse(rec.fast_times, rec.fast_values, [], [])
        self.assertLess(with_ref.bias_variance[-1], 0.05)
        self.assertGreater(without.bias_variance[-1], 0.2)

    def test_wp11j_simulation_is_seeded(self) -> None:
        """The same seed gives the same record, another seed a different one."""
        model = BiasDriftModel(0.0004, 0.004, 0.04, 0.0025, 0.0, 1.0, 0.0, 0.25)
        a = model.simulate(30, 1.0, 10, 3)
        b = model.simulate(30, 1.0, 10, 3)
        c = model.simulate(30, 1.0, 10, 4)
        self.assertEqual(a, b)
        self.assertNotEqual(a.fast_values, c.fast_values)
        self.assertEqual(len(a.reference_times), 3)
        self.assertEqual(a.reference_times, (10.0, 20.0, 30.0))

    def test_wp11j_coverage_and_cost_of_ignoring_drift(self) -> None:
        """Seeded coverage: the drift model is calibrated, a constant bias is not.

        300 records of 40 fast ticks with a reference every 10: the 95 %
        interval of the filtered bias at the last tick covers in a fraction
        within four Monte Carlo standard errors of 0.95 under the true model
        and far less when the drift is ignored; the mean standardized squared
        error is near 1 under the true model.
        """
        model = BiasDriftModel(0.0004, 0.004, 0.04, 0.0025, 0.0, 1.0, 0.0, 0.25)
        naive = model.ignoring_drift()
        self.assertEqual(naive.drift_rate, 0.0)
        n_rec = 300
        cover = cover_naive = cover_x = 0
        z2 = 0.0
        sq_true = sq_naive = 0.0
        for s in range(n_rec):
            rec = model.simulate(40, 1.0, 10, 9000 + s)
            args = (
                rec.fast_times,
                rec.fast_values,
                rec.reference_times,
                rec.reference_values,
            )
            good = model.fuse(*args)
            bad = naive.fuse(*args)
            tb, tx = rec.true_bias[-1], rec.true_quantity[-1]
            lo, hi = good.bias_interval(-1, filtered=True)
            cover += lo <= tb <= hi
            lo, hi = bad.bias_interval(-1, filtered=True)
            cover_naive += lo <= tb <= hi
            cover_x += abs(good.filtered_quantity_mean[-1] - tx) <= Z95 * math.sqrt(
                good.filtered_quantity_variance[-1]
            )
            z2 += (good.filtered_bias_mean[-1] - tb) ** 2 / good.filtered_bias_variance[
                -1
            ]
            sq_true += (good.filtered_bias_mean[-1] - tb) ** 2
            sq_naive += (bad.filtered_bias_mean[-1] - tb) ** 2
        mcse = math.sqrt(0.95 * 0.05 / n_rec)
        self.assertLess(abs(cover / n_rec - 0.95), 4.0 * mcse)
        self.assertLess(abs(cover_x / n_rec - 0.95), 4.0 * mcse)
        self.assertLess(abs(z2 / n_rec - 1.0), 4.0 * math.sqrt(2.0 / n_rec))
        self.assertLess(cover_naive / n_rec, 0.6)
        self.assertGreater(sq_naive, 3.0 * sq_true)

    def test_wp11j_invalid_arguments(self) -> None:
        """Negative rates, non-positive variances and bad records are refused."""
        with self.assertRaises(ValueError):
            BiasDriftModel(-1.0, 0.1, 1.0, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            BiasDriftModel(0.0, 0.1, 0.0, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            BiasDriftModel(0.0, 0.1, 1.0, 1.0, 0.0, 0.0)
        model = BiasDriftModel(0.0, 0.1, 1.0, 1.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            model.fuse([1.0, 2.0], [0.0], [], [])
        with self.assertRaises(ValueError):
            model.fuse([], [], [], [])
        with self.assertRaises(ValueError):
            model.fuse([-1.0], [0.0], [], [])
        with self.assertRaises(ValueError):
            model.simulate(0, 1.0, 2, 1)
        with self.assertRaises(ValueError):
            model.simulate(5, 0.0, 2, 1)
        fused = model.fuse([1.0], [0.0], [], [])
        with self.assertRaises(ValueError):
            fused.bias_interval(0, z=0.0)


if __name__ == "__main__":
    unittest.main()
