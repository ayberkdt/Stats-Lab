"""Tests for the unscented RTS smoother and robust fusion with estimated dof.

Work package 11 of the measurement roadmap has no stored fixture for these two additions
(the stored FX-11 fixtures are covered by ``tests/test_measurement_fusion.py``). Every
expected number is therefore a closed form recomputed in the test or an independent
route: the linear Rauch-Tung-Striebel smoother of
``uncertis.measurement.estimation.multirate_fusion``, the unscented filter and RTS
smoother of ``uncertis.inverse.filtering``, brute-force maximisation of an independently
coded likelihood on a grid, and simulation within a few Monte Carlo standard errors with
a fixed seed. Test names start with ``wp11f``.

References:
    [EQ-MEAS-FUS-030], [EQ-MEAS-FUS-031], [EQ-MEAS-FUS-032],
    [EQ-MEAS-FUS-033], [REF-SARKKA-2012-BOOKLET].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.inverse.filtering import (
    NonlinearStateSpace,
    unscented_kalman_filter,
)
from uncertis.inverse.filtering import (
    rts_smoother as filtering_rts_smoother,
)
from uncertis.measurement import (
    StudentTFusion,
    UnscentedSmoothed,
    gls_fusion,
    independent_blocks,
    linear_kalman_filter,
    robust_fusion,
    rts_smoother,
    solve_dof_equation,
    student_t_fusion,
    student_t_log_likelihood,
    unscented_rts_smoother,
    unscented_weights,
)
from uncertis.numerics import digamma
from uncertis.numerics.linalg import cholesky, inverse_spd, log_det_spd

REL = 1e-12


def close(
    actual: float, expected: float, rel: float = REL, tiny: float = 1e-15
) -> bool:
    """Return whether two numbers agree to a relative tolerance.

    Args:
        actual: Computed value.
        expected: Reference value.
        rel: Relative tolerance.
        tiny: Absolute floor for references near zero.

    Returns:
        ``True`` if ``|actual - expected| <= rel |expected| + tiny``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) <= rel * abs(expected) + tiny


# ------------------------------------------------------------- URTS smoother

DT = 0.1


def pendulum(x: tuple[float, ...]) -> tuple[float, float]:
    """Return one Euler step of a pendulum, the nonlinear transition.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        The next state without noise.

    References:
        [EQ-MEAS-FUS-030]. The map is a test model.

    """
    return (x[0] + DT * x[1], x[1] - DT * 9.81 * math.sin(x[0]))


def sine_observation(x: tuple[float, ...]) -> tuple[float]:
    """Return the nonlinear observation ``sin(angle)``.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        A one-element tuple.

    References:
        [EQ-MEAS-FUS-030]. The map is a test model.

    """
    return (math.sin(x[0]),)


Q_PEND = ((1e-5, 0.0), (0.0, 4e-4))
R_PEND = ((0.01,),)
M_PEND = (1.0, 0.0)
P_PEND = ((0.01, 0.0), (0.0, 0.01))


def simulate_pendulum(
    seed: int, steps: int
) -> tuple[list[tuple[float, float]], list[tuple[float]]]:
    """Simulate the nonlinear model with a fixed seed.

    Args:
        seed: Seed of the generator.
        steps: Number of observations.

    Returns:
        The states ``x_0 .. x_T`` and the observations ``y_1 .. y_T``.

    References:
        [EQ-MEAS-FUS-030]. Simulation of the test model.

    """
    gen = random.Random(seed)
    x = (gen.gauss(M_PEND[0], 0.1), gen.gauss(M_PEND[1], 0.1))
    states = [x]
    observations: list[tuple[float]] = []
    for _ in range(steps):
        nxt = pendulum(x)
        x = (
            nxt[0] + gen.gauss(0.0, math.sqrt(Q_PEND[0][0])),
            nxt[1] + gen.gauss(0.0, math.sqrt(Q_PEND[1][1])),
        )
        states.append(x)
        observations.append((math.sin(x[0]) + gen.gauss(0.0, 0.1),))
    return states, observations


class UnscentedWeightTests(unittest.TestCase):
    """Scaling and weights of the unscented transform."""

    def test_wp11f_weights_follow_the_printed_formulas(self) -> None:
        """Weights recomputed from Sarkka (3.99) and (3.101) at rel 1e-12."""
        n, alpha, beta, kappa = 3, 0.6, 2.0, 1.0
        lam, wm, wc = unscented_weights(n, alpha=alpha, beta=beta, kappa=kappa)
        lam_ref = alpha**2 * (n + kappa) - n
        self.assertTrue(close(lam, lam_ref))
        self.assertTrue(close(wm[0], lam_ref / (n + lam_ref)))
        self.assertTrue(close(wc[0], lam_ref / (n + lam_ref) + 1.0 - alpha**2 + beta))
        for i in range(1, 2 * n + 1):
            self.assertTrue(close(wm[i], 1.0 / (2.0 * (n + lam_ref))))
            self.assertTrue(close(wc[i], wm[i]))
        self.assertTrue(close(math.fsum(wm), 1.0))

    def test_wp11f_weights_refuse_bad_parameters(self) -> None:
        """A non-positive alpha, dimension or ``n + lambda`` is refused."""
        with self.assertRaises(ValueError):
            unscented_weights(0)
        with self.assertRaises(ValueError):
            unscented_weights(2, alpha=0.0)
        with self.assertRaises(ValueError):
            unscented_weights(2, alpha=1.0, kappa=-2.0)


class UnscentedSmootherTests(unittest.TestCase):
    """The additive unscented RTS smoother."""

    def test_wp11f_urts_scalar_closed_form(self) -> None:
        """Random walk, one step: smoothed 2/3 and 2/3 from the closed form."""
        res = unscented_rts_smoother(
            lambda x: x,
            lambda x: x,
            ((1.0,),),
            ((1.0,),),
            (0.0,),
            ((1.0,),),
            [(2.0,)],
        )
        # P^- = 2, K = 2/3, m_1 = 4/3, P_1 = 2/3, G = 1/2.
        self.assertTrue(close(res.filtered_means[1][0], 4.0 / 3.0))
        self.assertTrue(close(res.filtered_covariances[1][0][0], 2.0 / 3.0))
        self.assertTrue(close(res.gains[0][0][0], 0.5))
        self.assertTrue(close(res.smoothed_means[0][0], 2.0 / 3.0))
        self.assertTrue(close(res.smoothed_covariances[0][0][0], 2.0 / 3.0))
        self.assertTrue(close(res.smoothed_means[1][0], 4.0 / 3.0))
        s = 3.0
        expected = -0.5 * (math.log(2.0 * math.pi * s) + (2.0 - 0.0) ** 2 / s)
        self.assertTrue(close(res.log_likelihood, expected))

    def test_wp11f_urts_linear_equals_linear_rts(self) -> None:
        """On a linear Gaussian model the URTS smoother equals the RTS one."""
        f = ((1.0, 0.1), (0.0, 1.0))
        h = ((1.0, 0.0),)
        q = ((1e-3, 5e-4), (5e-4, 2e-2))
        r = ((0.04,),)
        m0 = (0.5, -0.2)
        p0 = ((0.5, 0.1), (0.1, 0.3))
        gen = random.Random(11)
        ys = [(0.1 * k + gen.gauss(0.0, 0.2),) for k in range(1, 26)]

        def lin_f(x: tuple[float, ...]) -> tuple[float, float]:
            """Return ``F x``.

            References:
                [EQ-MEAS-FUS-030]. A linear test map.

            """
            return (f[0][0] * x[0] + f[0][1] * x[1], f[1][1] * x[1])

        def lin_h(x: tuple[float, ...]) -> tuple[float]:
            """Return ``H x``.

            References:
                [EQ-MEAS-FUS-030]. A linear test map.

            """
            return (x[0],)

        ref_run = linear_kalman_filter(f, h, q, r, m0, p0, ys)
        ref = rts_smoother(f, ref_run, m0, p0)
        ours = unscented_rts_smoother(lin_f, lin_h, q, r, m0, p0, ys)
        self.assertEqual(len(ours.smoothed_means), len(ref.means))
        for k in range(len(ref.means)):
            for i in range(2):
                self.assertAlmostEqual(
                    ours.smoothed_means[k][i], ref.means[k][i], delta=1e-10
                )
                for j in range(2):
                    self.assertAlmostEqual(
                        ours.smoothed_covariances[k][i][j],
                        ref.covariances[k][i][j],
                        delta=1e-10,
                    )
        for k in range(len(ref.gains)):
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(
                        ours.gains[k][i][j], ref.gains[k][i][j], delta=1e-10
                    )

    def test_wp11f_urts_matches_filtering_package_on_nonlinear_model(self) -> None:
        """Same smoothed moments as ``uncertis.inverse.filtering`` (UKF plus RTS)."""
        _, ys = simulate_pendulum(5, 30)
        ours = unscented_rts_smoother(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
        )
        model = NonlinearStateSpace(
            pendulum,
            sine_observation,
            Q_PEND,
            R_PEND,
            M_PEND,
            P_PEND,
            2,
            1,
        )
        forward = unscented_kalman_filter(model, ys)
        reference = filtering_rts_smoother(forward)
        for k in range(31):
            for i in range(2):
                self.assertAlmostEqual(
                    ours.smoothed_means[k][i],
                    reference.smoothed[k].mean[i],
                    delta=1e-10,
                )
                for j in range(2):
                    self.assertAlmostEqual(
                        ours.smoothed_covariances[k][i][j],
                        reference.smoothed[k].covariance[i][j],
                        delta=1e-10,
                    )
        self.assertAlmostEqual(ours.log_likelihood, forward.log_likelihood, delta=1e-10)

    def test_wp11f_urts_beats_filter_and_covers_on_seeded_ensemble(self) -> None:
        """RMSE of the smoother is below the filter's; coverage is reported.

        60 seeded runs of 40 steps of the pendulum with a sine observation.
        The pooled RMSE and the 95 per cent marginal coverage are computed
        here; the coverage is asserted to lie in a band, not at 0.95.
        """
        sq_filter = sq_smooth = 0.0
        hit_filter = hit_smooth = count = 0
        for seed in range(60):
            states, ys = simulate_pendulum(seed, 40)
            res = unscented_rts_smoother(
                pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
            )
            for k in range(1, 41):
                for i in range(2):
                    e_f = states[k][i] - res.filtered_means[k][i]
                    e_s = states[k][i] - res.smoothed_means[k][i]
                    sq_filter += e_f * e_f
                    sq_smooth += e_s * e_s
                    count += 1
                    hit_filter += abs(e_f) <= 1.96 * math.sqrt(
                        res.filtered_covariances[k][i][i]
                    )
                    hit_smooth += abs(e_s) <= 1.96 * math.sqrt(
                        res.smoothed_covariances[k][i][i]
                    )
        rmse_filter = math.sqrt(sq_filter / count)
        rmse_smooth = math.sqrt(sq_smooth / count)
        cover_filter = hit_filter / count
        cover_smooth = hit_smooth / count
        self.assertLess(rmse_smooth, rmse_filter)
        self.assertLess(rmse_smooth, 0.5 * rmse_filter)
        self.assertGreater(cover_filter, 0.90)
        self.assertLess(cover_filter, 0.99)
        self.assertGreater(cover_smooth, 0.90)
        self.assertLess(cover_smooth, 0.99)

    def test_wp11f_urts_missing_observation_and_variance_reduction(self) -> None:
        """A missing step is prediction only; smoothing never adds variance."""
        _, ys = simulate_pendulum(2, 12)
        data: list[tuple[float] | None] = list(ys)
        data[5] = None
        res = unscented_rts_smoother(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, data
        )
        self.assertEqual(res.filtered_means[6], res.predicted_means[5])
        self.assertEqual(res.filtered_covariances[6], res.predicted_covariances[5])
        for k in range(13):
            tr_f = res.filtered_covariances[k][0][0] + res.filtered_covariances[k][1][1]
            tr_s = res.smoothed_covariances[k][0][0] + res.smoothed_covariances[k][1][1]
            self.assertLessEqual(tr_s, tr_f + 1e-12)

    def test_wp11f_urts_rejects_bad_input(self) -> None:
        """Empty data, wrong shapes and a wrong-sized ``f`` are refused."""
        args = (
            pendulum,
            sine_observation,
            Q_PEND,
            R_PEND,
            M_PEND,
            P_PEND,
        )
        with self.assertRaises(ValueError):
            unscented_rts_smoother(*args, [])
        with self.assertRaises(ValueError):
            unscented_rts_smoother(
                pendulum, sine_observation, ((1.0,),), R_PEND, M_PEND, P_PEND, [(0.1,)]
            )
        with self.assertRaises(ValueError):
            unscented_rts_smoother(
                lambda x: (x[0],),
                sine_observation,
                Q_PEND,
                R_PEND,
                M_PEND,
                P_PEND,
                [(0.1,)],
            )
        with self.assertRaises(ValueError):
            unscented_rts_smoother(
                pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, [(0.1, 0.2)]
            )
        self.assertIsInstance(
            unscented_rts_smoother(*args, [(0.5,)]), UnscentedSmoothed
        )


# ------------------------------------------------- robust fusion, Student t

CORR = ((1.0, 0.6, 0.3), (0.6, 1.0, 0.5), (0.3, 0.5, 1.0))


def draw_t_blocks(
    gen: random.Random,
    count: int,
    mean: float,
    dof: float,
    scale: float,
    corr: tuple[tuple[float, ...], ...] = CORR,
) -> list[list[float]]:
    """Draw blocks of a multivariate t with a common mean.

    Args:
        gen: Random generator.
        count: Number of blocks.
        mean: Common mean of every reading.
        dof: Degrees of freedom.
        scale: Scale factor ``s`` of the correlation matrix.
        corr: Correlation matrix.

    Returns:
        ``z = mean + sqrt(s) L eps / sqrt(w)`` with ``w ~ Gamma(nu/2, nu/2)``.

    References:
        [EQ-MEAS-FUS-031]. Scale-mixture representation of the t law.

    """
    lower = cholesky(corr)
    n = len(corr)
    out: list[list[float]] = []
    for _ in range(count):
        w = gen.gammavariate(0.5 * dof, 2.0 / dof)
        eps = [gen.gauss(0.0, 1.0) for _ in range(n)]
        out.append(
            [
                mean
                + math.sqrt(scale / w) * sum(lower[i][k] * eps[k] for k in range(i + 1))
                for i in range(n)
            ]
        )
    return out


def oracle_log_likelihood(
    blocks: list[list[float]],
    corr: tuple[tuple[float, ...], ...],
    mu: float,
    dof: float,
    scale: float,
) -> float:
    """Return the multivariate-t log-likelihood by the direct formula.

    Args:
        blocks: Readings with a common mean ``mu``.
        corr: Correlation matrix (the same for every block).
        mu: Common mean.
        dof: Degrees of freedom.
        scale: Scale factor.

    Returns:
        The log-likelihood coded with an explicit inverse and determinant,
        independent of the library's whitened implementation.

    References:
        [EQ-MEAS-FUS-031]. Density of the multivariate t law.

    """
    n = len(corr)
    sigma = tuple(tuple(scale * v for v in row) for row in corr)
    inv = inverse_spd(sigma)
    logdet = log_det_spd(sigma)
    total = 0.0
    for z in blocks:
        r = [v - mu for v in z]
        delta = sum(r[i] * inv[i][j] * r[j] for i in range(n) for j in range(n))
        total += (
            math.lgamma(0.5 * (dof + n))
            - math.lgamma(0.5 * dof)
            - 0.5 * n * math.log(dof * math.pi)
            - 0.5 * logdet
            - 0.5 * (dof + n) * math.log(1.0 + delta / dof)
        )
    return total


class DofEquationTests(unittest.TestCase):
    """The one-dimensional M-step for the degrees of freedom."""

    def test_wp11f_dof_root_satisfies_the_equation(self) -> None:
        """The root makes ``log(nu/2) - psi(nu/2) + 1 + c`` vanish."""
        for c in (-1.05, -1.2, -1.6, -3.0, -10.0):
            nu = solve_dof_equation(c)
            residual = math.log(0.5 * nu) - digamma(0.5 * nu) + 1.0 + c
            self.assertAlmostEqual(residual, 0.0, delta=1e-11)

    def test_wp11f_dof_function_is_decreasing_and_ends_are_clamped(self) -> None:
        """Monotone left side, so the root is unique and moves with ``c``."""
        roots = [solve_dof_equation(c) for c in (-1.05, -1.2, -1.6, -3.0)]
        self.assertEqual(roots, sorted(roots, reverse=True))
        self.assertEqual(solve_dof_equation(-0.5, dof_max=1e4), 1e4)
        self.assertEqual(solve_dof_equation(-1e9, dof_min=0.1), 0.1)
        with self.assertRaises(ValueError):
            solve_dof_equation(float("nan"))
        with self.assertRaises(ValueError):
            solve_dof_equation(-2.0, dof_min=5.0, dof_max=1.0)


class StudentTFusionTests(unittest.TestCase):
    """Student-t fusion with estimated degrees of freedom."""

    def test_wp11f_independent_labs_match_fixed_dof_robust_fusion(self) -> None:
        """Blocks of one reading equal ``inference_ext.robust_fusion`` (dof 4)."""
        y = [10.00, 10.03, 9.98, 10.01, 10.6, 10.02]
        u = [0.04, 0.03, 0.05, 0.04, 0.04, 0.03]
        blocks, covs = independent_blocks(y, u)
        ours = student_t_fusion(blocks, covs, dof=4.0, tolerance=1e-15)
        theirs = robust_fusion(y, u, model="student_t", dof=4.0)
        self.assertAlmostEqual(ours.estimate[0], theirs.estimate, delta=1e-9)
        self.assertEqual(ours.dof, 4.0)
        for w, z in zip(ours.weights, ours.mahalanobis, strict=True):
            self.assertTrue(close(w, 5.0 / (4.0 + z)))

    def test_wp11f_fixed_point_and_score_equations_hold(self) -> None:
        """At the optimum the estimating equations and scores vanish."""
        gen = random.Random(6)
        blocks = draw_t_blocks(gen, 16, 3.0, 3.0, 0.4)
        fit = student_t_fusion(blocks, CORR, estimate_scale=True, tolerance=1e-14)
        self.assertTrue(fit.converged)
        n = 3
        inv = inverse_spd(CORR)
        mu = fit.estimate[0]
        # location: sum_j w_j 1' R^-1 (z_j - mu 1) = 0
        num = den = 0.0
        for z, w in zip(blocks, fit.weights, strict=True):
            for i in range(n):
                for j in range(n):
                    num += w * inv[i][j] * z[j]
                    den += w * inv[i][j]
        self.assertTrue(close(mu, num / den, rel=1e-7))
        # scale: s = sum_j w_j delta_j(raw) / sum n_j
        raw = [
            sum(
                (z[i] - mu) * inv[i][j] * (z[j] - mu)
                for i in range(n)
                for j in range(n)
            )
            for z in blocks
        ]
        s_ref = sum(w * d for w, d in zip(fit.weights, raw, strict=True)) / (n * 16)
        self.assertTrue(close(fit.scale, s_ref, rel=1e-6))

        # numerical scores of the independently coded likelihood
        def ll(m: float, nu: float, s: float) -> float:
            """Return the oracle log-likelihood.

            References:
                [EQ-MEAS-FUS-031]. Test oracle.

            """
            return oracle_log_likelihood(blocks, CORR, m, nu, s)

        h = 1e-5
        d_mu = (ll(mu + h, fit.dof, fit.scale) - ll(mu - h, fit.dof, fit.scale)) / (
            2 * h
        )
        d_nu = (ll(mu, fit.dof + h, fit.scale) - ll(mu, fit.dof - h, fit.scale)) / (
            2 * h
        )
        d_s = (ll(mu, fit.dof, fit.scale + h) - ll(mu, fit.dof, fit.scale - h)) / (
            2 * h
        )
        for score in (d_mu, d_nu, d_s):
            self.assertAlmostEqual(score, 0.0, delta=2e-5)
        self.assertAlmostEqual(
            fit.log_likelihood, ll(mu, fit.dof, fit.scale), delta=1e-9
        )

    def test_wp11f_brute_force_grid_confirms_the_em_maximum(self) -> None:
        """A grid on (mu, nu, s) has its maximum at the EM estimate."""
        gen = random.Random(6)
        blocks = draw_t_blocks(gen, 16, 1.5, 3.0, 0.4)
        fit = student_t_fusion(blocks, CORR, estimate_scale=True, tolerance=1e-14)
        self.assertTrue(fit.converged)
        se = math.sqrt(fit.covariance[0][0])
        mus = [fit.estimate[0] + 0.15 * se * i for i in range(-10, 11)]
        nus = [fit.dof * math.exp(0.07 * i) for i in range(-12, 13)]
        scales = [fit.scale * (1.0 + 0.03 * i) for i in range(-10, 11)]
        best = (-math.inf, (0, 0, 0))
        for a, mu in enumerate(mus):
            for b, nu in enumerate(nus):
                for c, s in enumerate(scales):
                    value = oracle_log_likelihood(blocks, CORR, mu, nu, s)
                    if value > best[0]:
                        best = (value, (a, b, c))
        self.assertEqual(best[1], (10, 12, 10))
        self.assertAlmostEqual(
            best[0],
            oracle_log_likelihood(blocks, CORR, fit.estimate[0], fit.dof, fit.scale),
            delta=1e-12,
        )
        self.assertAlmostEqual(fit.log_likelihood, best[0], delta=1e-9)

    def test_wp11f_brute_force_profile_for_independent_labs(self) -> None:
        """Fixed scale 1, six labs: (mu, nu) grid agrees with EM to its step."""
        y = [10.00, 10.03, 9.98, 10.01, 10.6, 10.02, 9.97, 10.04]
        u = [0.04, 0.03, 0.05, 0.04, 0.04, 0.03, 0.05, 0.04]
        blocks, covs = independent_blocks(y, u)
        fit = student_t_fusion(blocks, covs, tolerance=1e-14)
        self.assertTrue(fit.converged)
        best = (-math.inf, 0.0, 0.0)
        for i in range(-30, 31):
            mu = fit.estimate[0] + 0.001 * i
            for j in range(-20, 21):
                nu = fit.dof * math.exp(0.04 * j)
                value = student_t_log_likelihood(blocks, covs, (mu,), nu)
                if value > best[0]:
                    best = (value, mu, nu)
        self.assertAlmostEqual(best[1], fit.estimate[0], delta=0.001)
        self.assertLessEqual(abs(math.log(best[2] / fit.dof)), 0.04)
        self.assertLessEqual(best[0], fit.log_likelihood + 1e-9)
        self.assertGreater(fit.weights[4], 0.0)
        self.assertLess(fit.weights[4], 0.05 * max(fit.weights))

    def test_wp11f_gaussian_limit_equals_gls(self) -> None:
        """With a huge fixed dof the fit equals generalized least squares."""
        gen = random.Random(3)
        blocks = draw_t_blocks(gen, 6, 2.0, 50.0, 0.3)
        fit = student_t_fusion(blocks, CORR, dof=1e9, tolerance=1e-15)
        flat = [v for b in blocks for v in b]
        big = tuple(
            tuple(CORR[i % 3][j % 3] if i // 3 == j // 3 else 0.0 for j in range(18))
            for i in range(18)
        )
        gls = gls_fusion(flat, big)
        self.assertTrue(close(fit.estimate[0], gls.estimate[0], rel=1e-9))
        self.assertTrue(close(fit.covariance[0][0], gls.covariance[0][0], rel=1e-7))
        self.assertTrue(close(fit.gls_estimate[0], gls.estimate[0], rel=1e-12))
        self.assertTrue(
            close(fit.gls_covariance[0][0], gls.covariance[0][0], rel=1e-12)
        )
        for w in fit.weights:
            self.assertAlmostEqual(w, 1.0, delta=1e-6)

    def test_wp11f_single_block_cannot_flag_one_reading(self) -> None:
        """One block: the estimate is GLS whatever the dof (documented limit)."""
        block = [[5.0, 5.1, 9.0]]
        gls = student_t_fusion(block, CORR, dof=1e9)
        heavy = student_t_fusion(block, CORR, dof=1.0)
        self.assertTrue(close(heavy.estimate[0], gls.estimate[0], rel=1e-12))
        self.assertTrue(close(heavy.gls_estimate[0], gls.estimate[0], rel=1e-12))
        self.assertLess(heavy.weights[0], 1.0)

    def test_wp11f_outlying_block_is_downweighted_with_a_design(self) -> None:
        """A block far from the rest gets a small weight; a slope is fitted."""
        xs = (0.0, 1.0, 2.0)
        design = tuple((1.0, x) for x in xs)
        gen = random.Random(9)
        blocks = [[2.0 + 0.5 * x + gen.gauss(0.0, 0.05) for x in xs] for _ in range(9)]
        blocks.append([6.0, 7.5, 8.9])
        fit = student_t_fusion(blocks, CORR, designs=design, estimate_scale=True)
        self.assertEqual(len(fit.estimate), 2)
        self.assertLess(fit.weights[-1], 0.05 * min(fit.weights[:-1]))
        self.assertAlmostEqual(fit.estimate[0], 2.0, delta=0.15)
        self.assertAlmostEqual(fit.estimate[1], 0.5, delta=0.15)
        clean = student_t_fusion(blocks[:-1], CORR, dof=1e9, designs=design)
        self.assertLess(
            abs(fit.estimate[1] - 0.5),
            abs(
                student_t_fusion(blocks, CORR, dof=1e9, designs=design).estimate[1]
                - 0.5
            ),
        )
        self.assertAlmostEqual(clean.estimate[1], 0.5, delta=0.1)

    def test_wp11f_dof_recovery_on_a_large_seeded_sample(self) -> None:
        """400 blocks of two correlated readings: the estimate is near 5."""
        corr2 = ((1.0, 0.5), (0.5, 1.0))
        gen = random.Random(41)
        blocks = draw_t_blocks(gen, 400, 0.0, 5.0, 1.0, corr2)
        fit = student_t_fusion(blocks, corr2, tolerance=1e-13)
        self.assertTrue(fit.converged)
        self.assertGreater(fit.dof, 3.8)
        self.assertLess(fit.dof, 6.8)
        best = max(
            oracle_ll_two(blocks, corr2, fit.estimate[0], nu)
            for nu in [fit.dof * math.exp(0.01 * i) for i in range(-30, 31)]
        )
        self.assertLessEqual(best, fit.log_likelihood + 1e-9)

    def test_wp11f_location_covariance_matches_simulation(self) -> None:
        """Expected-information covariance vs the sd of 1200 simulated fits."""
        gen = random.Random(12)
        fixed = 4.0
        estimates: list[float] = []
        reference = 0.0
        for _ in range(1200):
            blocks = draw_t_blocks(gen, 5, 0.0, fixed, 1.0)
            fit = student_t_fusion(blocks, CORR, dof=fixed)
            estimates.append(fit.estimate[0])
            reference = fit.covariance[0][0]
        # the information is the same for every sample at fixed dof and scale
        mean = sum(estimates) / len(estimates)
        var = sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1)
        # sample-variance standard error for roughly normal estimates
        mcse = var * math.sqrt(2.0 / (len(estimates) - 1))
        self.assertLess(abs(var - reference), 4.0 * mcse + 0.03 * reference)
        gls_var = student_t_fusion(
            draw_t_blocks(gen, 5, 0.0, fixed, 1.0), CORR, dof=1e9
        ).covariance[0][0]
        self.assertLess(reference, 1.6 * gls_var)
        self.assertGreater(reference, gls_var)

    def test_wp11f_rejects_bad_input(self) -> None:
        """Shapes, positivity and identifiability are checked."""
        blocks = [[1.0, 2.0, 3.0], [1.1, 2.1, 2.9], [0.9, 2.2, 3.1]]
        self.assertIsInstance(student_t_fusion(blocks, CORR), StudentTFusion)
        with self.assertRaises(ValueError):
            student_t_fusion(blocks[:2], CORR)
        with self.assertRaises(ValueError):
            student_t_fusion(blocks, CORR, dof=-1.0)
        with self.assertRaises(ValueError):
            student_t_fusion(
                blocks, ((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            )
        with self.assertRaises(ValueError):
            student_t_fusion(blocks, ((1.0, 0.5), (0.5, 1.0)))
        with self.assertRaises(ValueError):
            student_t_fusion([], CORR)
        with self.assertRaises(ValueError):
            independent_blocks([1.0, 2.0], [0.1])
        with self.assertRaises(ValueError):
            independent_blocks([1.0], [0.0])
        with self.assertRaises(ValueError):
            student_t_log_likelihood(blocks, CORR, (1.0, 2.0), 3.0)


def oracle_ll_two(
    blocks: list[list[float]],
    corr: tuple[tuple[float, ...], ...],
    mu: float,
    dof: float,
) -> float:
    """Return the oracle log-likelihood at scale one (alias for readability).

    Args:
        blocks: Readings.
        corr: Correlation matrix.
        mu: Common mean.
        dof: Degrees of freedom.

    Returns:
        :func:`oracle_log_likelihood` at scale 1.

    References:
        [EQ-MEAS-FUS-031]. Test oracle.

    """
    return oracle_log_likelihood(blocks, corr, mu, dof, 1.0)


if __name__ == "__main__":
    unittest.main()
