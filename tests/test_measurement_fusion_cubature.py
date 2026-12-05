"""Tests for the cubature smoother, thinning for SBC and correlated-sensor fusion.

Work package 11 of the measurement roadmap has no stored fixture for these
additions. Every expected number is a closed form recomputed in the test or an
independent route: the linear Rauch-Tung-Striebel smoother, the unscented
smoother with ``alpha = 1, beta = 0, kappa = 0`` (a different code path that
must give the same moments), moments of a Gaussian computed by hand, the
existing generalized-least-squares fusion, Nelder-Mead maximisation of the
likelihood, and simulation within a few Monte Carlo standard errors with a
fixed seed. Test names start with ``wp11g``.

References:
    [EQ-MEAS-FUS-040], [EQ-MEAS-FUS-041], [EQ-MEAS-FUS-042],
    [EQ-MEAS-FUS-043], [EQ-MEAS-FUS-044], [EQ-MEAS-FUS-045],
    [REF-SARKKA-2012-BOOKLET], [REF-TALTS-ETAL-2018].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.core.random_streams import RandomStream
from uncertis.measurement import (
    assemble_block_covariance,
    cholesky_t_fusion,
    cholesky_t_log_likelihood,
    common_mode_covariance,
    correlated_gls_fusion,
    cubature_expectation,
    cubature_kalman_filter,
    cubature_rts_smoother,
    cubature_unit_points,
    gls_fusion,
    independent_blocks,
    linear_kalman_filter,
    rts_smoother,
    student_t_fusion,
    thin_chain,
    thinned_posterior_sampler,
    thinning_rule,
    unscented_rts_smoother,
)
from uncertis.numerics.optimize import minimize_nelder_mead
from uncertis.stats.inference.bayesian.sbc import simulation_based_calibration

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


# ---------------------------------------------------------------- test models

DT = 0.1


def pendulum(x: tuple[float, ...]) -> tuple[float, float]:
    """Return one Euler step of a pendulum, the nonlinear transition.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        The next state without noise.

    References:
        [EQ-MEAS-FUS-041]. The map is a test model.

    """
    return (x[0] + DT * x[1], x[1] - DT * 9.81 * math.sin(x[0]))


def sine_observation(x: tuple[float, ...]) -> tuple[float]:
    """Return the nonlinear observation ``sin(angle)``.

    Args:
        x: ``(angle, angular velocity)``.

    Returns:
        A one-element tuple.

    References:
        [EQ-MEAS-FUS-041]. The map is a test model.

    """
    return (math.sin(x[0]),)


Q_PEND = ((1e-5, 0.0), (0.0, 4e-4))
R_PEND = ((0.01,),)
M_PEND = (1.0, 0.0)
P_PEND = ((0.01, 0.0), (0.0, 0.01))


def simulate_pendulum(
    seed: int, steps: int
) -> tuple[list[tuple[float, float]], list[tuple[float]]]:
    """Simulate the nonlinear model of the unscented-smoother tests.

    Args:
        seed: Seed of the generator.
        steps: Number of observations.

    Returns:
        The states ``x_0 .. x_T`` and the observations ``y_1 .. y_T``.

    References:
        [EQ-MEAS-FUS-041]. Simulation of the test model.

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


# ------------------------------------------------------------ cubature rule


class CubatureRuleTests(unittest.TestCase):
    """The third-order spherical cubature rule."""

    def test_wp11g_unit_points(self) -> None:
        """The points are ``+-sqrt(n) e_i`` and have unit second moment."""
        for n in (1, 2, 5):
            pts = cubature_unit_points(n)
            self.assertEqual(len(pts), 2 * n)
            for i in range(n):
                self.assertTrue(close(pts[i][i], math.sqrt(n)))
                self.assertTrue(close(pts[n + i][i], -math.sqrt(n)))
                self.assertEqual(sum(1 for v in pts[i] if v != 0.0), 1)
            for j in range(n):
                second = sum(p[j] * p[j] for p in pts) / (2 * n)
                self.assertTrue(close(second, 1.0))
        with self.assertRaises(ValueError):
            cubature_unit_points(0)

    def test_wp11g_exact_to_degree_three_not_four(self) -> None:
        """Moments up to degree 3 of a correlated normal are exact."""
        m1, m2 = 0.7, -1.3
        p11, p12, p22 = 2.0, 0.6, 1.5
        mean, cov = (m1, m2), ((p11, p12), (p12, p22))

        def moments(x: tuple[float, ...]) -> tuple[float, ...]:
            """Return monomials of degree 0 to 3 in two variables.

            References:
                [EQ-MEAS-FUS-040]. A test function.

            """
            a, b = x
            return (1.0, a, b, a * a, a * b, b * b, a**3, a * a * b, a * b * b, b**3)

        got = cubature_expectation(moments, mean, cov)
        expected = (
            1.0,
            m1,
            m2,
            p11 + m1 * m1,
            p12 + m1 * m2,
            p22 + m2 * m2,
            m1**3 + 3 * m1 * p11,
            m1 * m1 * m2 + p11 * m2 + 2 * m1 * p12,
            m1 * m2 * m2 + p22 * m1 + 2 * m2 * p12,
            m2**3 + 3 * m2 * p22,
        )
        for g, e in zip(got, expected, strict=True):
            self.assertTrue(close(g, e, tiny=1e-14), (g, e))
        # Fourth order is not exact: E[x^4] = 3 for N(0, 1), the rule gives 1.
        quartic = cubature_expectation(lambda x: (x[0] ** 4,), (0.0,), ((1.0,),))
        self.assertTrue(close(quartic[0], 1.0))


# ---------------------------------------------------------- cubature smoother


class CubatureSmootherTests(unittest.TestCase):
    """The cubature Kalman filter and the CRTS smoother."""

    def test_wp11g_scalar_closed_form(self) -> None:
        """Random walk, one step: smoothed 2/3 and 2/3 from the closed form."""
        res = cubature_rts_smoother(
            lambda x: x,
            lambda x: x,
            ((1.0,),),
            ((1.0,),),
            (0.0,),
            ((1.0,),),
            [(2.0,)],
        )
        self.assertTrue(close(res.filtered_means[1][0], 4.0 / 3.0))
        self.assertTrue(close(res.filtered_covariances[1][0][0], 2.0 / 3.0))
        self.assertTrue(close(res.gains[0][0][0], 0.5))
        self.assertTrue(close(res.smoothed_means[0][0], 2.0 / 3.0))
        self.assertTrue(close(res.smoothed_covariances[0][0][0], 2.0 / 3.0))
        s = 3.0
        expected = -0.5 * (math.log(2.0 * math.pi * s) + 4.0 / s)
        self.assertTrue(close(res.log_likelihood, expected))

    def test_wp11g_linear_equals_linear_rts(self) -> None:
        """On a linear Gaussian model the CRTS smoother equals the RTS one."""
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
                [EQ-MEAS-FUS-041]. A linear test map.

            """
            return (f[0][0] * x[0] + f[0][1] * x[1], f[1][1] * x[1])

        def lin_h(x: tuple[float, ...]) -> tuple[float]:
            """Return ``H x``.

            References:
                [EQ-MEAS-FUS-041]. A linear test map.

            """
            return (x[0],)

        ref = rts_smoother(f, linear_kalman_filter(f, h, q, r, m0, p0, ys), m0, p0)
        ours = cubature_rts_smoother(lin_f, lin_h, q, r, m0, p0, ys)
        worst_mean = worst_cov = worst_gain = 0.0
        for k in range(len(ref.means)):
            for i in range(2):
                worst_mean = max(
                    worst_mean, abs(ours.smoothed_means[k][i] - ref.means[k][i])
                )
                for j in range(2):
                    worst_cov = max(
                        worst_cov,
                        abs(
                            ours.smoothed_covariances[k][i][j]
                            - ref.covariances[k][i][j]
                        ),
                    )
        for k in range(len(ref.gains)):
            for i in range(2):
                for j in range(2):
                    worst_gain = max(
                        worst_gain, abs(ours.gains[k][i][j] - ref.gains[k][i][j])
                    )
        self.assertEqual(len(ours.smoothed_means), len(ref.means))
        self.assertLess(worst_mean, 1e-10)
        self.assertLess(worst_cov, 1e-10)
        self.assertLess(worst_gain, 1e-10)

    def test_wp11g_equals_unscented_with_alpha1_beta0_kappa0(self) -> None:
        """The unscented transform with (1, 0, 0) has zero centre weight."""
        _, ys = simulate_pendulum(5, 30)
        cub = cubature_rts_smoother(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
        )
        uns = unscented_rts_smoother(
            pendulum,
            sine_observation,
            Q_PEND,
            R_PEND,
            M_PEND,
            P_PEND,
            ys,
            alpha=1.0,
            beta=0.0,
            kappa=0.0,
        )
        worst = 0.0
        for k in range(31):
            for i in range(2):
                worst = max(
                    worst,
                    abs(cub.smoothed_means[k][i] - uns.smoothed_means[k][i]),
                    abs(cub.filtered_means[k][i] - uns.filtered_means[k][i]),
                )
                for j in range(2):
                    worst = max(
                        worst,
                        abs(
                            cub.smoothed_covariances[k][i][j]
                            - uns.smoothed_covariances[k][i][j]
                        ),
                    )
        self.assertLess(worst, 1e-10)
        self.assertAlmostEqual(cub.log_likelihood, uns.log_likelihood, delta=1e-10)

    def test_wp11g_filter_is_the_forward_pass_of_the_smoother(self) -> None:
        """``cubature_kalman_filter`` returns the filtered part exactly."""
        _, ys = simulate_pendulum(7, 20)
        fil = cubature_kalman_filter(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
        )
        smo = cubature_rts_smoother(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
        )
        self.assertEqual(fil.filtered_means, smo.filtered_means)
        self.assertEqual(fil.filtered_covariances, smo.filtered_covariances)
        self.assertEqual(fil.predicted_means, smo.predicted_means)
        self.assertEqual(fil.log_likelihood, smo.log_likelihood)
        self.assertEqual(len(fil.filtered_means), 21)
        self.assertEqual(len(fil.predicted_means), 20)

    def test_wp11g_smoother_beats_filter_on_seeded_ensemble(self) -> None:
        """RMSE of the smoother is below the filter's on the pendulum.

        60 seeded runs of 40 steps (4800 state components), the model of the
        unscented-smoother tests.
        """
        sq_filter = sq_smooth = 0.0
        hit_filter = hit_smooth = count = 0
        for seed in range(60):
            states, ys = simulate_pendulum(seed, 40)
            res = cubature_rts_smoother(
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
        self.assertEqual(count, 4800)
        self.assertLess(rmse_smooth, rmse_filter)
        self.assertLess(rmse_smooth, 0.5 * rmse_filter)
        self.assertGreater(hit_filter / count, 0.90)
        self.assertLess(hit_filter / count, 0.99)
        self.assertGreater(hit_smooth / count, 0.90)
        self.assertLess(hit_smooth / count, 0.99)
        print(
            f"wp11g cubature pendulum: rmse filter {rmse_filter:.5f}, "
            f"smoother {rmse_smooth:.5f}, coverage {hit_filter / count:.4f}, "
            f"{hit_smooth / count:.4f}"
        )

    def test_wp11g_missing_observation_and_refusals(self) -> None:
        """A missing step is prediction only; bad input is refused."""
        _, ys = simulate_pendulum(2, 12)
        data: list[tuple[float] | None] = list(ys)
        data[5] = None
        res = cubature_rts_smoother(
            pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, data
        )
        self.assertEqual(res.filtered_means[6], res.predicted_means[5])
        self.assertEqual(res.filtered_covariances[6], res.predicted_covariances[5])
        for k in range(13):
            for i in range(2):
                self.assertLessEqual(
                    res.smoothed_covariances[k][i][i],
                    res.filtered_covariances[k][i][i] + 1e-12,
                )
        with self.assertRaises(ValueError):
            cubature_rts_smoother(
                pendulum, sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, []
            )
        with self.assertRaises(ValueError):
            cubature_rts_smoother(
                pendulum, sine_observation, ((1.0,),), R_PEND, M_PEND, P_PEND, ys
            )
        with self.assertRaises(ValueError):
            cubature_rts_smoother(
                lambda x: (x[0],), sine_observation, Q_PEND, R_PEND, M_PEND, P_PEND, ys
            )


# ---------------------------------------------------------- SBC thinning

PHI = 0.9


def sbc_prior(gen: random.Random) -> tuple[float]:
    """Draw ``theta ~ N(0, 1)``.

    Args:
        gen: Random generator.

    Returns:
        The parameter.

    References:
        [EQ-MEAS-FUS-042]. Conjugate normal test model.

    """
    return (gen.gauss(0.0, 1.0),)


def sbc_simulator(theta: tuple[float, ...], gen: random.Random) -> float:
    """Draw ``y ~ N(theta, 1)``.

    Args:
        theta: The parameter.
        gen: Random generator.

    Returns:
        The datum.

    References:
        [EQ-MEAS-FUS-042]. Conjugate normal test model.

    """
    return theta[0] + gen.gauss(0.0, 1.0)


def make_ar1_chain(phi: float, shift: float = 0.0):  # noqa: ANN201
    """Return a chain sampler for the posterior ``N(y / 2, 1 / 2)``.

    The chain is a stationary AR(1) process ``x_t = mu + phi (x_(t-1) - mu) +
    sqrt(1 - phi^2) sd e_t`` with ``mu = y / 2 + shift`` and ``sd^2 = 1 / 2``,
    started from its stationary law. ``shift = 0`` targets the exact
    posterior of ``theta ~ N(0, 1)``, ``y | theta ~ N(theta, 1)``.

    Args:
        phi: Autoregression coefficient.
        shift: Bias added to the target mean (a wrong sampler when non-zero).

    Returns:
        A function ``(data, stream, iterations) -> states``.

    References:
        [EQ-MEAS-FUS-042]. The posterior of the conjugate normal model.

    """

    def chain(data: object, stream: RandomStream, iterations: int):  # noqa: ANN202
        """Run the chain for ``iterations`` states.

        References:
            [EQ-MEAS-FUS-042].

        """
        gen = stream.generator()
        y = float(data)  # type: ignore[arg-type]
        mu, sd = 0.5 * y + shift, math.sqrt(0.5)
        innovation = math.sqrt(1.0 - phi * phi) * sd
        x = mu + sd * gen.gauss(0.0, 1.0)
        out = []
        for _ in range(iterations):
            out.append((x,))
            x = mu + phi * (x - mu) + innovation * gen.gauss(0.0, 1.0)
        return out

    return chain


def ar1_series(phi: float, n: int, seed: int) -> list[float]:
    """Return a stationary standard AR(1) series.

    Args:
        phi: Autoregression coefficient.
        n: Length.
        seed: Seed of the generator.

    Returns:
        The series.

    References:
        [EQ-MEAS-FUS-042]. Test series.

    """
    gen = random.Random(seed)
    x = gen.gauss(0.0, 1.0)
    out = []
    for _ in range(n):
        out.append(x)
        x = phi * x + math.sqrt(1.0 - phi * phi) * gen.gauss(0.0, 1.0)
    return out


class SbcThinningTests(unittest.TestCase):
    """Thinning by effective sample size, Section 5.1 of Talts et al."""

    def test_wp11g_rule_on_ar1_chains(self) -> None:
        """The step is near ``(1 + phi) / (1 - phi)`` for a long AR(1) chain."""
        rule = thinning_rule(ar1_series(0.9, 20000, 3))
        self.assertFalse(rule.antithetic)
        # The mean has N / N_eff = (1 + phi) / (1 - phi) = 19; the quantile
        # indicators give a nearby value.
        self.assertGreater(rule.stride, 12)
        self.assertLess(rule.stride, 26)
        weak = thinning_rule(ar1_series(0.3, 20000, 4))
        self.assertLessEqual(weak.stride, 3)
        print(
            f"wp11g thinning rule phi=0.9: neff {rule.effective_size:.1f} of "
            f"20000, stride {rule.stride}; phi=0.3: stride {weak.stride}"
        )

    def test_wp11g_antithetic_chain_is_thinned_by_two_first(self) -> None:
        """Antithetic pairs ``(u, -u)``: every quantile has ``N_eff > N``.

        The chain is first thinned by 2, which leaves independent draws, so
        the step is 2. (A negatively autocorrelated AR(1) chain does not
        trigger the branch: the smallest of the 19 quantile sizes stays below
        ``N``, and the rule takes the smallest.)
        """
        gen = random.Random(1)
        chain = []
        for _ in range(10000):
            u = gen.gauss(0.0, 1.0)
            chain += [u, -u]
        rule = thinning_rule(chain)
        self.assertTrue(rule.antithetic)
        self.assertEqual(rule.stride, 2)
        self.assertLess(rule.effective_size, 10000.0)
        self.assertGreater(rule.effective_size, 8000.0)

    def test_wp11g_thin_chain_indices_and_refusals(self) -> None:
        """The kept states are every ``stride``-th one, ``length`` in all."""
        chain = [(float(i),) for i in range(12)]
        self.assertEqual(thin_chain(chain, 3, 4), [(2.0,), (5.0,), (8.0,), (11.0,)])
        self.assertEqual(thin_chain(chain, 1, 5), [(float(i),) for i in range(5)])
        with self.assertRaises(ValueError):
            thin_chain(chain, 3, 5)
        with self.assertRaises(ValueError):
            thin_chain(chain, 0, 2)
        with self.assertRaises(ValueError):
            thinning_rule([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            thinning_rule([float(i) for i in range(20)], quantiles=0)
        with self.assertRaises(ValueError):
            thinned_posterior_sampler(make_ar1_chain(0.5), 4)

    def test_wp11g_sbc_ar1_rejected_without_thinning_not_with(self) -> None:
        """Seeded SBC on an exact AR(1) sampler of a known posterior.

        400 replicates, 64 draws, 20 rank bins. The unthinned chain gives an
        over-dispersed histogram that the chi-square test rejects; the chain
        thinned by effective sample size is not rejected.
        """
        chain = make_ar1_chain(PHI)
        raw = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            lambda y, stream: chain(y, stream, 64),
            replicates=400,
            seed=1,
        )
        strides: list[int] = []
        thinned = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            thinned_posterior_sampler(chain, 64, on_stride=strides.append),
            replicates=400,
            seed=1,
        )
        self.assertLess(raw.p_values[0], 1e-6)
        self.assertGreater(thinned.p_values[0], 0.05)
        self.assertEqual(len(strides), 400)
        self.assertEqual(thinned.draws, 64)
        mean_stride = sum(strides) / len(strides)
        self.assertGreater(mean_stride, 10.0)
        self.assertLess(mean_stride, 28.0)
        print(
            f"wp11g sbc ar1 phi={PHI}: p without thinning {raw.p_values[0]:.3e}, "
            f"with thinning {thinned.p_values[0]:.4f}, mean stride "
            f"{mean_stride:.2f} (min {min(strides)}, max {max(strides)})"
        )

    def test_wp11g_thinning_keeps_power_against_a_biased_sampler(self) -> None:
        """A sampler with a shifted target is still rejected after thinning."""
        biased = make_ar1_chain(PHI, shift=0.5)
        thinned = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            thinned_posterior_sampler(biased, 64),
            replicates=400,
            seed=1,
        )
        self.assertLess(thinned.p_values[0], 1e-4)
        print(f"wp11g sbc biased sampler thinned: p {thinned.p_values[0]:.3e}")

    def test_wp11g_independent_chain_is_not_rejected(self) -> None:
        """An exact iid sampler through the wrapper is not rejected."""
        iid = make_ar1_chain(0.0)
        result = simulation_based_calibration(
            sbc_prior,
            sbc_simulator,
            thinned_posterior_sampler(iid, 64),
            replicates=400,
            seed=2,
        )
        self.assertGreater(result.p_values[0], 0.01)

    def test_wp11g_step_above_max_stride_is_refused(self) -> None:
        """A near-unit-root chain cannot be thinned within ``max_stride``."""
        sticky = make_ar1_chain(0.9999)
        sampler = thinned_posterior_sampler(sticky, 64, max_stride=5)
        root = RandomStream(1)
        with self.assertRaises(ValueError):
            sampler(0.3, root)


# ------------------------------------------------ correlated sensors (GLS)

R_BLOCKS = (
    ((0.04, 0.01), (0.01, 0.05)),
    ((0.09,),),
    ((0.03, 0.0, 0.005), (0.0, 0.06, 0.01), (0.005, 0.01, 0.08)),
)
RHO3 = ((1.0, 0.6, 0.3), (0.6, 1.0, -0.2), (0.3, -0.2, 1.0))
TAU3 = (0.2, 0.3, 0.1)


class CorrelatedGlsTests(unittest.TestCase):
    """Generalized least squares with correlation across blocks."""

    def test_wp11g_common_mode_covariance_entries(self) -> None:
        """``Sigma_jk = delta_jk R_j + rho_jk tau_j tau_k`` entry by entry."""
        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        sizes = [len(b) for b in R_BLOCKS]
        self.assertEqual(len(sigma), sum(sizes))
        owner = [j for j, n in enumerate(sizes) for _ in range(n)]
        local = [a for n in sizes for a in range(n)]
        for r in range(len(sigma)):
            for c in range(len(sigma)):
                j, k = owner[r], owner[c]
                expected = RHO3[j][k] * TAU3[j] * TAU3[k]
                if j == k:
                    expected += R_BLOCKS[j][local[r]][local[c]]
                self.assertTrue(close(sigma[r][c], expected, tiny=1e-15))
                self.assertTrue(close(sigma[r][c], sigma[c][r], tiny=1e-15))

    def test_wp11g_assemble_equals_common_mode(self) -> None:
        """Assembling the cross blocks of the common-mode model gives it back."""
        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        cross = {}
        for j in range(3):
            for k in range(j + 1, 3):
                shared = RHO3[j][k] * TAU3[j] * TAU3[k]
                cross[(j, k)] = [
                    [shared] * len(R_BLOCKS[k]) for _ in range(len(R_BLOCKS[j]))
                ]
        own = [
            [
                [R_BLOCKS[j][a][b] + TAU3[j] ** 2 for b in range(len(R_BLOCKS[j]))]
                for a in range(len(R_BLOCKS[j]))
            ]
            for j in range(3)
        ]
        built = assemble_block_covariance(own, cross)
        for r in range(len(sigma)):
            for c in range(len(sigma)):
                self.assertTrue(close(built[r][c], sigma[r][c], tiny=1e-15))
        with self.assertRaises(ValueError):
            assemble_block_covariance(own, {(1, 0): cross[(0, 1)]})
        with self.assertRaises(ValueError):
            assemble_block_covariance(own, {(0, 1): [[1.0]]})

    def test_wp11g_covariance_builders_refuse_bad_input(self) -> None:
        """A non-correlation matrix and an indefinite joint matrix are refused."""
        bad = ((1.0, 0.9, 0.9), (0.9, 1.0, -0.9), (0.9, -0.9, 1.0))
        with self.assertRaises(ValueError):
            common_mode_covariance(R_BLOCKS, TAU3, bad)
        with self.assertRaises(ValueError):
            common_mode_covariance(
                R_BLOCKS, TAU3, ((1.0, 0.6, 0.3), (0.5, 1.0, -0.2), (0.3, -0.2, 1.0))
            )
        with self.assertRaises(ValueError):
            common_mode_covariance(R_BLOCKS, (0.2, -0.3, 0.1), RHO3)
        with self.assertRaises(ValueError):
            common_mode_covariance(R_BLOCKS, (0.2, 0.3), RHO3)
        indefinite = {(0, 1): [[0.5], [0.5]]}
        with self.assertRaises(ValueError):
            assemble_block_covariance(
                [((0.04, 0.0), (0.0, 0.05)), ((0.09,),)], indefinite
            )

    def test_wp11g_two_sensors_closed_form(self) -> None:
        """Two sensors, one quantity: weights and variance in closed form.

        With variances ``a`` and ``b`` and covariance ``c`` the BLUE weight of
        the first sensor is ``(b - c) / (a + b - 2c)`` and the variance is
        ``(a b - c^2) / (a + b - 2c)``; with ``a = b = s2`` and correlation
        ``rho`` that is ``s2 (1 + rho) / 2``.
        """
        a, b, rho = 0.04, 0.09, 0.7
        c = rho * math.sqrt(a * b)
        sigma = common_mode_covariance(
            [((1e-12,),), ((1e-12,),)],
            (math.sqrt(a), math.sqrt(b)),
            ((1.0, rho), (rho, 1.0)),
        )
        # The tiny within-block part keeps R_j positive definite.
        res = correlated_gls_fusion([[1.2], [1.5]], sigma)
        w1 = (sigma[1][1] - sigma[0][1]) / (sigma[0][0] + sigma[1][1] - 2 * sigma[0][1])
        var = (sigma[0][0] * sigma[1][1] - sigma[0][1] ** 2) / (
            sigma[0][0] + sigma[1][1] - 2 * sigma[0][1]
        )
        self.assertTrue(close(res.weights[0][0], w1, 1e-9))
        self.assertTrue(close(res.weights[0][0] + res.weights[0][1], 1.0, 1e-12))
        self.assertTrue(close(res.covariance[0][0], var, 1e-9))
        self.assertTrue(close(res.estimate[0], w1 * 1.2 + (1 - w1) * 1.5, 1e-9))
        self.assertGreater(c, 0.0)
        # Equal variances: variance s2 (1 + rho) / 2 and weights 1/2.
        s2 = 0.05
        eq = common_mode_covariance(
            [((1e-12,),), ((1e-12,),)], (math.sqrt(s2),) * 2, ((1.0, rho), (rho, 1.0))
        )
        res_eq = correlated_gls_fusion([[0.3], [0.5]], eq)
        self.assertTrue(close(res_eq.covariance[0][0], s2 * (1 + rho) / 2, 1e-9))
        self.assertTrue(close(res_eq.weights[0][0], 0.5, 1e-9))

    def test_wp11g_equals_existing_gls_fusion_with_design(self) -> None:
        """The block bookkeeping agrees with ``gls_fusion`` on stacked data."""
        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        designs = [
            [[1.0, 0.0], [1.0, 1.0]],
            [[1.0, 2.0]],
            [[1.0, 0.5], [1.0, 1.5], [1.0, 2.5]],
        ]
        z = [[1.1, 1.6], [2.2], [1.4, 2.1, 2.9]]
        ours = correlated_gls_fusion(z, sigma, designs=designs)
        flat_z = [v for row in z for v in row]
        flat_a = [row for d in designs for row in d]
        ref = gls_fusion(flat_z, sigma, flat_a)
        for i in range(2):
            self.assertAlmostEqual(ours.estimate[i], ref.estimate[i], delta=1e-10)
            for j in range(2):
                self.assertAlmostEqual(
                    ours.covariance[i][j], ref.covariance[i][j], delta=1e-10
                )
        self.assertEqual(ours.degrees_of_freedom, 4)
        self.assertEqual([len(r) for r in ours.residuals], [2, 1, 3])
        self.assertAlmostEqual(ours.chi_square, ref.chi_square, delta=1e-9)
        # The weights reproduce the estimate.
        for i in range(2):
            self.assertAlmostEqual(
                math.fsum(w * v for w, v in zip(ours.weights[i], flat_z, strict=True)),
                ours.estimate[i],
                delta=1e-10,
            )

    def test_wp11g_gls_matches_brute_force_minimisation(self) -> None:
        """Nelder-Mead on the chi-square reaches the GLS estimate."""
        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        designs = [
            [[1.0, 0.0], [1.0, 1.0]],
            [[1.0, 2.0]],
            [[1.0, 0.5], [1.0, 1.5], [1.0, 2.5]],
        ]
        z = [[1.1, 1.6], [2.2], [1.4, 2.1, 2.9]]
        res = correlated_gls_fusion(z, sigma, designs=designs)
        # Independent chi-square: explicit inverse by Gauss-Jordan.
        n = len(sigma)
        aug = [
            list(sigma[i]) + [1.0 if i == j else 0.0 for j in range(n)]
            for i in range(n)
        ]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            d = aug[col][col]
            aug[col] = [v / d for v in aug[col]]
            for r in range(n):
                if r != col:
                    fct = aug[r][col]
                    aug[r] = [
                        a - fct * b for a, b in zip(aug[r], aug[col], strict=True)
                    ]
        inv = [row[n:] for row in aug]
        flat_z = [v for row in z for v in row]
        flat_a = [row for d in designs for row in d]

        def chi(x: tuple[float, ...]) -> float:
            """Return ``(z - A x)' Sigma^-1 (z - A x)`` by the explicit inverse.

            References:
                [EQ-MEAS-FUS-044].

            """
            r = [
                flat_z[k] - flat_a[k][0] * x[0] - flat_a[k][1] * x[1] for k in range(n)
            ]
            return math.fsum(
                r[i] * inv[i][j] * r[j] for i in range(n) for j in range(n)
            )

        found = minimize_nelder_mead(chi, (0.0, 0.0), tolerance=1e-14)
        self.assertAlmostEqual(found.x[0], res.estimate[0], delta=1e-6)
        self.assertAlmostEqual(found.x[1], res.estimate[1], delta=1e-6)
        self.assertAlmostEqual(found.value, res.chi_square, delta=1e-9)

    def test_wp11g_covariance_against_simulation(self) -> None:
        """Variance of the estimate over 3000 simulated data sets.

        The errors are drawn with the Cholesky factor of the joint covariance;
        the sample variance of each coordinate is within 4 Monte Carlo
        standard errors of ``(A' Sigma^-1 A)^-1``, while the covariance claimed
        by a fit that ignores the cross-sensor correlation is not.
        """
        from uncertis.numerics.linalg import cholesky

        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        designs = [
            [[1.0, 0.0], [1.0, 1.0]],
            [[1.0, 2.0]],
            [[1.0, 0.5], [1.0, 1.5], [1.0, 2.5]],
        ]
        truth = (1.0, 0.5)
        lower = cholesky(sigma)
        n = len(sigma)
        flat_a = [row for d in designs for row in d]
        gen = random.Random(20261203)
        sizes = [2, 1, 3]
        est = []
        for _ in range(3000):
            eps = [gen.gauss(0.0, 1.0) for _ in range(n)]
            err = [
                math.fsum(lower[i][j] * eps[j] for j in range(i + 1)) for i in range(n)
            ]
            flat = [
                truth[0] * flat_a[k][0] + truth[1] * flat_a[k][1] + err[k]
                for k in range(n)
            ]
            blocks = []
            start = 0
            for s in sizes:
                blocks.append(flat[start : start + s])
                start += s
            est.append(correlated_gls_fusion(blocks, sigma, designs=designs).estimate)
        model = correlated_gls_fusion(
            [[0.0] * s for s in sizes], sigma, designs=designs
        )
        for i in range(2):
            col = [e[i] for e in est]
            mean = sum(col) / len(col)
            var = sum((v - mean) ** 2 for v in col) / (len(col) - 1)
            mcse = var * math.sqrt(2.0 / (len(col) - 1))
            self.assertLess(abs(mean - truth[i]), 4 * math.sqrt(var / len(col)))
            self.assertLess(abs(var - model.covariance[i][i]), 4 * mcse)
            print(
                f"wp11g correlated gls coord {i}: simulated variance {var:.6f} "
                f"(mcse {mcse:.6f}) vs formula {model.covariance[i][i]:.6f}"
            )
        # Ignoring the cross-sensor correlation gives a different covariance.
        diag = tuple(
            tuple(sigma[i][j] if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        blind = correlated_gls_fusion([[0.0] * s for s in sizes], diag, designs=designs)
        self.assertGreater(
            abs(blind.covariance[0][0] - model.covariance[0][0])
            / model.covariance[0][0],
            0.05,
        )

    def test_wp11g_gls_refusals(self) -> None:
        """Wrong shapes and a rank-deficient design are refused."""
        sigma = common_mode_covariance(R_BLOCKS, TAU3, RHO3)
        with self.assertRaises(ValueError):
            correlated_gls_fusion([[1.0, 2.0], [3.0]], sigma)
        with self.assertRaises(ValueError):
            correlated_gls_fusion([], sigma)
        with self.assertRaises(ValueError):
            correlated_gls_fusion(
                [[1.0, 2.0], [3.0], [1.0, 2.0, 3.0]],
                sigma,
                designs=[[[1.0, 1.0]] * 2, [[1.0, 1.0]], [[1.0, 1.0]] * 3],
            )


# ---------------------------------------------- per-reading outlier weights

CORR_BLOCK = ((0.04, 0.02, 0.01), (0.02, 0.05, 0.02), (0.01, 0.02, 0.06))


def t_data(seed: int, truth: float, dof: float, blocks: int, scale: float):  # noqa: ANN201
    """Draw blocks of three correlated readings with whitened ``t`` errors.

    Args:
        seed: Seed of the generator.
        truth: True common value.
        dof: Degrees of freedom of the whitened errors.
        blocks: Number of blocks.
        scale: Scale ``s`` of the whitened errors.

    Returns:
        The reading vectors.

    References:
        [EQ-MEAS-FUS-045]. Simulation of the model.

    """
    from uncertis.numerics.linalg import cholesky

    lower = cholesky(CORR_BLOCK)
    gen = random.Random(seed)
    out = []
    for _ in range(blocks):
        eps = []
        for _ in range(3):
            w = gen.gammavariate(dof / 2.0, 2.0 / dof)
            eps.append(gen.gauss(0.0, math.sqrt(scale / w)))
        out.append(
            [
                truth + math.fsum(lower[i][j] * eps[j] for j in range(i + 1))
                for i in range(3)
            ]
        )
    return out


class CholeskyTFusionTests(unittest.TestCase):
    """Student-t scale-mixture weights through the Cholesky factor."""

    def test_wp11g_diagonal_blocks_equal_student_t_fusion(self) -> None:
        """Diagonal covariances: per-reading weights equal one-reading blocks."""
        est = [10.1, 10.0, 9.8, 10.2, 10.6, 9.9]
        unc = [0.1, 0.12, 0.1, 0.15, 0.1, 0.11]
        z, covs = independent_blocks(est, unc)
        ref = student_t_fusion(z, covs, dof=4.0)
        # Two blocks of three, each with a diagonal covariance.
        blocks = [est[:3], est[3:]]
        diag = [
            [[unc[0] ** 2, 0, 0], [0, unc[1] ** 2, 0], [0, 0, unc[2] ** 2]],
            [[unc[3] ** 2, 0, 0], [0, unc[4] ** 2, 0], [0, 0, unc[5] ** 2]],
        ]
        ours = cholesky_t_fusion(blocks, diag, dof=4.0)
        self.assertAlmostEqual(ours.estimate[0], ref.estimate[0], delta=1e-8)
        flat_w = [w for blk in ours.weights for w in blk]
        for a, b in zip(flat_w, ref.weights, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-7)
        print(
            f"wp11g cholesky-t diagonal: {ours.estimate[0]:.9f} vs "
            f"student_t_fusion {ref.estimate[0]:.9f}"
        )

    def test_wp11g_large_dof_equals_gls_per_block(self) -> None:
        """With ``nu = 1e9`` the fit is the GLS fit for independent blocks."""
        z = t_data(8, 2.0, 5.0, 6, 0.3)
        ours = cholesky_t_fusion(z, CORR_BLOCK, dof=1e9)
        n = len(z)
        big = tuple(
            tuple(
                CORR_BLOCK[i % 3][j % 3] if i // 3 == j // 3 else 0.0
                for j in range(3 * n)
            )
            for i in range(3 * n)
        )
        ref = gls_fusion([v for row in z for v in row], big)
        self.assertAlmostEqual(ours.estimate[0], ref.estimate[0], delta=1e-8)
        self.assertTrue(close(ours.covariance[0][0], ref.covariance[0][0], 1e-6))

    def test_wp11g_matches_brute_force_maximum_fixed_dof(self) -> None:
        """Nelder-Mead on the log-likelihood reaches the EM estimate."""
        z = t_data(9, 2.0, 3.0, 8, 0.25)
        z[2][1] += 4.0
        em = cholesky_t_fusion(z, CORR_BLOCK, dof=3.0, tolerance=1e-15)
        self.assertTrue(em.converged)

        def neg(x: tuple[float, ...]) -> float:
            """Return minus the log-likelihood at the quantity ``x``.

            References:
                [EQ-MEAS-FUS-045].

            """
            return -cholesky_t_log_likelihood(z, CORR_BLOCK, x, 3.0)

        found = minimize_nelder_mead(neg, (2.0,), tolerance=1e-14)
        self.assertAlmostEqual(found.x[0], em.estimate[0], delta=1e-6)
        self.assertAlmostEqual(-found.value, em.log_likelihood, delta=1e-9)
        # The score vanishes at the EM estimate.
        h = 1e-5
        up = cholesky_t_log_likelihood(z, CORR_BLOCK, (em.estimate[0] + h,), 3.0)
        dn = cholesky_t_log_likelihood(z, CORR_BLOCK, (em.estimate[0] - h,), 3.0)
        self.assertLess(abs((up - dn) / (2 * h)), 1e-6)
        print(
            f"wp11g cholesky-t brute force: EM {em.estimate[0]:.8f}, "
            f"Nelder-Mead {found.x[0]:.8f}, loglik {em.log_likelihood:.6f}"
        )

    def test_wp11g_matches_brute_force_with_estimated_scale(self) -> None:
        """Maximising over ``(x, s)`` at fixed dof gives the EM pair."""
        z = t_data(10, 1.0, 4.0, 10, 0.4)
        em = cholesky_t_fusion(z, CORR_BLOCK, dof=4.0, estimate_scale=True)
        self.assertTrue(em.converged)

        def neg(v: tuple[float, ...]) -> float:
            """Return minus the log-likelihood at ``(x, log s)``.

            References:
                [EQ-MEAS-FUS-045].

            """
            return -cholesky_t_log_likelihood(
                z, CORR_BLOCK, (v[0],), 4.0, scale=math.exp(v[1])
            )

        found = minimize_nelder_mead(neg, (1.0, 0.0), tolerance=1e-14)
        self.assertAlmostEqual(found.x[0], em.estimate[0], delta=1e-5)
        self.assertAlmostEqual(math.exp(found.x[1]), em.scale, delta=1e-5)

    def test_wp11g_estimated_dof_is_a_likelihood_maximum(self) -> None:
        """The EM ``nu`` is at least as likely as ``nu`` on a grid around it."""
        z = t_data(11, 1.5, 3.0, 30, 0.3)
        em = cholesky_t_fusion(z, CORR_BLOCK, estimate_scale=True)
        best = em.log_likelihood
        for factor in (0.6, 0.8, 0.9, 1.1, 1.25, 1.6):
            for dx in (-0.01, 0.0, 0.01):
                for ds in (0.9, 1.0, 1.1):
                    value = cholesky_t_log_likelihood(
                        z,
                        CORR_BLOCK,
                        (em.estimate[0] + dx,),
                        em.dof * factor,
                        scale=em.scale * ds,
                    )
                    self.assertLessEqual(value, best + 1e-6)
        print(
            f"wp11g cholesky-t 90 readings from t_3: nu {em.dof:.4f}, "
            f"scale {em.scale:.5f}, estimate {em.estimate[0]:.5f}"
        )

    def test_wp11g_outlier_inside_a_correlated_block_is_downweighted(self) -> None:
        """One bad reading in a correlated block: weights and the estimate.

        The whole-block weights of ``student_t_fusion`` cannot isolate it.
        """
        base = t_data(12, 2.0, 30.0, 12, 0.2)
        clean = cholesky_t_fusion(base, CORR_BLOCK, dof=3.0)
        bad = [list(r) for r in base]
        bad[4][1] += 6.0
        robust = cholesky_t_fusion(bad, CORR_BLOCK, dof=3.0)
        gls = cholesky_t_fusion(bad, CORR_BLOCK, dof=1e9)
        smallest = min(w for blk in robust.weights for w in blk)
        self.assertEqual(min(range(3), key=lambda i: robust.weights[4][i]), 1)
        self.assertEqual(smallest, robust.weights[4][1])
        self.assertLess(smallest, 0.2)
        shift_robust = abs(robust.estimate[0] - clean.estimate[0])
        shift_gls = abs(gls.estimate[0] - clean.estimate[0])
        self.assertLess(shift_robust, 0.5 * shift_gls)
        block_level = student_t_fusion(bad, CORR_BLOCK, dof=3.0)
        self.assertGreater(min(block_level.weights), smallest)
        print(
            f"wp11g outlier in block: weight {smallest:.4f}, shift robust "
            f"{shift_robust:.5f} vs gls {shift_gls:.5f}; smallest block weight "
            f"{min(block_level.weights):.4f}"
        )

    def test_wp11g_order_of_readings_matters(self) -> None:
        """A different Cholesky factor is a different model (documented)."""
        z = t_data(13, 2.0, 3.0, 10, 0.3)
        z[3][0] += 3.0
        a = cholesky_t_fusion(z, CORR_BLOCK, dof=3.0)
        order = (2, 1, 0)
        rev_cov = tuple(
            tuple(CORR_BLOCK[order[i]][order[j]] for j in range(3)) for i in range(3)
        )
        rev_z = [[row[order[i]] for i in range(3)] for row in z]
        b = cholesky_t_fusion(rev_z, rev_cov, dof=3.0)
        self.assertGreater(abs(a.estimate[0] - b.estimate[0]), 1e-4)
        print(
            f"wp11g order dependence: {a.estimate[0]:.6f} vs reversed "
            f"{b.estimate[0]:.6f}"
        )

    def test_wp11g_location_covariance_against_simulation(self) -> None:
        """Variance of the fitted location at known ``nu`` and ``s``.

        1500 seeded data sets of 4 blocks of 3 readings from the whitened-t
        model with ``nu = 5``, ``s = 0.3``; the sample variance is within 4
        Monte Carlo standard errors of the expected-information formula.
        """
        values = []
        formula = 0.0
        for seed in range(1500):
            z = t_data(1000 + seed, 1.0, 5.0, 4, 0.3)
            fit = cholesky_t_fusion(z, CORR_BLOCK, dof=5.0, scale=0.3)
            values.append(fit.estimate[0])
            formula = fit.covariance[0][0]
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        mcse = var * math.sqrt(2.0 / (len(values) - 1))
        self.assertLess(abs(var - formula), 4 * mcse)
        print(
            f"wp11g cholesky-t location variance: simulated {var:.6f} "
            f"(mcse {mcse:.6f}) vs formula {formula:.6f}"
        )

    def test_wp11g_cholesky_t_refusals(self) -> None:
        """Too few readings for the dof, bad options and shapes are refused."""
        z = t_data(14, 1.0, 5.0, 2, 0.3)
        with self.assertRaises(ValueError):
            cholesky_t_fusion(z, CORR_BLOCK)
        with self.assertRaises(ValueError):
            cholesky_t_fusion(z, CORR_BLOCK, dof=-1.0)
        with self.assertRaises(ValueError):
            cholesky_t_fusion(z, ((1.0, 0.0), (0.0, 1.0)), dof=3.0)
        with self.assertRaises(ValueError):
            cholesky_t_log_likelihood(z, CORR_BLOCK, (1.0, 2.0), 3.0)
        with self.assertRaises(ValueError):
            cholesky_t_log_likelihood(z, CORR_BLOCK, (1.0,), 3.0, scale=0.0)


if __name__ == "__main__":
    unittest.main()
