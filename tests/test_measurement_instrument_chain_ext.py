"""Tests for the measurement chain extension stages.

No roadmap fixture exists for heteroscedastic, mixture, cross-channel,
temperature or hysteresis stages (work package 04 lists them without
numbers). Every expected value is therefore recomputed in the test from the
closed form by a different arrangement of the formula (analytic evidence),
or from a hand-worked path (hysteresis). FX-02-SHARED-REF supplies the
two-channel covariance ``[[5, 4], [4, 5]]`` with its difference variance 2
and mean variance 4.5. Simulation checks use fixed seeds and four Monte
Carlo standard errors and never supply an expected value.
"""

from __future__ import annotations

import math
import random
import unittest

from probstat.measurement import (
    AffineResponse,
    CrossChannelNoiseStage,
    ExtendedMeasurementChain,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    OutlierMixtureNoiseStage,
    Quantizer,
    QuantizeStage,
    ResponseStage,
    TemperatureResponseStage,
    WhiteNoise,
    as_extended,
    exact_log_likelihood,
)

REL = 1e-12


def normal_logpdf(r: float, var: float) -> float:
    """Return ``log N(r; 0, var)`` written as ``-log(2 pi var) / 2 - r^2 / 2var``."""
    return -0.5 * math.log(2.0 * math.pi * var) - r * r / (2.0 * var)


def simpson(f: object, lo: float, hi: float, n: int) -> float:
    """Return the composite Simpson integral of ``f`` with ``n`` (even) panels."""
    h = (hi - lo) / n
    total = f(lo) + f(hi)  # type: ignore[operator]
    for i in range(1, n):
        total += (4 if i % 2 else 2) * f(lo + i * h)  # type: ignore[operator]
    return total * h / 3.0


class TestHeteroscedastic(unittest.TestCase):
    """Noise with standard deviation ``a + b |x|`` (EQ-MEAS-NOISE-007)."""

    def test_sd_and_exact_loglik_analytic(self) -> None:
        """Log-likelihood equals the sum of normal log densities at s(m)."""
        stage = HeteroscedasticNoiseStage(0.2, 0.1)
        mean = [0.0, 1.0, -2.0, 5.0]
        obs = [0.1, 1.3, -2.1, 4.0]
        expected = 0.0
        for y, m in zip(obs, mean, strict=True):
            s = 0.2 + 0.1 * abs(m)
            expected += normal_logpdf(y - m, s * s)
        self.assertAlmostEqual(stage.sd(-2.0), 0.4, delta=1e-15)
        got = stage.log_likelihood(obs, mean)
        self.assertLessEqual(abs(got - expected), REL * abs(expected))

    def test_function_law_and_refusal(self) -> None:
        """A user function replaces ``a + b |x|``; a zero sd is refused."""
        stage = HeteroscedasticNoiseStage(function=lambda x: 0.5 + 0.01 * x * x)
        self.assertAlmostEqual(stage.sd(2.0), 0.54, delta=1e-15)
        zero = HeteroscedasticNoiseStage(function=lambda x: 0.0)
        with self.assertRaises(ValueError):
            zero.log_likelihood([0.0], [0.0])
        with self.assertRaises(ValueError):
            HeteroscedasticNoiseStage(0.0, 0.0)
        with self.assertRaises(ValueError):
            HeteroscedasticNoiseStage(-0.1, 0.1)

    def test_simulation_standardized_residuals(self) -> None:
        """Monte Carlo check: ``(y - m) / s(m)`` has mean 0 and variance 1."""
        stage = HeteroscedasticNoiseStage(0.2, 0.1)
        n = 20000
        mean = [(-1.0) ** i * (1 + i % 7) for i in range(n)]
        out = stage.apply(mean, 1.0, random.Random(11))
        z = [(y - m) / stage.sd(m) for y, m in zip(out, mean, strict=True)]
        avg = math.fsum(z) / n
        var = math.fsum((x - avg) ** 2 for x in z) / (n - 1)
        self.assertLess(abs(avg), 4.0 / math.sqrt(n))
        self.assertLess(abs(var - 1.0), 4.0 * math.sqrt(2.0 / n))

    def test_in_chain_likelihood_and_capabilities(self) -> None:
        """The extended chain evaluates the stage at the latent prediction."""
        stages = [
            ResponseStage(AffineResponse(2.0, 1.0)),
            HeteroscedasticNoiseStage(0.1, 0.05),
        ]
        chain = ExtendedMeasurementChain(stages)
        q = [0.0, 1.0, 2.0]
        obs = [1.05, 3.2, 4.9]
        mean = [1.0, 3.0, 5.0]
        expected = math.fsum(
            normal_logpdf(y - m, (0.1 + 0.05 * abs(m)) ** 2)
            for y, m in zip(obs, mean, strict=True)
        )
        got = chain.log_likelihood(obs, q)
        self.assertLessEqual(abs(got - expected), REL * abs(expected))
        caps = chain.capabilities
        self.assertTrue(caps["exact_likelihood"])
        self.assertTrue(caps["heteroscedastic"])
        self.assertTrue(caps["stochastic"])
        self.assertFalse(caps["invertible"])
        # the base chain does not claim a likelihood it cannot compute
        base = MeasurementChain(stages)
        self.assertFalse(base.capabilities["exact_likelihood"])
        sim = chain.simulate(q, 1.0, random.Random(3))
        self.assertEqual(len(sim.output), 3)
        self.assertEqual(sim.latent, (1.0, 3.0, 5.0))


class TestOutlierMixture(unittest.TestCase):
    """Contaminated normal (EQ-MEAS-NOISE-008)."""

    def setUp(self) -> None:
        """Build the mixture used throughout."""
        self.s, self.p, self.k = 1.0, 0.1, 5.0
        self.stage = OutlierMixtureNoiseStage(self.s, self.p, self.k)

    def test_moments_closed_form_against_quadrature(self) -> None:
        """Normalization, variance and fourth moment match Simpson quadrature."""
        lim = 60.0
        pdf = self.stage.pdf
        norm = simpson(pdf, -lim, lim, 40000)
        var = simpson(lambda e: e * e * pdf(e), -lim, lim, 40000)
        m4 = simpson(lambda e: e**4 * pdf(e), -lim, lim, 40000)
        self.assertAlmostEqual(norm, 1.0, delta=1e-9)
        var_form = (1 - self.p) * self.s**2 + self.p * (self.k * self.s) ** 2
        m4_form = 3 * (1 - self.p) * self.s**4 + 3 * self.p * (self.k * self.s) ** 4
        self.assertLessEqual(abs(self.stage.variance - var_form), REL * var_form)
        self.assertLessEqual(abs(self.stage.fourth_moment - m4_form), REL * m4_form)
        self.assertLessEqual(abs(var - var_form), 1e-8 * var_form)
        self.assertLessEqual(abs(m4 - m4_form), 1e-8 * m4_form)
        kurt = m4_form / var_form**2 - 3.0
        self.assertLessEqual(abs(self.stage.excess_kurtosis - kurt), 1e-12 * kurt)
        self.assertGreater(self.stage.excess_kurtosis, 0.0)

    def test_degenerate_cases_and_log_stability(self) -> None:
        """``p = 0`` is normal, ``k = 1`` is normal, and the far tail is finite."""
        normal = OutlierMixtureNoiseStage(2.0, 0.0, 3.0)
        e = 1.7
        self.assertLessEqual(
            abs(normal.log_pdf(e) - normal_logpdf(e, 4.0)),
            REL * abs(normal_logpdf(e, 4.0)),
        )
        self.assertEqual(normal.excess_kurtosis, 0.0)
        same = OutlierMixtureNoiseStage(2.0, 0.3, 1.0)
        self.assertLessEqual(
            abs(same.log_pdf(e) - normal_logpdf(e, 4.0)),
            REL * abs(normal_logpdf(e, 4.0)),
        )
        far = 1.0e4
        wide = math.log(self.p) + normal_logpdf(far, (self.k * self.s) ** 2)
        got = self.stage.log_pdf(far)
        self.assertTrue(math.isfinite(got))
        self.assertLessEqual(abs(got - wide), REL * abs(wide))
        with self.assertRaises(ValueError):
            OutlierMixtureNoiseStage(1.0, 1.2, 3.0)
        with self.assertRaises(ValueError):
            OutlierMixtureNoiseStage(1.0, 0.1, 0.5)

    def test_loglik_and_outlier_probability(self) -> None:
        """The log-likelihood sums the log mixture density; Bayes' rule holds."""
        obs = [0.1, -0.4, 6.0]
        mean = [0.0, 0.0, 0.0]
        expected = 0.0
        for r in obs:
            nominal = (1 - self.p) * math.exp(normal_logpdf(r, 1.0))
            wide = self.p * math.exp(normal_logpdf(r, 25.0))
            expected += math.log(nominal + wide)
        got = self.stage.log_likelihood(obs, mean)
        self.assertLessEqual(abs(got - expected), REL * abs(expected))
        r = 6.0
        nominal = (1 - self.p) * math.exp(normal_logpdf(r, 1.0))
        wide = self.p * math.exp(normal_logpdf(r, 25.0))
        post = self.stage.outlier_probability(r)
        self.assertLessEqual(abs(post - wide / (nominal + wide)), 1e-12)
        self.assertGreater(post, 0.99)
        self.assertLess(self.stage.outlier_probability(0.0), 0.2)

    def test_simulation_variance_within_four_mcse(self) -> None:
        """Monte Carlo check of the closed-form variance and outlier rate."""
        n = 40000
        out = self.stage.apply([0.0] * n, 1.0, random.Random(5))
        var = math.fsum(x * x for x in out) / n
        se = math.sqrt((self.stage.fourth_moment - self.stage.variance**2) / n)
        self.assertLess(abs(var - self.stage.variance), 4.0 * se)
        self.assertGreater(
            math.fsum(1 for x in out if abs(x) > 5.0) / n, 0.5 * self.p * 0.4
        )

    def test_chain_flags_and_likelihood(self) -> None:
        """Extended chain carries the mixture flag and its exact likelihood."""
        chain = ExtendedMeasurementChain(
            [ResponseStage(AffineResponse(1.0, 0.0)), self.stage]
        )
        self.assertTrue(chain.capabilities["outlier_mixture"])
        obs = [0.2, 3.0]
        got = chain.log_likelihood(obs, [0.0, 0.0])
        self.assertAlmostEqual(
            got, self.stage.log_likelihood(obs, [0.0, 0.0]), delta=1e-15
        )


class TestCrossChannel(unittest.TestCase):
    """Correlated channels (EQ-MEAS-NOISE-009), covariance of FX-02-SHARED-REF."""

    cov = ((5.0, 4.0), (4.0, 5.0))

    def test_fx_02_shared_ref_loglik_analytic(self) -> None:
        """Log-likelihood equals the explicit 2 x 2 inverse and determinant."""
        stage = CrossChannelNoiseStage(self.cov)
        obs = [1.0, 0.5, -0.3, 2.0]
        mean = [0.0, 0.0, 0.5, 1.0]
        expected = 0.0
        for s in range(2):
            r0 = obs[2 * s] - mean[2 * s]
            r1 = obs[2 * s + 1] - mean[2 * s + 1]
            quad = (5.0 * r0 * r0 - 8.0 * r0 * r1 + 5.0 * r1 * r1) / 9.0
            expected += -math.log(2.0 * math.pi) - 0.5 * math.log(9.0) - 0.5 * quad
        got = stage.log_likelihood(obs, mean)
        self.assertLessEqual(abs(got - expected), REL * abs(expected))
        self.assertLessEqual(abs(stage.log_det - math.log(9.0)), 1e-14)

    def test_ignoring_correlation_changes_the_likelihood(self) -> None:
        """A diagonal covariance with the same variances gives another value."""
        full = CrossChannelNoiseStage(self.cov)
        diag = CrossChannelNoiseStage(((5.0, 0.0), (0.0, 5.0)))
        obs = [1.0, -1.0]
        mean = [0.0, 0.0]
        self.assertGreater(
            abs(full.log_likelihood(obs, mean) - diag.log_likelihood(obs, mean)), 0.1
        )

    def test_simulation_matches_fx_02_shared_ref_moments(self) -> None:
        """Empirical covariance, difference and mean variances, within 4 MCSE."""
        stage = CrossChannelNoiseStage(self.cov)
        n = 20000
        out = stage.apply([0.0] * (2 * n), 1.0, random.Random(21))
        e0 = out[0::2]
        e1 = out[1::2]
        c00 = math.fsum(x * x for x in e0) / n
        c11 = math.fsum(x * x for x in e1) / n
        c01 = math.fsum(x * y for x, y in zip(e0, e1, strict=True)) / n
        self.assertLess(abs(c00 - 5.0), 4.0 * math.sqrt((3 * 25 - 25) / n))
        self.assertLess(abs(c11 - 5.0), 4.0 * math.sqrt((3 * 25 - 25) / n))
        self.assertLess(abs(c01 - 4.0), 4.0 * math.sqrt((25 + 16) / n))
        vd = math.fsum((x - y) ** 2 for x, y in zip(e0, e1, strict=True)) / n
        vm = math.fsum(((x + y) / 2) ** 2 for x, y in zip(e0, e1, strict=True)) / n
        self.assertLess(abs(vd - 2.0), 4.0 * 2.0 * math.sqrt(2.0 / n))
        self.assertLess(abs(vm - 4.5), 4.0 * 4.5 * math.sqrt(2.0 / n))

    def test_refusals(self) -> None:
        """Bad covariances and record lengths are refused."""
        with self.assertRaises(ValueError):
            CrossChannelNoiseStage(((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaises(ValueError):
            CrossChannelNoiseStage(((1.0, 0.5), (0.4, 1.0)))
        with self.assertRaises(ValueError):
            CrossChannelNoiseStage(((1.0, 0.0, 0.0), (0.0, 1.0)))
        stage = CrossChannelNoiseStage(self.cov)
        with self.assertRaises(ValueError):
            stage.log_likelihood([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def test_chain_flag_and_likelihood(self) -> None:
        """The chain applies the response per value, then the channel noise."""
        stage = CrossChannelNoiseStage(self.cov)
        chain = ExtendedMeasurementChain(
            [ResponseStage(AffineResponse(1.0, 2.0)), stage]
        )
        self.assertTrue(chain.capabilities["cross_channel"])
        q = [0.0, 1.0]
        obs = [2.5, 2.0]
        got = chain.log_likelihood(obs, q)
        want = stage.log_likelihood(obs, [2.0, 3.0])
        self.assertAlmostEqual(got, want, delta=1e-15)


class TestTemperature(unittest.TestCase):
    """Temperature-dependent response (EQ-MEAS-INST-007)."""

    def make(self, temperature: float | list[float]) -> TemperatureResponseStage:
        """Return the stage ``g = 2 + 0.01 (T - 20)``, ``b = 0.5 - 0.02 (T - 20)``."""
        return TemperatureResponseStage(
            2.0, 0.5, 0.01, -0.02, 20.0, temperature, valid_temperature=(0.0, 40.0)
        )

    def test_response_values_analytic(self) -> None:
        """At 35 degrees ``g = 2.15``, ``b = 0.2``; at the reference it is affine."""
        stage = self.make(35.0)
        out = stage.apply_latent([3.0, -1.0], 1.0)
        self.assertLessEqual(abs(out[0] - (2.15 * 3.0 + 0.2)), 1e-14)
        self.assertLessEqual(abs(out[1] - (-2.15 + 0.2)), 1e-14)
        ref = self.make(20.0).apply_latent([3.0], 1.0)[0]
        self.assertEqual(ref, AffineResponse(2.0, 0.5).forward(3.0))

    def test_linearization_includes_temperature_sensitivity(self) -> None:
        """``dr/dq`` and ``dr/dT`` match central differences of the response."""
        q = [3.0, -1.0, 0.5]
        temps = [10.0, 25.0, 35.0]
        lin = self.make(temps).linearize(q)
        h = 1e-3
        for k in range(3):
            up = self.make(temps[k] + h).apply_latent([q[k]], 1.0)[0]
            dn = self.make(temps[k] - h).apply_latent([q[k]], 1.0)[0]
            self.assertLessEqual(abs(lin.d_temperature[k] - (up - dn) / (2 * h)), 1e-9)
            qu = self.make(temps[k]).apply_latent([q[k] + h], 1.0)[0]
            qd = self.make(temps[k]).apply_latent([q[k] - h], 1.0)[0]
            self.assertLessEqual(abs(lin.d_quantity[k] - (qu - qd) / (2 * h)), 1e-9)
        self.assertEqual(lin.warnings, ())

    def test_standard_uncertainty_formula(self) -> None:
        """Sensitivity-coefficient propagation with and without correlation."""
        stage = self.make(35.0)
        cq = 2.15
        ct = 0.01 * 3.0 - 0.02
        u = stage.standard_uncertainty([3.0], 0.1, 0.5)[0]
        self.assertLessEqual(
            abs(u - math.sqrt((cq * 0.1) ** 2 + (ct * 0.5) ** 2)), REL * u
        )
        uc = stage.standard_uncertainty([3.0], 0.1, 0.5, correlation=0.6)[0]
        want = math.sqrt(
            (cq * 0.1) ** 2 + (ct * 0.5) ** 2 + 2 * 0.6 * cq * ct * 0.1 * 0.5
        )
        self.assertLessEqual(abs(uc - want), REL * uc)
        with self.assertRaises(ValueError):
            stage.standard_uncertainty([3.0], 0.1, 0.5, correlation=1.5)

    def test_chain_linearize_and_warnings(self) -> None:
        """The chain derivative is ``g(T)``; varying T is flagged, not guessed."""
        chain = MeasurementChain([self.make(35.0), NoiseStage(WhiteNoise(0.1))])
        lin = chain.linearize([1.0, 2.0])
        self.assertEqual(lin.derivative, (2.15, 2.15))
        varying = MeasurementChain([self.make([10.0, 25.0])])
        lin2 = varying.linearize([1.0, 2.0])
        self.assertTrue(all(math.isnan(d) for d in lin2.derivative))
        hot = self.make(55.0)
        self.assertTrue(hot.linearize([1.0]).warnings)
        with self.assertRaises(ValueError):
            self.make([10.0, 25.0]).apply_latent([1.0], 1.0)


class TestHysteresis(unittest.TestCase):
    """Play operator (EQ-MEAS-INST-008)."""

    @staticmethod
    def play(path: list[float], h: float, y0: float) -> list[float]:
        """Return the play output by the case form of the operator."""
        y = y0
        out = []
        for x in path:
            if x > y + h / 2:
                y = x - h / 2
            elif x < y - h / 2:
                y = x + h / 2
            out.append(y)
        return out

    def test_increasing_then_decreasing_hand_worked(self) -> None:
        """Width 2, ``y0 = 0``: the output lags by 1 up, then holds, then lags."""
        stage = HysteresisStage(2.0, 0.0)
        up = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        down = [4.0, 3.0, 2.0, 1.0, 0.0]
        out = stage.apply_latent(up + down, 1.0)
        self.assertEqual(out[:6], [0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        # on the way down the output holds at 4 until the input leaves the band
        self.assertEqual(out[6:], [4.0, 4.0, 3.0, 2.0, 1.0])

    def test_same_input_different_output_and_loop_width(self) -> None:
        """At ``x = 3`` the ascending output is 2 and the descending one is 4."""
        stage = HysteresisStage(2.0, 0.0)
        path = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0]
        out = stage.apply_latent(path, 1.0)
        self.assertEqual(path[3], path[7])
        self.assertEqual((out[3], out[7]), (2.0, 4.0))
        self.assertEqual(out[7] - out[3], stage.width)

    def test_matches_case_form_and_initial_memory(self) -> None:
        """Random path against the case form; ``y0`` changes the start."""
        rng = random.Random(8)
        path = [rng.uniform(-3.0, 3.0) for _ in range(200)]
        stage = HysteresisStage(1.3, 0.4)
        got = stage.apply_latent(path, 1.0)
        want = self.play(path, 1.3, 0.4)
        for g, w in zip(got, want, strict=True):
            self.assertAlmostEqual(g, w, delta=1e-12)
        high = HysteresisStage(2.0, 5.0).apply_latent([0.0, 0.0], 1.0)
        low = HysteresisStage(2.0, -5.0).apply_latent([0.0, 0.0], 1.0)
        self.assertEqual((high[0], low[0]), (1.0, -1.0))
        self.assertEqual(
            HysteresisStage(0.0, 0.0).apply_latent([1.0, -2.0], 1.0), [1.0, -2.0]
        )
        with self.assertRaises(ValueError):
            HysteresisStage(-1.0, 0.0)

    def test_no_derivative_from_the_value(self) -> None:
        """The chain linearization reports nan with a warning."""
        chain = MeasurementChain([HysteresisStage(1.0, 0.0)])
        lin = chain.linearize([0.0, 1.0])
        self.assertTrue(all(math.isnan(d) for d in lin.derivative))
        self.assertEqual(len(lin.warnings), 2)

    def test_likelihood_refused_unless_path_known(self) -> None:
        """Hysteresis with noise: refused by default, exact with a known path."""
        stages = [HysteresisStage(2.0, 0.0), NoiseStage(WhiteNoise(0.5))]
        chain = ExtendedMeasurementChain(stages)
        caps = chain.capabilities
        self.assertFalse(caps["exact_likelihood"])
        self.assertTrue(caps["path_dependent"])
        self.assertTrue(caps["likelihood_needs_known_path"])
        self.assertFalse(caps["differentiable"])
        path = [0.0, 1.0, 2.0, 3.0, 2.0]
        obs = [0.1, -0.2, 1.2, 1.7, 3.1]
        with self.assertRaises(ValueError) as ctx:
            chain.log_likelihood(obs, path)
        self.assertIn("path", str(ctx.exception))
        got = chain.log_likelihood(obs, path, path_known=True)
        latent = self.play(path, 2.0, 0.0)
        want = math.fsum(
            normal_logpdf(y - m, 0.25) for y, m in zip(obs, latent, strict=True)
        )
        self.assertLessEqual(abs(got - want), REL * abs(want))
        with self.assertRaises(ValueError):
            exact_log_likelihood(MeasurementChain(stages), obs, path)
        self.assertAlmostEqual(
            exact_log_likelihood(MeasurementChain(stages), obs, path, path_known=True),
            got,
            delta=1e-15,
        )

    def test_noise_before_hysteresis_never_has_a_likelihood(self) -> None:
        """The output is a path-dependent function of the noisy input."""
        chain = ExtendedMeasurementChain(
            [NoiseStage(WhiteNoise(0.5)), HysteresisStage(2.0, 0.0)]
        )
        self.assertFalse(chain.likelihood_status(True).available)
        with self.assertRaises(ValueError):
            chain.log_likelihood([0.0, 1.0], [0.0, 1.0], path_known=True)
        sim = chain.simulate([0.0, 1.0, 2.0], 1.0, random.Random(1))
        self.assertEqual(len(sim.output), 3)


class TestExtendedChainConsistency(unittest.TestCase):
    """The extended chain does not change the base chain's results."""

    def test_quantized_chain_unchanged(self) -> None:
        """A quantized white-noise chain gives the base likelihood."""
        stages = [
            ResponseStage(AffineResponse(2.0, 0.5)),
            NoiseStage(WhiteNoise(0.4)),
            QuantizeStage(Quantizer(1.0, code_min=-3, code_max=3)),
        ]
        base = MeasurementChain(stages)
        ext = as_extended(base)
        codes = [1, 2, 3]
        q = [0.2, 0.9, 1.4]
        self.assertEqual(ext.log_likelihood(codes, q), base.log_likelihood(codes, q))
        self.assertTrue(ext.capabilities["exact_likelihood"])
        self.assertEqual(
            ext.simulate(q, 1.0, random.Random(4)).codes,
            base.simulate(q, 1.0, random.Random(4)).codes,
        )

    def test_base_chain_refuses_hysteresis_without_known_path(self) -> None:
        """The base likelihood refuses a path-dependent stage unless declared."""
        stages = [
            HysteresisStage(2.0, 0.0),
            NoiseStage(WhiteNoise(0.4)),
            QuantizeStage(Quantizer(1.0, code_min=-3, code_max=3)),
        ]
        base = MeasurementChain(stages)
        codes = [0, 1, 2, 1]
        q = [0.0, 2.0, 3.0, 1.5]
        with self.assertRaises(ValueError):
            base.log_likelihood(codes, q)
        declared = base.log_likelihood(codes, q, path_known=True)
        ext = as_extended(base).log_likelihood(codes, q, path_known=True)
        self.assertEqual(declared, ext)
        self.assertTrue(math.isfinite(declared))

    def test_continuous_white_noise_likelihood_and_refusals(self) -> None:
        """White noise last is exact; a stage after the noise is refused."""
        chain = ExtendedMeasurementChain(
            [ResponseStage(AffineResponse(1.0, 0.0)), NoiseStage(WhiteNoise(0.5))]
        )
        got = chain.log_likelihood([0.1, 0.3], [0.0, 0.0])
        want = normal_logpdf(0.1, 0.25) + normal_logpdf(0.3, 0.25)
        self.assertLessEqual(abs(got - want), REL * abs(want))
        after = ExtendedMeasurementChain(
            [NoiseStage(WhiteNoise(0.5)), ResponseStage(AffineResponse(1.0, 0.0))]
        )
        self.assertFalse(after.likelihood_status().available)
        none = ExtendedMeasurementChain([ResponseStage(AffineResponse(1.0, 0.0))])
        with self.assertRaises(ValueError):
            none.log_likelihood([0.0], [0.0])


if __name__ == "__main__":
    unittest.main()
