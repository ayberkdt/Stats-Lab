"""Tests for instrument response, quantization and the observation chain.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-JCGM-200-2012], [REF-JCGM-GUM-6-2020].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest

from probstat.measurement import (
    AffineResponse,
    Backlash,
    ExposureOperator,
    FirstOrderSensor,
    GaussianQuantizedChain,
    PolynomialResponse,
    Quantizer,
    affine_observation_covariance,
    dead_band,
    resolution_assessment,
    rotation_matrix,
    small_angle_rotation,
)
from probstat.numerics import integrate

ADC = Quantizer(1.0, code_min=-2, code_max=2)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-JCGM-200-2012]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def phi_cdf(z: float) -> float:
    """Return the standard normal distribution function by ``erfc``.

    Args:
        z: Standardized value.

    Returns:
        ``Phi(z)``, accurate in both tails.

    References:
        [EQ-MEAS-INST-001].

    """
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def phi_pdf(z: float) -> float:
    """Return the standard normal density.

    Args:
        z: Standardized value.

    Returns:
        ``phi(z)``.

    References:
        [EQ-MEAS-INST-001].

    """
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def matvec(m: tuple[tuple[float, ...], ...], v: list[float]) -> list[float]:
    """Return ``m v``.

    Args:
        m: Matrix.
        v: Vector.

    Returns:
        The product.

    References:
        [EQ-MEAS-INST-003]. No mathematical equation is evaluated.

    """
    return [math.fsum(m[i][j] * v[j] for j in range(len(v))) for i in range(len(m))]


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-JCGM-200-2012]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float) -> None:
        """Assert agreement at relative 1e-12.

        Args:
            actual: Computed value.
            expected: Formula recomputed in the test.

        References:
            [REF-JCGM-200-2012]. No mathematical equation is evaluated.

        """
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-300),
            f"{actual} vs {expected}",
        )


class QuantizerTests(StoredMixin):
    """Code probabilities, likelihood and information of a saturating ADC."""

    def test_fx_04_adc_code_probabilities(self) -> None:
        """FX-04-ADC: five codes, mu 1.2, sigma 0.6; tails go to the end codes."""
        p = ADC.code_probabilities(1.2, 0.6)
        stored = [
            "3.397673125e-06",
            "0.002299868459",
            "0.1193692384",
            "0.5697899567",
            "0.3085375387",
        ]
        edges = [-math.inf, -1.5, -0.5, 0.5, 1.5, math.inf]
        for k, text in zip(range(-2, 3), stored, strict=True):
            formula = phi_cdf((edges[k + 3] - 1.2) / 0.6) - phi_cdf(
                (edges[k + 2] - 1.2) / 0.6
            )
            self.assertRel(p[k], formula)
            self.assertStored(p[k], text)
        self.assertTrue(math.isclose(math.fsum(p.values()), 1.0, rel_tol=1e-15))

    def test_fx_04_adc_tail_masses_against_quadrature(self) -> None:
        """FX-04-ADC: saturated tail masses agree with independent quadrature."""
        p = ADC.code_probabilities(1.2, 0.6)

        def density(x: float) -> float:
            """Return the ``N(1.2, 0.36)`` density.

            References:
                [EQ-MEAS-INST-001].

            """
            return phi_pdf((x - 1.2) / 0.6) / 0.6

        low = integrate(density, 1.2 - 40 * 0.6, -1.5, abs_tol=1e-16, rel_tol=1e-12)
        high = integrate(density, 1.5, 1.2 + 40 * 0.6, abs_tol=1e-16, rel_tol=1e-12)
        self.assertTrue(math.isclose(p[-2], low.value, rel_tol=1e-9))
        self.assertTrue(math.isclose(p[2], high.value, rel_tol=1e-9))

    def test_fx_04_adc_fisher_information(self) -> None:
        """FX-04-ADC: 2.171342016 of 2.777777778 retained, ratio 0.7816831257."""
        info = ADC.fisher_information(1.2, 0.6)
        edges = [-math.inf, -1.5, -0.5, 0.5, 1.5, math.inf]
        terms = []
        for k in range(5):
            lo, hi = ((edges[k] - 1.2) / 0.6, (edges[k + 1] - 1.2) / 0.6)
            p = phi_cdf(hi) - phi_cdf(lo)
            dlo = 0.0 if math.isinf(lo) else phi_pdf(lo)
            dhi = 0.0 if math.isinf(hi) else phi_pdf(hi)
            terms.append(((dlo - dhi) / 0.6) ** 2 / p)
        self.assertRel(info, math.fsum(terms))
        self.assertStored(info, "2.171342016")
        self.assertStored(1 / 0.6**2, "2.777777778")
        self.assertStored(info * 0.6**2, "0.7816831257")
        self.assertStored(ADC.step**2 / 12, "0.08333333333")

    def test_fx_04_adc_information_never_exceeds_analog(self) -> None:
        """FX-04-ADC: near edges, tiny and large sigma and negative means."""
        for mu in (-3.0, -1.5, -0.5000001, 0.0, 0.49, 1.2, 2.7):
            for sigma in (1e-3, 0.05, 0.6, 3.0, 50.0):
                p = ADC.code_probabilities(mu, sigma)
                self.assertTrue(math.isclose(math.fsum(p.values()), 1.0, rel_tol=1e-14))
                self.assertLessEqual(
                    ADC.fisher_information(mu, sigma), (1 + 1e-12) / sigma**2
                )

    def test_fx_04_adc_saturated_code_uses_its_tail_mass(self) -> None:
        """FX-04-ADC: a saturated code is a tail mass, never the end value."""
        reading = ADC.quantize(5.0)
        self.assertEqual((reading.code, reading.status), (2, "high_saturated"))
        self.assertEqual(ADC.quantize(2.7).status, "high_saturated")
        self.assertEqual(ADC.quantize(1.7).status, "ok")
        self.assertEqual(ADC.quantize(1.2).status, "ok")
        self.assertEqual(ADC.quantize(-9.0).code, -2)
        tail = 1.0 - phi_cdf((1.5 - 1.2) / 0.6)
        self.assertRel(ADC.log_likelihood([2], 1.2, 0.6), math.log(tail))
        self.assertNotAlmostEqual(
            ADC.log_likelihood([2], 1.2, 0.6),
            math.log(phi_pdf((2.0 - 1.2) / 0.6) / 0.6),
            places=3,
        )
        with self.assertRaises(ValueError):
            ADC.log_likelihood([3], 1.2, 0.6)

    def test_fx_04_adc_log_likelihood_in_far_tails(self) -> None:
        """FX-04-ADC: far-tail codes keep a finite log-likelihood."""
        moderate = ADC.log_likelihood([2], 1.5 - 20 * 0.1, 0.1)
        self.assertRel(moderate, math.log(0.5 * math.erfc(20 / math.sqrt(2.0))))
        far = ADC.log_likelihood([2], 1.5 - 60 * 0.1, 0.1)
        self.assertTrue(math.isfinite(far))
        mills = -0.5 * 60**2 - math.log(60 * math.sqrt(2 * math.pi))
        self.assertLess(abs(far - mills), 1e-3)


class AveragingTests(StoredMixin):
    """Averaging quantized readings of a constant input."""

    STORED = {
        0.0: ("-0.3", "0.0"),
        0.1: ("-0.27725", "0.0222326"),
        0.25: ("-0.0888309", "0.167953"),
        0.5: ("-0.0021772", "0.335776"),
        1.0: ("-8.09892e-10", "1.08333"),
    }

    def test_fx_04_quant_averaging_bias_and_variance(self) -> None:
        """FX-04-QUANT-AVERAGING: -0.3 without noise; one step of noise removes it."""
        q = Quantizer(1.0)
        for sd, (bias, var) in self.STORED.items():
            m = q.reading_moments(0.3, sd)
            self.assertStored(m.bias, bias)
            self.assertStored(m.variance, var)
            self.assertRel(m.uniform_model_variance, sd**2 + 1 / 12)
        self.assertStored(q.reading_moments(0.3, 1.0).uniform_model_variance, "1.08333")

    def test_fx_04_quant_averaging_without_noise_keeps_the_bias(self) -> None:
        """FX-04-QUANT-AVERAGING: 1000 noiseless readings average to 0, not 0.3."""
        q = Quantizer(1.0)
        readings = [q.quantize(0.3).value for _ in range(1000)]
        self.assertStored(statistics.fmean(readings) - 0.3, "-0.3")
        a = resolution_assessment(readings, 1.0)
        self.assertFalse(a.spans_codes)
        self.assertIsNone(a.u_mean)
        self.assertRel(a.resolution_bound, 1 / math.sqrt(12))
        self.assertRel(a.possible_bias, 0.5)

    def test_fx_04_quant_averaging_simulation_check(self) -> None:
        """FX-04-QUANT-AVERAGING: simulated bias at noise 0.25 and 0.5 within 4 MCSE."""
        q = Quantizer(1.0)
        rng = random.Random(4)
        draws = 100_000
        for sd in (0.25, 0.5):
            m = q.reading_moments(0.3, sd)
            values = [q.quantize(0.3 + rng.gauss(0.0, sd)).value for _ in range(draws)]
            mcse = math.sqrt(m.variance / draws)
            self.assertLess(abs(statistics.fmean(values) - 0.3 - m.bias), 4 * mcse)
            if sd == 0.5:
                a = resolution_assessment(values, 1.0)
                self.assertTrue(a.spans_codes)
                assert a.u_mean is not None
                self.assertRel(a.u_mean, statistics.stdev(values) / math.sqrt(draws))


class StaticResponseTests(StoredMixin):
    """Affine and polynomial responses, dead band, backlash and rotation."""

    def test_affine_inverse_and_zero_gain(self) -> None:
        """The noiseless inverse of a nonzero gain; a zero gain is refused."""
        h = AffineResponse(2.5, -1.0, valid_range=(0.0, 10.0))
        self.assertRel(h.inverse(h.forward(3.7)), 3.7)
        self.assertTrue(h.extrapolated(12.0))
        self.assertFalse(h.extrapolated(5.0))
        with self.assertRaises(ValueError):
            AffineResponse(0.0, 1.0).inverse(1.0)

    def test_polynomial_inverse_unique_and_ambiguous(self) -> None:
        """A monotone cubic inverts; ``q^2`` on [-1, 1] is ambiguous."""
        cubic = PolynomialResponse((0.1, 1.0, 0.2, 0.05), (0.0, 5.0))
        q = 2.3
        self.assertTrue(math.isclose(cubic.inverse(cubic.forward(q)), q, rel_tol=1e-12))
        square = PolynomialResponse((0.0, 0.0, 1.0), (-1.0, 1.0))
        with self.assertRaises(ValueError):
            square.inverse(0.25)
        with self.assertRaises(ValueError):
            cubic.inverse(1e6)

    def test_dead_band_and_backlash_path_dependence(self) -> None:
        """A dead band and a backlash whose output depends on the path."""
        self.assertEqual(dead_band(0.05, 0.1), 0.0)
        self.assertRel(dead_band(0.3, 0.1), 0.2)
        self.assertRel(dead_band(-0.3, 0.1), -0.2)
        play = Backlash(0.4, initial_output=0.0)
        rising = play.run([0.0, 1.0, 1.0])
        falling = play.run([0.0, 2.0, 1.0])
        self.assertRel(rising[-1], 0.8)
        self.assertRel(falling[-1], 1.2)
        self.assertEqual(Backlash(0.4, initial_output=0.1).run([0.0])[0], 0.1)

    def test_exact_rotation_preserves_norm_and_handedness(self) -> None:
        """Rodrigues rotation: norm kept, determinant one, x to y about +z."""
        r = rotation_matrix([0.0, 0.0, 1.0], math.pi / 2)
        e_y = matvec(r, [1.0, 0.0, 0.0])
        for value, expected in zip(e_y, [0.0, 1.0, 0.0], strict=True):
            self.assertLess(abs(value - expected), 1e-15)
        m = rotation_matrix([1.0, 2.0, -0.5], 0.3)
        v = [0.7, -1.1, 2.4]
        self.assertRel(math.hypot(*matvec(m, v)), math.hypot(*v))
        det = (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )
        self.assertTrue(math.isclose(det, 1.0, rel_tol=1e-14))

    def test_small_angle_rotation_stretches(self) -> None:
        """``I + [theta]_x`` stretches a perpendicular unit vector: sqrt(1 + t^2)."""
        theta = 0.02
        stretched = matvec(small_angle_rotation([0.0, 0.0, theta]), [1.0, 0.0, 0.0])
        self.assertRel(math.hypot(*stretched), math.sqrt(1 + theta**2))


class DynamicAndOperatorTests(StoredMixin):
    """First-order sensor, resets and the exposure operator."""

    def test_first_order_step_response_and_reset(self) -> None:
        """Step response 1 - a^k; a reset differs from a continuous campaign."""
        sensor = FirstOrderSensor(tau=0.5, dt=0.1)
        out = sensor.run([1.0] * 8)
        a = math.exp(-0.1 / 0.5)
        for k, value in enumerate(out):
            if k:
                self.assertRel(value, 1 - a**k)
        reset = sensor.run([1.0] * 8, resets=[4])
        self.assertEqual(reset[4], 0.0)
        self.assertGreater(out[4], reset[4])

    def test_exposure_adjoint_dot_product(self) -> None:
        """``<A x, y> = <x, A^T y>`` for a weighted footprint with stride."""
        op = ExposureOperator(23, (0.1, 0.2, 0.4, 0.2, 0.1), stride=3, delay=1)
        rng = random.Random(5)
        x = [rng.uniform(-1, 1) for _ in range(23)]
        y = [rng.uniform(-1, 1) for _ in range(op.n_output)]
        lhs = math.fsum(a * b for a, b in zip(op.apply(x), y, strict=True))
        rhs = math.fsum(a * b for a, b in zip(x, op.adjoint(y), strict=True))
        self.assertTrue(math.isclose(lhs, rhs, rel_tol=1e-12))
        with self.assertRaises(ValueError):
            ExposureOperator(10, (0.5, 0.6), stride=1)

    def test_exposure_of_constant_and_linear_signals(self) -> None:
        """A constant is kept; a linear signal gives its window midpoint."""
        op = ExposureOperator(20, (0.25,) * 4, stride=4, delay=2)
        for value in op.apply([3.0] * 20):
            self.assertRel(value, 3.0)
        line = [1.0 + 0.5 * j for j in range(20)]
        for i, value in enumerate(op.apply(line)):
            self.assertRel(value, 1.0 + 0.5 * (2 + 4 * i + 1.5))


class ChainTests(StoredMixin):
    """Shared offsets and the Gaussian-quantized observation chain."""

    def test_fx_02_shared_ref_affine_sensors(self) -> None:
        """FX-02-SHARED-REF: covariance [[5, 4], [4, 5]], difference 2, mean 4.5."""
        cov = affine_observation_covariance(
            [1.0, 1.0], [[0.0, 0.0], [0.0, 0.0]], 4.0, [1.0, 1.0]
        )
        self.assertEqual(cov, ((5.0, 4.0), (4.0, 5.0)))
        self.assertStored(cov[0][0] + cov[1][1] - 2 * cov[0][1], "2.0")
        self.assertStored(sum(map(sum, cov)) / 4, "4.5")
        self.assertStored((cov[0][0] + cov[1][1]) / 4, "2.5")

    def test_fx_04_adc_chain_naive_mean_is_biased(self) -> None:
        """FX-04-ADC: saturation biases the mean of codes, not the likelihood."""
        chain = GaussianQuantizedChain(AffineResponse(1.0), 0.6, ADC)
        stored = [3.397673125e-06, 0.002299868459, 0.1193692384, 0.5697899567]
        naive = -2 * stored[0] - stored[1] + stored[3] + 2 * 0.3085375387
        moments = ADC.reading_moments(1.2, 0.6)
        # Half units of the stored probabilities, weighted by |code|.
        bound = 2 * 5e-16 + 5e-13 + 5e-11 + 2 * 5e-11
        self.assertLessEqual(abs(moments.mean - naive), bound)
        self.assertLess(moments.bias, 0.0)
        self.assertEqual(
            chain.capabilities,
            {"exact_likelihood": True, "invertible": False, "differentiable": False},
        )
        rng = random.Random(41)
        codes = [r.code for r in chain.simulate(1.2, 20_000, rng)]
        fit = chain.fit_latent(codes, (-3.0, 5.0))
        self.assertLess(abs(fit.estimate - 1.2), 4 * fit.standard_error)
        naive_se = math.sqrt(moments.variance / len(codes))
        self.assertLess(abs(statistics.fmean(codes) - moments.mean), 4 * naive_se)
        self.assertRel(
            fit.standard_error,
            1 / math.sqrt(len(codes) * ADC.fisher_information(fit.estimate, 0.6)),
        )


if __name__ == "__main__":
    unittest.main()
