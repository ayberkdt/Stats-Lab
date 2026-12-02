"""Tests for quantized chains with mixed noise, play scans and influence models.

No roadmap fixture carries these numbers (work package 04 asks for the
features without values), so no test name has an ``FX-`` prefix. The oracles
are recomputed in the tests by a route that is independent of the code under
test:

- the law of a quantized reading through heteroscedastic or mixed normal
  noise is compared with composite Simpson integration of the density over
  each bin (no normal distribution function), with the homoscedastic path
  of ``Quantizer`` at one component or zero slope (relative 1e-12), with the
  law of total variance over the components, and with seeded simulation
  through the existing chain stages within a few Monte Carlo standard errors;
- the play operator is compared with ``Backlash`` and ``HysteresisStage`` and
  with the branch formulas ``y = x - h`` and ``y = x + h`` on dyadic values,
  where the gap ``2 h`` is exact in binary arithmetic;
- the influence model is compared with central finite differences, with
  ``TemperatureResponseStage`` and a seeded Monte Carlo of the full model;
- the hold-out run and the coverage studies use the closed-form
  linear-Gaussian posterior (Woodbury form of the predictive covariance) and
  seeded repetitions whose shares are reported with their Monte Carlo
  standard errors.

References:
    [REF-JCGM-100-2008], [REF-JCGM-GUM-6-2020], [REF-KAIPIO-SOMERSALO-2007].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from probstat.measurement import (
    AffineResponse,
    Backlash,
    CrossChannelNoiseStage,
    Dither,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    InfluenceResponseStage,
    KnownPathPlayStage,
    MeasurementChain,
    NoiseComponent,
    NoiseStage,
    OutlierMixtureNoiseStage,
    PlayScan,
    Quantizer,
    QuantizeStage,
    ResponseStage,
    TemperatureResponseStage,
    WhiteNoise,
    chain_quantized_code_laws,
    chain_quantized_log_likelihood,
    hysteresis_loop,
    noise_components,
    quantized_code_law,
    quantized_law_moments,
    quantized_log_likelihood,
    simulate_quantized_codes,
)
from probstat.workflow import (
    LikelihoodAdapter,
    chain_holdout,
    chain_inverse_problem,
    coverage_study,
    noise_parameter_coverage,
)

QUANT = Quantizer(1.0, 0.0, -5, 5)
SEED_LAW = 20261203


def simpson(f, lo: float, hi: float, n: int = 4000) -> float:  # type: ignore[no-untyped-def]
    """Return the composite Simpson integral of ``f`` over ``[lo, hi]``."""
    h = (hi - lo) / n
    total = f(lo) + f(hi)
    for i in range(1, n):
        total += f(lo + i * h) * (4.0 if i % 2 else 2.0)
    return total * h / 3.0


def normal_density(x: float, mean: float, sd: float) -> float:
    """Return the normal density."""
    z = (x - mean) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


def quadrature_law(
    quantizer: Quantizer, level: float, comps: Sequence[NoiseComponent]
) -> dict[int, float]:
    """Return the code law by integrating the mixture density over each bin."""
    out: dict[int, float] = {}
    for k in range(quantizer.code_min or -5, (quantizer.code_max or 5) + 1):
        lo, hi = quantizer.edges(k)
        total = 0.0
        for c in comps:
            s = c.sd(level)
            m = level + c.shift
            a = max(lo, m - 14.0 * s)
            b = min(hi, m + 14.0 * s)
            if b > a:
                total += c.weight * simpson(
                    lambda x, m=m, s=s: normal_density(x, m, s), a, b
                )
        out[k] = total
    return out


def sample_moments(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Return mean, variance, and the Monte Carlo errors of both."""
    n = len(values)
    mean = math.fsum(values) / n
    dev = [v - mean for v in values]
    var = math.fsum(d * d for d in dev) / (n - 1)
    m4 = math.fsum(d**4 for d in dev) / n
    return mean, var, math.sqrt(var / n), math.sqrt(max(m4 - var * var, 0.0) / n)


class MixedNoiseLawTests(unittest.TestCase):
    """Exact law of a quantized reading with affine sd and normal mixtures."""

    comps = (
        NoiseComponent(0.7, 0.3, 0.1),
        NoiseComponent(0.3, 1.2, 0.0, 0.4),
    )

    def test_law_sums_to_one_and_equals_quadrature(self) -> None:
        """Bin probabilities equal the integrated density (1e-10 absolute)."""
        for level in (0.3, 2.2, -4.6, 5.5, 0.0):
            law = quantized_code_law(QUANT, level, self.comps)
            self.assertLessEqual(abs(math.fsum(law.values()) - 1.0), 1e-12)
            ref = quadrature_law(QUANT, level, self.comps)
            for k, p in ref.items():
                self.assertLessEqual(
                    abs(law.get(k, 0.0) - p), 1e-10, msg=f"{level} {k}"
                )

    def test_one_component_equals_homoscedastic_path(self) -> None:
        """One component, or zero slope, reproduces ``Quantizer`` at 1e-12."""
        for level, sigma in ((1.3, 0.6), (-4.8, 0.25), (5.2, 1.5)):
            want = QUANT.code_probabilities(level, sigma)
            zero_slope = quantized_code_law(
                QUANT, level, [NoiseComponent(1.0, sigma, 0.0)]
            )
            self.assertEqual(set(zero_slope), set(want))
            for k, p in want.items():
                self.assertLessEqual(abs(zero_slope[k] - p), 1e-12)
            moments = quantized_law_moments(QUANT, level, [NoiseComponent(1.0, sigma)])
            ref = QUANT.reading_moments(level, sigma)
            self.assertLessEqual(abs(moments.mean - ref.mean), 1e-12)
            self.assertLessEqual(abs(moments.variance - ref.variance), 1e-12)
            self.assertLessEqual(abs(moments.bias - ref.bias), 1e-12)
            codes = [-1, 0, 1, 1, 2]
            got = quantized_log_likelihood(
                QUANT, codes, [level] * 5, [NoiseComponent(1.0, sigma)]
            )
            self.assertLessEqual(
                abs(got - QUANT.log_likelihood(codes, level, sigma)), 1e-12 * abs(got)
            )

    def test_slope_makes_the_law_level_dependent(self) -> None:
        """At level ``mu`` the sd is ``a + b |mu|``: a one-component check."""
        comp = NoiseComponent(1.0, 0.2, 0.15)
        for level in (-3.0, 0.0, 2.5):
            sigma = 0.2 + 0.15 * abs(level)
            want = QUANT.code_probabilities(level, sigma)
            got = quantized_code_law(QUANT, level, [comp])
            for k, p in want.items():
                self.assertLessEqual(abs(got[k] - p), 1e-12)

    def test_total_variance_over_components(self) -> None:
        """``Var = sum w Var_j + sum w (E_j - E)^2`` at 1e-12."""
        for level in (0.3, 2.2, -4.6):
            total = quantized_law_moments(QUANT, level, self.comps)
            parts = [
                quantized_law_moments(
                    QUANT,
                    level,
                    [NoiseComponent(1.0, c.offset_sd, c.slope_sd, c.shift)],
                )
                for c in self.comps
            ]
            mean = math.fsum(
                c.weight * p.mean for c, p in zip(self.comps, parts, strict=True)
            )
            within = math.fsum(
                c.weight * p.variance for c, p in zip(self.comps, parts, strict=True)
            )
            between = math.fsum(
                c.weight * (p.mean - mean) ** 2
                for c, p in zip(self.comps, parts, strict=True)
            )
            self.assertLessEqual(abs(total.mean - mean), 1e-12)
            self.assertLessEqual(abs(total.variance - (within + between)), 1e-12)

    def test_analog_noise_moments(self) -> None:
        """The reported analog mean and variance are the mixture moments."""
        m = quantized_law_moments(QUANT, 2.0, self.comps)
        mean = 0.3 * 0.4
        second = 0.7 * (0.5**2) + 0.3 * (1.2**2 + 0.4**2)
        self.assertLessEqual(abs(m.analog_mean - mean), 1e-15)
        self.assertLessEqual(abs(m.analog_variance - (second - mean**2)), 1e-15)

    def test_heteroscedastic_chain_against_simulation(self) -> None:
        """Seeded draws of the existing stages match the exact law (4.5 MCSE)."""
        chain = MeasurementChain(
            [
                ResponseStage(AffineResponse(1.0, 0.0)),
                HeteroscedasticNoiseStage(0.2, 0.15),
                QuantizeStage(QUANT),
            ]
        )
        level, n = 2.3, 100_000
        law = chain_quantized_code_laws(chain, [level])[0]
        sim = chain.simulate([level] * n, 1.0, random.Random(SEED_LAW))
        codes = sim.codes
        counts: dict[int, int] = {}
        for c in codes:
            counts[c] = counts.get(c, 0) + 1
        for k, p in law.items():
            if p < 1e-4:
                continue
            f = counts.get(k, 0) / n
            self.assertLessEqual(
                abs(f - p), 4.5 * math.sqrt(p * (1 - p) / n), msg=str(k)
            )
        moments = quantized_law_moments(QUANT, level, [NoiseComponent(1.0, 0.2, 0.15)])
        mean, var, mcse_mean, mcse_var = sample_moments([float(c) for c in codes])
        self.assertLessEqual(abs(mean - moments.mean), 4.5 * mcse_mean)
        self.assertLessEqual(abs(var - moments.variance), 4.5 * mcse_var)

    def test_outlier_mixture_chain_against_simulation(self) -> None:
        """A contaminated normal before the quantizer: law against seeded draws."""
        chain = MeasurementChain(
            [
                ResponseStage(AffineResponse(1.0, 0.0)),
                OutlierMixtureNoiseStage(0.4, 0.2, 5.0),
                QuantizeStage(QUANT),
            ]
        )
        level, n = -1.4, 100_000
        law = chain_quantized_code_laws(chain, [level])[0]
        ref = quadrature_law(QUANT, level, noise_components(chain.stages[1]))
        for k, p in ref.items():
            self.assertLessEqual(abs(law.get(k, 0.0) - p), 1e-10)
        codes = chain.simulate([level] * n, 1.0, random.Random(SEED_LAW + 1)).codes
        mean, var, mcse_mean, mcse_var = sample_moments([float(c) for c in codes])
        moments = quantized_law_moments(QUANT, level, noise_components(chain.stages[1]))
        self.assertLessEqual(abs(mean - moments.mean), 4.5 * mcse_mean)
        self.assertLessEqual(abs(var - moments.variance), 4.5 * mcse_var)

    def test_shifted_mixture_simulator_against_law(self) -> None:
        """The library simulator of a shifted two-component noise (4.5 MCSE)."""
        level, n = 0.3, 100_000
        codes = simulate_quantized_codes(
            QUANT, [level] * n, self.comps, random.Random(SEED_LAW + 2)
        )
        law = quantized_code_law(QUANT, level, self.comps)
        counts: dict[int, int] = {}
        for c in codes:
            counts[c] = counts.get(c, 0) + 1
        for k, p in law.items():
            if p < 1e-4:
                continue
            self.assertLessEqual(
                abs(counts.get(k, 0) / n - p), 4.5 * math.sqrt(p * (1 - p) / n)
            )
        moments = quantized_law_moments(QUANT, level, self.comps)
        mean, var, mcse_mean, mcse_var = sample_moments([float(c) for c in codes])
        self.assertLessEqual(abs(mean - moments.mean), 4.5 * mcse_mean)
        self.assertLessEqual(abs(var - moments.variance), 4.5 * mcse_var)

    def test_chain_likelihood_equals_base_chain_for_white_noise(self) -> None:
        """Zero slope, one component and no outliers equal the base chain (1e-12)."""
        q = [-2.0, -0.4, 0.3, 1.7, 3.0]
        codes = [-2, 0, 0, 2, 3]
        sigma = 0.55
        base = MeasurementChain(
            [
                ResponseStage(AffineResponse(1.1, 0.2)),
                NoiseStage(WhiteNoise(sigma)),
                QuantizeStage(QUANT),
            ]
        )
        want = base.log_likelihood(codes, q)
        variants = (
            NoiseStage(WhiteNoise(sigma)),
            HeteroscedasticNoiseStage(sigma, 0.0),
            OutlierMixtureNoiseStage(sigma, 0.0, 3.0),
        )
        for stage in variants:
            chain = MeasurementChain(
                [ResponseStage(AffineResponse(1.1, 0.2)), stage, QuantizeStage(QUANT)]
            )
            got = chain_quantized_log_likelihood(chain, codes, q)
            self.assertLessEqual(abs(got - want), 1e-12 * abs(want))

    def test_likelihood_is_log_of_law_and_far_tail_is_finite(self) -> None:
        """``log L = sum log P(code)``; a far saturated code stays finite."""
        q = [0.3, 2.2, 4.9]
        codes = [0, 2, 5]
        got = quantized_log_likelihood(QUANT, codes, q, self.comps)
        want = math.fsum(
            math.log(quantized_code_law(QUANT, m, self.comps)[c])
            for c, m in zip(codes, q, strict=True)
        )
        self.assertLessEqual(abs(got - want), 1e-12 * abs(want))
        far = quantized_log_likelihood(
            QUANT, [-5], [60.0], [NoiseComponent(0.5, 0.5), NoiseComponent(0.5, 0.7)]
        )
        self.assertTrue(math.isfinite(far))
        self.assertLess(far, -1000.0)

    def test_refusals(self) -> None:
        """Dither, earlier noise, cross-channel noise and a user sd are refused."""
        det = ResponseStage(AffineResponse(1.0, 0.0))
        dither_chain = MeasurementChain(
            [det, NoiseStage(WhiteNoise(0.3)), QuantizeStage(QUANT, dither=_dither())]
        )
        with self.assertRaisesRegex(ValueError, "dither"):
            chain_quantized_code_laws(dither_chain, [0.0])
        early = MeasurementChain(
            [
                NoiseStage(WhiteNoise(0.1)),
                HeteroscedasticNoiseStage(0.2, 0.1),
                QuantizeStage(QUANT),
            ]
        )
        with self.assertRaisesRegex(ValueError, "before the last noise stage"):
            chain_quantized_code_laws(early, [0.0])
        cross = MeasurementChain(
            [CrossChannelNoiseStage(((1.0, 0.5), (0.5, 1.0))), QuantizeStage(QUANT)]
        )
        with self.assertRaisesRegex(ValueError, "mixture form"):
            chain_quantized_code_laws(cross, [0.0, 0.0])
        func = HeteroscedasticNoiseStage(function=lambda x: 0.1 + 0.2 * x * x)
        with self.assertRaisesRegex(ValueError, "not affine"):
            noise_components(func)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            quantized_code_law(QUANT, 0.0, [NoiseComponent(0.5, 1.0)])
        with self.assertRaisesRegex(ValueError, "outside the code range"):
            quantized_log_likelihood(QUANT, [9], [0.0], [NoiseComponent(1.0, 1.0)])

    def test_hysteresis_needs_the_declared_path(self) -> None:
        """A chain with a play states its path before the law is returned."""
        chain = MeasurementChain(
            [
                KnownPathPlayStage(0.25, 0.0),
                ResponseStage(AffineResponse(1.0, 0.0)),
                HeteroscedasticNoiseStage(0.3, 0.1),
                QuantizeStage(QUANT),
            ]
        )
        with self.assertRaisesRegex(ValueError, "path_known"):
            chain_quantized_code_laws(chain, [0.0, 1.0, 2.0])
        laws = chain_quantized_code_laws(chain, [0.0, 1.0, 2.0], path_known=True)
        latent = chain.predict_latent([0.0, 1.0, 2.0])
        for law, mu in zip(laws, latent, strict=True):
            ref = quantized_code_law(QUANT, mu, [NoiseComponent(1.0, 0.3, 0.1)])
            self.assertEqual(law, ref)


def _dither() -> Dither:
    """Return a dither for the refusal test."""
    return Dither("rectangular")


class PlayScanTests(unittest.TestCase):
    """The play operator of half-width ``h`` along a scan."""

    def test_branches_and_gap_are_exact_on_dyadic_values(self) -> None:
        """Up-scan ``x - h``, down-scan ``x + h``, gap ``2 h`` (exact)."""
        h = 0.25
        xs = [0.5 * k for k in range(21)]
        loop = hysteresis_loop(h, xs)
        top = xs[-1]
        for x, up, down, gap in zip(
            loop.inputs, loop.up, loop.down, loop.gap, strict=True
        ):
            self.assertEqual(up, x - h)
            if x <= top - 2.0 * h:
                self.assertEqual(down, x + h)
                self.assertEqual(gap, 2.0 * h)
            else:
                self.assertEqual(down, top - h)
                self.assertEqual(gap, top - x)

    def test_gap_for_a_width_that_is_not_dyadic(self) -> None:
        """For ``h = 0.3`` the gap is ``2 h`` to relative 1e-15 where locked."""
        h = 0.3
        xs = [0.1 * k for k in range(61)]
        loop = hysteresis_loop(h, xs)
        top = xs[-1]
        locked = 0
        for x, gap in zip(loop.inputs, loop.gap, strict=True):
            if x <= top - 2.0 * h - 1e-9:
                locked += 1
                self.assertLessEqual(abs(gap - 2.0 * h), 1e-15 * 2.0 * h * 4)
            elif x > top - 2.0 * h + 1e-9:
                self.assertLessEqual(abs(gap - (top - x)), 1e-14)
        self.assertGreater(locked, 40)

    def test_equals_backlash_and_hysteresis_stage_of_width_2h(self) -> None:
        """Half-width ``h`` is the width ``2 h`` of ``Backlash`` (exact equality)."""
        rng = random.Random(11)
        path = [rng.uniform(-3.0, 3.0) for _ in range(200)]
        for h in (0.0, 0.2, 0.75):
            scan = PlayScan(h, -0.5)
            got = scan.run(list(range(200)), path)
            self.assertEqual(got, Backlash(2.0 * h, -0.5).run(path))
            self.assertEqual(
                list(got), HysteresisStage(2.0 * h, -0.5).apply_latent(path, 1.0)
            )

    def test_state_is_carried_and_reset(self) -> None:
        """Two pieces of a scan give the output of the whole scan."""
        rng = random.Random(3)
        path = [rng.uniform(-2.0, 2.0) for _ in range(40)]
        times = [0.5 * k for k in range(40)]
        whole = PlayScan(0.3, 0.0).run(times, path)
        scan = PlayScan(0.3, 0.0)
        first = scan.run(times[:17], path[:17])
        second = scan.run(times[17:], path[17:])
        self.assertEqual(first + second, whole)
        scan.reset()
        self.assertEqual(scan.run(times, path), whole)

    def test_zero_width_is_the_identity(self) -> None:
        """``h = 0`` follows the input."""
        scan = PlayScan(0.0, 7.0)
        self.assertEqual(scan.run([0.0, 1.0, 2.0], [3.0, -1.0, 2.5]), (3.0, -1.0, 2.5))

    def test_unordered_scan_is_refused(self) -> None:
        """A time that does not increase is refused, in the operator and the stage."""
        scan = PlayScan(0.2, 0.0)
        scan.update(1.0, 0.5)
        with self.assertRaisesRegex(ValueError, "not ordered in time"):
            scan.update(1.0, 0.7)
        with self.assertRaisesRegex(ValueError, "not ordered in time"):
            PlayScan(0.2, 0.0).run([0.0, 2.0, 1.0], [0.0, 1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "not ordered in time"):
            KnownPathPlayStage(0.2, 0.0, times=[0.0, 2.0, 1.0])
        with self.assertRaisesRegex(ValueError, "strictly ascending"):
            hysteresis_loop(0.2, [0.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            PlayScan(-0.1, 0.0)

    def test_stage_in_a_chain_with_a_response(self) -> None:
        """Latent output ``g play(q) + b``; the slope is not defined."""
        chain = MeasurementChain(
            [
                KnownPathPlayStage(0.25, -0.25),
                ResponseStage(AffineResponse(2.0, 1.0)),
                NoiseStage(WhiteNoise(0.1)),
            ]
        )
        q = [0.0, 1.0, 2.0, 1.0, 0.0]
        play = PlayScan(0.25, -0.25).run(list(range(5)), q)
        latent = chain.predict_latent(q)
        for got, y in zip(latent, play, strict=True):
            self.assertEqual(got, 2.0 * y + 1.0)
        slopes = chain.linearize(q)
        self.assertTrue(all(math.isnan(s) for s in slopes.derivative))
        self.assertTrue(chain.stages[0].path_dependent)  # type: ignore[attr-defined]
        with self.assertRaisesRegex(ValueError, "times needs one value"):
            KnownPathPlayStage(0.25, 0.0, times=[0.0, 1.0]).apply_latent(
                [1.0, 2.0, 3.0], 1.0
            )


def influence_stage(**kwargs: object) -> InfluenceResponseStage:
    """Return the influence stage used by the tests."""
    args: dict[str, object] = {
        "temperature_coefficient": 0.004,
        "reference_temperature": 20.0,
        "temperature": [18.0, 22.0, 25.0, 30.0],
        "cross_coefficient": 0.05,
        "cross_input": [1.0, 0.5, -0.5, 2.0],
        "aging_rate": 0.002,
        "start_time": 3.0,
    }
    args.update(kwargs)
    return InfluenceResponseStage(2.0, 0.3, **args)  # type: ignore[arg-type]


class InfluenceModelTests(unittest.TestCase):
    """Temperature, cross-sensitivity and aging: values, slopes and propagation."""

    q = [1.0, 1.5, 2.0, 2.5]

    def test_value_is_the_stated_formula(self) -> None:
        """``g (1 + a (T - T0)) (1 + r t) x + c z + b`` recomputed at 1e-12."""
        stage = influence_stage()
        got = stage.apply_latent(list(self.q), 0.5)
        temps = [18.0, 22.0, 25.0, 30.0]
        cross = [1.0, 0.5, -0.5, 2.0]
        for k, x in enumerate(self.q):
            t = 3.0 + k * 0.5
            want = (
                2.0 * (1 + 0.004 * (temps[k] - 20.0)) * (1 + 0.002 * t) * x
                + 0.05 * cross[k]
                + 0.3
            )
            self.assertLessEqual(abs(got[k] - want), 1e-12 * abs(want))

    def test_reduces_to_the_temperature_stage(self) -> None:
        """Without aging and cross input it equals ``TemperatureResponseStage``."""
        temps = [18.0, 22.0, 25.0, 30.0]
        mine = InfluenceResponseStage(
            2.0,
            0.3,
            temperature_coefficient=0.004,
            reference_temperature=20.0,
            temperature=temps,
        )
        ref = TemperatureResponseStage(2.0, 0.3, 2.0 * 0.004, 0.0, 20.0, temps)
        a = mine.apply_latent(list(self.q), 1.0)
        b = ref.apply_latent(list(self.q), 1.0)
        for x, y in zip(a, b, strict=True):
            self.assertLessEqual(abs(x - y), 1e-12 * abs(y))
        # the temperature sensitivity and its variance agree with the stage
        lin = mine.linearize(self.q)
        ref_lin = ref.linearize(self.q)
        for s, r in zip(lin.sensitivities["T"], ref_lin.d_temperature, strict=True):
            self.assertLessEqual(abs(s - r), 1e-12 * abs(r))
        prop = mine.propagate(self.q, 1.0, {"x": 0.02, "T": 0.5})
        sd = ref.standard_uncertainty(self.q, 0.02, 0.5)
        for v, s in zip(prop.variance, sd, strict=True):
            self.assertLessEqual(abs(math.sqrt(v) - s), 1e-12 * s)

    def test_sensitivities_equal_central_differences(self) -> None:
        """Every analytic derivative equals a central difference (1e-7)."""
        stage = influence_stage()
        lin = stage.linearize(self.q, 0.5)
        base = {
            "gain": 2.0,
            "a": 0.004,
            "c": 0.05,
            "offset": 0.3,
            "rate": 0.002,
        }
        temps = [18.0, 22.0, 25.0, 30.0]
        cross = [1.0, 0.5, -0.5, 2.0]

        def value(
            x: Sequence[float],
            t: Sequence[float],
            z: Sequence[float],
            p: dict[str, float],
        ) -> list[float]:
            """Evaluate the model with every input explicit."""
            return InfluenceResponseStage(
                p["gain"],
                p["offset"],
                temperature_coefficient=p["a"],
                reference_temperature=20.0,
                temperature=t,
                cross_coefficient=p["c"],
                cross_input=z,
                aging_rate=p["rate"],
                start_time=3.0,
            ).apply_latent(list(x), 0.5)

        for name in ("gain", "a", "c", "offset", "rate"):
            h = 1e-6 * max(1.0, abs(base[name]))
            up = dict(base, **{name: base[name] + h})
            dn = dict(base, **{name: base[name] - h})
            fu = value(self.q, temps, cross, up)
            fd = value(self.q, temps, cross, dn)
            for k in range(4):
                fd_k = (fu[k] - fd[k]) / (2 * h)
                self.assertLessEqual(
                    abs(lin.sensitivities[name][k] - fd_k),
                    1e-7 * max(1.0, abs(fd_k)),
                    msg=name,
                )
        for k in range(4):
            # per-sample inputs: perturb one sample only
            for name, series in (("T", temps), ("z", cross), ("x", list(self.q))):
                h = 1e-6
                up_s, dn_s = list(series), list(series)
                up_s[k] += h
                dn_s[k] -= h
                args_up = {
                    "x": list(self.q),
                    "T": temps,
                    "z": cross,
                }
                args_dn = {k2: list(v) for k2, v in args_up.items()}
                args_up[name] = up_s
                args_dn[name] = dn_s
                fu = value(args_up["x"], args_up["T"], args_up["z"], base)[k]
                fd = value(args_dn["x"], args_dn["T"], args_dn["z"], base)[k]
                self.assertLessEqual(
                    abs(lin.sensitivities[name][k] - (fu - fd) / (2 * h)),
                    1e-7 * max(1.0, abs(fu)),
                    msg=f"{name} {k}",
                )

    def test_aging_is_a_linear_drift_of_the_gain(self) -> None:
        """With everything else fixed ``y_k - b`` grows as ``1 + r t_k`` exactly."""
        stage = InfluenceResponseStage(2.0, 0.0, aging_rate=0.01, start_time=0.0)
        y = stage.apply_latent([1.0] * 5, 2.0)
        for k, v in enumerate(y):
            self.assertLessEqual(abs(v - 2.0 * (1.0 + 0.01 * 2.0 * k)), 1e-15)

    def test_propagation_closed_form_and_downstream_scale(self) -> None:
        """Temperature-only variance ``(g a f_t x u_T)^2``, scaled downstream."""
        stage = InfluenceResponseStage(
            2.0,
            0.0,
            temperature_coefficient=0.004,
            reference_temperature=20.0,
            temperature=25.0,
        )
        prop = stage.propagate([1.0, 3.0], 1.0, {"T": 0.8})
        for v, x in zip(prop.variance, (1.0, 3.0), strict=True):
            self.assertLessEqual(abs(v - (2.0 * 0.004 * x * 0.8) ** 2), 1e-15)
        down = ResponseStage(AffineResponse(-3.0, 1.0))
        scaled = stage.propagate([1.0, 3.0], 1.0, {"T": 0.8}, downstream=[down])
        for v, w in zip(prop.variance, scaled.variance, strict=True):
            self.assertLessEqual(abs(w - 9.0 * v), 1e-15)
        values = down.apply_latent(stage.apply_latent([1.0, 3.0], 1.0), 1.0)
        self.assertEqual(list(scaled.values), values)

    def test_shared_parameters_correlate_the_record(self) -> None:
        """Gain and coefficients couple samples; ``T`` does so only when shared."""
        stage = InfluenceResponseStage(
            2.0,
            0.0,
            temperature_coefficient=0.004,
            reference_temperature=20.0,
            temperature=25.0,
        )
        indep = stage.propagate([1.0, 3.0], 1.0, {"T": 0.8})
        self.assertEqual(indep.covariance[0][1], 0.0)
        shared = stage.propagate([1.0, 3.0], 1.0, {"T": 0.8}, shared_temperature=True)
        s0, s1 = 2.0 * 0.004 * 1.0, 2.0 * 0.004 * 3.0
        self.assertLessEqual(abs(shared.covariance[0][1] - s0 * s1 * 0.64), 1e-18)
        gain = stage.propagate([1.0, 3.0], 1.0, {"gain": 0.05})
        f = 1.0 + 0.004 * 5.0
        self.assertLessEqual(
            abs(gain.covariance[0][1] - f * 1.0 * f * 3.0 * 0.0025), 1e-15
        )

    def test_propagation_against_monte_carlo(self) -> None:
        """Per-sample sd, a covariance and the mean against 100000 draws."""
        stage = influence_stage(
            temperature=[18.0, 22.0, 25.0, 30.0], aging_rate=0.002, start_time=3.0
        )
        u = {
            "x": 0.01,
            "T": 0.4,
            "z": 0.05,
            "gain": 0.01,
            "a": 0.0002,
            "c": 0.002,
            "offset": 0.005,
            "rate": 0.0001,
        }
        prop = stage.propagate(self.q, 0.5, u)
        n = 100_000
        rng = random.Random(SEED_LAW + 3)
        temps = [18.0, 22.0, 25.0, 30.0]
        cross = [1.0, 0.5, -0.5, 2.0]
        draws: list[list[float]] = [[], [], [], []]
        for _ in range(n):
            g = rng.gauss(2.0, u["gain"])
            a = rng.gauss(0.004, u["a"])
            c = rng.gauss(0.05, u["c"])
            b = rng.gauss(0.3, u["offset"])
            r = rng.gauss(0.002, u["rate"])
            for k in range(4):
                x = rng.gauss(self.q[k], u["x"])
                t = rng.gauss(temps[k], u["T"])
                z = rng.gauss(cross[k], u["z"])
                age = 3.0 + 0.5 * k
                draws[k].append(
                    g * (1 + a * (t - 20.0)) * (1 + r * age) * x + c * z + b
                )
        for k in range(4):
            mean, var, mcse_mean, mcse_var = sample_moments(draws[k])
            self.assertLessEqual(
                abs(mean - prop.values[k]), 4.5 * mcse_mean, msg=f"mean {k}"
            )
            self.assertLessEqual(
                abs(math.sqrt(var) - math.sqrt(prop.variance[k])),
                4.5 * mcse_var / (2.0 * math.sqrt(var)),
                msg=f"sd {k}",
            )
        # the correlation of samples 0 and 3 comes from the shared parameters
        m0, m3 = math.fsum(draws[0]) / n, math.fsum(draws[3]) / n
        cov03 = math.fsum(
            (a - m0) * (b - m3) for a, b in zip(draws[0], draws[3], strict=True)
        ) / (n - 1)
        rho_mc = cov03 / math.sqrt(
            math.fsum((a - m0) ** 2 for a in draws[0])
            / (n - 1)
            * math.fsum((b - m3) ** 2 for b in draws[3])
            / (n - 1)
        )
        rho_fo = prop.covariance[0][3] / math.sqrt(prop.variance[0] * prop.variance[3])
        self.assertLessEqual(abs(rho_mc - rho_fo), 4.5 * (1 - rho_fo**2) / math.sqrt(n))

    def test_derivative_and_refusals(self) -> None:
        """The slope exists only when it does not vary by sample."""
        self.assertTrue(math.isnan(influence_stage().derivative(1.0)[0]))
        fixed = InfluenceResponseStage(
            2.0,
            0.0,
            temperature_coefficient=0.004,
            reference_temperature=20.0,
            temperature=25.0,
        )
        self.assertEqual(fixed.derivative(1.0)[0], 2.0 * (1 + 0.004 * 5.0))
        with self.assertRaisesRegex(ValueError, "unknown input"):
            fixed.propagate([1.0], 1.0, {"humidity": 1.0})
        with self.assertRaisesRegex(ValueError, "not be negative"):
            fixed.propagate([1.0], 1.0, {"T": -1.0})
        play = KnownPathPlayStage(0.1, 0.0)
        with self.assertRaisesRegex(ValueError, "no derivative"):
            fixed.propagate([1.0], 1.0, {"T": 1.0}, downstream=[play])
        with self.assertRaisesRegex(ValueError, "one value per sample"):
            influence_stage(temperature=[1.0, 2.0]).apply_latent(
                [1.0, 2.0, 3.0, 4.0], 1.0
            )


# ------------------------------------------------- hold-out and coverage

SIGMA = 0.5
PRIOR_MEAN = (1.8, 0.2)
PRIOR_SD = (0.5, 0.3)
HALF = 0.2
Y0 = -1.0
Q_FIT = [-1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0] * 2
Q_HOLD = [-1.5, -0.5, 0.5, 1.5, 2.5, 1.5, 0.5, -0.5]


def play_builder(theta: Sequence[float]) -> MeasurementChain:
    """Return ``z = g play(q) + b + N(0, SIGMA^2)`` with a declared path."""
    return MeasurementChain(
        [
            KnownPathPlayStage(HALF, Y0),
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(SIGMA)),
        ]
    )


def posterior_of_play_chain(
    q: Sequence[float], y: Sequence[float]
) -> tuple[tuple[float, float], list[list[float]], list[float]]:
    """Return the closed-form posterior of ``(g, b)`` and the design column."""
    p = PlayScan(HALF, Y0).run(list(range(len(q))), q)
    lam = [[0.0, 0.0], [0.0, 0.0]]
    rhs = [0.0, 0.0]
    for i in range(2):
        lam[i][i] = 1.0 / PRIOR_SD[i] ** 2
        rhs[i] = PRIOR_MEAN[i] / PRIOR_SD[i] ** 2
    for pk, yk in zip(p, y, strict=True):
        row = (pk, 1.0)
        for i in range(2):
            rhs[i] += row[i] * yk / SIGMA**2
            for j in range(2):
                lam[i][j] += row[i] * row[j] / SIGMA**2
    det = lam[0][0] * lam[1][1] - lam[0][1] * lam[1][0]
    cov = [[lam[1][1] / det, -lam[0][1] / det], [-lam[1][0] / det, lam[0][0] / det]]
    mean = (
        cov[0][0] * rhs[0] + cov[0][1] * rhs[1],
        cov[1][0] * rhs[0] + cov[1][1] * rhs[1],
    )
    return mean, cov, list(p)


def mahalanobis_woodbury(
    cov: list[list[float]], design: list[float], resid: list[float]
) -> float:
    """Return ``r' (s^2 I + A C A')^-1 r`` by the Woodbury identity."""
    lam = [
        [(1.0 if i == j else 0.0) * 0.0 + _inv2(cov)[i][j] for j in range(2)]
        for i in range(2)
    ]
    # A'A / s^2 with the rows (p_k, 1)
    ata = [[0.0, 0.0], [0.0, 0.0]]
    atr = [0.0, 0.0]
    for p, r in zip(design, resid, strict=True):
        row = (p, 1.0)
        for i in range(2):
            atr[i] += row[i] * r
            for j in range(2):
                ata[i][j] += row[i] * row[j]
    m = [[lam[i][j] + ata[i][j] / SIGMA**2 for j in range(2)] for i in range(2)]
    minv = _inv2(m)
    quad = sum(atr[i] * minv[i][j] * atr[j] for i in range(2) for j in range(2))
    return sum(r * r for r in resid) / SIGMA**2 - quad / SIGMA**4


def _inv2(m: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a 2x2 matrix."""
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]


class HoldoutAdapterTests(unittest.TestCase):
    """Hysteresis in the adapter, and a hold-out run through it."""

    def setUp(self) -> None:
        """Simulate a fitting run and a hold-out run from one truth."""
        rng = random.Random(5)
        chain = play_builder((2.0, 0.5))
        self.y_fit = list(chain.simulate(Q_FIT, 1.0, rng).output)
        self.y_hold = list(chain.simulate(Q_HOLD, 1.0, rng).output)

    def test_play_chain_passes_through_the_adapter(self) -> None:
        """MAP and Laplace of the play chain equal the linear-Gaussian posterior."""
        mean, cov, _ = posterior_of_play_chain(Q_FIT, self.y_fit)
        problem = chain_inverse_problem(
            play_builder, Q_FIT, self.y_fit, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        study = problem.study(seed=1)
        study.map()
        got = study.latest("map").result.physical
        for a, b in zip(got, mean, strict=True):
            self.assertLessEqual(abs(a - b), 1e-6 * abs(b))
        adapter = LikelihoodAdapter(
            play_builder, Q_FIT, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD
        )
        study.laplace(threshold=1e-10)
        lap = adapter.laplace_covariance(study)
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(
                    abs(lap[i][j] - cov[i][j]), 1e-6 * abs(cov[i][j]) + 1e-12
                )

    def test_the_plain_hysteresis_stage_is_still_refused(self) -> None:
        """The stage without a declared path is refused by the adapter."""

        def plain(theta: Sequence[float]) -> MeasurementChain:
            """Return a chain with the undeclared ``HysteresisStage``."""
            return MeasurementChain(
                [
                    HysteresisStage(0.4, Y0),
                    ResponseStage(AffineResponse(theta[0], theta[1])),
                    NoiseStage(WhiteNoise(SIGMA)),
                ]
            )

        with self.assertRaisesRegex(ValueError, "hysteresis"):
            LikelihoodAdapter(plain, Q_FIT, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD)

    def test_holdout_matches_closed_form(self) -> None:
        """Standardized errors and the Mahalanobis statistic equal the closed form."""
        mean, cov, _ = posterior_of_play_chain(Q_FIT, self.y_fit)
        out = chain_holdout(
            play_builder,
            Q_FIT,
            self.y_fit,
            Q_HOLD,
            self.y_hold,
            prior_mean=PRIOR_MEAN,
            prior_sd=PRIOR_SD,
        )
        self.assertTrue(out.converged)
        p2 = PlayScan(HALF, Y0).run(list(range(len(Q_HOLD))), Q_HOLD)
        resid = [
            y - (mean[0] * p + mean[1]) for y, p in zip(self.y_hold, p2, strict=True)
        ]
        for got, want in zip(out.residuals, resid, strict=True):
            self.assertLessEqual(abs(got - want), 1e-6)
        for k, p in enumerate(p2):
            a = (p, 1.0)
            s_kk = SIGMA**2 + sum(
                a[i] * cov[i][j] * a[j] for i in range(2) for j in range(2)
            )
            self.assertLessEqual(abs(out.predictive_sd[k] - math.sqrt(s_kk)), 1e-6)
            self.assertLessEqual(
                abs(out.standardized[k] - resid[k] / math.sqrt(s_kk)), 1e-5
            )
        want_d2 = mahalanobis_woodbury(cov, list(p2), resid)
        self.assertLessEqual(abs(out.mahalanobis - want_d2), 1e-5 * want_d2)
        self.assertEqual(out.degrees_of_freedom, len(Q_HOLD))
        self.assertGreater(out.p_value, 0.0)
        self.assertLess(out.p_value, 1.0)

    def test_holdout_run_shares_with_monte_carlo_standard_errors(self) -> None:
        """Truth drawn from the prior: z_0 has mean 0, variance 1; p > 0.05 in 95 %."""
        reps = 100
        master = random.Random(SEED_LAW + 5)
        z0: list[float] = []
        p_ok = 0
        for _ in range(reps):
            draw = random.Random(master.getrandbits(64))
            theta = (
                draw.gauss(PRIOR_MEAN[0], PRIOR_SD[0]),
                draw.gauss(PRIOR_MEAN[1], PRIOR_SD[1]),
            )
            chain = play_builder(theta)
            y1 = list(chain.simulate(Q_FIT, 1.0, draw).output)
            y2 = list(chain.simulate(Q_HOLD, 1.0, draw).output)
            res = chain_holdout(
                play_builder,
                Q_FIT,
                y1,
                Q_HOLD,
                y2,
                prior_mean=PRIOR_MEAN,
                prior_sd=PRIOR_SD,
            )
            z0.append(res.standardized[0])
            p_ok += res.p_value > 0.05
        mean = math.fsum(z0) / reps
        var = math.fsum((z - mean) ** 2 for z in z0) / (reps - 1)
        share = p_ok / reps
        self.assertLessEqual(abs(mean), 4.0 / math.sqrt(reps))
        self.assertLessEqual(abs(var - 1.0), 4.0 * math.sqrt(2.0 / (reps - 1)))
        self.assertLessEqual(abs(share - 0.95), 4.0 * math.sqrt(0.95 * 0.05 / reps))


class CoverageTests(unittest.TestCase):
    """Seeded coverage of noise-parameter intervals and of a nonlinear chain."""

    def test_noise_parameter_coverage(self) -> None:
        """Intervals of ``(g, b, log s)`` hold the truth near the 90 % level."""

        def build(theta: Sequence[float]) -> MeasurementChain:
            """Return the chain with the noise standard deviation ``exp(theta_2)``."""
            return MeasurementChain(
                [
                    ResponseStage(AffineResponse(theta[0], theta[1])),
                    NoiseStage(WhiteNoise(math.exp(theta[2]))),
                ]
            )

        q = [(k % 8) - 3.5 for k in range(16)]
        study = noise_parameter_coverage(
            build,
            q,
            truth=(2.0, 0.5, math.log(0.5)),
            prior_mean=(1.0, 0.0, 0.0),
            prior_sd=(10.0, 10.0, 10.0),
            replications=NOISE_REPS,
            level=0.9,
            seed=1,
        )
        self.assertEqual(study.unconverged, 0)
        for c in study.coverage:
            self.assertLessEqual(abs(c - 0.9), 4.0 * study.nominal_mcse)
        self.assertEqual(
            study.mcse,
            tuple(math.sqrt(c * (1 - c) / NOISE_REPS) for c in study.coverage),
        )

    def test_nonlinear_chain_coverage(self) -> None:
        """A chain bilinear in ``(g, a)``: Laplace coverage at a fixed truth."""
        temps = [10.0 + 2.5 * k for k in range(20)]
        q = [1.0 + 0.2 * (k % 5) for k in range(20)]

        def build(theta: Sequence[float]) -> MeasurementChain:
            """Return ``g (1 + a (T - 20)) q + N(0, 0.3^2)``."""
            return MeasurementChain(
                [
                    InfluenceResponseStage(
                        theta[0],
                        0.0,
                        temperature_coefficient=theta[1],
                        reference_temperature=20.0,
                        temperature=temps,
                    ),
                    NoiseStage(WhiteNoise(0.3)),
                ]
            )

        adapter = LikelihoodAdapter(
            build, q, prior_mean=(2.0, 0.01), prior_sd=(0.3, 0.005)
        )
        study = coverage_study(
            adapter, replications=NONLINEAR_REPS, level=0.9, seed=3, truth=(2.0, 0.01)
        )
        self.assertEqual(study.unconverged, 0)
        for c in study.coverage:
            self.assertLessEqual(abs(c - 0.9), 4.0 * study.nominal_mcse)


NOISE_REPS = 100
NONLINEAR_REPS = 100


if __name__ == "__main__":
    unittest.main()
