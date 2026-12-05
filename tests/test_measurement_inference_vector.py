"""Tests for vector simulation-based calibration and prior sensitivity.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
hold no entry for these two checks, so every expectation is an analytic
identity recomputed here at relative 1e-12 (closed forms, Bonferroni
arithmetic, a hand case with prior ``N(0, 1)``, unit noise, one reading of 2)
or a seeded run compared with the closed form within a few Monte Carlo
standard errors. A seeded run is an independent check, never an expected
value.

References:
    [EQ-MEAS-FUS-018], [EQ-MEAS-FUS-019], [REF-TALTS-ETAL-2018],
    [REF-GELMAN-ETAL-2013].

"""

from __future__ import annotations

import math
import random
import unittest
from functools import cache

from uncertis.measurement import (
    PowerScaledNormal,
    PowerScalingEstimate,
    conjugate_mvn_sbc,
    power_scaled_normal_posterior,
    power_scaling_importance,
    sbc_from_ranks,
    vector_sbc,
)

PRIOR_COV = ((4.0, 3.6, 0.0), (3.6, 4.0, 0.0), (0.0, 0.0, 1.0))
NOISE_COV = ((4.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 4.0))
KW = {
    "prior_mean": (0.0, 0.0, 0.0),
    "prior_cov": PRIOR_COV,
    "noise_cov": NOISE_COV,
    "observations": 1,
    "replications": 1000,
    "draws": 31,
    "bins": 16,
    "seed": 20261202,
}


@cache
def run(
    scale: float = 1.0, shift: tuple[float, ...] = (0.0, 0.0, 0.0), diag: bool = False
):
    """Return a cached vector SBC run of the shared configuration."""
    return conjugate_mvn_sbc(
        posterior_scale=scale, posterior_shift=shift, posterior_diagonal=diag, **KW
    )


class SbcFromRanks(unittest.TestCase):
    """The shared rank summary."""

    def test_uniform_ranks_give_zero_statistic(self) -> None:
        """Ranks equally spread over the bins: chi-square 0, p 1, no tags."""
        ranks = [r for r in range(64) for _ in range(5)]
        out = sbc_from_ranks(ranks, draws=63, bins=16)
        self.assertEqual(out.chi_square, 0.0)
        self.assertAlmostEqual(out.p_value, 1.0, places=12)
        self.assertFalse(out.flagged)
        self.assertEqual(out.patterns, ())
        self.assertEqual(out.counts, (20,) * 16)

    def test_degenerate_ranks_flagged(self) -> None:
        """All ranks in one bin: chi-square ``L (B - 1)`` exactly."""
        out = sbc_from_ranks([0] * 160, draws=63, bins=16)
        self.assertAlmostEqual(out.chi_square, 160 * 15, delta=1e-9)
        self.assertTrue(out.flagged)
        self.assertIn("posterior_too_high", out.patterns)

    def test_invalid(self) -> None:
        """Bad bins and out-of-range ranks are rejected."""
        with self.assertRaises(ValueError):
            sbc_from_ranks([1, 2], draws=63, bins=10)
        with self.assertRaises(ValueError):
            sbc_from_ranks([64], draws=63, bins=16)
        with self.assertRaises(ValueError):
            sbc_from_ranks([], draws=63, bins=16)


class VectorSbc(unittest.TestCase):
    """Per-component ranks, the quantity rank and the Bonferroni family."""

    def test_bonferroni_arithmetic(self) -> None:
        """Adjusted p is ``min(1, m p)`` with ``m = d + 1`` and the flags agree."""
        r = run(scale=0.7)
        self.assertEqual(r.family_size, 4)
        self.assertEqual(len(r.p_values), 4)
        for p, q in zip(r.p_values, r.adjusted_p_values, strict=True):
            self.assertAlmostEqual(q, min(1.0, 4 * p), delta=1e-12 * max(1.0, q))
        self.assertEqual(
            r.flagged_tests,
            tuple(i for i, q in enumerate(r.adjusted_p_values) if q < r.alpha),
        )
        for comp in r.components:
            self.assertAlmostEqual(comp.alpha, r.alpha / 4, delta=1e-15)
            self.assertEqual(comp.flagged, comp.p_value < r.alpha / 4)

    def test_exact_posterior_not_flagged(self) -> None:
        """The exact posterior passes every test of the family (seed 20261202)."""
        r = run()
        self.assertFalse(r.flagged)
        self.assertEqual(r.flagged_tests, ())
        self.assertTrue(all(c.expected_count_ok for c in r.components))

    def test_narrow_posterior_flagged(self) -> None:
        """Standard deviations times 0.7: every test flagged, overconfident."""
        r = run(scale=0.7)
        self.assertEqual(r.flagged_tests, (0, 1, 2, 3))
        for comp in r.components:
            self.assertIn("overconfident", comp.patterns)

    def test_wide_posterior_flagged(self) -> None:
        """Standard deviations times 1.4: flagged, underconfident components."""
        r = run(scale=1.4)
        self.assertTrue(r.flagged)
        for comp in r.components:
            self.assertIn("underconfident", comp.patterns)

    def test_shifted_mean_flagged_in_that_component(self) -> None:
        """A 0.5-sd shift of component 0 flags component 0 and the quantity."""
        r = run(shift=(0.5, 0.0, 0.0))
        self.assertIn(0, r.flagged_tests)
        self.assertNotIn(1, r.flagged_tests)
        self.assertNotIn(2, r.flagged_tests)
        self.assertIn("posterior_too_high", r.components[0].patterns)

    def test_wrong_correlation_seen_only_by_the_joint_density(self) -> None:
        """Correct marginals with the correlation removed: only the quantity flags."""
        r = run(diag=True)
        self.assertEqual(r.flagged_tests, (3,))
        self.assertTrue(all(not c.flagged for c in r.components))
        assert r.quantity is not None
        self.assertLess(r.adjusted_p_values[3], 1e-6)

    def test_without_quantity(self) -> None:
        """A family of ``d`` tests when no quantity is given."""

        def prior(rng: random.Random) -> list[float]:
            """Draw a standard normal pair."""
            return [rng.gauss(0, 1), rng.gauss(0, 1)]

        def simulate(theta: list[float], rng: random.Random) -> list[float]:
            """Observe each component with unit noise."""
            return [t + rng.gauss(0, 1) for t in theta]

        def posterior(
            y: list[float], rng: random.Random, count: int
        ) -> list[list[float]]:
            """Exact posterior: mean ``y / 2``, variance 1/2."""
            return [[rng.gauss(v / 2, math.sqrt(0.5)) for v in y] for _ in range(count)]

        r = vector_sbc(
            prior,
            simulate,
            posterior,
            replications=800,
            draws=31,
            bins=8,
            seed=11,
        )
        self.assertIsNone(r.quantity)
        self.assertEqual(r.family_size, 2)
        self.assertFalse(r.flagged)

    def test_reproducible(self) -> None:
        """The same seed gives the same ranks, another seed does not."""
        k = {**KW, "replications": 200}
        a = conjugate_mvn_sbc(**k)
        b = conjugate_mvn_sbc(**k)
        c = conjugate_mvn_sbc(**{**k, "seed": 3})
        self.assertEqual(a.components[0].ranks, b.components[0].ranks)
        self.assertNotEqual(a.components[0].ranks, c.components[0].ranks)

    def test_invalid(self) -> None:
        """Bad shapes, scales and sizes are rejected."""
        with self.assertRaises(ValueError):
            conjugate_mvn_sbc(**{**KW, "posterior_scale": 0.0})
        with self.assertRaises(ValueError):
            conjugate_mvn_sbc(**{**KW, "posterior_shift": (0.0, 0.0)})
        with self.assertRaises(ValueError):
            conjugate_mvn_sbc(**{**KW, "noise_cov": ((1.0, 0.0), (0.0, 1.0))})
        with self.assertRaises(ValueError):
            conjugate_mvn_sbc(**{**KW, "observations": 0})
        with self.assertRaises(ValueError):
            conjugate_mvn_sbc(**{**KW, "bins": 10})


class PowerScalingClosedForm(unittest.TestCase):
    """The closed-form power-scaled posterior and its derivatives."""

    ARGS = {
        "prior_mean": 0.0,
        "prior_sd": 1.0,
        "noise_sd": 1.0,
        "observations": 1,
        "data_mean": 2.0,
    }

    def test_hand_case(self) -> None:
        """Prior N(0, 1), one reading 2 of noise 1: mean 1, sd 1/sqrt 2 at a = 1."""
        out = power_scaled_normal_posterior(**self.ARGS)
        self.assertAlmostEqual(out.mean, 1.0, delta=1e-12)
        self.assertAlmostEqual(out.sd, math.sqrt(0.5), delta=1e-12)
        self.assertAlmostEqual(out.dmean, -0.5, delta=1e-12)
        self.assertAlmostEqual(out.dsd, -(0.5**1.5) / 2.0, delta=1e-12)

    def test_general_power(self) -> None:
        """At a = 3: precision 4, mean 2/4, sd 1/2 recomputed by hand."""
        out = power_scaled_normal_posterior(power=3.0, **self.ARGS)
        self.assertAlmostEqual(out.mean, 0.5, delta=1e-12)
        self.assertAlmostEqual(out.sd, 0.5, delta=1e-12)

    def test_derivatives_match_central_differences(self) -> None:
        """Derivatives agree with central differences of the closed form."""
        args = {
            "prior_mean": 1.3,
            "prior_sd": 2.0,
            "noise_sd": 0.7,
            "observations": 4,
            "data_mean": -0.4,
        }
        for power in (0.5, 1.0, 2.5):
            h = 1e-5
            hi = power_scaled_normal_posterior(power=power + h, **args)
            lo = power_scaled_normal_posterior(power=power - h, **args)
            mid = power_scaled_normal_posterior(power=power, **args)
            self.assertAlmostEqual(mid.dmean, (hi.mean - lo.mean) / (2 * h), delta=1e-8)
            self.assertAlmostEqual(mid.dsd, (hi.sd - lo.sd) / (2 * h), delta=1e-8)

    def test_power_zero_is_likelihood_only(self) -> None:
        """As the power tends to 0 the posterior tends to ``N(ybar, s^2 / n)``."""
        out = power_scaled_normal_posterior(power=1e-12, **self.ARGS)
        self.assertAlmostEqual(out.mean, 2.0, delta=1e-10)
        self.assertAlmostEqual(out.sd, 1.0, delta=1e-10)

    def test_invalid(self) -> None:
        """Non-positive power, scale or count are rejected."""
        with self.assertRaises(ValueError):
            power_scaled_normal_posterior(power=0.0, **self.ARGS)
        with self.assertRaises(ValueError):
            power_scaled_normal_posterior(**{**self.ARGS, "prior_sd": 0.0})
        with self.assertRaises(ValueError):
            power_scaled_normal_posterior(**{**self.ARGS, "observations": 0})


class PowerScalingImportance(unittest.TestCase):
    """Importance estimates from posterior draws against the closed form."""

    ARGS = {
        "prior_mean": 0.0,
        "prior_sd": 1.5,
        "noise_sd": 1.0,
        "observations": 3,
        "data_mean": 0.8,
    }

    def estimate(self, power: float) -> tuple[PowerScalingEstimate, PowerScaledNormal]:
        """Return the estimate at ``power`` and the closed form at ``power``."""
        base = power_scaled_normal_posterior(**self.ARGS)
        rng = random.Random(20261202)
        draws = [rng.gauss(base.mean, base.sd) for _ in range(40000)]
        t0 = self.ARGS["prior_sd"]
        m0 = self.ARGS["prior_mean"]

        def log_prior(theta: float) -> float:
            """Return the normal log density up to a constant."""
            return -0.5 * ((theta - m0) / t0) ** 2

        est = power_scaling_importance(draws, log_prior, power=power)
        exact = power_scaled_normal_posterior(power=power, **self.ARGS)
        return est, exact

    def test_derivatives_within_mcse(self) -> None:
        """Derivatives at a = 1 within 4 MCSE of the closed form."""
        est, exact = self.estimate(1.0)
        base = power_scaled_normal_posterior(**self.ARGS)
        self.assertLess(abs(est.dmean - base.dmean), 4 * est.dmean_mcse)
        self.assertLess(abs(est.dsd - base.dsd), 4 * est.dsd_mcse)
        self.assertGreater(est.dmean_mcse, 0.0)
        self.assertAlmostEqual(est.ess, 40000.0, delta=1e-6)
        del exact

    def test_moments_at_other_powers_within_mcse(self) -> None:
        """Importance mean and sd at a = 0.5 and 2 within 4 MCSE."""
        for power in (0.5, 2.0):
            est, exact = self.estimate(power)
            self.assertLess(abs(est.mean - exact.mean), 4 * est.mean_mcse)
            self.assertLess(abs(est.sd - exact.sd), 4 * est.sd_mcse)
            self.assertLess(est.ess, 40000.0)

    def test_unit_power_is_plain_moments(self) -> None:
        """At a = 1 all weights equal ``1 / S``: the estimate is the sample moment."""
        rng = random.Random(5)
        draws = [rng.gauss(1.0, 2.0) for _ in range(500)]
        est = power_scaling_importance(draws, lambda t: -0.5 * t * t, power=1.0)
        mean = math.fsum(draws) / 500
        var = math.fsum((v - mean) ** 2 for v in draws) / 500
        self.assertAlmostEqual(est.mean, mean, delta=1e-12 * abs(mean))
        self.assertAlmostEqual(est.sd, math.sqrt(var), delta=1e-12 * math.sqrt(var))
        self.assertAlmostEqual(est.ess, 500.0, delta=1e-9)

    def test_invalid(self) -> None:
        """Too few draws and a non-positive power are rejected."""
        with self.assertRaises(ValueError):
            power_scaling_importance([0.0] * 5, lambda t: t, power=1.0)
        with self.assertRaises(ValueError):
            power_scaling_importance(
                [float(i) for i in range(20)], lambda t: t, power=0
            )


if __name__ == "__main__":
    unittest.main()
