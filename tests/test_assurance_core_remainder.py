"""Scale and rounding defects of the core layer, the streaming moments and OLS.

Each class names one defect and checks it against an independent reference: a
closed form, exact ``fractions.Fraction`` arithmetic on the float inputs, or
mpmath at 50 digits (the classes that need it are skipped when it is absent).

References:
    [REF-WELFORD-1962], [REF-WEST-1979], [REF-GOLUB-VANLOAN-2013]. No new
    equation; every reference value is computed from the definitions.

"""

from __future__ import annotations

import hashlib
import json
import math
import random
import unittest
from fractions import Fraction

from uncertis.core._dense import dot_unchecked
from uncertis.core._scalar import normal_cdf
from uncertis.core.scales import is_admissible
from uncertis.numerics.linalg.krylov import lsqr
from uncertis.stats.descriptive.accumulator_state import AccumulatorStateError
from uncertis.stats.descriptive.streaming import (
    RunningMoments,
    WeightedRunningMoments,
)
from uncertis.stats.inference.regression.linear_models import fit_linear_model

try:
    import mpmath
except ImportError:  # the high-precision reference needs mpmath
    mpmath = None


@unittest.skipIf(mpmath is None, "mpmath is not installed")
class NormalCdfTailTests(unittest.TestCase):
    """``normal_cdf`` keeps full relative accuracy in the lower tail."""

    def test_relative_error_over_the_lower_tail(self) -> None:
        """2000 points of [-37, 0] agree with mpmath to 1e-15 (was 1.8e-13)."""
        mpmath.mp.dps = 50
        worst = 0.0
        for i in range(2000):
            z = -37.0 + 37.0 * i / 1999.0
            exact = mpmath.ncdf(mpmath.mpf(z))
            error = float(abs(mpmath.mpf(normal_cdf(z)) - exact) / exact)
            worst = max(worst, error)
        self.assertLess(worst, 1e-15)

    def test_value_at_minus_thirty(self) -> None:
        """The value at ``z = -30`` is correct to four ulps."""
        mpmath.mp.dps = 50
        exact = mpmath.ncdf(mpmath.mpf(-30))
        error = float(abs(mpmath.mpf(normal_cdf(-30.0)) - exact) / exact)
        self.assertLess(error, 4 * 2.0**-53)

    def test_ordinary_arguments_do_not_get_worse(self) -> None:
        """For ``|z| <= 5`` the error stays below 6e-16 (the old code reached 3e-15)."""
        mpmath.mp.dps = 50
        worst = 0.0
        for i in range(4001):
            z = -5.0 + 10.0 * i / 4000.0
            exact = mpmath.ncdf(mpmath.mpf(z))
            worst = max(worst, float(abs(mpmath.mpf(normal_cdf(z)) - exact) / exact))
        self.assertLess(worst, 6e-16)

    def test_special_values(self) -> None:
        """Zero, the infinities, nan and the far tails keep their meaning."""
        self.assertEqual(normal_cdf(0.0), 0.5)
        self.assertEqual(normal_cdf(math.inf), 1.0)
        self.assertEqual(normal_cdf(-math.inf), 0.0)
        self.assertTrue(math.isnan(normal_cdf(math.nan)))
        self.assertEqual(normal_cdf(-40.0), 0.0)
        self.assertEqual(normal_cdf(-1e300), 0.0)
        self.assertEqual(normal_cdf(1e300), 1.0)


class AdmissibleTransformationScaleTests(unittest.TestCase):
    """``is_admissible`` decides the same at every unit of the values."""

    ORIGINAL = (1.0, 2.0, 3.0)

    def _scaled(self, factor: float, values: tuple[float, ...]) -> list[float]:
        """Return the values multiplied by an exact power of two."""
        return [v * factor for v in values]

    def test_wrong_maps_are_refused_at_tiny_scale(self) -> None:
        """A map that is not similar, affine or the identity fails at 1e-20."""
        x = self._scaled(1e-20, self.ORIGINAL)
        self.assertFalse(
            is_admissible("ratio", x, self._scaled(1e-20, (2.0, 5.0, 6.0)))
        )
        self.assertFalse(
            is_admissible("interval", x, self._scaled(1e-20, (1.0, 2.5, 3.0)))
        )
        self.assertFalse(
            is_admissible("absolute", x, self._scaled(1e-20, (1.0, 2.5, 3.0)))
        )

    def test_right_maps_are_accepted_at_tiny_scale(self) -> None:
        """The exact similarity, affine map and identity pass at 1e-20."""
        x = self._scaled(1e-20, self.ORIGINAL)
        self.assertTrue(is_admissible("ratio", x, self._scaled(1e-20, (2.0, 4.0, 6.0))))
        self.assertTrue(
            is_admissible("interval", x, self._scaled(1e-20, (5.0, 7.0, 9.0)))
        )
        self.assertTrue(is_admissible("absolute", x, list(x)))

    def test_decisions_do_not_depend_on_a_power_of_two_unit(self) -> None:
        """Rescaling both sequences by ``2**k`` never changes the answer."""
        cases = {
            "ratio": [(2.0, 4.0, 6.0), (2.0, 5.0, 6.0), (2.0, 4.0 + 1e-9, 6.0)],
            "interval": [(5.0, 7.0, 9.0), (5.0, 7.5, 9.0), (5.0, 7.0 + 1e-9, 9.0)],
            "absolute": [(1.0, 2.0, 3.0), (1.0, 2.5, 3.0), (1.0, 2.0 + 1e-9, 3.0)],
        }
        for scale_type, images in cases.items():
            for image in images:
                answers = {
                    is_admissible(
                        scale_type,
                        self._scaled(2.0**k, self.ORIGINAL),
                        self._scaled(2.0**k, image),
                    )
                    for k in (-200, -60, 0, 60, 200)
                }
                with self.subTest(scale=scale_type, image=image):
                    self.assertEqual(len(answers), 1)


class DotUncheckedDocumentationTests(unittest.TestCase):
    """The documentation of ``dot_unchecked`` states what the routine does."""

    def test_cancellation_example_of_the_documentation(self) -> None:
        """The inner product that cancels to ``-2**-60`` is returned as ``0.0``."""
        e = 2.0**-30
        left, right = (1.0 + e, 1.0), (1.0 - e, -1.0)
        exact = sum(Fraction(a) * Fraction(b) for a, b in zip(left, right, strict=True))
        self.assertEqual(exact, -Fraction(1, 2**60))
        self.assertEqual(dot_unchecked(left, right), 0.0)

    def test_docstring_does_not_claim_correct_rounding(self) -> None:
        """The text names the rounded products and the condition-number bound."""
        doc = dot_unchecked.__doc__ or ""
        self.assertNotIn("a correctly rounded inner product", doc)
        self.assertIn("not the correctly rounded", doc)
        self.assertIn("cond", doc)
        self.assertIn("2^-60", doc)


def _exact_moments(
    values: list[float],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return the exact mean and central sums ``M2, M3, M4`` of floats."""
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / len(exact)
    return (
        mean,
        sum((v - mean) ** 2 for v in exact),
        sum((v - mean) ** 3 for v in exact),
        sum((v - mean) ** 4 for v in exact),
    )


def _exact_shape(values: list[float]) -> tuple[float, float, float, float]:
    """Return mean, population sd, skewness and excess kurtosis, exactly rounded.

    The data are divided by the power of two ``2**k`` of the largest magnitude
    first (exact), so the rational numbers stay representable as floats.
    """
    peak = max(abs(v) for v in values)
    k = math.frexp(peak)[1]
    scaled = [math.ldexp(v, -k) for v in values]
    mean, m2, m3, m4 = _exact_moments(scaled)
    n = len(values)
    sd = math.ldexp(math.sqrt(float(m2 / n)), k)
    skew = math.copysign(math.sqrt(float(m3 * m3 / m2**3)) * math.sqrt(n), float(m3))
    kurt = float(n * m4 / (m2 * m2)) - 3.0
    return math.ldexp(float(mean), k), sd, skew, kurt


class RunningMomentsExtremeScaleTests(unittest.TestCase):
    """``RunningMoments`` stays finite and accurate at extreme magnitudes."""

    STREAMS = {
        "near the largest double": [1.7e308, -1.7e308, 1.0e308, -0.5e308],
        "1e160": [1e160, 2e160, 3e160, 4e160, 9e160],
        "1e-160": [1e-160, 2e-160, 3e-160, 4e-160, 9e-160],
        "grows late": [1.0, 1.5, 1e200, -1e200, 3e200],
        "starts tiny": [0.0, 1e-200, 2e-200, 4e-200, 1e-200],
    }

    def _check(self, values: list[float], acc: RunningMoments) -> None:
        """Compare the public statistics with the exact reference."""
        mean, sd, skew, kurt = _exact_shape(values)
        self.assertTrue(math.isclose(acc.mean, mean, rel_tol=1e-13), acc.mean)
        self.assertTrue(
            math.isclose(acc.standard_deviation(), sd, rel_tol=1e-12),
            (acc.standard_deviation(), sd),
        )
        self.assertTrue(
            math.isclose(acc.skewness(), skew, rel_tol=1e-9, abs_tol=1e-12),
            (acc.skewness(), skew),
        )
        self.assertTrue(
            math.isclose(acc.excess_kurtosis(), kurt, rel_tol=1e-9, abs_tol=1e-12),
            (acc.excess_kurtosis(), kurt),
        )

    def test_one_pass_matches_the_exact_values(self) -> None:
        """Mean, standard deviation, skewness and kurtosis are exact to 1e-12."""
        for label, values in self.STREAMS.items():
            with self.subTest(stream=label):
                self._check(values, RunningMoments(values))

    def test_merge_matches_the_exact_values(self) -> None:
        """Two halves merged agree with the exact values of the whole."""
        for label, values in self.STREAMS.items():
            for cut in (1, 2, 3):
                with self.subTest(stream=label, cut=cut):
                    left = RunningMoments(values[:cut])
                    right = RunningMoments(values[cut:])
                    self._check(values, left.merge(right))
                    self._check(values, right.merge(left))

    def test_unrepresentable_variance_is_refused_by_name(self) -> None:
        """A variance above the largest double is a ValueError, not ``inf``."""
        acc = RunningMoments(self.STREAMS["1e160"])
        with self.assertRaises(ValueError) as caught:
            acc.variance()
        self.assertIn("largest double", str(caught.exception))
        self.assertTrue(math.isfinite(acc.standard_deviation()))

    def test_state_round_trip_continues_bit_identically(self) -> None:
        """A scaled state restores exactly and keeps updating identically."""
        values = self.STREAMS["1e160"]
        live = RunningMoments(values)
        state = json.loads(json.dumps(live.to_state()))
        self.assertNotEqual(state["scale_exponent"], 0)
        restored = RunningMoments.from_state(state)
        self.assertEqual(restored.to_state(), live.to_state())
        for extra in (7e160, -2e160):
            live.push(extra)
            restored.push(extra)
        self.assertEqual(restored.to_state(), live.to_state())

    def test_ordinary_state_has_no_scale_field_and_old_states_load(self) -> None:
        """Ordinary data write the old field set; a state without it loads."""
        live = RunningMoments([1.0, 2.0, 4.0, 8.0])
        state = live.to_state()
        self.assertNotIn("scale_exponent", state)
        self.assertEqual(RunningMoments.from_state(state).to_state(), state)

    def test_bad_scale_exponent_is_refused(self) -> None:
        """A non-integer or absurd exponent is an AccumulatorStateError."""
        state = RunningMoments(self.STREAMS["1e160"]).to_state()
        for bad in (1.5, True, "3", 10**6):
            broken = dict(state, scale_exponent=bad)
            with self.subTest(value=bad), self.assertRaises(AccumulatorStateError):
                RunningMoments.from_state(broken)

    def test_ordinary_data_are_bit_identical_to_the_unscaled_code(self) -> None:
        """1000 seeded pushes at four scales give the digest of the old code.

        The data are sums of three uniform variates, formed with additions and
        multiplications only, and the digest covers the quantities computed
        with ``+ - * /`` and ``sqrt``, so it does not depend on the C library.
        The skewness takes a power ``M_2^(3/2)`` from that library and is
        compared to rounding instead.
        """
        rng = random.Random(20261207)
        parts: list[str] = []
        skewness: list[float] = []
        for scale in (1.0, 1e-30, 1e30, 1e12):
            whole = RunningMoments()
            halves = (RunningMoments(), RunningMoments())
            for i in range(1000):
                x = (rng.random() + rng.random() + rng.random() - 1.5) * scale
                x += rng.choice([0, 5 * scale])
                whole.push(x)
                halves[i % 2].push(x)
            merged = halves[0].merge(halves[1])
            for acc in (whole, merged):
                parts += [
                    acc.mean.hex(),
                    acc.variance().hex(),
                    acc.excess_kurtosis().hex(),
                    acc.standard_deviation().hex(),
                    acc.standard_error().hex(),
                    acc.sum_of_squared_deviations.hex(),
                ]
                skewness.append(acc.skewness())
        digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
        # Computed once with the accumulator before the scale was introduced.
        self.assertEqual(
            digest,
            "c7ec4ab64a2092060e8617ab391765c93149d2550b7c5c9c6b24908e718d1626",
        )
        # The same run of the earlier accumulator.
        earlier = (
            0.04342669528296616,
            0.04342669528296614,
            -0.07237482865186626,
            -0.07237482865186613,
            0.01389500255980662,
            0.01389500255980643,
            0.028679299162409237,
            0.0286792991624093,
        )
        for got, old in zip(skewness, earlier, strict=True):
            self.assertLessEqual(abs(got - old), 4e-16 * abs(old))


# State written by the accumulator before the weight exponent was stored:
# pairs (1, 1), (2, 2), (4, 3), (7, 1.5).
LEGACY_WEIGHTED_STATE = {
    "count": 4,
    "excluded": {"nan": 0, "negative_infinity": 0, "positive_infinity": 0},
    "mean": "0x1.5555555555556p+1",
    "nonfinite_policy": "raise",
    "s": "0x1.daaaaaaaaaaaap+4",
    "schema_version": 1,
    "shift": "0x1.0000000000000p+0",
    "total_squared_weight": "0x1.0400000000000p+4",
    "total_weight": "0x1.e000000000000p+2",
    "type": "WeightedRunningMoments",
}


class WeightedMomentsStateTests(unittest.TestCase):
    """Saved weighted moments restore the effective sample size at any scale."""

    VALUES = (1.0, 2.0, 4.0, 7.0)
    FACTORS = (1.0, 2.0, 3.0, 1.5)

    def _build(self, scale: float) -> tuple[WeightedRunningMoments, float]:
        """Return the accumulator at a weight scale and the exact ESS."""
        weights = [scale * f for f in self.FACTORS]
        acc = WeightedRunningMoments(zip(self.VALUES, weights, strict=True))
        exact = Fraction(sum(Fraction(w) for w in weights)) ** 2 / sum(
            Fraction(w) ** 2 for w in weights
        )
        return acc, float(exact)

    def test_round_trip_at_weights_of_three_magnitudes(self) -> None:
        """ESS, mean and variances survive JSON at weights 1e-170, 1 and 1e170."""
        for scale in (1e-170, 1.0, 1e170):
            with self.subTest(scale=scale):
                live, exact_ess = self._build(scale)
                state = json.loads(json.dumps(live.to_state()))
                restored = WeightedRunningMoments.from_state(state)
                self.assertTrue(
                    math.isclose(
                        restored.effective_sample_size, exact_ess, rel_tol=1e-14
                    )
                )
                self.assertEqual(
                    restored.effective_sample_size, live.effective_sample_size
                )
                self.assertEqual(restored.mean, live.mean)
                self.assertEqual(restored.variance(), live.variance())
                self.assertEqual(restored.to_state(), live.to_state())
                live.push(3.0, scale)
                restored.push(3.0, scale)
                self.assertEqual(restored.to_state(), live.to_state())

    def test_scaled_fields_are_written_only_when_needed(self) -> None:
        """Ordinary weights keep the old field set; extreme ones add four."""
        ordinary = self._build(1.0)[0].to_state()
        self.assertNotIn("weight_exponent", ordinary)
        extreme = self._build(1e170)[0].to_state()
        for name in (
            "weight_exponent",
            "scaled_total_weight",
            "scaled_squared_weight",
            "scaled_s",
        ):
            self.assertIn(name, extreme)

    def test_state_written_before_the_fields_existed_still_loads(self) -> None:
        """A literal legacy state gives the values the old loader gave."""
        restored = WeightedRunningMoments.from_state(dict(LEGACY_WEIGHTED_STATE))
        self.assertEqual(restored.effective_sample_size.hex(), "0x1.bb13b13b13b14p+1")
        self.assertEqual(restored.variance().hex(), "0x1.fa4fa4fa4fa4fp+1")
        self.assertEqual(restored.mean.hex(), "0x1.d555555555556p+1")
        self.assertEqual(restored.to_state(), LEGACY_WEIGHTED_STATE)
        live, _ = self._build(1.0)
        self.assertEqual(live.to_state(), LEGACY_WEIGHTED_STATE)

    def test_partial_or_inconsistent_scale_fields_are_refused(self) -> None:
        """Dropping one scale field, or changing one, is an AccumulatorStateError."""
        state = self._build(1e170)[0].to_state()
        for name in (
            "weight_exponent",
            "scaled_total_weight",
            "scaled_squared_weight",
            "scaled_s",
        ):
            broken = dict(state)
            del broken[name]
            with self.subTest(dropped=name), self.assertRaises(AccumulatorStateError):
                WeightedRunningMoments.from_state(broken)
        for name in ("scaled_total_weight", "scaled_s"):
            changed = dict(state, **{name: (0.75).hex()})
            with self.subTest(changed=name), self.assertRaises(AccumulatorStateError):
                WeightedRunningMoments.from_state(changed)


class ExactlyConsistentFitTests(unittest.TestCase):
    """``fit_linear_model`` reports no noise statistics for an exact fit."""

    X = (0.0, 1.0, 2.0, 3.0, 4.0, 5.0)

    def _fit(self, intercept: float, slope: float):
        """Fit ``y = intercept + slope x`` given in exact binary fractions."""
        design = [[1.0, v] for v in self.X]
        return fit_linear_model(design, [intercept + slope * v for v in self.X])

    def test_noise_statistics_are_zero_and_infinite_by_convention(self) -> None:
        """Variance and errors are 0, R^2 is 1, t is inf and p is 0."""
        fit = self._fit(1.0, 2.0)
        self.assertEqual(fit.residual_sum_squares, 0.0)
        self.assertEqual(fit.residual_variance, 0.0)
        self.assertEqual(fit.residual_standard_error, 0.0)
        self.assertEqual(fit.standard_errors, (0.0, 0.0))
        self.assertEqual(fit.r_squared, 1.0)
        self.assertEqual(fit.adjusted_r_squared, 1.0)
        self.assertEqual(fit.t_values, (math.inf, math.inf))
        self.assertEqual(fit.p_values, (0.0, 0.0))
        self.assertEqual(fit.f_statistic, math.inf)
        self.assertEqual(fit.f_p_value, 0.0)
        for row in fit.covariance:
            self.assertEqual(row, (0.0, 0.0))
        self.assertTrue(math.isclose(fit.coefficients[1], 2.0, rel_tol=1e-14))

    def test_negative_coefficient_has_negative_infinite_t(self) -> None:
        """The sign of the estimate is kept in the infinite t statistic."""
        fit = self._fit(0.5, -2.0)
        self.assertEqual(fit.t_values, (math.inf, -math.inf))
        self.assertEqual(fit.p_values, (0.0, 0.0))

    def test_zero_coefficient_is_not_declared_significant(self) -> None:
        """An intercept that is zero to rounding gets t = 0 and p = 1, not inf."""
        fit = self._fit(0.0, 2.0)
        self.assertEqual(fit.t_values[0], 0.0)
        self.assertEqual(fit.p_values[0], 1.0)
        self.assertEqual(fit.t_values[1], math.inf)
        self.assertFalse(any(math.isnan(v) for v in fit.t_values + fit.p_values))

    def test_small_but_real_noise_is_still_estimated(self) -> None:
        """A residual of relative size 1e-9 is data, not rounding."""
        design = [[1.0, v] for v in self.X]
        y = [1.0 + 2.0 * v + 1e-9 * ((-1.0) ** i) for i, v in enumerate(self.X)]
        fit = fit_linear_model(design, y)
        self.assertGreater(fit.residual_sum_squares, 0.0)
        self.assertTrue(all(0.0 < e < 1e-6 for e in fit.standard_errors))
        self.assertTrue(all(math.isfinite(t) for t in fit.t_values))
        self.assertTrue(all(0.0 < p < 1.0 or p == 0.0 for p in fit.p_values))

    def test_scaled_responses_give_the_same_convention(self) -> None:
        """The convention does not depend on the unit of the response."""
        for factor in (2.0**-80, 2.0**80):
            with self.subTest(factor=factor):
                fit = self._fit(1.0 * factor, 2.0 * factor)
                self.assertEqual(fit.residual_variance, 0.0)
                self.assertEqual(fit.standard_errors, (0.0, 0.0))
                self.assertEqual(fit.t_values, (math.inf, math.inf))


class ConditionLimitStopTests(unittest.TestCase):
    """A stop at the condition limit is not reported as a success."""

    def test_status_and_success_flag_report_the_stop(self) -> None:
        """Hilbert 6 by 6 with a limit of 10: far from the solution, and said so."""
        size = 6
        matrix = [[1.0 / (i + j + 1) for j in range(size)] for i in range(size)]
        result = lsqr(matrix, [1.0] * size, condition_limit=10.0)
        self.assertEqual(result.stop_reason, "condition_limit")
        self.assertEqual(result.status, "singular")
        self.assertFalse(result.succeeded)
        exact = (-6.0, 210.0, -1680.0, 5040.0, -6300.0, 2772.0)
        distance = math.sqrt(
            sum((a - b) ** 2 for a, b in zip(result.solution, exact, strict=True))
        ) / math.sqrt(sum(a * a for a in exact))
        self.assertGreater(distance, 0.99)


if __name__ == "__main__":
    unittest.main()
