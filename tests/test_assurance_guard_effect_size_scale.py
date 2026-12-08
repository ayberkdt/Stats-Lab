"""Effect sizes and the Durbin-Watson statistic must not depend on the unit of the data.

Cohen's d, Hedges' g and the Durbin-Watson statistic are ratios, so
multiplying every observation by a power of two leaves them unchanged; the
pooled standard deviation carries the unit and is multiplied by the same
power. The expected values come from exact rational arithmetic on the base
data, :class:`fractions.Fraction`: the pooled variance, the squared
difference of means and the Durbin-Watson ratio are rational, so each
expected float is one correctly rounded square root or division of an exact
value. Scaling by a power of two is exact in binary floating point, so the
scaled data are exact doubles and the exact answer is the same at every scale.

References:
    [REF-COHEN-1988, Chapter 2], [REF-HEDGES-1981],
    [REF-DURBIN-WATSON-1950]. Closed forms.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.regression.model_comparison import durbin_watson
from uncertis.stats.inference.testing.power import (
    cohens_d,
    hedges_correction,
    hedges_g,
    pooled_standard_deviation,
)

EXPONENTS = (-664, -531, -332, -64, 0, 64, 332, 531, 664, 900)
TOLERANCE = 1e-13


def dyadic(n: int, seed: int, shift: float = 0.0) -> list[float]:
    """Return ``n`` multiples of ``1/1024`` in ``[-4, 4]``, plus ``shift``.

    References:
        [REF-COHEN-1988, Chapter 2]. Test data only.

    """
    rng = random.Random(seed)
    return [rng.randrange(-4096, 4097) / 1024.0 + shift for _ in range(n)]


def scaled(values: list[float], exponent: int) -> list[float]:
    """Return the values multiplied by ``2**exponent`` (exact).

    References:
        [REF-COHEN-1988, Chapter 2]. Test data only.

    """
    return [math.ldexp(v, exponent) for v in values]


def exact_variance(values: list[float]) -> Fraction:
    """Return the exact unbiased sample variance.

    References:
        [REF-CASELLA-BERGER-2002, Chapter 11]. Closed form.

    """
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / len(exact)
    return sum((v - mean) ** 2 for v in exact) / (len(exact) - 1)


def exact_pooled_variance(a: list[float], b: list[float]) -> Fraction:
    """Return the exact pooled variance of two samples.

    References:
        [REF-CASELLA-BERGER-2002, Chapter 11]. Closed form.

    """
    return ((len(a) - 1) * exact_variance(a) + (len(b) - 1) * exact_variance(b)) / (
        len(a) + len(b) - 2
    )


def exact_two_sample_d(a: list[float], b: list[float]) -> float:
    """Return ``d = (mean_a - mean_b)/s_p`` from the exact squared ratio.

    References:
        [REF-COHEN-1988, Chapter 2]. Closed form.

    """
    gap = sum(Fraction(v) for v in a) / len(a) - sum(Fraction(v) for v in b) / len(b)
    ratio = gap * gap / exact_pooled_variance(a, b)
    return math.copysign(math.sqrt(float(ratio)), float(gap))


class EffectSizeScaleTests(unittest.TestCase):
    """Effect sizes are the same at every power-of-two scale of the data."""

    def setUp(self) -> None:
        """Create two samples with different means and spreads."""
        self.a = dyadic(9, 51)
        self.b = [v + 1.5 for v in dyadic(11, 52)]

    def test_pooled_standard_deviation_carries_the_unit(self) -> None:
        """``s_p`` at scale ``2^k`` is ``2^k`` times the exact base value."""
        base = math.sqrt(float(exact_pooled_variance(self.a, self.b)))
        for exponent in EXPONENTS:
            with self.subTest(exponent=exponent):
                got = pooled_standard_deviation(
                    scaled(self.a, exponent), scaled(self.b, exponent)
                )
                self.assertAlmostEqual(
                    got / math.ldexp(base, exponent), 1.0, delta=TOLERANCE
                )

    def test_cohens_d_is_a_ratio(self) -> None:
        """Two-sample, one-sample and paired ``d`` equal the exact base values."""
        want_two = exact_two_sample_d(self.a, self.b)
        sample = self.b
        gap = sum(Fraction(v) for v in sample) / len(sample)
        want_one = math.sqrt(float(gap * gap / exact_variance(sample)))
        paired_a, paired_b = dyadic(10, 53), dyadic(10, 54)
        differences = [x - y for x, y in zip(paired_a, paired_b, strict=True)]
        mean_diff = sum(Fraction(v) for v in differences) / len(differences)
        want_paired = math.copysign(
            math.sqrt(float(mean_diff**2 / exact_variance(differences))),
            float(mean_diff),
        )
        for exponent in EXPONENTS:
            with self.subTest(exponent=exponent):
                two = cohens_d(scaled(self.a, exponent), scaled(self.b, exponent))
                one = cohens_d(scaled(sample, exponent))
                paired = cohens_d(
                    scaled(paired_a, exponent), scaled(paired_b, exponent), paired=True
                )
                self.assertAlmostEqual(two / want_two, 1.0, delta=TOLERANCE)
                self.assertAlmostEqual(one / want_one, 1.0, delta=TOLERANCE)
                self.assertAlmostEqual(paired / want_paired, 1.0, delta=TOLERANCE)

    def test_one_sample_reference_value_is_in_the_unit_of_the_data(self) -> None:
        """``null_value`` is scaled with the data: ``d`` is unchanged."""
        sample = self.b
        want = cohens_d(sample, null_value=0.75)
        for exponent in (-664, -531, 531, 664):
            with self.subTest(exponent=exponent):
                got = cohens_d(
                    scaled(sample, exponent), null_value=math.ldexp(0.75, exponent)
                )
                self.assertAlmostEqual(got / want, 1.0, delta=TOLERANCE)

    def test_hedges_g_is_the_corrected_ratio(self) -> None:
        """``g = J(m) d`` with the exact ``d`` at every scale."""
        m = len(self.a) + len(self.b) - 2
        want = hedges_correction(float(m)) * exact_two_sample_d(self.a, self.b)
        for exponent in EXPONENTS:
            with self.subTest(exponent=exponent):
                got = hedges_g(scaled(self.a, exponent), scaled(self.b, exponent))
                self.assertAlmostEqual(got / want, 1.0, delta=TOLERANCE)

    def test_offset_data_keep_their_value_at_ordinary_scale(self) -> None:
        """Neighbour: ordinary data far from zero still give the exact ``d``."""
        a, b = dyadic(9, 51, 2.0**20), dyadic(11, 52, 2.0**20 + 1.5)
        want = exact_two_sample_d(dyadic(9, 51), [v + 1.5 for v in dyadic(11, 52)])
        self.assertAlmostEqual(cohens_d(a, b) / want, 1.0, delta=1e-9)

    def test_constant_samples_still_refused(self) -> None:
        """Samples without variation at any scale keep the 'zero' refusal."""
        for exponent in (-664, 0, 664):
            with self.subTest(exponent=exponent):
                constant = [math.ldexp(3.0, exponent)] * 4
                with self.assertRaisesRegex(ValueError, "zero"):
                    pooled_standard_deviation(constant, constant)
                with self.assertRaisesRegex(ValueError, "positive variation"):
                    cohens_d(constant)

    def test_unrepresentable_pooled_deviation_is_refused_with_a_reason(self) -> None:
        """A pooled deviation beyond the float range is refused, not wrapped."""
        big = [1.7e308, -1.7e308, 1.7e308, -1.7e308]
        with self.assertRaisesRegex(ValueError, "representable"):
            pooled_standard_deviation(big, big)


class DurbinWatsonScaleTests(unittest.TestCase):
    """The Durbin-Watson statistic is a ratio of sums of squares."""

    def test_ratio_is_the_same_at_every_scale(self) -> None:
        """``d`` equals the exact rational ratio at scales ``2^-664`` to ``2^900``."""
        values = dyadic(16, 61)
        exact = [Fraction(v) for v in values]
        numerator = sum((b - a) ** 2 for a, b in zip(exact, exact[1:], strict=False))
        want = float(numerator / sum(v * v for v in exact))
        for exponent in EXPONENTS:
            with self.subTest(exponent=exponent):
                got = durbin_watson(scaled(values, exponent))
                self.assertAlmostEqual(got / want, 1.0, delta=TOLERANCE)

    def test_zero_residuals_still_refused(self) -> None:
        """All-zero residuals keep their refusal."""
        with self.assertRaisesRegex(ValueError, "zero"):
            durbin_watson([0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
