"""Pearson correlations must not depend on the scale or the origin of a sample.

A correlation is unchanged when either sample is multiplied by a positive
constant or moved by a constant. The checks use two fixed samples whose
entries are multiples of 1/1024, so every scaled or shifted copy by a power of
two is exactly representable and the exact correlation is the same number for
all of them. That number is computed once with ``fractions.Fraction``:
``s_ab / sqrt(s_aa s_bb)`` with the sums of centred products taken in exact
rational arithmetic, the square root being the only rounded step (relative
error at most 2**-53 after the conversion to float).

References:
    [EQ-MEAS-AGR-002], [EQ-MEAS-QC-005]. The expected value is the exact
    rational evaluation of the textbook definition.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.comparison.agreement import pearson_correlation
from uncertis.measurement.data.quality import pairwise_correlation

UNITS_A = [1523, -2210, 3891, -402, 77, 2950, -3120, 1004, -1777, 3302, -655, 2418]
UNITS_B = [-980, 1450, 2230, -3011, 640, 1815, -2660, 3907, -125, -1432, 2788, 395]
SAMPLE_A = [v / 1024.0 for v in UNITS_A]
SAMPLE_B = [v / 1024.0 for v in UNITS_B]

TOLERANCE = 1e-14
"""Relative tolerance: a few units of 2**-53 for the exact value, the scaled
sums and the final division, each rounded once."""

SCALE_EXPONENTS = (-1000, -332, -100, 0, 100, 332, 1000)


def exact_correlation(first: list[int], second: list[int]) -> float:
    """Return the correlation of two integer samples by exact arithmetic.

    References:
        [EQ-MEAS-AGR-002]. Sums of centred products in ``Fraction``.

    """
    n = len(first)
    mean_a = Fraction(sum(first), n)
    mean_b = Fraction(sum(second), n)
    s_ab = sum((x - mean_a) * (y - mean_b) for x, y in zip(first, second, strict=True))
    s_aa = sum((x - mean_a) ** 2 for x in first)
    s_bb = sum((y - mean_b) ** 2 for y in second)
    return float(s_ab) / math.sqrt(float(s_aa * s_bb))


EXPECTED = exact_correlation(UNITS_A, UNITS_B)


def scaled(sample: list[float], exponent: int, offset: float = 0.0) -> list[float]:
    """Return ``2**exponent * (offset + v)``, exact for these samples."""
    return [math.ldexp(offset + v, exponent) for v in sample]


class PearsonScaleTests(unittest.TestCase):
    """``agreement.pearson_correlation`` for samples of any magnitude."""

    def test_unscaled_value_is_the_exact_one(self) -> None:
        """The neighbour at unit scale, where the old code already worked."""
        self.assertAlmostEqual(
            pearson_correlation(SAMPLE_A, SAMPLE_B) / EXPECTED, 1.0, delta=TOLERANCE
        )

    def test_scale_of_each_sample_separately(self) -> None:
        """Every pair of binary scales from 2**-1000 to 2**1000 gives one value."""
        for ea in SCALE_EXPONENTS:
            for eb in SCALE_EXPONENTS:
                with self.subTest(a=ea, b=eb):
                    got = pearson_correlation(
                        scaled(SAMPLE_A, ea), scaled(SAMPLE_B, eb)
                    )
                    self.assertAlmostEqual(got / EXPECTED, 1.0, delta=TOLERANCE)

    def test_negative_association_keeps_its_sign(self) -> None:
        """A negated second sample negates the value at extreme scales."""
        for exponent in (-1000, 332, 1000):
            with self.subTest(exponent=exponent):
                got = pearson_correlation(
                    scaled(SAMPLE_A, exponent),
                    [-v for v in scaled(SAMPLE_B, -exponent // 2)],
                )
                self.assertAlmostEqual(got / -EXPECTED, 1.0, delta=TOLERANCE)

    def test_offset_up_to_2_pow_40_at_several_scales(self) -> None:
        """A common or separate offset of either sign does not move the value."""
        for exponent in (-900, 0, 900):
            for shift in (20, 40, -40):
                for other in (0, 40):
                    with self.subTest(exponent=exponent, shift=shift, other=other):
                        got = pearson_correlation(
                            scaled(SAMPLE_A, exponent, math.ldexp(1.0, shift)),
                            scaled(SAMPLE_B, exponent, math.ldexp(1.0, other)),
                        )
                        self.assertAlmostEqual(got / EXPECTED, 1.0, delta=TOLERANCE)

    def test_constant_sample_is_still_refused(self) -> None:
        """Only a constant sample has no correlation, at any scale or offset."""
        for exponent in (-1000, 0, 332, 1000):
            constant = [math.ldexp(1.5, exponent)] * len(SAMPLE_A)
            with self.subTest(exponent=exponent):
                with self.assertRaises(ValueError):
                    pearson_correlation(constant, scaled(SAMPLE_B, exponent))
                with self.assertRaises(ValueError):
                    pearson_correlation(scaled(SAMPLE_A, exponent), constant)
        with self.assertRaises(ValueError):
            pearson_correlation([2.0**40] * 5, SAMPLE_B[:5])


class PairwiseCorrelationScaleTests(unittest.TestCase):
    """``quality.pairwise_correlation`` for columns of any magnitude."""

    def rows(self, ea: int, eb: int) -> list[list[float | None]]:
        """Return the two samples as rows, scaled separately by columns."""
        return [
            [math.ldexp(u, ea), math.ldexp(v, eb)]
            for u, v in zip(SAMPLE_A, SAMPLE_B, strict=True)
        ]

    def test_off_diagonal_entry_at_every_scale(self) -> None:
        """Both off-diagonal entries equal the exact correlation."""
        for ea in SCALE_EXPONENTS:
            for eb in SCALE_EXPONENTS:
                with self.subTest(a=ea, b=eb):
                    result = pairwise_correlation(self.rows(ea, eb))
                    self.assertEqual(result.matrix[0][0], 1.0)
                    self.assertAlmostEqual(
                        result.matrix[0][1] / EXPECTED, 1.0, delta=TOLERANCE
                    )
                    self.assertAlmostEqual(
                        result.matrix[1][0] / EXPECTED, 1.0, delta=TOLERANCE
                    )

    def test_offset_up_to_2_pow_40(self) -> None:
        """A large common offset does not move the correlation."""
        for shift in (20, 40, -40):
            with self.subTest(shift=shift):
                offset = math.ldexp(1.0, shift)
                rows: list[list[float | None]] = [
                    [offset + u, offset + v]
                    for u, v in zip(SAMPLE_A, SAMPLE_B, strict=True)
                ]
                got = pairwise_correlation(rows).matrix[0][1]
                self.assertAlmostEqual(got / EXPECTED, 1.0, delta=TOLERANCE)

    def test_missing_values_and_constant_column(self) -> None:
        """Missing entries are skipped; a constant column gives ``nan``."""
        rows: list[list[float | None]] = [
            [math.ldexp(u, 332), math.ldexp(v, -332), 7.0]
            for u, v in zip(SAMPLE_A, SAMPLE_B, strict=True)
        ]
        rows[3][1] = None
        result = pairwise_correlation(rows)
        keep = [i for i in range(len(rows)) if i != 3]
        expected = exact_correlation(
            [UNITS_A[i] for i in keep], [UNITS_B[i] for i in keep]
        )
        self.assertAlmostEqual(result.matrix[0][1] / expected, 1.0, delta=TOLERANCE)
        self.assertEqual(result.counts[0][1], len(rows) - 1)
        self.assertTrue(math.isnan(result.matrix[0][2]))
        self.assertTrue(math.isnan(result.matrix[2][1]))


if __name__ == "__main__":
    unittest.main()
