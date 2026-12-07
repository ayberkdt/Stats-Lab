"""Skewness and excess kurtosis must not depend on the scale or the offset of the data.

Both are ratios of central moments, ``g1 = m3 / m2^(3/2)`` and
``g2 = m4 / m2^2 - 3``, and are unchanged when the data are multiplied by a
positive number or shifted. The expected values are computed with
``fractions.Fraction``: the data are multiples of 1/1024, plus an offset that
is a power of two, so they are exact doubles and the exact moments involve no
rounding. ``g1`` is recovered from the exact rational ``g1^2 = m3^2 / m2^3``
and the sign of ``m3``; ``g2`` is a rational number directly.

The relative tolerance ``1e-12`` is far above the few units of ``2^-53`` that
the floating-point steps cost and far below the ``2e-3`` that the rounded mean
cost before the correction at an offset of ``2^40``.

References:
    [REF-JOANES-GILL-1998], Section 2 (the three conventions).

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.order import excess_kurtosis, skewness

BASE = [
    k / 1024.0
    for k in (-4096, -1500, -777, -64, 0, 33, 250, 901, 1200, 2048, 3001, 4096)
]
SCALES = (0, 66, -66, 200, -200, 332, -332, 500, -500, 531, -531, 664, -664, 997, -997)
OFFSETS = (0.0, 2.0**30, -(2.0**30), 2.0**40, -(2.0**40))


def _moments(values: list[float]) -> tuple[Fraction, Fraction, Fraction]:
    """Return the exact central moments ``m2``, ``m3`` and ``m4``.

    Args:
        values: Finite doubles.

    Returns:
        ``(1/n) sum (x - mean)^k`` for ``k = 2, 3, 4`` as fractions.

    """
    n = len(values)
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / n
    return tuple(sum((v - mean) ** k for v in exact) / n for k in (2, 3, 4))  # type: ignore[return-value]


def exact_skewness(values: list[float], kind: int = 1) -> float:
    """Return the Joanes-Gill skewness from exact rational moments.

    Args:
        values: Finite doubles, not all equal.
        kind: Convention 1, 2, or 3.

    Returns:
        ``g1``, ``G1`` or ``b1`` rounded once to a double.

    """
    n = len(values)
    m2, m3, _ = _moments(values)
    g1 = math.sqrt(float(m3 * m3 / (m2**3))) * (1 if m3 >= 0 else -1)
    if kind == 2:
        return g1 * math.sqrt(n * (n - 1)) / (n - 2)
    if kind == 3:
        return g1 * ((n - 1) / n) ** 1.5
    return g1


def exact_kurtosis(values: list[float], kind: int = 1) -> float:
    """Return the Joanes-Gill excess kurtosis from exact rational moments.

    Args:
        values: Finite doubles, not all equal.
        kind: Convention 1, 2, or 3.

    Returns:
        ``g2``, ``G2`` or ``b2`` rounded once to a double.

    """
    n = len(values)
    m2, _, m4 = _moments(values)
    g2 = m4 / (m2 * m2) - 3
    if kind == 2:
        return float(((n + 1) * g2 + 6) * (n - 1) / ((n - 2) * (n - 3)))
    if kind == 3:
        return float((g2 + 3) * (1 - Fraction(1, n)) ** 2 - 3)
    return float(g2)


def _close(got: float, want: float) -> bool:
    """Return whether ``got`` equals ``want`` to a relative ``1e-12``."""
    return abs(got - want) <= 1e-12 * abs(want)


class ShapeScaleTests(unittest.TestCase):
    """Moment ratios agree with exact arithmetic at every scale."""

    def test_unit_scale_matches_exact_value(self) -> None:
        """The three conventions match the rational computation."""
        for kind in (1, 2, 3):
            with self.subTest(kind=kind):
                self.assertTrue(
                    _close(skewness(BASE, type=kind), exact_skewness(BASE, kind))
                )
                self.assertTrue(
                    _close(excess_kurtosis(BASE, type=kind), exact_kurtosis(BASE, kind))
                )

    def test_scale_sweep(self) -> None:
        """Multiplying by 2^k, k from -997 to 997, does not change the values."""
        want_s = exact_skewness(BASE)
        want_k = exact_kurtosis(BASE)
        for k in SCALES:
            with self.subTest(k=k):
                data = [math.ldexp(v, k) for v in BASE]
                self.assertTrue(_close(skewness(data), want_s))
                self.assertTrue(_close(excess_kurtosis(data), want_k))

    def test_scale_sweep_other_conventions(self) -> None:
        """Types 2 and 3 follow type 1 at extreme scales."""
        for k in (-997, -531, 531, 997):
            data = [math.ldexp(v, k) for v in BASE]
            for kind in (2, 3):
                with self.subTest(k=k, kind=kind):
                    self.assertTrue(
                        _close(skewness(data, type=kind), exact_skewness(BASE, kind))
                    )
                    self.assertTrue(
                        _close(
                            excess_kurtosis(data, type=kind), exact_kurtosis(BASE, kind)
                        )
                    )

    def test_negative_scale_flips_skewness_only(self) -> None:
        """Reflecting the data negates the skewness and keeps the kurtosis."""
        for k in (-600, 0, 600):
            with self.subTest(k=k):
                data = [-math.ldexp(v, k) for v in BASE]
                self.assertTrue(_close(skewness(data), -exact_skewness(BASE)))
                self.assertTrue(_close(excess_kurtosis(data), exact_kurtosis(BASE)))

    def test_offset_sweep(self) -> None:
        """An offset up to 2^40 times the spread leaves the values exact."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                data = [v + offset for v in BASE]
                self.assertEqual([d - offset for d in data], BASE)
                self.assertTrue(_close(skewness(data), exact_skewness(data)))
                self.assertTrue(_close(excess_kurtosis(data), exact_kurtosis(data)))

    def test_offset_and_extreme_scale_together(self) -> None:
        """Offset and scale together still match the exact values."""
        for k in (-900, 900):
            for offset in (2.0**40, -(2.0**40)):
                with self.subTest(k=k, offset=offset):
                    data = [math.ldexp(v + offset, k) for v in BASE]
                    self.assertTrue(_close(skewness(data), exact_skewness(data)))
                    self.assertTrue(_close(excess_kurtosis(data), exact_kurtosis(data)))

    def test_zero_variance_only_for_equal_values(self) -> None:
        """Equal values are refused at any scale; two distinct values are not."""
        for k in (-1000, -664, 0, 500, 1000):
            with self.subTest(k=k):
                equal = [math.ldexp(0.1, k)] * 5
                with self.assertRaisesRegex(ValueError, "zero variance"):
                    skewness(equal)
                with self.assertRaisesRegex(ValueError, "zero variance"):
                    excess_kurtosis(equal)
                tiny = [1.0, 1.0, 1.0, 1.0 + 2.0**-52]
                data = [math.ldexp(v, k) for v in tiny]
                self.assertTrue(_close(skewness(data), exact_skewness(tiny)))
                self.assertTrue(_close(excess_kurtosis(data), exact_kurtosis(tiny)))


if __name__ == "__main__":
    unittest.main()
