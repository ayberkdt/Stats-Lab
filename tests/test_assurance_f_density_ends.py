"""The F log-density where ``nu1 x`` overflows or ``nu1 x / (nu1 x + nu2)`` underflows.

References: with ``a = nu1/2`` and ``b = nu2/2`` the density is
``f(x) = (nu1/nu2)^a x^(a - 1) (1 + nu1 x / nu2)^(-(a + b)) / B(a, b)``
[REF-JKB-1995, Chapter 27]. Two cases have a closed form without a beta
function: ``nu1 = 2`` gives ``f(x) = (1 + 2 x / nu2)^(-(b + 1))`` and
``nu2 = 2`` gives ``f(x) = a^(a + 1) x^(a - 1) (1 + a x)^(-(a + 1))``. The
grid is compared with the general form evaluated by mpmath at 50 digits; its
tolerance of ``1e-13`` (relative to ``max(1, |log f|)``) was fixed before the
grid was run.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import FisherF

try:
    import mpmath
except ImportError:  # only the grid needs mpmath
    mpmath = None

_POINTS = (
    5e-324,
    1e-320,
    1e-310,
    2.3e-308,
    1e-300,
    1e-200,
    1e-10,
    0.3,
    1.0,
    4.0,
    1e10,
    1e200,
    1e300,
    1e306,
    1.7e308,
)
_SHAPES = (
    (0.0196, 0.0102),
    (2.0, 3.0),
    (0.5, 40.0),
    (7.0, 0.3),
    (1e-3, 1e3),
    (300.0, 2.0),
    (3e5, 4.0),
    (5.0, 2e5),
)


def _log1p_of(log_ratio: float) -> float:
    """Return ``log(1 + e^t)`` without overflow for a large ``t``.

    References:
        [REF-NIST-DLMF, Section 4.2]. No equation of the library is used.

    """
    if log_ratio > 0.0:
        return log_ratio + math.log1p(math.exp(-log_ratio))
    return math.log1p(math.exp(log_ratio))


class ClosedFormTests(unittest.TestCase):
    """Two families whose density needs no beta function."""

    def test_two_numerator_degrees_of_freedom(self) -> None:
        """``nu1 = 2``: ``log f(x) = -(nu2/2 + 1) log(1 + 2 x / nu2)``.

        References:
            [REF-JKB-1995, Chapter 27]. At ``x = 5e-324`` the previous code
            returned ``0.405`` for ``nu2 = 3`` (exact ``0``), and at
            ``x = 1.7e308`` it returned ``-inf`` (exact ``-1773.3``).

        """
        for nu2 in (0.3, 3.0, 40.0, 2e5):
            for x in _POINTS:
                with self.subTest(nu2=nu2, x=x):
                    log_ratio = math.log(2.0) + math.log(x) - math.log(nu2)
                    expected = -(0.5 * nu2 + 1.0) * _log1p_of(log_ratio)
                    got = FisherF(2.0, nu2).log_pdf(x)
                    self.assertLessEqual(
                        abs(got - expected), 1e-13 * max(1.0, abs(expected))
                    )

    def test_two_denominator_degrees_of_freedom(self) -> None:
        """``nu2 = 2``: ``f(x) = a^(a + 1) x^(a - 1) (1 + a x)^(-(a + 1))``.

        References:
            [REF-JKB-1995, Chapter 27], with ``a = nu1/2`` and
            ``B(a, 1) = 1/a``.

        """
        for nu1 in (0.02, 1.0, 7.0, 300.0):
            a = 0.5 * nu1
            for x in _POINTS:
                with self.subTest(nu1=nu1, x=x):
                    log_ratio = math.log(a) + math.log(x)
                    expected = (
                        (a + 1.0) * math.log(a)
                        + (a - 1.0) * math.log(x)
                        - (a + 1.0) * _log1p_of(log_ratio)
                    )
                    got = FisherF(nu1, 2.0).log_pdf(x)
                    self.assertLessEqual(
                        abs(got - expected), 1e-13 * max(1.0, abs(expected))
                    )

    def test_smallest_double_with_small_degrees_of_freedom(self) -> None:
        """The point ``5e-324`` no longer raises for ``nu = (0.0196, 0.0102)``.

        References:
            [REF-JKB-1995, Chapter 27]. The quantile of this law at a small
            probability is the smallest double; the log-density there raised
            ``ValueError: math domain error``. The density is of order
            ``x^(a - 1)``, so the value must be near ``-(a - 1) 744.44``.

        """
        law = FisherF(0.0196, 0.0102)
        value = law.log_pdf(5e-324)
        self.assertTrue(math.isfinite(value))
        self.assertLessEqual(abs(value - 731.4535477688), 1e-9)
        self.assertEqual(law.pdf(5e-324), math.inf)

    def test_reciprocal_symmetry(self) -> None:
        """``f_(nu1, nu2)(x) = f_(nu2, nu1)(1/x) / x^2`` across the whole range.

        References:
            [REF-JKB-1995, Chapter 27]: the reciprocal of an F variable is an
            F variable with the degrees of freedom exchanged.

        """
        for nu1, nu2 in ((0.5, 40.0), (7.0, 0.3), (3.0, 11.0)):
            for x in (1e-300, 1e-200, 1e-10, 0.3, 4.0, 1e10, 1e200, 1e300):
                with self.subTest(nu1=nu1, nu2=nu2, x=x):
                    left = FisherF(nu1, nu2).log_pdf(x)
                    right = FisherF(nu2, nu1).log_pdf(1.0 / x) - 2.0 * math.log(x)
                    self.assertLessEqual(abs(left - right), 1e-12 * max(1.0, abs(left)))


@unittest.skipIf(mpmath is None, "mpmath is not installed")
class GridTests(unittest.TestCase):
    """The general form at 50 digits on a grid fixed in advance."""

    def test_log_density_grid(self) -> None:
        """120 points are within ``1e-13`` of the 50-digit value.

        References:
            [REF-JKB-1995, Chapter 27]. On the previous code 20 of these
            points were wrong: 6 raised, 7 returned ``-inf`` for a finite
            log-density, and 7 were off by ``1e-12`` to ``0.4``.

        """
        mpmath.mp.dps = 50
        for nu1, nu2 in _SHAPES:
            for x in _POINTS:
                with self.subTest(nu1=nu1, nu2=nu2, x=x):
                    n1, n2, point = mpmath.mpf(nu1), mpmath.mpf(nu2), mpmath.mpf(x)
                    a, b = n1 / 2, n2 / 2
                    reference = (
                        a * mpmath.log(n1 / n2)
                        + (a - 1) * mpmath.log(point)
                        - (a + b) * mpmath.log1p(n1 * point / n2)
                        - mpmath.log(mpmath.beta(a, b))
                    )
                    got = mpmath.mpf(FisherF(nu1, nu2).log_pdf(x))
                    self.assertLessEqual(
                        abs(got - reference), 1e-13 * max(1, abs(reference))
                    )


if __name__ == "__main__":
    unittest.main()
