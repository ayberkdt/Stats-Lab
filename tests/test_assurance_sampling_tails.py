"""Student-t and F tail probabilities where one side of the beta argument is tiny.

References: the tails are regularized incomplete beta values
``I_x(a, b)`` with ``x = nu/(nu + t^2)`` or ``x = d2/(d2 + d1 f)``
[REF-NIST-DLMF-BETA, Section 8.17]. The closed forms used here are the
Cauchy law (``nu = 1``: ``P(|T| >= t) = (2/pi) atan(1/t)``) and the law with
two degrees of freedom (``P(|T| >= t) = 1 - t/sqrt(2 + t^2)``, evaluated as
``2/(s (s + t))`` with ``s = sqrt(2 + t^2)``). The grid references are
``mpmath.betainc`` at 50 digits, evaluated from the side whose argument is
small. The relative tolerance of ``1e-11`` was fixed before the grid was run.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.inference.testing.sampling_distributions import (
    f_sf,
    student_t_sf,
    student_t_two_sided_p,
)

try:
    import mpmath
except ImportError:  # only the grid references need mpmath
    mpmath = None

_TOLERANCE = 1e-11
_T_VALUES = (1e-8, 1e-4, 0.01, 0.1, 0.3, 1.0, 2.0, 3.3, 5.0, 12.0, 40.0, 1e3)
_NU_VALUES = (0.5, 1.0, 1.5, 3.0, 17.0, 40.0, 100.0, 1e4, 1e8)
_F_VALUES = (1e-12, 1e-4, 0.01, 0.3, 1.0, 2.5, 10.0, 300.0, 1e6)
_DF_PAIRS = ((1, 1), (2, 5), (3, 40), (10, 10), (0.5, 100), (100, 0.5), (4, 1e6))


def _reference(a: object, b: object, numerator: object, other: object) -> object:
    """Return ``I_x(a, b)`` at ``x = numerator/(numerator + other)`` at 50 digits.

    References: [REF-NIST-DLMF-BETA, Section 8.17]; the reflection
    ``I_x(a, b) = 1 - I_(1-x)(b, a)`` is used when ``1 - x`` is the smaller
    argument, so the series is always summed at the small end.
    """
    total = numerator + other
    x = numerator / total
    y = other / total
    if y < x:
        return 1 - mpmath.betainc(b, a, 0, y, regularized=True)
    return mpmath.betainc(a, b, 0, x, regularized=True)


class ClosedFormTests(unittest.TestCase):
    """Tails with a closed form, including statistics whose square overflows."""

    def test_cauchy_tail_from_tiny_to_overflowing_statistics(self) -> None:
        """``nu = 1`` matches ``(2/pi) atan(1/t)`` over 460 orders of magnitude.

        References: the Cauchy distribution function; for ``t >= 1e155`` the
        square ``t^2`` is not a double, and the previous code returned zero.
        A tail of size ``p`` is formed as ``exp(log p)``, so its relative
        error grows with ``|log p|`` (``5e-14`` at ``p = 6e-301``); the bound
        of ``2e-13`` allows for that.
        """
        for t in (1e-160, 1e-8, 0.01, 1.0, 37.0, 1e8, 1e154, 1e155, 1e200, 1e300):
            with self.subTest(t=t):
                expected = (2.0 / math.pi) * math.atan2(1.0, t)
                got = student_t_two_sided_p(t, 1.0)
                self.assertLessEqual(abs(got - expected), 2e-13 * expected)
                self.assertLessEqual(
                    abs(student_t_sf(t, 1.0) - 0.5 * expected), 2e-13 * expected
                )

    def test_two_degrees_of_freedom(self) -> None:
        """``nu = 2`` matches ``2/(s (s + t))`` with ``s = sqrt(2 + t^2)``.

        References: the closed form of the t law with two degrees of
        freedom; beyond ``t = 1e154`` it reduces to ``1/t^2``, which is a
        subnormal double down to ``t = 1e161`` and is compared in units of
        the smallest double.
        """
        for t in (1e-8, 0.01, 1.0, 37.0, 1e8, 1e100, 1e150):
            with self.subTest(t=t):
                root = math.sqrt(2.0 + t * t)
                expected = 2.0 / (root * (root + t))
                got = student_t_two_sided_p(t, 2.0)
                self.assertLessEqual(abs(got - expected), 2e-13 * expected)
        for t, expected in ((1e155, 1e-310), (1e160, 1e-320), (1e170, 0.0)):
            with self.subTest(t=t):
                got = student_t_two_sided_p(t, 2.0)
                self.assertLessEqual(abs(got - expected), 4.0 * 5e-324)

    def test_half_degree_of_freedom_keeps_an_overflowing_statistic(self) -> None:
        """``nu = 1/2`` at ``t = 1e200`` is of order ``1e-100``, not zero.

        References: the leading term of the series,
        ``I_x(a, b) = x^a / (a B(a, b))`` for small ``x``
        [REF-NIST-DLMF-BETA, Equation 8.17.22 and Section 8.17(i)]; here
        ``a = 1/4``, ``b = 1/2`` and ``x = nu/t^2``.
        """
        log_beta = math.lgamma(0.25) + math.lgamma(0.5) - math.lgamma(0.75)
        for t in (1e160, 1e200, 1e300):
            with self.subTest(t=t):
                log_x = math.log(0.5) - 2.0 * math.log(t)
                expected = math.exp(0.25 * log_x - log_beta - math.log(0.25))
                got = student_t_two_sided_p(t, 0.5)
                self.assertGreater(got, 0.0)
                self.assertLessEqual(abs(got - expected), 1e-13 * expected)

    def test_f_tail_keeps_an_overflowing_scaled_statistic(self) -> None:
        """``d1 f`` beyond the double range leaves a tail of order ``f^(-d2/2)``.

        References: ``F(1, nu) = T(nu)^2``, so
        ``P(F >= f) = P(|T| >= sqrt(f))``; with ``d1 = 100`` and
        ``d2 = 1/2`` the product ``d1 f`` overflows at ``f = 1e307``.
        """
        self.assertGreater(f_sf(1e307, 100.0, 0.5), 0.0)
        for t in (0.01, 1.0, 5.0, 1e3):
            for nu in (0.5, 1.0, 3.0, 40.0):
                with self.subTest(t=t, nu=nu):
                    two_sided = student_t_two_sided_p(t, nu)
                    self.assertLessEqual(
                        abs(f_sf(t * t, 1.0, nu) - two_sided), 4e-13 * two_sided
                    )

    def test_small_statistic_with_many_degrees_of_freedom(self) -> None:
        """The probability near one keeps ``1 - p``, which is of order ``t``.

        References: ``1 - P(|T| >= t) = 2 t f(0) (1 + O(t^2))`` with the
        density ``f(0) = Gamma((nu + 1)/2) / (sqrt(nu pi) Gamma(nu/2))``.
        At ``t = 1e-4`` and ``nu = 1e8`` the previous code returned a
        probability wrong by ``4.3e-6``.
        """
        for t, nu in ((1e-4, 1e8), (1e-6, 40.0), (1e-8, 3.0)):
            with self.subTest(t=t, nu=nu):
                log_density = (
                    math.lgamma(0.5 * (nu + 1.0))
                    - math.lgamma(0.5 * nu)
                    - 0.5 * math.log(nu * math.pi)
                )
                complement = 2.0 * t * math.exp(log_density)
                got = 1.0 - student_t_two_sided_p(t, nu)
                self.assertLessEqual(abs(got - complement), 1e-6 * complement)


@unittest.skipIf(mpmath is None, "mpmath is not installed")
class GridTests(unittest.TestCase):
    """Tails against 50-digit references on a grid fixed in advance."""

    def setUp(self) -> None:
        """Set the working precision of the references."""
        mpmath.mp.dps = 50

    def test_student_t_grid(self) -> None:
        """Both t tails are within ``1e-11`` relative on 106 points.

        References: ``P(|T| >= t) = I_(nu/(nu + t^2))(nu/2, 1/2)``
        [REF-NIST-DLMF-BETA, Section 8.17]. At ``t = 1000`` with
        ``nu >= 1e4`` the tail is below the double range (``2e-10024`` at
        ``nu = 1e4``) and the function must return zero.
        """
        for t in _T_VALUES:
            for nu in _NU_VALUES:
                if t >= 1e3 and nu >= 1e4:
                    self.assertEqual(student_t_two_sided_p(t, nu), 0.0)
                    self.assertEqual(student_t_sf(t, nu), 0.0)
                    continue
                with self.subTest(t=t, nu=nu):
                    mt, mn = mpmath.mpf(t), mpmath.mpf(nu)
                    half = mpmath.mpf(1) / 2
                    reference = _reference(mn / 2, half, mn, mt * mt)
                    got = mpmath.mpf(student_t_two_sided_p(t, nu))
                    self.assertLessEqual(abs(got - reference), _TOLERANCE * reference)
                    upper = mpmath.mpf(student_t_sf(t, nu))
                    self.assertLessEqual(
                        abs(upper - reference / 2), _TOLERANCE * reference / 2
                    )

    def test_f_grid(self) -> None:
        """The F tail is within ``1e-11`` relative on 63 points.

        References: ``P(F >= f) = I_(d2/(d2 + d1 f))(d2/2, d1/2)``
        [REF-NIST-DLMF-BETA, Section 8.17].
        """
        for f in _F_VALUES:
            for d1, d2 in _DF_PAIRS:
                with self.subTest(f=f, d1=d1, d2=d2):
                    mf, a, b = mpmath.mpf(f), mpmath.mpf(d1), mpmath.mpf(d2)
                    reference = _reference(b / 2, a / 2, b, a * mf)
                    if reference < mpmath.mpf("1e-300"):
                        continue
                    got = mpmath.mpf(f_sf(f, d1, d2))
                    self.assertLessEqual(abs(got - reference), _TOLERANCE * reference)


if __name__ == "__main__":
    unittest.main()
