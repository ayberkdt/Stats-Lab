"""Accuracy assurance for the Poisson, binomial, negative binomial, hypergeometric laws.

The log-mass of these laws must not subtract large logarithms: a difference of
``lgamma`` values loses digits in proportion to the count, and the absolute
error reaches order one at counts near ``1e15``. The references are exact
``mpmath`` evaluations (80 digits) of the defining formulas at the float
parameters, closed finite sums for integer-target negative binomial tails, and
sums of reference masses for the hypergeometric distribution function.

Fixed tolerances (chosen before the fix): ``log_pmf`` absolute error at most
``1e-13 * max(1, |log_pmf|) + 4e-16 * TERMS``; probability sums within
``SUM_TOL`` of one; negative binomial survival and hypergeometric
distribution function relative errors at most ``SF_RTOL`` and ``CDF_RTOL``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import (
    Binomial,
    Hypergeometric,
    NegativeBinomial,
    Poisson,
)
from uncertis.stats.distributions._saddle import deviance_term, stirling_error

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_REFERENCE_DIGITS = 80


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = _REFERENCE_DIGITS


mpmath.mp.dps = _REFERENCE_DIGITS

TERMS = 8
RTOL_LOG = 1e-13
ATOL_TERM = 4e-16
SUM_TOL = 1e-13
SF_RTOL = 1e-13
CDF_RTOL = 1e-11
DEVIANCE_RTOL = 3e-15


def _tolerance(reference: float) -> float:
    """Return the allowed absolute error of a log mass with value ``reference``."""
    return RTOL_LOG * max(1.0, abs(reference)) + ATOL_TERM * TERMS


def _lg(x):
    """Return ``loggamma(x)`` in the working precision."""
    return mpmath.loggamma(mpmath.mpf(x))


def _lcomb(n, k):
    """Return ``log C(n, k)``."""
    return _lg(n + 1) - _lg(k + 1) - _lg(n - k + 1)


def _ref_poisson(k, lam):
    """Return the exact Poisson log mass at the float rate."""
    return k * mpmath.log(mpmath.mpf(lam)) - mpmath.mpf(lam) - _lg(k + 1)


def _ref_binomial(k, n, p):
    """Return the exact binomial log mass at the float probability."""
    p = mpmath.mpf(p)
    return _lcomb(n, k) + k * mpmath.log(p) + (n - k) * mpmath.log(1 - p)


def _ref_negative_binomial(k, r, p):
    """Return the exact negative binomial log mass at the float probability."""
    p = mpmath.mpf(p)
    return _lg(k + r) - _lg(k + 1) - _lg(r) + r * mpmath.log(p) + k * mpmath.log(1 - p)


def _ref_hypergeometric(k, population, good, draws):
    """Return the exact hypergeometric log mass."""
    return (
        _lcomb(good, k)
        + _lcomb(population - good, draws - k)
        - _lcomb(population, draws)
    )


def _plain_poisson(k, lam):
    """Return the Poisson log mass written as a difference of logarithms."""
    return k * math.log(lam) - lam - math.lgamma(k + 1.0)


class _MassCase(unittest.TestCase):
    """Shared assertion for a library log mass against its reference."""

    def assert_log_mass(self, value, reference, label):
        """Assert ``value`` is within the fixed tolerance of ``reference``."""
        error = abs(mpmath.mpf(value) - reference)
        self.assertLessEqual(
            float(error), _tolerance(float(reference)), f"{label}: {value!r}"
        )


class VerifiedFailureTests(_MassCase):
    """The measured failures of the plain ``lgamma`` formulas, at the mean."""

    def test_poisson_at_mean(self):
        """Poisson log mass at ``k = lam`` for rates 1e6 to 1e15."""
        for lam in (1e6, 1e9, 1e12, 1e15):
            k = int(lam)
            self.assert_log_mass(
                Poisson(lam).log_pmf(k), _ref_poisson(k, lam), f"Poisson({lam:g})"
            )

    def test_binomial_at_mean(self):
        """Binomial log mass at the mean for 1e4 to 1e15 trials."""
        for n, p, k in (
            (10**4, 0.3, 3000),
            (10**6, 0.5, 5 * 10**5),
            (10**9, 0.5, 5 * 10**8),
            (10**12, 0.5, 5 * 10**11),
            (10**15, 0.5, 5 * 10**14),
        ):
            self.assert_log_mass(
                Binomial(n, p).log_pmf(k), _ref_binomial(k, n, p), f"Binomial({n})"
            )

    def test_negative_binomial_large(self):
        """Negative binomial log mass at large targets."""
        for r, p in ((10**9, 0.5), (10**12, 0.001), (10**6, 0.3)):
            k = int(r * (1 - p) / p)
            self.assert_log_mass(
                NegativeBinomial(r, p).log_pmf(k),
                _ref_negative_binomial(k, r, p),
                f"NegativeBinomial({r}, {p})",
            )

    def test_hypergeometric_large(self):
        """Hypergeometric log mass above the exact-arithmetic population limit."""
        for population, good, draws, k in (
            (10**4, 5000, 100, 50),
            (10**6, 3 * 10**5, 10**3, 300),
            (10**9, 5 * 10**8, 10**5, 5 * 10**4),
            (10**12, 10**6, 10**6, 0),
        ):
            self.assert_log_mass(
                Hypergeometric(population, good, draws).log_pmf(k),
                _ref_hypergeometric(k, population, good, draws),
                f"Hypergeometric({population}, {good}, {draws}) k={k}",
            )

    def test_pmf_sum_binomial(self):
        """The binomial masses sum to one for 1e4 trials."""
        law = Binomial(10**4, 0.3)
        self.assertAlmostEqual(
            math.fsum(law.pmf(k) for k in range(10**4 + 1)), 1.0, delta=SUM_TOL
        )

    def test_negative_control_plain_formula_fails(self):
        """The same assertion fails for the plain ``lgamma`` formula at 1e12."""
        lam = 1e12
        k = int(lam)
        error = abs(mpmath.mpf(_plain_poisson(k, lam)) - _ref_poisson(k, lam))
        self.assertGreater(float(error), _tolerance(float(_ref_poisson(k, lam))))


class SweepTests(_MassCase):
    """Log-spaced parameter sweeps at the mean, at five deviations and at edges."""

    def test_poisson_sweep(self):
        """Poisson rates from 1e-3 to 1e15."""
        for lam in (1e-3, 0.5, 1.0, 7.3, 50.0, 1e3, 1e5, 1e8, 1e10, 1e13, 1e15):
            sd = math.sqrt(lam)
            points = {0, 1, 2, int(lam), int(lam + 5 * sd), int(max(0, lam - 5 * sd))}
            for k in sorted(points):
                self.assert_log_mass(
                    Poisson(lam).log_pmf(k),
                    _ref_poisson(k, lam),
                    f"Poisson({lam:g}) {k}",
                )

    def test_binomial_sweep(self):
        """Binomial trial counts from 1 to 1e15 and probabilities near 0 and 1."""
        for n in (1, 2, 5, 17, 300, 10**4, 10**6, 10**9, 10**12, 10**15):
            for p in (1e-12, 1e-6, 1e-3, 0.1, 0.5, 0.9, 1.0 - 1e-12):
                sd = math.sqrt(n * p * (1.0 - p))
                mean = n * p
                points = {0, 1, n - 1, n}
                for centre in (mean, mean + 5 * sd, mean - 5 * sd):
                    points.add(min(n, max(0, int(round(centre)))))
                for k in sorted(points):
                    self.assert_log_mass(
                        Binomial(n, p).log_pmf(k),
                        _ref_binomial(k, n, p),
                        f"Binomial({n}, {p:g}) {k}",
                    )

    def test_negative_binomial_sweep(self):
        """Negative binomial targets from 1 to 1e12."""
        for r in (1, 2, 7, 100, 10**4, 10**8, 10**12):
            for p in (1e-9, 1e-3, 0.1, 0.5, 0.9, 1.0 - 1e-12):
                mean = r * (1.0 - p) / p
                sd = math.sqrt(r * (1.0 - p)) / p
                points = {0, 1, 2}
                for centre in (mean, mean + 5 * sd, mean - 5 * sd):
                    if 0 <= centre < 1e17:
                        points.add(int(centre))
                for k in sorted(points):
                    self.assert_log_mass(
                        NegativeBinomial(r, p).log_pmf(k),
                        _ref_negative_binomial(k, r, p),
                        f"NegativeBinomial({r}, {p:g}) {k}",
                    )

    def test_hypergeometric_sweep(self):
        """Hypergeometric laws above the exact limit, at the mean and the edges."""
        cases = (
            (10**4, 5000, 100),
            (10**4, 30, 9000),
            (10**6, 3 * 10**5, 10**3),
            (10**9, 5 * 10**8, 10**5),
            (10**9, 10**3, 10**8),
            (10**12, 10**6, 10**6),
            (10**12, 5 * 10**11, 10**5),
            (10**15, 10**14, 10**9),
        )
        for population, good, draws in cases:
            law = Hypergeometric(population, good, draws)
            support = law.support
            mean = draws * good / population
            sd = math.sqrt(law.variance)
            points = {
                support.lower,
                support.lower + 1,
                support.upper,
                support.upper - 1,
            }
            for centre in (mean, mean + 5 * sd, mean - 5 * sd):
                points.add(min(support.upper, max(support.lower, int(round(centre)))))
            for k in sorted(points):
                self.assert_log_mass(
                    law.log_pmf(k),
                    _ref_hypergeometric(k, population, good, draws),
                    f"Hypergeometric({population}, {good}, {draws}) {k}",
                )

    def test_hypergeometric_degenerate_supports(self):
        """Laws with a one-point support have mass one."""
        for law, k in (
            (Hypergeometric(10**6, 0, 10**3), 0),
            (Hypergeometric(10**6, 10**6, 10**3), 10**3),
            (Hypergeometric(10**6, 10**3, 0), 0),
            (Hypergeometric(10**6, 10**3, 10**6), 10**3),
        ):
            self.assertEqual(law.log_pmf(k), 0.0)
            self.assertEqual(law.pmf(k), 1.0)


class TailTests(unittest.TestCase):
    """Survival and distribution functions against exact references."""

    def test_negative_binomial_sf(self):
        """``sf`` for ``r`` of 1, 3 and 5 against the closed finite sum."""
        for r in (1, 3, 5):
            for exponent in (3, 6, 9, 12):
                p = 10.0 ** (-exponent)
                k = int(round(1.0 / p))
                exact = mpmath.mpf(p)
                trials = k + 1 + r - 1
                reference = mpmath.fsum(
                    mpmath.binomial(trials, j)
                    * exact**j
                    * mpmath.exp((trials - j) * mpmath.log1p(-exact))
                    for j in range(r)
                )
                value = NegativeBinomial(r, p).sf(k)
                relative = float(abs(mpmath.mpf(value) - reference) / reference)
                self.assertLessEqual(relative, SF_RTOL, f"r={r} p={p:g} k={k}")

    def test_hypergeometric_cdf(self):
        """``cdf`` at the three large cases against a sum of reference masses."""
        for population, good, draws, k in (
            (10**4, 5000, 100, 50),
            (10**6, 3 * 10**5, 10**3, 300),
            (10**9, 5 * 10**8, 10**5, 5 * 10**4),
            (10**12, 5 * 10**11, 10**5, 5 * 10**4),
        ):
            terms = []
            index = k + 1
            while True:
                term = mpmath.exp(_ref_hypergeometric(index, population, good, draws))
                terms.append(term)
                if term < mpmath.mpf(10) ** -30 and index > k + 10:
                    break
                index += 1
            reference = 1 - mpmath.fsum(terms)
            value = Hypergeometric(population, good, draws).cdf(k)
            relative = float(abs(mpmath.mpf(value) - reference) / reference)
            self.assertLessEqual(relative, CDF_RTOL, f"({population}, {good}, {draws})")

    def test_hypergeometric_cdf_reference_value(self):
        """The 1e12 case has the stated reference value."""
        value = Hypergeometric(10**12, 5 * 10**11, 10**5).cdf(5 * 10**4)
        self.assertAlmostEqual(value / 0.50126156317017653, 1.0, delta=CDF_RTOL)

    def test_pmf_difference_of_cdf(self):
        """``pmf(k) = cdf(k) - cdf(k - 1)`` at moderate sizes."""
        cases = (
            (Hypergeometric(10**4, 5000, 100), (40, 50, 60), 1e-12),
            (Binomial(10**4, 0.3), (2900, 3000, 3100), 1e-10),
            (Poisson(1e4), (9800, 10000, 10200), 1e-10),
            (NegativeBinomial(50, 0.3), (80, 116, 200), 1e-10),
        )
        for law, points, tolerance in cases:
            for k in points:
                difference = law.cdf(k) - law.cdf(k - 1)
                self.assertAlmostEqual(difference, law.pmf(k), delta=tolerance)


class PmfSumTests(unittest.TestCase):
    """Probability sums over the support."""

    def test_binomial_sums(self):
        """Binomial laws with up to 1e4 trials."""
        for n, p in ((10, 0.5), (1000, 0.01), (10**4, 0.3), (10**4, 0.999)):
            law = Binomial(n, p)
            total = math.fsum(law.pmf(k) for k in range(n + 1))
            self.assertAlmostEqual(total, 1.0, delta=SUM_TOL, msg=f"{n}, {p}")

    def test_poisson_sums(self):
        """Poisson laws with rates up to 1e3."""
        for lam in (0.01, 1.0, 20.0, 1e3):
            law = Poisson(lam)
            top = int(lam + 60.0 * math.sqrt(lam) + 100)
            total = math.fsum(law.pmf(k) for k in range(top))
            self.assertAlmostEqual(total, 1.0, delta=SUM_TOL, msg=f"{lam}")


class ArgumentTests(unittest.TestCase):
    """Argument handling is unchanged."""

    def test_float_counts(self):
        """Integral floats are accepted; other floats and booleans are refused."""
        laws = (
            Poisson(3.0),
            Binomial(10, 0.3),
            NegativeBinomial(2, 0.4),
            Hypergeometric(20, 8, 5),
            Hypergeometric(10**6, 8 * 10**5, 5000),
        )
        for law in laws:
            for method in (law.pmf, law.log_pmf):
                self.assertEqual(method(3.0), method(3))
                with self.assertRaises(TypeError):
                    method(2.5)
                with self.assertRaises(TypeError):
                    method(True)
                self.assertEqual(method(-1), 0.0 if method == law.pmf else -math.inf)

    def test_moments_and_sampling(self):
        """Mean, variance and reproducible sampling do not depend on the masses."""
        self.assertEqual(Poisson(3.5).mean, 3.5)
        self.assertEqual(Binomial(10, 0.3).mean, 10 * 0.3)
        self.assertEqual(Binomial(10, 0.3).variance, 10 * 0.3 * (1.0 - 0.3))
        self.assertEqual(Hypergeometric(100, 30, 10).mean, 10 * 30 / 100)
        for law in (Poisson(3.5), Binomial(10, 0.3), NegativeBinomial(3, 0.4)):
            self.assertEqual(law.sample(5, seed=7), law.sample(5, seed=7))

    def test_degenerate_parameters(self):
        """The limiting parameters keep their exact masses."""
        self.assertEqual(Poisson(0.0).log_pmf(0), 0.0)
        self.assertEqual(Poisson(2.0).log_pmf(0), -2.0)
        self.assertEqual(Binomial(5, 0.0).log_pmf(0), 0.0)
        self.assertEqual(Binomial(5, 1.0).log_pmf(5), 0.0)
        self.assertEqual(Binomial(0, 0.4).log_pmf(0), 0.0)
        self.assertEqual(NegativeBinomial(3, 1.0).log_pmf(0), 0.0)
        self.assertEqual(NegativeBinomial(3, 1.0).log_pmf(1), -math.inf)


class KernelTests(unittest.TestCase):
    """The private kernels against reference values."""

    def test_stirling_error(self):
        """``delta(n)`` for integers, reals and large arguments."""
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 100, 1e5, 1e10, 1e15, 0.5, 2.5, 7.99):
            reference = _lg(mpmath.mpf(n) + 1) - (
                (mpmath.mpf(n) + mpmath.mpf(1) / 2) * mpmath.log(n)
                - n
                + mpmath.log(2 * mpmath.pi) / 2
            )
            error = abs(mpmath.mpf(stirling_error(n)) - reference)
            self.assertLessEqual(float(error), 4e-16, f"n={n}")

    def test_stirling_error_refuses_nonpositive(self):
        """The argument must be positive and finite."""
        for bad in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                stirling_error(bad)

    def test_deviance_term(self):
        """``D0`` across the series threshold, near the mean and far from it."""
        for m in (1e-3, 1.0, 37.0, 1e6, 1e15):
            for ratio in (
                0.0,
                1e-9,
                0.3,
                0.59,
                0.6,
                0.66,
                0.7,
                0.99,
                1.0,
                1.0 + 1e-9,
                1.3,
                1.6,
                1.7,
                2.0,
                50.0,
            ):
                x = ratio * m
                mp_x, mp_m = mpmath.mpf(x), mpmath.mpf(m)
                reference = (
                    mp_m if x == 0 else mp_x * mpmath.log(mp_x / mp_m) + mp_m - mp_x
                )
                value = deviance_term(x, m, float(mp_x - mp_m))
                self.assertLessEqual(
                    float(abs(mpmath.mpf(value) - reference)),
                    DEVIANCE_RTOL * float(reference),
                    f"x={x!r} m={m!r}",
                )


if __name__ == "__main__":
    unittest.main()
