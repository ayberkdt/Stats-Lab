"""Moments of continuous laws whose scale is far from one.

The standard deviation of a family with a location, scale or rate parameter
is the square root of the variance only on paper: ``Normal(0, 1e160)`` has
the variance ``1e320``, beyond the largest double, although its standard
deviation is the ordinary number ``1e160``. These tests pin the rule that
the standard deviation is computed from the parameters, and that a variance
which is finite in exact arithmetic but beyond the largest double raises
``OverflowError`` naming the family (never ``inf``, never a bare errno
message), while a variance below the smallest double is rounded.

Expected values are closed forms written here from the parameters and
evaluated with ``mpmath`` at 30 digits (set in ``setUpModule``): the
standard deviations and variances of the normal, uniform, Laplace, logistic,
Student t, exponential, gamma, Weibull, Rayleigh, log-normal, Pareto,
Gumbel, generalized extreme value and generalized Pareto laws are the
textbook formulas of Johnson, Kotz and Balakrishnan, and the shape moments
(skewness, excess kurtosis) do not depend on the scale, so they are compared
with their unit-scale closed forms. Floating-point values that pass through
``exp``, ``log`` or ``gamma`` are compared with a relative tolerance, never
by bit pattern.

References:
    [REF-JKB-1994, Chapter 1], [REF-JKB-1995, Chapter 21],
    [REF-CASELLA-BERGER-2002, Chapter 3].

"""

from __future__ import annotations

import math
import sys
import unittest
from collections.abc import Callable
from typing import Any

import mpmath

from uncertis.stats.distributions import (
    Affine,
    ChiSquare,
    Exponential,
    FisherF,
    Gamma,
    GeneralizedExtremeValue,
    GeneralizedPareto,
    Gumbel,
    Laplace,
    Logistic,
    LogNormal,
    Normal,
    Pareto,
    Rayleigh,
    StudentT,
    Uniform,
    Weibull,
)
from uncertis.stats.distributions._base import ContinuousDistribution

EPS = sys.float_info.epsilon
TINY = sys.float_info.min
LARGEST = mpmath.mpf(sys.float_info.max)
GAMMA_DIFFERENCE = 1e-13  # (g2 - g1^2) / xi^2 cancels about 3 digits in doubles
SCALES = (1e-300, 1e-200, 1e-100, 1e-10, 1.0, 1e10, 1e100, 1e200, 1e300)
_SAVED_PRECISION = mpmath.mp.dps


def setUpModule() -> None:
    """Evaluate the expected values with 30 significant digits."""
    mpmath.mp.dps = 30


def tearDownModule() -> None:
    """Restore the precision that was active before the module ran."""
    mpmath.mp.dps = _SAVED_PRECISION


def mp(value: float) -> Any:
    """Return an exact ``mpmath`` copy of a double."""
    return mpmath.mpf(value)


Case = tuple[
    str,
    Callable[[float], Any],
    Callable[[Any], Any],
    Callable[[Any], Any],
    float,
]


def _weibull_factor(shape: float) -> Any:
    """Return ``Gamma(1 + 2/k) - Gamma(1 + 1/k)^2`` from the gamma function."""
    k = mp(shape)
    return mpmath.gamma(1 + 2 / k) - mpmath.gamma(1 + 1 / k) ** 2


def _gev_factor(xi: float) -> Any:
    """Return ``(g2 - g1^2) / xi^2`` with ``g_k = Gamma(1 - k xi)``."""
    x = mp(xi)
    return (mpmath.gamma(1 - 2 * x) - mpmath.gamma(1 - x) ** 2) / x**2


# name, factory(scale), std(law), variance(law), relative tolerance
CASES: tuple[Case, ...] = (
    (
        "Normal",
        lambda s: Normal(0.0, s),
        lambda m: mp(m.sigma),
        lambda m: mp(m.sigma) ** 2,
        4 * EPS,
    ),
    (
        "Uniform",
        lambda s: Uniform(0.0, s),
        lambda m: mp(m.upper) / mpmath.sqrt(12),
        lambda m: mp(m.upper) ** 2 / 12,
        4 * EPS,
    ),
    (
        "Uniform symmetric",
        lambda s: Uniform(-s, s),
        lambda m: 2 * mp(m.upper) / mpmath.sqrt(12),
        lambda m: 4 * mp(m.upper) ** 2 / 12,
        4 * EPS,
    ),
    (
        "Laplace",
        lambda s: Laplace(0.0, s),
        lambda m: mpmath.sqrt(2) * mp(m.scale),
        lambda m: 2 * mp(m.scale) ** 2,
        4 * EPS,
    ),
    (
        "Logistic",
        lambda s: Logistic(0.0, s),
        lambda m: mpmath.pi * mp(m.s) / mpmath.sqrt(3),
        lambda m: mpmath.pi**2 * mp(m.s) ** 2 / 3,
        4 * EPS,
    ),
    (
        "StudentT 5",
        lambda s: StudentT(5.0, 0.0, s),
        lambda m: mp(m.sigma) * mpmath.sqrt(mp(5) / 3),
        lambda m: mp(m.sigma) ** 2 * 5 / 3,
        4 * EPS,
    ),
    (
        "Exponential",
        lambda s: Exponential(1.0 / s),
        lambda m: 1 / mp(m.rate),
        lambda m: 1 / mp(m.rate) ** 2,
        4 * EPS,
    ),
    (
        "Gamma 2",
        lambda s: Gamma(2.0, 1.0 / s),
        lambda m: mpmath.sqrt(2) / mp(m.rate),
        lambda m: 2 / mp(m.rate) ** 2,
        4 * EPS,
    ),
    (
        "Gamma 1/2",
        lambda s: Gamma(0.5, 1.0 / s),
        lambda m: mpmath.sqrt(mp(0.5)) / mp(m.rate),
        lambda m: mp(0.5) / mp(m.rate) ** 2,
        4 * EPS,
    ),
    (
        "Weibull 1",
        lambda s: Weibull(1.0, s),
        lambda m: mp(m.scale),
        lambda m: mp(m.scale) ** 2,
        16 * EPS,
    ),
    (
        "Weibull 2",
        lambda s: Weibull(2.0, s),
        lambda m: mp(m.scale) * mpmath.sqrt(_weibull_factor(2.0)),
        lambda m: mp(m.scale) ** 2 * _weibull_factor(2.0),
        16 * EPS,
    ),
    (
        "Weibull 3",
        lambda s: Weibull(3.0, s),
        lambda m: mp(m.scale) * mpmath.sqrt(_weibull_factor(3.0)),
        lambda m: mp(m.scale) ** 2 * _weibull_factor(3.0),
        16 * EPS,
    ),
    (
        "Rayleigh",
        lambda s: Rayleigh(s),
        lambda m: mp(m.scale) * mpmath.sqrt((4 - mpmath.pi) / 2),
        lambda m: (4 - mpmath.pi) / 2 * mp(m.scale) ** 2,
        4 * EPS,
    ),
    (
        "Pareto 5",
        lambda s: Pareto(s, 5.0),
        lambda m: mp(m.scale) / 4 * mpmath.sqrt(mp(5) / 3),
        lambda m: mp(m.scale) ** 2 * 5 / (16 * 3),
        4 * EPS,
    ),
    (
        "Gumbel max",
        lambda s: Gumbel(0.0, s, "max"),
        lambda m: mpmath.pi * mp(m.beta) / mpmath.sqrt(6),
        lambda m: mpmath.pi**2 * mp(m.beta) ** 2 / 6,
        4 * EPS,
    ),
    (
        "Gumbel min",
        lambda s: Gumbel(0.0, s, "min"),
        lambda m: mpmath.pi * mp(m.beta) / mpmath.sqrt(6),
        lambda m: mpmath.pi**2 * mp(m.beta) ** 2 / 6,
        4 * EPS,
    ),
    (
        "GEV xi 0",
        lambda s: GeneralizedExtremeValue(0.0, s, 0.0),
        lambda m: mpmath.pi * mp(m.sigma) / mpmath.sqrt(6),
        lambda m: mpmath.pi**2 * mp(m.sigma) ** 2 / 6,
        16 * EPS,
    ),
    (
        "GEV xi 0.1",
        lambda s: GeneralizedExtremeValue(0.0, s, 0.1),
        lambda m: mp(m.sigma) * mpmath.sqrt(_gev_factor(0.1)),
        lambda m: mp(m.sigma) ** 2 * _gev_factor(0.1),
        GAMMA_DIFFERENCE,
    ),
    (
        "GEV xi -0.2",
        lambda s: GeneralizedExtremeValue(0.0, s, -0.2),
        lambda m: mp(m.sigma) * mpmath.sqrt(_gev_factor(-0.2)),
        lambda m: mp(m.sigma) ** 2 * _gev_factor(-0.2),
        GAMMA_DIFFERENCE,
    ),
    (
        "GPD xi 0.1",
        lambda s: GeneralizedPareto(0.0, s, 0.1),
        lambda m: mp(m.sigma) / (mp(0.9) * mpmath.sqrt(mp(0.8))),
        lambda m: mp(m.sigma) ** 2 / (mp(0.9) ** 2 * mp(0.8)),
        8 * EPS,
    ),
    (
        "GPD xi -0.3",
        lambda s: GeneralizedPareto(0.0, s, -0.3),
        lambda m: mp(m.sigma) / (mp(1.3) * mpmath.sqrt(mp(1.6))),
        lambda m: mp(m.sigma) ** 2 / (mp(1.3) ** 2 * mp(1.6)),
        8 * EPS,
    ),
)


def _relative_error(actual: float, expected: Any) -> Any:
    """Return ``|actual - expected| / |expected|`` evaluated in ``mpmath``."""
    return abs(mp(actual) - expected) / abs(expected)


class StandardDeviationFromParametersTests(unittest.TestCase):
    """The standard deviation is the closed form, at every scale."""

    def test_std_matches_the_closed_form_at_every_scale(self) -> None:
        """``law.std`` equals the textbook formula, from 1e-300 to 1e300."""
        for name, make, std, _variance, tolerance in CASES:
            for scale in SCALES:
                with self.subTest(family=name, scale=scale):
                    law = make(scale)
                    expected = std(law)
                    if expected < mp(TINY) or expected > LARGEST:
                        continue
                    actual = law.std
                    self.assertTrue(math.isfinite(actual), msg=f"std={actual!r}")
                    self.assertLessEqual(_relative_error(actual, expected), tolerance)

    def test_std_over_scale_is_one_number_across_scales(self) -> None:
        """``std / scale`` does not move when only the scale changes."""
        for name, make, _std, _variance, tolerance in CASES:
            reference_law = make(1.0)
            reference = reference_law.std / SCALE_OF(reference_law)
            for scale in SCALES:
                with self.subTest(family=name, scale=scale):
                    law = make(scale)
                    ratio = mp(law.std) / mp(SCALE_OF(law))
                    self.assertLessEqual(
                        abs(ratio - mp(reference)) / mp(reference),
                        2 * tolerance,
                    )

    def test_extreme_scale_reproducers(self) -> None:
        """Laws whose variance leaves the float range keep an ordinary std."""
        cases = (
            (Normal(0.0, 1e160), 1e160),
            (Normal(0.0, 1e-200), 1e-200),
            (Uniform(0.0, 1e200), 1e200 / math.sqrt(12.0)),
            (Uniform(0.0, 1e-200), 1e-200 / math.sqrt(12.0)),
            (Laplace(0.0, 1e200), math.sqrt(2.0) * 1e200),
            (Logistic(0.0, 1e200), math.pi * 1e200 / math.sqrt(3.0)),
            (Exponential(1e200), 1e-200),
            (Exponential(1e-200), 1e200),
            (Gamma(2.0, 1e200), math.sqrt(2.0) * 1e-200),
        )
        for law, expected in cases:
            with self.subTest(law=repr(law)):
                self.assertAlmostEqual(law.std / expected, 1.0, delta=8 * EPS)
        weibull = Weibull(2.0, 1e200)
        expected_weibull = 1e200 * float(mpmath.sqrt(_weibull_factor(2.0)))
        self.assertAlmostEqual(weibull.std / expected_weibull, 1.0, delta=16 * EPS)


def SCALE_OF(law: Any) -> float:
    """Return the scale parameter that the case factories vary."""
    for name in ("sigma", "scale", "s", "beta"):
        if hasattr(law, name):
            return float(getattr(law, name))
    if hasattr(law, "rate"):
        return 1.0 / float(law.rate)
    if hasattr(law, "upper"):
        return float(law.upper)
    raise AssertionError(f"no scale on {law!r}")


class VarianceRangeRuleTests(unittest.TestCase):
    """A variance beyond the largest double raises; one below the least rounds."""

    def test_variance_is_the_closed_form_or_names_the_overflow(self) -> None:
        """Representable variance matches; an overflow raises and names the family."""
        for name, make, _std, variance, tolerance in CASES:
            family = type(make(1.0)).__name__
            for scale in SCALES:
                with self.subTest(family=name, scale=scale):
                    law = make(scale)
                    expected = variance(law)
                    if expected > LARGEST:
                        with self.assertRaises(OverflowError) as raised:
                            _ = law.variance
                        message = str(raised.exception)
                        self.assertIn(family.lower(), message.lower())
                        self.assertIn("variance", message)
                        continue
                    actual = law.variance
                    self.assertTrue(math.isfinite(actual), msg=f"{actual!r}")
                    if expected < mp(TINY):
                        self.assertLessEqual(abs(mp(actual) - expected), mp(TINY))
                    else:
                        self.assertLessEqual(
                            _relative_error(actual, expected), 2 * tolerance
                        )

    def test_overflow_names_the_quantity_not_the_errno(self) -> None:
        """The message is the family's own, not ``(34, 'Result too large')``."""
        with self.assertRaises(OverflowError) as raised:
            _ = Normal(0.0, 1e160).variance
        self.assertEqual(str(raised.exception), "Normal variance exceeds float range")
        self.assertEqual(Normal(0.0, 1e160).std, 1e160)

    def test_underflowing_variance_is_rounded(self) -> None:
        """Below the smallest double the variance is ``0.0`` or a subnormal."""
        self.assertEqual(Normal(0.0, 1e-200).variance, 0.0)
        self.assertEqual(Exponential(1e200).variance, 0.0)
        self.assertGreater(Normal(0.0, 1e-200).std, 0.0)

    def test_exponential_with_tiny_rate_does_not_divide_by_zero(self) -> None:
        """``rate = 1e-200`` has the std ``1e200`` and a variance beyond range."""
        law = Exponential(1e-200)
        self.assertAlmostEqual(law.std / 1e200, 1.0, delta=4 * EPS)
        with self.assertRaises(OverflowError):
            _ = law.variance

    def test_true_infinite_variance_stays_infinite(self) -> None:
        """Pareto and Student t with too few moments are ``inf``, at any scale."""
        for scale in (1e-200, 1.0, 1e200):
            with self.subTest(scale=scale):
                pareto = Pareto(scale, 1.5)
                self.assertEqual(pareto.variance, math.inf)
                self.assertEqual(pareto.std, math.inf)
                student = StudentT(1.5, 0.0, scale)
                self.assertEqual(student.variance, math.inf)
                self.assertEqual(student.std, math.inf)
                extreme = GeneralizedPareto(0.0, scale, 0.75)
                self.assertEqual(extreme.variance, math.inf)
                self.assertEqual(extreme.std, math.inf)

    def test_undefined_variance_stays_nan(self) -> None:
        """The Cauchy variance and standard deviation are undefined."""
        self.assertTrue(math.isnan(StudentT(1.0, 0.0, 1e200).std))

    def test_log_normal_ranges_are_judged_on_the_quantity_itself(self) -> None:
        """Only a quantity beyond range raises, and the std outlives the variance."""
        for mu, sigma in ((-700.0, 30.0), (360.0, 1.0), (700.0, 1.0), (0.0, 30.0)):
            with self.subTest(mu=mu, sigma=sigma):
                law = LogNormal(mu, sigma)
                s2 = mp(sigma) ** 2
                log_std = mp(mu) + s2 / 2 + mpmath.log(mpmath.expm1(s2)) / 2
                if log_std > mpmath.log(LARGEST):
                    with self.assertRaises(OverflowError) as raised:
                        _ = law.std
                    self.assertIn("lognormal", str(raised.exception))
                else:
                    self.assertLessEqual(
                        _relative_error(law.std, mpmath.exp(log_std)),
                        (4 + 2 * abs(float(log_std))) * EPS,
                    )
                if 2 * log_std > mpmath.log(LARGEST):
                    with self.assertRaises(OverflowError) as raised:
                        _ = law.variance
                    self.assertIn("lognormal", str(raised.exception))
                else:
                    self.assertLessEqual(
                        _relative_error(law.variance, mpmath.exp(2 * log_std)),
                        (4 + 4 * abs(float(log_std))) * EPS,
                    )

    def test_fisher_f_with_huge_degrees_of_freedom(self) -> None:
        """No intermediate square: the variance stays ``2 / nu1`` at huge ``nu2``."""
        for nu1, nu2 in (
            (5.0, 1e10),
            (5.0, 1e100),
            (5.0, 1e200),
            (5.0, 1e300),
            (1e200, 1e200),
            (1e300, 1e300),
        ):
            with self.subTest(nu1=nu1, nu2=nu2):
                law = FisherF(nu1, nu2)
                n1, n2 = mp(nu1), mp(nu2)
                expected = 2 * n2**2 * (n1 + n2 - 2) / (n1 * (n2 - 2) ** 2 * (n2 - 4))
                self.assertLessEqual(_relative_error(law.variance, expected), 8 * EPS)
                self.assertLessEqual(
                    _relative_error(law.std, mpmath.sqrt(expected)), 8 * EPS
                )

    def test_chi_square_with_huge_degrees_of_freedom(self) -> None:
        """``std = sqrt(2 nu)`` where ``2 nu`` itself would overflow."""
        law = ChiSquare(1e308)
        self.assertLessEqual(
            _relative_error(law.std, mpmath.sqrt(2 * mp(1e308))), 4 * EPS
        )
        with self.assertRaises(OverflowError) as raised:
            _ = law.variance
        self.assertIn("ChiSquare", str(raised.exception))
        self.assertEqual(ChiSquare(1e200).variance, 2e200)


class DerivedAndDefaultTests(unittest.TestCase):
    """The affine map carries the standard deviation; the default is explicit."""

    def test_affine_std_is_scale_times_base_std(self) -> None:
        """``std(loc + c Y) = |c| std(Y)`` with no squared intermediate."""
        for scale in (-1e200, -1e-200, 1e-200, 1e200):
            with self.subTest(scale=scale):
                law = Affine(Uniform(0.0, 1.0), 0.0, scale)
                expected = abs(mp(scale)) / mpmath.sqrt(12)
                self.assertLessEqual(_relative_error(law.std, expected), 4 * EPS)
        with self.assertRaises(OverflowError) as raised:
            _ = Affine(Uniform(0.0, 1.0), 0.0, 1e200).variance
        self.assertIn("Affine", str(raised.exception))

    def test_default_std_is_the_root_of_the_variance(self) -> None:
        """The mixin default keeps ``inf``, ``nan`` and ordinary values."""

        class Toy(ContinuousDistribution):
            """A law that only reports a variance."""

            def __init__(self, value: float) -> None:
                self._value = value

            @property
            def variance(self) -> float:
                """Return the stored variance."""
                return self._value

        self.assertEqual(Toy(9.0).std, 3.0)
        self.assertEqual(Toy(math.inf).std, math.inf)
        self.assertTrue(math.isnan(Toy(math.nan).std))
        self.assertTrue(math.isnan(Toy(-1.0).std))


class ShapeMomentsAtFarScalesTests(unittest.TestCase):
    """Skewness and excess kurtosis do not depend on the scale."""

    def test_shape_moments_match_the_unit_scale_closed_forms(self) -> None:
        """Closed forms: exponential 2 and 6, uniform 0 and -6/5, logistic 0 and 6/5."""
        zeta3 = float(mpmath.zeta(3))
        cases = (
            ("Exponential", lambda s: Exponential(1.0 / s), 2.0, 6.0),
            ("Gamma 2", lambda s: Gamma(2.0, 1.0 / s), math.sqrt(2.0), 3.0),
            ("Uniform", lambda s: Uniform(-s, s), 0.0, -1.2),
            ("Logistic", lambda s: Logistic(0.0, s), 0.0, 1.2),
            ("Normal", lambda s: Normal(0.0, s), 0.0, 0.0),
            (
                "Gumbel",
                lambda s: Gumbel(0.0, s, "max"),
                12.0 * math.sqrt(6.0) * zeta3 / math.pi**3,
                2.4,
            ),
            ("Weibull 1", lambda s: Weibull(1.0, s), 2.0, 6.0),
        )
        for name, make, skewness, kurtosis in cases:
            for scale in SCALES:
                with self.subTest(family=name, scale=scale):
                    law = make(scale)
                    self.assertAlmostEqual(law.skewness, skewness, delta=1e-6)
                    self.assertAlmostEqual(law.kurtosis, kurtosis, delta=1e-6)

    def test_entropy_is_log_scale_plus_a_constant(self) -> None:
        """Normal entropy ``log(sigma) + (1 + log(2 pi)) / 2`` at every scale."""
        constant = 0.5 * (1.0 + math.log(2.0 * math.pi))
        for scale in SCALES:
            with self.subTest(scale=scale):
                self.assertAlmostEqual(
                    Normal(0.0, scale).entropy, math.log(scale) + constant, delta=1e-9
                )


if __name__ == "__main__":
    unittest.main()
