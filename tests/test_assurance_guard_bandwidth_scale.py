"""Bandwidth rules, selectors and the density estimate must follow the unit of the data.

A bandwidth has the unit of the data: multiplying the sample by ``s`` multiplies
every rule and every selected bandwidth by ``s``, the estimate satisfies
``pdf_s(s t) s = pdf_1(t)``, and the leave-one-out log-likelihood and the
unbiased and biased cross-validation scores change by ``-n log s``, ``1/s`` and
``1/s`` at the scaled bandwidth. The rules are checked against their closed
forms with exact rational arithmetic for the standard deviation and the
quartiles (Hyndman-Fan type 7: ``Q(p)`` interpolates linearly at the position
``(n - 1) p``); the criteria are checked against a direct transcription of the
formulas in the module docstring. Powers of two are used as scales so that the
scaled data are exactly ``s`` times the unit-scale data.

References:
    [REF-SILVERMAN-1986, Section 3.4.2] for the rules of thumb,
    [REF-SCOTT-TERRELL-1987] for the cross-validation scores.

"""

from __future__ import annotations

import math
import unittest
import warnings
from fractions import Fraction

from uncertis.stats.descriptive.bandwidth_selection import (
    kde_bcv,
    kde_loo_log_likelihood,
    kde_ucv,
    oversmoothed_bandwidth,
    select_kde_bandwidth,
)
from uncertis.stats.descriptive.density import gaussian_kde, kde_bandwidth

X = [1.5, -0.25, 3.0, 2.25, -1.75, 0.5, 2.0, 3.5, -0.75, 1.0]
SCALES = (0, 66, -66, 200, -200, 332, -332, 500, -500, 531, -531, 664, -664, 997, -997)


def _sd(values: list[float]) -> float:
    """Return the ``n - 1`` standard deviation from the exact variance."""
    exact = [Fraction(v) for v in values]
    mean = sum(exact) / len(exact)
    variance = sum((v - mean) ** 2 for v in exact) / (len(exact) - 1)
    return math.sqrt(float(variance))


def _iqr(values: list[float]) -> float:
    """Return the type-7 interquartile range of ``values`` exactly."""
    ordered = sorted(Fraction(v) for v in values)

    def quantile(p: str) -> Fraction:
        """Return the type-7 quantile at the decimal string ``p``."""
        pos = (len(ordered) - 1) * Fraction(p)
        low = int(pos)
        return ordered[low] + (pos - low) * (ordered[low + 1] - ordered[low])

    return float(quantile("0.75") - quantile("0.25"))


def _rel(got: float, want: float) -> float:
    """Return the relative difference ``|got - want| / |want|``."""
    return abs(got - want) / abs(want)


def _loo(values: list[float], h: float) -> float:
    """Return the leave-one-out log-likelihood written out term by term."""
    n = len(values)
    total = 0.0
    for i, xi in enumerate(values):
        density = sum(
            math.exp(-0.5 * ((xi - xj) / h) ** 2) / (h * math.sqrt(2 * math.pi))
            for j, xj in enumerate(values)
            if j != i
        )
        total += math.log(density / (n - 1))
    return total


def _ucv(values: list[float], h: float) -> float:
    """Return ``UCV(h)`` written out term by term."""
    n = len(values)
    pairs = sum(
        math.exp(-0.25 * ((a - b) / h) ** 2)
        - math.sqrt(8) * math.exp(-0.5 * ((a - b) / h) ** 2)
        for i, a in enumerate(values)
        for b in values[i + 1 :]
    )
    return 1 / (2 * n * h * math.sqrt(math.pi)) + pairs / (
        n * n * h * math.sqrt(math.pi)
    )


def _bcv(values: list[float], h: float) -> float:
    """Return ``BCV(h)`` written out term by term."""
    n = len(values)
    pairs = 0.0
    for i, a in enumerate(values):
        for b in values[i + 1 :]:
            d2 = ((a - b) / h) ** 2
            pairs += math.exp(-d2 / 4) * (d2 * d2 - 12 * d2 + 12)
    return 1 / (2 * n * h * math.sqrt(math.pi)) + pairs / (
        64 * n * n * h * math.sqrt(math.pi)
    )


class RuleBandwidthScaleTests(unittest.TestCase):
    """Rules of thumb equal their closed forms times the scale."""

    def test_rules_match_closed_forms_at_every_scale(self) -> None:
        """Every rule equals its formula in exact statistics, times ``s``."""
        n = len(X)
        sd, iqr = _sd(X), _iqr(X)
        factor = n**-0.2
        want = {
            "normal": 1.06 * sd * factor,
            "silverman": 0.9 * min(sd, iqr / 1.34) * factor,
            "nrd": 1.06 * min(sd, iqr / 1.34) * factor,
        }
        for k in SCALES:
            s = math.ldexp(1.0, k)
            for rule, value in want.items():
                with self.subTest(k=k, rule=rule):
                    got = kde_bandwidth([s * v for v in X], rule=rule)
                    self.assertLess(_rel(got, s * value), 1e-12)

    def test_oversmoothed_bandwidth_at_every_scale(self) -> None:
        """``1.144 s n^(-1/5)`` holds at every scale, with the exact sd."""
        want = 1.144 * _sd(X) * len(X) ** -0.2
        for k in SCALES:
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                self.assertLess(
                    _rel(oversmoothed_bandwidth([s * v for v in X]), s * want), 1e-12
                )

    def test_constant_sample_is_the_only_zero_or_refusal(self) -> None:
        """Equal values give zero or a refusal; distinct tiny values do not."""
        for k in (-1000, -664, 0, 700):
            with self.subTest(k=k):
                equal = [math.ldexp(0.3, k)] * 4
                self.assertEqual(kde_bandwidth(equal), 0.0)
                with self.assertRaisesRegex(ValueError, "constant"):
                    gaussian_kde(equal)
                spread = [math.ldexp(v, k) for v in (1.0, 1.0, 1.0, 1.0 + 2.0**-52)]
                self.assertGreater(kde_bandwidth(spread, rule="normal"), 0.0)
                self.assertGreater(
                    gaussian_kde(spread, bandwidth="normal").bandwidth, 0.0
                )

    def test_intermediate_product_beyond_the_range_does_not_matter(self) -> None:
        """A representable bandwidth is returned though ``1.144 sd`` overflows."""
        big = 0.9 * 1.7976931348623157e308
        data = [-big, big, big, -big, 0.0]
        sd = big  # four values of magnitude big and one zero: sum of squares 4 big^2
        want = 1.144 * 5**-0.2 * sd
        self.assertLess(want, 1.7976931348623157e308)
        self.assertLess(_rel(oversmoothed_bandwidth(data), want), 1e-12)
        self.assertLess(
            _rel(kde_bandwidth(data, rule="normal"), 1.06 / 1.144 * want), 1e-12
        )


class RefusalTests(unittest.TestCase):
    """Bandwidths and results outside the double range are refused by name."""

    def test_bandwidth_outside_the_range_in_units_of_the_spread_is_refused(
        self,
    ) -> None:
        """A bandwidth that is zero or infinite in units of the spread is refused."""
        tiny = [math.ldexp(v, -900) for v in X]
        for function in (kde_ucv, kde_bcv, kde_loo_log_likelihood):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(ValueError, "too small or too large"):
                    function(X, 5e-324)
                with self.assertRaisesRegex(ValueError, "too small or too large"):
                    function(tiny, 1e300)

    def test_search_interval_end_beyond_the_range_is_refused(self) -> None:
        """An interval end below the double range in units of the spread is refused."""
        with self.assertRaisesRegex(ValueError, "too small or too large"):
            select_kde_bandwidth(X, method="ucv", lower=5e-324, upper=1.0)

    def test_selected_interval_beyond_the_largest_double_is_refused(self) -> None:
        """An interval end above the largest double raises a named ValueError."""
        big = 0.9 * 1.7976931348623157e308
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with self.assertRaisesRegex(ValueError, "largest double"):
                select_kde_bandwidth([-big, big, big, -big, big], method="likelihood")

    def test_standard_deviation_beyond_the_largest_double_is_refused(self) -> None:
        """A bandwidth rule whose standard deviation overflows names the reason."""
        big = 0.9 * 1.7976931348623157e308
        for rule in ("normal", "silverman", "nrd"):
            with self.subTest(rule=rule):
                with self.assertRaisesRegex(ValueError, "largest double"):
                    kde_bandwidth([-big, big], rule=rule)
        with self.assertRaisesRegex(ValueError, "largest double"):
            oversmoothed_bandwidth([-big, big])


class CriterionScaleTests(unittest.TestCase):
    """The criteria transform with the scale as derived in the module docstring."""

    def test_criteria_match_their_formulas_at_unit_scale(self) -> None:
        """Log-likelihood, UCV and BCV agree with the direct sums."""
        for h in (0.3, 0.9, 2.0):
            with self.subTest(h=h):
                self.assertLess(_rel(kde_loo_log_likelihood(X, h), _loo(X, h)), 1e-12)
                self.assertLess(_rel(kde_ucv(X, h), _ucv(X, h)), 1e-12)
                self.assertLess(_rel(kde_bcv(X, h), _bcv(X, h)), 1e-12)

    def test_criteria_transform_with_the_scale(self) -> None:
        """L changes by ``-n log s``; UCV and BCV by the factor ``1/s``."""
        h = 0.9
        base = (_loo(X, h), _ucv(X, h), _bcv(X, h))
        for k in SCALES:
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                data = [s * v for v in X]
                loo = kde_loo_log_likelihood(data, s * h)
                self.assertLess(abs(loo - (base[0] - len(X) * k * math.log(2))), 1e-9)
                self.assertLess(_rel(kde_ucv(data, s * h), base[1] / s), 1e-12)
                self.assertLess(_rel(kde_bcv(data, s * h), base[2] / s), 1e-12)

    def test_selectors_scale_with_the_data(self) -> None:
        """Selected bandwidth and interval ends are ``s`` times their unit values."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("likelihood", "ucv", "bcv"):
                unit = select_kde_bandwidth(X, method=method)
                for k in SCALES:
                    with self.subTest(method=method, k=k):
                        s = math.ldexp(1.0, k)
                        got = select_kde_bandwidth([s * v for v in X], method=method)
                        self.assertLess(_rel(got.bandwidth, s * unit.bandwidth), 1e-9)
                        self.assertLess(_rel(got.lower, s * unit.lower), 1e-12)
                        self.assertLess(_rel(got.upper, s * unit.upper), 1e-12)
                        self.assertEqual(got.at_boundary, unit.at_boundary)

    def test_user_interval_scales_with_the_data(self) -> None:
        """An interval given in data units is honoured at every scale."""
        unit = select_kde_bandwidth(X, method="ucv", lower=0.2, upper=3.0)
        for k in (-900, -531, 531, 900):
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                got = select_kde_bandwidth(
                    [s * v for v in X], method="ucv", lower=s * 0.2, upper=s * 3.0
                )
                self.assertLess(_rel(got.bandwidth, s * unit.bandwidth), 1e-9)

    def test_criterion_value_of_the_selection_scales(self) -> None:
        """The reported criterion follows the same rules as the criterion functions."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            unit_l = select_kde_bandwidth(X, method="likelihood")
            unit_u = select_kde_bandwidth(X, method="ucv")
            for k in (-700, 700):
                s = math.ldexp(1.0, k)
                data = [s * v for v in X]
                with self.subTest(k=k):
                    got = select_kde_bandwidth(data, method="likelihood").criterion
                    want = unit_l.criterion - len(X) * k * math.log(2)
                    self.assertLess(abs(got - want), 1e-9)
                    got_u = select_kde_bandwidth(data, method="ucv").criterion
                    self.assertLess(_rel(got_u, unit_u.criterion / s), 1e-9)


class KernelDensityScaleTests(unittest.TestCase):
    """The estimate has the unit of the data and its density the inverse unit."""

    def test_density_satisfies_the_change_of_variable(self) -> None:
        """``pdf_s(s t) s = pdf_1(t)``, and likewise for cdf, mean and quantile."""
        unit = gaussian_kde(X)
        points = (-1.0, 0.7, 2.2, 3.9)
        for k in SCALES:
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                scaled = gaussian_kde([s * v for v in X])
                self.assertLess(_rel(scaled.bandwidth, s * unit.bandwidth), 1e-12)
                for t in points:
                    self.assertLess(_rel(scaled.pdf(s * t) * s, unit.pdf(t)), 1e-12)
                    self.assertLess(abs(scaled.cdf(s * t) - unit.cdf(t)), 1e-12)
                self.assertLess(
                    _rel(scaled.quantile(0.3), s * unit.quantile(0.3)), 1e-9
                )
                self.assertLess(
                    _rel(scaled.quantile(0.8), s * unit.quantile(0.8)), 1e-9
                )

    def test_density_far_from_the_data_is_zero(self) -> None:
        """A point more than 1e154 bandwidths away has density zero, not an error."""
        kde = gaussian_kde(X)
        self.assertEqual(kde.pdf(1e300), 0.0)
        self.assertEqual(kde.pdf(-1e300), 0.0)

    def test_moments_of_the_estimate_scale(self) -> None:
        """Mean scales like ``s`` and variance like ``s^2`` where representable."""
        unit = gaussian_kde(X)
        for k in (-500, -300, 300, 500):
            with self.subTest(k=k):
                s = math.ldexp(1.0, k)
                scaled = gaussian_kde([s * v for v in X])
                self.assertLess(_rel(scaled.mean, s * unit.mean), 1e-12)
                self.assertLess(_rel(scaled.variance, s * s * unit.variance), 1e-12)

    def test_variance_beyond_the_double_range_raises_overflow(self) -> None:
        """A variance above the largest double raises the documented OverflowError."""
        s = math.ldexp(1.0, 700)
        kde = gaussian_kde([s * v for v in X])
        with self.assertRaises(OverflowError):
            _ = kde.variance


if __name__ == "__main__":
    unittest.main()
