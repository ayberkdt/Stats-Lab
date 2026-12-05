"""Tests for the value of information beyond the normal case.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 (or the stated tolerance) with the formula recomputed here, stored
values within half a unit of their last digit. Simulations are independent
checks within four standard errors, with a fixed seed.

References:
    [REF-HOWARD-1966], [REF-RAIFFA-SCHLAIFER-1961], [REF-ADES-LU-CLAXTON-2004].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.engineering.risk import (
    beta_binomial_optimal_sample_size,
    beta_binomial_pmf,
    beta_binomial_value_of_information,
    effective_noise_variance,
    lognormal_optimal_sample_size,
    lognormal_value_of_information,
    normal_prior_value_of_information,
    normal_value_of_information,
    optimal_sample_size,
)
from uncertis.stats.distributions import Beta


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def relative(actual: float, expected: float) -> float:
    """Return ``|actual - expected| / |expected|`` (absolute if expected is 0).

    Args:
        actual: Computed value.
        expected: Reference value, non-zero.

    Returns:
        The relative difference.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if expected == 0.0:
        return abs(actual)
    return abs(actual - expected) / abs(expected)


class NormalQuadratureTests(StoredValueMixin):
    """Quadrature against the normal closed form and the fixtures."""

    def test_fx_14_evpi_evsi_by_quadrature(self) -> None:
        """FX-14-EVPI-EVSI: 0.2667612421 and 0.1974780654 by quadrature."""
        result = normal_prior_value_of_information(0.3, 1.0, 0.5, lambda q: q)
        self.assertStored(result.evpi, "0.2667612421")
        self.assertStored(result.evsi, "0.1974780654")
        self.assertEqual(result.method, "normal-quadrature")
        self.assertLess(abs(result.prior_value - 0.3), 1e-14)

    def test_fx_14_evpi_evsi_agrees_with_closed_form_to_1e_8(self) -> None:
        """FX-14-EVPI-EVSI: quadrature equals the closed form (rel 1e-8)."""
        for mean, var, noise, c in (
            (0.3, 1.0, 0.5, 0.0),
            (-0.4, 2.0, 0.7, 0.1),
            (1.2, 0.25, 0.05, 0.5),
            (0.0, 1.0, 10.0, 0.0),
        ):
            quad = normal_prior_value_of_information(
                mean, var, noise, lambda q, c=c: q - c
            )
            exact = normal_value_of_information(mean, var, noise, break_even=c)
            self.assertLess(relative(quad.evpi, exact.evpi), 1e-8)
            self.assertLess(relative(quad.evsi, exact.evsi), 1e-8)

    def test_fx_14_evpi_evsi_perfect_and_useless_observation(self) -> None:
        """FX-14-EVPI-EVSI: r = 0 gives EVPI, r = inf gives zero."""
        perfect = normal_prior_value_of_information(0.3, 1.0, 0.0, lambda q: q)
        useless = normal_prior_value_of_information(0.3, 1.0, math.inf, lambda q: q)
        self.assertLess(relative(perfect.evsi, perfect.evpi), 1e-14)
        self.assertEqual(useless.evsi, 0.0)
        self.assertStored(perfect.evpi, "0.2667612421")

    def test_fx_14_evpi_evsi_bounds_and_monotone_in_noise(self) -> None:
        """FX-14-EVPI-EVSI: 0 <= EVSI <= EVPI, decreasing in the noise."""
        values = [
            normal_prior_value_of_information(0.3, 1.0, r, lambda q: q)
            for r in (0.01, 0.1, 0.5, 2.0, 10.0)
        ]
        for v in values:
            self.assertGreaterEqual(v.evsi, 0.0)
            self.assertLessEqual(v.evsi, v.evpi + 1e-14)
        evsi = [v.evsi for v in values]
        self.assertEqual(evsi, sorted(evsi, reverse=True))

    def test_fx_14_cal_vs_repeats_by_quadrature(self) -> None:
        """FX-14-CAL-VS-REPEATS: EVSI 0.187831 and 0.192972, nets 0.167831, 0.178972."""
        r_a = effective_noise_variance(10, 1.0, 0.5)
        r_b = effective_noise_variance(
            2, 1.0, 0.5, calibrations=1, calibration_variance=0.05
        )
        self.assertStored(r_a, "0.6")
        self.assertStored(r_b, "0.5454545455")
        a = normal_prior_value_of_information(
            0.3, 1.0, r_a, lambda q: q, cost=10 * 0.002
        )
        b = normal_prior_value_of_information(
            0.3, 1.0, r_b, lambda q: q, cost=2 * 0.002 + 0.010
        )
        self.assertStored(a.evsi, "0.1878311337")
        self.assertStored(b.evsi, "0.1929716729")
        self.assertStored(a.net_value, "0.1678311337")
        self.assertStored(b.net_value, "0.1789716729")
        self.assertGreater(b.net_value, a.net_value)

    def test_nonlinear_accept_value_by_quadrature_against_simulation(self) -> None:
        """A value u = 0.5 - q^2 with a normal prior: simulation within 4 MCSE."""
        mean, var, noise = 0.2, 0.3, 0.2
        result = normal_prior_value_of_information(
            mean, var, noise, lambda q: 0.5 - q * q
        )
        rng = random.Random(14)
        draws = 120000
        post_var = var * noise / (var + noise)
        evpi_terms, evsi_terms = [], []
        for _ in range(draws):
            q = rng.gauss(mean, math.sqrt(var))
            y = q + rng.gauss(0.0, math.sqrt(noise))
            m = (mean * noise + var * y) / (var + noise)
            evpi_terms.append(max(0.5 - q * q, 0.0))
            evsi_terms.append(max(0.5 - m * m - post_var, 0.0))
        for terms, exact_total in (
            (evpi_terms, result.evpi + result.prior_value),
            (evsi_terms, result.evsi + result.prior_value),
        ):
            avg = math.fsum(terms) / draws
            sd = math.sqrt(math.fsum((t - avg) ** 2 for t in terms) / (draws - 1))
            self.assertLess(abs(avg - exact_total), 4.0 * sd / math.sqrt(draws))

    def test_validation(self) -> None:
        """Bad variances, cost and scan settings are refused."""
        with self.assertRaises(ValueError):
            normal_prior_value_of_information(0.0, 0.0, 1.0, lambda q: q)
        with self.assertRaises(ValueError):
            normal_prior_value_of_information(0.0, 1.0, -1.0, lambda q: q)
        with self.assertRaises(ValueError):
            normal_prior_value_of_information(0.0, 1.0, 1.0, lambda q: q, cost=-1.0)
        with self.assertRaises(ValueError):
            normal_prior_value_of_information(0.0, 1.0, 1.0, lambda q: q, scan=0.0)


class LognormalTests(unittest.TestCase):
    """Lognormal measurand with a normal measurement on the log scale."""

    CASES = (
        (0.0, 0.25, 0.1, 1.2),
        (-0.3, 0.5, 0.4, 0.9),
        (0.2, 0.09, 0.02, 1.0),
        (0.0, 1.0, 3.0, 2.5),
    )

    def test_closed_form_equals_quadrature(self) -> None:
        """The put-type formula equals the nested quadrature (rel 1e-8)."""
        for m0, v0, r, k in self.CASES:
            exact = lognormal_value_of_information(m0, v0, r, k, scale=2.0, cost=0.01)
            quad = lognormal_value_of_information(
                m0, v0, r, k, scale=2.0, cost=0.01, method="quadrature"
            )
            self.assertLess(relative(quad.evpi, exact.evpi), 1e-8)
            self.assertLess(relative(quad.evsi, exact.evsi), 1e-8)
            self.assertLess(relative(quad.prior_value, exact.prior_value), 1e-8)
            self.assertEqual(exact.net_value, exact.evsi - 0.01)

    def test_closed_form_prior_value_and_perfect_information(self) -> None:
        """Prior value a (K - E q)+ and EVSI -> EVPI as r -> 0; zero as r -> inf."""
        m0, v0, k = 0.0, 0.25, 1.2
        base = lognormal_value_of_information(m0, v0, 0.1, k)
        self.assertLess(relative(base.prior_value, k - math.exp(m0 + v0 / 2.0)), 1e-12)
        near_perfect = lognormal_value_of_information(m0, v0, 1e-9, k)
        self.assertLess(relative(near_perfect.evsi, near_perfect.evpi), 1e-6)
        useless = lognormal_value_of_information(m0, v0, math.inf, k)
        self.assertEqual(useless.evsi, 0.0)
        previous = math.inf
        for r in (0.01, 0.1, 1.0, 10.0):
            evsi = lognormal_value_of_information(m0, v0, r, k).evsi
            self.assertGreaterEqual(evsi, 0.0)
            self.assertLessEqual(evsi, base.evpi + 1e-14)
            self.assertLess(evsi, previous)
            previous = evsi

    def test_simulation_within_mcse(self) -> None:
        """Seeded simulation of EVPI and EVSI within 4 standard errors."""
        m0, v0, r, k = 0.0, 0.25, 0.1, 1.2
        exact = lognormal_value_of_information(m0, v0, r, k)
        rng = random.Random(1402)
        draws = 150000
        s2 = v0 * r / (v0 + r)
        evpi_terms, evsi_terms = [], []
        for _ in range(draws):
            ell = rng.gauss(m0, math.sqrt(v0))
            z = ell + rng.gauss(0.0, math.sqrt(r))
            m = (m0 * r + v0 * z) / (v0 + r)
            evpi_terms.append(max(k - math.exp(ell), 0.0))
            evsi_terms.append(max(k - math.exp(m + 0.5 * s2), 0.0))
        for terms, total in (
            (evpi_terms, exact.evpi + exact.prior_value),
            (evsi_terms, exact.evsi + exact.prior_value),
        ):
            avg = math.fsum(terms) / draws
            sd = math.sqrt(math.fsum((t - avg) ** 2 for t in terms) / (draws - 1))
            self.assertLess(abs(avg - total), 4.0 * sd / math.sqrt(draws))

    def test_validation(self) -> None:
        """Invalid parameters and method are refused."""
        with self.assertRaises(ValueError):
            lognormal_value_of_information(0.0, 1.0, 1.0, -1.0)
        with self.assertRaises(ValueError):
            lognormal_value_of_information(0.0, 0.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            lognormal_value_of_information(0.0, 1.0, 1.0, 1.0, method="mc")


def exact_pmf(a: int, b: int, n: int, x: int) -> Fraction:
    """Return the beta-binomial probability as an exact rational.

    Args:
        a: Positive integer first shape.
        b: Positive integer second shape.
        n: Sample size.
        x: Number of defects.

    Returns:
        ``C(n, x) B(a + x, b + n - x) / B(a, b)`` with integer shapes.

    References:
        [EQ-MEAS-VOI-005]. Integer shapes make every beta function a ratio of
        factorials.

    """

    def beta(p: int, q: int) -> Fraction:
        """Return ``B(p, q)`` for positive integers.

        Args:
            p: First shape.
            q: Second shape.

        Returns:
            ``(p - 1)! (q - 1)! / (p + q - 1)!``.

        References:
            [EQ-MEAS-VOI-005].

        """
        return Fraction(
            math.factorial(p - 1) * math.factorial(q - 1), math.factorial(p + q - 1)
        )

    return math.comb(n, x) * beta(a + x, b + n - x) / beta(a, b)


def exact_linear_shortfall(a: int, b: int, c: Fraction) -> Fraction:
    """Return ``E[(c - theta)+]`` for ``theta ~ Beta(a, b)`` exactly.

    Args:
        a: Positive integer first shape.
        b: Positive integer second shape.
        c: Rational break-even rate in ``[0, 1]``.

    Returns:
        The expectation by expanding ``(1 - theta)^(b - 1)``.

    References:
        [EQ-MEAS-VOI-005].

    """
    norm = Fraction(
        math.factorial(a + b - 1), math.factorial(a - 1) * math.factorial(b - 1)
    )
    total = Fraction(0)
    for k in range(b):
        p = a + k
        total += (
            (-1) ** k * math.comb(b - 1, k) * (c * c**p / p - c ** (p + 1) / (p + 1))
        )
    return norm * total


class BetaBinomialTests(unittest.TestCase):
    """Defect rate with a binomial sample, exact enumeration."""

    def test_hand_computed_uniform_prior(self) -> None:
        """Beta(1, 1), c = 1/2, n = 1: EVPI = 1/8 and EVSI = 1/12."""
        result = beta_binomial_value_of_information(1.0, 1.0, 1, break_even=0.5)
        self.assertLess(abs(result.evpi - 1.0 / 8.0), 1e-15)
        self.assertLess(abs(result.evsi - 1.0 / 12.0), 1e-15)
        self.assertEqual(result.prior_value, 0.0)

    def test_matches_exact_rational_arithmetic(self) -> None:
        """Integer shapes: EVPI and EVSI equal Fraction arithmetic to 1e-12."""
        for a, b, n, c in ((2, 18, 20, Fraction(3, 20)), (3, 7, 12, Fraction(1, 3))):
            result = beta_binomial_value_of_information(
                float(a), float(b), n, break_even=float(c), scale=1.0
            )
            now = max(c - Fraction(a, a + b), 0)
            evpi = exact_linear_shortfall(a, b, c) - now
            evsi = (
                sum(
                    exact_pmf(a, b, n, x) * max(c - Fraction(a + x, a + b + n), 0)
                    for x in range(n + 1)
                )
                - now
            )
            self.assertLess(relative(result.evpi, float(evpi)), 1e-12)
            self.assertLess(relative(result.evsi, float(evsi)), 1e-12)
            self.assertEqual(sum(exact_pmf(a, b, n, x) for x in range(n + 1)), 1)

    def test_pmf_normalizes_and_has_the_prior_mean(self) -> None:
        """The beta-binomial pmf sums to one with mean n a / (a + b)."""
        a, b, n = 2.5, 4.0, 15
        pmf = [beta_binomial_pmf(a, b, n, x) for x in range(n + 1)]
        self.assertLess(abs(math.fsum(pmf) - 1.0), 1e-13)
        mean = math.fsum(x * p for x, p in enumerate(pmf))
        self.assertLess(relative(mean, n * a / (a + b)), 1e-12)

    def test_quadrature_path_equals_closed_form_path(self) -> None:
        """A callable linear value reproduces the closed forms (rel 1e-9)."""
        for a, b, n, c in (
            (2.0, 18.0, 20, 0.15),
            (0.7, 3.5, 9, 0.3),
            (5.0, 5.0, 6, 0.4),
        ):
            closed = beta_binomial_value_of_information(
                a, b, n, break_even=c, scale=3.0, cost=0.02
            )
            quad = beta_binomial_value_of_information(
                a, b, n, accept_value=lambda t, c=c: 3.0 * (c - t), cost=0.02
            )
            self.assertLess(relative(quad.evpi, closed.evpi), 1e-9)
            self.assertLess(relative(quad.evsi, closed.evsi), 1e-9)
            self.assertLess(relative(quad.prior_value, closed.prior_value), 1e-9)
            self.assertEqual(closed.method, "beta-binomial-closed-form")
            self.assertEqual(quad.method, "beta-binomial-quadrature")

    def test_nonlinear_value_against_exact_moments(self) -> None:
        """Value c - theta^2: EVSI from rational moments, EVPI from beta cdfs."""
        a, b, n, c = 2, 6, 10, Fraction(1, 10)
        result = beta_binomial_value_of_information(
            float(a), float(b), n, accept_value=lambda t: 0.1 - t * t
        )

        def posterior_value(x: int) -> Fraction:
            """Return ``E[c - theta^2 | x]`` exactly.

            Args:
                x: Number of defects.

            Returns:
                ``c - a'(a' + 1) / ((a' + b')(a' + b' + 1))``.

            References:
                [EQ-MEAS-VOI-005].

            """
            ap, bp = a + x, b + n - x
            return c - Fraction(ap * (ap + 1), (ap + bp) * (ap + bp + 1))

        now = max(c - Fraction(a * (a + 1), (a + b) * (a + b + 1)), 0)
        evsi = (
            sum(
                exact_pmf(a, b, n, x) * max(posterior_value(x), 0) for x in range(n + 1)
            )
            - now
        )
        self.assertLess(relative(result.evsi, float(evsi)), 1e-9)
        root = math.sqrt(0.1)
        partial = 0.1 * Beta(a, b).cdf(root) - (
            a * (a + 1) / ((a + b) * (a + b + 1))
        ) * Beta(a + 2, b).cdf(root)
        self.assertLess(relative(result.evpi, partial - float(now)), 1e-9)

    def test_bounds_monotone_in_n_and_limit(self) -> None:
        """0 <= EVSI <= EVPI, EVSI(0) = 0, nondecreasing and tends to EVPI."""
        a, b, c = 2.0, 18.0, 0.15
        evsi = [
            beta_binomial_value_of_information(a, b, n, break_even=c).evsi
            for n in range(0, 41)
        ]
        evpi = beta_binomial_value_of_information(a, b, 5, break_even=c).evpi
        self.assertEqual(evsi[0], 0.0)
        for lo, hi in zip(evsi[:-1], evsi[1:], strict=True):
            self.assertLessEqual(lo, hi + 1e-15)
        self.assertLessEqual(max(evsi), evpi)
        gaps = [
            evpi - beta_binomial_value_of_information(a, b, n, break_even=c).evsi
            for n in (40, 400, 4000)
        ]
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])
        self.assertLess(gaps[2], 1e-2 * evpi)

    def test_validation(self) -> None:
        """Bad shapes, sample size, scale and cost are refused."""
        with self.assertRaises(ValueError):
            beta_binomial_value_of_information(0.0, 1.0, 5)
        with self.assertRaises(ValueError):
            beta_binomial_value_of_information(1.0, 1.0, -1)
        with self.assertRaises(TypeError):
            beta_binomial_value_of_information(1.0, 1.0, 2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            beta_binomial_value_of_information(1.0, 1.0, 5, scale=0.0)
        with self.assertRaises(ValueError):
            beta_binomial_value_of_information(1.0, 1.0, 5, cost=-1.0)
        with self.assertRaises(ValueError):
            beta_binomial_pmf(1.0, 1.0, 5, 6)


class SampleSizeTests(unittest.TestCase):
    """Optimal sample size by net value."""

    def test_normal_case_matches_brute_force_over_the_closed_form(self) -> None:
        """EVSI(n) from the normal closed form: the search finds the argmax."""

        def evsi(n: int) -> float:
            """Return the normal closed-form EVSI of ``n`` repeats.

            Args:
                n: Number of repeats.

            Returns:
                EVSI with noise variance ``1 / n``.

            References:
                [EQ-MEAS-VOI-001].

            """
            return normal_value_of_information(0.3, 1.0, 1.0 / n).evsi

        search = optimal_sample_size(
            evsi, max_n=60, cost_per_unit=0.002, fixed_cost=0.01
        )
        nets = [evsi(n) - 0.01 - 0.002 * n for n in range(1, 61)]
        best = 1 + max(range(60), key=lambda i: (nets[i], -i))
        self.assertEqual(search.best_n, best)
        self.assertGreater(search.best_n, 1)
        self.assertLess(search.best_n, 60)
        self.assertFalse(search.at_upper_bound)
        self.assertEqual(len(search.rows), 61)
        self.assertEqual(search.rows[0].net_value, 0.0)
        self.assertLess(abs(search.best_net_value - nets[best - 1]), 1e-15)

    def test_normal_case_agrees_with_quadrature_ranking(self) -> None:
        """The same optimum results from the quadrature EVSI (small grid)."""
        closed = optimal_sample_size(
            lambda n: normal_value_of_information(0.3, 1.0, 1.0 / n).evsi,
            max_n=15,
            cost_per_unit=0.02,
        )
        quad = optimal_sample_size(
            lambda n: (
                normal_prior_value_of_information(0.3, 1.0, 1.0 / n, lambda q: q).evsi
            ),
            max_n=15,
            cost_per_unit=0.02,
        )
        self.assertEqual(closed.best_n, quad.best_n)
        self.assertLess(abs(closed.best_net_value - quad.best_net_value), 1e-10)

    def test_no_sample_pays_when_cost_is_high(self) -> None:
        """A cost above every EVSI gives n = 0 and net value zero."""
        search = beta_binomial_optimal_sample_size(
            2.0, 18.0, max_n=30, cost_per_unit=1.0, break_even=0.15
        )
        self.assertEqual(search.best_n, 0)
        self.assertEqual(search.best_net_value, 0.0)
        self.assertTrue(all(row.net_value < 0.0 for row in search.rows[1:]))

    def test_free_sampling_hits_the_upper_bound(self) -> None:
        """With no cost the largest size wins and is flagged."""
        search = beta_binomial_optimal_sample_size(
            2.0, 18.0, max_n=25, cost_per_unit=0.0, break_even=0.15
        )
        self.assertTrue(search.at_upper_bound)
        self.assertEqual(search.best_n, 25)

    def test_ties_choose_the_smallest_n(self) -> None:
        """Equal net values give the smaller sample size."""
        search = optimal_sample_size(lambda n: 0.5, max_n=4, cost_per_unit=0.0)
        self.assertEqual(search.best_n, 1)

    def test_beta_binomial_optimum_has_interior_maximum(self) -> None:
        """A defect-rate inspection with per-item cost has an interior optimum."""
        search = beta_binomial_optimal_sample_size(
            2.0, 18.0, max_n=100, cost_per_unit=0.00005, break_even=0.15
        )
        self.assertGreater(search.best_n, 0)
        self.assertFalse(search.at_upper_bound)
        net = [row.net_value for row in search.rows]
        self.assertEqual(max(net), search.best_net_value)

    def test_lognormal_optimum_matches_enumeration(self) -> None:
        """Repeats of noise 1/n on the log scale: argmax by direct enumeration."""
        search = lognormal_optimal_sample_size(
            0.0, 0.25, 0.4, 1.2, max_n=40, cost_per_unit=0.001, fixed_cost=0.002
        )
        nets = []
        for n in range(1, 41):
            evsi = lognormal_value_of_information(0.0, 0.25, 0.4 / n, 1.2).evsi
            nets.append(evsi - 0.002 - 0.001 * n)
        best = 1 + max(range(40), key=lambda i: (nets[i], -i))
        self.assertEqual(search.best_n, best)

    def test_negative_evsi_is_an_error_not_clipped(self) -> None:
        """A clearly negative EVSI raises instead of being set to zero."""
        with self.assertRaises(ArithmeticError):
            optimal_sample_size(lambda n: -0.1, max_n=3, cost_per_unit=0.0)

    def test_validation(self) -> None:
        """Bad bounds and costs are refused."""
        with self.assertRaises(ValueError):
            optimal_sample_size(lambda n: 0.1, max_n=0, cost_per_unit=0.0)
        with self.assertRaises(ValueError):
            optimal_sample_size(lambda n: 0.1, max_n=3, cost_per_unit=-1.0)
        with self.assertRaises(ValueError):
            lognormal_optimal_sample_size(
                0.0, 1.0, 0.0, 1.0, max_n=3, cost_per_unit=0.0
            )


if __name__ == "__main__":
    unittest.main()
