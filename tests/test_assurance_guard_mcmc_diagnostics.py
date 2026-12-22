"""Chain diagnostics must not depend on the unit of the draws.

``R-hat`` and the effective sample size are ratios of variances, so a positive
factor on the draws or a shift cannot change them; the Monte Carlo standard
error and the pooled standard deviation scale with the draws. The checks
multiply four seeded chains by factors from ``1e-300`` to ``1e300`` and expect
the value at factor one, scaled where the quantity has the unit of the draws.

Expected values at factor one come from outside the code under test: the
variances that enter split ``R-hat`` are evaluated in exact rational
arithmetic (``fractions.Fraction`` on the float draws), and the effective
sample size is recomputed by an independent routine written from the
definition of the combined autocorrelation and Geyer's initial positive and
monotone sequences in the docstring of the routine under test. Across scales
the values are compared with a relative tolerance of ``1e-9``: multiplying by
a factor that is not a power of two rounds every draw by up to one unit in the
last place, which moves a ratio of sums of squares by about ``1e-15``.

References:
    [EQ-MCMC-RHAT-001], [EQ-MCMC-ESS-001], [EQ-MCMC-MCSE-001],
    [REF-GELMAN-RUBIN-1992], [REF-VEHTARI-ETAL-2021].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.mcmc.core import (
    MarkovChain,
    MCMCResult,
    convergence_warnings,
    effective_sample_size,
    laplace_approximation,
    monte_carlo_standard_error,
    split_rhat,
    summarize_draws,
)

SCALES = (
    1e-300,
    1e-250,
    1e-170,
    1e-150,
    1e-100,
    1e-3,
    1e3,
    1e100,
    1e150,
    1e160,
    1e200,
    1e300,
)
RELATIVE = 1e-9


def _normal_chains(
    seed: int = 7, count: int = 4, length: int = 200
) -> list[list[float]]:
    """Return seeded standard normal chains.

    References:
        [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

    """
    rng = random.Random(seed)
    return [[rng.gauss(0.0, 1.0) for _ in range(length)] for _ in range(count)]


def _autoregressive_chains(
    seed: int = 11, count: int = 4, length: int = 200, phi: float = 0.8
) -> list[list[float]]:
    """Return seeded AR(1) chains, whose autocorrelation sum is far from one.

    References:
        [REF-GEYER-1992]. No equation is evaluated.

    """
    rng = random.Random(seed)
    chains = []
    for _ in range(count):
        value = rng.gauss(0.0, 1.0)
        chain = []
        for _ in range(length):
            value = phi * value + rng.gauss(0.0, 1.0)
            chain.append(value)
        chains.append(chain)
    return chains


def _scaled(chains: list[list[float]], factor: float) -> list[list[float]]:
    """Return the chains multiplied by one factor.

    References:
        [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

    """
    return [[factor * v for v in chain] for chain in chains]


def _halves(chains: list[list[float]]) -> list[list[float]]:
    """Return the first and second half of every chain, middle draw dropped.

    References:
        [REF-GELMAN-ETAL-2013, Section 11.4]. No equation is evaluated.

    """
    result = []
    for chain in chains:
        half = len(chain) // 2
        result.append(chain[:half])
        result.append(chain[len(chain) - half :])
    return result


def _exact_split_rhat(chains: list[list[float]]) -> float:
    """Return split R-hat from exact rational variances.

    With ``W`` the mean of the within-chain variances and ``B / n`` the
    variance of the chain means, ``R-hat = sqrt(((n - 1) W / n + B / n) / W)``.

    References:
        [EQ-MCMC-RHAT-001], [REF-GELMAN-RUBIN-1992].

    """
    halves = _halves(chains)
    m = len(halves)
    n = len(halves[0])
    exact = [[Fraction(v) for v in chain] for chain in halves]
    means = [sum(chain) / n for chain in exact]
    variances = [
        sum((v - mu) ** 2 for v in chain) / (n - 1)
        for chain, mu in zip(exact, means, strict=True)
    ]
    within = sum(variances) / m
    grand = sum(means) / m
    between_over_n = sum((mu - grand) ** 2 for mu in means) / (m - 1)
    ratio = ((n - 1) * within / n + between_over_n) / within
    return math.sqrt(float(ratio))


def _exact_pooled_variance(chains: list[list[float]]) -> Fraction:
    """Return the unbiased pooled sample variance as an exact rational.

    References:
        [EQ-MCMC-MCSE-001]. The variance of the pooled draws.

    """
    draws = [Fraction(v) for chain in chains for v in chain]
    mu = sum(draws) / len(draws)
    return sum((v - mu) ** 2 for v in draws) / (len(draws) - 1)


def _reference_ess(chains: list[list[float]]) -> float:
    """Return the effective sample size of split chains from the definition.

    Autocovariances ``c_t`` (divisor ``n``, averaged over chains) are exact
    rationals. ``rho_t = 1 - (W - c_t) / var+`` with ``rho_0 = 1``; pairs
    ``(rho_t, rho_{t+1})`` for even ``t`` are kept while their sum is
    positive and ``t < n - 5``; the pair sums are made non-increasing; and
    ``tau = -1 + 2 sum_{t < T} rho_t + rho_T`` with ``rho_T`` counted when
    positive, bounded below by ``1 / log10(M n)``; ``ESS = M n / tau``.

    References:
        [EQ-MCMC-ESS-001], [REF-GEYER-1992], [REF-VEHTARI-ETAL-2021].

    """
    split = _halves(chains)
    m = len(split)
    n = len(split[0])
    exact = [[Fraction(v) for v in chain] for chain in split]
    means = [sum(chain) / n for chain in exact]
    centered = [[v - mu for v in chain] for chain, mu in zip(exact, means, strict=True)]

    def autocovariance(lag: int) -> Fraction:
        """Return the chain-averaged biased autocovariance at one lag.

        References:
            [EQ-MCMC-ESS-001]. The definition of the sample autocovariance.

        """
        total = Fraction(0)
        for chain in centered:
            total += sum(chain[i] * chain[i + lag] for i in range(n - lag))
        return total / (n * m)

    within = autocovariance(0) * n / (n - 1)
    grand = sum(means) / m
    plus = within * (n - 1) / n
    if m > 1:
        plus += sum((mu - grand) ** 2 for mu in means) / (m - 1)

    def rho(lag: int) -> float:
        """Return the combined autocorrelation at one lag.

        References:
            [EQ-MCMC-ESS-001]. The combined autocorrelation estimate.

        """
        if lag == 0:
            return 1.0
        return float(1 - (within - autocovariance(lag)) / plus)

    stored = [0.0] * (n + 2)
    stored[0], stored[1] = rho(0), rho(1)
    even, odd = stored[0], stored[1]
    last = 0
    while last < n - 5 and even + odd > 0.0:
        last += 2
        even, odd = rho(last), rho(last + 1)
        if even + odd >= 0.0:
            stored[last], stored[last + 1] = even, odd
    if even > 0.0:
        stored[last] = even
    for start in range(2, last - 1, 2):
        if stored[start] + stored[start + 1] > stored[start - 2] + stored[start - 1]:
            stored[start] = (stored[start - 2] + stored[start - 1]) / 2.0
            stored[start + 1] = stored[start]
    head = sum(stored[t] for t in range(last)) if last > 0 else stored[0]
    tau = max(-1.0 + 2.0 * head + stored[last], 1.0 / math.log10(m * n))
    return m * n / tau


def _result_from_columns(columns: list[list[tuple[float, ...]]]) -> MCMCResult:
    """Wrap per-chain lists of state vectors in an ``MCMCResult``.

    References:
        [REF-ROBERT-CASELLA-2004, Chapter 7]. No equation is evaluated.

    """
    dimension = len(columns[0][0])
    chains = tuple(
        MarkovChain(
            tuple(rows),
            tuple(0.0 for _ in rows),
            0.5,
            0.5,
            tuple(
                tuple(1.0 if i == j else 0.0 for j in range(dimension))
                for i in range(dimension)
            ),
            0,
            0,
        )
        for rows in columns
    )
    return MCMCResult(chains, tuple(f"x{i}" for i in range(dimension)), "test", 0, 1)


class RatioDiagnosticsAreScaleFree(unittest.TestCase):
    """Split R-hat and the effective sample size ignore the unit of the draws."""

    def test_reference_values_at_unit_scale(self) -> None:
        """At factor one both ratios match the exact and independent references."""
        for name, chains in (
            ("normal", _normal_chains()),
            ("autoregressive", _autoregressive_chains()),
        ):
            with self.subTest(chains=name):
                self.assertAlmostEqual(
                    split_rhat(chains) / _exact_split_rhat(chains), 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    effective_sample_size(chains) / _reference_ess(chains),
                    1.0,
                    delta=1e-9,
                )

    def test_split_rhat_is_the_same_at_every_scale(self) -> None:
        """Split R-hat equals its unit-scale value for scales 1e-300 to 1e300."""
        for name, base in (
            ("normal", _normal_chains()),
            ("autoregressive", _autoregressive_chains()),
        ):
            expected = _exact_split_rhat(base)
            for factor in SCALES:
                with self.subTest(chains=name, factor=factor):
                    value = split_rhat(_scaled(base, factor))
                    self.assertTrue(math.isfinite(value), value)
                    self.assertAlmostEqual(value / expected, 1.0, delta=RELATIVE)

    def test_effective_sample_size_is_the_same_at_every_scale(self) -> None:
        """The effective sample size equals its unit-scale value at every scale."""
        for name, base in (
            ("normal", _normal_chains()),
            ("autoregressive", _autoregressive_chains()),
        ):
            expected = _reference_ess(base)
            for factor in SCALES:
                with self.subTest(chains=name, factor=factor):
                    value = effective_sample_size(_scaled(base, factor))
                    self.assertTrue(math.isfinite(value), value)
                    self.assertAlmostEqual(value / expected, 1.0, delta=RELATIVE)

    def test_unsplit_effective_sample_size_is_scale_free(self) -> None:
        """``split=False`` also gives the same value at small and large scales."""
        base = _autoregressive_chains()
        expected = effective_sample_size(base, split=False)
        for factor in (1e-200, 1e200):
            with self.subTest(factor=factor):
                value = effective_sample_size(_scaled(base, factor), split=False)
                self.assertAlmostEqual(value / expected, 1.0, delta=RELATIVE)

    def test_both_ratios_ignore_a_shift(self) -> None:
        """Adding a constant to every draw changes neither ratio."""
        base = _autoregressive_chains()
        rhat = _exact_split_rhat(base)
        ess = _reference_ess(base)
        for shift in (-5e3, 1e4):
            with self.subTest(shift=shift):
                moved = [[v + shift for v in chain] for chain in base]
                self.assertAlmostEqual(split_rhat(moved) / rhat, 1.0, delta=1e-8)
                self.assertAlmostEqual(
                    effective_sample_size(moved) / ess, 1.0, delta=1e-8
                )

    def test_a_shift_far_above_the_spread_is_still_exact(self) -> None:
        """Chains 1e300 + k 2^970 give the ratios of the integer pattern k.

        The spacing of doubles near 1e300 is 2^944, so the chain means carry a
        relative error of about 2^-26 of the deviations: the comparison
        tolerance is 1e-6.
        """
        pattern = [[0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 1.0, 2.0] for _ in range(4)]
        pattern[1] = [2.0, 0.0, 1.0, 3.0, 2.0, 1.0, 0.0, 1.0]
        pattern[2] = [1.0, 2.0, 0.0, 1.0, 3.0, 0.0, 2.0, 1.0]
        unit = 2.0**970
        moved = [[1e300 + unit * k for k in chain] for chain in pattern]
        expected_rhat = _exact_split_rhat(pattern)
        expected_ess = _reference_ess(pattern)
        self.assertAlmostEqual(split_rhat(moved) / expected_rhat, 1.0, delta=1e-6)
        self.assertAlmostEqual(
            effective_sample_size(moved) / expected_ess, 1.0, delta=1e-6
        )

    def test_constant_chains_with_different_levels_stay_infinite(self) -> None:
        """Constant chains at different levels give R-hat infinity at any scale."""
        for factor in (1.0, 1e-200, 1e-170, 1e200):
            with self.subTest(factor=factor):
                chains = [[factor * (c + 1.0)] * 8 for c in range(4)]
                self.assertEqual(split_rhat(chains), math.inf)

    def test_identical_draws_stay_undefined_at_any_scale(self) -> None:
        """Equal draws give NaN for R-hat and the effective sample size."""
        for factor in (1.0, 1e-300, 1e-170, 1e300):
            with self.subTest(factor=factor):
                chains = [[factor] * 8 for _ in range(3)]
                self.assertTrue(math.isnan(split_rhat(chains)))
                self.assertTrue(math.isnan(effective_sample_size(chains)))
                self.assertTrue(math.isnan(monte_carlo_standard_error(chains)))

    def test_invalid_chains_are_refused_with_the_same_reasons(self) -> None:
        """Short, ragged, empty and non-finite chains still raise ValueError."""
        cases = {
            "short": ([[1.0, 2.0, 3.0]], "at least 4"),
            "ragged": ([[1.0] * 4, [1.0] * 5], "same length"),
            "empty": ([], "at least one chain"),
            "infinite": ([[1.0, 2.0, math.inf, 4.0]], "finite"),
        }
        for label, (chains, text) in cases.items():
            for function in (
                split_rhat,
                effective_sample_size,
                monte_carlo_standard_error,
            ):
                with self.subTest(case=label, function=function.__name__):
                    with self.assertRaises(ValueError) as caught:
                        function(chains)
                    self.assertIn(text, str(caught.exception))


class StandardErrorCarriesTheUnit(unittest.TestCase):
    """The Monte Carlo standard error is ``sd / sqrt(ESS)`` in the unit of the draws."""

    def test_value_at_unit_scale_matches_the_exact_variance(self) -> None:
        """At factor one the error is the exact pooled sd over the reference ESS."""
        base = _autoregressive_chains()
        expected = math.sqrt(float(_exact_pooled_variance(base)) / _reference_ess(base))
        self.assertAlmostEqual(
            monte_carlo_standard_error(base) / expected, 1.0, delta=1e-9
        )

    def test_error_is_proportional_to_the_scale(self) -> None:
        """The error at factor ``s`` is ``s`` times the error at factor one."""
        for name, base in (
            ("normal", _normal_chains()),
            ("autoregressive", _autoregressive_chains()),
        ):
            unit = monte_carlo_standard_error(base)
            for factor in SCALES:
                with self.subTest(chains=name, factor=factor):
                    value = monte_carlo_standard_error(_scaled(base, factor))
                    self.assertTrue(math.isfinite(value), value)
                    self.assertAlmostEqual(value / (factor * unit), 1.0, delta=RELATIVE)

    def test_error_is_returned_when_only_the_deviation_overflows(self) -> None:
        """Draws +-1.79e308 have a pooled sd above the range but a finite error.

        Sixteen draws of either sign give variance ``16 top^2 / 15``; the split
        chains have two draws each, so ``tau = 2`` and ``ESS = 16 / 2 = 8``:
        the error is ``top sqrt(2 / 15)``.
        """
        top = 1.79e308
        chains = [[top, -top, top, -top] for _ in range(4)]
        value = monte_carlo_standard_error(chains)
        self.assertAlmostEqual(value / (top * math.sqrt(2.0 / 15.0)), 1.0, delta=1e-12)

    def test_scale_back_names_the_overflow(self) -> None:
        """Restoring a scale that leaves the double range raises ValueError."""
        from uncertis.stats.inference.mcmc.core import _restore_scale

        with self.assertRaises(ValueError) as caught:
            _restore_scale(1.5, 1100)
        self.assertIn("overflow", str(caught.exception))
        self.assertEqual(_restore_scale(0.75, 3), 6.0)

    def test_error_below_the_smallest_double_is_refused(self) -> None:
        """A positive error that rounds to zero is refused, not returned as 0."""
        tiny = 5e-324
        chains = [[0.0, tiny, 0.0, tiny, tiny, 0.0, tiny, 0.0] for _ in range(4)]
        with self.assertRaises(ValueError) as caught:
            monte_carlo_standard_error(chains)
        self.assertIn("underflow", str(caught.exception))


class SummariesCarryTheUnit(unittest.TestCase):
    """``summarize_draws`` and ``MCMCResult`` statistics follow the scale."""

    def test_summary_scales_with_the_draws(self) -> None:
        """Moments, quantiles and errors scale; ratios and sample sizes do not."""
        base = _autoregressive_chains()
        levels = (0.1, 0.5, 0.9)
        unit = summarize_draws(base, probabilities=levels)
        for factor in SCALES:
            with self.subTest(factor=factor):
                got = summarize_draws(_scaled(base, factor), probabilities=levels)
                for field in ("mean", "standard_deviation", "mcse_mean"):
                    self.assertAlmostEqual(
                        getattr(got, field) / (factor * getattr(unit, field)),
                        1.0,
                        delta=RELATIVE,
                    )
                for (_, value), (_, expected) in zip(
                    got.quantiles, unit.quantiles, strict=True
                ):
                    self.assertAlmostEqual(
                        value / (factor * expected), 1.0, delta=RELATIVE
                    )
                for (_, value), (_, expected) in zip(
                    got.mcse_quantiles, unit.mcse_quantiles, strict=True
                ):
                    self.assertAlmostEqual(
                        value / (factor * expected), 1.0, delta=RELATIVE
                    )
                for field in (
                    "effective_sample_size",
                    "split_rhat",
                    "rank_normalized_rhat",
                    "bulk_effective_sample_size",
                    "tail_effective_sample_size",
                ):
                    self.assertAlmostEqual(
                        getattr(got, field) / getattr(unit, field), 1.0, delta=RELATIVE
                    )

    def test_standard_deviation_at_unit_scale_matches_the_exact_variance(self) -> None:
        """The summary deviation equals the square root of the exact variance."""
        base = _normal_chains()
        expected = math.sqrt(float(_exact_pooled_variance(base)))
        got = summarize_draws(base).standard_deviation
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_summary_refuses_a_deviation_that_overflows(self) -> None:
        """A pooled deviation above the double range is refused, not infinite."""
        top = 1.79e308
        chains = [[top, -top, top, -top] for _ in range(4)]
        with self.assertRaises(ValueError) as caught:
            summarize_draws(chains)
        self.assertIn("overflow", str(caught.exception))

    def test_result_mean_and_covariance_follow_the_scale(self) -> None:
        """Two coordinates of scales ``a`` and ``b`` give covariance ``a b c``."""
        base = _normal_chains(count=3, length=60)
        other = _autoregressive_chains(count=3, length=60)
        unit = _result_from_columns(
            [list(zip(x, y, strict=True)) for x, y in zip(base, other, strict=True)]
        )
        unit_mean = unit.mean()
        unit_cov = unit.covariance()
        pairs = [
            (Fraction(u), Fraction(v))
            for x, y in zip(base, other, strict=True)
            for u, v in zip(x, y, strict=True)
        ]
        centre = (
            sum(a for a, _ in pairs) / len(pairs),
            sum(b for _, b in pairs) / len(pairs),
        )
        for i in range(2):
            for j in range(2):
                exact = sum((p[i] - centre[i]) * (p[j] - centre[j]) for p in pairs) / (
                    len(pairs) - 1
                )
                self.assertAlmostEqual(unit_cov[i][j] / float(exact), 1.0, delta=1e-12)
        for a, b in (
            (1e-150, 1e150),
            (1e150, 1e150),
            (1e-150, 1e-100),
            (1e100, 1e-100),
        ):
            with self.subTest(a=a, b=b):
                columns = [
                    [(a * u, b * v) for u, v in zip(x, y, strict=True)]
                    for x, y in zip(base, other, strict=True)
                ]
                result = _result_from_columns(columns)
                mean = result.mean()
                cov = result.covariance()
                scales = (a, b)
                for i in range(2):
                    self.assertAlmostEqual(
                        mean[i] / (scales[i] * unit_mean[i]), 1.0, delta=RELATIVE
                    )
                    for j in range(2):
                        self.assertAlmostEqual(
                            cov[i][j] / (scales[i] * scales[j] * unit_cov[i][j]),
                            1.0,
                            delta=RELATIVE,
                        )

    def test_result_covariance_refuses_what_it_cannot_represent(self) -> None:
        """A variance beyond the double range, above or below, is refused."""
        base = _normal_chains(count=3, length=60)
        for factor, word in ((1e160, "overflow"), (1e-170, "underflow")):
            with self.subTest(factor=factor):
                result = _result_from_columns(
                    [[(factor * v,) for v in chain] for chain in base]
                )
                with self.assertRaises(ValueError) as caught:
                    result.covariance()
                self.assertIn(word, str(caught.exception))

    def test_result_mean_survives_values_near_the_double_limit(self) -> None:
        """The mean of draws of order 1.7e308 does not overflow in the sum."""
        top = 1.7e308
        columns = [[(top,), (top,), (-top,), (top,)] for _ in range(2)]
        mean = _result_from_columns(columns).mean()[0]
        self.assertAlmostEqual(mean / (0.5 * top), 1.0, delta=1e-12)

    def test_convergence_warnings_do_not_depend_on_the_scale(self) -> None:
        """The warning text for a coordinate is the same at small and large scales."""
        base = _autoregressive_chains(length=120)
        unit = convergence_warnings(
            _result_from_columns([[(v,) for v in chain] for chain in base])
        )
        for factor in (1e-170, 1e-3, 1e200):
            with self.subTest(factor=factor):
                got = convergence_warnings(
                    _result_from_columns(
                        [[(factor * v,) for v in chain] for chain in base]
                    )
                )
                self.assertEqual(got, unit)


class LaplaceModeIsFoundAtAnyScale(unittest.TestCase):
    """A Laplace result flagged as converged is at the mode, whatever the unit.

    For ``log p(x) = -((x - m) / s)^2 / 2`` the mode is ``m``, the covariance
    ``s^2`` and ``log Z = log(s) + log(2 pi) / 2``. For the Gamma shape ``a``
    and scale ``s`` (``log p = a log x - x / s``) the mode is ``a s``, the
    Hessian of ``-log p`` there is ``1 / (a s^2)``, and the Laplace estimate is
    ``a log(a s) - a + log(2 pi) / 2 + log(a s^2) / 2``.
    """

    def _gaussian(self, scale: float, centre: float):
        """Return the Gaussian log-density and its gradient.

        References:
            [EQ-LAPLACE-001]. Closed form.

        """

        def log_density(x):
            """Return the log-density up to a constant."""
            return -0.5 * ((x[0] - centre) / scale) ** 2

        def gradient(x):
            """Return its analytic gradient."""
            return ((centre - x[0]) / scale**2,)

        return log_density, gradient

    def test_gaussian_mode_is_found_for_every_derivative_method(self) -> None:
        """Starting half a deviation away, the mode, variance and ``log Z`` are exact.

        The finite-difference Hessian has a rounding error of about
        ``eps / 1e-8`` of its size (step ``1e-4`` of the point), so its
        ``log Z`` is compared with ``1e-7`` instead of ``1e-9``.
        """
        log_two_pi_half = 0.5 * math.log(2.0 * math.pi)
        for method in ("auto", "reverse", "finite-difference", "analytic"):
            for scale in (1e-10, 1e-3, 1.0, 1e6, 1e8, 1e10, 1e50, 1e100, 1e150):
                for offset in (0.0, 1e3):
                    with self.subTest(method=method, scale=scale, offset=offset):
                        centre = offset * scale
                        log_density, gradient = self._gaussian(scale, centre)
                        result = laplace_approximation(
                            log_density,
                            (centre + 0.5 * scale,),
                            gradient=gradient if method == "analytic" else method,
                        )
                        self.assertTrue(result.converged)
                        self.assertLess(abs(result.mode[0] - centre) / scale, 1e-6)
                        self.assertAlmostEqual(
                            result.covariance[0][0] / scale**2, 1.0, delta=1e-6
                        )
                        self.assertAlmostEqual(
                            result.log_normalizer,
                            log_two_pi_half + math.log(scale),
                            delta=1e-7 if method == "finite-difference" else 1e-9,
                        )

    def test_a_converged_flag_never_hides_a_displaced_mode(self) -> None:
        """A true ``converged`` means the mode is within 1e-5 deviations of ``m``."""
        for scale in (
            1e-150,
            1e-100,
            1e-20,
            1e-5,
            1.0,
            1e5,
            1e7,
            1e8,
            1e9,
            1e12,
            1e100,
        ):
            for distance in (0.5, 3.0, 40.0):
                with self.subTest(scale=scale, distance=distance):
                    log_density, _ = self._gaussian(scale, 0.0)
                    result = laplace_approximation(log_density, (distance * scale,))
                    if result.converged:
                        self.assertLess(abs(result.mode[0]) / scale, 1e-5)

    def test_gamma_mode_and_normalizer_follow_the_closed_form(self) -> None:
        """A skewed target of scale 1e-3 to 1e150 gives the closed-form estimate."""
        shape = 20.0
        for scale in (1e-3, 1.0, 1e5, 1e9, 1e50, 1e150):
            with self.subTest(scale=scale):

                def log_density(x, scale=scale):
                    """Return the Gamma log-density up to a constant."""
                    return shape * math.log(x[0]) - x[0] / scale

                result = laplace_approximation(
                    log_density, (0.7 * shape * scale,), gradient="finite-difference"
                )
                mode = shape * scale
                deviation = math.sqrt(shape) * scale
                expected = (
                    shape * math.log(mode)
                    - shape
                    + 0.5 * math.log(2.0 * math.pi)
                    + 0.5 * math.log(shape * scale**2)
                )
                self.assertTrue(result.converged)
                self.assertLess(abs(result.mode[0] - mode), 1e-5 * deviation)
                self.assertAlmostEqual(
                    result.log_normalizer,
                    expected,
                    delta=1e-6 * max(1.0, abs(expected)),
                )


class DampedNewtonStep(unittest.TestCase):
    """The damped Newton step of the mode search never accepts an ascent."""

    def test_overshooting_step_is_halved_until_the_objective_drops(self) -> None:
        """For ``f = x^2`` from 1 the step 3 lands at 0.5 after one halving."""
        from uncertis.stats.inference.mcmc.core import _damped_step

        point, value, evaluations = _damped_step(
            lambda p: p[0] ** 2, (1.0,), (3.0,), 1.0
        )
        self.assertEqual(point, (-0.5,))
        self.assertEqual(value, 0.25)
        self.assertEqual(evaluations, 2)

    def test_failed_and_out_of_domain_trials_are_skipped(self) -> None:
        """A trial that raises ValueError counts as failed; a full ascent gives None."""
        from uncertis.stats.inference.mcmc.core import _damped_step

        def logarithm(p):
            """Return ``x - log x`` (ValueError for ``x <= 0``), minimal at 1."""
            return p[0] - math.log(p[0])

        point, _, _ = _damped_step(logarithm, (3.0,), (6.0,), 3.0 - math.log(3.0))
        self.assertEqual(point, (1.5,))
        none, value, evaluations = _damped_step(lambda p: 5.0, (0.0,), (1.0,), 1.0)
        self.assertIsNone(none)
        self.assertEqual(value, 1.0)
        self.assertEqual(evaluations, 41)


class NewtonPointOutsideTheSupport(unittest.TestCase):
    """A mode that the Newton steps cannot reach is not given as found."""

    def test_no_admissible_step_keeps_the_point_and_is_not_converged(self) -> None:
        """The density vanishes beyond ``1e-6`` of the start; the mode is ``5e7`` away.

        BFGS stops at the start, because the gradient norm ``5e-9`` is below
        its tolerance, which is absolute for an objective of size one or more
        (hence the constant). The Newton decrement there is ``0.25``, and
        every trial of the damped step, down to ``2**-40`` of the full step
        (``4.5e-5``), lies outside the support.
        """
        scale = 1e8
        start = 0.5 * scale

        def log_density(x):
            """Return a Gaussian log-density on a window about the start."""
            value = x[0]
            if value - start > 1e-6 or start - value > 1e-6:
                return -math.inf
            return -1.0 - 0.5 * (value / scale) * (value / scale)

        for option in ("auto", "autodiff", "reverse"):
            with self.subTest(gradient=option):
                result = laplace_approximation(log_density, (start,), gradient=option)
                self.assertFalse(result.converged)
                self.assertEqual(result.mode, (start,))
                self.assertAlmostEqual(
                    result.covariance[0][0] / scale**2, 1.0, delta=1e-9
                )


if __name__ == "__main__":
    unittest.main()
