"""Tests of the profile-likelihood interval and the unknown noise variance.

No roadmap fixture covers this package, so no ``FX-`` identifier is used.
Every expected number is recomputed here by an independent route:

* ``dense likelihood``: the Gaussian density of the record with the covariance
  ``sigma^2 exp(-|t_i - t_j| / tau) + R delta_ij`` factored by Cholesky, with
  the generalised least squares level written from the dense solve;
* ``brute force``: Nelder-Mead maximization of the dense likelihood over the
  level and the spread (for the profile) or over all four parameters;
* ``existing module``: ``reversion_log_likelihood`` and ``fit_bias_reversion``
  of ``measurement.bias_reversion_estimate``;
* ``finite differences``: central differences of the dense likelihood, for the
  Schur complement behind the covariance;
* seeded simulation, only as a check within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-FUS-120], [EQ-MEAS-FUS-121], [EQ-MEAS-FUS-122],
    [EQ-MEAS-FUS-123], [EQ-MEAS-FUS-102], [EQ-MEAS-FUS-104].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from statistics import NormalDist

from uncertis.measurement import (
    fit_bias_reversion,
    fit_bias_reversion_unknown_noise,
    noisy_reversion_log_likelihood,
    noisy_reversion_study,
    reversion_interval_study,
    reversion_log_likelihood,
    reversion_profile_interval,
    reversion_profile_log_likelihood,
    simulate_bias_readings,
)
from uncertis.numerics.linalg import inverse_spd, log_det_spd, solve_spd
from uncertis.numerics.optimize import minimize_nelder_mead

TIMES = (0.0, 0.7, 1.5, 2.1, 3.4, 4.0, 5.2, 6.1, 7.5, 8.0, 9.3, 10.1, 11.6, 12.0)
NOISE = 0.25


def close(actual: float, expected: float, rel: float = 1e-12, tiny: float = 1e-15):
    """Return whether two numbers agree to a relative tolerance.

    Args:
        actual: Computed value.
        expected: Reference value.
        rel: Relative tolerance.
        tiny: Absolute floor for references near zero.

    Returns:
        ``True`` if ``|actual - expected| <= rel |expected| + tiny``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(actual - expected) <= rel * abs(expected) + tiny


def covariance(
    times: Sequence[float], noise: float, tau: float, sd: float
) -> tuple[tuple[float, ...], ...]:
    """Return the dense covariance of the readings.

    Args:
        times: Reading times.
        noise: ``R >= 0``.
        tau: ``tau``.
        sd: ``sigma``.

    Returns:
        ``sigma^2 exp(-|t_i - t_j| / tau) + R delta_ij``.

    References:
        [EQ-MEAS-FUS-102]. The covariance is written from the process law.

    """
    n = len(times)
    return tuple(
        tuple(
            sd * sd * math.exp(-abs(times[i] - times[j]) / tau)
            + (noise if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )


def dense_loglik(
    times: Sequence[float],
    z: Sequence[float],
    noise: float,
    level: float,
    tau: float,
    sd: float,
) -> float:
    """Return the Gaussian log density with the dense covariance.

    Args:
        times: Reading times.
        z: Readings minus the reference.
        noise: ``R >= 0``.
        level: ``mu``.
        tau: ``tau``.
        sd: ``sigma``.

    Returns:
        ``-0.5 (n log 2 pi + log |S| + (z - mu)' S^-1 (z - mu))``.

    References:
        [EQ-MEAS-FUS-102]. The dense density is the reference.

    """
    cov = covariance(times, noise, tau, sd)
    r = tuple(v - level for v in z)
    quad = math.fsum(a * b for a, b in zip(r, solve_spd(cov, r), strict=True))
    return -0.5 * (len(z) * math.log(2.0 * math.pi) + log_det_spd(cov) + quad)


def dense_gls(
    times: Sequence[float], z: Sequence[float], noise: float, tau: float, sd: float
) -> tuple[float, float]:
    """Return the generalised least squares level and its variance.

    Args:
        times: Reading times.
        z: Readings minus the reference.
        noise: ``R >= 0``.
        tau: ``tau``.
        sd: ``sigma``.

    Returns:
        ``(1' S^-1 z / 1' S^-1 1, 1 / 1' S^-1 1)``.

    References:
        [EQ-MEAS-FUS-120]. The dense solve is the reference.

    """
    cov = covariance(times, noise, tau, sd)
    ones = (1.0,) * len(z)
    si1 = solve_spd(cov, ones)
    siz = solve_spd(cov, tuple(z))
    denom = math.fsum(si1)
    return math.fsum(a * b for a, b in zip(ones, siz, strict=True)) / denom, 1.0 / denom


def dense_profile_max(
    times: Sequence[float],
    z: Sequence[float],
    noise: float,
    tau: float,
    factors: Sequence[float] = (0.3, 1.0, 2.5),
) -> float:
    """Maximize the dense log-likelihood over the level and the spread.

    Args:
        times: Reading times.
        z: Readings minus the reference.
        noise: ``R``.
        tau: ``tau``.
        factors: Starting spreads, as multiples of the sample deviation.

    Returns:
        The largest value found by Nelder-Mead over ``(mu, log sigma)`` from
        the starts.

    References:
        [EQ-MEAS-FUS-120]. A brute-force maximization.

    """
    centre = math.fsum(z) / len(z)
    sd0 = math.sqrt(math.fsum((v - centre) ** 2 for v in z) / (len(z) - 1))
    best = -math.inf
    for factor in factors:
        run = minimize_nelder_mead(
            lambda x: -dense_loglik(times, z, noise, x[0], tau, math.exp(x[1])),
            (centre, math.log(sd0 * factor)),
            initial_step=0.2,
            tolerance=1e-15,
            max_evaluations=6000,
        )
        best = max(best, -run.value)
    return best


def dense_profile(
    times: Sequence[float], z: Sequence[float], noise: float, tau: float
) -> float:
    """Return the dense profile over the level and the spread, over a full range.

    The spread is searched on a grid of step 0.1 in ``log sigma`` from 7 below
    to 7 above the log sample deviation (the level is the dense generalised
    least squares one) and every grid local maximum within 3 of the best is
    polished by golden section, so a second separate maximum is not missed.

    Args:
        times: Reading times.
        z: Readings minus the reference.
        noise: ``R``.
        tau: ``tau``.

    Returns:
        The largest value found.

    References:
        [EQ-MEAS-FUS-120]. A brute-force maximization over a full range.

    """
    centre = math.fsum(z) / len(z)
    sd0 = math.sqrt(math.fsum((v - centre) ** 2 for v in z) / (len(z) - 1))

    def value(a: float) -> float:
        """Return the dense log-likelihood at the GLS level and ``log sigma``.

        Args:
            a: ``log sigma``.

        Returns:
            The log density.

        References:
            [EQ-MEAS-FUS-120]. The dense density is the reference.

        """
        sd = math.exp(a)
        level, _ = dense_gls(times, z, noise, tau, sd)
        return dense_loglik(times, z, noise, level, tau, sd)

    grid = [math.log(sd0) + 0.1 * k for k in range(-70, 71)]
    values = [value(g) for g in grid]
    top = max(values)
    best = top
    for i in range(len(grid)):
        left = values[i - 1] if i > 0 else -math.inf
        right = values[i + 1] if i < len(grid) - 1 else -math.inf
        if values[i] < left or values[i] < right or values[i] < top - 3.0:
            continue
        a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
        phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c, d = b - phi * (b - a), a + phi * (b - a)
        fc, fd = value(c), value(d)
        for _ in range(30):
            if fc >= fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = value(c)
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = value(d)
        best = max(best, fc, fd)
    return best


def regular(n: int, gap: float) -> tuple[float, ...]:
    """Return ``n`` equally spaced times.

    Args:
        n: Number of times.
        gap: Spacing.

    Returns:
        ``gap, 2 gap, ..., n gap``.

    References:
        [EQ-MEAS-FUS-102]. No mathematical equation is evaluated.

    """
    return tuple(gap * k for k in range(1, n + 1))


def record(seed: int) -> tuple[float, ...]:
    """Return a seeded record on :data:`TIMES`.

    Args:
        seed: Seed.

    Returns:
        Readings of a bias with level 0.4, ``tau`` 3.5 and ``sigma`` 1.2.

    References:
        [EQ-MEAS-FUS-102]. Test data.

    """
    return simulate_bias_readings(TIMES, NOISE, 0.4, 3.5, 1.2, seed)[0]


class ProfileLikelihoodTests(unittest.TestCase):
    """The profile log-likelihood of the reversion time."""

    def test_closed_form_level_equals_dense_gls(self) -> None:
        """The profiled level and its variance equal the dense GLS solution."""
        y = record(3)
        for tau in (0.6, 2.0, 9.0):
            point = reversion_profile_log_likelihood(TIMES, y, NOISE, tau)
            level, variance = dense_gls(TIMES, y, NOISE, tau, point.stationary_sd)
            self.assertTrue(close(point.level, level, 1e-9, 1e-12))
            self.assertTrue(close(point.level_variance, variance, 1e-9))
            dense = dense_loglik(TIMES, y, NOISE, level, tau, point.stationary_sd)
            self.assertTrue(close(point.log_likelihood, dense, 1e-12))

    def test_profile_equals_brute_force_maximization(self) -> None:
        """The profile equals a Nelder-Mead maximum over the level and spread."""
        y = record(5)
        for tau in (0.5, 2.0, 8.0):
            point = reversion_profile_log_likelihood(TIMES, y, NOISE, tau)
            brute = dense_profile_max(TIMES, y, NOISE, tau)
            self.assertLessEqual(abs(point.log_likelihood - brute), 1e-8)
            self.assertGreaterEqual(point.log_likelihood, brute - 1e-9)

    def test_sigma_search_finds_the_better_of_two_maxima(self) -> None:
        """Where the likelihood in ``log sigma`` has two maxima the best is kept.

        Twelve readings at spacing 0.25 (R 0.04, tau 50, sigma 1, seed 18): at
        ``tau = 50`` the white-noise limit ``sigma -> 0`` has -4.046 and the
        interior maximum -3.823; a coarse search at the limit missed the
        interior one by 0.22.
        """
        times = regular(12, 0.25)
        y, _ = simulate_bias_readings(times, 0.04, 0.0, 50.0, 1.0, 18)
        point = reversion_profile_log_likelihood(times, y, 0.04, 50.0)
        brute = dense_profile(times, y, 0.04, 50.0)
        self.assertLessEqual(abs(point.log_likelihood - brute), 1e-8)
        self.assertFalse(point.sd_at_lower_edge)
        edge = dense_loglik(times, y, 0.04, math.fsum(y) / 12, 50.0, 1e-6)
        self.assertGreater(point.log_likelihood, edge + 0.1)

    def test_sigma_search_extends_beyond_the_default_grid(self) -> None:
        """At a very large ``tau`` the best spread is far above the sample one."""
        rng = random.Random(2024)
        times: list[float] = []
        clock = 0.0
        for _ in range(25):
            clock += rng.uniform(0.2, 2.0)
            times.append(round(clock, 3))
        y, _ = simulate_bias_readings(times, 0.1, -0.3, 2.0, 0.7, 77)
        point = reversion_profile_log_likelihood(times, y, 0.1, 1e5)
        brute = dense_profile(times, y, 0.1, 1e5)
        self.assertLessEqual(abs(point.log_likelihood - brute), 1e-6)
        sample_sd = math.sqrt(math.fsum((v - math.fsum(y) / 25) ** 2 for v in y) / 24)
        self.assertGreater(point.stationary_sd, math.exp(5.0) * sample_sd)
        self.assertFalse(point.sd_at_upper_edge)

    def test_no_grid_value_exceeds_the_profile(self) -> None:
        """A grid over the spread at the GLS level stays below the profile."""
        y = record(8)
        tau = 3.0
        point = reversion_profile_log_likelihood(TIMES, y, NOISE, tau)
        for k in range(-30, 31):
            sd = point.stationary_sd * math.exp(0.05 * k)
            level, _ = dense_gls(TIMES, y, NOISE, tau, sd)
            dense = dense_loglik(TIMES, y, NOISE, level, tau, sd)
            self.assertLessEqual(dense, point.log_likelihood + 1e-10)

    def test_profile_maximum_equals_full_maximum(self) -> None:
        """The profile peaks at the value and place of ``fit_bias_reversion``."""
        for seed in (3, 5, 11):
            y = record(seed)
            fit = fit_bias_reversion(TIMES, y, NOISE)
            at_fit = reversion_profile_log_likelihood(
                TIMES, y, NOISE, fit.reversion_time
            )
            self.assertLessEqual(abs(at_fit.log_likelihood - fit.log_likelihood), 1e-7)
            for k in range(-24, 25):
                tau = fit.reversion_time * math.exp(0.25 * k)
                value = reversion_profile_log_likelihood(
                    TIMES, y, NOISE, tau
                ).log_likelihood
                self.assertLessEqual(value, fit.log_likelihood + 1e-9)
            run = minimize_nelder_mead(
                lambda x, y=y: (
                    -reversion_profile_log_likelihood(
                        TIMES, y, NOISE, math.exp(x[0])
                    ).log_likelihood
                ),
                (math.log(fit.reversion_time) + 0.7,),
                initial_step=0.2,
                tolerance=1e-15,
            )
            self.assertLessEqual(abs(-run.value - fit.log_likelihood), 1e-7)
            self.assertTrue(close(math.exp(run.x[0]), fit.reversion_time, 1e-3))

    def test_profile_at_a_held_reversion_time_equals_the_held_fit(self) -> None:
        """Holding ``tau`` in ``fit_bias_reversion`` gives the profile value."""
        y = record(5)
        for tau in (0.8, 3.5, 12.0):
            held = fit_bias_reversion(TIMES, y, NOISE, reversion_time=tau)
            point = reversion_profile_log_likelihood(TIMES, y, NOISE, tau)
            self.assertLessEqual(abs(point.log_likelihood - held.log_likelihood), 1e-7)
            self.assertTrue(close(point.level, held.level, 1e-4, 1e-6))
            self.assertTrue(close(point.stationary_sd, held.stationary_sd, 1e-4))

    def test_reference_is_subtracted(self) -> None:
        """A known reference shifts the record and nothing else."""
        y = record(3)
        ref = tuple(0.3 * t for t in TIMES)
        shifted = tuple(a + b for a, b in zip(y, ref, strict=True))
        plain = reversion_profile_log_likelihood(TIMES, y, NOISE, 2.0)
        refd = reversion_profile_log_likelihood(
            TIMES, shifted, NOISE, 2.0, reference=ref
        )
        self.assertTrue(close(plain.log_likelihood, refd.log_likelihood, 1e-12))
        self.assertTrue(close(plain.level, refd.level, 1e-10, 1e-12))

    def test_validation(self) -> None:
        """Invalid records and parameters are refused."""
        y = record(3)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES, y, 0.0, 2.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES, y, NOISE, -1.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES[:4], y[:4], NOISE, 2.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES, y[:-1], NOISE, 2.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES, (1.0,) * len(TIMES), NOISE, 2.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(tuple(reversed(TIMES)), y, NOISE, 2.0)
        with self.assertRaises(ValueError):
            reversion_profile_log_likelihood(TIMES, y, NOISE, 2.0, reference=(0.0,) * 3)


class IntervalTests(unittest.TestCase):
    """The likelihood-ratio interval of the reversion time."""

    def test_threshold_is_the_chi_square_quantile(self) -> None:
        """The threshold is the chi-square(1) quantile: erf recovers the level."""
        y = record(5)
        for level in (0.5, 0.9, 0.95, 0.99):
            interval = reversion_profile_interval(TIMES, y, NOISE, confidence=level)
            cdf = math.erf(math.sqrt(interval.threshold / 2.0))
            self.assertLessEqual(abs(cdf - level), 1e-14)
            z = NormalDist().inv_cdf(0.5 + level / 2.0)
            self.assertTrue(close(interval.threshold, z * z, 1e-14))

    def test_ends_have_the_threshold_deviance_by_brute_force(self) -> None:
        """At every closed end ``2 (l_max - l_p)`` is the threshold, by brute force.

        The records include one with an open lower end (seed 21) whose upper
        end an earlier search over the spread placed too low (39.57 instead of
        50.25).
        """
        closed = 0
        for seed in (3, 5, 11, 21):
            y = record(seed)
            interval = reversion_profile_interval(TIMES, y, NOISE)
            fit = fit_bias_reversion(TIMES, y, NOISE)
            self.assertTrue(interval.maximum_confirmed)
            self.assertTrue(interval.ends_verified)
            self.assertLessEqual(
                abs(interval.log_likelihood_max - fit.log_likelihood), 1e-7
            )
            ends = []
            if not interval.lower_open:
                ends.append(interval.lower)
            if not interval.upper_open:
                ends.append(interval.upper)
            for end in ends:
                closed += 1
                brute = dense_profile(TIMES, y, NOISE, end)
                deviance = 2.0 * (fit.log_likelihood - brute)
                self.assertLessEqual(abs(deviance - interval.threshold), 1e-5)
            if not interval.lower_open:
                self.assertLess(interval.lower, fit.reversion_time)
            if not interval.upper_open:
                self.assertGreater(interval.upper, fit.reversion_time)
            checks = []
            if not interval.lower_open:
                checks += [
                    (interval.lower * 1.02, True),
                    (interval.lower * 0.98, False),
                ]
            if not interval.upper_open:
                checks += [
                    (interval.upper * 0.98, True),
                    (interval.upper * 1.02, False),
                ]
            for tau, inside in checks:
                value = reversion_profile_log_likelihood(
                    TIMES, y, NOISE, tau
                ).log_likelihood
                self.assertEqual(
                    2.0 * (fit.log_likelihood - value) <= interval.threshold, inside
                )
        self.assertGreaterEqual(closed, 6)

    def test_upper_end_with_two_maxima_in_sigma_is_not_too_low(self) -> None:
        """Seed 21 of the design: the upper end lies between 45 and 52."""
        y = record(21)
        fit = fit_bias_reversion(TIMES, y, NOISE)
        interval = reversion_profile_interval(TIMES, y, NOISE)
        self.assertTrue(interval.lower_open)
        self.assertFalse(interval.upper_open)
        for tau, inside in ((45.0, True), (52.0, False)):
            brute = dense_profile(TIMES, y, NOISE, tau)
            deviance = 2.0 * (fit.log_likelihood - brute)
            self.assertEqual(deviance <= interval.threshold, inside)
            self.assertEqual(tau < interval.upper, inside)

    def test_deviance_grows_away_from_the_estimate(self) -> None:
        """The deviance rises on both sides of the estimate along a grid."""
        y = record(5)
        fit = fit_bias_reversion(TIMES, y, NOISE)
        for sign in (1.0, -1.0):
            previous = 0.0
            for k in range(1, 9):
                tau = fit.reversion_time * math.exp(sign * 0.3 * k)
                value = reversion_profile_log_likelihood(
                    TIMES, y, NOISE, tau
                ).log_likelihood
                deviance = 2.0 * (fit.log_likelihood - value)
                self.assertGreaterEqual(deviance, previous - 1e-9)
                previous = deviance

    def test_both_ends_open_for_readings_without_a_bias(self) -> None:
        """Independent readings of the noise alone leave both ends open."""
        times = regular(20, 1.0)
        for seed in (1, 4):
            rng = random.Random(seed)
            y = tuple(rng.gauss(0.0, 0.5) for _ in times)
            interval = reversion_profile_interval(times, y, NOISE)
            self.assertTrue(interval.lower_open)
            self.assertTrue(interval.upper_open)
            self.assertEqual(interval.lower, 0.0)
            self.assertEqual(interval.upper, math.inf)
            self.assertTrue(interval.maximum_confirmed)

    def test_open_end_at_a_search_limit(self) -> None:
        """A limit below the true end reports the end open and flags it."""
        times = regular(24, 1.0)
        y, _ = simulate_bias_readings(times, 0.01, 0.0, 200.0, 5.0, 2)
        wide = reversion_profile_interval(times, y, 0.01)
        self.assertFalse(wide.upper_open)
        self.assertGreater(wide.upper, 1000.0)
        narrow = reversion_profile_interval(times, y, 0.01, upper_limit=100.0)
        self.assertTrue(narrow.upper_open)
        self.assertEqual(narrow.upper, math.inf)
        self.assertEqual(narrow.upper_limit, 100.0)
        self.assertFalse(narrow.lower_open)
        self.assertTrue(close(narrow.lower, wide.lower, 1e-6))
        high = reversion_profile_interval(times, y, 0.01, lower_limit=wide.lower * 2.0)
        self.assertTrue(high.lower_open)
        self.assertEqual(high.lower, 0.0)

    def test_short_record_leaves_both_ends_open_and_a_long_one_closes_them(
        self,
    ) -> None:
        """A short record leaves both ends open, a long record closes them."""
        y, _ = simulate_bias_readings(regular(12, 0.25), 0.04, 0.0, 50.0, 1.0, 3)
        short = reversion_profile_interval(regular(12, 0.25), y, 0.04)
        self.assertTrue(short.lower_open)
        self.assertTrue(short.upper_open)
        times = regular(150, 1.0)
        y, _ = simulate_bias_readings(times, NOISE, 0.0, 5.0, 1.2, 4)
        long = reversion_profile_interval(times, y, NOISE)
        self.assertFalse(long.lower_open or long.upper_open)
        self.assertLess(long.lower, long.upper)
        self.assertTrue(math.isfinite(long.upper) and long.lower > 0.0)

    def test_long_record_agrees_with_the_wald_interval(self) -> None:
        """On a long record both intervals contain the estimate and overlap."""
        times = regular(150, 1.0)
        y, _ = simulate_bias_readings(times, NOISE, 0.0, 5.0, 1.2, 4)
        fit = fit_bias_reversion(times, y, NOISE)
        interval = reversion_profile_interval(times, y, NOISE)
        wald_low, wald_high = fit.reversion_time_interval
        self.assertTrue(fit.identified)
        self.assertLess(interval.lower, fit.reversion_time)
        self.assertGreater(interval.upper, fit.reversion_time)
        self.assertLess(max(interval.lower, wald_low), min(interval.upper, wald_high))

    def test_validation(self) -> None:
        """Invalid arguments are refused."""
        y = record(3)
        with self.assertRaises(ValueError):
            reversion_profile_interval(TIMES, y, NOISE, confidence=1.0)
        with self.assertRaises(ValueError):
            reversion_profile_interval(TIMES, y, NOISE, lower_limit=0.0)
        with self.assertRaises(ValueError):
            reversion_profile_interval(
                TIMES, y, NOISE, lower_limit=5.0, upper_limit=2.0
            )
        with self.assertRaises(ValueError):
            reversion_profile_interval(TIMES, y, NOISE, lower_limit=1e9)
        with self.assertRaises(ValueError):
            reversion_profile_interval(TIMES, y, -1.0)
        with self.assertRaises(ValueError):
            reversion_interval_study(TIMES, NOISE, 0.4, 3.5, 1.2, 1, 0)
        with self.assertRaises(ValueError):
            reversion_interval_study(TIMES, NOISE, 0.4, 3.5, 1.2, 5.0, 0)  # type: ignore[arg-type]

    def test_study_coverage_of_both_intervals(self) -> None:
        """Seeded coverage of both intervals over the same records.

        The likelihood-ratio coverage must not lie more than 3 Monte Carlo
        standard errors below 0.95 and must not be below the Wald coverage.
        With 24 records the band cannot tell 0.85 from 0.95 reliably (a true
        coverage of 0.85 passes with probability about 0.7), so the paired
        comparison on the same records and the larger runs in the registry
        carry the evidence; the band guards against a gross failure only.
        """
        times = regular(40, 1.0)
        reps = 24
        study = reversion_interval_study(times, NOISE, 0.4, 5.0, 1.2, reps, 100)
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertEqual(study.repetitions, reps)
        self.assertEqual(study.maximum_unconfirmed, 0)
        self.assertGreaterEqual(study.likelihood_coverage, 0.95 - 3.0 * mcse)
        self.assertGreater(study.wald_identified, reps - 3)
        self.assertGreaterEqual(
            study.likelihood_coverage_identified, study.wald_coverage
        )
        self.assertLessEqual(study.lower_open + study.upper_open, 3)


class NoisyLikelihoodTests(unittest.TestCase):
    """The log-likelihood with a free noise variance and its identification."""

    def test_equals_the_existing_likelihood_at_the_true_noise(self) -> None:
        """At ``R > 0`` it equals ``reversion_log_likelihood`` to 1e-12."""
        y = record(3)
        for level, tau, sd in ((0.4, 3.5, 1.2), (-0.2, 0.8, 0.5), (1.0, 20.0, 2.0)):
            new = noisy_reversion_log_likelihood(TIMES, y, NOISE, level, tau, sd)
            old = reversion_log_likelihood(TIMES, y, NOISE, level, tau, sd)
            self.assertTrue(close(new, old, 1e-12))
            self.assertTrue(
                close(new, dense_loglik(TIMES, y, NOISE, level, tau, sd), 1e-12)
            )

    def test_zero_noise_equals_the_dense_density(self) -> None:
        """At ``R = 0`` (refused by the old function) it equals the dense one."""
        y = record(3)
        with self.assertRaises(ValueError):
            reversion_log_likelihood(TIMES, y, 0.0, 0.4, 3.5, 1.2)
        new = noisy_reversion_log_likelihood(TIMES, y, 0.0, 0.4, 3.5, 1.2)
        self.assertTrue(close(new, dense_loglik(TIMES, y, 0.0, 0.4, 3.5, 1.2), 1e-12))
        tiny = noisy_reversion_log_likelihood(TIMES, y, 1e-10, 0.4, 3.5, 1.2)
        self.assertLessEqual(abs(tiny - new), 1e-7)

    def test_noise_and_spread_separate_only_through_the_correlation(self) -> None:
        """With ``tau`` far below the gaps only ``sigma^2 + R`` matters."""
        times = regular(16, 1.0)
        y, _ = simulate_bias_readings(times, 0.3, 0.2, 1.5, 0.8, 7)
        tiny_tau = 1e-3
        base = noisy_reversion_log_likelihood(times, y, 0.25, 0.2, tiny_tau, 1.0)
        for noise, sd2 in ((0.5, 0.75), (1.0, 0.25), (0.0, 1.25), (1.25, 1e-12)):
            other = noisy_reversion_log_likelihood(
                times, y, noise, 0.2, tiny_tau, math.sqrt(sd2)
            )
            self.assertTrue(close(other, base, 1e-12))
        white = -0.5 * math.fsum(
            math.log(2.0 * math.pi * 1.25) + (v - 0.2) ** 2 / 1.25 for v in y
        )
        self.assertTrue(close(base, white, 1e-12))
        moderate = noisy_reversion_log_likelihood(times, y, 0.25, 0.2, 2.0, 1.0)
        other = noisy_reversion_log_likelihood(times, y, 1.0, 0.2, 2.0, 0.5)
        self.assertGreater(abs(moderate - other), 1e-2)

    def test_validation(self) -> None:
        """Invalid arguments are refused and ``R = 0`` is allowed."""
        y = record(3)
        with self.assertRaises(ValueError):
            noisy_reversion_log_likelihood(TIMES, y, -0.1, 0.4, 3.5, 1.2)
        with self.assertRaises(ValueError):
            noisy_reversion_log_likelihood(TIMES, y, 0.1, 0.4, 0.0, 1.2)
        with self.assertRaises(ValueError):
            noisy_reversion_log_likelihood(TIMES, y, 0.1, 0.4, 3.5, 0.0)
        with self.assertRaises(ValueError):
            noisy_reversion_log_likelihood(TIMES, y, 0.1, math.nan, 3.5, 1.2)
        with self.assertRaises(ValueError):
            fit_bias_reversion_unknown_noise(TIMES, y, confidence=0.0)
        with self.assertRaises(ValueError):
            fit_bias_reversion_unknown_noise(TIMES[:4], y[:4])
        with self.assertRaises(ValueError):
            noisy_reversion_study(TIMES, NOISE, 0.4, 3.5, 1.2, 1, 0)


class NoisyFitTests(unittest.TestCase):
    """The maximum-likelihood fit with the noise variance unknown."""

    times = regular(60, 0.5)
    y = simulate_bias_readings(times, NOISE, 0.4, 3.0, 1.0, 500)[0]

    def test_fit_equals_dense_four_parameter_maximum(self) -> None:
        """The fitted value is the dense likelihood at the fit and a maximum."""
        times = regular(30, 0.5)
        y = simulate_bias_readings(times, NOISE, 0.4, 3.0, 1.0, 500)[0]
        fit = fit_bias_reversion_unknown_noise(times, y)
        self.assertFalse(fit.boundary)
        self.assertTrue(fit.converged)
        dense = dense_loglik(
            times,
            y,
            fit.noise_variance,
            fit.level,
            fit.reversion_time,
            fit.stationary_sd,
        )
        self.assertTrue(close(fit.log_likelihood, dense, 1e-11))

        def negative(x: Sequence[float]) -> float:
            """Return the negative dense log-likelihood in the log parameters.

            Args:
                x: ``(mu, log tau, log sigma, log R)``.

            Returns:
                ``-l``.

            References:
                [EQ-MEAS-FUS-122]. The dense density is the reference.

            """
            return -dense_loglik(
                times,
                y,
                math.exp(x[3]),
                x[0],
                math.exp(x[1]),
                math.exp(x[2]),
            )

        start = (
            fit.level + 0.2,
            math.log(fit.reversion_time) + 0.3,
            math.log(fit.stationary_sd) - 0.2,
            math.log(fit.noise_variance) + 0.4,
        )
        run = minimize_nelder_mead(
            negative, start, initial_step=0.1, tolerance=1e-14, max_evaluations=2500
        )
        again = minimize_nelder_mead(
            negative, run.x, initial_step=0.02, tolerance=1e-15, max_evaluations=1500
        )
        self.assertLessEqual(-again.value, fit.log_likelihood + 1e-8)
        self.assertGreaterEqual(-again.value, fit.log_likelihood - 1e-5)

    def test_unknown_noise_nests_the_known_noise_fit(self) -> None:
        """Freeing ``R`` cannot lower the maximum of the known-noise fit."""
        fit = fit_bias_reversion_unknown_noise(self.times, self.y)
        known = fit_bias_reversion(self.times, self.y, NOISE)
        self.assertGreaterEqual(fit.log_likelihood, known.log_likelihood - 1e-9)
        at_hat = fit_bias_reversion(self.times, self.y, fit.noise_variance)
        self.assertLessEqual(at_hat.log_likelihood, fit.log_likelihood + 1e-6)
        self.assertLessEqual(abs(at_hat.log_likelihood - fit.log_likelihood), 1e-5)
        self.assertTrue(close(at_hat.reversion_time, fit.reversion_time, 1e-3))

    def test_level_standard_error_is_the_gls_standard_error(self) -> None:
        """``level_sd`` is the GLS standard error at the estimated parameters."""
        fit = fit_bias_reversion_unknown_noise(self.times, self.y)
        level, variance = dense_gls(
            self.times,
            self.y,
            fit.noise_variance,
            fit.reversion_time,
            fit.stationary_sd,
        )
        self.assertTrue(close(fit.level, level, 1e-9, 1e-12))
        self.assertTrue(close(fit.level_sd, math.sqrt(variance), 1e-9))
        z = NormalDist().inv_cdf(0.975)
        self.assertTrue(
            close(fit.level_interval[1] - fit.level, z * fit.level_sd, 1e-9)
        )
        self.assertTrue(
            close(fit.total_variance, fit.stationary_sd**2 + fit.noise_variance)
        )

    def test_covariance_is_the_schur_complement_of_the_dense_hessian(self) -> None:
        """The covariance of the log parameters is a block of the full inverse."""
        fit = fit_bias_reversion_unknown_noise(self.times, self.y)
        theta = (
            fit.level,
            math.log(fit.reversion_time),
            math.log(fit.stationary_sd),
            math.log(fit.noise_variance),
        )

        def value(x: Sequence[float]) -> float:
            """Return the dense log-likelihood in ``(mu, log tau, log sigma, log R)``.

            Args:
                x: The parameters.

            Returns:
                The log density.

            References:
                [EQ-MEAS-FUS-122]. The dense density is the reference.

            """
            return dense_loglik(
                self.times,
                self.y,
                math.exp(x[3]),
                x[0],
                math.exp(x[1]),
                math.exp(x[2]),
            )

        h = 2e-3
        hess = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):

                def shifted(a: float, b: float, i: int = i, j: int = j) -> float:
                    """Return ``value`` at the point moved by ``a`` and ``b``.

                    Args:
                        a: Shift of coordinate ``i``.
                        b: Shift of coordinate ``j``.
                        i: Index of the first coordinate.
                        j: Index of the second coordinate.

                    Returns:
                        The log density.

                    References:
                        [EQ-MEAS-FUS-122]. No equation is evaluated.

                    """
                    x = list(theta)
                    x[i] += a
                    x[j] += b
                    return value(x)

                hess[i][j] = (
                    shifted(h, h) - shifted(h, -h) - shifted(-h, h) + shifted(-h, -h)
                ) / (4.0 * h * h)
        info = tuple(tuple(-hess[i][j] for j in range(4)) for i in range(4))
        full = inverse_spd(info)
        self.assertTrue(fit.identified)
        for i in range(3):
            for j in range(3):
                self.assertLessEqual(
                    abs(fit.covariance[i][j] - full[i + 1][j + 1]),
                    2e-3 * math.sqrt(full[i + 1][i + 1] * full[j + 1][j + 1]),
                )

    def test_boundary_estimate_is_reported_as_such(self) -> None:
        """Readings of a bias with a negligible noise give ``R = 0`` flagged."""
        times = regular(60, 0.5)
        y, _ = simulate_bias_readings(times, 1e-12, 0.0, 3.0, 1.0, 1)
        fit = fit_bias_reversion_unknown_noise(times, y)
        self.assertTrue(fit.boundary)
        self.assertEqual(fit.noise_variance, 0.0)
        self.assertFalse(fit.identified)
        self.assertTrue(all(math.isnan(v) for v in fit.noise_variance_interval))
        dense = dense_loglik(
            times, y, 0.0, fit.level, fit.reversion_time, fit.stationary_sd
        )
        self.assertTrue(close(fit.log_likelihood, dense, 1e-11))
        tiny = fit_bias_reversion(times, y, 1e-9)
        self.assertLessEqual(tiny.log_likelihood, fit.log_likelihood + 1e-6)
        self.assertEqual(len(fit.covariance), 2)

    def test_well_spread_readings_are_not_identified(self) -> None:
        """Seeded readings far apart against ``tau`` fix only ``sigma^2 + R``.

        The two boundary records (seeds 1 and 2) and two interior records with
        a nearly singular information (condition number above 1e3, seeds 20
        and 30) are checked. Other records of the same design, 7 of 40 at
        ``tau = 0.1``, are interior with a condition number below 1e3 and
        report ``identified``: the rule is a threshold, not a guarantee.
        """
        times = regular(40, 1.0)
        for tau, seed in ((0.1, 20), (0.3, 30)):
            y, _ = simulate_bias_readings(times, NOISE, 0.0, tau, 1.0, seed)
            fit = fit_bias_reversion_unknown_noise(times, y)
            self.assertFalse(fit.boundary)
            self.assertFalse(fit.identified)
            self.assertGreater(fit.information_condition, 1e3)
            self.assertTrue(math.isnan(fit.reversion_time_interval[0]))
        for seed in (1, 2):
            y, _ = simulate_bias_readings(times, NOISE, 0.0, 0.1, 1.0, seed)
            fit = fit_bias_reversion_unknown_noise(times, y)
            self.assertFalse(fit.identified)
            self.assertTrue(fit.boundary)
            centre = math.fsum(y) / len(y)
            spread = math.fsum((v - centre) ** 2 for v in y) / len(y)
            self.assertLess(abs(fit.total_variance / spread - 1.0), 0.05)
            self.assertLess(fit.reversion_time, 1.0)

    def test_study_coverage_and_bias(self) -> None:
        """Seeded coverage within 3 MCSE and the measured sign of the ``log R`` error.

        The level coverage is not asserted: the interval ignores the estimation
        of the covariance parameters and is known to undercover (0.81 here, 0.85
        over 80 records), and 16 records cannot place it. The mean of
        ``log(R_hat / R)`` is negative here as in the 80-record run (-0.26, 3.3
        standard errors); the test asserts the sign only.
        """
        reps = 16
        study = noisy_reversion_study(self.times, NOISE, 0.4, 3.0, 1.0, reps, 500)
        self.assertEqual(study.repetitions, reps)
        self.assertEqual(study.interior + study.boundary, reps)
        self.assertGreaterEqual(study.identified, 11)
        mcse = math.sqrt(0.95 * 0.05 / study.identified)
        for coverage in (
            study.reversion_time_coverage,
            study.stationary_sd_coverage,
            study.noise_variance_coverage,
        ):
            self.assertLessEqual(abs(coverage - 0.95), 3.0 * mcse)
        self.assertLess(study.log_noise_error, 0.0)


if __name__ == "__main__":
    unittest.main()
