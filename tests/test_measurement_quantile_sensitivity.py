"""Tests for the sensitivity of posterior quantiles to power scaling.

There is no roadmap fixture for this package. The oracles are closed forms
(a conjugate normal model, an exponential tilt, a gamma posterior with a
conjugate prior) recomputed here, central differences of closed-form
quantiles, and seeded simulation. The standard errors are checked against
the exact derivative within four standard errors, and their calibration is
measured by repeated simulation.

References:
    [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151], [EQ-MEAS-FUS-019],
    [REF-PROBSTAT-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable

from probstat.distributions import Gamma, Normal
from probstat.measurement import (
    perturbed_quantile,
    power_scaled_normal_posterior,
    power_scaling_quantile_sensitivity,
    quantile_bandwidth,
    quantile_sensitivity,
    weighted_quantile,
)

M0 = 0.0
T0 = 2.0
S = 1.5
NOBS = 6
YBAR = 1.2
LEVELS = (0.1, 0.5, 0.9)
DRAWS = 15000


def z_of(p: float) -> float:
    """Return the standard normal quantile.

    Args:
        p: Level in ``(0, 1)``.

    Returns:
        ``Phi^-1(p)``.

    References:
        [REF-PROBSTAT-VALIDATION]. The normal quantile is evaluated.

    """
    return Normal(0.0, 1.0).quantile(p)


def normal_law(
    *, a: float = 1.0, c: float = 1.0, ybar: float = YBAR
) -> tuple[float, float]:
    """Return the mean and sd of the posterior of ``p^a L^c`` (closed form).

    Args:
        a: Power of the prior.
        c: Power of the likelihood.
        ybar: Mean of the readings.

    Returns:
        The posterior mean and standard deviation.

    References:
        [EQ-MEAS-FUS-019]. The conjugate update is evaluated.

    """
    prec = a / T0**2 + c * NOBS / S**2
    mean = (a * M0 / T0**2 + c * NOBS * ybar / S**2) / prec
    return mean, prec**-0.5


def central(f: Callable[[float], float], h: float = 1e-5) -> float:
    """Return the central difference of ``f`` at 1.

    Args:
        f: Function of the power.
        h: Step.

    Returns:
        ``(f(1 + h) - f(1 - h)) / (2 h)``.

    References:
        [REF-PROBSTAT-VALIDATION]. A central difference is evaluated.

    """
    return (f(1.0 + h) - f(1.0 - h)) / (2.0 * h)


def normal_draws(
    seed: int, count: int, mean: float, sd: float
) -> tuple[list[float], list[float], list[float]]:
    """Return normal draws with the log prior and the log likelihood.

    Args:
        seed: Seed.
        count: Number of draws.
        mean: Mean of the draws.
        sd: Standard deviation of the draws.

    Returns:
        Draws, ``log p`` and ``log L`` (up to constants).

    References:
        [EQ-MEAS-FUS-019]. No mathematical equation is evaluated beyond the
        two log densities.

    """
    rng = random.Random(seed)
    x = [rng.gauss(mean, sd) for _ in range(count)]
    lp = [-((v - M0) ** 2) / (2.0 * T0**2) for v in x]
    ll = [-NOBS * (v - YBAR) ** 2 / (2.0 * S**2) for v in x]
    return x, lp, ll


class NormalModelTests(unittest.TestCase):
    """Conjugate normal model with power scaling."""

    def test_prior_power_quantile_matches_closed_form(self) -> None:
        """The prior-power derivative of each quantile is within 4 se."""
        mean, sd = normal_law()
        x, lp, ll = normal_draws(11, DRAWS, mean, sd)
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p).prior
            closed = power_scaled_normal_posterior(
                prior_mean=M0,
                prior_sd=T0,
                noise_sd=S,
                observations=NOBS,
                data_mean=YBAR,
            )
            exact = closed.dmean + closed.dsd * z_of(p)
            diff = central(
                lambda a, p=p: normal_law(a=a)[0] + normal_law(a=a)[1] * z_of(p)
            )
            self.assertAlmostEqual(exact, diff, delta=1e-7 * abs(exact))
            self.assertGreater(res.dquantile_se, 0.0)
            self.assertLess(res.dquantile_se, 0.02)
            self.assertLessEqual(abs(res.dquantile - exact), 4.0 * res.dquantile_se)

    def test_likelihood_power_quantile_matches_central_difference(self) -> None:
        """The likelihood-power derivative of each quantile is within 4 se."""
        mean, sd = normal_law()
        x, lp, ll = normal_draws(12, DRAWS, mean, sd)
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p).likelihood
            diff = central(
                lambda c, p=p: normal_law(c=c)[0] + normal_law(c=c)[1] * z_of(p)
            )
            self.assertGreater(res.dquantile_se, 0.0)
            self.assertLess(res.dquantile_se, 0.03)
            self.assertLessEqual(abs(res.dquantile - diff), 4.0 * res.dquantile_se)

    def test_estimated_quantile_and_density(self) -> None:
        """The quantile and density are close to the normal ones."""
        mean, sd = normal_law()
        x, lp, ll = normal_draws(13, DRAWS, mean, sd)
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p).prior
            q = mean + sd * z_of(p)
            self.assertAlmostEqual(
                res.quantile, q, delta=4.0 * sd / math.sqrt(DRAWS) * 2
            )
            dens = math.exp(-0.5 * z_of(p) ** 2) / (sd * math.sqrt(2.0 * math.pi))
            self.assertAlmostEqual(res.density, dens, delta=0.05 * dens)
            self.assertAlmostEqual(res.dcdf, -res.dquantile * res.density, delta=1e-12)
            self.assertAlmostEqual(res.ess, DRAWS, delta=1e-6)

    def test_symmetric_case_median_does_not_move(self) -> None:
        """With the data mean at the prior mean the median derivative is 0."""
        mean, sd = normal_law(ybar=M0)
        self.assertEqual(mean, 0.0)
        rng = random.Random(14)
        x = [rng.gauss(mean, sd) for _ in range(DRAWS)]
        lp = [-((v - M0) ** 2) / (2.0 * T0**2) for v in x]
        ll = [-NOBS * (v - M0) ** 2 / (2.0 * S**2) for v in x]
        res = power_scaling_quantile_sensitivity(x, lp, ll, 0.5)
        for one in (res.prior, res.likelihood):
            self.assertLessEqual(abs(one.dquantile), 4.0 * one.dquantile_se)
            self.assertLess(one.dquantile_se, 0.01)
        # The tails move in opposite directions, by the same amount.
        lo = power_scaling_quantile_sensitivity(x, lp, ll, 0.1).prior
        hi = power_scaling_quantile_sensitivity(x, lp, ll, 0.9).prior
        exact = central(lambda a: normal_law(a=a, ybar=M0)[1]) * z_of(0.9)
        self.assertGreater(abs(exact), 0.02)
        self.assertLessEqual(abs(hi.dquantile - exact), 4.0 * hi.dquantile_se)
        self.assertLessEqual(abs(lo.dquantile + exact), 4.0 * lo.dquantile_se)

    def test_exponential_tilt_shifts_every_quantile_by_the_variance(self) -> None:
        """For ``u = theta`` the derivative of every quantile is ``sd^2``."""
        mean, sd = normal_law()
        rng = random.Random(15)
        x = [rng.gauss(mean, sd) for _ in range(DRAWS)]
        for p in LEVELS:
            res = quantile_sensitivity(x, x, p)
            self.assertLessEqual(abs(res.dquantile - sd * sd), 4.0 * res.dquantile_se)
            self.assertLess(res.dquantile_se, 0.02)

    def test_importance_weights_give_the_derivative_at_another_power(self) -> None:
        """Weighted draws of ``a = 1.5`` give the closed form at that power."""
        mean, sd = normal_law()
        x, lp, ll = normal_draws(16, DRAWS, mean, sd)
        a0 = 1.5
        w = [math.exp((a0 - 1.0) * v) for v in lp]
        closed = power_scaled_normal_posterior(
            prior_mean=M0,
            prior_sd=T0,
            noise_sd=S,
            observations=NOBS,
            data_mean=YBAR,
            power=a0,
        )
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p, w).prior
            exact = closed.dmean + closed.dsd * z_of(p)
            self.assertLessEqual(abs(res.dquantile - exact), 4.0 * res.dquantile_se)
            self.assertLess(res.ess, DRAWS)
            self.assertAlmostEqual(
                res.quantile, closed.mean + closed.sd * z_of(p), delta=0.03
            )
        scaled = power_scaling_quantile_sensitivity(
            x, lp, ll, 0.9, [7.0 * v for v in w]
        ).prior
        base = power_scaling_quantile_sensitivity(x, lp, ll, 0.9, w).prior
        self.assertAlmostEqual(scaled.dquantile, base.dquantile, delta=1e-12)
        self.assertAlmostEqual(scaled.dquantile_se, base.dquantile_se, delta=1e-12)


class GammaPosteriorTests(unittest.TestCase):
    """A skewed posterior: gamma with a conjugate gamma prior."""

    ALPHA = 5.5
    BETA = 2.0
    ALPHA0 = 2.0
    BETA0 = 0.8

    def draws(self, seed: int) -> tuple[list[float], list[float], list[float]]:
        """Return gamma draws with the log prior and the log likelihood.

        Args:
            seed: Seed.

        Returns:
            Draws, ``log p`` and ``log L`` (up to constants).

        References:
            [EQ-MEAS-FUS-150]. The two log densities are evaluated.

        """
        rng = random.Random(seed)
        x = [rng.gammavariate(self.ALPHA, 1.0 / self.BETA) for _ in range(DRAWS)]
        lp = [(self.ALPHA0 - 1.0) * math.log(v) - self.BETA0 * v for v in x]
        ll = [
            (self.ALPHA - self.ALPHA0) * math.log(v) - (self.BETA - self.BETA0) * v
            for v in x
        ]
        return x, lp, ll

    def law(self, *, a: float = 1.0, c: float = 1.0) -> Gamma:
        """Return the exact posterior of ``p^a L^c``.

        Args:
            a: Power of the prior.
            c: Power of the likelihood.

        Returns:
            The gamma law with shape ``alpha + (a - 1)(alpha0 - 1) + (c - 1)
            (alpha - alpha0)`` and the matching rate.

        References:
            [EQ-MEAS-FUS-150]. The conjugate update is evaluated.

        """
        return Gamma(
            self.ALPHA
            + (a - 1.0) * (self.ALPHA0 - 1.0)
            + (c - 1.0) * (self.ALPHA - self.ALPHA0),
            self.BETA + (a - 1.0) * self.BETA0 + (c - 1.0) * (self.BETA - self.BETA0),
        )

    def test_quantile_derivatives_match_exact_central_differences(self) -> None:
        """Both power derivatives are within 4 se of exact quantile differences."""
        x, lp, ll = self.draws(21)
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p)
            d_prior = central(lambda a, p=p: self.law(a=a).quantile(p))
            d_like = central(lambda c, p=p: self.law(c=c).quantile(p))
            self.assertGreater(abs(d_prior), 0.01)
            self.assertLessEqual(
                abs(res.prior.dquantile - d_prior), 4.0 * res.prior.dquantile_se
            )
            self.assertLessEqual(
                abs(res.likelihood.dquantile - d_like),
                4.0 * res.likelihood.dquantile_se,
            )
            self.assertLess(res.prior.dquantile_se, 0.05)

    def test_finite_reweighting_equals_the_exact_quantile(self) -> None:
        """Reweighting to ``a = 1.5`` and ``c = 0.7`` gives the exact quantile."""
        x, lp, ll = self.draws(22)
        a, c = 1.5, 0.7
        factor = [
            math.exp((a - 1.0) * u + (c - 1.0) * v) for u, v in zip(lp, ll, strict=True)
        ]
        law = self.law(a=a, c=c)
        total = math.fsum(factor)
        ess = total * total / math.fsum(f * f for f in factor)
        for p in LEVELS:
            q = perturbed_quantile(x, factor, p)
            exact = law.quantile(p)
            mcse = math.sqrt(p * (1.0 - p) / ess) / law.pdf(exact)
            self.assertLessEqual(abs(q - exact), 4.0 * mcse)

    def test_derivative_predicts_a_small_finite_change(self) -> None:
        """The derivative times the step matches the exact change at a = 1.05."""
        x, lp, ll = self.draws(23)
        res = quantile_sensitivity(x, lp, 0.9)
        step = 0.05
        change = self.law(a=1.0 + step).quantile(0.9) - self.law().quantile(0.9)
        self.assertAlmostEqual(res.dquantile * step, change, delta=0.1 * abs(change))


class CalibrationTests(unittest.TestCase):
    """Calibration of the delta-method standard error, by simulation."""

    def test_standard_error_calibration_normal_prior_power(self) -> None:
        """Coverage of the 1.96 se interval and se against the spread."""
        mean, sd = normal_law()
        closed = power_scaled_normal_posterior(
            prior_mean=M0, prior_sd=T0, noise_sd=S, observations=NOBS, data_mean=YBAR
        )
        exact = closed.dmean + closed.dsd * z_of(0.9)
        reps = 200
        est: list[float] = []
        err: list[float] = []
        for k in range(reps):
            rng = random.Random(1000 + k)
            x = [rng.gauss(mean, sd) for _ in range(1500)]
            lp = [-((v - M0) ** 2) / (2.0 * T0**2) for v in x]
            res = quantile_sensitivity(x, lp, 0.9)
            est.append(res.dquantile)
            err.append(res.dquantile_se)
        covered = sum(abs(e - exact) <= 1.96 * s for e, s in zip(est, err, strict=True))
        centre = math.fsum(est) / reps
        spread = math.sqrt(math.fsum((e - centre) ** 2 for e in est) / (reps - 1))
        ratio = (math.fsum(err) / reps) / spread
        self.assertGreaterEqual(covered / reps, 0.90)
        self.assertLessEqual(covered / reps, 0.98)
        self.assertGreater(ratio, 0.94)
        self.assertLess(ratio, 1.04)


class InputTests(unittest.TestCase):
    """Refusals and small helpers."""

    def setUp(self) -> None:
        """Draw a small normal sample and its log prior."""
        rng = random.Random(31)
        self.x = [rng.gauss(0.0, 1.0) for _ in range(200)]
        self.u = [-0.5 * v * v for v in self.x]

    def test_refuses_levels_outside_the_open_interval(self) -> None:
        """A level of 0, 1, outside, NaN or infinite is refused."""
        for p in (0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                quantile_sensitivity(self.x, self.u, p)
            with self.assertRaises(ValueError):
                weighted_quantile(self.x, p)
            with self.assertRaises(ValueError):
                perturbed_quantile(self.x, [1.0] * 200, p)

    def test_refuses_weights_that_are_not_positive(self) -> None:
        """Negative, NaN, zero-sum and wrong-length weights are refused."""
        for w in (
            [-1.0] + [1.0] * 199,
            [float("nan")] + [1.0] * 199,
            [float("inf")] + [1.0] * 199,
            [0.0] * 200,
            [1.0] * 199,
        ):
            with self.assertRaises(ValueError):
                quantile_sensitivity(self.x, self.u, 0.5, w)
            with self.assertRaises(ValueError):
                weighted_quantile(self.x, 0.5, w)

    def test_refuses_bad_draws_directions_and_bandwidths(self) -> None:
        """Non-finite or too few draws, directions and bandwidths are refused."""
        bad = list(self.x)
        bad[3] = float("nan")
        with self.assertRaises(ValueError):
            quantile_sensitivity(bad, self.u, 0.5)
        with self.assertRaises(ValueError):
            quantile_sensitivity(self.x[:10], self.u[:10], 0.5)
        with self.assertRaises(ValueError):
            quantile_sensitivity(self.x, self.u[:-1], 0.5)
        with self.assertRaises(ValueError):
            quantile_sensitivity(self.x, [float("inf")] + self.u[1:], 0.5)
        for h in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                quantile_sensitivity(self.x, self.u, 0.5, bandwidth=h)
        with self.assertRaises(ValueError):
            quantile_sensitivity([1.0] * 50, [0.0] * 50, 0.5)
        with self.assertRaises(ValueError):
            perturbed_quantile(self.x, [-1.0] + [1.0] * 199, 0.5)
        with self.assertRaises(ValueError):
            perturbed_quantile(self.x, [1.0] * 199, 0.5)

    def test_unusable_density_estimate_is_refused(self) -> None:
        """A subnormal bandwidth makes the kernel overflow and is refused."""
        with self.assertRaises(ValueError):
            quantile_sensitivity(self.x, self.u, 0.5, bandwidth=1e-320)

    def test_weighted_quantile_is_the_inverse_of_the_weighted_cdf(self) -> None:
        """Exact weighted quantiles of small known cases."""
        pts = [float(i) for i in range(1, 101)]
        self.assertEqual(weighted_quantile(pts, 0.505), 51.0)
        self.assertEqual(weighted_quantile(pts, 0.995), 100.0)
        heavy = [1.0] * 19 + [81.0]
        self.assertEqual(weighted_quantile(pts[:20], 0.5, heavy), 20.0)
        self.assertEqual(weighted_quantile(pts[:20], 0.025, heavy), 3.0)
        self.assertEqual(weighted_quantile(list(reversed(pts)), 0.505), 51.0)

    def test_bandwidth_rule_and_override(self) -> None:
        """The default bandwidth is the Silverman rule and can be overridden."""
        pts = [float(i) for i in range(1, 201)]
        mean = math.fsum(pts) / 200
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in pts) / 200)
        iqr = weighted_quantile(pts, 0.75) - weighted_quantile(pts, 0.25)
        expected = 0.9 * min(sd, iqr / 1.34) * 200 ** (-0.2)
        self.assertAlmostEqual(
            quantile_bandwidth(pts), expected, delta=1e-12 * expected
        )
        res = quantile_sensitivity(pts, pts, 0.5)
        self.assertAlmostEqual(res.bandwidth, expected, delta=1e-12 * expected)
        res2 = quantile_sensitivity(pts, pts, 0.5, bandwidth=2.0 * expected)
        self.assertEqual(res2.bandwidth, 2.0 * expected)
        self.assertNotAlmostEqual(res2.density, res.density, delta=1e-12)

    def test_a_direction_that_does_not_depend_on_the_draw_gives_zero(self) -> None:
        """A constant direction does not move any quantile."""
        res = quantile_sensitivity(self.x, [3.0] * 200, 0.3)
        self.assertAlmostEqual(res.dquantile, 0.0, delta=1e-12)
        self.assertAlmostEqual(res.dquantile_se, 0.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
