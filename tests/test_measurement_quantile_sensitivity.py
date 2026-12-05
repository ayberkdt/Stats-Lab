"""Tests for the sensitivity of posterior quantiles to power scaling.

There is no roadmap fixture for this package. The oracles are closed forms
(a conjugate normal model, an exponential tilt, a gamma posterior with a
conjugate prior) recomputed here, central differences of closed-form
quantiles, and seeded simulation. The standard errors are checked against
the exact derivative within four standard errors, and their calibration is
measured by repeated simulation.

References:
    [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151], [EQ-MEAS-FUS-019],
    [REF-UNCERTIS-VALIDATION].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from uncertis.measurement import (
    perturbed_quantile,
    power_scaled_normal_posterior,
    power_scaling_quantile_sensitivity,
    quantile_bandwidth,
    quantile_sensitivity,
    weighted_quantile,
)
from uncertis.stats.distributions import Gamma, Normal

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
        [REF-UNCERTIS-VALIDATION]. The normal quantile is evaluated.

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
        [REF-UNCERTIS-VALIDATION]. A central difference is evaluated.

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

    def test_unequal_weights_with_effective_size_below_n(self) -> None:
        """Draws from a wider normal, reweighted, give both derivatives.

        The effective sample size is about 0.72 n; the derivative of each
        quantile is within 4 standard errors of the closed form, and the
        density and the standard error use the effective size.
        """
        mean, sd = normal_law()
        wide = 1.8
        rng = random.Random(17)
        x = [rng.gauss(mean, wide * sd) for _ in range(DRAWS)]
        w = [
            math.exp(
                -0.5 * ((v - mean) / sd) ** 2 + 0.5 * ((v - mean) / (wide * sd)) ** 2
            )
            for v in x
        ]
        lp = [-((v - M0) ** 2) / (2.0 * T0**2) for v in x]
        ll = [-NOBS * (v - YBAR) ** 2 / (2.0 * S**2) for v in x]
        closed = power_scaled_normal_posterior(
            prior_mean=M0, prior_sd=T0, noise_sd=S, observations=NOBS, data_mean=YBAR
        )
        for p in LEVELS:
            res = power_scaling_quantile_sensitivity(x, lp, ll, p, w)
            self.assertGreater(res.prior.ess / DRAWS, 0.65)
            self.assertLess(res.prior.ess / DRAWS, 0.80)
            exact_a = closed.dmean + closed.dsd * z_of(p)
            exact_c = central(
                lambda c, p=p: normal_law(c=c)[0] + normal_law(c=c)[1] * z_of(p)
            )
            self.assertLessEqual(
                abs(res.prior.dquantile - exact_a), 4.0 * res.prior.dquantile_se
            )
            self.assertLessEqual(
                abs(res.likelihood.dquantile - exact_c),
                4.0 * res.likelihood.dquantile_se,
            )
            self.assertAlmostEqual(res.prior.quantile, mean + sd * z_of(p), delta=0.03)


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
        """The derivative times the step matches the exact change at a = 1.05.

        The exact change is compared with the first-order prediction plus the
        second-order term from the second difference of exact quantiles; the
        remaining difference is the sampling error ``se * step``.
        """
        x, lp, _ = self.draws(23)
        res = quantile_sensitivity(x, lp, 0.9)
        step = 0.05
        base = self.law().quantile(0.9)
        change = self.law(a=1.0 + step).quantile(0.9) - base
        eps = 1e-3
        second = (
            self.law(a=1.0 + eps).quantile(0.9)
            - 2.0 * base
            + self.law(a=1.0 - eps).quantile(0.9)
        ) / eps**2
        predicted = res.dquantile * step + 0.5 * second * step**2
        self.assertLessEqual(abs(predicted - change), 4.0 * res.dquantile_se * step)
        self.assertGreater(abs(0.5 * second * step**2), 0.0)


def calibrate(
    reps: int,
    seed0: int,
    exact: float,
    sample: Callable[
        [random.Random], tuple[list[float], list[float], list[float] | None]
    ],
) -> tuple[float, float, float, float]:
    """Return coverage, ratio of mean se to spread, and their Monte Carlo se.

    Args:
        reps: Number of replications.
        seed0: First seed (replication ``k`` uses ``seed0 + k``).
        exact: Exact derivative of the 0.9 quantile.
        sample: Maps a generator to draws, the direction and the weights.

    Returns:
        ``(coverage, ratio, coverage_mcse, ratio_mcse)`` with the standard
        errors ``sqrt(c (1 - c) / reps)`` and ``ratio / sqrt(2 (reps - 1))``
        (the relative error of a standard deviation of normal estimates).

    References:
        [EQ-MEAS-FUS-151]. The coverage and the ratio are evaluated.

    """
    est: list[float] = []
    err: list[float] = []
    for k in range(reps):
        x, u, w = sample(random.Random(seed0 + k))
        res = quantile_sensitivity(x, u, 0.9, w)
        est.append(res.dquantile)
        err.append(res.dquantile_se)
    cover = sum(abs(e - exact) <= 1.96 * s for e, s in zip(est, err, strict=True))
    centre = math.fsum(est) / reps
    spread = math.sqrt(math.fsum((e - centre) ** 2 for e in est) / (reps - 1))
    ratio = (math.fsum(err) / reps) / spread
    coverage = cover / reps
    return (
        coverage,
        ratio,
        math.sqrt(coverage * (1.0 - coverage) / reps),
        ratio / math.sqrt(2.0 * (reps - 1)),
    )


class CalibrationTests(unittest.TestCase):
    """Calibration of the delta-method standard error, by simulation.

    The ratio of the mean standard error to the spread of the estimates should
    be 1, and it is asserted within four Monte Carlo standard errors of 1. The
    coverage window is different: it is centred on a reference run of this
    module itself (2000 replications, plain draws of 1000: coverage 0.933;
    weighted draws of 800: 0.9315, Monte Carlo standard error 0.006) and so
    guards against regressions, it does not show a nominal level. The
    interval under-covers (about 0.93 against 0.95, see the module docstring);
    the ratio window contains 1 and the coverage window contains 0.95 only
    because four Monte Carlo standard errors of 300 to 500 replications are
    wide. A standard error 15% too small or 15% too large fails the ratio
    window (measured by editing the module); one that lacks the term of the
    sample quantile (about 5% low) or the density term is not guaranteed to
    fail here: ``ReferenceTests`` pins the terms.
    """

    def exact(self) -> float:
        """Return the exact prior-power derivative of the 0.9 quantile.

        Returns:
            ``dmean + dsd z_0.9`` of the closed-form normal posterior.

        References:
            [EQ-MEAS-FUS-019]. The closed form is evaluated.

        """
        closed = power_scaled_normal_posterior(
            prior_mean=M0, prior_sd=T0, noise_sd=S, observations=NOBS, data_mean=YBAR
        )
        return closed.dmean + closed.dsd * z_of(0.9)

    def test_standard_error_calibration_plain_draws(self) -> None:
        """Coverage of the 1.96 se interval and se against the spread."""
        mean, sd = normal_law()

        def sample(
            rng: random.Random,
        ) -> tuple[list[float], list[float], list[float] | None]:
            x = [rng.gauss(mean, sd) for _ in range(1000)]
            return x, [-((v - M0) ** 2) / (2.0 * T0**2) for v in x], None

        reps = 500
        cov, ratio, cov_se, ratio_se = calibrate(reps, 1000, self.exact(), sample)
        self.assertLessEqual(abs(cov - 0.933), 4.0 * cov_se)
        self.assertLessEqual(abs(ratio - 1.0), 4.0 * ratio_se)

    def test_standard_error_calibration_weighted_draws(self) -> None:
        """The same with importance weights of effective size about 0.72 n."""
        mean, sd = normal_law()
        wide = 1.8

        def sample(
            rng: random.Random,
        ) -> tuple[list[float], list[float], list[float] | None]:
            x = [rng.gauss(mean, wide * sd) for _ in range(800)]
            w = [
                math.exp(
                    -0.5 * ((v - mean) / sd) ** 2
                    + 0.5 * ((v - mean) / (wide * sd)) ** 2
                )
                for v in x
            ]
            return x, [-((v - M0) ** 2) / (2.0 * T0**2) for v in x], w

        reps = 300
        cov, ratio, cov_se, ratio_se = calibrate(reps, 5000, self.exact(), sample)
        self.assertLessEqual(abs(cov - 0.932), 4.0 * cov_se)
        self.assertLessEqual(abs(ratio - 1.0), 4.0 * ratio_se)


def reference_sensitivity(
    x: Sequence[float], u: Sequence[float], r: Sequence[float], p: float, h: float
) -> tuple[float, float, float]:
    """Return the quantile derivative and its error by an independent route.

    The quantile, the density and the covariance come from explicit loops. The
    derivative of ``-C(q) / f(q)`` with respect to ``q`` needs ``C'`` and
    ``f'``; here they are central differences (step ``1e-4 h``) of the
    smoothed ``C_s(q) = sum w Phi((q - x_i) / h) (u_i - ubar)`` and of the
    kernel density, not the analytic expressions of the module. The influence
    of draw ``i`` is then assembled from its three parts.

    Args:
        x: Draws.
        u: Direction.
        r: Positive weights (any scale).
        p: Level.
        h: Bandwidth.

    Returns:
        ``(quantile, dquantile, dquantile_se)``.

    References:
        [EQ-MEAS-FUS-150], [EQ-MEAS-FUS-151]. The derivative and its
        standard error are evaluated.

    """
    n = len(x)
    tot = math.fsum(r)
    w = [v / tot for v in r]
    cum = 0.0
    q = x[0]
    for i in sorted(range(n), key=lambda j: x[j]):
        cum += w[i]
        if cum >= p * (1.0 - 1e-12):
            q = x[i]
            break
    ubar = math.fsum(wi * ui for wi, ui in zip(w, u, strict=True))

    def dens(at: float) -> float:
        return math.fsum(
            wi * math.exp(-0.5 * ((xi - at) / h) ** 2) / (h * math.sqrt(2 * math.pi))
            for wi, xi in zip(w, x, strict=True)
        )

    def smooth_c(at: float) -> float:
        return math.fsum(
            wi * 0.5 * (1.0 + math.erf((at - xi) / (h * math.sqrt(2.0)))) * (ui - ubar)
            for wi, xi, ui in zip(w, x, u, strict=True)
        )

    step = 1e-4 * h
    f = dens(q)
    d_f = (dens(q + step) - dens(q - step)) / (2.0 * step)
    d_c = (smooth_c(q + step) - smooth_c(q - step)) / (2.0 * step)
    ind = [1.0 if xi <= q else 0.0 for xi in x]
    big_f = math.fsum(wi * a for wi, a in zip(w, ind, strict=True))
    big_c = math.fsum(wi * a * (ui - ubar) for wi, a, ui in zip(w, ind, u, strict=True))
    d_t_dq = -d_c / f + big_c * d_f / f**2
    var = 0.0
    for wi, xi, ui, a in zip(w, x, u, ind, strict=True):
        k = math.exp(-0.5 * ((xi - q) / h) ** 2) / (h * math.sqrt(2 * math.pi))
        psi_c = (a - big_f) * (ui - ubar) - big_c
        psi_f = k - f
        psi_q = -(a - big_f) / f
        var += (wi * (-psi_c / f + big_c / f**2 * psi_f + d_t_dq * psi_q)) ** 2
    return q, -big_c / f, math.sqrt(var)


class ReferenceTests(unittest.TestCase):
    """The derivative and its error against an independent recomputation."""

    def test_weighted_sample_matches_the_independent_reference(self) -> None:
        """Unequal weights (ess about 0.7 n): value and error agree.

        The reference computes the derivative of ``-C / f`` in ``q`` by
        central differences of smoothed functions, so a dropped or mis-signed
        term of the standard error, or a standard error that divides by ``n``
        instead of using the squared weights, changes the comparison.
        """
        rng = random.Random(51)
        n = 80
        x = [rng.gauss(0.5, 1.2) for _ in range(n)]
        u = [-0.5 * v * v + 0.3 * rng.gauss(0.0, 1.0) for v in x]
        r = [math.exp(0.7 * math.sin(3.0 * v)) for v in x]
        tot = math.fsum(r)
        ess = tot * tot / math.fsum(v * v for v in r)
        self.assertGreater(ess / n, 0.65)
        self.assertLess(ess / n, 0.90)
        for p in (0.25, 0.5, 0.8):
            res = quantile_sensitivity(x, u, p, r)
            q, dq, se = reference_sensitivity(x, u, r, p, res.bandwidth)
            self.assertEqual(res.quantile, q)
            self.assertAlmostEqual(res.dquantile, dq, delta=1e-12 * max(1.0, abs(dq)))
            self.assertAlmostEqual(res.dquantile_se, se, delta=1e-6 * se)
            self.assertGreater(se, 0.0)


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

    def test_quantile_convention_at_exact_edges(self) -> None:
        """The level k / n returns the k-th ordered draw, whatever the order."""
        pts = [float(i) for i in range(1, 101)]
        for k in (1, 10, 30, 50, 70, 90, 99):
            self.assertEqual(weighted_quantile(pts, k / 100.0), float(k))
            self.assertEqual(weighted_quantile(pts[::-1], k / 100.0), float(k))
        big = [float(i) for i in range(1, DRAWS + 1)]
        for p in (0.1, 0.3, 0.5, 0.7, 0.9):
            self.assertEqual(weighted_quantile(big, p), float(round(p * DRAWS)))
        # Just above the edge the next draw is returned.
        self.assertEqual(weighted_quantile(pts, 0.1 + 1e-9), 11.0)
        # Integer weights: cumulative weights 1, 2, 4, 8 of a total of 8.
        w = [1.0, 1.0, 2.0, 4.0] + [0.0] * 16
        self.assertEqual(weighted_quantile(pts[:20], 0.125, w), 1.0)
        self.assertEqual(weighted_quantile(pts[:20], 0.25, w), 2.0)
        self.assertEqual(weighted_quantile(pts[:20], 0.5, w), 3.0)

    def test_quantile_edges_where_k_over_n_times_n_is_not_k(self) -> None:
        """Levels ``k / n`` with ``fl(fl(k / n) * n) != k`` still return draw k.

        The first four pairs have a product below ``k``, the last four above
        ``k`` (the latter fail a plain ``cum >= p * total`` comparison); with
        the allowance of 8 machine epsilons all return draw ``k``, and 32 ulps
        above the level the next draw is returned (an upper pin on the
        allowance).
        """
        below = ((15, 22), (13, 23), (31, 39), (1, 49))
        above_pairs = ((7, 25), (14, 25), (15, 29), (29, 35))
        for k, n in below:
            self.assertLess((k / n) * n, k)
        for k, n in above_pairs:
            self.assertGreater((k / n) * n, k)
        for k, n in below + above_pairs:
            level = k / n
            pts = [float(i) for i in range(1, n + 1)]
            self.assertEqual(weighted_quantile(pts, level), float(k))
            above = level
            for _ in range(32):
                above = math.nextafter(above, 1.0)
            self.assertEqual(weighted_quantile(pts, above), float(k + 1))

    def test_compensated_cumulative_sum_with_tiny_weights(self) -> None:
        """Weights 1 and then 1e-16 each: the tiny ones are not lost.

        A plain running sum stays at 1.0 (each 1e-16 is below half an ulp of
        1) and returns the last draw; the compensated sum reaches the level
        after about 9e4 draws, to within the allowance of 8 machine epsilons
        (about 18 draws of weight 1e-16).
        """
        n = 100001
        pts = [float(i) for i in range(1, n + 1)]
        w = [1.0] + [1e-16] * (n - 1)
        level = 1.0 - 1e-12
        tiny = Fraction(1e-16)
        total = 1 + (n - 1) * tiny
        target = Fraction(level) * total
        exact = 1 + math.ceil((target - 1) / tiny)
        got = int(weighted_quantile(pts, level, w))
        self.assertLessEqual(got, exact)
        self.assertGreaterEqual(got, exact - 20)
        self.assertLess(got, n)

    def test_distribution_function_derivative_is_exact_on_a_small_sample(self) -> None:
        """``dcdf`` equals the covariance of the inclusive indicator with u.

        Forty draws 1..40 with the direction ``u_i = (i * i) mod 7``: the
        median is the 20th draw, which is included in the indicator, and
        ``dquantile = -dcdf / density``.
        """
        x = [float(i) for i in range(1, 41)]
        u = [float((i * i) % 7) for i in range(1, 41)]
        res = quantile_sensitivity(x, u, 0.5)
        ubar = sum(u) / 40.0
        expected = sum(v - ubar for v in u[:20]) / 40.0
        self.assertEqual(res.quantile, 20.0)
        self.assertAlmostEqual(res.dcdf, expected, delta=1e-13)
        self.assertAlmostEqual(res.dquantile, -expected / res.density, delta=1e-13)
        self.assertGreater(abs(expected), 0.01)

    def test_weighted_bandwidth_uses_the_effective_sample_size(self) -> None:
        """The bandwidth is recomputed with ``n_eff = (sum r)^2 / sum r^2``."""
        rng = random.Random(41)
        pts = [rng.gauss(0.0, 2.0) for _ in range(200)]
        r = [1.0 + 3.0 * (i % 5) for i in range(200)]
        total = sum(r)
        mean = sum(a * x for a, x in zip(r, pts, strict=True)) / total
        sd = math.sqrt(
            sum(a * (x - mean) ** 2 for a, x in zip(r, pts, strict=True)) / total
        )

        def wquant(p: float) -> float:
            cum = 0.0
            for x, a in sorted(zip(pts, r, strict=True)):
                cum += a
                if cum >= p * total:
                    return x
            raise AssertionError("unreachable")

        iqr = wquant(0.75) - wquant(0.25)
        n_eff = total * total / sum(a * a for a in r)
        self.assertLess(n_eff / 200.0, 0.9)
        expected = 0.9 * min(sd, iqr / 1.34) * n_eff ** (-0.2)
        got = quantile_bandwidth(pts, r)
        self.assertAlmostEqual(got, expected, delta=1e-12 * expected)
        # Using n instead of n_eff would differ by (n_eff / n)^0.2 > 3%.
        self.assertGreater(abs(got / (expected * (n_eff / 200.0) ** 0.2) - 1.0), 0.03)
        res = quantile_sensitivity(pts, pts, 0.5, r)
        self.assertAlmostEqual(res.bandwidth, expected, delta=1e-12 * expected)
        self.assertAlmostEqual(res.ess, n_eff, delta=1e-9)

    def test_extreme_finite_inputs_raise_value_error_or_return_finite(self) -> None:
        """Tiny or huge bandwidths, huge draws and weights never overflow raw."""
        x = [float(i) for i in range(30)]
        u = [float(i % 7) for i in range(30)]
        cases: list[tuple[list[float], list[float], list[float] | None, float | None]]
        cases = [
            (x, u, None, 1e-200),
            (x, u, None, 1e-310),
            (x, u, None, 1e200),
            (x, u, None, 1e300),
            (x[:-1] + [1e300], u, None, None),
            (x[:-1] + [1e151], u, None, None),
            (x, [1e300] * 29 + [0.0], None, None),
            (x, u, [1e308] * 30, None),
            (x, u, [1e-320] * 30, None),
            (x, u, [1e308] + [1e-300] * 29, None),
        ]
        for pts, direction, weights, h in cases:
            try:
                res = quantile_sensitivity(pts, direction, 0.5, weights, bandwidth=h)
            except ValueError:
                continue
            for value in (res.density, res.dquantile, res.dquantile_se, res.ess):
                self.assertTrue(math.isfinite(value))
        for h in (1e200, 1e300, 1e-310):
            with self.assertRaises(ValueError):
                quantile_sensitivity(x, u, 0.5, bandwidth=h)
        with self.assertRaises(ValueError):
            quantile_sensitivity(x[:-1] + [1e300], u, 0.5)
        with self.assertRaises(ValueError):
            quantile_sensitivity(x, [1e300] * 30, 0.5)
        # A huge finite factor times weights near the largest float is finite.
        self.assertEqual(perturbed_quantile(x, [1e308] * 30, 0.5, [1e308] * 30), 14.0)
        with self.assertRaises(ValueError):
            perturbed_quantile(x, [float("inf")] * 30, 0.5)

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
