"""Tests for time-varying covariates, a cure fraction and checked replacement.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a
route that does not use the code under test: the cumulative hazard by
quadrature of the hazard over the segments of the covariate path, the
likelihood written out record by record from the population survival
function, the interval-censored and accelerated-failure-time fits of
``oot_interval_brownian`` and ``oot_covariates_modes`` for covariates that
do not change in time, central differences of the public log-likelihood, a
Nelder-Mead maximization, the cycle quantities of the checked policy by
quadrature of the density over each check interval, a brute-force scan of
the cost rate over the age, and the classical age replacement of
``oot_noisy_replacement``. Simulations are only compared within a stated
number of Monte Carlo standard errors and are never expected values.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-044], [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-060],
    [EQ-MEAS-TRC-061], [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    AgeReplacementCosts,
    CheckedReplacementCosts,
    CovariatePath,
    IntervalOotRecord,
    age_replacement_cost_rate,
    checked_age_replacement_cost_rate,
    checked_expected_cycle,
    covariate_path_hazard,
    fit_covariate_weibull,
    fit_interval_weibull,
    fit_tv_cure_weibull,
    interval_weibull_loglikelihood,
    optimal_checked_age,
    optimal_replacement_age,
    simulate_checked_age_replacement,
    tv_cure_weibull_loglikelihood,
    tv_cure_weibull_scores,
)
from uncertis.numerics import integrate
from uncertis.numerics.optimize import minimize_nelder_mead

CHECKS = [0.5 * k for k in range(1, 9)]


def interval_of(t: float) -> IntervalOotRecord:
    """Return the check interval that contains a crossing time.

    Args:
        t: Crossing time (``inf`` for a cured instrument).

    Returns:
        The interval record on the fixed checks.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    prev = 0.0
    for c in CHECKS:
        if t <= c:
            return IntervalOotRecord(prev, c)
        prev = c
    return IntervalOotRecord(prev, math.inf)


def draw_time(
    rng: random.Random,
    eta: float,
    beta: float,
    gamma: tuple[float, ...],
    path: CovariatePath,
) -> float:
    """Return a time to failure by inversion of the cumulative hazard.

    Args:
        rng: Random source.
        eta: Baseline scale.
        beta: Shape.
        gamma: Hazard-ratio coefficients.
        path: Covariate path of the instrument.

    Returns:
        The time ``T`` with ``H(T) = E`` for a unit exponential ``E``, found
        segment by segment in the variable ``a = (t / eta)^beta``.

    References:
        [EQ-MEAS-TRC-060]. Inversion of ``S(t) = exp(-H(t))``.

    """
    e = -math.log(1.0 - rng.random())
    bounds = [0.0, *path.change_times]
    acc = 0.0
    for k, z in enumerate(path.values):
        r = math.exp(sum(g * v for g, v in zip(gamma, z, strict=True)))
        a_lo = (bounds[k] / eta) ** beta
        if k + 1 == len(bounds):
            return float(eta * (a_lo + (e - acc) / r) ** (1.0 / beta))
        a_hi = (bounds[k + 1] / eta) ** beta
        if acc + r * (a_hi - a_lo) >= e:
            return float(eta * (a_lo + (e - acc) / r) ** (1.0 / beta))
        acc += r * (a_hi - a_lo)
    raise AssertionError("unreachable")


def tv_data(
    seed: int,
    n: int,
    eta: float,
    beta: float,
    gamma: float,
    cure: float = 0.0,
) -> tuple[list[IntervalOotRecord], list[CovariatePath]]:
    """Return seeded records with a covariate that changes once.

    Args:
        seed: Seed of the random source.
        n: Number of instruments.
        eta: Baseline scale.
        beta: Shape.
        gamma: Hazard-ratio coefficient of the single covariate.
        cure: Probability that an instrument never fails.

    Returns:
        Interval records and covariate paths.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    """
    rng = random.Random(seed)
    recs: list[IntervalOotRecord] = []
    paths: list[CovariatePath] = []
    for _ in range(n):
        z0, z1 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        path = CovariatePath((1.0 + 1.5 * rng.random(),), ((z0,), (z1,)))
        if rng.random() < cure:
            t = math.inf
        else:
            t = draw_time(rng, eta, beta, (gamma,), path)
        recs.append(interval_of(t))
        paths.append(path)
    return recs, paths


def hazard_quad(
    path: CovariatePath,
    t: float,
    eta: float,
    beta: float,
    gamma: tuple[float, ...],
) -> float:
    """Return the cumulative hazard by quadrature over the path segments.

    Args:
        path: Covariate path.
        t: Time.
        eta: Baseline scale.
        beta: Shape.
        gamma: Hazard-ratio coefficients.

    Returns:
        ``integral_0^t h_0(u) exp(z(u)' gamma) du`` by an error-controlled
        quadrature of the hazard on each segment.

    References:
        [EQ-MEAS-TRC-060]. The definition of the cumulative hazard.

    """
    bounds = [0.0, *path.change_times, math.inf]
    total = 0.0
    for k, z in enumerate(path.values):
        lo, hi = bounds[k], min(bounds[k + 1], t)
        if hi <= lo:
            continue
        r = math.exp(sum(g * v for g, v in zip(gamma, z, strict=True)))

        def hazard(u: float, r: float = r) -> float:
            """Return the hazard of the segment at ``u``.

            Args:
                u: Positive time.
                r: Hazard ratio of the segment.

            Returns:
                ``h_0(u) r``.

            References:
                [EQ-MEAS-TRC-060].

            """
            return beta / eta * (u / eta) ** (beta - 1.0) * r

        total += integrate(hazard, lo, hi, rel_tol=1e-13).value
    return total


def loglik_written(
    records: list[IntervalOotRecord],
    paths: list[CovariatePath],
    eta: float,
    beta: float,
    gamma: tuple[float, ...],
    cure: list[float] | None = None,
) -> float:
    """Return the log-likelihood written out from the population survival.

    Args:
        records: Interval records.
        paths: Covariate paths.
        eta: Baseline scale.
        beta: Shape.
        gamma: Hazard-ratio coefficients.
        cure: Cure probability of each record, or ``None`` for no cure.

    Returns:
        The sum of ``log(P(L) - P(R))``, ``log(-P'(t))`` and ``log P(L)`` with
        ``P = pi + (1 - pi) S`` and ``S`` from the quadrature hazard.

    References:
        [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

    """
    total = 0.0
    for i, (r, path) in enumerate(zip(records, paths, strict=True)):
        pi = 0.0 if cure is None else cure[i]

        def pop(x: float, path: CovariatePath = path, pi: float = pi) -> float:
            """Return the population survival at ``x``.

            Args:
                x: Time, ``inf`` allowed.
                path: Covariate path.
                pi: Cure probability.

            Returns:
                ``pi + (1 - pi) exp(-H(x))``.

            References:
                [EQ-MEAS-TRC-061].

            """
            if math.isinf(x):
                return pi
            return pi + (1.0 - pi) * math.exp(-hazard_quad(path, x, eta, beta, gamma))

        if r.lower == r.upper:
            z = path.at(r.lower)
            h = beta / eta * (r.lower / eta) ** (beta - 1.0)
            h *= math.exp(sum(g * v for g, v in zip(gamma, z, strict=True)))
            total += math.log((1.0 - pi) * h) - hazard_quad(
                path, r.lower, eta, beta, gamma
            )
        elif math.isinf(r.upper):
            total += math.log(pop(r.lower))
        else:
            total += math.log(pop(r.lower) - pop(r.upper))
    return total


EXACT_CHECK_RECORDS = [
    IntervalOotRecord(0.0, 0.5),
    IntervalOotRecord(0.5, 1.0),
    IntervalOotRecord(1.0, 1.5),
    IntervalOotRecord(1.5, 2.5),
    IntervalOotRecord(0.8, 0.8),
    IntervalOotRecord(2.2, 2.2),
    IntervalOotRecord(3.0, math.inf),
    IntervalOotRecord(1.0, math.inf),
    IntervalOotRecord(0.0, 4.0),
]
PATHS_9 = [
    CovariatePath((1.2,), ((0.3, 1.0), (-0.5, 0.0))),
    CovariatePath((0.4, 1.7), ((0.0, 1.0), (1.0, 0.0), (0.5, 0.5))),
    CovariatePath.constant((0.7, -0.2)),
    CovariatePath((2.0,), ((-1.0, 0.2), (0.8, 0.9))),
    CovariatePath((0.5,), ((0.3, 0.3), (0.9, -0.4))),
    CovariatePath((1.0, 2.0), ((0.1, 0.1), (0.2, 0.4), (-0.3, 0.2))),
    CovariatePath((1.5,), ((0.4, -0.4), (0.0, 0.7))),
    CovariatePath((0.6,), ((-0.2, 0.5), (0.6, 0.3))),
    CovariatePath((1.1, 3.0), ((0.5, 0.5), (-0.5, 0.5), (0.2, -0.1))),
]


class TimeVaryingHazardTests(unittest.TestCase):
    """Cumulative hazard and likelihood of the time-varying covariate model."""

    def test_hazard_equals_quadrature(self) -> None:
        """The segment formula equals the quadrature of the hazard.

        References:
            [EQ-MEAS-TRC-060].

        """
        path = CovariatePath((0.8, 2.1), ((0.4, 1.0), (-0.7, 0.0), (1.1, 0.5)))
        gamma = (0.6, -0.9)
        for eta, beta in ((2.0, 1.7), (0.9, 2.6), (3.5, 1.2)):
            for t in (0.3, 0.8, 1.4, 2.1, 2.2, 5.0):
                got = covariate_path_hazard(path, t, eta, beta, gamma)
                want = hazard_quad(path, t, eta, beta, gamma)
                self.assertLess(abs(got - want), 1e-9 * want)

    def test_split_of_a_constant_segment_changes_nothing(self) -> None:
        """An extra change time with equal values on both sides is invisible.

        References:
            [EQ-MEAS-TRC-060].

        """
        whole = CovariatePath((1.5,), ((0.3, 1.0), (-0.4, 0.2)))
        split = CovariatePath((0.7, 1.5), ((0.3, 1.0), (0.3, 1.0), (-0.4, 0.2)))
        for t in (0.2, 0.7, 1.0, 1.5, 3.0):
            a = covariate_path_hazard(whole, t, 2.0, 1.8, (0.5, -0.3))
            b = covariate_path_hazard(split, t, 2.0, 1.8, (0.5, -0.3))
            self.assertLess(abs(a - b), 1e-13 * a)

    def test_constant_covariate_is_a_rescaled_weibull(self) -> None:
        """A constant covariate gives the Weibull law of scale ``eta e^{-z g/b}``.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-060].

        """
        recs = EXACT_CHECK_RECORDS
        eta, beta, gamma = 1.9, 1.6, (0.8, -0.5)
        z = (0.6, 0.3)
        paths = [CovariatePath.constant(z)] * len(recs)
        ell = tv_cure_weibull_loglikelihood(recs, paths, eta, beta, gamma)
        shift = sum(g * v for g, v in zip(gamma, z, strict=True))
        want = interval_weibull_loglikelihood(recs, eta * math.exp(-shift / beta), beta)
        self.assertLess(abs(ell - want), 1e-12 * abs(want))
        none = tv_cure_weibull_loglikelihood(recs, None, eta, beta)
        want0 = interval_weibull_loglikelihood(recs, eta, beta)
        self.assertLess(abs(none - want0), 1e-12 * abs(want0))

    def test_loglikelihood_equals_written_out_survival(self) -> None:
        """The likelihood equals the one written from the quadrature survival.

        References:
            [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

        """
        gamma = (0.7, -0.4)
        for eta, beta in ((2.0, 1.7), (1.3, 2.4), (3.0, 1.3)):
            got = tv_cure_weibull_loglikelihood(
                EXACT_CHECK_RECORDS, PATHS_9, eta, beta, gamma
            )
            want = loglik_written(EXACT_CHECK_RECORDS, PATHS_9, eta, beta, gamma)
            self.assertLess(abs(got - want), 1e-9 * abs(want))

    def test_cure_likelihood_equals_written_out_population_survival(self) -> None:
        """With a logistic cure fraction the likelihood equals the written one.

        References:
            [EQ-MEAS-TRC-061].

        """
        gamma = (0.7, -0.4)
        delta = (-0.6, 0.9)
        cov = [(0.1 * i - 0.4,) for i in range(9)]
        pis = [1.0 / (1.0 + math.exp(-(delta[0] + delta[1] * c[0]))) for c in cov]
        got = tv_cure_weibull_loglikelihood(
            EXACT_CHECK_RECORDS,
            PATHS_9,
            2.0,
            1.7,
            gamma,
            cure_coefficients=delta,
            cure_covariates=cov,
        )
        want = loglik_written(EXACT_CHECK_RECORDS, PATHS_9, 2.0, 1.7, gamma, pis)
        self.assertLess(abs(got - want), 1e-9 * abs(want))
        const = tv_cure_weibull_loglikelihood(
            EXACT_CHECK_RECORDS,
            PATHS_9,
            2.0,
            1.7,
            gamma,
            cure_coefficients=(-0.6,),
        )
        pi = 1.0 / (1.0 + math.exp(0.6))
        want_c = loglik_written(EXACT_CHECK_RECORDS, PATHS_9, 2.0, 1.7, gamma, [pi] * 9)
        self.assertLess(abs(const - want_c), 1e-9 * abs(want_c))

    def test_vanishing_cure_fraction_is_the_plain_model(self) -> None:
        """A cure logit tending to minus infinity gives the model without cure.

        References:
            [EQ-MEAS-TRC-061].

        """
        gamma = (0.7, -0.4)
        plain = tv_cure_weibull_loglikelihood(
            EXACT_CHECK_RECORDS, PATHS_9, 2.0, 1.7, gamma
        )
        last = 0.0
        for logit in (-10.0, -20.0, -40.0):
            ell = tv_cure_weibull_loglikelihood(
                EXACT_CHECK_RECORDS,
                PATHS_9,
                2.0,
                1.7,
                gamma,
                cure_coefficients=(logit,),
            )
            diff = abs(ell - plain)
            self.assertLess(diff, 2.0 * len(EXACT_CHECK_RECORDS) * math.exp(logit))
            if last:
                self.assertLess(diff, last)
            last = diff
        self.assertLess(last, 1e-12 * abs(plain))

    def test_scores_equal_central_differences(self) -> None:
        """The analytic scores equal central differences of the public likelihood.

        References:
            [EQ-MEAS-TRC-060], [EQ-MEAS-TRC-061].

        """
        cov = [(0.1 * i - 0.4,) for i in range(9)]
        cases = [
            (2.0, 1.7, (0.7, -0.4), (), None),
            (1.4, 2.2, (-0.3, 0.5), (-0.8,), None),
            (2.6, 1.3, (0.2, 0.9), (-0.5, 0.7), cov),
        ]
        for eta, beta, gamma, delta, cure_cov in cases:
            ell, score = tv_cure_weibull_scores(
                EXACT_CHECK_RECORDS,
                PATHS_9,
                eta,
                beta,
                gamma,
                cure_coefficients=delta,
                cure_covariates=cure_cov,
            )
            theta = [math.log(eta), *gamma, math.log(beta), *delta]

            def value(th: list[float], cure_cov: object = cure_cov) -> float:
                """Return the public log-likelihood at a parameter vector.

                Args:
                    th: ``(log eta, gamma, log beta, delta)``.
                    cure_cov: Cure covariates of the case.

                Returns:
                    The log-likelihood.

                References:
                    [EQ-MEAS-TRC-060].

                """
                return tv_cure_weibull_loglikelihood(
                    EXACT_CHECK_RECORDS,
                    PATHS_9,
                    math.exp(th[0]),
                    math.exp(th[3]),
                    th[1:3],
                    cure_coefficients=th[4:],
                    cure_covariates=cure_cov,  # type: ignore[arg-type]
                )

            self.assertLess(abs(ell - value(theta)), 1e-12 * abs(ell))
            h = 1e-6
            for j, s in enumerate(score):
                up = list(theta)
                dn = list(theta)
                up[j] += h
                dn[j] -= h
                fd = (value(up) - value(dn)) / (2.0 * h)
                self.assertLess(abs(fd - s), 1e-7 * (1.0 + abs(s)))


class TimeVaryingFitTests(unittest.TestCase):
    """Maximum-likelihood fits with time-varying covariates and cure."""

    def test_no_covariates_no_cure_is_the_interval_fit(self) -> None:
        """Without covariates and cure the fit is ``fit_interval_weibull``.

        References:
            [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-060].

        """
        recs, paths = tv_data(21, 150, 2.0, 1.6, 0.5)
        base = fit_interval_weibull(recs)
        fit = fit_tv_cure_weibull(recs, None)
        self.assertLess(abs(fit.eta - base.eta), 1e-9 * base.eta)
        self.assertLess(abs(fit.beta - base.beta), 1e-9 * base.beta)
        self.assertLess(abs(fit.loglik - base.loglik), 1e-10)
        held = fit_tv_cure_weibull(recs, paths, fixed=[0.0])
        self.assertLess(abs(held.eta - base.eta), 1e-9 * base.eta)
        self.assertLess(abs(held.beta - base.beta), 1e-9 * base.beta)
        self.assertLess(abs(held.loglik - base.loglik), 1e-10)
        self.assertEqual(held.free, (False,))

    def test_constant_covariate_fit_equals_the_aft_fit(self) -> None:
        """Covariates that do not change in time give the AFT model of 0257.

        References:
            [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-060].

        """
        rng = random.Random(8)
        recs: list[IntervalOotRecord] = []
        zs: list[tuple[float, float]] = []
        for _ in range(160):
            z = (rng.gauss(0.0, 1.0), float(rng.random() < 0.5))
            scale = 2.0 * math.exp(0.3 * z[0] - 0.4 * z[1])
            t = scale * (-math.log(1.0 - rng.random())) ** (1.0 / 1.6)
            recs.append(interval_of(t))
            zs.append(z)
        aft = fit_covariate_weibull(recs, zs)
        paths = [CovariatePath.constant(z) for z in zs]
        ph = fit_tv_cure_weibull(recs, paths)
        self.assertLess(abs(ph.loglik - aft.loglik), 1e-8)
        self.assertLess(abs(ph.beta - aft.beta), 1e-6 * aft.beta)
        self.assertLess(abs(ph.eta - aft.eta), 1e-6 * aft.eta)
        for g_ph, g_aft in zip(ph.coefficients, aft.coefficients, strict=True):
            self.assertLess(abs(g_ph + aft.beta * g_aft), 1e-5)

    def test_fit_is_a_maximum_and_covariance_is_the_inverse_hessian(self) -> None:
        """No grid or simplex point beats the fit, and the covariance is exact.

        References:
            [EQ-MEAS-TRC-060].

        """
        recs, paths = tv_data(22, 150, 2.0, 1.6, 0.5)
        fit = fit_tv_cure_weibull(recs, paths)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-7)
        theta = [math.log(fit.eta), fit.coefficients[0], math.log(fit.beta)]

        def value(th: list[float]) -> float:
            """Return the public log-likelihood at ``(log eta, gamma, log beta)``.

            Args:
                th: Parameter vector.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-060].

            """
            return tv_cure_weibull_loglikelihood(
                recs, paths, math.exp(th[0]), math.exp(th[2]), (th[1],)
            )

        self.assertLess(abs(value(theta) - fit.loglik), 1e-10)
        worst = -math.inf
        for a in (-0.3, -0.1, 0.0, 0.1, 0.3):
            for b in (-0.3, -0.1, 0.0, 0.1, 0.3):
                for c in (-0.3, -0.1, 0.0, 0.1, 0.3):
                    pt = [theta[0] + a, theta[1] + b, theta[2] + c]
                    if (a, b, c) != (0.0, 0.0, 0.0):
                        worst = max(worst, value(pt))
        self.assertLess(worst, fit.loglik)
        res = minimize_nelder_mead(
            lambda th: -value(list(th)),
            [t + 0.05 for t in theta],
            tolerance=1e-14,
            max_evaluations=12000,
        )
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        self.assertLess(abs(fit.loglik + res.value), 1e-8)
        # inverse of the second differences of the likelihood
        h = 1e-4
        hess = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                pts = []
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    p = list(theta)
                    p[i] += si * h
                    p[j] += sj * h
                    pts.append(value(p) * si * sj)
                hess[i][j] = sum(pts) / (4.0 * h * h)
        # diagonal of the inverse of minus the Hessian by cofactors
        neg = [[-v for v in row] for row in hess]
        det = (
            neg[0][0] * (neg[1][1] * neg[2][2] - neg[1][2] * neg[2][1])
            - neg[0][1] * (neg[1][0] * neg[2][2] - neg[1][2] * neg[2][0])
            + neg[0][2] * (neg[1][0] * neg[2][1] - neg[1][1] * neg[2][0])
        )
        diag = [
            (neg[1][1] * neg[2][2] - neg[1][2] * neg[2][1]) / det,
            (neg[0][0] * neg[2][2] - neg[0][2] * neg[2][0]) / det,
            (neg[0][0] * neg[1][1] - neg[0][1] * neg[1][0]) / det,
        ]
        assert fit.covariance is not None
        for i in range(3):
            self.assertLess(abs(fit.covariance[i][i] - diag[i]), 2e-4 * diag[i])

    def test_cure_fit_is_a_maximum(self) -> None:
        """The fit with a cure fraction is not beaten and beats the plain fit.

        References:
            [EQ-MEAS-TRC-061].

        """
        recs, paths = tv_data(23, 300, 2.0, 1.6, 0.5, cure=0.3)
        fit = fit_tv_cure_weibull(recs, paths, cure=True)
        plain = fit_tv_cure_weibull(recs, paths)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-7)
        self.assertGreater(fit.loglik, plain.loglik + 3.0)
        theta = [
            math.log(fit.eta),
            fit.coefficients[0],
            math.log(fit.beta),
            fit.cure_coefficients[0],
        ]

        def value(th: list[float]) -> float:
            """Return the public log-likelihood at the four parameters.

            Args:
                th: ``(log eta, gamma, log beta, delta_0)``.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-061].

            """
            return tv_cure_weibull_loglikelihood(
                recs,
                paths,
                math.exp(th[0]),
                math.exp(th[2]),
                (th[1],),
                cure_coefficients=(th[3],),
            )

        self.assertLess(abs(value(theta) - fit.loglik), 1e-10)
        for j in range(4):
            for step in (-0.05, 0.05):
                p = list(theta)
                p[j] += step
                self.assertLess(value(p), fit.loglik)
        res = minimize_nelder_mead(
            lambda th: -value(list(th)),
            [t + 0.05 for t in theta],
            tolerance=1e-14,
            max_evaluations=12000,
        )
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        self.assertLess(abs(fit.loglik + res.value), 1e-8)
        pop_at_end = fit.population_survival(8.0, paths[0])
        self.assertGreater(pop_at_end, fit.cure_probability())
        self.assertLess(pop_at_end, fit.cure_probability() + 0.01)

    def test_logistic_cure_fit_has_zero_scores(self) -> None:
        """A logistic cure fraction on a covariate fits with zero scores.

        References:
            [EQ-MEAS-TRC-061].

        """
        rng = random.Random(24)
        recs: list[IntervalOotRecord] = []
        paths: list[CovariatePath] = []
        cure_cov: list[tuple[float]] = []
        for _ in range(400):
            w = float(rng.random() < 0.5)
            pi = 1.0 / (1.0 + math.exp(-(-1.5 + 1.4 * w)))
            path = CovariatePath.constant((rng.gauss(0.0, 1.0),))
            if rng.random() < pi:
                t = math.inf
            else:
                t = draw_time(rng, 2.0, 1.6, (0.4,), path)
            recs.append(interval_of(t))
            paths.append(path)
            cure_cov.append((w,))
        fit = fit_tv_cure_weibull(recs, paths, cure=True, cure_covariates=cure_cov)
        self.assertTrue(fit.converged)
        self.assertEqual(len(fit.cure_coefficients), 2)
        self.assertGreater(fit.cure_coefficients[1], 0.0)
        self.assertLess(fit.gradient_norm, 1e-7)
        _, score = tv_cure_weibull_scores(
            recs,
            paths,
            fit.eta,
            fit.beta,
            fit.coefficients,
            cure_coefficients=fit.cure_coefficients,
            cure_covariates=cure_cov,
        )
        self.assertLess(max(abs(s) for s in score), 1e-7)
        self.assertGreater(fit.cure_probability((1.0,)), fit.cure_probability((0.0,)))

    def test_seeded_bias_and_coverage(self) -> None:
        """Errors of the fit are within Monte Carlo error and Wald intervals cover.

        References:
            [EQ-MEAS-TRC-060].

        """
        truth = (math.log(2.0), 0.5, math.log(1.6))
        errs: list[list[float]] = [[], [], []]
        cover = 0
        n_sets = 20
        for s in range(n_sets):
            recs, paths = tv_data(1000 + s, 150, 2.0, 1.6, 0.5)
            fit = fit_tv_cure_weibull(recs, paths)
            est = (math.log(fit.eta), fit.coefficients[0], math.log(fit.beta))
            for j in range(3):
                errs[j].append(est[j] - truth[j])
            se = fit.standard_errors()
            assert se is not None
            if abs(est[1] - truth[1]) < 1.96 * se[1]:
                cover += 1
        for e in errs:
            mean = sum(e) / n_sets
            var = sum((v - mean) ** 2 for v in e) / (n_sets - 1)
            self.assertLess(abs(mean), 4.0 * math.sqrt(var / n_sets))
        self.assertGreaterEqual(cover / n_sets, 0.85)

    def test_seeded_cure_study_and_naive_bias(self) -> None:
        """The cure fit recovers the fraction while a fit without cure is biased.

        References:
            [EQ-MEAS-TRC-061].

        """
        n_sets = 8
        pi_err: list[float] = []
        eta_cure: list[float] = []
        eta_naive: list[float] = []
        for s in range(n_sets):
            recs, paths = tv_data(2000 + s, 250, 2.0, 1.6, 0.5, cure=0.3)
            fit = fit_tv_cure_weibull(recs, paths, cure=True)
            naive = fit_tv_cure_weibull(recs, paths)
            pi_err.append(fit.cure_probability() - 0.3)
            eta_cure.append(math.log(fit.eta) - math.log(2.0))
            eta_naive.append(math.log(naive.eta) - math.log(2.0))

        def stat(v: list[float]) -> tuple[float, float]:
            """Return the mean and its Monte Carlo standard error.

            Args:
                v: Sample of errors.

            Returns:
                ``(mean, standard error)``.

            References:
                [EQ-MEAS-TRC-061]. No formula of the library is evaluated.

            """
            m = sum(v) / len(v)
            sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
            return m, sd / math.sqrt(len(v))

        m, se = stat(pi_err)
        self.assertLess(abs(m), 4.0 * se)
        m, se = stat(eta_cure)
        self.assertLess(abs(m), 4.0 * se)
        m, se = stat(eta_naive)
        self.assertGreater(m, 4.0 * se)

    def test_invalid_input(self) -> None:
        """Inconsistent data and parameters are refused.

        References:
            [EQ-MEAS-TRC-060].

        """
        with self.assertRaises(ValueError):
            CovariatePath((1.0, 0.5), ((0.0,), (0.0,), (0.0,)))
        with self.assertRaises(ValueError):
            CovariatePath((1.0,), ((0.0,),))
        with self.assertRaises(ValueError):
            CovariatePath((1.0,), ((0.0,), (0.0, 1.0)))
        recs = EXACT_CHECK_RECORDS
        with self.assertRaises(ValueError):
            tv_cure_weibull_loglikelihood(recs, PATHS_9[:3], 2.0, 1.5, (0.1, 0.1))
        with self.assertRaises(ValueError):
            tv_cure_weibull_loglikelihood(recs, PATHS_9, 2.0, 1.5, (0.1,))
        with self.assertRaises(ValueError):
            tv_cure_weibull_loglikelihood(recs, PATHS_9, 2.0, -1.5, (0.1, 0.1))
        with self.assertRaises(ValueError):
            fit_tv_cure_weibull(recs, PATHS_9, fixed=[0.0])
        with self.assertRaises(ValueError):
            fit_tv_cure_weibull(
                [IntervalOotRecord(1.0, math.inf)], None, cure_covariates=[(1.0,)]
            )
        with self.assertRaises(ValueError):
            covariate_path_hazard(PATHS_9[0], -1.0, 2.0, 1.5, (0.1, 0.1))


def checked_quantities_quadrature(
    age: float, tau: float, eta: float, beta: float
) -> tuple[float, float]:
    """Return ``(L, E[U])`` by quadrature of the density over each check cell.

    Args:
        age: Replacement age, finite.
        tau: Time between checks, positive.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        ``E[min(D, T)]`` and the expected undetected time, where the cycle
        ends at the first check ``k tau`` at or after the failure ``x`` when
        ``x <= m tau`` (``m = floor(T / tau)``) and at ``T`` otherwise.

    References:
        [EQ-MEAS-TRC-062]. The definition of the expectation.

    """

    def dens(x: float) -> float:
        """Return the Weibull density.

        Args:
            x: Positive time.

        Returns:
            ``f(x)``.

        References:
            [EQ-MEAS-TRC-062].

        """
        return beta / eta * (x / eta) ** (beta - 1.0) * math.exp(-((x / eta) ** beta))

    m = math.floor(age / tau)
    length = 0.0
    undet = 0.0
    for k in range(1, m + 1):
        a, b = (k - 1) * tau, k * tau
        length += integrate(lambda x, b=b: b * dens(x), a, b, rel_tol=1e-13).value
        undet += integrate(lambda x, b=b: (b - x) * dens(x), a, b, rel_tol=1e-13).value
    if age > m * tau:
        a = m * tau
        length += age * integrate(dens, a, age, rel_tol=1e-13).value
        undet += integrate(lambda x: (age - x) * dens(x), a, age, rel_tol=1e-13).value
    surv = math.exp(-((age / eta) ** beta))
    length += age * surv
    return length, undet


class CheckedReplacementTests(unittest.TestCase):
    """Age replacement when a failure is found at a periodic check."""

    def test_cycle_equals_quadrature(self) -> None:
        """Expected length and undetected time equal the density quadrature.

        References:
            [EQ-MEAS-TRC-062].

        """
        cases = [
            (1.5, 0.4, 2.0, 2.5),
            (1.2, 0.3, 2.0, 2.5),
            (0.3, 0.5, 1.0, 1.8),
            (2.0, 0.25, 1.4, 0.8),
            (3.7, 0.9, 3.0, 3.2),
        ]
        for age, tau, eta, beta in cases:
            cyc = checked_expected_cycle(age, tau, eta, beta)
            length, undet = checked_quantities_quadrature(age, tau, eta, beta)
            self.assertLess(abs(cyc.length - length), 1e-9 * length)
            self.assertLess(abs(cyc.undetected - undet), 1e-9 * (undet + 1e-3))
            fail = 1.0 - math.exp(-((age / eta) ** beta))
            self.assertLess(abs(cyc.failure_probability - fail), 1e-14)
            m = math.floor(age / tau)
            found = 1.0 - math.exp(-((m * tau / eta) ** beta))
            self.assertLess(abs(cyc.detected_probability - found), 1e-14)

    def test_run_until_found_equals_the_mean_detection_time(self) -> None:
        """With no age limit the length is ``E[tau ceil(X / tau)]``.

        References:
            [EQ-MEAS-TRC-062].

        """
        for tau, eta, beta in ((0.5, 2.0, 2.5), (0.2, 1.3, 1.2), (1.0, 3.0, 0.9)):
            cyc = checked_expected_cycle(math.inf, tau, eta, beta)
            total = 0.0
            k = 1
            prev = 1.0
            while True:
                s = math.exp(-((k * tau / eta) ** beta))
                total += k * tau * (prev - s)
                prev = s
                if prev < 1e-18 and k * tau > eta:
                    break
                k += 1
            self.assertLess(abs(cyc.length - total), 1e-10 * total)
            self.assertEqual(cyc.failure_probability, 1.0)

    def test_continuous_checks_are_the_classical_policy(self) -> None:
        """With ``interval = 0`` the rate is the classical age replacement.

        References:
            [EQ-MEAS-TRC-043], [EQ-MEAS-TRC-063].

        """
        costs = CheckedReplacementCosts(2.0, 10.0, 3.0)
        classical = AgeReplacementCosts(2.0, 10.0)
        for age, eta, beta in ((1.5, 2.0, 2.5), (0.7, 1.0, 1.4), (4.0, 3.0, 3.0)):
            got = checked_age_replacement_cost_rate(age, 0.0, eta, beta, costs)
            want = age_replacement_cost_rate(age, eta, beta, classical)
            self.assertLess(abs(got - want), 1e-12 * want)
        got = checked_age_replacement_cost_rate(math.inf, 0.0, 2.0, 2.5, costs)
        want = age_replacement_cost_rate(math.inf, 2.0, 2.5, classical)
        self.assertLess(abs(got - want), 1e-12 * want)

    def test_small_interval_tends_to_the_classical_rate_linearly(self) -> None:
        """The error of the rate halves with the interval and tends to zero.

        References:
            [EQ-MEAS-TRC-063].

        """
        classical = AgeReplacementCosts(2.0, 10.0)
        for undetected in (0.0, 3.0, 25.0):
            costs = CheckedReplacementCosts(2.0, 10.0, undetected)
            age, eta, beta = 1.5, 2.0, 2.5
            want = age_replacement_cost_rate(age, eta, beta, classical)
            errs = []
            for j in range(1, 11):
                tau = age / 2**j
                got = checked_age_replacement_cost_rate(age, tau, eta, beta, costs)
                errs.append(abs(got - want))
            self.assertLess(errs[-1], 2e-3 * want)
            for a, b in zip(errs[3:-1], errs[4:], strict=True):
                self.assertGreater(a / b, 1.9)
                self.assertLess(a / b, 2.1)
            # the undetected time is of first order in the interval
            cyc = checked_expected_cycle(age, age / 2**10, eta, beta)
            self.assertLess(cyc.undetected, age / 2**10)

    def test_cost_rate_within_simulation_error(self) -> None:
        """Seeded renewal simulations agree with the formula within 4 errors.

        References:
            [EQ-MEAS-TRC-063].

        """
        costs = CheckedReplacementCosts(2.0, 10.0, 3.0)
        cases = [
            (1.5, 0.4, 2.0, 2.5, 3),
            (1.2, 0.3, 2.0, 2.5, 4),
            (0.9, 1.5, 1.0, 1.8, 5),
            (2.4, 0.6, 1.4, 0.9, 6),
        ]
        for age, tau, eta, beta, seed in cases:
            sim = simulate_checked_age_replacement(
                age, tau, eta, beta, costs, n_cycles=150_000, seed=seed
            )
            want = checked_age_replacement_cost_rate(age, tau, eta, beta, costs)
            self.assertLess(abs(sim.cost_rate - want), 4.0 * sim.standard_error)
            fail = 1.0 - math.exp(-((age / eta) ** beta))
            self.assertLess(
                abs(sim.failure_fraction - fail),
                4.0 * math.sqrt(fail * (1.0 - fail) / sim.n_cycles),
            )

    def test_optimum_equals_brute_force(self) -> None:
        """The optimal age is not beaten by an exhaustive scan of the age.

        References:
            [EQ-MEAS-TRC-063].

        """
        cases = [
            (1.0, 2.0, 2.5, CheckedReplacementCosts(2.0, 10.0, 3.0)),
            (0.1, 2.0, 2.5, CheckedReplacementCosts(2.0, 10.0, 3.0)),
            (0.5, 1.5, 1.8, CheckedReplacementCosts(1.0, 4.0, 1.0)),
            (0.3, 3.0, 3.5, CheckedReplacementCosts(5.0, 0.0, 6.0)),
        ]
        for tau, eta, beta, costs in cases:
            opt = optimal_checked_age(tau, eta, beta, costs)
            self.assertTrue(opt.finite_minimum)
            pts = [0.0005 * eta * i for i in range(1, 6001)]
            pts += [k * tau for k in range(1, int(3.0 * eta / tau) + 1)]
            scan = min(
                checked_age_replacement_cost_rate(a, tau, eta, beta, costs) for a in pts
            )
            self.assertLessEqual(opt.cost_rate, scan + 1e-12)
            self.assertLess(opt.cost_rate, scan + 1e-5)
            self.assertLess(
                abs(
                    opt.cost_rate
                    - checked_age_replacement_cost_rate(opt.age, tau, eta, beta, costs)
                ),
                1e-13,
            )
            for step in (-1e-4, 1e-4):
                near = checked_age_replacement_cost_rate(
                    opt.age + step * eta, tau, eta, beta, costs
                )
                self.assertGreaterEqual(near, opt.cost_rate - 1e-12)
            rtf = checked_age_replacement_cost_rate(math.inf, tau, eta, beta, costs)
            self.assertEqual(opt.run_to_detection_rate, rtf)
            self.assertLess(opt.cost_rate, rtf)
            fail = 1.0 - math.exp(-((opt.age / eta) ** beta))
            self.assertLess(abs(opt.failure_probability - fail), 1e-14)

    def test_optimum_can_sit_at_a_check(self) -> None:
        """For some settings the minimum is at a multiple of the interval.

        References:
            [EQ-MEAS-TRC-063].

        """
        costs = CheckedReplacementCosts(2.0, 10.0, 3.0)
        opt = optimal_checked_age(0.1, 2.0, 2.5, costs)
        self.assertTrue(opt.at_check)
        self.assertLess(abs(opt.age / 0.1 - round(opt.age / 0.1)), 1e-9)
        left = checked_age_replacement_cost_rate(opt.age - 1e-4, 0.1, 2.0, 2.5, costs)
        right = checked_age_replacement_cost_rate(opt.age + 1e-4, 0.1, 2.0, 2.5, costs)
        self.assertGreater(left, opt.cost_rate)
        self.assertGreater(right, opt.cost_rate)

    def test_optimum_tends_to_the_classical_optimum(self) -> None:
        """With small intervals the optimum tends to the classical one.

        References:
            [EQ-MEAS-TRC-044], [EQ-MEAS-TRC-063].

        """
        costs = CheckedReplacementCosts(2.0, 10.0, 3.0)
        classical = optimal_replacement_age(2.0, 2.5, AgeReplacementCosts(2.0, 10.0))
        zero = optimal_checked_age(0.0, 2.0, 2.5, costs)
        self.assertLess(abs(zero.age - classical.age), 1e-6 * classical.age)
        self.assertLess(abs(zero.cost_rate - classical.cost_rate), 1e-9)
        prev = math.inf
        for tau in (0.2, 0.05, 0.0125):
            opt = optimal_checked_age(tau, 2.0, 2.5, costs)
            gap = abs(opt.cost_rate - classical.cost_rate)
            self.assertLess(gap, prev)
            prev = gap
        self.assertLess(prev, 0.005 * classical.cost_rate)

    def test_no_failure_cost_means_run_until_found_or_capped(self) -> None:
        """Without any cost of a failure no preventive age pays off.

        References:
            [EQ-MEAS-TRC-063].

        """
        costs = CheckedReplacementCosts(2.0)
        opt = optimal_checked_age(0.5, 2.0, 2.5, costs)
        self.assertFalse(opt.finite_minimum)
        self.assertTrue(math.isinf(opt.age))
        capped = optimal_checked_age(0.5, 2.0, 2.5, costs, max_age=1.0)
        self.assertTrue(capped.capped)
        self.assertEqual(capped.age, 1.0)

    def test_invalid_input(self) -> None:
        """Invalid arguments are refused.

        References:
            [EQ-MEAS-TRC-062], [EQ-MEAS-TRC-063].

        """
        with self.assertRaises(ValueError):
            CheckedReplacementCosts(0.0)
        with self.assertRaises(ValueError):
            CheckedReplacementCosts(1.0, -1.0)
        with self.assertRaises(ValueError):
            checked_expected_cycle(-1.0, 0.5, 2.0, 2.0)
        with self.assertRaises(ValueError):
            checked_expected_cycle(1.0, -0.5, 2.0, 2.0)
        with self.assertRaises(ValueError):
            checked_expected_cycle(1.0, 1e-9, 2.0, 2.0)
        with self.assertRaises(ValueError):
            simulate_checked_age_replacement(
                1.0, 0.5, 2.0, 2.0, CheckedReplacementCosts(1.0), n_cycles=1, seed=1
            )


if __name__ == "__main__":
    unittest.main()
