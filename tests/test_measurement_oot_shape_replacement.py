"""Tests for a covariate effect on the Weibull shape and replacement by profile.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a
route that does not use the code under test: the survival function written
out record by record with a shape per record, the fits of
``oot_covariates_modes`` and ``oot_interval_brownian`` for the special cases,
central and second differences of the public log-likelihood, a Nelder-Mead
maximization, an exhaustive scan of the cost rate in the age, the implicit
function theorem applied to the stationarity condition of the policy for the
standard error of the optimal age and seeded refits and renewal simulations.
Simulations are only compared within a stated number of Monte Carlo standard
errors and are never expected values.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-043],
    [EQ-MEAS-TRC-044], [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-080],
    [EQ-MEAS-TRC-081], [EQ-MEAS-TRC-082], [EQ-MEAS-TRC-083].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    AgeReplacementCosts,
    IntervalOotRecord,
    age_replacement_cost_rate,
    covariate_replacement_age,
    covariate_replacement_ages,
    covariate_weibull_loglikelihood,
    fit_covariate_weibull,
    fit_interval_weibull,
    fit_shape_covariate_weibull,
    interval_weibull_loglikelihood,
    optimal_replacement_age,
    shape_covariate_weibull_information,
    shape_covariate_weibull_loglikelihood,
    shape_covariate_weibull_scores,
    simulate_age_replacement,
)
from uncertis.measurement.traceability.oot_noisy_replacement import _stationary
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.optimize import minimize_nelder_mead

CHECKS = [0.5 * k for k in range(1, 7)]
TRUTH_MU = math.log(2.0)
TRUTH_RHO = math.log(1.6)
TRUTH_GAMMA = 0.3
TRUTH_DELTA = 0.5


def interval_of(t: float) -> tuple[float, float]:
    """Return the check interval that contains a crossing time.

    Args:
        t: Crossing time.

    Returns:
        ``(previous check, check)`` or ``(last check, inf)``.

    References:
        [EQ-MEAS-TRC-030]. No mathematical equation is evaluated.

    """
    prev = 0.0
    for c in CHECKS:
        if t <= c:
            return prev, c
        prev = c
    return prev, math.inf


def shape_data(
    seed: int, n: int
) -> tuple[
    list[IntervalOotRecord], list[tuple[float, float]], list[tuple[float, float]]
]:
    """Return seeded interval records with covariates on scale and shape.

    Args:
        seed: Seed of the random source.
        n: Number of instruments.

    Returns:
        Records, scale covariates ``(continuous, binary)`` and shape
        covariates ``(binary, continuous)``; the truth has scale
        coefficients ``(0.3, -0.4)`` and shape coefficients ``(0.5, 0.0)``.

    References:
        [EQ-MEAS-TRC-080]. Inversion of ``S(t) = exp(-(t/eta)^beta)``.

    """
    rng = random.Random(seed)
    recs: list[IntervalOotRecord] = []
    zs: list[tuple[float, float]] = []
    ws: list[tuple[float, float]] = []
    for _ in range(n):
        z = (rng.gauss(0.0, 1.0), float(rng.random() < 0.5))
        w = (float(rng.random() < 0.5), rng.gauss(0.0, 1.0))
        eta = math.exp(TRUTH_MU + TRUTH_GAMMA * z[0] - 0.4 * z[1])
        beta = math.exp(TRUTH_RHO + TRUTH_DELTA * w[0])
        t = eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)
        recs.append(IntervalOotRecord(*interval_of(t)))
        zs.append(z)
        ws.append(w)
    return recs, zs, ws


def mixed_data() -> tuple[
    list[IntervalOotRecord], list[tuple[float, float]], list[tuple[float, float]]
]:
    """Return a small record set of every kind with two covariates each.

    Returns:
        Exact, interval, left-censored and right-censored records with one
        scale pair and one shape pair for each.

    References:
        [EQ-MEAS-TRC-080].

    """
    recs = [
        IntervalOotRecord(1.2, 1.2),
        IntervalOotRecord(0.7, 0.7),
        IntervalOotRecord(2.1, 2.1),
        IntervalOotRecord(0.5, 1.0),
        IntervalOotRecord(1.0, 1.5),
        IntervalOotRecord(1.0, 1.5),
        IntervalOotRecord(2.0, 3.0),
        IntervalOotRecord(0.0, 0.5),
        IntervalOotRecord(3.0, math.inf),
        IntervalOotRecord(3.0, math.inf),
        IntervalOotRecord(1.5, math.inf),
    ]
    zs = [
        (0.3, 1.0),
        (-0.8, 0.0),
        (1.1, 1.0),
        (0.0, 0.0),
        (-0.4, 1.0),
        (0.9, 0.0),
        (0.2, 1.0),
        (-1.3, 0.0),
        (0.5, 0.0),
        (-0.2, 1.0),
        (0.7, 1.0),
    ]
    ws = [
        (1.0, 0.2),
        (0.0, -0.5),
        (1.0, 0.9),
        (0.0, 0.0),
        (1.0, -1.1),
        (1.0, 0.4),
        (0.0, 0.3),
        (0.0, 1.2),
        (1.0, -0.3),
        (0.0, 0.8),
        (1.0, 0.1),
    ]
    return recs, zs, ws


def direct_loglik(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    ws: list[tuple[float, float]],
    theta: list[float],
) -> float:
    """Return the log-likelihood written out from the survival function.

    Args:
        recs: Interval records.
        zs: Scale covariate pairs.
        ws: Shape covariate pairs.
        theta: ``(mu, gamma_1, gamma_2, rho, delta_1, delta_2)``.

    Returns:
        The sum of ``log(S(L) - S(R))``, ``log f`` and ``log S(L)`` with a
        scale and a shape per record.

    References:
        [EQ-MEAS-TRC-080]. Recomputed from the definition.

    """
    total = 0.0
    for r, z, w in zip(recs, zs, ws, strict=True):
        e = math.exp(theta[0] + theta[1] * z[0] + theta[2] * z[1])
        b = math.exp(theta[3] + theta[4] * w[0] + theta[5] * w[1])

        def surv(t: float, e: float = e, b: float = b) -> float:
            """Return the survival function of the record.

            Args:
                t: Time.
                e: Scale of the record.
                b: Shape of the record.

            Returns:
                ``exp(-(t/e)^b)``.

            References:
                [EQ-MEAS-TRC-080].

            """
            return math.exp(-((t / e) ** b))

        if r.lower == r.upper:
            t = r.lower
            total += math.log(b / t * (t / e) ** b * surv(t))
        elif math.isinf(r.upper):
            total += math.log(surv(r.lower))
        else:
            total += math.log(surv(r.lower) - surv(r.upper))
    return total


def public_loglik(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    ws: list[tuple[float, float]],
    theta: list[float],
) -> float:
    """Return the public log-likelihood at a parameter vector.

    Args:
        recs: Interval records.
        zs: Scale covariate pairs.
        ws: Shape covariate pairs.
        theta: ``(mu, gamma_1, gamma_2, rho, delta_1, delta_2)``.

    Returns:
        The log-likelihood of
        :func:`shape_covariate_weibull_loglikelihood`.

    References:
        [EQ-MEAS-TRC-080].

    """
    return shape_covariate_weibull_loglikelihood(
        recs,
        zs,
        ws,
        math.exp(theta[0]),
        math.exp(theta[3]),
        (theta[1], theta[2]),
        (theta[4], theta[5]),
    )


def central_scores(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    ws: list[tuple[float, float]],
    theta: list[float],
) -> list[float]:
    """Return central differences of the public log-likelihood.

    Args:
        recs: Interval records.
        zs: Scale covariate pairs.
        ws: Shape covariate pairs.
        theta: Parameter vector.

    Returns:
        Central differences with step ``1e-6``.

    References:
        [EQ-MEAS-TRC-080].

    """
    h = 1e-6
    out = []
    for i in range(6):
        up = list(theta)
        dn = list(theta)
        up[i] += h
        dn[i] -= h
        out.append(
            (public_loglik(recs, zs, ws, up) - public_loglik(recs, zs, ws, dn))
            / (2.0 * h)
        )
    return out


def second_differences(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    ws: list[tuple[float, float]],
    theta: list[float],
    h: float,
) -> list[list[float]]:
    """Return minus the matrix of second differences of the log-likelihood.

    Args:
        recs: Interval records.
        zs: Scale covariate pairs.
        ws: Shape covariate pairs.
        theta: Parameter vector.
        h: Step.

    Returns:
        The observed information from four-point differences.

    References:
        [EQ-MEAS-TRC-081].

    """
    info = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(6):

            def at(si: float, sj: float, i: int = i, j: int = j) -> float:
                """Return the log-likelihood at a shifted point.

                Args:
                    si: Shift of parameter ``i`` in steps.
                    sj: Shift of parameter ``j`` in steps.
                    i: First parameter index.
                    j: Second parameter index.

                Returns:
                    The log-likelihood.

                References:
                    [EQ-MEAS-TRC-081].

                """
                t = list(theta)
                t[i] += si * h
                t[j] += sj * h
                return public_loglik(recs, zs, ws, t)

            info[i][j] = -(at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (
                4.0 * h * h
            )
    return info


def full_theta(fit: object) -> list[float]:
    """Return the parameter vector of a two-plus-two covariate fit.

    Args:
        fit: A fit with two scale and two shape coefficients.

    Returns:
        ``(mu, gamma_1, gamma_2, rho, delta_1, delta_2)``.

    References:
        [EQ-MEAS-TRC-080].

    """
    values = fit.parameters()  # type: ignore[attr-defined]
    return list(values)


class ShapeCovariateLikelihoodTests(unittest.TestCase):
    """Likelihood, scores and information of the shape covariate model."""

    def test_loglik_equals_survival_function_written_out(self) -> None:
        """Log-likelihood equals the sum of log probabilities per record."""
        recs, zs, ws = mixed_data()
        worst = 0.0
        for theta in [
            [math.log(2.0), 0.3, -0.4, math.log(1.8), 0.4, -0.3],
            [math.log(1.1), -0.5, 0.9, math.log(0.8), -0.2, 0.5],
            [math.log(4.0), 0.0, 0.2, math.log(3.2), 0.3, 0.1],
        ]:
            got = public_loglik(recs, zs, ws, theta)
            want = direct_loglik(recs, zs, ws, theta)
            worst = max(worst, abs(got - want) / (1.0 + abs(want)))
        self.assertLess(worst, 1e-12)

    def test_zero_shape_coefficients_equal_scale_covariate_loglik(self) -> None:
        """With the shape coefficients zero the likelihood is that of the AFT model."""
        recs, zs, ws = mixed_data()
        worst = 0.0
        for eta, beta, gam in [
            (2.0, 1.8, (0.3, -0.4)),
            (1.1, 0.8, (-0.5, 0.9)),
            (4.0, 3.2, (0.0, 0.2)),
        ]:
            got = shape_covariate_weibull_loglikelihood(
                recs, zs, ws, eta, beta, gam, (0.0, 0.0)
            )
            want = covariate_weibull_loglikelihood(recs, zs, eta, beta, gam)
            worst = max(worst, abs(got - want) / (1.0 + abs(want)))
        self.assertLess(worst, 1e-12)

    def test_no_covariates_equal_interval_loglik(self) -> None:
        """With no covariate the likelihood is the common-law one."""
        recs, _, _ = mixed_data()
        for eta, beta in [(2.0, 1.8), (0.9, 0.7), (3.5, 2.6)]:
            got = shape_covariate_weibull_loglikelihood(recs, None, None, eta, beta)
            want = interval_weibull_loglikelihood(recs, eta, beta)
            self.assertLess(abs(got - want), 1e-13 * (1.0 + abs(want)))

    def test_scores_equal_central_differences(self) -> None:
        """Exact scores equal central differences of the likelihood."""
        recs, zs, ws = mixed_data()
        for theta in [
            [math.log(2.0), 0.3, -0.4, math.log(1.8), 0.4, -0.3],
            [math.log(1.1), -0.5, 0.9, math.log(0.8), -0.2, 0.5],
            [math.log(4.0), 0.0, 0.2, math.log(3.2), 0.3, 0.1],
        ]:
            analytic = shape_covariate_weibull_scores(
                recs,
                zs,
                ws,
                math.exp(theta[0]),
                math.exp(theta[3]),
                (theta[1], theta[2]),
                (theta[4], theta[5]),
            )
            numeric = central_scores(recs, zs, ws, theta)
            for a, b in zip(analytic, numeric, strict=True):
                self.assertLess(abs(a - b), 2e-7 * (1.0 + abs(b)))

    def test_information_equals_second_differences(self) -> None:
        """Observed information equals four-point second differences."""
        recs, zs, ws = mixed_data()
        for theta in [
            [math.log(2.0), 0.3, -0.4, math.log(1.8), 0.4, -0.3],
            [math.log(1.1), -0.5, 0.9, math.log(0.8), -0.2, 0.5],
        ]:
            info = shape_covariate_weibull_information(
                recs,
                zs,
                ws,
                math.exp(theta[0]),
                math.exp(theta[3]),
                (theta[1], theta[2]),
                (theta[4], theta[5]),
            )
            want = second_differences(recs, zs, ws, theta, 1e-3)
            for i in range(6):
                for j in range(6):
                    self.assertLess(abs(info[i][j] - want[i][j]), 2e-4 * (1.0 + 5.0))
                    self.assertLess(abs(info[i][j] - info[j][i]), 1e-9)

    def test_validation(self) -> None:
        """Bad inputs are refused."""
        recs, zs, ws = mixed_data()
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood(recs, zs[:-1], ws, 2.0, 1.5)
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood(
                recs, zs, ws, 2.0, 1.5, (0.1, 0.1), (0.1,)
            )
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood(
                recs, zs, ws, 2.0, 1.5, (0.1,), (0, 0)
            )
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood([], None, None, 2.0, 1.5)
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood(
                recs, zs, [(1.0,)] + ws[1:], 2.0, 1.5, (0.0, 0.0), (0.0, 0.0)
            )
        with self.assertRaises(ValueError):
            shape_covariate_weibull_loglikelihood(recs, None, None, -2.0, 1.5)
        with self.assertRaises(ValueError):
            fit_shape_covariate_weibull(
                recs, zs, ws, fixed_scale=[0.0], fixed_shape=None
            )
        with self.assertRaises(ValueError):
            fit_shape_covariate_weibull(
                recs, zs, ws, fixed_scale=None, fixed_shape=[0.0, 0.0, 0.0]
            )
        with self.assertRaises(ValueError):
            fit_shape_covariate_weibull(
                [IntervalOotRecord(1.0, math.inf)] * 3, [(0.0,), (1.0,), (2.0,)], None
            )


class ShapeCovariateFitTests(unittest.TestCase):
    """Maximum-likelihood fit with covariates on scale and shape."""

    def test_shape_held_at_zero_equals_scale_covariate_fit(self) -> None:
        """Holding the shape coefficients at zero gives the AFT fit."""
        recs, zs, ws = shape_data(31, 200)
        held = fit_shape_covariate_weibull(recs, zs, ws, fixed_shape=[0.0, 0.0])
        aft = fit_covariate_weibull(recs, zs)
        self.assertTrue(held.converged)
        self.assertEqual(held.free_shape, (False, False))
        self.assertLess(abs(held.eta - aft.eta), 1e-9 * aft.eta)
        self.assertLess(abs(held.beta - aft.beta), 1e-9 * aft.beta)
        for a, b in zip(held.scale_coefficients, aft.coefficients, strict=True):
            self.assertLess(abs(a - b), 1e-9)
        self.assertLess(abs(held.loglik - aft.loglik), 1e-12 * abs(aft.loglik))
        self.assertEqual(held.shape_coefficients, (0.0, 0.0))

    def test_no_covariates_equal_interval_fit(self) -> None:
        """With no covariate the fit is the common-law fit."""
        recs, _, _ = shape_data(32, 200)
        got = fit_shape_covariate_weibull(recs, None, None)
        base = fit_interval_weibull(recs)
        self.assertLess(abs(got.eta - base.eta), 1e-12 * base.eta)
        self.assertLess(abs(got.beta - base.beta), 1e-12 * base.beta)
        self.assertLess(abs(got.loglik - base.loglik), 1e-12 * abs(base.loglik))
        assert got.covariance is not None
        assert base.covariance is not None
        for i in range(2):
            for j in range(2):
                scale = math.sqrt(base.covariance[i][i] * base.covariance[j][j])
                self.assertLess(
                    abs(got.covariance[i][j] - base.covariance[i][j]), 1e-6 * scale
                )

    def test_fit_is_a_maximum_and_matches_nelder_mead(self) -> None:
        """No point of an independent maximization beats the fit."""
        recs, zs, ws = shape_data(33, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        self.assertTrue(fit.converged)

        def neg(t: list[float]) -> float:
            """Return minus the public log-likelihood.

            Args:
                t: Parameter vector.

            Returns:
                Minus the log-likelihood.

            References:
                [EQ-MEAS-TRC-080].

            """
            return -public_loglik(recs, zs, ws, t)

        start = [v + 0.05 * (-1.0) ** i for i, v in enumerate(full_theta(fit))]
        res = minimize_nelder_mead(neg, start, tolerance=1e-14, max_evaluations=60000)
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        self.assertLess(abs(fit.loglik + res.value), 1e-7)
        for i, v in enumerate(full_theta(fit)):
            self.assertLess(abs(res.x[i] - v), 2e-3)
        self.assertLess(fit.gradient_norm, 1e-7)

    def test_covariance_equals_inverse_of_second_differences(self) -> None:
        """The covariance is the inverse of the second differences."""
        recs, zs, ws = shape_data(34, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        assert fit.covariance is not None
        want = inverse_spd(
            tuple(
                tuple(r)
                for r in second_differences(recs, zs, ws, full_theta(fit), 1e-3)
            )
        )
        for i in range(6):
            for j in range(6):
                scale = math.sqrt(want[i][i] * want[j][j])
                self.assertLess(abs(fit.covariance[i][j] - want[i][j]), 2e-4 * scale)
        se_scale, se_shape = fit.standard_errors() or ((), ())
        self.assertEqual(len(se_scale), 2)
        self.assertEqual(len(se_shape), 2)
        for j in range(2):
            self.assertAlmostEqual(
                se_scale[j], math.sqrt(want[1 + j][1 + j]), delta=1e-3
            )
            self.assertAlmostEqual(
                se_shape[j], math.sqrt(want[4 + j][4 + j]), delta=1e-2
            )

    def test_partial_hold_keeps_scores_zero_and_loglik_below_full(self) -> None:
        """Holding one shape coefficient leaves zero scores and a lower maximum."""
        recs, zs, ws = shape_data(35, 250)
        full = fit_shape_covariate_weibull(recs, zs, ws)
        part = fit_shape_covariate_weibull(recs, zs, ws, fixed_shape=[None, 0.0])
        self.assertEqual(part.free_shape, (True, False))
        self.assertEqual(part.shape_coefficients[1], 0.0)
        self.assertLess(part.gradient_norm, 1e-7)
        self.assertLessEqual(part.loglik, full.loglik + 1e-10)
        lr = 2.0 * (full.loglik - part.loglik)
        self.assertGreaterEqual(lr, 0.0)
        assert part.covariance is not None
        self.assertEqual(part.covariance[5][5], 0.0)
        # the held shape effect is the true zero: the statistic is small, and the
        # true shape effect of the first covariate is clearly non-zero
        self.assertLess(lr, 10.0)
        zero_first = fit_shape_covariate_weibull(recs, zs, ws, fixed_shape=[0.0, None])
        self.assertGreater(2.0 * (full.loglik - zero_first.loglik), 3.0)

    def test_shape_and_survival_follow_the_model(self) -> None:
        """Scale, shape and survival of a profile follow the coefficients."""
        recs, zs, ws = shape_data(36, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        z, w = (0.5, 1.0), (1.0, -0.3)
        eta_z = fit.eta * math.exp(
            fit.scale_coefficients[0] * 0.5 + fit.scale_coefficients[1]
        )
        beta_w = fit.beta * math.exp(
            fit.shape_coefficients[0] - 0.3 * fit.shape_coefficients[1]
        )
        self.assertAlmostEqual(fit.scale(z), eta_z, places=12)
        self.assertAlmostEqual(fit.shape(w), beta_w, places=12)
        self.assertAlmostEqual(
            fit.survival(1.7, z, w), math.exp(-((1.7 / eta_z) ** beta_w)), places=14
        )
        self.assertEqual(fit.survival(0.0, z, w), 1.0)
        self.assertEqual(fit.parameters()[0], math.log(fit.eta))
        with self.assertRaises(ValueError):
            fit.survival(-1.0, z, w)
        with self.assertRaises(ValueError):
            fit.scale((1.0,))
        with self.assertRaises(ValueError):
            fit.shape((1.0, 2.0, 3.0))

    def test_constant_shape_covariate_has_no_covariance(self) -> None:
        """A shape covariate equal to a constant is collinear with the intercept."""
        recs, _, _ = shape_data(37, 100)
        fit = fit_shape_covariate_weibull(recs, None, [(1.0,)] * len(recs))
        self.assertIsNone(fit.covariance)
        self.assertIsNone(fit.standard_errors())

    def test_seeded_bias_and_coverage(self) -> None:
        """Seeded study: bias within 4 MCSE and the Wald coverage near 95 %."""
        n_sets, n = 16, 150
        truth = [TRUTH_MU, TRUTH_GAMMA, -0.4, TRUTH_RHO, TRUTH_DELTA, 0.0]
        errs: list[list[float]] = [[] for _ in range(6)]
        hits = [0] * 6
        for s in range(n_sets):
            recs, zs, ws = shape_data(2000 + s, n)
            fit = fit_shape_covariate_weibull(recs, zs, ws)
            assert fit.covariance is not None
            est = full_theta(fit)
            for i in range(6):
                errs[i].append(est[i] - truth[i])
                se = math.sqrt(fit.covariance[i][i])
                if abs(est[i] - truth[i]) <= 1.959964 * se:
                    hits[i] += 1
        for i in range(6):
            mean = sum(errs[i]) / n_sets
            var = sum((e - mean) ** 2 for e in errs[i]) / (n_sets - 1)
            self.assertLess(abs(mean), 4.0 * math.sqrt(var / n_sets))
            self.assertLess(math.sqrt(var), 0.45)
        # 96 intervals: standard error of the pooled coverage near 0.025
        self.assertGreater(sum(hits) / (6 * n_sets), 0.84)
        for h in hits:
            self.assertGreater(h / n_sets, 0.6)


def exhaustive_minimum(
    eta: float, beta: float, costs: AgeReplacementCosts
) -> tuple[float, float]:
    """Return the age that minimizes the cost rate by an exhaustive scan.

    Args:
        eta: Weibull scale.
        beta: Weibull shape.
        costs: The costs and downtimes.

    Returns:
        ``(age, rate)`` from 3000 log-spaced ages in ``[1e-3 eta, 20 eta]``
        refined by a golden-section search on the neighbouring interval.

    References:
        [EQ-MEAS-TRC-043]. The rate is that of the existing cost-rate function.

    """
    n = 3000
    lo, hi = math.log(1e-3 * eta), math.log(20.0 * eta)
    ages = [math.exp(lo + (hi - lo) * i / (n - 1)) for i in range(n)]
    rates = [age_replacement_cost_rate(a, eta, beta, costs) for a in ages]
    i = min(range(n), key=lambda k: rates[k])
    a, b = ages[max(i - 1, 0)], ages[min(i + 1, n - 1)]
    g = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(80):
        c = b - g * (b - a)
        d = a + g * (b - a)
        if age_replacement_cost_rate(c, eta, beta, costs) < age_replacement_cost_rate(
            d, eta, beta, costs
        ):
            b = d
        else:
            a = c
    age = 0.5 * (a + b)
    return age, age_replacement_cost_rate(age, eta, beta, costs)


def implicit_gradient(
    mu: float, rho: float, costs: AgeReplacementCosts, age: float
) -> tuple[list[float], list[float]]:
    """Return gradients of the optimal age and rate by the implicit function theorem.

    Args:
        mu: Log scale.
        rho: Log shape.
        costs: The costs and downtimes.
        age: The optimal age at ``(mu, rho)``.

    Returns:
        ``(d age, d rate)`` with respect to ``(mu, rho)``: the age from
        ``-G_theta / G_T`` for the stationarity numerator ``G`` of the policy
        and the rate from the partial derivative of the cost rate at the
        optimal age (envelope theorem).

    References:
        [EQ-MEAS-TRC-083]. Differences of ``G`` and of the cost rate.

    """
    h = 1e-5

    def g(t: float, m: float, r: float) -> float:
        """Return the stationarity numerator of the policy.

        Args:
            t: Age.
            m: Log scale.
            r: Log shape.

        Returns:
            ``G(T)`` of the existing policy.

        References:
            [EQ-MEAS-TRC-044].

        """
        return _stationary(t, math.exp(m), math.exp(r), costs)

    def c(t: float, m: float, r: float) -> float:
        """Return the cost rate.

        Args:
            t: Age.
            m: Log scale.
            r: Log shape.

        Returns:
            The cost rate at the age.

        References:
            [EQ-MEAS-TRC-043].

        """
        return age_replacement_cost_rate(t, math.exp(m), math.exp(r), costs)

    g_t = (g(age * (1 + h), mu, rho) - g(age * (1 - h), mu, rho)) / (2.0 * h * age)
    g_m = (g(age, mu + h, rho) - g(age, mu - h, rho)) / (2.0 * h)
    g_r = (g(age, mu, rho + h) - g(age, mu, rho - h)) / (2.0 * h)
    c_m = (c(age, mu + h, rho) - c(age, mu - h, rho)) / (2.0 * h)
    c_r = (c(age, mu, rho + h) - c(age, mu, rho - h)) / (2.0 * h)
    return [-g_m / g_t, -g_r / g_t], [c_m, c_r]


COSTS = AgeReplacementCosts(1.0, 5.0, 0.1, 0.2, 2.0)


class CovariateReplacementTests(unittest.TestCase):
    """Age replacement by covariate profile."""

    def test_profile_age_equals_existing_policy(self) -> None:
        """The age of a profile is that of the existing policy for its law."""
        recs, zs, ws = shape_data(41, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        for z, w in [
            ((0.0, 0.0), (0.0, 0.0)),
            ((1.0, 1.0), (1.0, 0.5)),
            ((-1.0, 0.0), (0.0, -1.0)),
        ]:
            got = covariate_replacement_age(fit, z, w, COSTS)
            want = optimal_replacement_age(fit.scale(z), fit.shape(w), COSTS)
            self.assertEqual(got.policy, want)
            self.assertLess(abs(got.age - want.age), 1e-12 * want.age)
            self.assertLess(abs(got.cost_rate - want.cost_rate), 1e-12 * want.cost_rate)
            self.assertLess(abs(got.scale - fit.scale(z)), 1e-12 * got.scale)

    def test_model_without_covariates_equals_existing_result(self) -> None:
        """A fit without covariates gives the age of the common fit."""
        recs, _, _ = shape_data(42, 200)
        fit = fit_shape_covariate_weibull(recs, None, None)
        base = fit_interval_weibull(recs)
        got = covariate_replacement_age(fit, (), (), COSTS)
        want = optimal_replacement_age(base.eta, base.beta, COSTS)
        self.assertLess(abs(got.age - want.age), 1e-12 * want.age)
        self.assertLess(abs(got.cost_rate - want.cost_rate), 1e-12 * want.cost_rate)
        # standard error from the covariance of the common fit
        assert base.covariance is not None
        grad, _ = implicit_gradient(
            math.log(base.eta), math.log(base.beta), COSTS, want.age
        )
        var = sum(
            grad[i] * base.covariance[i][j] * grad[j]
            for i in range(2)
            for j in range(2)
        )
        assert got.age_se is not None
        self.assertLess(abs(got.age_se - math.sqrt(var)), 1e-5 * math.sqrt(var))

    def test_age_is_not_above_an_exhaustive_scan(self) -> None:
        """No age of a fine scan beats the optimal age of a profile."""
        recs, zs, ws = shape_data(43, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        for z, w in [
            ((0.0, 0.0), (0.0, 0.0)),
            ((1.0, 1.0), (1.0, 0.5)),
            ((-1.0, 0.0), (0.0, -1.0)),
        ]:
            got = covariate_replacement_age(fit, z, w, COSTS)
            age, rate = exhaustive_minimum(fit.scale(z), fit.shape(w), COSTS)
            self.assertTrue(got.policy.finite_minimum)
            self.assertLessEqual(got.cost_rate, rate + 1e-13)
            self.assertLess(abs(got.age - age), 1e-5 * age)

    def test_standard_errors_equal_the_implicit_function_route(self) -> None:
        """First-order standard errors equal those from the stationarity condition."""
        recs, zs, ws = shape_data(44, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        assert fit.covariance is not None
        cov = fit.covariance
        for z, w in [
            ((0.0, 0.0), (0.0, 0.0)),
            ((1.0, 1.0), (1.0, 0.5)),
            ((-1.0, 0.0), (0.0, -1.0)),
        ]:
            got = covariate_replacement_age(fit, z, w, COSTS)
            a = [1.0, *z, 0.0, 0.0, 0.0]
            b = [0.0, 0.0, 0.0, 1.0, *w]
            sig = [
                [
                    sum(u[i] * cov[i][j] * v[j] for i in range(6) for j in range(6))
                    for v in (a, b)
                ]
                for u in (a, b)
            ]
            d_age, d_rate = implicit_gradient(
                math.log(got.scale), math.log(got.shape), COSTS, got.age
            )
            for grad, value in [(d_age, got.age_se), (d_rate, got.cost_rate_se)]:
                var = sum(
                    grad[i] * sig[i][j] * grad[j] for i in range(2) for j in range(2)
                )
                assert value is not None
                self.assertLess(abs(value - math.sqrt(var)), 2e-5 * math.sqrt(var))

    def test_many_profiles_and_infinite_and_capped_ages(self) -> None:
        """Several profiles in one call; no failure cost and a cap are handled."""
        recs, zs, ws = shape_data(45, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        profiles = [((0.0, 0.0), (0.0, 0.0)), ((1.0, 0.0), (1.0, 0.0))]
        both = covariate_replacement_ages(fit, profiles, COSTS)
        self.assertEqual(len(both), 2)
        self.assertLess(both[1].age, both[0].age * 2.0)
        # a profile with a shape below one and no failure cost is run to failure
        flat = AgeReplacementCosts(1.0)
        low = covariate_replacement_age(fit, (0.0, 0.0), (-10.0, 0.0), flat)
        self.assertLess(low.shape, 1.0)
        self.assertFalse(low.policy.finite_minimum)
        self.assertEqual(low.age, math.inf)
        self.assertIsNone(low.age_se)
        self.assertIsNotNone(low.cost_rate_se)
        capped = covariate_replacement_age(
            fit, (0.0, 0.0), (0.0, 0.0), COSTS, max_age=0.2
        )
        self.assertTrue(capped.policy.capped)
        self.assertEqual(capped.age, 0.2)
        self.assertEqual(capped.age_se, 0.0)
        assert capped.cost_rate_se is not None
        self.assertGreater(capped.cost_rate_se, 0.0)
        with self.assertRaises(ValueError):
            covariate_replacement_age(fit, (0.0,), (0.0, 0.0), COSTS)
        with self.assertRaises(ValueError):
            covariate_replacement_age(fit, (0.0, 0.0), (math.nan, 0.0), COSTS)
        with self.assertRaises(ValueError):
            covariate_replacement_age(fit, (0.0, 0.0), (0.0, 0.0), COSTS, max_age=-1.0)

    def test_missing_covariance_gives_no_standard_errors(self) -> None:
        """A fit without covariance gives the age and no standard error."""
        recs, _, _ = shape_data(46, 100)
        fit = fit_shape_covariate_weibull(recs, None, [(1.0,)] * len(recs))
        got = covariate_replacement_age(fit, (), (0.5,), COSTS)
        self.assertIsNone(got.age_se)
        self.assertIsNone(got.cost_rate_se)
        want = optimal_replacement_age(fit.scale(()), fit.shape((0.5,)), COSTS)
        self.assertLess(abs(got.age - want.age), 1e-12 * want.age)

    def test_seeded_refits_match_the_first_order_spread(self) -> None:
        """The spread of the optimal age over refits matches its standard error."""
        n_sets, n_se, n = 24, 4, 150
        profile = ((0.5, 1.0), (1.0, 0.0))
        eta = math.exp(TRUTH_MU + TRUTH_GAMMA * 0.5 - 0.4)
        beta = math.exp(TRUTH_RHO + TRUTH_DELTA)
        true_age = optimal_replacement_age(eta, beta, COSTS).age
        ages: list[float] = []
        ses: list[float] = []
        for s in range(n_sets):
            recs, zs, ws = shape_data(3000 + s, n)
            fit = fit_shape_covariate_weibull(recs, zs, ws)
            if s < n_se:
                got = covariate_replacement_age(fit, *profile, COSTS)
                assert got.age_se is not None
                ages.append(got.age)
                ses.append(got.age_se)
            else:
                ages.append(
                    optimal_replacement_age(
                        fit.scale(profile[0]), fit.shape(profile[1]), COSTS
                    ).age
                )
        mean = sum(ages) / n_sets
        sd = math.sqrt(sum((a - mean) ** 2 for a in ages) / (n_sets - 1))
        mean_se = math.sqrt(sum(s * s for s in ses) / n_se)
        covered = sum(1 for a in ages if abs(a - true_age) <= 1.959964 * mean_se)
        self.assertLess(abs(mean - true_age), 4.0 * sd / math.sqrt(n_sets))
        self.assertLess(abs(mean_se / sd - 1.0), 0.4)
        self.assertGreater(covered / n_sets, 0.8)

    def test_cost_rate_by_renewal_simulation(self) -> None:
        """A seeded renewal simulation agrees with the cost rate of a profile."""
        recs, zs, ws = shape_data(47, 150)
        fit = fit_shape_covariate_weibull(recs, zs, ws)
        for k, (z, w) in enumerate(
            [((0.0, 0.0), (0.0, 0.0)), ((1.0, 1.0), (1.0, 0.5))]
        ):
            got = covariate_replacement_age(fit, z, w, COSTS)
            sim = simulate_age_replacement(
                got.age, got.scale, got.shape, COSTS, n_cycles=80000, seed=900 + k
            )
            self.assertLess(
                abs(sim.cost_rate - got.cost_rate), 4.0 * sim.standard_error
            )


if __name__ == "__main__":
    unittest.main()
