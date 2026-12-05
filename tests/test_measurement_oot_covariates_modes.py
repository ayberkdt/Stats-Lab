"""Tests for covariates and several failure modes of interval-censored records.

The roadmap catalogue has no fixture for these models, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a
route that does not use the code under test: the survival function written
out record by record, the interval-censored fit of
``oot_interval_brownian`` on rescaled data (a covariate effect held at a
value is a rescaling of the times), the right-censored fit of
``oot_survival`` for exact times, central and second differences of the
public log-likelihoods, a Nelder-Mead maximization, a tanh-sinh quadrature
of the hazard times the survival function in the original time, the closed
form of the cumulative incidence for a common shape and the sum of the
incidences against ``1 - S``. Simulations are only compared within a stated
number of Monte Carlo standard errors and are never expected values.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-022], [EQ-MEAS-TRC-030],
    [EQ-MEAS-TRC-050], [EQ-MEAS-TRC-051], [EQ-MEAS-TRC-052].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable

from uncertis.measurement import (
    IntervalOotRecord,
    ModeRecord,
    OotRecord,
    competing_loglikelihood,
    covariate_weibull_loglikelihood,
    fit_competing_weibull,
    fit_covariate_weibull,
    fit_interval_weibull,
    fit_weibull_oot,
    interval_weibull_loglikelihood,
    mode_cumulative_incidence,
)
from uncertis.measurement.traceability.oot_covariates_modes import (
    _competing_eval,
    _group_modes,
    _maximize,
)
from uncertis.numerics import integrate
from uncertis.numerics.linalg import inverse_spd
from uncertis.numerics.optimize import minimize_nelder_mead

CHECKS = [0.5 * k for k in range(1, 7)]


def weibull_draw(rng: random.Random, eta: float, beta: float) -> float:
    """Return one Weibull variate by inversion.

    Args:
        rng: Random source.
        eta: Scale.
        beta: Shape.

    Returns:
        ``eta (-log U)^(1/beta)``.

    References:
        [EQ-MEAS-TRC-050]. Inversion of ``S(t) = exp(-(t/eta)^beta)``.

    """
    return eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)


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


def aft_data(
    seed: int, n: int, mu: float, gamma: tuple[float, float], beta: float
) -> tuple[list[IntervalOotRecord], list[tuple[float, float]]]:
    """Return seeded interval records with a continuous and a binary covariate.

    Args:
        seed: Seed of the random source.
        n: Number of instruments.
        mu: Log scale at zero covariates.
        gamma: Coefficients of the two covariates.
        beta: Shape.

    Returns:
        Records on the fixed checks and the covariate pairs.

    References:
        [EQ-MEAS-TRC-050].

    """
    rng = random.Random(seed)
    recs: list[IntervalOotRecord] = []
    zs: list[tuple[float, float]] = []
    for _ in range(n):
        z = (rng.gauss(0.0, 1.0), float(rng.random() < 0.5))
        eta = math.exp(mu + gamma[0] * z[0] + gamma[1] * z[1])
        lo, hi = interval_of(weibull_draw(rng, eta, beta))
        recs.append(IntervalOotRecord(lo, hi))
        zs.append(z)
    return recs, zs


def mixed_aft() -> tuple[list[IntervalOotRecord], list[tuple[float, float]]]:
    """Return a small record set of every kind with two covariates.

    Returns:
        Exact, interval, left-censored and right-censored records and one
        covariate pair for each.

    References:
        [EQ-MEAS-TRC-050].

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
    return recs, zs


def direct_aft_loglik(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    eta: float,
    beta: float,
    gamma: tuple[float, float],
) -> float:
    """Return the AFT log-likelihood written out from the survival function.

    Args:
        recs: Interval records.
        zs: Covariate pairs.
        eta: Scale at zero covariates.
        beta: Shape.
        gamma: Coefficients.

    Returns:
        The sum of ``log(S(L) - S(R))``, ``log f`` and ``log S(L)``.

    References:
        [EQ-MEAS-TRC-050]. Recomputed from the definition.

    """
    total = 0.0
    for r, z in zip(recs, zs, strict=True):
        e = eta * math.exp(gamma[0] * z[0] + gamma[1] * z[1])

        def surv(t: float, e: float = e) -> float:
            """Return the survival function of the record.

            Args:
                t: Time.
                e: Scale of the record.

            Returns:
                ``exp(-(t/e)^beta)``.

            References:
                [EQ-MEAS-TRC-050].

            """
            return math.exp(-((t / e) ** beta))

        if r.lower == r.upper:
            t = r.lower
            total += math.log(beta / t * (t / e) ** beta * surv(t))
        elif math.isinf(r.upper):
            total += math.log(surv(r.lower))
        else:
            total += math.log(surv(r.lower) - surv(r.upper))
    return total


def aft_scores_by_differences(
    recs: list[IntervalOotRecord],
    zs: list[tuple[float, float]],
    theta: list[float],
) -> list[float]:
    """Return central differences of the public log-likelihood in ``theta``.

    Args:
        recs: Interval records.
        zs: Covariate pairs.
        theta: ``(mu, gamma_1, gamma_2, rho)``.

    Returns:
        Central differences with step ``1e-6``.

    References:
        [EQ-MEAS-TRC-050].

    """

    def ell(t: list[float]) -> float:
        """Return the public log-likelihood at a parameter vector.

        Args:
            t: ``(mu, gamma_1, gamma_2, rho)``.

        Returns:
            The log-likelihood.

        References:
            [EQ-MEAS-TRC-050].

        """
        return covariate_weibull_loglikelihood(
            recs, zs, math.exp(t[0]), math.exp(t[3]), (t[1], t[2])
        )

    h = 1e-6
    out = []
    for i in range(4):
        up = list(theta)
        dn = list(theta)
        up[i] += h
        dn[i] -= h
        out.append((ell(up) - ell(dn)) / (2.0 * h))
    return out


def aft_seeded_study(
    n_sets: int, n: int
) -> tuple[list[float], list[float], list[float], tuple[float, float]]:
    """Return errors and Wald coverage of a seeded AFT study.

    Args:
        n_sets: Number of data sets.
        n: Instruments per data set.

    Returns:
        Errors of ``log eta``, of the first coefficient and of ``log beta``
        over the data sets, and the coverage fractions of the 95 % Wald
        intervals of the two coefficients.

    References:
        [EQ-MEAS-TRC-050].

    """
    e_mu: list[float] = []
    e_g: list[float] = []
    e_rho: list[float] = []
    hit = [0, 0]
    truth = (0.3, -0.4)
    for s in range(n_sets):
        recs, zs = aft_data(1000 + s, n, math.log(2.0), truth, 1.6)
        fit = fit_covariate_weibull(recs, zs)
        e_mu.append(math.log(fit.eta) - math.log(2.0))
        e_g.append(fit.coefficients[0] - truth[0])
        e_rho.append(math.log(fit.beta) - math.log(1.6))
        se = fit.standard_errors()
        assert se is not None
        for j in range(2):
            if abs(fit.coefficients[j] - truth[j]) <= 1.959964 * se[j]:
                hit[j] += 1
    return e_mu, e_g, e_rho, (hit[0] / n_sets, hit[1] / n_sets)


class CovariateWeibullTests(unittest.TestCase):
    """Accelerated-failure-time Weibull with interval-censored records."""

    def test_loglik_equals_survival_function_written_out(self) -> None:
        """Log-likelihood equals the sum of log probabilities per record."""
        recs, zs = mixed_aft()
        for eta, beta, gam in [
            (2.0, 1.8, (0.3, -0.4)),
            (1.1, 0.8, (-0.5, 0.9)),
            (4.0, 3.2, (0.0, 0.2)),
        ]:
            got = covariate_weibull_loglikelihood(recs, zs, eta, beta, gam)
            want = direct_aft_loglik(recs, zs, eta, beta, gam)
            self.assertLess(abs(got - want), 1e-12 * (1.0 + abs(want)))

    def test_zero_coefficients_equal_interval_loglik(self) -> None:
        """With every coefficient zero the likelihood is the common-law one."""
        recs, zs = mixed_aft()
        for eta, beta in [(2.0, 1.8), (0.9, 0.7), (3.5, 2.6)]:
            got = covariate_weibull_loglikelihood(recs, zs, eta, beta, (0.0, 0.0))
            want = interval_weibull_loglikelihood(recs, eta, beta)
            self.assertLess(abs(got - want), 1e-13 * (1.0 + abs(want)))

    def test_scores_equal_central_differences(self) -> None:
        """Analytic scores equal central differences of the likelihood."""
        from uncertis.measurement.traceability.oot_covariates_modes import (
            _aft_eval,
            _prepare,
        )

        recs, zs = mixed_aft()
        bounds, z = _prepare(recs, zs)
        for theta in [
            [math.log(2.0), 0.3, -0.4, math.log(1.8)],
            [math.log(1.1), -0.5, 0.9, math.log(0.8)],
            [math.log(4.0), 0.0, 0.2, math.log(3.2)],
        ]:
            analytic = _aft_eval(bounds, z, theta)[1]
            numeric = aft_scores_by_differences(recs, zs, theta)
            for a, b in zip(analytic, numeric, strict=True):
                self.assertLess(abs(a - b), 2e-7 * (1.0 + abs(b)))

    def test_coefficients_held_at_zero_equal_interval_fit(self) -> None:
        """With every coefficient held at zero the fit is the common-law fit."""
        recs, zs = aft_data(11, 200, math.log(2.0), (0.3, -0.4), 1.6)
        held = fit_covariate_weibull(recs, zs, fixed=[0.0, 0.0])
        base = fit_interval_weibull(recs)
        self.assertTrue(held.converged)
        self.assertLess(abs(held.eta - base.eta), 1e-9 * base.eta)
        self.assertLess(abs(held.beta - base.beta), 1e-9 * base.beta)
        self.assertLess(abs(held.loglik - base.loglik), 1e-9 * abs(base.loglik))
        self.assertEqual(held.free, (False, False))

    def test_held_coefficients_equal_fit_of_rescaled_times(self) -> None:
        """Holding gamma equals the common-law fit of times divided by exp(z gamma)."""
        recs, zs = aft_data(12, 200, math.log(2.0), (0.3, -0.4), 1.6)
        gam = (0.35, -0.2)
        held = fit_covariate_weibull(recs, zs, fixed=list(gam))
        scaled = [
            IntervalOotRecord(
                r.lower * math.exp(-(gam[0] * z[0] + gam[1] * z[1])),
                r.upper * math.exp(-(gam[0] * z[0] + gam[1] * z[1])),
            )
            for r, z in zip(recs, zs, strict=True)
        ]
        base = fit_interval_weibull(scaled)
        self.assertLess(abs(held.eta - base.eta), 1e-8 * base.eta)
        self.assertLess(abs(held.beta - base.beta), 1e-8 * base.beta)
        # the rescaled likelihood differs by the Jacobian only for exact times
        # and there are none here, so the log-likelihoods are equal
        self.assertLess(abs(held.loglik - base.loglik), 1e-8 * abs(base.loglik))

    def test_exact_times_equal_right_censored_fit_after_rescaling(self) -> None:
        """For exact and censored records the held fit equals fit_weibull_oot."""
        rng = random.Random(21)
        recs: list[IntervalOotRecord] = []
        zs: list[tuple[float]] = []
        gam = 0.45
        for _ in range(80):
            z = rng.gauss(0.0, 1.0)
            t = weibull_draw(rng, 2.0 * math.exp(gam * z), 1.5)
            if t < 3.0:
                recs.append(IntervalOotRecord(t, t))
            else:
                recs.append(IntervalOotRecord(3.0, math.inf))
            zs.append((z,))
        held = fit_covariate_weibull(recs, zs, fixed=[gam])
        proxy = [
            OotRecord(
                (r.lower if r.lower == r.upper else r.lower) * math.exp(-gam * z[0]),
                r.lower == r.upper,
            )
            for r, z in zip(recs, zs, strict=True)
        ]
        ref = fit_weibull_oot(proxy)
        self.assertLess(abs(held.eta - ref.eta), 1e-8 * ref.eta)
        self.assertLess(abs(held.beta - ref.beta), 1e-8 * ref.beta)
        # exact times pick up the Jacobian -gam z of the rescaling
        jac = -gam * sum(
            z[0] for r, z in zip(recs, zs, strict=True) if r.lower == r.upper
        )
        self.assertLess(abs(held.loglik - (ref.loglik + jac)), 1e-8 * abs(ref.loglik))

    def test_fit_is_a_maximum_and_matches_nelder_mead(self) -> None:
        """No point of an independent maximization beats the fit."""
        recs, zs = aft_data(13, 150, math.log(2.0), (0.3, -0.4), 1.6)
        fit = fit_covariate_weibull(recs, zs)

        def neg(t: list[float]) -> float:
            """Return minus the log-likelihood.

            Args:
                t: ``(mu, gamma_1, gamma_2, rho)``.

            Returns:
                Minus the public log-likelihood.

            References:
                [EQ-MEAS-TRC-050].

            """
            return -covariate_weibull_loglikelihood(
                recs, zs, math.exp(t[0]), math.exp(t[3]), (t[1], t[2])
            )

        start = [
            math.log(fit.eta) + 0.05,
            fit.coefficients[0] - 0.05,
            fit.coefficients[1] + 0.05,
            math.log(fit.beta) - 0.05,
        ]
        res = minimize_nelder_mead(neg, start, tolerance=1e-14, max_evaluations=40000)
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        self.assertLess(abs(fit.loglik + res.value), 1e-8)
        self.assertLess(abs(res.x[1] - fit.coefficients[0]), 2e-4)
        self.assertLess(abs(res.x[2] - fit.coefficients[1]), 2e-4)
        self.assertLess(fit.gradient_norm, 1e-7)

    def test_covariance_equals_second_differences(self) -> None:
        """The inverse observed information equals the inverse of second differences."""
        recs, zs = aft_data(14, 150, math.log(2.0), (0.3, -0.4), 1.6)
        fit = fit_covariate_weibull(recs, zs)
        assert fit.covariance is not None
        theta = [
            math.log(fit.eta),
            fit.coefficients[0],
            fit.coefficients[1],
            math.log(fit.beta),
        ]

        def ell(t: list[float]) -> float:
            """Return the public log-likelihood.

            Args:
                t: ``(mu, gamma_1, gamma_2, rho)``.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-050].

            """
            return covariate_weibull_loglikelihood(
                recs, zs, math.exp(t[0]), math.exp(t[3]), (t[1], t[2])
            )

        h = 1e-3
        info = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):

                def at(si: float, sj: float, i: int = i, j: int = j) -> float:
                    """Return the likelihood at a shifted point.

                    Args:
                        si: Shift of parameter ``i`` in steps.
                        sj: Shift of parameter ``j`` in steps.
                        i: First parameter index.
                        j: Second parameter index.

                    Returns:
                        The log-likelihood.

                    References:
                        [EQ-MEAS-TRC-050].

                    """
                    t = list(theta)
                    t[i] += si * h
                    t[j] += sj * h
                    return ell(t)

                info[i][j] = -(at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (
                    4.0 * h * h
                )
        want = inverse_spd(tuple(tuple(r) for r in info))
        for i in range(4):
            for j in range(4):
                scale = math.sqrt(want[i][i] * want[j][j])
                self.assertLess(abs(fit.covariance[i][j] - want[i][j]), 2e-4 * scale)

    def test_partial_hold_keeps_scores_zero_and_loglik_below_full(self) -> None:
        """Holding one coefficient leaves zero scores and a lower maximum."""
        recs, zs = aft_data(15, 200, math.log(2.0), (0.3, -0.4), 1.6)
        full = fit_covariate_weibull(recs, zs)
        part = fit_covariate_weibull(recs, zs, fixed=[None, 0.0])
        self.assertEqual(part.free, (True, False))
        self.assertEqual(part.coefficients[1], 0.0)
        self.assertLess(part.gradient_norm, 1e-7)
        self.assertLessEqual(part.loglik, full.loglik + 1e-10)
        lr = 2.0 * (full.loglik - part.loglik)
        self.assertGreater(lr, 0.0)
        se = full.standard_errors()
        assert se is not None
        # Wald and likelihood-ratio statistics of the held effect are close
        wald = (full.coefficients[1] / se[1]) ** 2
        self.assertLess(abs(wald - lr), 0.35 * max(wald, lr))
        assert part.covariance is not None
        self.assertEqual(part.covariance[2][2], 0.0)

    def test_scale_survival_and_validation(self) -> None:
        """Scale and survival follow the model and bad inputs are refused."""
        recs, zs = aft_data(16, 120, math.log(2.0), (0.3, -0.4), 1.6)
        fit = fit_covariate_weibull(recs, zs)
        z = (0.5, 1.0)
        eta_z = fit.eta * math.exp(fit.coefficients[0] * 0.5 + fit.coefficients[1])
        self.assertAlmostEqual(fit.scale(z), eta_z, places=12)
        self.assertAlmostEqual(
            fit.survival(1.7, z), math.exp(-((1.7 / eta_z) ** fit.beta)), places=14
        )
        self.assertEqual(fit.survival(0.0, z), 1.0)
        with self.assertRaises(ValueError):
            fit.survival(-1.0, z)
        with self.assertRaises(ValueError):
            fit.scale((1.0,))
        with self.assertRaises(ValueError):
            fit_covariate_weibull(recs, zs[:-1])
        with self.assertRaises(ValueError):
            fit_covariate_weibull(recs, [(1.0,)] * len(recs), fixed=[0.0, 0.0])
        with self.assertRaises(ValueError):
            fit_covariate_weibull([], [])
        with self.assertRaises(ValueError):
            fit_covariate_weibull(
                [IntervalOotRecord(1.0, math.inf)] * 3, [(0.0,), (1.0,), (2.0,)]
            )
        with self.assertRaises(ValueError):
            fit_covariate_weibull(
                recs, [(1.0,), (1.0, 2.0)] + [(1.0,)] * (len(recs) - 2)
            )
        with self.assertRaises(ValueError):
            covariate_weibull_loglikelihood(recs, zs, 2.0, 1.5, (0.1,))

    def test_collinear_covariates_have_no_covariance(self) -> None:
        """A covariate equal to a constant is collinear with the intercept."""
        recs, _ = aft_data(17, 100, math.log(2.0), (0.3, -0.4), 1.6)
        fit = fit_covariate_weibull(recs, [(1.0,)] * len(recs))
        self.assertIsNone(fit.covariance)

    def test_seeded_bias_and_coverage(self) -> None:
        """Seeded study: bias within 4 MCSE and the Wald coverage near 95 %."""
        n_sets, n = 100, 120
        e_mu, e_g, e_rho, cover = aft_seeded_study(n_sets, n)
        for errs, spread_max in [(e_mu, 0.2), (e_g, 0.2), (e_rho, 0.2)]:
            mean = sum(errs) / n_sets
            var = sum((e - mean) ** 2 for e in errs) / (n_sets - 1)
            mcse = math.sqrt(var / n_sets)
            self.assertLess(abs(mean), 4.0 * mcse)
            self.assertLess(math.sqrt(var), spread_max)
        for c in cover:
            self.assertGreater(c, 0.89)
            self.assertLess(c, 0.995)


# ------------------------------------------------------------ failure modes


def mode_data(
    seed: int, n: int, etas: list[float], betas: list[float]
) -> list[ModeRecord]:
    """Return seeded mode records from independent latent Weibull times.

    Args:
        seed: Seed of the random source.
        n: Number of instruments.
        etas: Scale of each mode.
        betas: Shape of each mode.

    Returns:
        Records on the fixed checks that name the mode at the first
        out-of-tolerance check.

    References:
        [EQ-MEAS-TRC-051]. The instrument goes out of tolerance at the
        smallest latent time.

    """
    rng = random.Random(seed)
    out: list[ModeRecord] = []
    for _ in range(n):
        xs = [weibull_draw(rng, e, b) for e, b in zip(etas, betas, strict=True)]
        t = min(xs)
        lo, hi = interval_of(t)
        out.append(ModeRecord(lo, hi, None if math.isinf(hi) else xs.index(t)))
    return out


def hazard_times_survival(
    m: int, etas: list[float], betas: list[float]
) -> Callable[[float], float]:
    """Return the function ``h_m(s) S(s)`` of independent Weibull modes.

    Args:
        m: Mode index.
        etas: Scales.
        betas: Shapes.

    Returns:
        A function of the time.

    References:
        [EQ-MEAS-TRC-052]. Recomputed from the definition.

    """

    def f(s: float) -> float:
        """Return ``h_m(s) S(s)``.

        Args:
            s: Positive time.

        Returns:
            The cause-specific density.

        References:
            [EQ-MEAS-TRC-052].

        """
        h = betas[m] / s * (s / etas[m]) ** betas[m]
        big_h = sum((s / e) ** b for e, b in zip(etas, betas, strict=True))
        return h * math.exp(-big_h)

    return f


def quad(m: int, lo: float, hi: float, etas: list[float], betas: list[float]) -> float:
    """Return ``integral_lo^hi h_m S ds`` by tanh-sinh quadrature.

    Args:
        m: Mode index.
        lo: Lower limit.
        hi: Upper limit.
        etas: Scales.
        betas: Shapes.

    Returns:
        The integral in the original time.

    References:
        [EQ-MEAS-TRC-052]. Independent of the Gauss-Legendre rule in log time.

    """
    f = hazard_times_survival(m, etas, betas)
    return integrate(f, lo, hi, method="double-exponential", rel_tol=1e-13).value


def mixed_modes() -> list[ModeRecord]:
    """Return a small record set of every kind with two modes.

    Returns:
        Exact and interval records with known and unknown mode and
        right-censored records.

    References:
        [EQ-MEAS-TRC-051].

    """
    return [
        ModeRecord(0.0, 0.5, 0),
        ModeRecord(0.5, 1.0, 1),
        ModeRecord(1.0, 1.5, None),
        ModeRecord(2.0, math.inf),
        ModeRecord(1.3, 1.3, 0),
        ModeRecord(0.8, 0.8, None),
        ModeRecord(0.0, 0.5, 1),
        ModeRecord(1.5, 2.0, 1),
        ModeRecord(1.5, 2.0, 0),
        ModeRecord(0.0, 1.5, 1),
        ModeRecord(0.9, 0.9, 1),
        ModeRecord(1.0, math.inf),
    ]


class MaximizeStoppingTests(unittest.TestCase):
    """The damped Newton iteration shared by the interval-censored fits."""

    def test_vanishing_step_at_a_wall_is_not_convergence(self) -> None:
        """A step that vanishes against a refused region is not convergence.

        The log-likelihood ``v`` with score 1 is evaluated only for ``v < 1``;
        beyond the wall every evaluation is refused, so the steps shrink to
        nothing while the score stays 1. The flag must be false (it was true
        when a vanishing step alone was taken as convergence).

        References:
            [EQ-MEAS-TRC-050].

        """

        def wall(v: list[float]) -> tuple[float, list[float]]:
            """Return a rising log-likelihood that is refused from 1 on.

            Args:
                v: One parameter.

            Returns:
                ``(v, [1])`` below the wall and ``(-inf, [0])`` from it on.

            References:
                [EQ-MEAS-TRC-050].

            """
            if v[0] < 1.0:
                return v[0], [1.0]
            return -math.inf, [0.0]

        x, _, grad, converged = _maximize(wall, [0.0])
        self.assertFalse(converged)
        self.assertEqual(grad, [1.0])
        self.assertLess(abs(x[0] - 1.0), 1e-9)

    def test_smooth_maximum_is_still_convergence(self) -> None:
        """A quadratic with a maximum at 0.3 converges with a zero score.

        References:
            [EQ-MEAS-TRC-050].

        """

        def quad(v: list[float]) -> tuple[float, list[float]]:
            """Return ``-(v - 0.3)^2`` and its score.

            Args:
                v: One parameter.

            Returns:
                The value and the score.

            References:
                [EQ-MEAS-TRC-050].

            """
            return -((v[0] - 0.3) ** 2), [-2.0 * (v[0] - 0.3)]

        x, _, grad, converged = _maximize(quad, [2.0])
        self.assertTrue(converged)
        self.assertLess(abs(x[0] - 0.3), 1e-9)
        self.assertLess(abs(grad[0]), 1e-6)


class CompetingModesTests(unittest.TestCase):
    """Independent latent Weibull modes with cause-specific interval records."""

    ETAS = [2.0, 3.0]
    BETAS = [1.8, 0.7]

    def test_incidence_equals_quadrature_in_original_time(self) -> None:
        """Cumulative incidence equals the tanh-sinh integral of h S."""
        cases = [
            ([2.0, 3.0], [1.8, 0.7]),
            ([0.8, 5.0], [0.5, 2.5]),
            ([1.0, 1.0], [1.0, 1.0]),
            ([4.0, 2.0, 7.0], [3.0, 1.2, 0.6]),
        ]
        worst = 0.0
        for etas, betas in cases:
            for t in (0.02, 0.7, 2.5, 9.0):
                for m in range(len(etas)):
                    got = mode_cumulative_incidence(m, t, etas, betas)
                    want = quad(m, 0.0, t, etas, betas)
                    worst = max(worst, abs(got - want) / want)
        self.assertLess(worst, 1e-9)

    def test_incidences_sum_to_one_minus_survival(self) -> None:
        """The incidences of all modes add up to 1 - S(t)."""
        for etas, betas in [
            ([2.0, 3.0], [1.8, 0.7]),
            ([4.0, 2.0, 7.0], [3.0, 1.2, 0.6]),
        ]:
            for t in (0.1, 1.0, 3.0, 12.0, 40.0):
                total = sum(
                    mode_cumulative_incidence(m, t, etas, betas)
                    for m in range(len(etas))
                )
                surv = math.exp(
                    -sum((t / e) ** b for e, b in zip(etas, betas, strict=True))
                )
                self.assertLess(abs(total - (1.0 - surv)), 1e-13)

    def test_common_shape_closed_form(self) -> None:
        """For a common shape F_m = (lambda_m / Lambda)(1 - exp(-Lambda t^beta))."""
        for beta in (0.6, 1.0, 2.7):
            etas = [1.5, 2.5, 6.0]
            betas = [beta] * 3
            lam = [e ** (-beta) for e in etas]
            big = sum(lam)
            for t in (0.2, 1.3, 4.0):
                for m in range(3):
                    want = lam[m] / big * (1.0 - math.exp(-big * t**beta))
                    got = mode_cumulative_incidence(m, t, etas, betas)
                    self.assertLess(abs(got - want), 1e-13 * (1.0 + want))

    def test_interval_probabilities_add_up(self) -> None:
        """The mode-known interval probabilities add up to S(L) - S(R)."""
        etas, betas = self.ETAS, self.BETAS
        for lo, hi in [(0.0, 0.5), (0.5, 1.0), (1.5, 3.0), (0.0, 6.0)]:
            parts = [
                competing_loglikelihood([ModeRecord(lo, hi, m)], etas, betas)
                for m in range(2)
            ]
            unknown = competing_loglikelihood([ModeRecord(lo, hi)], etas, betas)

            def surv(t: float) -> float:
                """Return the overall survival function.

                Args:
                    t: Time.

                Returns:
                    ``exp(-H(t))``.

                References:
                    [EQ-MEAS-TRC-052].

                """
                return math.exp(
                    -sum((t / e) ** b for e, b in zip(etas, betas, strict=True))
                )

            self.assertLess(
                abs(math.exp(parts[0]) + math.exp(parts[1]) - (surv(lo) - surv(hi))),
                1e-13,
            )
            self.assertLess(abs(math.exp(unknown) - (surv(lo) - surv(hi))), 1e-13)

    def test_record_likelihoods_equal_quadrature_and_densities(self) -> None:
        """Every record kind equals its definition from the hazards."""
        etas, betas = self.ETAS, self.BETAS

        def h(m: int, s: float) -> float:
            """Return the hazard of one mode.

            Args:
                m: Mode.
                s: Time.

            Returns:
                ``(beta/s)(s/eta)^beta``.

            References:
                [EQ-MEAS-TRC-051].

            """
            return betas[m] / s * (s / etas[m]) ** betas[m]

        def surv(t: float) -> float:
            """Return the overall survival function.

            Args:
                t: Time.

            Returns:
                ``exp(-H(t))``.

            References:
                [EQ-MEAS-TRC-051].

            """
            return math.exp(
                -sum((t / e) ** b for e, b in zip(etas, betas, strict=True))
            )

        def ll(r: ModeRecord) -> float:
            """Return the public log-likelihood of one record.

            Args:
                r: Record.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-051].

            """
            return competing_loglikelihood([r], etas, betas)

        self.assertLess(
            abs(ll(ModeRecord(0.5, 1.0, 1)) - math.log(quad(1, 0.5, 1.0, etas, betas))),
            1e-11,
        )
        self.assertLess(
            abs(ll(ModeRecord(0.0, 0.5, 0)) - math.log(quad(0, 0.0, 0.5, etas, betas))),
            1e-11,
        )
        self.assertLess(
            abs(ll(ModeRecord(1.3, 1.3, 0)) - math.log(h(0, 1.3) * surv(1.3))), 1e-13
        )
        self.assertLess(
            abs(
                ll(ModeRecord(0.8, 0.8)) - math.log((h(0, 0.8) + h(1, 0.8)) * surv(0.8))
            ),
            1e-13,
        )
        self.assertLess(abs(ll(ModeRecord(2.0, math.inf)) - math.log(surv(2.0))), 1e-13)

    def test_scores_equal_central_differences(self) -> None:
        """Analytic scores of every record kind equal central differences."""
        recs = mixed_modes()
        groups = _group_modes(recs, {0: 0, 1: 1})
        for theta in [
            [math.log(2.0), math.log(3.0), math.log(1.8), math.log(0.7)],
            [math.log(1.2), math.log(0.9), math.log(0.8), math.log(2.4)],
            [math.log(5.0), math.log(2.5), math.log(3.1), math.log(1.1)],
        ]:
            analytic = _competing_eval(groups, theta)[1]
            for i in range(4):
                h = 1e-6
                up = list(theta)
                dn = list(theta)
                up[i] += h
                dn[i] -= h
                num = (
                    _competing_eval(groups, up)[0] - _competing_eval(groups, dn)[0]
                ) / (2.0 * h)
                self.assertLess(abs(analytic[i] - num), 5e-7 * (1.0 + abs(num)))

    def test_zero_hazard_mode_equals_single_mode_fit(self) -> None:
        """A mode that no record shows leaves the interval-censored Weibull fit."""
        recs = [r for r in mode_data(31, 250, [2.0, 3.0], [1.8, 1.1]) if r.mode != 1]
        fit = fit_competing_weibull(recs, 2)
        base = fit_interval_weibull([IntervalOotRecord(r.lower, r.upper) for r in recs])
        self.assertTrue(fit.converged)
        self.assertEqual(fit.active, (0,))
        self.assertTrue(math.isinf(fit.etas[1]))
        self.assertTrue(math.isnan(fit.betas[1]))
        self.assertLess(abs(fit.etas[0] - base.eta), 1e-9 * base.eta)
        self.assertLess(abs(fit.betas[0] - base.beta), 1e-9 * base.beta)
        self.assertLess(abs(fit.loglik - base.loglik), 1e-9 * abs(base.loglik))
        # the likelihood itself, at arbitrary parameters, with one hazard at zero
        for eta, beta in [(2.0, 1.8), (0.9, 0.7)]:
            got = competing_loglikelihood(recs, [eta, math.inf], [beta, 1.0])
            want = interval_weibull_loglikelihood(
                [IntervalOotRecord(r.lower, r.upper) for r in recs], eta, beta
            )
            self.assertLess(abs(got - want), 1e-12 * abs(want))
        # the survival and incidence of the fit are those of the single law
        self.assertAlmostEqual(fit.survival(1.4), base.survival(1.4), places=12)
        self.assertAlmostEqual(
            fit.cumulative_incidence(0, 1.4), 1.0 - base.survival(1.4), places=12
        )
        self.assertEqual(fit.cumulative_incidence(1, 1.4), 0.0)
        self.assertEqual(
            competing_loglikelihood(
                [ModeRecord(0.5, 1.0, 1)], [2.0, math.inf], [1.8, 1.0]
            ),
            -math.inf,
        )

    def test_fit_is_a_maximum_and_matches_nelder_mead(self) -> None:
        """No point of an independent maximization beats the fit."""
        recs = mode_data(32, 250, [2.0, 3.0], [1.8, 1.1])
        fit = fit_competing_weibull(recs, 2)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-7)

        def neg(t: list[float]) -> float:
            """Return minus the public log-likelihood.

            Args:
                t: ``(log eta_1, log eta_2, log beta_1, log beta_2)``.

            Returns:
                Minus the log-likelihood.

            References:
                [EQ-MEAS-TRC-051].

            """
            return -competing_loglikelihood(
                recs, [math.exp(t[0]), math.exp(t[1])], [math.exp(t[2]), math.exp(t[3])]
            )

        start = [
            math.log(fit.etas[0]) + 0.05,
            math.log(fit.etas[1]) - 0.05,
            math.log(fit.betas[0]) - 0.05,
            math.log(fit.betas[1]) + 0.05,
        ]
        res = minimize_nelder_mead(neg, start, tolerance=1e-14, max_evaluations=60000)
        self.assertGreaterEqual(fit.loglik, -res.value - 1e-9)
        self.assertLess(abs(fit.loglik + res.value), 1e-8)
        self.assertLess(abs(res.x[0] - math.log(fit.etas[0])), 5e-4)
        self.assertLess(abs(res.x[3] - math.log(fit.betas[1])), 5e-4)
        self.assertEqual(sum(fit.n_events) + fit.n_unknown + fit.n_censored, len(recs))

    def test_covariance_equals_second_differences(self) -> None:
        """The inverse observed information equals the inverse of second differences."""
        recs = mode_data(33, 250, [2.0, 3.0], [1.8, 1.1])
        fit = fit_competing_weibull(recs, 2)
        assert fit.covariance is not None
        theta = [
            math.log(fit.etas[0]),
            math.log(fit.etas[1]),
            math.log(fit.betas[0]),
            math.log(fit.betas[1]),
        ]

        def ell(t: list[float]) -> float:
            """Return the public log-likelihood.

            Args:
                t: ``(log eta_1, log eta_2, log beta_1, log beta_2)``.

            Returns:
                The log-likelihood.

            References:
                [EQ-MEAS-TRC-051].

            """
            return competing_loglikelihood(
                recs, [math.exp(t[0]), math.exp(t[1])], [math.exp(t[2]), math.exp(t[3])]
            )

        h = 1e-3
        info = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):

                def at(si: float, sj: float, i: int = i, j: int = j) -> float:
                    """Return the likelihood at a shifted point.

                    Args:
                        si: Shift of parameter ``i`` in steps.
                        sj: Shift of parameter ``j`` in steps.
                        i: First parameter index.
                        j: Second parameter index.

                    Returns:
                        The log-likelihood.

                    References:
                        [EQ-MEAS-TRC-051].

                    """
                    t = list(theta)
                    t[i] += si * h
                    t[j] += sj * h
                    return ell(t)

                info[i][j] = -(at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (
                    4.0 * h * h
                )
        want = inverse_spd(tuple(tuple(r) for r in info))
        for i in range(4):
            for j in range(4):
                scale = math.sqrt(want[i][i] * want[j][j])
                self.assertLess(abs(fit.covariance[i][j] - want[i][j]), 2e-4 * scale)

    def test_incidence_by_simulation(self) -> None:
        """Seeded latent simulation: the empirical incidence is within 4 MCSE."""
        etas, betas = self.ETAS, self.BETAS
        rng = random.Random(41)
        n = 60000
        draws = []
        for _ in range(n):
            xs = [weibull_draw(rng, e, b) for e, b in zip(etas, betas, strict=True)]
            t = min(xs)
            draws.append((t, xs.index(t)))
        for t in (0.8, 2.0, 5.0):
            for m in range(2):
                p = mode_cumulative_incidence(m, t, etas, betas)
                freq = sum(1 for s, k in draws if s <= t and k == m) / n
                mcse = math.sqrt(p * (1.0 - p) / n)
                self.assertLess(abs(freq - p), 4.0 * mcse)

    def test_seeded_bias_and_incidence_error(self) -> None:
        """Seeded study: log-parameter bias within 4 MCSE, incidence unbiased."""
        etas, betas = [2.0, 3.0], [1.8, 1.1]
        n_sets = 40
        errs: list[list[float]] = [[], [], [], []]
        inc_err: list[float] = []
        truth = mode_cumulative_incidence(0, 2.0, etas, betas)
        for s in range(n_sets):
            fit = fit_competing_weibull(mode_data(2000 + s, 200, etas, betas), 2)
            errs[0].append(math.log(fit.etas[0] / etas[0]))
            errs[1].append(math.log(fit.etas[1] / etas[1]))
            errs[2].append(math.log(fit.betas[0] / betas[0]))
            errs[3].append(math.log(fit.betas[1] / betas[1]))
            inc_err.append(fit.cumulative_incidence(0, 2.0) - truth)
        for e in [*errs, inc_err]:
            mean = sum(e) / n_sets
            var = sum((v - mean) ** 2 for v in e) / (n_sets - 1)
            self.assertLess(abs(mean), 4.0 * math.sqrt(var / n_sets))
            self.assertLess(math.sqrt(var), 0.25)

    def test_validation(self) -> None:
        """Ill-posed records, modes and arguments are refused."""
        with self.assertRaises(ValueError):
            ModeRecord(1.0, math.inf, 0)
        with self.assertRaises(ValueError):
            ModeRecord(0.0, 1.0, -1)
        with self.assertRaises(ValueError):
            ModeRecord(2.0, 1.0, 0)
        with self.assertRaises(ValueError):
            ModeRecord(0.0, math.inf)
        with self.assertRaises(ValueError):
            fit_competing_weibull([], 2)
        with self.assertRaises(ValueError):
            fit_competing_weibull([ModeRecord(0.0, 1.0, 2)], 2)
        with self.assertRaises(ValueError):
            fit_competing_weibull([ModeRecord(1.0, math.inf)] * 3, 2)
        with self.assertRaises(ValueError):
            fit_competing_weibull([ModeRecord(0.0, 1.0, 0)], 0)
        with self.assertRaises(ValueError):
            competing_loglikelihood([ModeRecord(0.0, 1.0, 1)], [2.0], [1.5])
        with self.assertRaises(ValueError):
            mode_cumulative_incidence(2, 1.0, [2.0, 3.0], [1.5, 1.5])
        with self.assertRaises(ValueError):
            mode_cumulative_incidence(0, -1.0, [2.0, 3.0], [1.5, 1.5])
        with self.assertRaises(ValueError):
            mode_cumulative_incidence(0, 1.0, [2.0, -3.0], [1.5, 1.5])
        self.assertEqual(mode_cumulative_incidence(0, 0.0, [2.0], [1.5]), 0.0)
        fit = fit_competing_weibull(mode_data(51, 80, [2.0, 3.0], [1.8, 1.1]), 2)
        with self.assertRaises(ValueError):
            fit.survival(-1.0)


if __name__ == "__main__":
    unittest.main()
