"""Tests for the stacked likelihood-ratio test of multiple imputations.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers this test. The oracles are of four kinds, named in the test
docstrings:

* ``STACK-ALGEBRA``: the statistic recomputed from the determinant identity
  of the stacked normal fit (an independent route to the three maximised
  log-likelihoods), the degrees of freedom of equation (2.15) in its two
  forms, and the p-value recomputed by midpoint-rule integration of the ``F``
  density;
* ``NORMAL-MLE``: the closed-form fits of the worked model against a
  row-by-row log-likelihood, a golden-section search over the common mean, a
  perturbation search and a Nelder-Mead maximisation in a precision
  parametrisation;
* ``IMPUTE-LAW``: seeded moments of the Wishart and of the imputed completed
  data against the closed forms derived in the module;
* ``SIM``: seeded simulations with Monte Carlo standard errors (MCSE), the
  null rejection rates, the power against one alternative and the agreement
  with ``D_3``. Their windows are stated in each docstring together with what
  they would catch.

References:
    [REF-CHAN-MENG-2021], [EQ-MEAS-QC-100] to [EQ-MEAS-QC-104].

"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from collections.abc import Callable, Sequence

from uncertis.core import derive_seed
from uncertis.measurement import (
    CommonMeanFit,
    LikelihoodRatioTest,
    StackedLikelihoodRatioTest,
    common_mean_dimensions,
    fit_common_mean,
    impute_normal_rows,
    likelihood_ratio_d3,
    multivariate_normal_loglik,
    stacked_lr_test,
    stacked_lr_test_from_data,
)
from uncertis.measurement.inference.imputation_stacked_lr import _wishart_precision
from uncertis.numerics.linalg import cholesky, inverse_spd, log_det_spd
from uncertis.numerics.optimize import minimize_nelder_mead
from uncertis.stats.inference import chi_square_sf, f_sf

Rows = Sequence[Sequence[float]]
ALPHA = 0.05


def draw_rows(
    rng: random.Random, n: int, mean: Sequence[float], rho: float, var: float
) -> list[tuple[float, ...]]:
    """Return ``n`` rows from a normal law with an exchangeable covariance."""
    p = len(mean)
    cov = tuple(
        tuple(var * ((1.0 - rho) * (i == j) + rho) for j in range(p)) for i in range(p)
    )
    root = cholesky(cov)
    rows = []
    for _ in range(n):
        z = [rng.gauss(0.0, 1.0) for _ in range(p)]
        rows.append(
            tuple(
                mean[i] + sum(root[i][j] * z[j] for j in range(i + 1)) for i in range(p)
            )
        )
    return rows


def full_loglik(rows: Rows) -> float:
    """Return the maximised full-model log-likelihood of a data set."""
    return fit_common_mean(rows).loglik


def null_loglik(rows: Rows) -> float:
    """Return the maximised common-mean log-likelihood of a data set."""
    return fit_common_mean(rows).null_loglik


def completed_sets(
    rng: random.Random,
    n: int,
    n_obs: int,
    m: int,
    mean: Sequence[float],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Draw a data set, hide its last rows and impute them ``m`` times."""
    full = draw_rows(rng, n, mean, 0.8, 5.0)
    return impute_normal_rows(full[:n_obs], n - n_obs, m, rng.randrange(2**32))


def run_stacked(completed: Sequence[Rows]) -> StackedLikelihoodRatioTest:
    """Run the stacked test of the common-mean hypothesis for two variables."""
    k, h = common_mean_dimensions(2)
    stacked_fit = fit_common_mean([row for data in completed for row in data])
    return stacked_lr_test(
        [full_loglik(data) for data in completed],
        stacked_fit.loglik,
        stacked_fit.null_loglik,
        k,
        h,
    )


def nelder_mead_maxima(rows: Rows) -> tuple[float, float]:
    """Return the full and common-mean maxima of two-column rows by simplex search.

    The parametrisation is ``(mu, L)`` with precision ``L L'``, ``L`` lower
    triangular with a log diagonal, started at the column means and inverse
    standard deviations; the closed forms are not used.
    """
    n = len(rows)
    mean = [math.fsum(r[j] for r in rows) / n for j in range(2)]
    sd = [
        math.sqrt(math.fsum((r[j] - mean[j]) ** 2 for r in rows) / n) for j in range(2)
    ]

    def loglik(mu: Sequence[float], theta: Sequence[float]) -> float:
        lower = ((math.exp(theta[0]), 0.0), (theta[1], math.exp(theta[2])))
        prec = tuple(
            tuple(sum(lower[i][t] * lower[j][t] for t in range(2)) for j in range(2))
            for i in range(2)
        )
        return multivariate_normal_loglik(rows, mu, inverse_spd(prec))

    start = [-math.log(sd[0]), 0.0, -math.log(sd[1])]
    full = minimize_nelder_mead(
        lambda z: -loglik(z[:2], z[2:]),
        [*mean, *start],
        initial_step=0.3,
        tolerance=1e-15,
        max_evaluations=30_000,
    )
    null = minimize_nelder_mead(
        lambda z: -loglik((z[0], z[0]), z[1:]),
        [0.5 * (mean[0] + mean[1]), *start],
        initial_step=0.3,
        tolerance=1e-15,
        max_evaluations=30_000,
    )
    return -full.value, -null.value


def f_density(x: float, d1: float, d2: float) -> float:
    """Return the ``F`` density from its definition with ``lgamma``."""
    if x <= 0.0:
        return 0.0
    log_pdf = (
        0.5 * d1 * math.log(d1 * x)
        + 0.5 * d2 * math.log(d2)
        - 0.5 * (d1 + d2) * math.log(d1 * x + d2)
        - math.log(x)
        - (math.lgamma(0.5 * d1) + math.lgamma(0.5 * d2) - math.lgamma(0.5 * (d1 + d2)))
    )
    return math.exp(log_pdf)


def f_tail_by_midpoint(
    value: float, d1: float, d2: float, panels: int = 20000
) -> float:
    """Return ``1 - integral_0^value pdf`` by the midpoint rule in ``t = sqrt(x)``."""
    step = math.sqrt(value) / panels
    total = 0.0
    for i in range(panels):
        t = (i + 0.5) * step
        total += f_density(t * t, d1, d2) * 2.0 * t
    return 1.0 - total * step


class DimensionTests(unittest.TestCase):
    """The parameter counts of the worked model."""

    def test_stack_algebra_counts_match_section_4_1(self) -> None:
        """STACK-ALGEBRA: ``h = (p^2 + 3 p) / 2`` and ``k = p - 1`` of Section 4.1."""
        for p in range(2, 8):
            k, h = common_mean_dimensions(p)
            self.assertEqual(k, p - 1)
            self.assertEqual(h, (p * p + 3 * p) // 2)
        self.assertEqual(common_mean_dimensions(2), (1, 5))
        with self.assertRaises(ValueError):
            common_mean_dimensions(1)


class NormalFitTests(unittest.TestCase):
    """The closed-form fits against independent maximisations."""

    def setUp(self) -> None:
        """Draw one small data set with correlated columns."""
        self.rng = random.Random(derive_seed(20261203, "wp09m", "fit"))
        self.rows = draw_rows(self.rng, 40, (0.0, 0.7, 1.1), 0.5, 2.0)
        self.fit = fit_common_mean(self.rows)

    def test_normal_mle_full_loglik_is_the_row_sum_at_its_maximum(self) -> None:
        """NORMAL-MLE: the closed form equals the row-by-row sum at 1e-12.

        It would catch a wrong constant or divisor in the closed form. The
        maximum is checked against 60 random perturbations of the mean and
        of the covariance, none of which may exceed it.
        """
        direct = multivariate_normal_loglik(
            self.rows, self.fit.mean, self.fit.covariance
        )
        self.assertAlmostEqual(direct / self.fit.loglik, 1.0, delta=1e-12)
        p = self.fit.p
        for _ in range(60):
            mean = [v + self.rng.gauss(0.0, 0.05) for v in self.fit.mean]
            shift = [self.rng.gauss(0.0, 0.03) for _ in range(p)]
            cov = tuple(
                tuple(
                    self.fit.covariance[i][j] * (1.0 + 0.02 * (i == j))
                    + shift[i] * shift[j]
                    for j in range(p)
                )
                for i in range(p)
            )
            self.assertLess(multivariate_normal_loglik(self.rows, mean, cov), direct)

    def test_normal_mle_common_mean_matches_golden_section_search(self) -> None:
        """NORMAL-MLE: the restricted fit equals a search over the common mean.

        For each ``c`` the covariance is the closed-form maximiser for that
        mean, ``(1/n) sum (x - c 1)(x - c 1)'``, evaluated row by row; the
        golden-section maximum must agree with ``null_mean`` to 1e-7 and
        with ``null_loglik`` to 1e-11 relative. A wrong constrained estimate
        would be off by far more.
        """
        rows, p, n = self.rows, self.fit.p, self.fit.n

        def profile(c: float) -> float:
            cov = tuple(
                tuple(
                    math.fsum((r[i] - c) * (r[j] - c) for r in rows) / n
                    for j in range(p)
                )
                for i in range(p)
            )
            return multivariate_normal_loglik(rows, [c] * p, cov)

        lo, hi = -3.0, 3.0
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
        fa, fb = profile(a), profile(b)
        for _ in range(120):
            if fa < fb:
                lo, a, fa = a, b, fb
                b = lo + ratio * (hi - lo)
                fb = profile(b)
            else:
                hi, b, fb = b, a, fa
                a = hi - ratio * (hi - lo)
                fa = profile(a)
        best = 0.5 * (lo + hi)
        self.assertAlmostEqual(best, self.fit.null_mean, delta=1e-7)
        self.assertAlmostEqual(profile(best) / self.fit.null_loglik, 1.0, delta=1e-11)
        # the stored restricted covariance is the one used in the profile
        cov0 = self.fit.null_covariance
        by_rows = tuple(
            tuple(
                math.fsum((r[i] - best) * (r[j] - best) for r in rows) / n
                for j in range(p)
            )
            for i in range(p)
        )
        for i in range(p):
            for j in range(p):
                self.assertAlmostEqual(cov0[i][j], by_rows[i][j], delta=1e-6)

    def test_normal_mle_likelihood_ratio_is_n_log_one_plus_q(self) -> None:
        """NORMAL-MLE: ``2 (loglik - null_loglik) = n log(1 + q)`` at 1e-12.

        ``q`` is rebuilt from the sample mean and the inverse covariance.
        """
        f = self.fit
        prec = inverse_spd(f.covariance)
        d = [f.mean[i] - f.null_mean for i in range(f.p)]
        q = sum(d[i] * prec[i][j] * d[j] for i in range(f.p) for j in range(f.p))
        self.assertAlmostEqual(f.lr_statistic / (f.n * math.log1p(q)), 1.0, delta=1e-12)
        self.assertAlmostEqual(
            2.0 * (f.loglik - f.null_loglik) / f.lr_statistic, 1.0, delta=1e-12
        )
        self.assertIsInstance(f, CommonMeanFit)

    def test_normal_mle_maxima_do_not_depend_on_the_parametrisation(self) -> None:
        """NORMAL-MLE: Nelder-Mead in a precision parametrisation finds the same maxima.

        The full model is maximised over ``(mu, L)`` with the precision matrix
        ``L L'``, ``L`` lower triangular with a log diagonal, a different
        parametrisation from the closed form, started away from the
        optimum; the restricted model over ``(c, L)``. The maxima agree with
        the closed form to 1e-7 relative, which is the property the stacked
        statistic relies on (Theorem 1 (ii) of the paper).
        """
        rows = draw_rows(
            random.Random(derive_seed(20261203, "wp09m", "nm")),
            30,
            (0.0, 0.5),
            0.6,
            2.0,
        )
        fit = fit_common_mean(rows)

        def loglik_from(mu: Sequence[float], theta: Sequence[float]) -> float:
            lower = ((math.exp(theta[0]), 0.0), (theta[1], math.exp(theta[2])))
            prec = tuple(
                tuple(
                    sum(lower[i][t] * lower[j][t] for t in range(2)) for j in range(2)
                )
                for i in range(2)
            )
            return multivariate_normal_loglik(rows, mu, inverse_spd(prec))

        full = minimize_nelder_mead(
            lambda z: -loglik_from(z[:2], z[2:]),
            [0.2, 0.2, -0.5, 0.1, -0.5],
            initial_step=0.3,
            tolerance=1e-14,
            max_evaluations=20_000,
        )
        null = minimize_nelder_mead(
            lambda z: -loglik_from((z[0], z[0]), z[1:]),
            [0.2, -0.5, 0.1, -0.5],
            initial_step=0.3,
            tolerance=1e-14,
            max_evaluations=20_000,
        )
        self.assertAlmostEqual(-full.value / fit.loglik, 1.0, delta=1e-7)
        self.assertAlmostEqual(-null.value / fit.null_loglik, 1.0, delta=1e-7)

    def test_input_validation(self) -> None:
        """Too few rows, one column or a singular scatter are refused."""
        with self.assertRaises(ValueError):
            fit_common_mean([(1.0, 2.0), (2.0, 1.0)])
        with self.assertRaises(ValueError):
            fit_common_mean([(1.0,), (2.0,), (3.0,)])
        with self.assertRaises(ValueError):
            fit_common_mean([(1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)])
        with self.assertRaises(ValueError):
            multivariate_normal_loglik([(0.0, 0.0)], (0.0,), ((1.0, 0.0), (0.0, 1.0)))


class StackedAlgebraTests(unittest.TestCase):
    """The combining rule against its closed form and the reference law."""

    def setUp(self) -> None:
        """Draw one set of imputations with half of the rows missing."""
        rng = random.Random(derive_seed(20261203, "wp09m", "algebra"))
        self.m, self.n = 6, 60
        self.sets = completed_sets(rng, self.n, 30, self.m, (-1.0, -0.4))
        self.result = run_stacked(self.sets)

    def test_stack_algebra_matches_the_determinant_identity(self) -> None:
        """STACK-ALGEBRA: ``r_m`` and ``D`` from log-determinants alone, 1e-10.

        For the normal model ``delta_L - delta_hat_L = n (log|S_stack| -
        mean log|S_l|)`` with ``S_stack = mean S_l + (1/m) sum (mu_l -
        mu_bar)(mu_l - mu_bar)'`` (EQ-MEAS-QC-104), a route that never forms
        a log-likelihood. ``d_hat`` is rebuilt as the likelihood-ratio statistic
        ``n m log(1 + q)`` of the stacked sample divided by ``m``. A wrong factor in
        ``(m + 1) / (h (m - 1))`` or in the ``2 / m`` scaling would fail.
        """
        m, n, p = self.m, self.n, 2
        k, h = common_mean_dimensions(p)
        fits = [fit_common_mean(x) for x in self.sets]
        mean_bar = [math.fsum(f.mean[i] for f in fits) / m for i in range(p)]
        s_stack = tuple(
            tuple(
                math.fsum(f.covariance[i][j] for f in fits) / m
                + math.fsum(
                    (f.mean[i] - mean_bar[i]) * (f.mean[j] - mean_bar[j]) for f in fits
                )
                / m
                for j in range(p)
            )
            for i in range(p)
        )
        gap = n * (
            log_det_spd(s_stack)
            - math.fsum(log_det_spd(f.covariance) for f in fits) / m
        )
        stacked_rows = [row for x in self.sets for row in x]
        stacked_fit = fit_common_mean(stacked_rows)
        # the stacked scatter is the pooled one
        for i in range(p):
            for j in range(p):
                self.assertAlmostEqual(
                    stacked_fit.covariance[i][j], s_stack[i][j], delta=1e-12
                )
        r = (m + 1.0) / (h * (m - 1.0)) * gap
        d_hat = stacked_fit.lr_statistic / m
        self.assertAlmostEqual(self.result.odds_missing / r, 1.0, delta=1e-10)
        self.assertAlmostEqual(self.result.d_hat / d_hat, 1.0, delta=1e-10)
        self.assertAlmostEqual(
            self.result.statistic / (d_hat / (k * (1.0 + r))), 1.0, delta=1e-10
        )
        self.assertAlmostEqual(
            self.result.delta_each - self.result.delta_stacked, gap, delta=1e-8
        )
        self.assertEqual((self.result.k, self.result.h, self.result.m), (k, h, m))

    def test_stack_algebra_degrees_of_freedom_in_both_forms(self) -> None:
        """STACK-ALGEBRA: ``h (m - 1) ((1 + r) / r)^2 = h (m - 1) / f^2``, 1e-12.

        Both written forms of equation (2.15), and the fraction ``f = r / (1 +
        r)`` of the result. A swap of ``h`` for ``k`` would fail.
        """
        res = self.result
        r = res.odds_missing
        self.assertGreater(r, 0.0)
        form_one = res.h * (res.m - 1.0) * ((1.0 + r) / r) ** 2
        self.assertAlmostEqual(res.df_denominator / form_one, 1.0, delta=1e-12)
        self.assertAlmostEqual(res.fraction_missing, r / (1.0 + r), delta=1e-15)

    def test_stack_algebra_p_value_equals_numerical_integration(self) -> None:
        """STACK-ALGEBRA: ``f_sf`` agrees with midpoint-rule integration of the density.

        Over several ``(k, df, D)`` and the result's own p-value, to 1e-7. It
        would catch a swapped pair of degrees of freedom in the p-value.
        """
        res = self.result
        expected = f_tail_by_midpoint(res.statistic, res.k, res.df_denominator)
        self.assertAlmostEqual(res.p_value, expected, delta=1e-7)
        for k, df, x in (
            (1, 7.5, 2.3),
            (2, 40.0, 0.8),
            (4, 12.0, 3.1),
            (1, 300.0, 5.0),
        ):
            self.assertAlmostEqual(
                f_sf(x, k, df), f_tail_by_midpoint(x, k, df), delta=1e-7
            )

    def test_stacked_function_form_equals_number_form(self) -> None:
        """The data-set interface and the number interface give the same result."""
        k, h = common_mean_dimensions(2)
        stacked = [row for x in self.sets for row in x]
        direct = stacked_lr_test(
            [full_loglik(x) for x in self.sets],
            full_loglik(stacked),
            null_loglik(stacked),
            k,
            h,
        )
        self.assertEqual(direct.statistic, self.result.statistic)
        self.assertEqual(direct.p_value, self.result.p_value)
        self.assertEqual(direct.notes, ())

    def test_no_missing_data_gives_the_complete_data_likelihood_ratio_test(
        self,
    ) -> None:
        """Special case ``r = 0``: identical completed sets give ``chi^2_k / k``.

        With ``m`` identical copies the stacked fit is the single fit, the
        gap vanishes to rounding, ``D = LRT / k`` and the reference law is
        the chi-square law, so the p-value is ``Pr[chi^2_k > LRT]`` at 1e-12.
        A reference law that kept a finite denominator would fail it.
        """
        rows = draw_rows(
            random.Random(derive_seed(20261203, "wp09m", "none")),
            25,
            (0.0, 0.4),
            0.6,
            2.0,
        )
        fit = fit_common_mean(rows)
        for m in (2, 5, 9):
            res = run_stacked([rows] * m)
            self.assertLess(res.odds_missing, 1e-12)
            self.assertAlmostEqual(res.statistic / fit.lr_statistic, 1.0, delta=1e-11)
            self.assertAlmostEqual(
                res.p_value, chi_square_sf(fit.lr_statistic, 1), delta=1e-11
            )
            self.assertAlmostEqual(res.d_hat / fit.lr_statistic, 1.0, delta=1e-12)

    def test_first_special_case_is_the_chi_square_limit_of_large_degrees_of_freedom(
        self,
    ) -> None:
        """The ``F`` p-value tends to the chi-square one as ``r_m`` tends to zero.

        Maxima are chosen so that ``r_m`` is 1.9e-2, 1.9e-3 and 1.9e-4 (``k = 2``,
        ``h = 9``, ``m = 4``); the p-value differs from ``Pr[chi^2_k > k D]`` by
        a relative amount that shrinks with ``r_m`` and is below 1e-6 at the
        last value (measured 5.8e-6, 7.0e-8, 1.5e-8), and at the switch point
        (denominator degrees of freedom 1e9) the two branches agree to 1e-6
        relative.
        """
        k, h, m = 2, 9, 4
        previous = math.inf
        for gap in (1e-1, 1e-2, 1e-3):
            res = stacked_lr_test(
                [10.0] * m, 10.0 * m - 0.5 * m * gap, 10.0 * m - 3.0, k, h
            )
            chi = chi_square_sf(k * res.statistic, k)
            rel = abs(res.p_value / chi - 1.0)
            self.assertLess(rel, previous)
            previous = rel
        self.assertLess(previous, 1e-6)
        # continuity at the switch between the F and the chi-square branch
        df_edge = 1.0e9
        self.assertAlmostEqual(
            f_sf(3.0, 2, df_edge) / chi_square_sf(6.0, 2), 1.0, delta=1e-6
        )

    def test_invalid_inputs_are_refused_and_rounding_is_clamped(self) -> None:
        """Counts, non-finite values and non-maxima are refused; rounding is noted."""
        ok = ([1.0, 1.1], 2.0, 1.0)
        for bad in (
            dict(k=0, h=5),
            dict(k=2, h=1),
            dict(k=True, h=5),
        ):
            with self.assertRaises(ValueError):
                stacked_lr_test(*ok, **bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stacked_lr_test([1.0], 1.0, 0.0, 1, 3)
        with self.assertRaises(ValueError):
            stacked_lr_test([1.0, math.nan], 1.0, 0.0, 1, 3)
        # stacked maximum above the sum of the separate maxima beyond rounding
        with self.assertRaises(ValueError):
            stacked_lr_test([1.0, 1.0], 2.1, 0.0, 1, 3)
        # null maximum above the full maximum
        with self.assertRaises(ValueError):
            stacked_lr_test([1.0, 1.0], 2.0, 2.5, 1, 3)
        # rounding-size violation is clamped with a note
        res = stacked_lr_test([1.0, 1.0], 2.0 + 1e-12, 0.0, 1, 3)
        self.assertEqual(res.odds_missing, 0.0)
        self.assertEqual(len(res.notes), 1)
        with self.assertRaises(ValueError):
            stacked_lr_test_from_data([[(1.0, 2.0)]], full_loglik, null_loglik, 1, 5)
        with self.assertRaises(ValueError):
            stacked_lr_test_from_data(
                [[(1.0, 2.0)], [(1.0, 2.0), (2.0, 1.0)]], full_loglik, null_loglik, 1, 5
            )

    def test_zero_statistic_has_p_value_one(self) -> None:
        """``D = 0`` (null maximum equal to the full one) gives ``p = 1``."""
        res = stacked_lr_test([1.0, 1.2], 2.0, 2.0, 1, 5)
        self.assertEqual(res.statistic, 0.0)
        self.assertEqual(res.p_value, 1.0)


class ImputationLawTests(unittest.TestCase):
    """The imputation draws against the closed forms derived in the module."""

    def test_impute_law_wishart_first_and_second_moments(self) -> None:
        """IMPUTE-LAW: ``E W = nu S`` and ``Var W_ij = nu (S_ij^2 + S_ii S_jj)``.

        From 6000 seeded Bartlett draws, each moment within 4 standard errors
        (the error of the variance uses the empirical fourth moment). A scale
        matrix used as its inverse, or ``nu`` off by one, moves the mean far
        outside the window.
        """
        scale = ((0.5, 0.2), (0.2, 0.8))
        nu = 7
        gen = random.Random(derive_seed(20261203, "wp09m", "wishart"))
        draws = [_wishart_precision(scale, nu, gen) for _ in range(6000)]
        for i, j in ((0, 0), (0, 1), (1, 1)):
            values = [w[i][j] for w in draws]
            n = len(values)
            mean = math.fsum(values) / n
            var = math.fsum((v - mean) ** 2 for v in values) / (n - 1)
            se_mean = math.sqrt(var / n)
            self.assertLess(abs(mean - nu * scale[i][j]), 4.0 * se_mean)
            m4 = math.fsum((v - mean) ** 4 for v in values) / n
            se_var = math.sqrt((m4 - var * var) / n)
            target = nu * (scale[i][j] ** 2 + scale[i][i] * scale[j][j])
            self.assertLess(abs(var - target), 4.0 * se_var)

    def test_impute_law_completed_mean_has_the_posterior_predictive_moments(
        self,
    ) -> None:
        """IMPUTE-LAW: ``E mu_hat = x_bar`` and ``Var mu_hat_j``, within 4 MCSE.

        With ``n_o`` observed and ``n_m`` imputed rows, ``mu_hat = x_bar +
        (n_m / n)(y_bar - x_bar)`` has variance ``n_m / (n n_o) A_jj / (n_o -
        p - 2)`` (EQ-MEAS-QC-103). 4000 seeded imputations; the error of the
        variance uses the empirical fourth moment. The measured standardised
        deviations are -0.79 and -0.70 for the means and 0.51 and 0.06 for the
        variances.
        """
        rng = random.Random(derive_seed(20261203, "wp09m", "law"))
        obs = draw_rows(rng, 24, (1.0, -1.0), 0.5, 3.0)
        n_o, n_m, p = 24, 18, 2
        n = n_o + n_m
        sets = impute_normal_rows(obs, n_m, 4000, 77)
        xbar = [math.fsum(r[j] for r in obs) / n_o for j in range(p)]
        scatter = [math.fsum((r[j] - xbar[j]) ** 2 for r in obs) for j in range(p)]
        for j in range(p):
            est = [math.fsum(r[j] for r in x) / n for x in sets]
            cnt = len(est)
            mean = math.fsum(est) / cnt
            var = math.fsum((v - mean) ** 2 for v in est) / (cnt - 1)
            self.assertLess(abs(mean - xbar[j]), 4.0 * math.sqrt(var / cnt))
            target = n_m / (n * n_o) * scatter[j] / (n_o - p - 2)
            m4 = math.fsum((v - mean) ** 4 for v in est) / cnt
            self.assertLess(abs(var - target), 4.0 * math.sqrt((m4 - var * var) / cnt))
        for x in sets[:3]:
            self.assertEqual(len(x), n)
            self.assertEqual([tuple(r) for r in x[:n_o]], [tuple(r) for r in obs])

    def test_impute_law_precision_moment_sees_a_degrees_of_freedom_error(self) -> None:
        """IMPUTE-LAW: ``E C^-1 = (n_m - 1)(n_o - 1) / (n_m - p - 2) A^-1``.

        ``C`` is the covariance of ``n_m = 60`` imputed rows; given ``Sigma``
        ``E C^-1 = (n_m - 1) / (n_m - p - 2) Sigma^-1`` and the posterior has
        ``E Sigma^-1 = (n_o - 1) A^-1``. With ``n_o = 8`` and 1500 imputations
        the three distinct entries lie within 4 standard errors of this value
        and every one of them is more than 4 standard errors from the value
        for ``n_o`` degrees of freedom instead of ``n_o - 1`` (a 14 percent
        shift), so the window can see that error. The entries are light tailed,
        unlike those of ``Sigma``.
        """
        rng = random.Random(derive_seed(20261203, "wp09m", "precision"))
        obs = draw_rows(rng, 8, (1.0, -1.0), 0.5, 3.0)
        n_o, n_m, p = 8, 60, 2
        sets = impute_normal_rows(obs, n_m, 1500, 5)
        mean = [math.fsum(r[j] for r in obs) / n_o for j in range(p)]
        a = tuple(
            tuple(
                math.fsum((r[i] - mean[i]) * (r[j] - mean[j]) for r in obs)
                for j in range(p)
            )
            for i in range(p)
        )
        a_inv = inverse_spd(a)
        keys = ((0, 0), (0, 1), (1, 1))
        entries: dict[tuple[int, int], list[float]] = {key: [] for key in keys}
        for x in sets:
            imp = x[n_o:]
            cm = [math.fsum(r[j] for r in imp) / n_m for j in range(p)]
            c = tuple(
                tuple(
                    math.fsum((r[i] - cm[i]) * (r[j] - cm[j]) for r in imp) / (n_m - 1)
                    for j in range(p)
                )
                for i in range(p)
            )
            c_inv = inverse_spd(c)
            for key, vals in entries.items():
                vals.append(c_inv[key[0]][key[1]])
        factor = (n_m - 1) / (n_m - p - 2)
        for key, vals in entries.items():
            cnt = len(vals)
            mu = math.fsum(vals) / cnt
            se = math.sqrt(math.fsum((v - mu) ** 2 for v in vals) / (cnt - 1) / cnt)
            target = factor * (n_o - 1) * a_inv[key[0]][key[1]]
            wrong = factor * n_o * a_inv[key[0]][key[1]]
            self.assertLess(abs(mu - target), 4.0 * se, msg=f"{key}")
            self.assertGreater(abs(mu - wrong), 4.0 * se, msg=f"{key}")

    def test_singular_samples_are_refused_by_both_functions_alike(self) -> None:
        """One threshold: near-collinear columns are refused by fit and imputation.

        Thirty rows ``(a, a + 1e-9 g)`` for seeds 1 to 8 (seeds 5 and 6 used to
        be accepted by one function and refused by the other, decided by
        rounding). Both functions must raise ``ValueError`` for every seed,
        while a sample with correlation near 0.995 is accepted by both.
        """
        for seed in range(1, 9):
            g = random.Random(seed)
            rows = []
            for _ in range(30):
                a = g.gauss(0.0, 1.0)
                rows.append((a, a + 1e-9 * g.gauss(0.0, 1.0)))
            with self.assertRaises(ValueError):
                fit_common_mean(rows)
            with self.assertRaises(ValueError):
                impute_normal_rows(rows, 5, 2, 1)
        g = random.Random(3)
        rows = []
        for _ in range(30):
            a = g.gauss(0.0, 1.0)
            rows.append((a, a + 0.1 * g.gauss(0.0, 1.0)))
        fit_common_mean(rows)
        impute_normal_rows(rows, 5, 2, 1)

    def test_impute_law_is_reproducible_and_validates(self) -> None:
        """The same seed gives the same imputations; invalid counts are refused."""
        rng = random.Random(1)
        obs = draw_rows(rng, 10, (0.0, 0.0), 0.3, 1.0)
        self.assertEqual(
            impute_normal_rows(obs, 3, 3, 9), impute_normal_rows(obs, 3, 3, 9)
        )
        self.assertNotEqual(
            impute_normal_rows(obs, 3, 3, 9), impute_normal_rows(obs, 3, 3, 10)
        )
        with self.assertRaises(ValueError):
            impute_normal_rows(obs, 0, 3, 1)
        with self.assertRaises(ValueError):
            impute_normal_rows(obs, 3, 1, 1)
        with self.assertRaises(ValueError):
            impute_normal_rows(obs[:2], 3, 3, 1)


# D_3 in three parametrisations -------------------------------------------------


def _pack(mu: Sequence[float], cov: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """Return ``(mu, upper triangle of cov)`` as one vector."""
    p = len(mu)
    return tuple(mu) + tuple(cov[i][j] for i in range(p) for j in range(i, p))


def _unpack(theta: Sequence[float], p: int) -> tuple[list[float], list[list[float]]]:
    """Invert :func:`_pack`."""
    cov = [[0.0] * p for _ in range(p)]
    t = p
    for i in range(p):
        for j in range(i, p):
            cov[i][j] = cov[j][i] = theta[t]
            t += 1
    return list(theta[:p]), cov


def _cbrt(x: float) -> float:
    """Return the real cube root."""
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _precision_matrix(
    cov: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], ...]:
    """Return the inverse of a covariance given as nested sequences."""
    return inverse_spd(tuple(tuple(r) for r in cov))


PARAMETRISATIONS: dict[
    str,
    tuple[
        Callable[[Sequence[float], Sequence[Sequence[float]]], tuple[float, ...]],
        Callable[
            [Sequence[float], int], tuple[Sequence[float], Sequence[Sequence[float]]]
        ],
    ],
] = {
    "mean_covariance": (_pack, _unpack),
    "cubed_mean": (
        lambda mu, cov: _pack([x**3 for x in mu], cov),
        lambda th, p: ([_cbrt(x) for x in _unpack(th, p)[0]], _unpack(th, p)[1]),
    ),
    "precision": (
        lambda mu, cov: _pack(mu, _precision_matrix(cov)),
        lambda th, p: (_unpack(th, p)[0], _precision_matrix(_unpack(th, p)[1])),
    ),
}


def d3_in(completed: Sequence[Rows], name: str) -> LikelihoodRatioTest:
    """Return ``D_3`` with per-imputation estimates in the named parametrisation."""
    pack, unpack = PARAMETRISATIONS[name]
    p = len(completed[0][0])
    k, _ = common_mean_dimensions(p)
    fits = [fit_common_mean(x) for x in completed]
    full = [pack(f.mean, f.covariance) for f in fits]
    null = [pack([f.null_mean] * p, f.null_covariance) for f in fits]

    def loglik(index: int, theta: Sequence[float]) -> float:
        mu, cov = unpack(theta, p)
        return multivariate_normal_loglik(completed[index], mu, cov)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return likelihood_ratio_d3(loglik, loglik, full, null, k)


class ReparametrisationTests(unittest.TestCase):
    """The statistic does not depend on the parametrisation, ``D_3`` does."""

    def test_invariance_d3_changes_with_the_parametrisation_and_stacked_does_not(
        self,
    ) -> None:
        """Invariance (check 1): ``D_3`` spreads, the stacked statistic is one number.

        Two completed-data collections (50 percent missing, ``m = 3``). Per
        collection ``D_3`` is computed with the estimates averaged in three
        parametrisations (mean and covariance, cubed mean, precision matrix);
        the largest relative spread across them must exceed 0.1 in at least
        one collection, which is what makes the example informative. The stacked
        statistic is computed from the maxima, which a different parametrisation
        does not change: on one further collection (``n = 20``, ``m = 2``) it
        is recomputed from maxima found by simplex search in the precision
        parametrisation, without the closed forms, and agrees with the
        closed-form value to 1e-5 relative. Non-negativity over many collections
        is in the next test.
        """
        rng = random.Random(derive_seed(20261203, "wp09m", "invariance"))
        spreads = []
        for _ in range(2):
            sets = completed_sets(rng, 100, 50, 3, (0.0, 0.0))
            values = [d3_in(sets, name).statistic for name in PARAMETRISATIONS]
            spreads.append((max(values) - min(values)) / abs(math.fsum(values) / 3.0))
            stack = run_stacked(sets).statistic
            self.assertGreater(stack, 0.0)
        self.assertGreater(max(spreads), 0.1)
        small = completed_sets(rng, 20, 10, 2, (0.0, 0.0))
        k, h = common_mean_dimensions(2)
        pooled = [row for data in small for row in data]
        numeric = stacked_lr_test(
            [nelder_mead_maxima(data)[0] for data in small],
            nelder_mead_maxima(pooled)[0],
            nelder_mead_maxima(pooled)[1],
            k,
            h,
        )
        closed = run_stacked(small)
        self.assertAlmostEqual(numeric.statistic / closed.statistic, 1.0, delta=1e-5)
        self.assertAlmostEqual(
            numeric.odds_missing / closed.odds_missing, 1.0, delta=1e-5
        )

    def test_nonnegativity_of_statistic_and_odds_over_small_samples(self) -> None:
        """Theorem 2 (i): ``D >= 0`` and ``r_m >= 0`` for 200 small collections.

        ``n = 20`` with half the rows missing and ``m = 3``; the stacked values
        never refuse and never fall below zero, while ``D_3`` is measured on
        the same collections and its negative values are counted (the count is
        asserted only to be positive, since it is the defect the stacked test
        removes).
        """
        rng = random.Random(derive_seed(20261203, "wp09m", "nonneg"))
        negative_d3 = 0
        for _ in range(200):
            sets = completed_sets(rng, 20, 10, 3, (0.0, 0.3))
            res = run_stacked(sets)
            self.assertGreaterEqual(res.statistic, 0.0)
            self.assertGreaterEqual(res.odds_missing, 0.0)
            self.assertEqual(res.notes, ())
            negative_d3 += d3_in(sets, "mean_covariance").statistic < 0.0
        self.assertGreater(negative_d3, 0)


class AgreementWithD3Tests(unittest.TestCase):
    """The stacked statistic against ``D_3`` as the missing fraction grows."""

    def test_agreement_with_d3_degrades_with_the_missing_fraction(self) -> None:
        """Check 2: the gap to ``D_3`` is small at 4 percent missing and grows.

        Six seeded collections for each missing fraction (4, 20 and 50
        percent, ``n = 150``, ``m = 20``), ``D_3`` in the parametrisation
        by mean and covariance. The window: the largest relative gap at 4
        percent is below 0.05 and above 1e-4 (the two statistics are not
        equal), and the mean absolute gap increases with the fraction. These
        are measured relations for these seeds, not a theorem; a stacked
        test that differed from ``D_3`` by a constant factor would fail the
        first bound.
        """
        gaps = {}
        for fraction in (0.04, 0.2, 0.5):
            rng = random.Random(derive_seed(20261203, "wp09m", "agree"))
            rel = []
            for _ in range(6):
                n_obs = round((1.0 - fraction) * 150)
                sets = completed_sets(rng, 150, n_obs, 20, (-2.0, -1.5))
                stacked = run_stacked(sets).statistic
                d3 = d3_in(sets, "mean_covariance").statistic
                rel.append(abs(stacked / d3 - 1.0))
            gaps[fraction] = rel
        self.assertLess(max(gaps[0.04]), 0.05)
        self.assertGreater(max(gaps[0.04]), 1e-4)
        mean_gap = {f: math.fsum(v) / len(v) for f, v in gaps.items()}
        self.assertLess(mean_gap[0.04], mean_gap[0.2])
        self.assertLess(mean_gap[0.2], mean_gap[0.5])


class SimulationTests(unittest.TestCase):
    """Seeded simulations with Monte Carlo standard errors."""

    M = 5

    def _size_run(
        self, n_total: int, n_obs: int, reps: int, tag: str
    ) -> dict[str, float]:
        """Return rejection rates and the mean ``r_m`` of a null simulation."""
        rng = random.Random(derive_seed(20261203, "wp09m", tag))
        rej = naive = 0
        odds = []
        for _ in range(reps):
            sets = completed_sets(rng, n_total, n_obs, self.M, (0.0, 0.0))
            res = run_stacked(sets)
            rej += res.p_value < ALPHA
            naive += chi_square_sf(res.d_hat, 1) < ALPHA
            odds.append(res.odds_missing)
        mean = math.fsum(odds) / reps
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in odds) / (reps - 1))
        return {
            "rate": rej / reps,
            "naive": naive / reps,
            "odds": mean,
            "odds_mcse": sd / math.sqrt(reps),
        }

    def test_sim_null_rejection_rate_at_two_missing_fractions(self) -> None:
        """Check 3: size at 30 and 50 percent missing, ``n = 40``, ``m = 5``.

        300 replicates each, ``alpha = 0.05``; the rate must lie within 3.5
        MCSE of nominal (MCSE from the nominal rate, 0.0126). The naive test
        that refers ``d_hat`` to ``chi^2_1`` without the factor ``1 + r_m``
        must reject at least 0.10 at 30 percent and at least 0.14 at 50
        percent missing, which shows that the window can fail.
        """
        reps = 300
        mcse = math.sqrt(ALPHA * (1.0 - ALPHA) / reps)
        low = self._size_run(40, 28, reps, "size28")
        high = self._size_run(40, 20, reps, "size20")
        self.assertLess(abs(low["rate"] - ALPHA), 3.5 * mcse, msg=f"{low}")
        self.assertLess(abs(high["rate"] - ALPHA), 3.5 * mcse, msg=f"{high}")
        self.assertGreater(low["naive"], 0.10)
        self.assertGreater(high["naive"], 0.14)

    def test_sim_mean_odds_estimate_tracks_the_derived_odds(self) -> None:
        """Mean ``r_m`` against ``(1 + 1/m) n_mis / n_obs`` of EQ-MEAS-QC-103.

        For wholly missing rows the odds of missing information is ``n_mis /
        n_obs`` (derived in the module), so ``E r_m`` should be near ``(1 +
        1/m) n_mis / n_obs`` for large ``n``. At ``n = 100`` with half of the
        rows missing and 150 replicates the window is 4 MCSE (from the
        replicate spread) plus 0.05, an allowance for the finite-``n`` bias,
        which is larger at smaller ``n`` (measured 0.28 at ``n = 40``). A
        scaling by ``k`` instead of ``h`` would shift the mean by a factor
        of 5.
        """
        res = self._size_run(100, 50, 150, "odds")
        target = (1.0 + 1.0 / self.M) * 50.0 / 50.0
        self.assertLess(abs(res["odds"] - target), 4.0 * res["odds_mcse"] + 0.05)

    def test_sim_power_against_one_alternative_compared_with_d3(self) -> None:
        """Check 3: power at ``mu_2 - mu_1 = 0.8`` for the stacked test and ``D_3``.

        The same 150 collections (50 percent missing, ``n = 40``, ``m = 5``)
        are tested by the stacked test and by ``D_3`` in two
        parametrisations (mean and covariance, cubed mean) at ``alpha = 0.05``.
        The window asserts only what
        the numbers support for these seeds: the stacked rate lies between 0.3
        and 0.9, it exceeds the ``D_3`` rate of both parametrisations by more
        than 2 paired MCSE (the MCSE of the difference on shared
        replicates), and the ``D_3`` rates differ between parametrisations
        by more than 3 paired MCSE. A test without power, or
        an ordering the data do not show, would fail.
        """
        reps = 150
        rng = random.Random(derive_seed(20261203, "wp09m", "power"))
        rejects: dict[str, list[int]] = {"stacked": []}
        compared = ("mean_covariance", "cubed_mean")
        for name in compared:
            rejects[name] = []
        for _ in range(reps):
            sets = completed_sets(rng, 40, 20, self.M, (0.0, 0.8))
            rejects["stacked"].append(int(run_stacked(sets).p_value < ALPHA))
            for name in compared:
                rejects[name].append(int(d3_in(sets, name).p_value < ALPHA))
        rate = {k: sum(v) / reps for k, v in rejects.items()}

        def paired(a: str, b: str) -> tuple[float, float]:
            """Return the rate difference and its MCSE on shared replicates."""
            diff = [x - y for x, y in zip(rejects[a], rejects[b], strict=True)]
            mean = math.fsum(diff) / reps
            var = math.fsum((d - mean) ** 2 for d in diff) / (reps - 1)
            return mean, math.sqrt(var / reps)

        self.assertGreater(rate["stacked"], 0.3, msg=f"{rate}")
        self.assertLess(rate["stacked"], 0.9, msg=f"{rate}")
        names = list(compared)
        for name in names:
            diff, se = paired("stacked", name)
            self.assertGreater(diff, 2.0 * se, msg=f"{name}: {rate}")
        spread = max(
            abs(paired(a, b)[0]) / paired(a, b)[1]
            for a in names
            for b in names
            if a < b
        )
        self.assertGreater(spread, 3.0, msg=f"{rate}")

    def test_sim_limit_law_of_theorem_4_against_the_f_approximation(self) -> None:
        """Equation (2.14) against (2.15): size of the ``F`` approximation.

        ``D = (1 + r) M1 / (1 + r M3)`` is drawn from its limit law
        (``M1 ~ chi^2_k / k``, ``M3 ~ chi^2_{h (m - 1)} / (h (m - 1))``) with
        ``r = 1.2`` known, 8000 seeded draws, for ``k = 1, h = 5`` and ``m =
        3``; the share of p-values from ``f_sf`` with the degrees of
        freedom of (2.15) below 0.05 must lie within 4 MCSE plus 0.005 of 0.05.
        The plug-in of an estimated ``r_m`` is not part of this check. With
        ``h`` replaced by ``k`` in the degrees of freedom the share is 0.024
        for ``m = 3``, outside the window (measured once at seed 1).
        """
        k, h, r = 1, 5, 1.2
        for m in (3,):
            gen = random.Random(derive_seed(20261203, "wp09m", "limit", m))
            df = h * (m - 1) * ((1.0 + r) / r) ** 2
            count = 8000
            below = 0
            for _ in range(count):
                m1 = 2.0 * gen.gammavariate(k / 2.0, 1.0) / k
                m3 = 2.0 * gen.gammavariate(h * (m - 1) / 2.0, 1.0) / (h * (m - 1))
                d = (1.0 + r) * m1 / (1.0 + r * m3)
                below += f_sf(d, k, df) < ALPHA
            share = below / count
            mcse = math.sqrt(ALPHA * (1.0 - ALPHA) / count)
            self.assertLess(
                abs(share - ALPHA), 4.0 * mcse + 0.005, msg=f"m={m}: {share}"
            )


if __name__ == "__main__":
    unittest.main()
