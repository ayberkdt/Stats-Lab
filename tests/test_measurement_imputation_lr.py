"""Tests for the small-sample degrees of freedom and the likelihood-ratio D_3.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers these statistics. Expected numbers come from three places: the printed
``D1()`` and ``D3()`` outputs of section 5.3 of van Buuren's book (stored
values, compared within half a unit of the last printed digit; names carry
``VB53``), closed forms recomputed here by another route (exact rational
arithmetic, the algebraically equivalent ``mice`` form of the Barnard-Rubin
degrees of freedom), and a derived identity checked on a seeded linear model.
A seeded simulation reports type I error shares with Monte Carlo standard
errors.

References:
    [REF-VAN-BUUREN-2018], [REF-MITML-0-4-5], [REF-MICE-3-20-0],
    [REF-BARNARD-RUBIN-1999].

"""

from __future__ import annotations

import math
import random
import unittest
import warnings
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import NamedTuple

from uncertis.core import derive_seed
from uncertis.measurement import (
    LikelihoodRatioTest,
    MultivariateWaldTest,
    VectorPooledEstimate,
    barnard_rubin_df,
    d1_degrees_of_freedom,
    likelihood_ratio_d3,
    multivariate_wald_d1,
    multivariate_wald_d1_reiter,
    observed_data_df,
    reiter_df,
    rubin_pool,
    rubin_pool_vector,
)
from uncertis.numerics.linalg import cholesky, inverse_spd, solve_spd
from uncertis.stats.inference import chi_square_sf, f_sf


def half_unit(text: str) -> float:
    """Return half a unit of the last printed digit of ``text``."""
    digits = text.split(".")[1] if "." in text else ""
    return 0.5 * 10.0 ** (-len(digits))


class StoredValueMixin(unittest.TestCase):
    """Compare a computed number with a printed one within half a unit."""

    def assert_stored(self, actual: float, text: str) -> None:
        """Assert ``actual`` rounds to the printed ``text``."""
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def _reiter_exact(k: int, m: int, r: Fraction, dfcom: Fraction) -> Fraction:
    """Return Reiter's df in exact rational arithmetic, grouped by powers of a.

    ``z = 1/c2 + c0 a^2 [ c1/((1+a)^2 c2) + 8 c1/((1+a) c2^2) + 4/((1+a) c2)
    + 4/(c2 c1) + 16 c1/c2^3 + 8/c2^2 ]`` with the same ``a``, ``c0``, ``c1``
    and ``c2`` as the implementation, summed in a different order.
    """
    t = k * (m - 1)
    a = r * t / (t - 2)
    v_star = (dfcom + 1) / (dfcom + 3) * dfcom
    c0 = Fraction(1, t - 4)
    c1 = v_star - 2 * (1 + a)
    c2 = v_star - 4 * (1 + a)
    bracket = (
        c1 / ((1 + a) ** 2 * c2)
        + 8 * c1 / ((1 + a) * c2**2)
        + 4 / ((1 + a) * c2)
        + 4 / (c2 * c1)
        + 16 * c1 / c2**3
        + 8 / c2**2
    )
    z = 1 / c2 + c0 * a * a * bracket
    return 4 + 1 / z


def _bisect(fun: Callable[[float], float], lo: float, hi: float) -> float:
    """Return a root of the monotone ``fun`` in ``[lo, hi]`` by bisection."""
    f_lo = fun(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if (fun(mid) > 0.0) == (f_lo > 0.0):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class ReiterDfTests(StoredValueMixin):
    """Reiter's small-sample degrees of freedom of D_1."""

    def test_reiter_df_equals_exact_rational_evaluation(self) -> None:
        """The float result equals exact rational arithmetic at relative 1e-12."""
        for k, m, r, dfcom in (
            (2, 10, "0.63", 21),
            (3, 6, "0.4", 30),
            (1, 11, "1.25", 17),
            (4, 5, "0.05", 100),
            (2, 20, "2", 60),
        ):
            with self.subTest(k=k, m=m, r=r, dfcom=dfcom):
                exact = _reiter_exact(k, m, Fraction(r), Fraction(dfcom))
                got = reiter_df(k, m, float(Fraction(r)), float(dfcom))
                self.assertAlmostEqual(got, float(exact), delta=1e-12 * got)

    def test_reiter_df_hand_number_for_the_printed_inputs(self) -> None:
        """For k = 2, m = 10, r = 0.63, nu_com = 21 the value is 11.838083."""
        self.assertAlmostEqual(reiter_df(2, 10, 0.63, 21), 11.838083082653, places=9)

    def test_vb53_d1_printed_df2_of_14_4_is_not_reproduced(self) -> None:
        """The printed df2 = 14.4 (k = 2, m = 10, dfcom 21, riv 0.63) is not Reiter's.

        Over the rounding box of the printed ``riv`` the formula evaluated in
        ``mitml`` gives between 11.78 and 11.90, and the printed 14.4 needs a
        relative increase near 0.41, outside the box. The printed statistic,
        df2 and p-value are consistent with each other (P = 0.036 at 14.4) but
        not with the formula at the printed ``riv``; the discrepancy is
        recorded, not explained.
        """
        low = reiter_df(2, 10, 0.635, 21)
        high = reiter_df(2, 10, 0.625, 21)
        self.assertGreater(low, 11.78)
        self.assertLess(high, 11.90)
        self.assertLess(high, 14.4)
        r_needed = _bisect(lambda r: reiter_df(2, 10, r, 21) - 14.4, 0.05, 1.5)
        self.assertGreater(r_needed, 0.40)
        self.assertLess(r_needed, 0.42)
        self.assertGreater(abs(r_needed - 0.63), 0.2)
        p_formula = f_sf(4.23, 2, reiter_df(2, 10, 0.63, 21))
        self.assertAlmostEqual(p_formula, 0.0411071, places=6)
        self.assertGreater(abs(p_formula - 0.036), 0.004)
        self.assert_stored(f_sf(4.23, 2, 14.4), "0.036")

    def test_vb53_d3_printed_df2_and_p_value_follow_from_printed_riv(self) -> None:
        """For k = 2, m = 10, r_3 = 766: nu = 18.03 (printed 18), P(9.57) = 0.00147."""
        nu = d1_degrees_of_freedom(2, 10, 766.0)
        self.assert_stored(nu, "18")
        self.assert_stored(f_sf(9.57, 2, nu), "0.00147")
        for stat, riv in ((9.565, 765.5), (9.575, 766.5)):
            p = f_sf(stat, 2, d1_degrees_of_freedom(2, 10, riv))
            self.assertLess(abs(p - 0.00147), 1e-5)

    def test_reiter_df_tends_to_the_large_sample_value(self) -> None:
        """As nu_com grows the small-sample df approaches nu_1 (numerical limit)."""
        k, m, r = 2, 10, 0.63
        large = d1_degrees_of_freedom(k, m, r)
        sizes = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)
        gaps = [large - reiter_df(k, m, r, nu_com) for nu_com in sizes]
        self.assertTrue(all(g > 0.0 for g in gaps))
        self.assertTrue(all(a > b for a, b in zip(gaps, gaps[1:], strict=False)))
        # the gap is of order 1 / nu_com: gap * nu_com settles near 8.57e3
        scaled = [g * n for g, n in zip(gaps, sizes, strict=True)]
        self.assertLess(abs(scaled[-1] - scaled[-2]) / scaled[-1], 1e-3)
        self.assertLess(gaps[-1] / large, 2e-5)
        self.assertEqual(reiter_df(k, m, r, math.inf), large)

    def test_reiter_df_is_below_the_large_sample_value_and_increasing(self) -> None:
        """For finite nu_com the value is below nu_1 and grows with nu_com."""
        for r in (0.1, 0.5, 1.0, 2.0):
            previous = 0.0
            for nu_com in (15.0, 20.0, 40.0, 80.0, 400.0):
                value = reiter_df(2, 10, r, nu_com)
                self.assertLess(value, d1_degrees_of_freedom(2, 10, r))
                self.assertGreater(value, previous)
                previous = value

    def test_no_missing_information_gives_the_observed_value(self) -> None:
        """For r = 0 the degrees of freedom are nu_com (nu_com + 1) / (nu_com + 3)."""
        self.assertAlmostEqual(
            reiter_df(2, 10, 0.0, 21), 21.0 * 22.0 / 24.0, delta=1e-12 * 19.25
        )

    def test_reiter_df_refusals(self) -> None:
        """The expression has a pole at t = 4 and needs c2 > 0."""
        with self.assertRaises(ValueError):
            reiter_df(2, 3, 0.5, 20)  # t = 4
        with self.assertRaises(ValueError):
            reiter_df(1, 11, 0.5, 0.0)
        with self.assertRaises(ValueError):
            reiter_df(2, 10, -0.1, 20)
        with self.assertRaises(ValueError):
            reiter_df(2, 10, 5.0, 12)  # c2 <= 0
        with self.assertRaises(ValueError):
            reiter_df(0, 10, 0.5, 20)

    def test_wald_wrapper_changes_only_the_reference_law(self) -> None:
        """multivariate_wald_d1_reiter keeps D_1 and r_1 and swaps nu and p."""
        estimates = [(1.2, 0.4), (0.8, 0.9), (1.6, 0.2), (1.0, 0.7), (1.4, 0.5)] * 2
        cov = ((0.25, 0.05), (0.05, 0.16))
        pooled = rubin_pool_vector(estimates, [cov] * 10)
        large = multivariate_wald_d1(pooled)
        small = multivariate_wald_d1_reiter(pooled, 30.0)
        self.assertEqual(small.statistic, large.statistic)
        self.assertEqual(small.relative_increase, large.relative_increase)
        nu = reiter_df(2, 10, large.relative_increase, 30.0)
        self.assertEqual(small.df_denominator, nu)
        self.assertAlmostEqual(
            small.p_value, f_sf(large.statistic, 2, nu), delta=1e-12 * small.p_value
        )
        self.assertLess(nu, large.df_denominator)


class ScalarDfTests(unittest.TestCase):
    """The scalar Barnard-Rubin form of the mitml source."""

    def test_mitml_form_equals_the_mice_form_and_rubin_pool(self) -> None:
        """1/(1/nu_m + 1/nu_obs) equals the closed form of mice and rubin_pool."""
        q = [1.2, 0.7, 1.9, 1.1, 0.4, 1.6, 1.0]
        u = [0.8 + 0.05 * i for i in range(7)]
        m = len(q)
        for dfcom in (5.0, 21.0, 200.0):
            pooled = rubin_pool(q, u, complete_data_df=dfcom)
            r = (1.0 + 1.0 / m) * pooled.between / pooled.within
            lam = r / (1.0 + r)
            tmp = (1.0 - lam) * (1.0 + dfcom) * dfcom
            mice_form = (m - 1) * tmp / ((dfcom + 3) * (m - 1) + lam**2 * tmp)
            got = barnard_rubin_df(m, r, dfcom)
            self.assertAlmostEqual(got, mice_form, delta=1e-12 * got)
            self.assertIsNotNone(pooled.df_adjusted)
            self.assertAlmostEqual(got, pooled.df_adjusted, delta=1e-12 * got)
        large = barnard_rubin_df(m, r)
        self.assertAlmostEqual(large, (m - 1) / lam**2, delta=1e-12 * large)

    def test_observed_df_is_the_printed_raghunathan_substitution(self) -> None:
        """nu_obs = (nu_com + 1) nu_com / (nu_com + 3) divided by (1 + r)."""
        self.assertAlmostEqual(
            observed_data_df(21.0, 0.63), 21.0 * 22.0 / 24.0 / 1.63, places=13
        )

    def test_limits_and_refusals(self) -> None:
        """The case r = 0, an infinite nu_com and the argument checks."""
        self.assertEqual(barnard_rubin_df(10, 0.0), math.inf)
        self.assertAlmostEqual(
            barnard_rubin_df(10, 0.0, 21.0), observed_data_df(21.0, 0.0), places=13
        )
        self.assertEqual(barnard_rubin_df(10, 0.4, math.inf), barnard_rubin_df(10, 0.4))
        with self.assertRaises(ValueError):
            barnard_rubin_df(1, 0.4)
        with self.assertRaises(ValueError):
            observed_data_df(0.0, 0.4)
        with self.assertRaises(ValueError):
            observed_data_df(10.0, -1.0)


def _ols(
    x: Sequence[Sequence[float]], y: Sequence[float]
) -> tuple[list[float], float, list[list[float]]]:
    """Return coefficients, residual sum of squares and ``X'X``."""
    n, p = len(x), len(x[0])
    xtx = [
        [math.fsum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)]
        for a in range(p)
    ]
    xty = tuple(math.fsum(x[i][a] * y[i] for i in range(n)) for a in range(p))
    beta = list(solve_spd(tuple(tuple(r) for r in xtx), xty))
    rss = math.fsum(
        (y[i] - math.fsum(x[i][a] * beta[a] for a in range(p))) ** 2 for i in range(n)
    )
    return beta, rss, xtx


class LinearCase(NamedTuple):
    """A known-variance linear model with ``m`` completed outcome vectors."""

    k: int
    est_full: list[tuple[float, ...]]
    est_null: list[tuple[float, ...]]
    tested: list[tuple[float, ...]]
    covariances: list[tuple[tuple[float, ...], ...]]
    ll_full: Callable[[int, Sequence[float]], float]
    ll_null: Callable[[int, Sequence[float]], float]


def _linear_case(noise: float, m: int = 8, n: int = 30, k: int = 2) -> LinearCase:
    """Build the case: ``p = 4`` coefficients, the last ``k`` are tested.

    The error variance is known (1.5), so the log-likelihood is quadratic; the
    design is common to the imputations and only the outcome changes.
    """
    sigma2, p = 1.5, 4
    rng = random.Random(derive_seed(7, "d3-identity", repr(noise)))
    x = [[1.0] + [rng.gauss(0.0, 1.0) for _ in range(p - 1)] for _ in range(n)]
    x0 = [row[: p - k] for row in x]
    base = [rng.gauss(0.0, 1.0) + 0.3 * row[3] for row in x]
    ys = [[v + noise * rng.gauss(0.0, 1.0) for v in base] for _ in range(m)]
    full = [_ols(x, y) for y in ys]
    null = [_ols(x0, y) for y in ys]
    inv = inverse_spd(tuple(tuple(r) for r in full[0][2]))
    block = tuple(
        tuple(sigma2 * inv[a][b] for b in range(p - k, p)) for a in range(p - k, p)
    )

    def make(
        rows: list[list[float]], width: int
    ) -> Callable[[int, Sequence[float]], float]:
        def fn(index: int, theta: Sequence[float]) -> float:
            resid = math.fsum(
                (ys[index][i] - math.fsum(rows[i][a] * theta[a] for a in range(width)))
                ** 2
                for i in range(n)
            )
            return -resid / (2 * sigma2) - 0.5 * n * math.log(2 * math.pi * sigma2)

        return fn

    return LinearCase(
        k,
        [tuple(f[0]) for f in full],
        [tuple(f[0]) for f in null],
        [tuple(f[0][p - k :]) for f in full],
        [block] * m,
        make(x, p),
        make(x0, p - k),
    )


class LikelihoodRatioTests(StoredValueMixin):
    """The Meng-Rubin D_3 statistic."""

    def _d3_and_d1(
        self, noise: float, dfcom: float | None = None
    ) -> tuple[LikelihoodRatioTest, MultivariateWaldTest]:
        """Return D_3 (warnings silenced) and D_1 for the known-variance model."""
        case = _linear_case(noise)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d3 = likelihood_ratio_d3(
                case.ll_full, case.ll_null, case.est_full, case.est_null, case.k, dfcom
            )
        pooled = rubin_pool_vector(case.tested, case.covariances)
        if dfcom is None:
            return d3, multivariate_wald_d1(pooled)
        return d3, multivariate_wald_d1_reiter(pooled, dfcom)

    def test_d3_equals_d1_for_a_normal_linear_model_with_known_variance(self) -> None:
        """Quadratic log-likelihood, common X: D_3, r_3, nu_3 and P_3 equal D_1's.

        Derived here: with ``l_l(theta) = -|y_l - X theta|^2 / (2 sigma^2)`` the
        likelihood-ratio statistic is the Wald statistic, the cross terms of
        the averages vanish, ``d_hat - d_bar = ((m - 1) / m) trace(B U^-1)`` and
        so ``r_3 = r_1`` and ``D_3 = D_1``.
        """
        for noise in (0.3, 1.0, 2.5):
            with self.subTest(noise=noise):
                d3, d1 = self._d3_and_d1(noise)
                for a, b in (
                    (d3.statistic, d1.statistic),
                    (d3.relative_increase, d1.relative_increase),
                    (d3.df_denominator, d1.df_denominator),
                    (d3.p_value, d1.p_value),
                ):
                    self.assertAlmostEqual(a, b, delta=1e-9 * abs(b))

    def test_d3_equals_d1_with_reiter_degrees_of_freedom(self) -> None:
        """The identity also holds when both use Reiter's small-sample df."""
        d3, d1 = self._d3_and_d1(1.0, dfcom=26.0)
        large, _ = self._d3_and_d1(1.0)
        self.assertAlmostEqual(
            d3.df_denominator, d1.df_denominator, delta=1e-9 * d1.df_denominator
        )
        self.assertAlmostEqual(d3.p_value, d1.p_value, delta=1e-9 * d1.p_value)
        self.assertLess(d3.df_denominator, large.df_denominator)

    def test_hand_example_with_a_negative_statistic(self) -> None:
        """With a = (1, 2, 6), b = (0, 1, 2): d_bar = -4, r_3 = 8, D_3 = -4/9.

        With ``l(theta) = -(theta - a_l)^2 / 2`` and ``l_0 = -(theta - b_l)^2 /
        2`` both estimates are maximizers, so ``d_hat = 0``; ``d_bar = mean
        (b_bar - b_l)^2 - mean (a_bar - a_l)^2 = 2/3 - 14/3``.
        """
        a, b = (1.0, 2.0, 6.0), (0.0, 1.0, 2.0)

        def full(index: int, theta: Sequence[float]) -> float:
            return -((theta[0] - a[index]) ** 2) / 2

        def null(index: int, theta: Sequence[float]) -> float:
            return -((theta[0] - b[index]) ** 2) / 2

        with self.assertWarns(UserWarning):
            test = likelihood_ratio_d3(
                full, null, [(v,) for v in a], [(v,) for v in b], 1
            )
        self.assertAlmostEqual(test.d_hat, 0.0, places=14)
        self.assertAlmostEqual(test.d_bar, -4.0, places=14)
        self.assertAlmostEqual(test.raw_relative_increase, 8.0, places=13)
        self.assertAlmostEqual(test.statistic, -4.0 / 9.0, places=14)
        self.assertEqual(test.p_value, 1.0)
        nu = 2 * 2 * (1 + 1 / 8.0) ** 2 / 2  # t = 2 <= 4
        self.assertAlmostEqual(test.df_denominator, nu, places=12)
        self.assertEqual(len(test.warnings), 1)
        self.assertIn("negative", test.warnings[0])

    def test_hand_example_with_a_truncated_relative_increase(self) -> None:
        """With a equal, b = (0, 3, 6): d_bar = 6, raw r_3 = -12, set to 0."""
        b = (0.0, 3.0, 6.0)

        def full(index: int, theta: Sequence[float]) -> float:
            return -((theta[0] - 4.0) ** 2) / 2

        def null(index: int, theta: Sequence[float]) -> float:
            return -((theta[0] - b[index]) ** 2) / 2

        with self.assertWarns(UserWarning):
            test = likelihood_ratio_d3(full, null, [(4.0,)] * 3, [(v,) for v in b], 1)
        self.assertAlmostEqual(test.d_bar, 6.0, places=14)
        self.assertAlmostEqual(test.raw_relative_increase, -12.0, places=13)
        self.assertEqual(test.relative_increase, 0.0)
        self.assertAlmostEqual(test.statistic, 6.0, places=14)
        self.assertEqual(test.df_denominator, math.inf)
        self.assertAlmostEqual(
            test.p_value, chi_square_sf(6.0, 1), delta=1e-12 * test.p_value
        )

    def test_large_relative_increase_issues_the_warning(self) -> None:
        """Between-imputation noise far above sigma gives r_3 > 10 and a warning."""
        case = _linear_case(40.0)
        with self.assertWarns(UserWarning) as caught:
            d3 = likelihood_ratio_d3(
                case.ll_full, case.ll_null, case.est_full, case.est_null, case.k
            )
        d1 = multivariate_wald_d1(rubin_pool_vector(case.tested, case.covariances))
        self.assertGreater(d3.relative_increase, 10.0)
        self.assertGreater(d3.statistic, 0.0)
        self.assertTrue(any("exceeds 10" in w for w in d3.warnings))
        self.assertIn("exceeds 10", str(caught.warning))
        self.assertAlmostEqual(
            d3.relative_increase,
            d1.relative_increase,
            delta=1e-9 * d1.relative_increase,
        )

    def test_d3_refusals(self) -> None:
        """Too few imputations, unequal lists and non-finite values are refused."""

        def zero(index: int, theta: Sequence[float]) -> float:
            return 0.0

        def bad(index: int, theta: Sequence[float]) -> float:
            return math.nan

        with self.assertRaises(ValueError):
            likelihood_ratio_d3(zero, zero, [(1.0,)], [(1.0,)], 1)
        with self.assertRaises(ValueError):
            likelihood_ratio_d3(zero, zero, [(1.0,)] * 3, [(1.0,)] * 2, 1)
        with self.assertRaises(ValueError):
            likelihood_ratio_d3(zero, zero, [(1.0,), (1.0, 2.0)], [(1.0,)] * 2, 1)
        with self.assertRaises(ValueError):
            likelihood_ratio_d3(zero, zero, [(1.0,)] * 3, [(1.0,)] * 3, 0)
        with self.assertRaises(ValueError):
            likelihood_ratio_d3(bad, zero, [(1.0,)] * 3, [(1.0,)] * 3, 1)
        with self.assertRaises(ValueError):
            likelihood_ratio_d3(
                zero, zero, [(1.0,)] * 3, [(1.0,)] * 3, 1, 20.0
            )  # t <= 4


def _impute_and_pool(
    rng: random.Random, n: int, m: int, p_missing: float
) -> tuple[VectorPooledEstimate, int]:
    """Return the pooled slopes of one replicate under the null and ``dfcom``.

    The outcome of ``y = e`` is deleted completely at random with probability
    ``p_missing``; the imputations are proper draws from the Bayesian normal
    linear model fitted to the observed cases (``sigma^2`` from a scaled
    inverse chi-square, coefficients from the conditional normal); the
    complete-data analysis regresses ``y`` on an intercept and two covariates.
    """
    x = [[1.0, rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(n)]
    y = [rng.gauss(0, 1) for _ in range(n)]
    observed = [i for i in range(n) if rng.random() > p_missing]
    seen = set(observed)
    missing = [i for i in range(n) if i not in seen]
    beta_o, rss_o, xtx_o = _ols([x[i] for i in observed], [y[i] for i in observed])
    chol = cholesky(inverse_spd(tuple(tuple(r) for r in xtx_o)))
    dof_o = len(observed) - 3
    estimates, covariances = [], []
    for _ in range(m):
        s = math.sqrt(rss_o / (2.0 * rng.gammavariate(dof_o / 2.0, 1.0)))
        z = [rng.gauss(0, 1) for _ in range(3)]
        draw = [
            beta_o[a] + s * math.fsum(chol[a][c] * z[c] for c in range(3))
            for a in range(3)
        ]
        completed = list(y)
        for i in missing:
            completed[i] = math.fsum(
                x[i][a] * draw[a] for a in range(3)
            ) + s * rng.gauss(0, 1)
        beta, rss, xtx = _ols(x, completed)
        inv = inverse_spd(tuple(tuple(r) for r in xtx))
        s2 = rss / (n - 3)
        estimates.append((beta[1], beta[2]))
        covariances.append(tuple(tuple(s2 * inv[a][c] for c in (1, 2)) for a in (1, 2)))
    return rubin_pool_vector(estimates, covariances), n - 3


class TypeOneErrorTests(unittest.TestCase):
    """Seeded simulation of the type I error of D_1 with both degrees of freedom."""

    def test_small_sample_df_is_less_liberal_than_the_large_sample_df(self) -> None:
        """With n = 25, m = 10, 30 % missing outcomes, k = 2, nominal level 0.05.

        The shares of rejections at 0.05 with the large-sample ``nu_1`` and with
        Reiter's value are reported with their Monte Carlo standard errors
        (``sqrt(p (1 - p) / R)``). Replicates where Reiter's expression is not
        defined (``c2 <= 0``) are counted and left out of both shares.
        """
        reps = 2000
        rng = random.Random(derive_seed(20261203, "wp09f", "type-one"))
        big = small = used = refused = 0
        for _ in range(reps):
            pooled, dfcom = _impute_and_pool(rng, 25, 10, 0.3)
            large = multivariate_wald_d1(pooled)
            try:
                reit = multivariate_wald_d1_reiter(pooled, float(dfcom))
            except ValueError:
                refused += 1
                continue
            used += 1
            big += large.p_value < 0.05
            small += reit.p_value < 0.05
        share_big, share_small = big / used, small / used
        mcse = math.sqrt(0.05 * 0.95 / used)
        self.assertGreater(used, 0.97 * reps)
        # reported (seed above): 0.0841 +- 0.0062 with nu_1, 0.0489 +- 0.0048 with
        # Reiter, on 1985 of 2000 replicates (15 refused), nominal 0.05
        self.assertGreater(share_big, 0.05 + 2 * mcse)
        self.assertLess(share_small, 0.05 + 2 * mcse)
        self.assertLess(share_small, share_big)
        self.assertLess(refused, 0.03 * reps)


if __name__ == "__main__":
    unittest.main()
