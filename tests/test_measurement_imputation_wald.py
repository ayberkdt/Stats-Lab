"""Tests for the pooled multivariate Wald tests of multiply imputed data.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers these statistics. The expected numbers come from two places: the
printed ``D1()`` and ``D2()`` outputs of section 5.3 of van Buuren's book
(stored values, compared within half a unit of the last printed digit; the
data behind them are not printed, so only the parts that follow from printed
inputs are checked) and closed forms recomputed here from equations (5.3) to
(5.9). Test names carry ``VB53`` for the first group.

References:
    [REF-VAN-BUUREN-2018], [REF-RUBIN-1987].

"""

from __future__ import annotations

import math
import unittest

from probstat.inference import chi_square_sf, f_sf
from probstat.measurement import (
    d1_degrees_of_freedom,
    multivariate_wald_d1,
    pool_chi_square_d2,
    rubin_pool,
    rubin_pool_vector,
)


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


def _d2_statistics(m: int, k: int, d2: float, r2: float) -> list[float]:
    """Return ``m`` chi-square statistics with the given ``D_2`` and ``r_2``.

    The square roots are ``c + s z`` with ``z`` standardized to sample
    variance one, ``s^2 = r_2 m / (m + 1)``, and ``c`` solved from ``d_bar``.
    """
    zs = [i - (m - 1) / 2.0 for i in range(m)]
    sd = math.sqrt(math.fsum(z * z for z in zs) / (m - 1))
    s = math.sqrt(r2 * m / (m + 1.0))
    d_bar = k * (d2 * (1.0 + r2) + (m + 1.0) * r2 / (m - 1.0))
    c = math.sqrt(d_bar - s * s * (m - 1.0) / m)
    return [(c + s * z / sd) ** 2 for z in zs]


class PrintedExampleTests(StoredValueMixin):
    """Outputs printed in section 5.3 of the book (nhanes2, m = 10, k = 2)."""

    def test_vb53_d1_p_value_follows_from_printed_statistic_and_df(self) -> None:
        """P(F_{2,14.4} > 4.23) is the printed 0.036 for every rounding of inputs."""
        p_low = f_sf(4.235, 2, 14.35)
        p_mid = f_sf(4.23, 2, 14.4)
        p_high = f_sf(4.225, 2, 14.45)
        self.assert_stored(p_mid, "0.036")
        # the rounding box of the printed inputs must overlap 0.036 +- 0.0005
        self.assertLess(p_low, 0.0365)
        self.assertGreater(p_high, 0.0355)

    def test_vb53_d1_equation_54_differs_from_printed_small_sample_df(self) -> None:
        """Equation (5.4) with k = 2, m = 10, r = 0.63 gives 85.38, not 14.4.

        The printed df2 of 14.4 uses the small-sample degrees of freedom of
        Reiter (dfcom = 21), whose formula the section does not print.
        """
        t = 2 * 9
        expected = 4.0 + (t - 4) * (1.0 + (1.0 - 2.0 / t) / 0.63) ** 2
        nu1 = d1_degrees_of_freedom(2, 10, 0.63)
        self.assertAlmostEqual(nu1, expected, delta=1e-12 * expected)
        self.assertAlmostEqual(nu1, 85.3764887, places=6)
        self.assertGreater(nu1, 14.4)

    def test_vb53_d2_nu2_from_printed_relative_increase(self) -> None:
        """nu_2 of equation (5.9) for r_2 = 1.81, k = 2, m = 10 is printed 17.6."""
        stats = _d2_statistics(10, 2, 2.26, 1.81)
        test = pool_chi_square_d2(stats, 2)
        self.assertAlmostEqual(test.relative_increase, 1.81, places=12)
        self.assertAlmostEqual(test.statistic, 2.26, places=12)
        expected = 2.0 ** (-0.3) * 9.0 * (1.0 + 1.0 / 1.81) ** 2
        self.assertAlmostEqual(test.df_denominator, expected, delta=1e-12 * expected)
        self.assert_stored(test.df_denominator, "17.6")

    def test_vb53_d2_p_value_from_printed_statistic(self) -> None:
        """P_2 for D_2 = 2.26, k = 2, nu_2 = 17.62 is the printed 0.134."""
        stats = _d2_statistics(10, 2, 2.26, 1.81)
        test = pool_chi_square_d2(stats, 2)
        self.assertAlmostEqual(
            test.p_value, f_sf(2.26, 2, test.df_denominator), delta=1e-12
        )
        self.assert_stored(test.p_value, "0.134")


class MultivariateWaldTests(unittest.TestCase):
    """Closed-form checks of D1."""

    def test_hand_computed_two_component_case(self) -> None:
        """With m = 2, k = 2, U = I: r_1 = 7.5, D_1 = 20/17, second branch of (5.4)."""
        q = [(1.0, 2.0), (3.0, 6.0)]
        u = [((1.0, 0.0), (0.0, 1.0))] * 2
        test = multivariate_wald_d1(rubin_pool_vector(q, u))
        self.assertAlmostEqual(test.relative_increase, 7.5, places=12)
        self.assertAlmostEqual(test.statistic, 20.0 / 17.0, places=12)
        t = 2.0
        nu1 = t * 1.5 * (1.0 + 1.0 / 7.5) ** 2 / 2.0
        self.assertAlmostEqual(test.df_denominator, nu1, places=12)
        self.assertEqual((test.k, test.m, test.df_numerator), (2, 2, 2))
        self.assertAlmostEqual(
            test.p_value, f_sf(20.0 / 17.0, 2, nu1), delta=1e-12 * test.p_value
        )
        self.assertAlmostEqual(test.total_covariance[0][0], 8.5, places=12)
        self.assertAlmostEqual(test.total_covariance[0][1], 0.0, places=12)

    def test_scalar_case_is_the_squared_rubin_statistic(self) -> None:
        """For k = 1, T~ equals T of rubin_pool and D_1 = (Q_bar - Q_0)^2 / T."""
        q = [(1.2,), (0.7,), (1.9,), (1.1,), (0.4,), (1.6,), (1.0,)]
        u = [((0.8 + 0.05 * i,),) for i in range(7)]
        pooled = rubin_pool_vector(q, u)
        scalar = rubin_pool([row[0] for row in q], [mat[0][0] for mat in u])
        test = multivariate_wald_d1(pooled, null_value=[0.5])
        total = scalar.total
        self.assertAlmostEqual(test.total_covariance[0][0], total, delta=1e-12 * total)
        expected = (scalar.estimate - 0.5) ** 2 / total
        self.assertAlmostEqual(test.statistic, expected, delta=1e-12 * expected)
        r1 = 1.0 / 1.0 * (1.0 + 1.0 / 7.0) * pooled.between[0][0] / pooled.within[0][0]
        t = 6
        nu1 = 4.0 + (t - 4) * (1.0 + (1.0 - 2.0 / t) / r1) ** 2
        self.assertAlmostEqual(test.df_denominator, nu1, delta=1e-12 * nu1)
        self.assertAlmostEqual(
            test.p_value, f_sf(expected, 1, nu1), delta=1e-12 * test.p_value
        )

    def test_invariance_under_linear_change_of_parameters(self) -> None:
        """D_1, r_1 and nu_1 do not change under Q -> A Q, U -> A U A'."""
        q = [(1.0, 2.0, 0.5), (3.0, 6.5, 0.1), (2.0, 4.0, 0.9), (2.5, 3.0, 0.2)]
        u = [
            ((2.0, 0.3, 0.1), (0.3, 1.0, 0.2), (0.1, 0.2, 0.5)),
            ((2.2, 0.2, 0.0), (0.2, 1.1, 0.1), (0.0, 0.1, 0.6)),
            ((1.8, 0.4, 0.2), (0.4, 0.9, 0.3), (0.2, 0.3, 0.4)),
            ((2.1, 0.1, 0.1), (0.1, 1.2, 0.2), (0.1, 0.2, 0.55)),
        ]
        a = ((1.0, 2.0, 0.0), (0.0, 1.0, -1.0), (3.0, 0.0, 1.0))

        def mv(vec: tuple[float, ...]) -> tuple[float, ...]:
            return tuple(sum(a[i][j] * vec[j] for j in range(3)) for i in range(3))

        def sandwich(
            mat: tuple[tuple[float, ...], ...],
        ) -> tuple[tuple[float, ...], ...]:
            am = [
                [sum(a[i][k] * mat[k][j] for k in range(3)) for j in range(3)]
                for i in range(3)
            ]
            return tuple(
                tuple(sum(am[i][k] * a[j][k] for k in range(3)) for j in range(3))
                for i in range(3)
            )

        base = multivariate_wald_d1(rubin_pool_vector(q, u))
        moved = multivariate_wald_d1(
            rubin_pool_vector([mv(row) for row in q], [sandwich(mat) for mat in u])
        )
        self.assertAlmostEqual(
            moved.statistic, base.statistic, delta=1e-9 * base.statistic
        )
        self.assertAlmostEqual(
            moved.relative_increase,
            base.relative_increase,
            delta=1e-9 * base.relative_increase,
        )
        self.assertAlmostEqual(
            moved.df_denominator, base.df_denominator, delta=1e-9 * base.df_denominator
        )

    def test_components_equal_the_pooled_subvector(self) -> None:
        """Testing components (0, 2) equals testing the pooled 2-vector."""
        q = [(1.0, 2.0, 0.5), (3.0, 6.5, 0.1), (2.0, 4.0, 0.9), (2.5, 3.0, 0.2)]
        u = [
            ((2.0, 0.3, 0.1), (0.3, 1.0, 0.2), (0.1, 0.2, 0.5)),
            ((2.2, 0.2, 0.0), (0.2, 1.1, 0.1), (0.0, 0.1, 0.6)),
            ((1.8, 0.4, 0.2), (0.4, 0.9, 0.3), (0.2, 0.3, 0.4)),
            ((2.1, 0.1, 0.1), (0.1, 1.2, 0.2), (0.1, 0.2, 0.55)),
        ]
        sub_q = [(row[0], row[2]) for row in q]
        sub_u = [((m[0][0], m[0][2]), (m[2][0], m[2][2])) for m in u]
        direct = multivariate_wald_d1(rubin_pool_vector(sub_q, sub_u))
        picked = multivariate_wald_d1(rubin_pool_vector(q, u), components=(0, 2))
        self.assertEqual(picked.k, 2)
        for name in ("statistic", "relative_increase", "df_denominator", "p_value"):
            want = getattr(direct, name)
            self.assertAlmostEqual(getattr(picked, name), want, delta=1e-12 * want)
        shifted = multivariate_wald_d1(
            rubin_pool_vector(q, u), null_value=[2.0, 0.5], components=(0, 2)
        )
        self.assertNotAlmostEqual(shifted.statistic, picked.statistic)

    def test_no_between_variance_gives_chi_square_limit(self) -> None:
        """With B = 0, r_1 = 0, nu_1 = inf and k D_1 ~ chi-square_k."""
        u = ((2.0, 0.5), (0.5, 1.0))
        pooled = rubin_pool_vector([(1.0, 2.0)] * 3, [u] * 3)
        test = multivariate_wald_d1(pooled)
        self.assertEqual(test.relative_increase, 0.0)
        self.assertTrue(math.isinf(test.df_denominator))
        det = 2.0 * 1.0 - 0.25
        quad = (1.0 * 1.0 * 1.0 - 2 * 0.5 * 1.0 * 2.0 + 2.0 * 4.0) / det
        self.assertAlmostEqual(test.statistic, quad / 2.0, places=12)
        self.assertAlmostEqual(
            test.p_value, chi_square_sf(quad, 2), delta=1e-12 * test.p_value
        )

    def test_refusals(self) -> None:
        """Bad degrees-of-freedom inputs and component sets are refused."""
        ident = ((1.0, 0.0), (0.0, 1.0))
        pooled = rubin_pool_vector([(1.0, 2.0), (2.0, 1.0)], [ident] * 2)
        with self.assertRaisesRegex(ValueError, "distinct"):
            multivariate_wald_d1(pooled, components=(0, 0))
        with self.assertRaisesRegex(ValueError, "out of range"):
            multivariate_wald_d1(pooled, components=(0, 2))
        with self.assertRaisesRegex(ValueError, "one entry"):
            multivariate_wald_d1(pooled, null_value=[0.0])
        singular = rubin_pool_vector(
            [(1.0, 1.0), (2.0, 2.0)], [((1.0, 1.0), (1.0, 1.0))] * 2
        )
        with self.assertRaisesRegex(ValueError, "positive definite"):
            multivariate_wald_d1(singular)
        with self.assertRaisesRegex(ValueError, "at least two"):
            d1_degrees_of_freedom(1, 1, 0.5)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            d1_degrees_of_freedom(1, 5, -0.1)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            d1_degrees_of_freedom(0, 5, 0.5)

    def test_degrees_of_freedom_branches(self) -> None:
        """Both branches of (5.4) recomputed, and continuity-free limits."""
        # t = k (m - 1) = 4 uses the second branch (t > 4 is strict)
        r = 0.8
        want = 4.0 * (1.0 + 1.0 / 2.0) * (1.0 + 1.0 / r) ** 2 / 2.0
        self.assertAlmostEqual(d1_degrees_of_freedom(2, 3, r), want, places=12)
        # t = 5 uses the first branch
        want = 4.0 + 1.0 * (1.0 + (1.0 - 2.0 / 5.0) / r) ** 2
        self.assertAlmostEqual(d1_degrees_of_freedom(1, 6, r), want, places=12)
        self.assertTrue(math.isinf(d1_degrees_of_freedom(3, 10, 0.0)))
        # large r_1: nu_1 tends to 4 + (t - 4) from above
        self.assertAlmostEqual(d1_degrees_of_freedom(2, 10, 1e12), 18.0, places=6)


class PooledStatisticTests(unittest.TestCase):
    """Closed-form checks of D2."""

    def test_hand_computed_k1(self) -> None:
        """For d = (1, 4, 9): r_2 = 4/3, D_2 = 6/7, nu_2 = 6.125."""
        test = pool_chi_square_d2([1.0, 4.0, 9.0], 1)
        self.assertAlmostEqual(test.mean_statistic, 14.0 / 3.0, places=12)
        self.assertAlmostEqual(test.relative_increase, 4.0 / 3.0, places=12)
        self.assertAlmostEqual(test.statistic, 6.0 / 7.0, places=12)
        self.assertAlmostEqual(test.df_denominator, 6.125, places=12)
        self.assertAlmostEqual(
            test.p_value, f_sf(6.0 / 7.0, 1, 6.125), delta=1e-12 * test.p_value
        )

    def test_hand_computed_k3_uses_k_power(self) -> None:
        """The factor k^(-3/m) of (5.9) is applied: k = 3, m = 3 gives 1/3."""
        test = pool_chi_square_d2([1.0, 4.0, 9.0], 3)
        r2 = 4.0 / 3.0
        d2 = (14.0 / 9.0 - 2.0 * r2) / (1.0 + r2)
        nu2 = (1.0 / 3.0) * 2.0 * (1.0 + 1.0 / r2) ** 2
        self.assertAlmostEqual(test.statistic, d2, places=12)
        self.assertAlmostEqual(test.df_denominator, nu2, places=12)

    def test_equal_statistics_give_chi_square_limit(self) -> None:
        """Identical statistics: r_2 = 0, nu_2 = inf, D_2 = d / k."""
        test = pool_chi_square_d2([6.0, 6.0, 6.0, 6.0], 2)
        self.assertEqual(test.relative_increase, 0.0)
        self.assertTrue(math.isinf(test.df_denominator))
        self.assertAlmostEqual(test.statistic, 3.0, places=12)
        self.assertAlmostEqual(
            test.p_value, chi_square_sf(6.0, 2), delta=1e-12 * test.p_value
        )

    def test_negative_d2_has_p_value_one(self) -> None:
        """A very spread sample gives D_2 < 0 and P_2 = 1."""
        test = pool_chi_square_d2([0.0, 0.0, 4.0], 1)
        self.assertLess(test.statistic, 0.0)
        self.assertEqual(test.p_value, 1.0)

    def test_refusals(self) -> None:
        """Too few, negative or nonfinite statistics and a bad k are refused."""
        with self.assertRaisesRegex(ValueError, "at least two"):
            pool_chi_square_d2([1.0], 1)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            pool_chi_square_d2([1.0, -1.0], 1)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            pool_chi_square_d2([1.0, 2.0], 0)
        with self.assertRaises(ValueError):
            pool_chi_square_d2([1.0, math.inf], 1)


if __name__ == "__main__":
    unittest.main()
