"""Worked examples of GUM, JCGM 101/102, GUM-5 and NIST TN 1900 as tests.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name. Analytic values are compared at relative 1e-12 with the
formula recomputed here; stored decimals within half a unit of their last
digit. Monte Carlo runs are only independent checks, with a fixed seed and a
tolerance of four standard errors (of this run and, where the fixture stores
it, of the fixture's run), never expected values themselves. A tolerance for
an interval endpoint comes from batch or replicate scatter.

References:
    [REF-JCGM-100-2008], [REF-JCGM-101-2008], [REF-JCGM-102-2011],
    [REF-JCGM-GUM-5-2026], [REF-POSSOLO-2015].

"""

from __future__ import annotations

import math
import statistics
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.numerics import admath
from uncertis.stats.distributions import Normal, StudentT, Triangular, Uniform
from uncertis.uq import (
    ArcsineLaw,
    CurvilinearTrapezoid,
    adaptive_monte_carlo_budget,
    batch_standard_deviations,
    bivariate_normal_box_factor,
    bivariate_normal_box_probability,
    bonferroni_box_factor,
    chi_square_radius,
    compare_intervals,
    complex_product,
    complex_quotient,
    draw_multivariate_normal,
    draw_multivariate_t,
    flag_repeated_inputs,
    gaussian_summary_check,
    highest_density_region,
    joint_box_halfwidth,
    joint_coverage_factors,
    linearization_table,
    matrix_definiteness,
    moments_exist,
    monte_carlo_vector,
    numerical_tolerance,
    polar_to_rectangular,
    propagate_gum,
    propagate_samples,
    rice_moments,
    sample_coverage_intervals,
    scaled_student_t,
    signed_rank_interval,
    smallest_degrees_of_freedom,
    type_a_evaluation,
    type_a_vector_evaluation,
    type_b_standard_uncertainty,
    uniform_sum_cdf,
    uniform_sum_quantile,
    welch_satterthwaite,
    welch_satterthwaite_correlated,
)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, scaled for an exponent if present.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


def diagonal(variances: Sequence[float]) -> list[list[float]]:
    """Return the diagonal covariance of independent inputs.

    Args:
        variances: Variances.

    Returns:
        The covariance matrix.

    References:
        [EQ-MEAS-GUM-003]. No mathematical equation is evaluated.

    """
    n = len(variances)
    return [[variances[i] if i == j else 0.0 for j in range(n)] for i in range(n)]


def sd_standard_error(column: Sequence[float]) -> float:
    """Return the large-sample standard error of a sample standard deviation.

    Args:
        column: Sample values.

    Returns:
        ``sd sqrt((kurtosis - 1) / (4 M))`` with the non-excess kurtosis.

    References:
        [REF-JCGM-101-2008, Section 7.6].

    """
    m = len(column)
    mean = math.fsum(column) / m
    dev = [v - mean for v in column]
    var = math.fsum(d * d for d in dev) / m
    kurtosis = math.fsum(d**4 for d in dev) / m / var**2
    return math.sqrt(var) * math.sqrt(max(kurtosis - 1.0, 0.0) / (4.0 * m))


def endpoint_standard_errors(
    column: Sequence[float], probability: float, batches: int = 5
) -> tuple[float, float]:
    """Return standard errors of the symmetric interval endpoints from batches.

    Args:
        column: Sample values in draw order.
        probability: Coverage probability.
        batches: Number of equal consecutive batches.

    Returns:
        ``sd(batch endpoints) / sqrt(batches)`` for the lower and upper end.

    References:
        [REF-JCGM-101-2008, Section 7.9].

    """
    size = len(column) // batches
    lows, highs = [], []
    for k in range(batches):
        symmetric, _ = sample_coverage_intervals(
            column[k * size : (k + 1) * size], probability
        )
        lows.append(symmetric[0])
        highs.append(symmetric[1])
    root = math.sqrt(batches)
    return statistics.stdev(lows) / root, statistics.stdev(highs) / root


def six_significant_tolerance(value: float) -> float:
    """Return half a unit of the sixth significant digit of ``value``.

    Args:
        value: A stored value rounded to six significant digits.

    Returns:
        The rounding tolerance; ``1e-12`` for zero.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    if value == 0.0:
        return 1e-12
    return 0.5 * 10.0 ** (math.floor(math.log10(abs(value))) - 5)


class ExampleTestCase(unittest.TestCase):
    """Comparisons with stored decimals and Monte Carlo errors."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )

    def assertRel(self, actual: float, expected: float, tol: float = 1e-12) -> None:
        """Assert agreement with a formula recomputed in the test.

        Args:
            actual: Library value.
            expected: Formula value.
            tol: Relative tolerance.

        References:
            [REF-JCGM-100-2008]. No mathematical equation is evaluated.

        """
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=tol, abs_tol=1e-300),
            f"{actual} vs {expected}",
        )

    def assertMonteCarlo(
        self,
        actual: float,
        expected: float,
        standard_error: float,
        *,
        reference_error: float = 0.0,
        extra: float = 0.0,
    ) -> None:
        """Assert a Monte Carlo value is within four standard errors.

        Args:
            actual: Value from this run.
            expected: Stored value of the fixture.
            standard_error: Standard error of this run.
            reference_error: Standard error of the fixture's own run.
            extra: Additional allowance, such as half a unit of a stored digit.

        References:
            [REF-JCGM-101-2008, Section 7.9]. No mathematical equation is
            evaluated.

        """
        tolerance = 4.0 * math.hypot(standard_error, reference_error) + extra
        self.assertLessEqual(
            abs(actual - expected), tolerance, msg=f"{actual} vs {expected}"
        )


# --------------------------------------------------------- input laws


class InputLawTests(ExampleTestCase):
    """Arcsine and curvilinear trapezoidal laws and the t law with a sd."""

    def test_fx_03_jcgm101_gauge_arcsine_law(self) -> None:
        """FX-03-JCGM101-GAUGE Delta: U-shaped on [-0.5, 0.5], sd 0.5/sqrt 2."""
        law = ArcsineLaw(0.0, 0.5)
        self.assertRel(law.variance, 0.25 / 2.0)
        self.assertRel(
            math.sqrt(law.variance), type_b_standard_uncertainty(0.5, "arcsine")
        )
        self.assertLess(abs(law.quantile(0.5)), 1e-15)
        self.assertRel(law.quantile(0.25), -0.5 * math.cos(math.pi / 4.0))
        draws = law.sample(20000, seed=5)
        self.assertTrue(all(-0.5 <= v <= 0.5 for v in draws))
        self.assertMonteCarlo(
            statistics.pstdev(draws), math.sqrt(law.variance), sd_standard_error(draws)
        )

    def test_fx_03_jcgm101_gauge_ctrap_law(self) -> None:
        """FX-03-JCGM101-GAUGE dtheta: CTrap(-0.05, 0.05, 0.025) variance and cdf."""
        law = CurvilinearTrapezoid(-0.05, 0.05, 0.025)
        self.assertRel(law.variance, 0.1**2 / 12.0 + 0.025**2 / 9.0)
        self.assertStored(math.sqrt(law.variance), "0.030046")
        self.assertRel(law.cdf(0.0), 0.5)
        self.assertRel(law.cdf(0.01) + law.cdf(-0.01), 1.0)
        self.assertEqual(law.cdf(-0.0751), 0.0)
        self.assertRel(law.cdf(0.0751), 1.0)
        for p in (0.001, 0.2, 0.5, 0.97):
            self.assertRel(law.cdf(law.quantile(p)), p, 1e-10)
        # edge d = 0 is the rectangle
        rect = CurvilinearTrapezoid(-1.0, 1.0, 0.0)
        self.assertRel(rect.cdf(0.5), 0.75)
        # the sampled variance agrees with (b - a)^2 / 12 + d^2 / 9
        draws = law.sample(30000, seed=7)
        self.assertMonteCarlo(
            statistics.pvariance(draws),
            law.variance,
            2.0 * law.variance * math.sqrt(0.5 / 30000),
        )
        with self.assertRaises(ValueError):
            CurvilinearTrapezoid(0.0, 1.0, 0.6)

    def test_fx_03_tn1900_e13_scaled_t_keeps_the_standard_deviation(self) -> None:
        """FX-03-TN1900-E13: t3 inputs scaled to the same standard deviation."""
        law = scaled_student_t(3, 10.0, 2.0)
        self.assertEqual(law.nu, 3)
        self.assertRel(law.sigma * math.sqrt(3.0), 2.0)
        with self.assertRaises(ValueError):
            scaled_student_t(2, 0.0, 1.0)
        self.assertFalse(moments_exist(2.0))
        self.assertTrue(moments_exist(3.0))
        self.assertEqual(smallest_degrees_of_freedom([Normal(0, 1), law]), 3)
        self.assertIsNone(smallest_degrees_of_freedom([Normal(0, 1)]))


# --------------------------------------------- Type A, B and budgets


class BudgetExampleTests(ExampleTestCase):
    """Closed-form budgets of the GUM, TN 1900 and GUM-5 examples."""

    def test_fx_03_tn1900_e2_type_a_and_walsh_interval(self) -> None:
        """FX-03-TN1900-E2: 22 readings, Student and Wilcoxon 95 % intervals."""
        t = [
            18.75, 28.25, 25.75, 28.0, 28.5, 20.75, 21.0, 22.75, 18.5, 27.25,
            20.75, 26.5, 28.0, 23.25, 28.0, 21.75, 26.0, 26.5, 28.0, 33.25,
            32.0, 29.5,
        ]  # fmt: skip
        a = type_a_evaluation(t)
        self.assertStored(a.mean, "25.59090909")
        self.assertStored(a.s, "4.092345828")
        self.assertStored(a.u_mean, "0.872491062")
        k = float(StudentT(21).quantile(0.975))
        self.assertStored(k, "2.079613845")
        self.assertStored(a.mean - k * a.u_mean, "23.7764646")
        self.assertStored(a.mean + k * a.u_mean, "27.40535358")
        w = signed_rank_interval(t, 0.95)
        self.assertEqual(w.critical_value, 65)
        self.assertEqual(w.count, 22 * 23 // 2)
        self.assertEqual((w.lower, w.upper), (23.625, 27.625))
        self.assertGreaterEqual(w.achieved_coverage, 0.95)
        with self.assertRaises(ValueError):
            signed_rank_interval([1.0, 2.0, 3.0], 0.95)

    def test_fx_03_gum_h1_budget_second_order_and_dof(self) -> None:
        """FX-03-GUM-H1: 25, 9.664, 2.887, 16.6 nm; uc 31.66; 33.8; nu_eff 16.74."""
        l_s, d, alpha_s, theta = 50_000_623.0, 215.0, 11.5e-6, -0.1
        u_ls = type_b_standard_uncertainty(75.0, "normal", coverage_factor=3.0)
        u_dbar = 13.0 / math.sqrt(5.0)
        u_d1 = type_b_standard_uncertainty(10.0, "normal", coverage_factor=2.57)
        u_d2 = type_b_standard_uncertainty(20.0, "normal", coverage_factor=3.0)
        u_d = math.sqrt(u_dbar**2 + u_d1**2 + u_d2**2)
        u_as = type_b_standard_uncertainty(2e-6, "rectangular")
        u_th = math.hypot(0.2, type_b_standard_uncertainty(0.5, "arcsine"))
        u_da = type_b_standard_uncertainty(1e-6, "rectangular")
        u_dt = type_b_standard_uncertainty(0.05, "rectangular")
        u = [u_ls, u_d, u_as, u_th, u_da, u_dt]

        def model(z: Sequence[Any]) -> Any:
            """Return model (H.3), ``l = lS + d - lS (da theta + aS dt)``.

            References:
                [REF-JCGM-100-2008, Section H.1].

            """
            return z[0] + z[1] - z[0] * (z[4] * z[3] + z[2] * z[5])

        x = [l_s, d, alpha_s, theta, 0.0, 0.0]
        cov = diagonal([v * v for v in u])
        first = propagate_gum(model, x, cov)
        assert first.contributions is not None
        c = first.contributions
        self.assertRel(c[2], 0.0)
        self.assertStored(abs(c[0]), "25.0")
        self.assertStored(abs(c[1]), "9.664")
        self.assertStored(abs(c[4]), "2.887")
        self.assertStored(abs(c[5]), "16.6")
        self.assertRel(abs(c[4]), l_s * abs(theta) * u_da)
        self.assertRel(abs(c[5]), l_s * alpha_s * u_dt)
        self.assertStored(first.u**2, "1002.2")
        self.assertStored(first.u, "31.66")
        self.assertStored(first.estimate[0] / 1e6, "50.000838")
        second = propagate_gum(model, x, cov, order=2)
        terms = second.second_order_terms
        assert terms is not None
        self.assertStored(terms[(3, 4)], "11.73")
        self.assertStored(terms[(2, 5)], "1.667")
        self.assertRel(terms[(3, 4)], l_s * u_da * u_th, 1e-9)
        self.assertRel(terms[(2, 5)], l_s * u_as * u_dt, 1e-9)
        self.assertStored(second.u, "33.8")
        self.assertEqual(second.estimate, first.estimate)
        # exact variance of the bilinear term l_s da theta, mean theta = -0.1
        bilinear = l_s**2 * u_da**2 * (u_th**2 + theta**2)
        self.assertRel(c[4] ** 2 + terms[(3, 4)] ** 2, bilinear, 1e-9)
        # degrees of freedom (Welch-Satterthwaite)
        nu_d = welch_satterthwaite([u_dbar, u_d1, u_d2], [24, 5, 8]).effective_dof
        self.assertStored(nu_d, "25.62")
        nu = welch_satterthwaite(
            [c[0], c[1], c[4], c[5]], [18.0, nu_d, 50.0, 2.0]
        ).effective_dof
        self.assertStored(nu, "16.74")
        self.assertEqual(math.floor(nu), 16)

    def test_fx_03_gum_h1_bilinear_variance_monte_carlo_check(self) -> None:
        """FX-03-GUM-H1: the bilinear-term variance is confirmed by simulation."""
        l_s = 50_000_623.0
        u_da = 1e-6 / math.sqrt(3.0)
        u_th = math.hypot(0.2, 0.5 / math.sqrt(2.0))
        laws = [Uniform(-1e-6, 1e-6), Normal(-0.1, 0.2), ArcsineLaw(0.0, 0.5)]
        summary = monte_carlo_vector(
            lambda z: l_s * z[0] * (z[1] + z[2]), laws, size=20000, seed=100
        )
        o = summary.outputs[0]
        assert o.standard_uncertainty is not None
        expected = l_s * u_da * math.sqrt(u_th**2 + 0.1**2)
        self.assertMonteCarlo(
            o.standard_uncertainty, expected, sd_standard_error(summary.columns[0])
        )

    def test_fx_03_gum5_ex3_glucose_relative_molecular_mass(self) -> None:
        """FX-03-GUM5-EX3: Mr 180.1557 with u 0.00381 from three rectangles."""
        intervals = {"H": (1.00784, 1.00811), "C": (12.0096, 12.0116)}
        intervals["O"] = (15.99903, 15.99977)
        coefficients = {"H": 12.0, "C": 6.0, "O": 6.0}
        names = list(intervals)
        mid = [0.5 * sum(intervals[k]) for k in names]
        u = [
            type_b_standard_uncertainty(
                0.5 * (intervals[k][1] - intervals[k][0]), "rectangular"
            )
            for k in names
        ]
        stored = {"H": "7.79e-05", "C": "0.000577", "O": "0.000214"}
        for name, ui in zip(names, u, strict=True):
            self.assertStored(ui, stored[name])
        coef = [coefficients[k] for k in names]

        def model(z: Sequence[Any]) -> Any:
            """Return ``12 A(H) + 6 A(C) + 6 A(O)``.

            References:
                [REF-JCGM-GUM-5-2026, Example 3].

            """
            return sum(c * v for c, v in zip(coef, z, strict=True))

        r = propagate_gum(model, mid, diagonal([v * v for v in u]))
        self.assertStored(r.estimate[0], "180.1557")
        self.assertStored(r.u, "0.00381")
        self.assertRel(
            r.u, math.sqrt(sum((c * v) ** 2 for c, v in zip(coef, u, strict=True)))
        )

    def test_fx_03_gum5_ex14_linearization_table(self) -> None:
        """FX-03-GUM5-EX14: Table 14.1 and the largest difference 0.01123 kBq."""

        def model(z: Sequence[Any]) -> Any:
            """Return the decay-corrected activity ``A0 exp(-dt ln 2 / T)``.

            References:
                [REF-JCGM-GUM-5-2026, Example 14].

            """
            return z[0] * admath.exp(-2.73 * math.log(2.0) / z[1])

        table = linearization_table(model, [11.45, 32.9], [0.05, 1.4], 1)
        stored = [
            ("28.7", "10.7306", "10.7194", "0.01123"),
            ("30.1", "10.7571", "10.7523", "0.004768"),
            ("31.5", "10.7836", "10.7824", "0.001141"),
            ("32.9", "10.81", "10.81", "0.0"),
            ("34.3", "10.8365", "10.8354", "0.00105"),
            ("35.7", "10.8629", "10.8589", "0.00404"),
            ("37.1", "10.8894", "10.8806", "0.008756"),
        ]
        self.assertEqual(len(table.rows), 7)
        for row, (value, linear, exact, diff) in zip(table.rows, stored, strict=True):
            self.assertLessEqual(abs(row.value - float(value)), 1e-9)
            self.assertLessEqual(
                abs(row.linear - float(linear)),
                six_significant_tolerance(float(linear)),
            )
            self.assertLessEqual(
                abs(row.exact - float(exact)), six_significant_tolerance(float(exact))
            )
            self.assertLessEqual(
                abs(row.difference - float(diff)), half_unit(diff) * 1.0001
            )
        self.assertStored(table.sensitivity, "0.0188983")
        self.assertStored(table.standard_uncertainty, "0.05411")
        self.assertStored(table.largest_difference, "0.01123")
        # the clause names the wrong side: the largest difference is at -3 u
        self.assertEqual(table.largest_multiple, -3.0)
        self.assertGreater(table.rows[0].difference, table.rows[-1].difference)
        self.assertRel(
            table.ratio, table.largest_difference / table.standard_uncertainty
        )
        self.assertIsNone(table.accepted)
        self.assertTrue(
            linearization_table(
                model, [11.45, 32.9], [0.05, 1.4], 1, tolerance=0.05411
            ).accepted
        )
        self.assertFalse(
            linearization_table(
                model, [11.45, 32.9], [0.05, 1.4], 1, tolerance=0.005
            ).accepted
        )
        # the nonlinearity indicator of GUM-5: relative u of the decay correction
        indicator = math.log(2.0) * (1.4 / 32.9) * (2.73 / 32.9)
        self.assertStored(indicator, "0.002448")
        e = math.exp(-2.73 * math.log(2.0) / 32.9)
        self.assertStored(e, "0.944106")
        first = propagate_gum(model, [11.45, 32.9], diagonal([0.05**2, 1.4**2]))
        self.assertStored(first.estimate[0], "10.81")
        with self.assertRaises(ValueError):
            linearization_table(lambda z: (z[0], z[1]), [1.0, 2.0], [0.1, 0.1], 0)

    def test_fx_03_gum5_ex14_monte_carlo_standard_deviation(self) -> None:
        """FX-03-GUM5-EX14: simulated sd 0.05412 agrees with the law of propagation."""
        s = monte_carlo_vector(
            lambda z: z[0] * math.exp(-2.73 * math.log(2.0) / z[1]),
            [Normal(11.45, 0.05), Normal(32.9, 1.4)],
            size=20000,
            seed=14,
        )
        sd = s.outputs[0].standard_uncertainty
        assert sd is not None
        self.assertMonteCarlo(sd, 0.05412, sd_standard_error(s.columns[0]), extra=5e-6)

    def test_fx_03_gum5_ex15_breaking_force_guf_and_mcm_inputs(self) -> None:
        """FX-03-GUM5-EX15: GUF 9.912 kN, U 19.43, nu_eff 1.848e5; MCM scale 1.751."""
        force = [10006.0, 10007.0, 10005.0, 10008.0, 10003.0, 10005.0]
        widths = [6.8, 8.2, 8.7, 10.2]
        a = type_a_evaluation(force)
        self.assertStored(a.mean, "10005.67")
        self.assertStored(a.s, "1.751")
        self.assertStored(a.u_mean, "0.7149")
        parts = [a.u_mean] + [
            type_b_standard_uncertainty(w, "rectangular") for w in widths
        ]
        ws = welch_satterthwaite(parts, [5.0] + [math.inf] * 4)
        self.assertStored(ws.combined, "9.912")
        self.assertStored(1.96 * ws.combined, "19.43")
        self.assertLessEqual(abs(ws.effective_dof - 184800.0), 50.0)  # 4 digits
        self.assertGreater(ws.effective_dof, 1e5)
        # the Monte Carlo row uses the t scale s, not s / sqrt(6)
        analytic = math.sqrt(a.s**2 * 5.0 / 3.0 + sum(w * w / 3.0 for w in widths))
        self.assertStored(analytic, "10.141")
        laws = [StudentT(5, a.mean, a.s)] + [Uniform(-w, w) for w in widths]
        s = monte_carlo_vector(
            lambda z: z[0] - z[1] - z[2] - z[3] - z[4], laws, size=20000, seed=15
        )
        o = s.outputs[0]
        assert o.standard_uncertainty is not None
        self.assertMonteCarlo(
            o.standard_uncertainty, analytic, sd_standard_error(s.columns[0])
        )
        lo, hi = o.symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(s.columns[0], 0.95)
        self.assertMonteCarlo(lo, 9986.023, e_lo, extra=0.05)
        self.assertMonteCarlo(hi, 10025.32, e_hi, extra=0.05)
        # GUF and MCM are not of the same model: the sds differ by more than 2 %
        self.assertGreater(analytic / ws.combined, 1.02)

    def test_fx_03_gum5_ex5_repeated_inputs_are_one_quantity(self) -> None:
        """FX-03-GUM5-EX5: u_ind 835.16169 kt, u_cor 835.16171 kt, flagged pairs."""
        activity = [56317.0920] * 3 + [67.1856] * 3
        rel_a = [0.386, 0.016, 0.016, 0.507, 0.016, 0.016]
        factor = [2.0438e-2, 3.5368e-6, 3.0984e-6, 1.9127e-2, 4.8654e-5, 3.3578e-7]
        rel_f = [0.027, 0.8, 2.163, 0.02, 0.8, 2.163]
        scale = [11 / 3, 25.0, 298.0, 11 / 3, 25.0, 298.0]
        k = 1.96
        u_a = [r * a / k for r, a in zip(rel_a, activity, strict=True)]
        u_f = [r * f / k for r, f in zip(rel_f, factor, strict=True)]
        x = activity + factor
        u = u_a + u_f

        def model(z: Sequence[Any]) -> Any:
            """Return the inventory ``sum s_i A_i F_i``.

            References:
                [REF-JCGM-GUM-5-2026, Example 5].

            """
            return sum(scale[i] * z[i] * z[6 + i] for i in range(6))

        independent = propagate_gum(model, x, diagonal([v * v for v in u]))
        row_stored = [
            "833.184",
            "2.03288",
            "57.386",
            "1.21979",
            "0.0333623",
            "0.00741924",
        ]
        assert independent.contributions is not None
        for i, text in enumerate(row_stored):
            row = math.hypot(
                independent.contributions[i], independent.contributions[6 + i]
            )
            self.assertLessEqual(
                abs(row - float(text)),
                6e-6 * max(1.0, float(text)) + 5e-4 * 0.0 + half_unit(text),
            )
        self.assertStored(independent.u, "835.16169")
        # the flagged pairs are the structure of equation (5.7)
        self.assertEqual(flag_repeated_inputs(activity, u_a), ((1, 2), (4, 5)))
        cov = diagonal([v * v for v in u])
        for a, b in ((1, 2), (4, 5)):
            cov[a][b] = cov[b][a] = u[a] * u[b]
        correlated = propagate_gum(model, x, cov)
        self.assertStored(correlated.u, "835.16171")
        self.assertGreater(correlated.u, independent.u)
        extra = sum(
            2.0 * scale[a] * factor[a] * scale[b] * factor[b] * u_a[a] ** 2
            for a, b in ((1, 2), (4, 5))
        )
        self.assertRel(correlated.u**2 - independent.u**2, extra, 1e-6)
        self.assertLessEqual(
            abs((correlated.u - independent.u) - 2.07e-5), half_unit("2.07e-05")
        )
        self.assertStored(1.96 * independent.u, "1636.9")

    def test_fx_03_gum_h4_ratio_of_correlated_means(self) -> None:
        """FX-03-GUM-H4: r 0.646, 1.42 % with and 2.09 % without; mean ratio 1.44 %."""
        lam, t0 = 0.000125894, 60.0
        t_s = [243.74, 984.53, 1723.87, 2463.17, 3217.56, 3956.83]
        c_s = [15380.0, 14978.0, 14394.0, 13254.0, 12516.0, 11058.0]
        c_b = [4054.0, 3922.0, 4200.0, 3830.0, 3956.0, 3980.0]
        t_x = [367.37, 1107.66, 1846.99, 2586.28, 3340.68, 4079.94]
        c_x = [41432.0, 38706.0, 35860.0, 32238.0, 29640.0, 26356.0]
        r_x = [
            (c - b) * math.exp(lam * t) / t0
            for c, b, t in zip(c_x, c_b, t_x, strict=True)
        ]
        r_s = [
            (c - b) * math.exp(lam * t) / t0
            for c, b, t in zip(c_s, c_b, t_s, strict=True)
        ]
        for value, text in zip(
            r_x,
            ("652.455", "666.484", "665.8", "655.684", "651.873", "623.307"),
            strict=True,
        ):
            self.assertLessEqual(abs(value - float(text)), 6e-4)
        ax, a_s = type_a_evaluation(r_x), type_a_evaluation(r_s)
        self.assertStored(ax.mean, "652.601")
        self.assertStored(ax.u_mean, "6.416")
        self.assertStored(a_s.mean, "206.088")
        self.assertStored(a_s.u_mean, "3.793")
        r = statistics.correlation(r_x, r_s)
        self.assertStored(r, "0.646")

        def ratio(z: Sequence[Any]) -> Any:
            """Return the ratio of the two mean rates.

            References:
                [REF-JCGM-100-2008, Section H.4].

            """
            return z[0] / z[1]

        def cov_of(rho: float) -> list[list[float]]:
            """Return the covariance of the two means for correlation ``rho``.

            References:
                [REF-JCGM-100-2008, Section H.4].

            """
            return [
                [ax.u_mean**2, rho * ax.u_mean * a_s.u_mean],
                [rho * ax.u_mean * a_s.u_mean, a_s.u_mean**2],
            ]

        with_r = propagate_gum(ratio, [ax.mean, a_s.mean], cov_of(r))
        without = propagate_gum(ratio, [ax.mean, a_s.mean], cov_of(0.0))
        self.assertStored(with_r.estimate[0], "3.16661")
        self.assertStored(with_r.u / with_r.estimate[0], "0.0142")
        self.assertStored(without.u / without.estimate[0], "0.02086")
        # approach 1 by closed form: relative variances minus 2 r product
        rel_x, rel_s = ax.u_mean / ax.mean, a_s.u_mean / a_s.mean
        self.assertRel(
            (with_r.u / with_r.estimate[0]) ** 2,
            rel_x**2 + rel_s**2 - 2.0 * r * rel_x * rel_s,
            1e-9,
        )
        # approach 2: mean of the per-cycle ratios, no correlation term
        a2 = type_a_evaluation([x / s for x, s in zip(r_x, r_s, strict=True)])
        self.assertStored(a2.mean, "3.17019")
        self.assertStored(a2.u_mean / a2.mean, "0.01439")
        # activities and their relative uncertainties
        a_std, u_std = (0.1368, 0.0018), (5.0192, 0.005)
        m_x = (5.0571, 0.001)
        base = (u_std[0] / a_std[0]) ** 2 + (u_std[1] / u_std[0]) ** 2 * 0.0
        base = (
            (a_std[1] / a_std[0]) ** 2
            + (u_std[1] / u_std[0]) ** 2
            + (m_x[1] / m_x[0]) ** 2
        )
        activity1 = a_std[0] * u_std[0] / m_x[0] * with_r.estimate[0]
        self.assertStored(activity1, "0.429946")
        self.assertStored(
            math.sqrt(base + (with_r.u / with_r.estimate[0]) ** 2), "0.01938"
        )
        activity2 = a_std[0] * u_std[0] / m_x[0] * a2.mean
        self.assertStored(activity2, "0.430431")
        rel2 = math.sqrt(base + (a2.u_mean / a2.mean) ** 2)
        self.assertStored(rel2, "0.01953")
        self.assertStored(activity2 * rel2, "0.008406")
        # counting statistics understate the observed single-cycle scatter
        poisson_x = [
            math.sqrt(c + b) * math.exp(lam * t) / t0
            for c, b, t in zip(c_x, c_b, t_x, strict=True)
        ]
        poisson_s = [
            math.sqrt(c + b) * math.exp(lam * t) / t0
            for c, b, t in zip(c_s, c_b, t_s, strict=True)
        ]
        self.assertStored(ax.s / statistics.fmean(poisson_x), "3.66")
        self.assertStored(a_s.s / statistics.fmean(poisson_s), "3.21")

    def test_fx_03_tn1900_e4_pitot_estimate_and_relative_uncertainty(self) -> None:
        """FX-03-TN1900-E4: 40.6448 m/s, u 0.2461; the factor 2 gives 57.4804."""
        delta, pressure, temperature, gas = 1993.0, 101400.0, 292.8, 287.058
        u = [12.5, 1050.0, 0.055]
        cov = diagonal([v * v for v in u])

        def printed(z: Sequence[Any]) -> Any:
            """Return the airspeed that reproduces the printed values.

            References:
                [REF-POSSOLO-2015, Example E4].

            """
            return admath.sqrt(z[0] * gas * z[2] / z[1])

        def stated(z: Sequence[Any]) -> Any:
            """Return the airspeed of the stated equation with the factor 2.

            References:
                [REF-POSSOLO-2015, Example E4].

            """
            return admath.sqrt(2.0 * z[0] * gas * z[2] / z[1])

        x = [delta, pressure, temperature]
        a = propagate_gum(printed, x, cov)
        b = propagate_gum(stated, x, cov)
        self.assertRel(a.estimate[0], math.sqrt(delta * gas * temperature / pressure))
        self.assertStored(a.estimate[0], "40.6448")
        self.assertStored(a.u, "0.2461")
        self.assertStored(a.u / a.estimate[0], "0.006054")
        self.assertStored(a.estimate[0] - 2.0 * a.u, "40.153")
        self.assertStored(a.estimate[0] + 2.0 * a.u, "41.137")
        self.assertStored(b.estimate[0], "57.4804")
        self.assertStored(b.u, "0.348")
        # the relative uncertainty alone cannot tell the two equations apart
        self.assertRel(a.u / a.estimate[0], b.u / b.estimate[0], 1e-12)
        self.assertGreater(b.estimate[0] - a.estimate[0], 16.0)
        needed = a.estimate[0] ** 2 * pressure / (2.0 * gas * temperature)
        self.assertRel(needed, delta / 2.0, 1e-3)
        s = monte_carlo_vector(
            printed,
            [Normal(m, v) for m, v in zip(x, u, strict=True)],
            size=20000,
            seed=4,
        )
        lo, hi = s.outputs[0].symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(s.columns[0], 0.95)
        self.assertMonteCarlo(lo, 40.167, e_lo, extra=0.0005)
        self.assertMonteCarlo(hi, 41.131, e_hi, extra=0.0005)

    def test_fx_03_tn1900_e26_prism_angles_are_radians(self) -> None:
        """FX-03-TN1900-E26: n_G 1.5172869, u 1.68e-6; sds are in radians."""
        deviation = [38.661169, 38.661051, 38.660990, 38.660779, 38.661075, 38.661153]
        apex = [
            60.007314, 60.007169, 60.007367, 60.006969, 60.006972, 60.006586,
            60.007172, 60.007017, 60.006533, 60.006242, 60.006358, 60.006308,
            60.006369, 60.006297, 60.005806, 60.006333,
        ]  # fmt: skip
        d, a = type_a_evaluation(deviation), type_a_evaluation(apex)
        # the printed "degrees" are the values in radians
        self.assertStored(math.radians(a.s), "8.1e-06")
        self.assertStored(math.radians(d.s), "2.5e-06")
        self.assertStored(a.s, "0.000464")
        self.assertStored(d.s, "0.000142")
        n_air, u_air = 1.0002643, 5e-7
        ang_a, ang_d = math.radians(a.mean), math.radians(d.mean)
        u_a = math.radians(a.s) / math.sqrt(16.0)
        u_d = math.radians(d.s) / math.sqrt(6.0)

        def index(z: Sequence[Any]) -> Any:
            """Return ``n_air sin((A + D) / 2) / sin(A / 2)``.

            References:
                [REF-POSSOLO-2015, Example E26].

            """
            return z[2] * admath.sin((z[0] + z[1]) / 2.0) / admath.sin(z[0] / 2.0)

        x = [ang_a, ang_d, n_air]
        u = [u_a, u_d, u_air]
        r = propagate_gum(index, x, diagonal([v * v for v in u]))
        self.assertStored(r.estimate[0], "1.5172869")
        self.assertStored(r.u, "1.68e-06")
        # literal t inputs inflate the sd; rescaled t inputs keep u
        literal = monte_carlo_vector(
            index,
            [StudentT(15, ang_a, u_a), StudentT(5, ang_d, u_d), Normal(n_air, u_air)],
            size=20000,
            seed=26,
        )
        o = literal.outputs[0]
        assert o.standard_uncertainty is not None
        self.assertMonteCarlo(
            o.standard_uncertainty,
            1.84e-06,
            sd_standard_error(literal.columns[0]),
            extra=half_unit("1.84e-06"),
        )
        rescaled = monte_carlo_vector(
            index,
            [
                scaled_student_t(15, ang_a, u_a),
                scaled_student_t(5, ang_d, u_d),
                Normal(n_air, u_air),
            ],
            size=20000,
            seed=27,
        )
        lo, hi = rescaled.outputs[0].symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(rescaled.columns[0], 0.95)
        self.assertMonteCarlo(lo, 1.5172836, e_lo, extra=5e-8)
        self.assertMonteCarlo(hi, 1.5172902, e_hi, extra=5e-8)
        wide = literal.outputs[0].symmetric_interval
        self.assertGreater(wide[1] - wide[0], hi - lo)

    def test_fx_03_tn1900_e8_e9_trapezoid_and_cadmium_standard(self) -> None:
        """FX-03-TN1900-E8-E9: exact [44.00804, 44.01076]; E9 needs u(V) 0.07 mL."""
        lo_c, hi_c = 12.0096, 12.0116
        lo_o, hi_o = 15.99903, 15.99977
        h_c = 0.5 * (hi_c - lo_c)
        h_2o = hi_o - lo_o  # half-width of 2 Ar(O)
        mr = 0.5 * (lo_c + hi_c) + 2.0 * 0.5 * (lo_o + hi_o)
        self.assertStored(mr, "44.0094")
        u_mr = math.sqrt(
            type_b_standard_uncertainty(h_c, "rectangular") ** 2
            + type_b_standard_uncertainty(h_2o, "rectangular") ** 2
        )
        self.assertStored(u_mr, "0.0007182")
        x975 = uniform_sum_quantile([h_c, h_2o], 0.975)
        self.assertLessEqual(abs((mr - x975) - 44.00804), half_unit("44.00804"))
        self.assertLessEqual(abs((mr + x975) - 44.01076), half_unit("44.01076"))
        # the trapezoid tail has the closed form (w - x)^2 / (8 h_c h_2o)
        hi_s, lo_s = h_c + h_2o, abs(h_c - h_2o)
        self.assertGreater(x975, lo_s)
        self.assertRel((hi_s - x975) ** 2 / (8.0 * h_c * h_2o), 0.025, 1e-9)

        # E9: c = 1000 m P / V
        def model(z: Sequence[Any]) -> Any:
            """Return ``1000 m P / V`` of the cadmium standard.

            References:
                [REF-POSSOLO-2015, Example E9].

            """
            return 1000.0 * z[0] * z[1] / z[2]

        x = [100.28, 0.9999, 100.0]
        u = [0.05, 0.000058, 0.07]
        r = propagate_gum(model, x, diagonal([v * v for v in u]))
        self.assertLessEqual(abs(r.estimate[0] - 1002.7), 0.005)
        self.assertLessEqual(abs(r.u - 0.864), 0.0005)

        def triangular(sd: float) -> Triangular:
            """Return a symmetric triangular law with standard deviation ``sd``.

            References:
                [REF-JCGM-100-2008, Section 4.3.9].

            """
            a = sd * math.sqrt(6.0)
            return Triangular(100.0 - a, 100.0, 100.0 + a)

        intervals = {}
        for sd in (0.07, 0.7):
            s = monte_carlo_vector(
                model,
                [Normal(100.28, 0.05), Uniform(0.9998, 1.0), triangular(sd)],
                size=20000,
                seed=9,
            )
            e_lo, e_hi = endpoint_standard_errors(s.columns[0], 0.95)
            intervals[sd] = (s.outputs[0].symmetric_interval, e_lo, e_hi)
        (lo, hi), e_lo, e_hi = intervals[0.07]
        self.assertMonteCarlo(lo, 1001.03, e_lo, extra=0.005)
        self.assertMonteCarlo(hi, 1004.37, e_hi, extra=0.005)
        (lo7, hi7), e_lo7, e_hi7 = intervals[0.7]
        self.assertMonteCarlo(lo7, 989.49, e_lo7, reference_error=0.03, extra=0.005)
        self.assertMonteCarlo(hi7, 1016.3, e_hi7, reference_error=0.03, extra=0.05)
        # the printed interval reproduces only with 0.07 mL
        self.assertGreater(hi7 - lo7, 5.0 * (hi - lo))


# ------------------------------------------------ Monte Carlo examples


class MonteCarloExampleTests(ExampleTestCase):
    """Propagation of distributions, intervals and regions."""

    def test_fx_03_tn1900_e3_viscometer_monte_carlo_versus_plug_in(self) -> None:
        """FX-03-TN1900-E3: plug-in 5.687408197, MC 5.8249 +/- 1.1147, interval."""

        def model(z: Sequence[Any]) -> Any:
            """Return the falling-ball viscosity.

            References:
                [REF-POSSOLO-2015, Example E3].

            """
            return z[0] * (z[1] - z[3]) / (z[1] - z[2]) * z[5] / z[4]

        x = [4.63, 2217.0, 810.0, 1180.0, 36.6, 61.0]
        u = [0.0463, 0.5, 0.5, 0.5, 0.15 * 36.6, 6.1]
        cov = diagonal([v * v for v in u])
        first = propagate_gum(model, x, cov)
        self.assertStored(first.estimate[0], "5.687408197")
        self.assertStored(first.u, "1.0269")
        # the printed statement "u = 1.11 by conventional propagation" is not
        # reproduced by any first-order variant
        self.assertGreater(abs(first.u - 1.11), 0.07)
        kragten = propagate_gum(model, x, cov, derivatives="kragten")
        central = propagate_gum(model, x, cov, derivatives="symmetric")
        second = propagate_gum(model, x, cov, order=2)
        self.assertLessEqual(abs(kragten.u - 0.94), 0.005)
        self.assertLessEqual(abs(central.u - 1.04), 0.005)
        self.assertLessEqual(abs(second.u - 1.10), 0.005)
        s = monte_carlo_vector(
            model, [Normal(a, b) for a, b in zip(x, u, strict=True)], size=60000, seed=3
        )
        o = s.outputs[0]
        assert o.mean is not None and o.standard_uncertainty is not None
        column = s.columns[0]
        se_mean = o.standard_uncertainty / math.sqrt(len(column))
        self.assertMonteCarlo(
            o.mean, 5.8249, se_mean, reference_error=0.00084, extra=0.00005
        )
        self.assertMonteCarlo(
            o.standard_uncertainty,
            1.1147,
            sd_standard_error(column),
            reference_error=0.00085,
            extra=0.00005,
        )
        lo, hi = o.symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(column, 0.95)
        self.assertMonteCarlo(lo, 4.0499, e_lo, reference_error=0.0013, extra=0.00005)
        self.assertMonteCarlo(hi, 8.3971, e_hi, reference_error=0.0037, extra=0.00005)
        # the plug-in estimate is not the Monte Carlo mean or median
        self.assertGreater(o.mean - first.estimate[0], 0.1)
        self.assertLess(abs(o.median - first.estimate[0]), 0.05)
        self.assertEqual(s.draws, 60000)
        self.assertEqual(s.retained, 60000)

    def test_fx_03_jcgm101_gauge_monte_carlo_table_11(self) -> None:
        """FX-03-JCGM101-GAUGE: mean 837.98, u 35.8 nm, shortest 99 % interval."""
        runs = _gauge_runs(model_kind="jcgm101")
        means = [r.outputs[0].mean for r in runs]
        sds = [r.outputs[0].standard_uncertainty for r in runs]
        assert all(m is not None for m in means) and all(s is not None for s in sds)
        mean_all = statistics.fmean(m for m in means if m is not None)
        sd_values = [s for s in sds if s is not None]
        sd_all = statistics.fmean(sd_values)
        se_sd = statistics.stdev(sd_values) / math.sqrt(len(sd_values))
        se_mean = statistics.stdev(m for m in means if m is not None) / math.sqrt(
            len(runs)
        )
        self.assertMonteCarlo(mean_all, 837.98, se_mean, extra=0.005)
        self.assertMonteCarlo(sd_all, 35.8, se_sd, extra=0.05)
        lows = [r.outputs[0].shortest_interval[0] for r in runs]
        highs = [r.outputs[0].shortest_interval[1] for r in runs]
        se_lo = statistics.stdev(lows) / math.sqrt(len(runs))
        se_hi = statistics.stdev(highs) / math.sqrt(len(runs))
        self.assertMonteCarlo(statistics.fmean(lows), 744.86, se_lo, extra=0.5)
        self.assertMonteCarlo(statistics.fmean(highs), 931.81, se_hi, extra=0.5)
        # the first-order result is smaller than the Monte Carlo u by the t sds
        self.assertGreater(sd_all, 33.0)

    def test_fx_03_gum5_ex8_gauge_gap_between_guf_and_mcm(self) -> None:
        """FX-03-GUM5-EX8: 31.699, 32.019, 33.635, 35.669 nm and the t99 interval."""
        l_sh = 50_000_623.0
        u_da_h1, u_dt_h1 = 0.58e-6, 0.029  # the printed JCGM 100 H.1 values
        ctrap_da = CurvilinearTrapezoid(-1e-6, 1e-6, 0.1e-6)
        ctrap_dt = CurvilinearTrapezoid(-0.05, 0.05, 0.025)
        u_da_ct, u_dt_ct = math.sqrt(ctrap_da.variance), math.sqrt(ctrap_dt.variance)
        self.assertStored(u_dt_ct, "0.030046")
        self.assertStored(u_da_ct, "5.7831e-07")
        scales = {
            "Ls": 25.0,
            "D": 13.0 / math.sqrt(5.0),
            "d1": 10.0 / 2.57,
            "d2": 20.0 / 3.0,
        }
        nus = {"Ls": 18.0, "D": 24.0, "d1": 5.0, "d2": 8.0}

        def guf(u_da: float, u_dt: float, t_sd: bool) -> Any:
            """Return the Welch-Satterthwaite budget of model (8.8).

            References:
                [REF-JCGM-GUM-5-2026, Example 8].

            """
            parts, dofs = [], []
            for key, sd in scales.items():
                factor = math.sqrt(nus[key] / (nus[key] - 2.0)) if t_sd else 1.0
                parts.append(sd * factor)
                dofs.append(nus[key])
            parts += [l_sh * 0.1 * u_da, l_sh * 11.5e-6 * u_dt]
            dofs += [50.0, 2.0]
            return welch_satterthwaite(parts, dofs, probability=0.99)

        row_a = guf(u_da_h1, u_dt_h1, False)
        self.assertStored(row_a.combined, "31.699")
        self.assertStored(row_a.effective_dof, "16.63")
        k16 = float(StudentT(math.floor(row_a.effective_dof)).quantile(0.995))
        self.assertStored(838.0 - k16 * row_a.combined, "745.41")
        self.assertStored(838.0 + k16 * row_a.combined, "930.59")
        row_b = guf(u_da_ct, u_dt_ct, False)
        self.assertStored(row_b.combined, "32.019")
        self.assertStored(row_b.effective_dof, "15.78")
        row_c = guf(u_da_ct, u_dt_ct, True)
        self.assertStored(row_c.combined, "33.635")
        # exact variance of (8.8): first order plus the quadratic terms
        for sd_scales, text in (
            ((25.0, 13.0 / math.sqrt(5.0), 10.0 / 2.57, 20.0 / 3.0), "35.669"),
            ((25.0, 5.8, 3.9, 6.7), "35.677"),
        ):
            variances = [
                sd_scales[0] ** 2 * 18.0 / 16.0,
                sd_scales[1] ** 2 * 24.0 / 22.0,
                sd_scales[2] ** 2 * 5.0 / 3.0,
                sd_scales[3] ** 2 * 8.0 / 6.0,
                type_b_standard_uncertainty(2e-6, "rectangular") ** 2,
                0.2**2,
                0.5**2 / 2.0,
                ctrap_da.variance,
                ctrap_dt.variance,
            ]
            r2 = propagate_gum(
                _gauge_model, _GAUGE_ESTIMATES, diagonal(variances), order=2
            )
            self.assertStored(r2.u, text)
            if text == "35.677":
                exact_printed = r2.u
        # the same model sampled: u agrees with the exact variance within 4 MCSE
        runs = _gauge_runs(model_kind="gum5")
        sds = [r.outputs[0].standard_uncertainty for r in runs]
        sd_values = [s for s in sds if s is not None]
        self.assertMonteCarlo(
            statistics.fmean(sd_values),
            exact_printed,
            statistics.stdev(sd_values) / math.sqrt(len(sd_values)),
        )
        lows = [r.outputs[0].shortest_interval[0] for r in runs]
        highs = [r.outputs[0].shortest_interval[1] for r in runs]
        self.assertMonteCarlo(
            statistics.fmean(lows),
            744.75,
            statistics.stdev(lows) / math.sqrt(len(runs)),
            extra=0.5,
        )
        self.assertMonteCarlo(
            statistics.fmean(highs),
            931.25,
            statistics.stdev(highs) / math.sqrt(len(runs)),
            extra=0.5,
        )

    def test_fx_03_jcgm101_tol_numerical_tolerance_and_batch(self) -> None:
        """FX-03-JCGM101-TOL: tolerances 5e-6, 5e-5, 0.5; batch M = 10000."""
        self.assertLessEqual(abs(numerical_tolerance(0.00035, 2) - 5e-6), 1e-18)
        self.assertLessEqual(abs(numerical_tolerance(0.00035, 1) - 5e-5), 1e-17)
        self.assertEqual(numerical_tolerance(2.0, 1), 0.5)
        for coverage in (0.95, 0.99):
            result = adaptive_monte_carlo_budget(
                lambda z: z[0],
                [Normal(0.0, 1.0)],
                coverage=coverage,
                max_batches=2,
                seed=1,
            )
            self.assertEqual(result.batch_size, 10000)
            self.assertEqual(result.batches, 2)

    def test_fx_03_gum5_ex6_guf_interval_validation_distances(self) -> None:
        """FX-03-GUM5-EX6: +-3.91993, +-3.87941, d 0.04052 < 0.05; 19.891 vs 17.016."""
        z = 1.959963984540054
        case1 = compare_intervals(0.0, 2.0, z, (-2.0 * z, 2.0 * z))
        self.assertStored(2.0 * z, "3.91993")
        self.assertTrue(case1.validated)
        # four rectangles with sd 1: exact half-width from the B-spline
        a = math.sqrt(3.0)
        e2 = uniform_sum_quantile([a] * 4, 0.975)
        self.assertStored(e2, "3.87941")
        self.assertRel(e2, 2.0 * math.sqrt(3.0) * (2.0 - 0.6**0.25), 1e-12)
        case2 = compare_intervals(0.0, 2.0, z, (-e2, e2))
        self.assertStored(case2.d_high, "0.04052")
        self.assertEqual(case2.delta, 0.05)
        self.assertTrue(case2.validated)
        self.assertLess(case2.margin, 0.01)  # the verdict sits near the threshold
        self.assertRel(case2.margin, case2.delta - case2.d_high, 1e-12)
        # one dominant rectangle with sd 10
        widths = [a, a, a, 10.0 * a]
        u3 = math.sqrt(3.0 + 100.0)
        self.assertStored(u3, "10.149")
        self.assertStored(z * u3, "19.891")
        e3 = uniform_sum_quantile(widths, 0.975)
        self.assertStored(e3, "17.016")
        case3 = compare_intervals(0.0, u3, z, (-e3, e3))
        self.assertStored(case3.d_high, "2.876")
        self.assertEqual(case3.delta, 0.5)
        self.assertFalse(case3.validated)
        self.assertLess(case3.margin, 0.0)
        self.assertEqual(case3.significant_digits, 2)
        # sd of the sum equals the root of the sum of variances
        self.assertRel(u3, math.sqrt(sum(w * w / 3.0 for w in widths)))
        mc = monte_carlo_vector(
            lambda v: v[0] + v[1] + v[2] + v[3],
            [Uniform(-w, w) for w in widths],
            size=20000,
            seed=6,
        )
        sym = mc.outputs[0].symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(mc.columns[0], 0.95)
        self.assertMonteCarlo(sym[1], 17.011, e_hi, extra=0.0005)
        self.assertMonteCarlo(sym[0], -17.011, e_lo, extra=0.0005)

    def test_fx_03_gum5_ex2_moments_do_not_exist(self) -> None:
        """FX-03-GUM5-EX2: GUF 0.002 ng; MCM retains 93 %, median 0.014, no mean/sd."""
        f, uf, m_i, um, a_e, a_i = 0.616, 0.017, 0.2455, 0.0036, 85114.0, 917546.0
        s = [[548861202.0, -1220621757.0], [-1220621757.0, 11877338582.0]]
        n = 3
        u_ae = math.sqrt(s[0][0] / 2.0 / n)
        u_ai = math.sqrt(s[1][1] / 2.0 / n)
        c_a = s[0][1] / 2.0 / n
        self.assertStored(u_ae, "9564.35")
        self.assertStored(u_ai, "44492.2")
        self.assertLessEqual(abs(c_a - (-203437000.0)), 500.0)
        c_fm = -3.3e-5

        def model(z: Sequence[Any]) -> Any:
            """Return ``mE = f AE / AISE mISE``.

            References:
                [REF-JCGM-GUM-5-2026, Example 2].

            """
            return z[0] * z[2] / z[3] * z[1]

        x = [f, m_i, a_e, a_i]
        cov = [
            [uf**2, c_fm, 0.0, 0.0],
            [c_fm, um**2, 0.0, 0.0],
            [0.0, 0.0, u_ae**2, c_a],
            [0.0, 0.0, c_a, u_ai**2],
        ]
        r = propagate_gum(model, x, cov)
        self.assertLessEqual(abs(r.estimate[0] - 0.0140283), 5e-8)
        sens = r.jacobian[0]
        for value, text in zip(
            sens, ("0.02277", "0.05714", "1.648e-07", "-1.529e-08"), strict=True
        ):
            self.assertLessEqual(abs(value - float(text)), half_unit(text) * 1.0001)
        u_in = [uf, um, u_ae, u_ai]
        signed = [c * v for c, v in zip(sens, u_in, strict=True)]
        terms = [t * t for t in signed]
        for value, text in zip(
            terms, ("1.499e-07", "4.232e-08", "2.485e-06", "4.627e-07"), strict=True
        ):
            self.assertLessEqual(abs(value - float(text)), half_unit(text))
        self.assertStored(r.u**2, "4.079e-06")
        self.assertStored(sum(terms), "3.14e-06")
        self.assertStored(r.u, "0.00202")
        # the correlated generalization of Welch-Satterthwaite (GUM-5 eq. 2.3)
        r_fm = c_fm / (uf * um)
        r_a = c_a / (u_ae * u_ai)
        self.assertStored(r_fm, "-0.5392")
        self.assertStored(r_a, "-0.4781")
        corr = [
            [1.0, r_fm, 0.0, 0.0],
            [r_fm, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, r_a],
            [0.0, 0.0, r_a, 1.0],
        ]
        dofs = [9.0, math.inf, 2.0, 2.0]
        nu_ws = r.u**4 / math.fsum(
            t * t / v for t, v in zip(terms, dofs, strict=True) if math.isfinite(v)
        )
        self.assertStored(nu_ws, "5.205")
        w = welch_satterthwaite_correlated(signed, corr, dofs)
        self.assertRel(w.combined, r.u, 1e-9)
        self.assertStored(w.effective_dof, "4.809")
        self.assertStored(w.coverage_factor, "2.602")
        self.assertStored(w.expanded, "0.005254")
        self.assertStored(r.estimate[0] - w.expanded, "0.008774")
        self.assertStored(r.estimate[0] + w.expanded, "0.01928")
        # the correlated formula reduces to the independent one for R = I
        ident = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        a = welch_satterthwaite_correlated(signed, ident, dofs)
        b = welch_satterthwaite([abs(v) for v in signed], dofs)
        self.assertRel(a.effective_dof, b.effective_dof)
        # Monte Carlo: bivariate normal for (f, mISE), bivariate t with 1 dof
        size = 60000
        fm = draw_multivariate_normal([f, m_i], [[uf**2, c_fm], [c_fm, um**2]], size, 2)
        areas = draw_multivariate_t(
            [a_e, a_i], [[v / n for v in row] for row in s], 1.0, size, 2
        )
        points = [(p[0], p[1], q[0], q[1]) for p, q in zip(fm, areas, strict=True)]
        mc = propagate_samples(
            model, points, domain=lambda z: min(z) > 0.0, moment_dof=1.0
        )
        self.assertFalse(mc.moments_exist)
        self.assertIn("variance does not exist", mc.note)
        o = mc.outputs[0]
        self.assertIsNone(o.mean)
        self.assertIsNone(o.standard_uncertainty)
        self.assertIsNone(mc.covariance)
        self.assertIsNone(mc.correlation)
        self.assertEqual(mc.draws, size)
        self.assertEqual(mc.retained + mc.rejected_by_domain + mc.failures, size)
        p_keep = mc.retained_fraction
        self.assertMonteCarlo(
            p_keep, 0.9322, math.sqrt(p_keep * (1.0 - p_keep) / size), extra=0.00005
        )
        self.assertLessEqual(abs(o.median - 0.01416), 0.0003)
        low, high = o.shortest_interval
        self.assertLess(low, 1e-4)
        self.assertLessEqual(abs(high - 0.03205), 0.003)
        self.assertGreater((high - low) / (2.0 * w.expanded), 2.5)
        # the batch standard deviations scatter by more than a factor of three
        sds = batch_standard_deviations(mc.columns[0], 10)
        self.assertGreater(max(sds) / min(sds), 3.0)

    def test_fx_03_tn1900_e11_attenuator_region_excludes_the_mean(self) -> None:
        """FX-03-TN1900-E11: 30.043 dB, u 0.0224, +-u covers 61 %, two intervals."""
        obs = [30.033, 30.058, 30.018, 30.052]
        a = type_a_evaluation(obs)
        self.assertLessEqual(abs(a.mean - 30.0403), 6e-5)
        self.assertLessEqual(abs(a.u_mean - 0.009132), 5e-7)
        r3 = math.sqrt(3.0)
        self.assertStored(ArcsineLaw(0.0, 0.003).variance ** 0.5, "0.002121")
        laws = [
            StudentT(3, a.mean, 0.0091 / r3),
            Uniform(-0.0025 * r3, 0.0025 * r3),
            ArcsineLaw(0.0, 0.0014 * math.sqrt(2.0)),
            ArcsineLaw(0.0, 0.02 * math.sqrt(2.0)),
            ArcsineLaw(0.0, 0.003),
            Uniform(-0.0003 * r3, 0.0003 * r3),
            Uniform(-0.0003 * r3, 0.0003 * r3),
            Normal(0.0, 0.002),
            Normal(0.0, 0.002),
        ]

        def model(z: Sequence[Any]) -> Any:
            """Return the attenuation of the unknown, ``L_S + shift + errors``.

            References:
                [REF-POSSOLO-2015, Example E11].

            """
            return z[0] + 0.0030 + z[1] + z[2] + z[3] + z[4] + z[5] - z[6] + z[7] - z[8]

        s = monte_carlo_vector(model, laws, size=20000, seed=11)
        o = s.outputs[0]
        assert o.mean is not None and o.standard_uncertainty is not None
        column = s.columns[0]
        m = len(column)
        self.assertMonteCarlo(
            o.mean, 30.0433, o.standard_uncertainty / math.sqrt(m), extra=0.00005
        )
        self.assertMonteCarlo(
            o.standard_uncertainty, 0.02245, sd_standard_error(column), extra=0.000005
        )
        lo, hi = o.symmetric_interval
        e_lo, e_hi = endpoint_standard_errors(column, 0.95)
        self.assertMonteCarlo(lo, 30.0058, e_lo, extra=0.00005)
        self.assertMonteCarlo(hi, 30.0807, e_hi, extra=0.00005)
        u, mean = o.standard_uncertainty, o.mean
        cover1 = sum(abs(v - mean) <= u for v in column) / m
        cover2 = sum(abs(v - mean) <= 2.0 * u for v in column) / m
        se1 = math.sqrt(0.613 * 0.387 / m)
        self.assertMonteCarlo(cover1, 0.613, se1, extra=0.0005)
        self.assertMonteCarlo(cover2, 0.985, math.sqrt(0.985 * 0.015 / m), extra=0.0005)
        self.assertLess(cover1, 0.68 - 0.04)  # mean +- u is not a 68 % interval
        share = 0.02**2 / u**2
        self.assertMonteCarlo(
            share, 0.794, 2.0 * share * sd_standard_error(column) / u, extra=0.0005
        )
        region = highest_density_region(
            column, 0.68, lower=29.95, upper=30.15, bins=200, smoothing_bins=5.0
        )
        self.assertEqual(region.components, 2)
        self.assertFalse(region.contains(mean))
        self.assertGreaterEqual(region.mass, 0.68 - 0.01)
        check = gaussian_summary_check([column], 0.68)
        self.assertFalse(check.valid)
        self.assertLess(check.marginal_coverages[0], 0.68)

    def test_fx_03_tn1900_e13_same_u_different_intervals(self) -> None:
        """FX-03-TN1900-E13: u 1.755e-6; t3 shortens the 95 % and lengthens the 99 %."""

        def model(z: Sequence[Any]) -> Any:
            """Return the thermal expansion coefficient.

            References:
                [REF-POSSOLO-2015, Example E13].

            """
            return (z[1] - z[0]) / (z[0] * (z[3] - z[2]))

        x = [1.4999, 1.5021, 288.15, 373.10]
        u = [1e-4, 2e-4, 0.02, 0.05]
        first = propagate_gum(model, x, diagonal([v * v for v in u]))
        self.assertStored(first.estimate[0], "1.7266e-05")
        self.assertStored(first.u, "1.755e-06")
        result: dict[
            str, tuple[Any, tuple[float, float], tuple[float, float], float]
        ] = {}
        for name, laws in (
            ("gaussian", [Normal(a, b) for a, b in zip(x, u, strict=True)]),
            ("t3", [scaled_student_t(3, a, b) for a, b in zip(x, u, strict=True)]),
        ):
            s = monte_carlo_vector(model, laws, size=30000, seed=13)
            column = s.columns[0]
            i95, _ = sample_coverage_intervals(column, 0.95)
            i99, _ = sample_coverage_intervals(column, 0.99)
            sd = s.outputs[0].standard_uncertainty
            assert sd is not None
            result[name] = (s, i95, i99, sd)
        # same u by construction: the sds agree within the Monte Carlo errors
        for name, stored in (("gaussian", 1.756e-06), ("t3", 1.774e-06)):
            s, _, _, sd = result[name]
            self.assertMonteCarlo(
                sd, stored, sd_standard_error(s.columns[0]), extra=5e-10
            )
            self.assertLess(abs(sd - first.u) / first.u, 0.05)
        width95 = {k: v[1][1] - v[1][0] for k, v in result.items()}
        width99 = {k: v[2][1] - v[2][0] for k, v in result.items()}
        self.assertLess(width95["t3"], width95["gaussian"])
        self.assertGreater(width99["t3"], width99["gaussian"])
        stored_95 = {
            "gaussian": ("1.383e-05", "2.071e-05"),
            "t3": ("1.4e-05", "2.053e-05"),
        }
        stored_99 = {
            "gaussian": ("1.275e-05", "2.179e-05"),
            "t3": ("1.154e-05", "2.3e-05"),
        }
        for name, (s, i95, i99, _) in result.items():
            e95 = endpoint_standard_errors(s.columns[0], 0.95)
            e99 = endpoint_standard_errors(s.columns[0], 0.99)
            for value, text, se in (
                (i95[0], stored_95[name][0], e95[0]),
                (i95[1], stored_95[name][1], e95[1]),
                (i99[0], stored_99[name][0], e99[0]),
                (i99[1], stored_99[name][1], e99[1]),
            ):
                self.assertMonteCarlo(value, float(text), se, extra=1.5e-7)

    def test_fx_03_tn1900_e15_complex_reflection_coefficient(self) -> None:
        """FX-03-TN1900-E15: Re 0.0074 u 0.0050, Im 0.0031 u 0.0045; |G| mean 0.0096."""
        s_param = {
            "S22": (0.24776, 0.00337, 4.88683, 0.01392),
            "S12": (0.49935, 0.0034, 4.78595, 0.00835),
            "S23": (0.24971, 0.0017, 4.85989, 0.00842),
            "S13": (0.49952, 0.0034, 4.79054, 0.00835),
        }
        keys = list(s_param)
        x = [c for k in keys for c in (s_param[k][0], s_param[k][2])]
        u = [c for k in keys for c in (s_param[k][1], s_param[k][3])]

        def gamma(z: Sequence[Any]) -> tuple[Any, Any]:
            """Return ``S22 - S12 S23 / S13`` as a real pair.

            References:
                [REF-POSSOLO-2015, Example E15].

            """
            s = {
                k: polar_to_rectangular(z[2 * i], z[2 * i + 1])
                for i, k in enumerate(keys)
            }
            q = complex_quotient(complex_product(s["S12"], s["S23"]), s["S13"])
            return s["S22"][0] - q[0], s["S22"][1] - q[1]

        r = propagate_gum(gamma, x, diagonal([v * v for v in u]))
        self.assertLessEqual(abs(r.estimate[0] - 0.0074478), 5e-8)
        self.assertLessEqual(abs(r.estimate[1] - 0.0030803), 5e-8)
        self.assertStored(r.standard_uncertainties[0], "0.004989")
        self.assertStored(r.standard_uncertainties[1], "0.004486")
        self.assertLessEqual(abs(r.correlation[0][1] - 0.0321), 5e-5)
        mc = monte_carlo_vector(
            gamma,
            [Normal(a, b) for a, b in zip(x, u, strict=True)],
            size=20000,
            seed=15,
        )
        for k, (mean_stored, u_stored) in enumerate(
            (("0.0074478", "0.00499"), ("0.0030866", "0.004485"))
        ):
            o = mc.outputs[k]
            assert o.mean is not None and o.standard_uncertainty is not None
            column = mc.columns[k]
            self.assertMonteCarlo(
                o.mean,
                float(mean_stored),
                o.standard_uncertainty / math.sqrt(len(column)),
                extra=5e-8,
            )
            self.assertMonteCarlo(
                o.standard_uncertainty,
                float(u_stored),
                sd_standard_error(column),
                extra=5e-6,
            )
        assert mc.correlation is not None
        self.assertMonteCarlo(mc.correlation[0][1], 0.0329, 1.0 / math.sqrt(20000.0))
        # the magnitude is biased and less than twice its uncertainty
        mag = [math.hypot(a, b) for a, b in zip(*mc.columns, strict=True)]
        mean_mag = statistics.fmean(mag)
        plug_in = math.hypot(r.estimate[0], r.estimate[1])
        self.assertLessEqual(abs(plug_in - 0.00806), 5e-6)
        self.assertMonteCarlo(
            mean_mag, 0.00956, statistics.pstdev(mag) / math.sqrt(len(mag)), extra=5e-6
        )
        self.assertLess(plug_in, 2.0 * statistics.pstdev(mag))
        self.assertGreater(mean_mag - plug_in, 0.001)
        # complex helpers agree with Python complex arithmetic
        a, b = complex(0.3, -0.4), complex(-1.2, 0.7)
        pa, pb = (a.real, a.imag), (b.real, b.imag)
        prod, quot = complex_product(pa, pb), complex_quotient(pa, pb)
        self.assertRel(prod[0], (a * b).real)
        self.assertRel(prod[1], (a * b).imag)
        self.assertRel(quot[0], (a / b).real)
        self.assertRel(quot[1], (a / b).imag)
        polar = polar_to_rectangular(2.0, 0.5)
        self.assertRel(polar[0], 2.0 * math.cos(0.5))
        self.assertRel(polar[1], 2.0 * math.sin(0.5))

    def test_fx_03_jcgm102_polar_where_first_order_and_gaussian_fail(self) -> None:
        """FX-03-JCGM102-POLAR: u(angle) 10 vs 1.744 rad at x1 0.001."""

        def polar(z: Sequence[Any]) -> tuple[Any, Any]:
            """Return magnitude and angle of ``(x1, x2)``.

            References:
                [REF-JCGM-102-2011, Section 9.3].

            """
            return admath.hypot(z[0], z[1]), admath.atan2(z[1], z[0])

        ux = 0.010
        cases = {
            (0.001, 0.0): ("0.01257", "0.0004525", "0.006568", "1.744", "-0.0002323"),
            (0.01, 0.0): ("0.01548", "-5.862e-05", "0.007762", "1.118", "-0.0002219"),
            (0.1, 0.0): ("0.1005", "-9.019e-05", "0.009975", "0.1005", "5.684e-05"),
            (0.001, 0.9): ("0.01173", "-0.5567", "0.007954", "1.599", "-0.07009"),
            (0.01, 0.9): ("0.01529", "-0.3424", "0.008139", "0.9028", "0.352"),
            (0.1, 0.9): ("0.1005", "-0.00902", "0.009897", "0.1025", "0.8819"),
        }
        size = 10000
        validity = {}
        for (x1, rho), stored in cases.items():
            cov = [[ux**2, rho * ux**2], [rho * ux**2, ux**2]]
            guf = propagate_gum(polar, [x1, 0.0], cov)
            self.assertStored(guf.estimate[0], f"{x1}")
            self.assertLess(abs(guf.estimate[1]), 1e-15)
            self.assertStored(guf.standard_uncertainties[0], "0.01")
            self.assertLessEqual(
                abs(guf.standard_uncertainties[1] - ux / x1), 1e-9 * (ux / x1)
            )
            self.assertLessEqual(abs(guf.correlation[0][1] - rho), 1e-12)
            points = draw_multivariate_normal([x1, 0.0], cov, size, 102)
            mc = propagate_samples(polar, points)
            assert mc.covariance is not None and mc.correlation is not None
            y1, y2 = mc.outputs
            assert y1.mean is not None and y2.mean is not None
            assert (
                y1.standard_uncertainty is not None
                and y2.standard_uncertainty is not None
            )
            got = (
                y1.mean,
                y2.mean,
                y1.standard_uncertainty,
                y2.standard_uncertainty,
                mc.correlation[0][1],
            )
            se = (
                y1.standard_uncertainty / math.sqrt(size),
                y2.standard_uncertainty / math.sqrt(size),
                y1.standard_uncertainty / math.sqrt(2.0 * size),
                y2.standard_uncertainty / math.sqrt(2.0 * size),
                1.0 / math.sqrt(size),
            )
            for value, text, error in zip(got, stored, se, strict=True):
                self.assertMonteCarlo(value, float(text), error, extra=0.0005 + 0.0015)
            validity[(x1, rho)] = gaussian_summary_check(mc.columns, 0.95)
            if rho == 0.0:
                mean_r, sd_r = rice_moments(x1, ux)
                self.assertMonteCarlo(y1.mean, mean_r, se[0], extra=1e-12)
                self.assertMonteCarlo(y1.standard_uncertainty, sd_r, se[2])
        # the library must say the Gaussian summary fails near the origin
        self.assertFalse(validity[(0.001, 0.0)].valid)
        self.assertFalse(validity[(0.001, 0.9)].valid)
        self.assertTrue(validity[(0.1, 0.0)].valid)
        self.assertTrue(validity[(0.1, 0.9)].valid)
        self.assertGreater(validity[(0.001, 0.0)].marginal_coverages[1], 0.99)
        # with r = 0.9 the marginal density of the angle is bimodal
        points = draw_multivariate_normal(
            [0.001, 0.0], [[ux**2, 0.9 * ux**2], [0.9 * ux**2, ux**2]], size, 102
        )
        angle = propagate_samples(polar, points).columns[1]
        region = highest_density_region(
            angle, 0.5, lower=-math.pi, upper=math.pi, bins=100, smoothing_bins=2.0
        )
        self.assertEqual(region.components, 2)

    def test_fx_03_jcgm102_polar_rice_moments(self) -> None:
        """FX-03-JCGM102-POLAR: Rice mean and sd 0.01256 and 0.006568 at x1 = 0.001."""
        mean, sd = rice_moments(0.001, 0.01)
        self.assertStored(mean, "0.01256")
        self.assertStored(sd, "0.006568")
        self.assertStored(rice_moments(0.01, 0.01)[0], "0.01549")
        self.assertStored(rice_moments(0.01, 0.01)[1], "0.007758")
        self.assertStored(rice_moments(0.1, 0.01)[0], "0.1005")
        self.assertStored(rice_moments(0.1, 0.01)[1], "0.009975")
        # nu = 0 is the Rayleigh law
        m0, s0 = rice_moments(0.0, 2.0)
        self.assertRel(m0, 2.0 * math.sqrt(math.pi / 2.0))
        self.assertRel(s0, 2.0 * math.sqrt((4.0 - math.pi) / 2.0), 1e-9)
        # large nu: R is nearly normal with mean ~ nu and sd ~ sigma
        mean_big, sd_big = rice_moments(50.0, 1.0)
        self.assertLess(abs(mean_big - 50.0), 0.02)
        self.assertLess(abs(sd_big - 1.0), 0.01)
        with self.assertRaises(ValueError):
            rice_moments(-1.0, 1.0)

    def test_fx_03_jcgm102_additive_joint_coverage_factors(self) -> None:
        """FX-03-JCGM102-ADDITIVE: kp 2.45, 2.38, 2.28; kq 2.21, 2.15, 1.87."""
        self.assertLessEqual(abs(math.sqrt(chi_square_radius(0.95, 2)) - 2.448), 5e-4)
        self.assertLessEqual(abs(bonferroni_box_factor(0.95, 2) - 2.2414), 5e-5)
        self.assertLessEqual(abs(joint_box_halfwidth(0.95, 2) - 2.2365), 5e-5)
        for m, text in ((2, "2.24"), (4, "2.5"), (50, "3.29")):
            self.assertLessEqual(
                abs(bonferroni_box_factor(0.95, m) - float(text)), 0.005
            )
        k_exact = bivariate_normal_box_factor(0.95, 0.5)
        self.assertLessEqual(abs(k_exact - 2.2121), 5e-5)
        self.assertLessEqual(abs(bivariate_normal_box_factor(0.95, 0.9) - 2.108), 5e-4)
        self.assertRel(
            bivariate_normal_box_probability(1.3, 0.0),
            (2.0 * 0.9031995154143897 - 1.0) ** 2,
            1e-9,
        )
        self.assertRel(
            bivariate_normal_box_probability(1.3, 1.0), 2.0 * 0.9031995154143897 - 1.0
        )
        stored = {
            "case1": (2.45, 2.214, 0.5),
            "case2": (2.382, 2.153, 0.5),
            "case3": (2.283, 1.87, 0.9),
        }
        size = 15000
        results = {}
        for name, sd3, rect in (
            ("case1", 1.0, False),
            ("case2", 1.0, True),
            ("case3", 3.0, True),
        ):
            third = (
                Uniform(-sd3 * math.sqrt(3.0), sd3 * math.sqrt(3.0))
                if rect
                else Normal(0.0, sd3)
            )
            s = monte_carlo_vector(
                lambda z: (z[0] + z[2], z[1] + z[2]),
                [Normal(0.0, 1.0), Normal(0.0, 1.0), third],
                size=size,
                seed=102,
            )
            j = joint_coverage_factors(s.columns, 0.95)
            results[name] = j
            kp, kq, r = stored[name]
            self.assertLess(abs(j.correlation[0][1] - r), 0.02)
            self.assertLess(abs(j.kp - kp), 0.05)
            self.assertLess(abs(j.kq - kq), 0.05)
        # a rectangular common input lowers both factors
        self.assertGreater(results["case1"].kp, results["case2"].kp)
        self.assertGreater(results["case2"].kp, results["case3"].kp)
        self.assertGreater(results["case1"].kq, results["case2"].kq)
        self.assertGreater(results["case2"].kq, results["case3"].kq)
        # correlation alone (Gaussian, r = 0.9) gives 2.11, the shape takes it to 1.87
        self.assertGreater(
            bivariate_normal_box_factor(0.95, 0.9), results["case3"].kq + 0.15
        )
        self.assertLess(results["case3"].kq, bonferroni_box_factor(0.95, 2))

    def test_fx_03_jcgm102_rx_multivariate_t_and_definiteness(self) -> None:
        """FX-03-JCGM102-RX: u 0.05803 -> 0.1298; eigenvalues 2.99e-05 and -0.000454."""
        sets = [
            [5.007, 0.019663, 1.0456],
            [4.994, 0.019639, 1.0438],
            [5.005, 0.01964, 1.0468],
            [4.99, 0.019685, 1.0428],
            [4.999, 0.019678, 1.0433],
        ]
        sets.append([statistics.fmean(row[j] for row in sets) for j in range(3)])
        ev = type_a_vector_evaluation(sets)
        self.assertEqual((ev.n, ev.dimension, ev.dof), (6, 3, 3))

        def model(z: Sequence[Any]) -> tuple[Any, Any, Any]:
            """Return resistance, reactance and impedance from V, I and phase.

            References:
                [REF-JCGM-102-2011, Section 9.4].

            """
            v, i, phi = z
            return v / i * admath.cos(phi), v / i * admath.sin(phi), v / i

        guf = propagate_gum(model, list(ev.mean), ev.covariance_of_mean)
        for value, text in zip(
            guf.estimate, ("127.7322", "219.8465", "254.2597"), strict=True
        ):
            self.assertStored(value, text)
        for value, text in zip(
            guf.standard_uncertainties, ("0.05803", "0.2413", "0.193"), strict=True
        ):
            self.assertStored(value, text)
        self.assertStored(guf.correlation[0][1], "-0.5884")
        self.assertStored(guf.correlation[0][2], "-0.4853")
        self.assertStored(1.0 - guf.correlation[1][2], "0.007488")
        # the alternative GUF with the t covariance factor (n-1)/(n-N-2) = 5
        assert ev.t_covariance is not None
        alt = propagate_gum(model, list(ev.mean), ev.t_covariance)
        factor = (ev.n - 1) / (ev.n - ev.dimension - 2)
        self.assertEqual(factor, 5.0)
        for a, b, text in zip(
            alt.standard_uncertainties,
            guf.standard_uncertainties,
            ("0.1298", "0.5397", "0.4315"),
            strict=True,
        ):
            self.assertRel(a, b * math.sqrt(factor), 1e-12)
            self.assertStored(a, text)
        # the exact output covariance is singular (Z^2 = R^2 + X^2)
        self.assertEqual(matrix_definiteness(guf.covariance).state, "singular")
        printed = [
            [1.0, -0.588, -0.485],
            [-0.588, 1.0, 1.0 - 0.749e-2],
            [-0.485, 1.0 - 0.749e-2, 1.0],
        ]
        dp = matrix_definiteness(printed)
        self.assertEqual(dp.state, "positive definite")
        self.assertStored(dp.smallest_eigenvalue, "2.99e-05")
        rounded = [row[:] for row in printed]
        rounded[1][2] = rounded[2][1] = 0.993
        dr = matrix_definiteness(rounded)
        self.assertEqual(dr.state, "indefinite")
        self.assertStored(dr.smallest_eigenvalue, "-0.000454")
        mcm = [
            [1.0, -0.587, -0.482],
            [-0.587, 1.0, 1.0 - 0.770e-2],
            [-0.482, 1.0 - 0.770e-2, 1.0],
        ]
        c = matrix_definiteness(mcm)
        self.assertEqual(c.state, "indefinite")
        self.assertLess(c.smallest_eigenvalue, 0.0)
        # Monte Carlo from the multivariate t: reported, not an oracle
        points = draw_multivariate_t(
            list(ev.mean), ev.t_scale_matrix, ev.dof, 20000, 1024
        )
        mc = propagate_samples(model, points, moment_dof=ev.dof)
        self.assertTrue(mc.moments_exist)
        for o, expected in zip(mc.outputs, alt.standard_uncertainties, strict=True):
            assert o.standard_uncertainty is not None
            ratio = o.standard_uncertainty / expected
            self.assertLess(
                abs(ratio - 1.0), 0.35
            )  # slow convergence, infinite 4th moment
        with self.assertRaises(ValueError):
            type_a_vector_evaluation([[1.0, 2.0], [2.0, 1.0]])

    def test_fx_03_gum5_ex4_singular_composition_covariance(self) -> None:
        """FX-03-GUM5-EX4: seven of eight y and u, r(Ar,N2) -0.5516, singular PSD."""
        comps = ["Ar", "CH4", "CO", "CO2", "H2", "H2O", "N2", "O2"]
        nu = [
            [0, 0, 0, 0, 1], [4, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 2, 0],
            [2, 0, 0, 0, 0], [2, 0, 0, 1, 0], [0, 0, 2, 0, 0], [0, 0, 0, 2, 0],
        ]  # fmt: skip
        bounds = [
            (1.00784, 1.00811), (12.0096, 12.0116), (14.00643, 14.00728),
            (15.99903, 15.99977), (39.792, 39.963),
        ]  # fmt: skip
        weight = [0.5 * (a + b) for a, b in bounds]
        u_weight = [(b - a) / math.sqrt(12.0) for a, b in bounds]
        masses = [-152.0243, 93.4951, 717.274]
        u_mass = [0.0005, 0.0008, 0.0007]
        imp1 = {"CH4": (0.1, 0.06), "CO": (0.5, 0.3), "H2O": (1.9, 0.1)}
        imp1.update({"N2": (4.3, 2.1), "O2": (5.3, 2.6)})
        imp2 = {"Ar": (5.0, 3.0), "CH4": (0.008, 0.005), "CO": (0.015, 0.009)}
        imp2.update({"CO2": (0.01, 0.006), "H2": (0.025, 0.015), "H2O": (0.01, 0.006)})
        imp2.update({"O2": (0.005, 0.003)})
        k1, k2 = list(imp1), list(imp2)
        x = masses + weight + [imp1[k][0] for k in k1] + [imp2[k][0] for k in k2]
        u = u_mass + u_weight + [imp1[k][1] for k in k1] + [imp2[k][1] for k in k2]

        def molar(aw: Sequence[Any]) -> list[Any]:
            """Return the molar masses of the eight components.

            References:
                [REF-JCGM-GUM-5-2026, Example 4].

            """
            return [sum(nu[c][e] * aw[e] for e in range(5)) for c in range(8)]

        def model(a: Sequence[Any]) -> tuple[Any, ...]:
            """Return the amount fractions (umol/mol) of the gravimetric mixture.

            References:
                [REF-JCGM-GUM-5-2026, Example 4].

            """
            r, aw = a[:3], a[3:8]
            x1 = dict(zip(k1, a[8 : 8 + len(k1)], strict=True))
            x2 = dict(zip(k2, a[8 + len(k1) :], strict=True))
            f1 = [x1.get(c, 0.0) * 1e-6 for c in comps]
            f2 = [x2.get(c, 0.0) * 1e-6 for c in comps]
            f1[3] = 1.0 - sum(f1[i] for i in range(8) if i != 3)
            f2[6] = 1.0 - sum(f2[i] for i in range(8) if i != 6)
            m = molar(aw)
            mp1 = sum(f1[i] * m[i] for i in range(8))
            mp2 = sum(f2[i] * m[i] for i in range(8))
            n = [
                (r[1] - r[0]) * f1[i] / mp1 + (r[2] - r[1]) * f2[i] / mp2
                for i in range(8)
            ]
            total = sum(n)
            return tuple(v / total * 1e6 for v in n)

        r = propagate_gum(model, x, diagonal([v * v for v in u]))
        stored_y = {
            "Ar": "3.99826158", "CH4": "0.0264319869", "CO": "0.112168626",
            "CO2": "200345.267", "H2": "0.0199913079", "H2O": "0.388657121",
            "N2": "799649.122", "O2": "1.06584098",
        }  # fmt: skip
        stored_u = {
            "Ar": "2.399", "CH4": "0.01267", "CO": "0.06053", "CO2": "3.96",
            "H2": "0.01199", "H2O": "0.0206", "N2": "4.718", "O2": "0.5209",
        }  # fmt: skip
        for i, name in enumerate(comps):
            self.assertLessEqual(
                abs(r.estimate[i] - float(stored_y[name])),
                half_unit(stored_y[name]) * 1.001,
            )
            self.assertLessEqual(
                abs(r.standard_uncertainties[i] - float(stored_u[name])),
                half_unit(stored_u[name]) * 1.001,
            )
        # the fractions sum to 1e6 exactly: the covariance is singular PSD, kept as is
        self.assertLessEqual(abs(sum(r.estimate) - 1e6), 1e-6)
        d = matrix_definiteness(r.covariance)
        self.assertEqual(d.state, "singular")
        self.assertLess(abs(d.smallest_eigenvalue) / d.largest_eigenvalue, 1e-12)
        self.assertStored(r.correlation[0][6], "-0.5516")
        self.assertStored(r.correlation[3][6], "-0.854")
        # printed values that do not reproduce are not oracles
        self.assertGreater(
            abs(r.estimate[5] - 0.379), 0.009
        )  # y(H2O) computes to 0.3887
        self.assertGreater(
            abs(r.standard_uncertainties[3] - 5.0), 1.0
        )  # u(CO2) is 3.96
        # molar masses and the 0.9603 correlation of CO and CO2
        molar_r = propagate_gum(
            lambda z: tuple(molar(z)), weight, diagonal([v * v for v in u_weight])
        )
        for value, text in zip(
            molar_r.estimate,
            (
                "39.8775",
                "16.0425",
                "28.01",
                "44.0094",
                "2.01595",
                "18.01535",
                "28.01371",
                "31.9988",
            ),
            strict=True,
        ):
            self.assertLessEqual(abs(value - float(text)), half_unit(text) * 1.001)
        self.assertStored(molar_r.correlation[2][3], "0.9603")
        # block contributions to u(CO2): masses, atomic weights, impurities
        row = r.jacobian[3]
        blocks = {
            "masses": range(0, 3),
            "weights": range(3, 8),
            "impurities": range(8, len(x)),
        }
        stored_blocks = {"masses": "0.8173", "weights": "3.836", "impurities": "0.5462"}
        for name, idx in blocks.items():
            value = math.sqrt(math.fsum((row[i] * u[i]) ** 2 for i in idx))
            self.assertLessEqual(
                abs(value - float(stored_blocks[name])),
                half_unit(stored_blocks[name]) * 1.001,
            )

    def test_fx_03_gum5_ex4_flags_tiny_negative_eigenvalue_as_singular(self) -> None:
        """FX-03-GUM5-EX4: a PSD matrix is classified, never repaired or rejected."""
        psd = [[1.0, 1.0], [1.0, 1.0]]
        self.assertEqual(matrix_definiteness(psd).state, "singular")
        self.assertEqual(
            matrix_definiteness([[2.0, 0.0], [0.0, 1.0]]).state, "positive definite"
        )
        self.assertEqual(
            matrix_definiteness([[1.0, 2.0], [2.0, 1.0]]).state, "indefinite"
        )
        with self.assertRaises(ValueError):
            matrix_definiteness([[1.0, 2.0], [0.0, 1.0]])


# ---------------------------------------------- accounting and regions


class SampleAccountingTests(ExampleTestCase):
    """Failure accounting, withheld moments and coverage regions."""

    def test_fx_03_gum5_ex2_every_draw_is_accounted_for(self) -> None:
        """FX-03-GUM5-EX2: rejected and failed draws are counted, not dropped."""
        points = [(float(i),) for i in range(40)]

        def model(z: Sequence[float]) -> float:
            """Return ``10 / (z - 5)``, which fails at 5 and is negative below.

            References:
                [REF-JCGM-101-2008, Section 7.4]. No mathematical equation is
                evaluated beyond the quotient.

            """
            return 10.0 / (z[0] - 5.0)

        s = propagate_samples(model, points, domain=lambda z: z[0] != 7.0)
        self.assertEqual(s.draws, 40)
        self.assertEqual(s.rejected_by_domain, 1)
        self.assertEqual(s.failures, 1)
        self.assertEqual(s.retained, 38)
        self.assertEqual(s.retained + s.rejected_by_domain + s.failures, s.draws)
        self.assertRel(s.retained_fraction, 38.0 / 40.0)
        self.assertTrue(s.moments_exist)
        self.assertEqual(s.note, "")
        with self.assertRaises(ValueError):
            propagate_samples(model, points[:10])
        with self.assertRaises(ValueError):
            propagate_samples(lambda z: 0.0 if z[0] < 30 else (0.0, 1.0), points)
        # non-finite outputs count as failures
        s2 = propagate_samples(lambda z: math.inf if z[0] == 3.0 else z[0], points)
        self.assertEqual(s2.failures, 1)

    def test_fx_03_gum5_ex2_t_input_with_two_dof_refuses_moments(self) -> None:
        """FX-03-GUM5-EX2: nu <= 2 withholds mean and sd, keeps quantiles."""
        laws = [StudentT(2, 0.0, 1.0), Normal(0.0, 1.0)]
        s = monte_carlo_vector(lambda z: z[0] + z[1], laws, size=3000, seed=2)
        self.assertFalse(s.moments_exist)
        self.assertIsNone(s.outputs[0].mean)
        self.assertIsNone(s.outputs[0].standard_uncertainty)
        self.assertIsNotNone(s.outputs[0].median)
        self.assertLess(abs(s.outputs[0].median), 0.2)
        ok = monte_carlo_vector(
            lambda z: z[0] + z[1],
            [StudentT(3, 0.0, 1.0), Normal(0.0, 1.0)],
            size=3000,
            seed=2,
        )
        self.assertTrue(ok.moments_exist)
        self.assertIsNotNone(ok.outputs[0].standard_uncertainty)

    def test_fx_03_tn1900_e11_region_of_a_unimodal_sample_is_one_interval(self) -> None:
        """FX-03-TN1900-E11: a normal output gives one interval about +-u for 68 %."""
        s = monte_carlo_vector(lambda z: z[0], [Normal(10.0, 1.0)], size=20000, seed=3)
        region = highest_density_region(
            s.columns[0], 0.6827, lower=5.0, upper=15.0, bins=200, smoothing_bins=3.0
        )
        self.assertEqual(region.components, 1)
        lo, hi = region.intervals[0]
        self.assertLess(abs(lo - 9.0), 0.2)
        self.assertLess(abs(hi - 11.0), 0.2)
        self.assertTrue(region.contains(10.0))
        self.assertGreaterEqual(region.mass, 0.67)
        check = gaussian_summary_check(s.columns, 0.95)
        self.assertTrue(check.valid)
        with self.assertRaises(ValueError):
            highest_density_region([1.0], 0.5, lower=1.0, upper=0.0)

    def test_fx_03_joint_coverage_of_independent_marginals(self) -> None:
        """FX-03-JOINT: two independent normals have kp 2.448 and box 2.2365."""
        s = monte_carlo_vector(
            lambda z: (z[0], z[1]), [Normal(0, 1), Normal(0, 1)], size=20000, seed=9
        )
        j = joint_coverage_factors(s.columns, 0.95)
        self.assertLess(abs(j.kp - math.sqrt(chi_square_radius(0.95, 2))), 0.04)
        self.assertLess(abs(j.kq - joint_box_halfwidth(0.95, 2)), 0.04)
        self.assertEqual(j.dimension, 2)
        with self.assertRaises(ValueError):
            joint_coverage_factors([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])


# ----------------------------------------- exact distributions of sums


class UniformSumTests(ExampleTestCase):
    """Exact sums of rectangular inputs."""

    def test_fx_03_gum5_ex6_uniform_sum_cdf_closed_forms(self) -> None:
        """FX-03-GUM5-EX6: cdf of one, two and four rectangles in closed form."""
        self.assertRel(uniform_sum_cdf([1.0], 0.5), 0.75)
        self.assertEqual(uniform_sum_cdf([1.0], -2.0), 0.0)
        self.assertEqual(uniform_sum_cdf([1.0], 2.0), 1.0)
        # two equal rectangles: the triangle on [-2, 2], F(x) = 1/2 + x/2 - x^2/8 ...
        x = 0.7
        expected = 0.5 + x / 2.0 - x * x / 8.0 if x < 2.0 else 1.0
        self.assertRel(uniform_sum_cdf([1.0, 1.0], x), expected)
        self.assertRel(uniform_sum_cdf([1.0, 1.0], -x), 1.0 - expected)
        # four equal rectangles: Irwin-Hall, F(0) = 1/2 by symmetry
        self.assertRel(uniform_sum_cdf([0.5] * 4, 0.0), 0.5)
        # quantile inverts the cdf
        for p in (0.025, 0.5, 0.975):
            q = uniform_sum_quantile([1.0, 2.0, 0.5], p)
            self.assertRel(uniform_sum_cdf([1.0, 2.0, 0.5], q), p, 1e-9)
        with self.assertRaises(ValueError):
            uniform_sum_cdf([1.0, -1.0], 0.0)


# -------------------------------------------- shared simulations


_GAUGE_ESTIMATES = [50_000_623.0, 215.0, 0.0, 0.0, 11.5e-6, -0.1, 0.0, 0.0, 0.0]


def _gauge_model(z: Sequence[Any]) -> Any:
    """Return the gauge-block length deviation of model (37) of JCGM 101.

    Args:
        z: ``(Ls, D, d1, d2, alphaS, theta0, Delta, dalpha, dtheta)``.

    Returns:
        ``Ls + D + d1 + d2 - Ls (da (th0 + Delta) + aS dt) - 50_000_000``.

    References:
        [REF-JCGM-101-2008, Section 9.5].

    """
    ls, d, d1, d2, a_s, th0, delta, da, dt = z
    return ls + d + d1 + d2 - ls * (da * (th0 + delta) + a_s * dt) - 50_000_000.0


def _gauge_runs(*, model_kind: str) -> list[Any]:
    """Run five replicate Monte Carlo propagations of the gauge-block model.

    Args:
        model_kind: ``"jcgm101"`` for the scales of Table 10 or ``"gum5"`` for
            those of GUM-5 Table 8.1.

    Returns:
        Five summaries with the 99 % intervals.

    References:
        [REF-JCGM-101-2008, Section 9.5], [REF-JCGM-GUM-5-2026, Example 8].

    """
    scales = (6.0, 4.0, 7.0) if model_kind == "jcgm101" else (5.8, 3.9, 6.7)
    laws = [
        StudentT(18, 50_000_623.0, 25.0),
        StudentT(24, 215.0, scales[0]),
        StudentT(5, 0.0, scales[1]),
        StudentT(8, 0.0, scales[2]),
        Uniform(9.5e-6, 13.5e-6),
        Normal(-0.1, 0.2),
        ArcsineLaw(0.0, 0.5),
        CurvilinearTrapezoid(-1e-6, 1e-6, 0.1e-6),
        CurvilinearTrapezoid(-0.05, 0.05, 0.025),
    ]
    return [
        monte_carlo_vector(_gauge_model, laws, size=10000, seed=100 + k, coverage=0.99)
        for k in range(5)
    ]


Model = Callable[[Sequence[Any]], Any]

if __name__ == "__main__":
    unittest.main()
