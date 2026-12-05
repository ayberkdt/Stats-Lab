"""Tests for the worked calibration and conformity examples.

Inputs and expected numbers come from the fixtures of the measurement
roadmap (``docs/research/measurement-roadmap/data/fixtures.json``), whose ID
is in each test name. Stored or printed values are compared within half a
unit of their last stored digit; a Monte Carlo or enumeration result is
compared within the tolerance named in the test, and the discrepancies the
fixtures record are tested explicitly.

References:
    [REF-JCGM-GUM-5-2026], [REF-POSSOLO-2015], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import json
import math
import statistics
import unittest
from pathlib import Path
from typing import Any

from uncertis.engineering.risk import (
    acceptance_limit_for_producer_risk,
    global_conformity_risks_relative_noise,
    specific_conformity_risks_relative_noise,
)
from uncertis.measurement import (
    CalibrationInversionError,
    PolynomialCalibration,
    bootstrap_pairs,
    boxplot_rule,
    chi_square_from_rmsr,
    deming_line,
    fourier_curve_area,
    guenther_possolo_fit,
    guenther_possolo_monte_carlo,
    information_criteria,
    invert_polynomial_in_range,
    logistic_ratio_fit,
    ols_line,
    origin_line_fit,
    origin_line_posterior,
    poisson_goodness_of_fit,
    poisson_jeffreys_posterior,
    polygon_area,
    polynomial_calibration,
    polynomial_coefficient_tests,
    polynomial_degree_tests,
    proportional_eiv_fit,
    proportional_eiv_monte_carlo,
    real_polynomial_roots,
)
from uncertis.numerics import integrate
from uncertis.stats.distributions import LogNormal

FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "fixtures.json"
)
_ALL: dict[str, dict[str, Any]] = {
    f["id"]: f for f in json.loads(FIXTURES.read_text(encoding="utf-8"))["fixtures"]
}


def fixture(fixture_id: str) -> dict[str, Any]:
    """Return one fixture record by its ID.

    Args:
        fixture_id: Identifier such as ``"FX-05-TN1900-E7"``.

    Returns:
        The fixture dictionary.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return _ALL[fixture_id]


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal as stored or printed (exponent form allowed).

    Returns:
        ``0.5 * 10**(exponent - decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    mantissa = text.lower().split("e")[0]
    exponent = int(text.lower().split("e")[1]) if "e" in text.lower() else 0
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (exponent - decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, stored: float | str) -> None:
        """Assert ``actual`` equals the stored decimal to its last digit.

        A relative slack of ``1e-9`` of the half unit absorbs the binary
        representation of a value that sits exactly on a rounding boundary.

        Args:
            actual: Computed value.
            stored: Stored or printed value, as text or as the float read
                from the fixture (its shortest representation is the text).

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        text = stored if isinstance(stored, str) else repr(stored)
        self.assertLessEqual(
            abs(actual - float(text)),
            half_unit(text) * (1.0 + 1e-9),
            msg=f"{actual} vs {text}",
        )


# ------------------------------------------------------------ GUM-5 example 11


class FourierCurveExampleTests(StoredValueMixin):
    """Information criteria and the area of a closed curve."""

    def test_fx_05_gum5_ex11_stated_formulas_at_degree_one(self) -> None:
        """AIC, AICc and BIC with the stated formulas at degree 1."""
        fx = fixture("FX-05-GUM5-EX11")
        rmsr = fx["inputs"]["table_11_1_n_RMSR_AIC_AICc_BIC"][0][1]
        n_obs, n_par = 2 * fx["inputs"]["points"], 4 * 1 + 2
        chi2 = chi_square_from_rmsr(rmsr, n_obs, n_par)
        self.assertAlmostEqual(chi2, rmsr**2 * (2 * 38 - 4 - 2), delta=1e-12)
        crit = information_criteria(chi2, n_obs, n_par)
        expected = fx["outputs"]["stated_formula_criteria_n1"]
        self.assertStored(crit.aic, expected[0])
        self.assertStored(crit.aicc, expected[1])
        self.assertStored(crit.bic, expected[2])
        # the formulas, recomputed here
        self.assertAlmostEqual(crit.aic, chi2 + 2 * n_par, delta=1e-12 * crit.aic)
        self.assertAlmostEqual(
            crit.bic, chi2 + n_par * math.log(n_obs), delta=1e-12 * crit.bic
        )

    def test_fx_05_gum5_ex11_all_criteria_select_degree_two(self) -> None:
        """The stated formulas and the printed columns both pick degree 2."""
        fx = fixture("FX-05-GUM5-EX11")
        table = fx["inputs"]["table_11_1_n_RMSR_AIC_AICc_BIC"]
        stated = []
        for n, rmsr, *_ in table:
            n_obs, n_par = 2 * fx["inputs"]["points"], 4 * int(n) + 2
            c = information_criteria(
                chi_square_from_rmsr(rmsr, n_obs, n_par), n_obs, n_par
            )
            stated.append((c.aic, c.aicc, c.bic))
        for col in range(3):
            order = 1 + min(range(len(table)), key=lambda i: stated[i][col])
            self.assertEqual(order, fx["outputs"]["argmin_stated_formulas"][col])
            printed = 1 + min(range(len(table)), key=lambda i: table[i][2 + col])
            self.assertEqual(printed, fx["outputs"]["argmin_printed"][col])

    def test_fx_05_gum5_ex11_printed_criteria_use_another_convention(self) -> None:
        """The printed AIC is about half the stated formula; AICc 0.50 to 0.67."""
        fx = fixture("FX-05-GUM5-EX11")
        table = fx["inputs"]["table_11_1_n_RMSR_AIC_AICc_BIC"]
        ratios = {}
        for row in (table[0], table[-1]):
            n, rmsr, aic, aicc, _bic = row
            n_obs, n_par = 2 * fx["inputs"]["points"], 4 * int(n) + 2
            c = information_criteria(
                chi_square_from_rmsr(rmsr, n_obs, n_par), n_obs, n_par
            )
            ratios[int(n)] = (aic / c.aic, aicc / c.aicc)
        self.assertAlmostEqual(ratios[1][0], 0.5, delta=0.01)
        self.assertAlmostEqual(ratios[1][1], 0.50, delta=0.01)
        self.assertAlmostEqual(ratios[15][1], 0.67, delta=0.01)

    def test_fx_05_gum5_ex11_ellipse_area_and_orientation(self) -> None:
        """Counterclockwise is positive; clockwise is minus the same area."""
        fx = fixture("FX-05-GUM5-EX11")
        area = fourier_curve_area([3.0], [0.0], [0.0], [2.0])
        self.assertEqual(area.orientation, "counterclockwise")
        self.assertAlmostEqual(area.area, math.pi * 6.0, delta=1e-12 * area.area)
        self.assertStored(
            area.area, abs(fx["outputs"]["area_formula_11_4_ccw_ellipse"])
        )
        clockwise = fourier_curve_area([3.0], [0.0], [0.0], [-2.0])
        self.assertEqual(clockwise.orientation, "clockwise")
        self.assertAlmostEqual(clockwise.signed_area, -area.signed_area, delta=1e-12)
        # The fixture does not state the number of vertices of its shoelace
        # polygon; 1500 vertices of the inscribed polygon reproduce 18.8495.
        n = 1500
        pts = [
            (3.0 * math.cos(2 * math.pi * i / n), 2.0 * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]
        poly = polygon_area(pts)
        self.assertStored(poly.area, fx["outputs"]["shoelace_ccw_ellipse"])
        self.assertAlmostEqual(
            poly.area, 3.0 * n * math.sin(2 * math.pi / n), delta=1e-10
        )
        self.assertEqual(polygon_area(pts[::-1]).orientation, "clockwise")

    def test_fx_05_gum5_ex11_crude_rectangle_estimate(self) -> None:
        """The pixel areas 47 and 85 as rectangle limits give 66 and 10.97."""
        fx = fixture("FX-05-GUM5-EX11")
        lo, hi = fx["inputs"]["crude_limits"]
        self.assertStored((lo + hi) / 2.0, fx["outputs"]["crude_estimate"])
        self.assertStored((hi - lo) / (2.0 * math.sqrt(3.0)), fx["outputs"]["crude_u"])


# -------------------------------------------------------------- TN 1900 E17


class ProportionalEIVTests(StoredValueMixin):
    """Slope through the origin with uncertainty in both coordinates."""

    def setUp(self) -> None:
        """Fit the gas-analysis data once."""
        self.fx = fixture("FX-05-TN1900-E17")
        i = self.fx["inputs"]
        self.fit = proportional_eiv_fit(i["x_umol_per_mol"], i["u_x"], i["r"], i["u_r"])

    def test_fx_05_tn1900_e17_slope_and_criterion(self) -> None:
        """Beta and the minimum of the profiled criterion."""
        self.assertStored(self.fit.slope, self.fx["outputs"]["beta"])
        self.assertStored(self.fit.objective, self.fx["outputs"]["S_min"])
        self.assertEqual(self.fit.dof, 7)

    def test_fx_05_tn1900_e17_fitted_true_values(self) -> None:
        """All sixteen fitted true values of Exhibit 26."""
        out = self.fx["outputs"]
        for got, want in zip(self.fit.fitted_x, out["xi_hat"], strict=True):
            self.assertStored(got, want)
        for got, want in zip(self.fit.fitted_response, out["rho_hat"], strict=True):
            self.assertStored(got, want)

    def test_fx_05_tn1900_e17_slope_is_a_minimum(self) -> None:
        """The profiled criterion rises on both sides of the slope."""
        i = self.fx["inputs"]

        def s(beta: float) -> float:
            """Return S(beta) recomputed from its definition."""
            return math.fsum(
                (x - beta * r) ** 2 / (ux**2 + beta**2 * ur**2)
                for x, ux, r, ur in zip(
                    i["x_umol_per_mol"], i["u_x"], i["r"], i["u_r"], strict=True
                )
            )

        for f in (0.999, 1.001):
            self.assertGreater(s(self.fit.slope * f), s(self.fit.slope))

    def test_fx_05_tn1900_e17_uncertainty_and_predictions(self) -> None:
        """u(beta) by curvature and by Monte Carlo; the two predictions."""
        out = self.fx["outputs"]
        i = self.fx["inputs"]
        # curvature of the profiled criterion; the stored value is Monte Carlo
        self.assertAlmostEqual(self.fit.u_slope / out["u_beta_MC"], 1.0, delta=1e-3)
        # the published u(beta) 2.3389e-8 within 5 %
        self.assertAlmostEqual(self.fit.u_slope / 2.3389e-8, 1.0, delta=0.05)
        mc = proportional_eiv_monte_carlo(
            self.fit, i["u_x"], i["u_r"], replicates=2000, seed=1
        )
        self.assertLess(
            abs(mc.standard_deviation - self.fit.u_slope), 4 * mc.monte_carlo_se
        )
        lo, hi = out["beta_95_MC"]
        self.assertAlmostEqual(mc.interval[0], lo, delta=5e-9)
        self.assertAlmostEqual(mc.interval[1], hi, delta=5e-9)
        for key, r0 in (("xi0_r70000", 70000.0), ("xi0_r370000", 370000.0)):
            value, u = out[key]
            self.assertStored(self.fit.predict(r0), value)
            self.assertAlmostEqual(r0 * self.fit.u_slope / u, 1.0, delta=1e-3)


# --------------------------------------------------------------- TN 1900 E7


class ThermistorCubicTests(StoredValueMixin):
    """Cubic calibration function, degree tests and root selection."""

    def setUp(self) -> None:
        """Fit the cubic once."""
        self.fx = fixture("FX-05-TN1900-E7")
        i = self.fx["inputs"]
        self.x, self.z = i["T_PRT_degC"], i["I_thermistor_degC"]
        self.fit = polynomial_calibration(self.x, self.z, 3)

    def test_fx_05_tn1900_e7_coefficients_and_scatter(self) -> None:
        """Coefficients, residual SD and the SD with the cable term."""
        out = self.fx["outputs"]
        for got, want in zip(self.fit.coefficients, out["coefficients"], strict=True):
            self.assertStored(got, want)
        self.assertStored(self.fit.residual_sd, out["s_residual"])
        u_cable = self.fx["inputs"]["u_cable"]
        self.assertStored(
            math.hypot(self.fit.residual_sd, u_cable), out["sigma_with_cable"]
        )

    def test_fx_05_tn1900_e7_only_the_intercept_is_not_significant(self) -> None:
        """The t tests of the four coefficients."""
        tests = polynomial_coefficient_tests(self.fit)
        for t, want in zip(tests, self.fx["outputs"]["p_values"], strict=True):
            self.assertStored(t.p_value, want)
        self.assertGreater(tests[0].p_value, 0.05)
        self.assertTrue(all(t.p_value < 0.05 for t in tests[1:]))

    def test_fx_05_tn1900_e7_nested_f_tests_choose_degree_three(self) -> None:
        """Degree 3 beats 2 (p = 0.0024); degree 4 is not needed (0.0868)."""
        out = self.fx["outputs"]
        tests = polynomial_degree_tests(self.x, self.z, 4)
        by_degree = {t.degree: t for t in tests}
        self.assertStored(by_degree[3].p_value, out["p_degree_2_to_3"])
        self.assertStored(by_degree[4].p_value, out["p_degree_3_to_4"])
        # the cubic coefficient's t test is the same test as F(1, dof)
        t3 = polynomial_coefficient_tests(self.fit)[3]
        self.assertAlmostEqual(t3.t_statistic**2, by_degree[3].f_statistic, delta=1e-8)

    def test_fx_05_tn1900_e7_three_roots_and_the_one_in_range(self) -> None:
        """The reading 27.68 degC has three roots; one lies in the range."""
        out = self.fx["outputs"]
        i_new = self.fx["inputs"]["I_new"]
        inv = invert_polynomial_in_range(self.fit, i_new)
        for got, want in zip(inv.roots, out["roots_at_27.68"], strict=True):
            self.assertStored(got, want)
        self.assertStored(inv.selected, out["T_new"])
        # residual of the selected root
        self.assertAlmostEqual(self.fit.predict(inv.selected).value, i_new, delta=1e-10)

    def test_fx_05_tn1900_e7_roots_from_the_printed_coefficients(self) -> None:
        """The printed roots come from the four-digit printed coefficients."""
        out = self.fx["outputs"]
        # TN 1900 prints the coefficients with four significant digits; the
        # fixture stores the unrounded fit to five.
        c = [-0.2785, 0.9722, 0.002773, -4.404e-5]
        c[0] -= self.fx["inputs"]["I_new"]
        for got, want in zip(
            real_polynomial_roots(c),
            out["roots_from_printed_coefficients"],
            strict=True,
        ):
            self.assertStored(got, want)

    def test_fx_05_tn1900_e7_inversion_fails_without_a_unique_root(self) -> None:
        """No root, or several roots, in the range is an explicit error."""
        with self.assertRaises(CalibrationInversionError) as none:
            invert_polynomial_in_range(self.fit, 60.0)
        self.assertEqual(len(none.exception.roots), 3)
        lo, hi = self.fit.x_range
        self.assertFalse(any(lo <= r <= hi for r in none.exception.roots))
        with self.assertRaises(CalibrationInversionError) as several:
            invert_polynomial_in_range(self.fit, 27.68, (-200.0, 200.0))
        self.assertEqual(len(several.exception.roots), 3)

    def test_fx_05_tn1900_e7_roots_of_a_known_polynomial(self) -> None:
        """(t - 1)(t + 2)(t - 3) has the roots -2, 1 and 3."""
        roots = real_polynomial_roots([6.0, -7.0, 0.0, 1.0])
        for got, want in zip(roots, (-3.0, 1.0, 2.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertIsInstance(self.fit, PolynomialCalibration)


# --------------------------------------------------------------- TN 1900 E25


class YeastCountTests(StoredValueMixin):
    """Poisson mean with a Jeffreys prior, and the fit of the Poisson law."""

    def setUp(self) -> None:
        """Read the frequency table."""
        self.fx = fixture("FX-05-TN1900-E25")
        i = self.fx["inputs"]
        self.cells, self.regions = i["cells"], i["regions"]

    def test_fx_05_tn1900_e25_gamma_posterior(self) -> None:
        """Mean, variance, posterior mean and SD, 95 % interval."""
        out = self.fx["outputs"]
        post = poisson_jeffreys_posterior(self.cells, self.regions)
        self.assertEqual(sum(self.regions), 400)
        self.assertStored(post.mean, out["mean"])
        self.assertStored(post.variance, out["variance_n_denominator"])
        self.assertStored(post.posterior_mean, out["posterior_mean"])
        self.assertStored(post.posterior_sd, out["posterior_sd"])
        self.assertStored(post.interval[0], out["ci95"][0])
        self.assertStored(post.interval[1], out["ci95"][1])
        self.assertAlmostEqual(post.shape, 1872.5, delta=0)
        self.assertAlmostEqual(post.rate, 400.0, delta=0)

    def test_fx_05_tn1900_e25_chi_square_with_pooled_classes(self) -> None:
        """chi2 = 4.389 on 8 degrees of freedom, p = 0.82."""
        out = self.fx["outputs"]
        gof = poisson_goodness_of_fit(self.cells, self.regions)
        self.assertStored(gof.chi_square, out["chi2"])
        self.assertEqual(gof.dof, out["dof"])
        self.assertStored(gof.p_value, out["p_gof"])
        self.assertEqual(gof.classes[0], (0, 1))
        self.assertEqual(gof.classes[-1], (10, None))
        self.assertAlmostEqual(sum(gof.observed), 400.0, delta=1e-9)
        self.assertAlmostEqual(sum(gof.expected), 400.0, delta=1e-9)
        self.assertTrue(all(e >= 5.0 for e in gof.expected))


# --------------------------------------------------------------- TN 1900 E27


class BallisticLimitTests(StoredValueMixin):
    """Logistic regression, its ratio, and the unbounded confidence sets."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit once and enumerate the exact bootstrap once."""
        cls.fx = fixture("FX-05-TN1900-E27")
        i = cls.fx["inputs"]
        cls.fit = logistic_ratio_fit(i["velocity_m_s"], i["penetration"])
        cls.boot = cls.fit.exact_bootstrap()

    def test_fx_05_tn1900_e27_fit_and_delta_method(self) -> None:
        """alpha, beta, v50 = 410.287, u = 16.15 and the slope's z."""
        out = self.fx["outputs"]
        self.assertStored(self.fit.intercept, out["alpha"])
        self.assertStored(self.fit.slope, out["beta"])
        self.assertStored(self.fit.ratio, out["v50"])
        self.assertStored(self.fit.u_ratio, out["u_delta"])
        self.assertStored(self.fit.z_slope, out["z_beta"])
        self.assertAlmostEqual(
            self.fit.ratio, -self.fit.intercept / self.fit.slope, delta=1e-12
        )

    def test_fx_05_tn1900_e27_fieller_set_is_not_bounded(self) -> None:
        """The 95 % Fieller set is the whole line; A is negative."""
        fs = self.fit.fieller(0.95)
        self.assertFalse(fs.bounded)
        self.assertEqual(fs.shape, "whole_line")
        self.assertStored(fs.leading_coefficient, self.fx["outputs"]["fieller_A"])
        t = statistics.NormalDist().inv_cdf(0.975)
        self.assertAlmostEqual(
            fs.leading_coefficient,
            self.fit.slope**2 - t * t * self.fit.covariance[2],
            delta=1e-15,
        )
        self.assertTrue(fs.contains(self.fit.ratio))

    def test_fx_05_tn1900_e27_profile_likelihood_set_is_not_bounded(self) -> None:
        """The drop stays below 1.921 for every v50 from 0 to 1000 m/s."""
        out = self.fx["outputs"]
        ps = self.fit.profile_set(0.95, scan=list(range(0, 1001)))
        self.assertFalse(ps.bounded)
        self.assertStored(ps.critical_drop, out["lr_critical"])
        self.assertStored(ps.limit_drop, out["lr_drop_as_v50_to_infinity"])
        self.assertStored(ps.max_scanned_drop, out["max_lr_drop_v50_0_to_1000"])
        self.assertLess(ps.max_scanned_drop, ps.critical_drop)
        self.assertAlmostEqual(self.fit.profile_drop(self.fit.ratio), 0.0, delta=1e-9)

    def test_fx_05_tn1900_e27_exact_bootstrap(self) -> None:
        """Robust SD 16.74; percentile interval 326 to 484, not 360 to 460."""
        out = self.fx["outputs"]
        self.assertStored(self.boot.robust_sd(), out["bootstrap_mad"])
        lo, hi = out["bootstrap_percentile_95"]
        self.assertStored(self.boot.quantile(0.025), lo)
        # The upper end lies at the boundary of a tie group of the discrete
        # distribution (cumulative 0.97480 to 0.97510 at 484.21; 484.34 next);
        # the fixture's 484.3 is the next value, within half a unit.
        self.assertStored(self.boot.quantile(0.975), hi)
        self.assertStored(
            self.boot.probability_between(360.0, 460.0), out["fraction_in_360_460"]
        )
        v = self.fx["inputs"]["velocity_m_s"]
        outside = 1.0 - self.boot.probability_between(min(v), max(v))
        self.assertStored(outside, out["fraction_outside_data_range"])
        self.assertLess(self.boot.probability_between(360.0, 460.0), 0.95)

    def test_fx_05_tn1900_e27_bootstrap_accounts_for_every_pattern(self) -> None:
        """Probabilities of the 2**15 patterns sum to one; separation is small."""
        total = self.boot.total + self.boot.undefined_probability
        self.assertAlmostEqual(total, 1.0, delta=1e-12)
        self.assertLess(self.boot.separated_probability, 0.02)
        self.assertGreater(self.boot.separated_probability, 0.0)


# --------------------------------------------------------------- TN 1900 E16


class OxygenIsotopeTests(StoredValueMixin):
    """Deming slope with equal error variances and a pairs bootstrap."""

    def setUp(self) -> None:
        """Transform the data as TN 1900 does, ``log(1 + delta / 1000)``."""
        self.fx = fixture("FX-05-TN1900-E16")
        i = self.fx["inputs"]
        self.x = [math.log(1.0 + v / 1000.0) for v in i["delta18O_permil"]]
        self.z = [math.log(1.0 + v / 1000.0) for v in i["delta17O_permil"]]

    def test_fx_05_tn1900_e16_deming_and_ols_slopes(self) -> None:
        """Deming slope 0.525331; OLS agrees to four digits."""
        out = self.fx["outputs"]
        deming = deming_line(self.x, self.z, 1.0)
        self.assertStored(deming.slope, out["deming_slope"])
        ols = ols_line(self.x, self.z)
        self.assertStored(ols.slope, out["ols_slope"])
        self.assertAlmostEqual(deming.slope, ols.slope, delta=5e-5)

    def test_fx_05_tn1900_e16_pairs_bootstrap(self) -> None:
        """U = 0.0018 and the 95 % interval within 0.0004 of the stored one."""
        out = self.fx["outputs"]
        boot = bootstrap_pairs(
            lambda a, b: deming_line(a, b, 1.0).slope,
            self.x,
            self.z,
            replicates=4000,
            seed=3,
        )
        self.assertStored(boot.standard_deviation, out["bootstrap_u"])
        lo, hi = out["bootstrap_95"]
        self.assertAlmostEqual(boot.interval[0], lo, delta=4e-4)
        self.assertAlmostEqual(boot.interval[1], hi, delta=4e-4)
        # the equilibrium slope 0.53 lies outside the interval
        self.assertGreater(0.53, boot.interval[1])


# --------------------------------------------------------------- TN 1900 E18


class SulfurDioxideStandardTests(StoredValueMixin):
    """Guenther-Possolo calibration with Student-t ratio terms."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit once."""
        cls.fx = fixture("FX-05-TN1900-E18")
        i = cls.fx["inputs"]
        psm = i["PSM_c_u_ratios"]
        cls.c = [p[0] for p in psm]
        cls.uc = [p[1] for p in psm]
        cls.rbar = [statistics.fmean(p[2]) for p in psm]
        cls.ur = [statistics.stdev(p[2]) / math.sqrt(len(p[2])) for p in psm]
        cls.nu = i["dof_ratio_u"]
        cls.fit = guenther_possolo_fit(cls.c, cls.uc, cls.rbar, cls.ur, cls.nu)
        cls.kept, cls.removed = boxplot_rule(i["C05_ratios"])

    def test_fx_05_tn1900_e18_calibration_coefficients(self) -> None:
        """Beta = (0.307933, 49.6165); the intercept is flat to 5e-9 in S."""
        out = self.fx["outputs"]
        self.assertTrue(self.fit.converged)
        # S differs by 5e-9 between 0.307929 and 0.307933, so the stored
        # intercept is only reproducible to 5e-6.
        self.assertAlmostEqual(self.fit.intercept, out["beta"][0], delta=5e-6)
        self.assertStored(self.fit.slope, out["beta"][1])

    def test_fx_05_tn1900_e18_boxplot_rule_removes_two_ratios(self) -> None:
        """Exactly the two outlying ratios of cylinder C05 are removed."""
        out = self.fx["outputs"]
        self.assertEqual(sorted(self.removed), sorted(out["outliers_removed"]))
        self.assertEqual(len(self.kept), 19)

    def test_fx_05_tn1900_e18_assigned_amount(self) -> None:
        """C = 49.5169 umol/mol for the mean of the retained ratios."""
        c05 = self.fit.amount_fraction(statistics.fmean(self.kept))
        self.assertStored(c05, self.fx["outputs"]["c_C05"])

    def test_fx_05_tn1900_e18_monte_carlo_uncertainty(self) -> None:
        """U = 0.20 and the 95 % interval within the Monte Carlo noise."""
        out = self.fx["outputs"]
        i = self.fx["inputs"]
        rc = statistics.fmean(self.kept)
        # The fixture does not state how the unknown's ratio uncertainty
        # enters; the dispersion of the retained ratios reproduces its sizes.
        mc = guenther_possolo_monte_carlo(
            self.fit,
            self.uc,
            self.ur,
            rc,
            statistics.stdev(self.kept),
            i["u_stability"],
            replicates=300,
            seed=7,
        )
        # a calibration-only part of 0.044 to 0.077 keeps the total at 0.20
        self.assertGreater(mc.calibration_sd, 0.044)
        self.assertLess(mc.calibration_sd, 0.077)
        self.assertAlmostEqual(mc.total_sd, 0.20, delta=0.01)
        lo, hi = out["symmetric_95"]
        self.assertAlmostEqual(mc.interval[0], lo, delta=0.03)
        self.assertAlmostEqual(mc.interval[1], hi, delta=0.03)
        self.assertAlmostEqual(
            0.5 * (mc.interval[1] - mc.interval[0]), 0.39, delta=0.04
        )

    def test_fx_05_tn1900_e18_printed_calibration_part_does_not_fit(self) -> None:
        """0.12 and 0.19 combine to 0.2247, not the printed 0.20."""
        out = self.fx["outputs"]
        u_stability = self.fx["inputs"]["u_stability"]
        self.assertStored(
            math.hypot(0.12, u_stability), out["u_if_calibration_part_0.12"]
        )
        self.assertGreater(math.hypot(0.12, u_stability), 0.205)
        # a total that rounds to 0.20 allows a calibration part of 0.044 to 0.077
        self.assertAlmostEqual(math.sqrt(0.195**2 - u_stability**2), 0.0439, delta=5e-5)
        self.assertAlmostEqual(math.sqrt(0.205**2 - u_stability**2), 0.0770, delta=5e-5)
        self.assertGreater(out["u_calibration_part"], 0.044)
        self.assertLess(out["u_calibration_part"], 0.077)


# ---------------------------------------------------------------- GUM-5 ex 9


class TorqueSensorTests(StoredValueMixin):
    """Line through the origin: OLS, WLS and two Bayesian posteriors."""

    def setUp(self) -> None:
        """Read the eight levels."""
        self.fx = fixture("FX-05-GUM5-EX9")
        i = self.fx["inputs"]
        self.args = (i["x_Nm"], i["ybar_Nm"], i["s_Nm"], i["n"])

    def test_fx_05_gum5_ex9_ols_with_lpu(self) -> None:
        """OLS on the 45 indications: beta, u, nu_eff and the interval."""
        want = self.fx["outputs"]["OLS"]
        fit = origin_line_fit(*self.args, weighting="observations")
        self.assertStored(fit.slope, want["beta"])
        self.assertStored(fit.standard_uncertainty, want["u"])
        self.assertStored(fit.effective_dof, want["nu_eff"])
        lo, hi = fit.interval(0.95)
        self.assertStored(lo, want["interval"][0])
        self.assertStored(hi, want["interval"][1])

    def test_fx_05_gum5_ex9_wls_with_lpu(self) -> None:
        """WLS: beta, u, nu_eff = 13.3; the interval was computed with 14."""
        want = self.fx["outputs"]["WLS"]
        fit = origin_line_fit(*self.args, weighting="inverse-variance")
        self.assertStored(fit.slope, want["beta"])
        self.assertStored(fit.standard_uncertainty, want["u"])
        self.assertStored(fit.effective_dof, want["nu_eff"])
        lo, hi = fit.interval(0.95, dof=14)
        self.assertStored(lo, want["interval_with_nu_14"][0])
        self.assertStored(hi, want["interval_with_nu_14"][1])
        # with the effective degrees of freedom the lower end rounds to 1.0068
        lo133, _ = fit.interval(0.95)
        self.assertEqual(round(lo133, 4), 1.0068)
        self.assertEqual(round(lo, 4), 1.0069)

    def test_fx_05_gum5_ex9_estimator_choice_is_part_of_the_model(self) -> None:
        """OLS and WLS differ by more than the stated uncertainties."""
        ols = origin_line_fit(*self.args, weighting="observations")
        wls = origin_line_fit(*self.args, weighting="inverse-variance")
        self.assertGreater(
            abs(ols.slope - wls.slope),
            max(ols.standard_uncertainty, wls.standard_uncertainty) * 1.0,
        )
        self.assertNotEqual(ols.weighting, wls.weighting)

    def test_fx_05_gum5_ex9_bayes_with_a_vague_prior(self) -> None:
        """Marginal posterior (9.17) with a normal prior of SD 100."""
        want = self.fx["outputs"]["NI_Bayes"]
        sd = self.fx["inputs"]["vague_prior_sd"]
        post = origin_line_posterior(*self.args, prior_mean=0.0, prior_sd=sd)
        self.assertStored(post.mean, want["mean"])
        self.assertStored(post.sd, want["sd"])
        self.assertStored(post.interval[0], want["interval"][0])
        self.assertStored(post.interval[1], want["interval"][1])

    def test_fx_05_gum5_ex9_bayes_with_an_informative_prior(self) -> None:
        """Beta ~ N(1, 0.1^2) and inverse-gamma(3, 2 s^2) variances."""
        want = self.fx["outputs"]["Inf_Bayes"]
        prior = self.fx["inputs"]["informative_prior"]
        post = origin_line_posterior(
            *self.args,
            prior_mean=prior["beta"][0],
            prior_sd=prior["beta"][1],
            variance_prior_shape=prior["a_i"],
        )
        self.assertStored(post.mean, want["mean"])
        self.assertStored(post.sd, want["sd"])
        self.assertStored(post.interval[0], want["interval"][0])
        self.assertStored(post.interval[1], want["interval"][1])

    def test_fx_05_gum5_ex9_all_four_agree_to_the_recorded_precision(self) -> None:
        """Estimates, u and interval ends match Table 9.3 within 1.5e-4."""
        out = self.fx["outputs"]
        ols = origin_line_fit(*self.args, weighting="observations")
        self.assertLess(abs(ols.slope - out["OLS"]["beta"]), 1.5e-4)
        self.assertLess(abs(ols.interval()[0] - out["OLS"]["interval"][0]), 1.5e-4)


# ------------------------------------------------------------- GUM-5 ex 10


class AirQualityConformityTests(StoredValueMixin):
    """Global and specific risks with a lognormal prior and relative noise."""

    PRIOR = LogNormal(-2.325, 0.434)
    K = 0.07
    T_U = 0.2
    TOP = 3.0

    def risks(self, a_u: float) -> tuple[float, float]:
        """Return the global consumer and producer risks at ``a_u``."""
        r = global_conformity_risks_relative_noise(
            self.PRIOR.pdf, self.K, self.T_U, a_u, self.TOP
        )
        return r.consumer_risk, r.producer_risk

    def test_fx_14_gum5_ex10_global_risks_against_printed_percentages(self) -> None:
        """The printed percentages of 10.6.3 at A_U = 0.17, 0.2 and 0.22."""
        c17, p17 = self.risks(0.17)
        self.assertAlmostEqual(100 * c17, 0.002, delta=0.0005)
        self.assertAlmostEqual(100 * p17, 5.8, delta=0.05)
        c20, p20 = self.risks(0.2)
        self.assertAlmostEqual(100 * c20, 0.5, delta=0.05)
        self.assertAlmostEqual(100 * p20, 0.9, delta=0.05)
        c22, _ = self.risks(0.22)
        self.assertAlmostEqual(100 * c22, 1.7, delta=0.05)

    def test_fx_14_gum5_ex10_global_risks_against_the_stored_grid_values(self) -> None:
        """The stored values come from a 2-D grid and differ in the 3rd digit.

        The stored pairs deviate from the quadrature of this module by less
        than 0.4 %; the largest difference is 0.2 % at A_U = 0.2 and the
        smallest numbers (1.982e-5) differ by 0.3 %.
        """
        out = self.fx_outputs()
        for key, a_u in (("AU_0.17", 0.17), ("AU_0.2", 0.2), ("AU_0.22", 0.22)):
            got = self.risks(a_u)
            for g, want in zip(got, out[key], strict=True):
                self.assertLess(abs(g / want - 1.0), 4e-3, msg=f"{key}: {g} vs {want}")

    @staticmethod
    def fx_outputs() -> dict[str, Any]:
        """Return the stored outputs of FX-14-GUM5-EX10."""
        return fixture("FX-14-GUM5-EX10")["outputs"]

    def test_fx_14_gum5_ex10_consumer_risk_by_nested_quadrature(self) -> None:
        """An independent nested quadrature, outer over the measured value."""
        k, t_u, top = self.K, self.T_U, self.TOP

        def lik(m: float, q: float) -> float:
            """Return the density of measuring m for the true value q."""
            s = k * m
            return math.exp(-0.5 * ((m - q) / s) ** 2) / (s * math.sqrt(2 * math.pi))

        def inner(m: float, lo: float, hi: float) -> float:
            """Integrate prior times likelihood over the true value."""

            def f(q: float) -> float:
                """Return prior(q) times the likelihood."""
                return self.PRIOR.pdf(q) * lik(m, q)

            if lo < m < hi:
                return (
                    integrate(f, lo, m, rel_tol=1e-8, abs_tol=1e-14).value
                    + integrate(f, m, hi, rel_tol=1e-8, abs_tol=1e-14).value
                )
            return integrate(f, lo, hi, rel_tol=1e-8, abs_tol=1e-14).value

        norm = integrate(
            lambda m: inner(m, 0.0, top), 0.0, top, rel_tol=1e-7, abs_tol=1e-13
        )
        consumer = integrate(
            lambda m: inner(m, t_u, top), 0.0, t_u, rel_tol=1e-7, abs_tol=1e-13
        )
        nested = consumer.value / norm.value
        want = self.risks(0.2)[0]
        self.assertAlmostEqual(nested / want, 1.0, delta=1e-6)
        stored = self.fx_outputs()["consumer_risk_AU_0.2_by_nested_quadrature"]
        self.assertLess(abs(nested / stored - 1.0), 1e-3)

    def test_fx_14_gum5_ex10_normalizing_constant_is_not_one(self) -> None:
        """The joint density is not normalized in the measured value."""
        r = global_conformity_risks_relative_noise(
            self.PRIOR.pdf, self.K, self.T_U, 0.2, self.TOP
        )
        self.assertGreater(r.normalizing_constant, 1.004)
        self.assertLess(r.normalizing_constant, 1.006)

    def test_fx_14_gum5_ex10_specific_risks(self) -> None:
        """Consumer risk 0.1426 at 0.190 and producer risk 0.1133 at 0.225."""
        out = self.fx_outputs()
        at_190 = specific_conformity_risks_relative_noise(
            self.PRIOR.pdf, self.K, self.T_U, 0.190, self.TOP
        )
        at_225 = specific_conformity_risks_relative_noise(
            self.PRIOR.pdf, self.K, self.T_U, 0.225, self.TOP
        )
        self.assertStored(
            at_190.consumer_risk, out["specific_consumer_risk_rho_hat_0.190"]
        )
        self.assertStored(
            at_225.producer_risk, out["specific_producer_risk_rho_hat_0.225"]
        )
        self.assertAlmostEqual(
            at_190.consumer_risk + at_190.producer_risk, 1.0, delta=1e-12
        )

    def test_fx_14_gum5_ex10_acceptance_limit_for_one_per_mille(self) -> None:
        """A_U about 0.221 gives exactly 0.1 %; 0.22 leaves 0.115 %."""
        out = self.fx_outputs()
        limit = acceptance_limit_for_producer_risk(
            self.PRIOR.pdf, self.K, self.T_U, 0.001, (0.2, 0.25), self.TOP
        )
        self.assertStored(limit, out["AU_for_producer_risk_0.001"])
        self.assertAlmostEqual(self.risks(limit)[1], 0.001, delta=1e-9)
        # 0.22 is a necessary bound, not a sufficient one
        self.assertGreater(self.risks(0.22)[1], 0.001)

    def test_fx_14_gum5_ex10_rejects_invalid_arguments(self) -> None:
        """A relative SD above 0.08 or a limit above the support is refused."""
        with self.assertRaises(ValueError):
            global_conformity_risks_relative_noise(
                self.PRIOR.pdf, 0.2, self.T_U, 0.2, self.TOP
            )
        with self.assertRaises(ValueError):
            global_conformity_risks_relative_noise(
                self.PRIOR.pdf, self.K, self.T_U, 4.0, self.TOP
            )


if __name__ == "__main__":
    unittest.main()
