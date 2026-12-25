"""Tests for the first measurement slice.

Units, scales, sources, calibration, conformity, run order and the report.

Every number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``); the fixture ID
is part of the test name. Analytic values are compared with the formula
recomputed in the test at relative tolerance ``1e-12``; a value as stored in
the fixture file is compared within half a unit of its last stored digit,
and a value printed in a paper within half a unit of its last printed digit.
Monte Carlo checks compare a sampled quantity with its closed form within a
stated number of Monte Carlo standard errors; no Monte Carlo value is used as
an expected value.
"""

from __future__ import annotations

import json
import math
import unittest
from statistics import NormalDist

from uncertis.core import (
    QuantityValue,
    ScaleType,
    check_compatible,
    convert_covariance,
    convert_value,
    is_admissible,
    meaningfulness,
    quantity_difference,
    quantity_sum,
    unit,
)
from uncertis.engineering.risk import (
    ConformityDecision,
    conformance_probability,
    decide_conformity,
    effective_noise_variance,
    normal_value_of_information,
)
from uncertis.measurement import (
    deming_line,
    deming_slope,
    holdout_check,
    inverse_prediction,
    ols_line,
    read_indications_csv,
    records_to_csv,
    split_holdout,
    york_line,
)
from uncertis.measurement.design import (
    order_level_correlation,
    randomized_run_order,
    standard_run_order,
)
from uncertis.uq import MeasurementSource, SourceGraph, SourceObservation, SourceScope
from uncertis.workflow import calibration_report, round_to_uncertainty

RTOL = 1e-12


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


# ---------------------------------------------------------------- units


class UnitTests(StoredValueMixin):
    """Unit tests."""

    def test_fx_02_unit_cov_pa_to_kpa_scales_covariance(self) -> None:
        """FX-02-UNIT-COV: Pa to kPa scales the covariance."""
        cov = ((62500.0, 60000.0), (60000.0, 160000.0))
        out = convert_covariance(cov, ["Pa", "Pa"], ["kPa", "kPa"])
        expected = ((0.0625, 0.06), (0.06, 0.16))
        for i in range(2):
            for j in range(2):
                self.assertTrue(math.isclose(out[i][j], expected[i][j], rel_tol=RTOL))
        corr_before = cov[0][1] / math.sqrt(cov[0][0] * cov[1][1])
        corr_after = out[0][1] / math.sqrt(out[0][0] * out[1][1])
        self.assertStored(corr_after, "0.6")
        self.assertTrue(math.isclose(corr_before, corr_after, rel_tol=RTOL))

    def test_fx_02_unit_cov_degc_offset_moves_mean_not_variance(self) -> None:
        """FX-02-UNIT-COV: the degC offset moves the mean, not the variance."""
        self.assertStored(convert_value(20.0, "degC", "K"), "293.15")
        out = convert_covariance(((0.04,),), ["degC"], ["K"])
        self.assertTrue(math.isclose(out[0][0], 0.04, rel_tol=RTOL))

    def test_fx_02_unit_cov_kinds_are_not_interchangeable(self) -> None:
        """FX-02-UNIT-COV: kinds are not interchangeable."""
        with self.assertRaises(ValueError):
            check_compatible("degC", "K_diff")
        with self.assertRaises(ValueError):
            check_compatible("J", "N*m")
        with self.assertRaises(ValueError):
            check_compatible("m", "s")
        with self.assertRaises(KeyError):
            unit("furlong")

    def test_fx_02_unit_cov_temperature_arithmetic(self) -> None:
        """FX-02-UNIT-COV: temperature arithmetic."""
        t1 = QuantityValue(25.0, unit("degC"))
        t2 = QuantityValue(293.15, unit("K"))
        diff = quantity_difference(t1, t2)
        self.assertEqual(diff.unit.symbol, "degC_diff")
        self.assertTrue(math.isclose(diff.value, 5.0, rel_tol=1e-9))
        with self.assertRaises(ValueError):
            quantity_sum(t1, t2)
        shifted = quantity_sum(t1, QuantityValue(2.0, unit("K_diff")))
        self.assertTrue(math.isclose(shifted.value, 27.0, rel_tol=RTOL))


# ---------------------------------------------------------------- scales


class ScaleTests(StoredValueMixin):
    """Scale tests."""

    A = (1.0, 1.0, 5.0)
    B = (2.0, 2.0, 2.0)
    MAP = {1.0: 1.0, 2.0: 2.0, 5.0: 3.0}

    def test_fx_02_ordinal_flip_mean_order_reverses(self) -> None:
        """FX-02-ORDINAL-FLIP: mean order reverses."""
        mean_a, mean_b = sum(self.A) / 3, sum(self.B) / 3
        mapped_a = sum(self.MAP[v] for v in self.A) / 3
        mapped_b = sum(self.MAP[v] for v in self.B) / 3
        self.assertStored(mean_a, "2.333333333")
        self.assertStored(mean_b, "2.0")
        self.assertStored(mapped_a, "1.666666667")
        self.assertStored(mapped_b, "2.0")
        self.assertGreater(mean_a, mean_b)
        self.assertLess(mapped_a, mapped_b)
        values = sorted(self.MAP)
        self.assertTrue(is_admissible("ordinal", values, [self.MAP[v] for v in values]))
        self.assertFalse(
            is_admissible("interval", values, [self.MAP[v] for v in values])
        )

    def test_fx_02_ordinal_flip_meaningfulness_warns_for_mean_only(self) -> None:
        """FX-02-ORDINAL-FLIP: meaningfulness warns for mean only."""
        self.assertFalse(meaningfulness("mean", ScaleType.ORDINAL).meaningful)
        self.assertTrue(meaningfulness("median", ScaleType.ORDINAL).meaningful)
        with self.assertRaises(ValueError):
            meaningfulness("mean", "ordinal", strict=True)
        self.assertTrue(meaningfulness("mean", "interval").meaningful)
        self.assertFalse(meaningfulness("ratio", "interval").meaningful)


# ---------------------------------------------------------------- sources


def shared_reference_graph() -> SourceGraph:
    """Return the two-reading graph of FX-02-SHARED-REF (var_b = 4, var_e = 1).

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    return SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        [
            SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
            SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        ],
    )


class SourceGraphTests(StoredValueMixin):
    """Source graph tests."""

    def test_fx_02_shared_ref_covariance(self) -> None:
        """FX-02-SHARED-REF: covariance."""
        cov = shared_reference_graph().covariance()
        self.assertEqual(cov, ((5.0, 4.0), (4.0, 5.0)))

    def test_fx_02_shared_ref_difference_and_mean(self) -> None:
        """FX-02-SHARED-REF: difference and mean."""
        g = shared_reference_graph()
        self.assertStored(g.combination_variance([1.0, -1.0]), "2.0")
        self.assertStored(g.combination_variance([0.5, 0.5]), "4.5")
        independent = SourceGraph(
            [
                MeasurementSource("ref", 2.0, scope=SourceScope.OBSERVATION),
                MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION),
            ],
            g.observations,
        )
        self.assertStored(independent.combination_variance([0.5, 0.5]), "2.5")

    def test_fx_02_shared_ref_instance_counts(self) -> None:
        """FX-02-SHARED-REF: instance counts."""
        g = shared_reference_graph()
        self.assertEqual(len(g.latent_instances()), 3)
        two_refs = SourceGraph(
            g.sources,
            [
                SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
                SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R2"}),
            ],
        )
        self.assertEqual(two_refs.covariance(), ((5.0, 0.0), (0.0, 5.0)))
        with self.assertRaises(ValueError):
            SourceGraph(g.sources, [SourceObservation("y", {"ref": 1.0})])

    def test_fx_02_shared_ref_monte_carlo_within_mcse(self) -> None:
        """FX-02-SHARED-REF: Monte Carlo covariance within its MCSE."""
        n = 40000
        draws = shared_reference_graph().sample(n, seed=2026)
        m1 = math.fsum(d[0] for d in draws) / n
        m2 = math.fsum(d[1] for d in draws) / n
        c12 = math.fsum((d[0] - m1) * (d[1] - m2) for d in draws) / (n - 1)
        v1 = math.fsum((d[0] - m1) ** 2 for d in draws) / (n - 1)
        # Gaussian MCSE: Var(s12) = (s11 s22 + s12^2) / n, Var(s11) = 2 s11^2 / n.
        self.assertLess(abs(c12 - 4.0), 4.0 * math.sqrt((25.0 + 16.0) / n))
        self.assertLess(abs(v1 - 5.0), 4.0 * math.sqrt(2.0 * 25.0 / n))
        self.assertEqual(draws, shared_reference_graph().sample(n, seed=2026))

    def test_fx_02_shared_ref_subset_and_serialization(self) -> None:
        """FX-02-SHARED-REF: subset and serialization."""
        g = shared_reference_graph()
        sub = g.subset(["y2"])
        self.assertEqual(sub.covariance(), ((5.0,),))
        restored = SourceGraph.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(restored.covariance(), g.covariance())
        self.assertEqual(restored.content_hash(), g.content_hash())
        changed = SourceGraph(
            [MeasurementSource("ref", 2.5, scope=SourceScope.REFERENCE), g.sources[1]],
            g.observations,
        )
        self.assertNotEqual(changed.content_hash(), g.content_hash())


# ---------------------------------------------------------------- calibration

PEARSON_X = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
PEARSON_Y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
YORK_WX = [1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]
YORK_WY = [1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]


class CalibrationTests(StoredValueMixin):
    """Calibration tests."""

    def york(self):
        """Return the York fit of FX-05-YORK-PEARSON.

        References:
            [REF-YORK-EVENSEN-MARTINEZ-DELGADO-2004]. No mathematical
            equation is evaluated.

        """
        return york_line(
            PEARSON_X,
            PEARSON_Y,
            [1.0 / math.sqrt(w) for w in YORK_WX],
            [1.0 / math.sqrt(w) for w in YORK_WY],
        )

    def test_fx_05_york_pearson_stored_values(self) -> None:
        """FX-05-YORK-PEARSON: stored values."""
        fit = self.york()
        self.assertTrue(fit.converged)
        self.assertStored(fit.intercept, "5.4799102")
        self.assertStored(fit.slope, "-0.48053341")
        self.assertStored(fit.u_intercept, "0.294971")
        self.assertStored(fit.u_slope, "0.057985")
        self.assertStored(fit.objective, "11.866353")
        self.assertStored(fit.reduced_chi_square, "1.48329")
        self.assertEqual(fit.standard_error_convention, "york")

    def test_fx_05_york_pearson_scaled_convention_matches_cantrell_table_2(
        self,
    ) -> None:
        """FX-05-YORK-PEARSON: scaled convention matches Cantrell Table 2."""
        fit = self.york()
        u_slope_scaled = math.sqrt(fit.scaled_covariance[0][0])
        u_intercept_scaled = math.sqrt(fit.scaled_covariance[1][1])
        self.assertStored(u_slope_scaled, "0.0706203")
        self.assertStored(u_intercept_scaled, "0.359247")
        self.assertTrue(
            math.isclose(
                u_slope_scaled, fit.u_slope * math.sqrt(fit.objective / 8), rel_tol=RTOL
            )
        )
        # Printed values (Cantrell 2008, Table 2): 0.0706 and 0.359.
        self.assertStored(u_slope_scaled, "0.0706")
        self.assertStored(u_intercept_scaled, "0.359")

    def test_fx_05_york_pearson_ols_line(self) -> None:
        """FX-05-YORK-PEARSON: OLS line."""
        fit = ols_line(PEARSON_X, PEARSON_Y)
        self.assertStored(fit.slope, "-0.53957727")
        self.assertStored(fit.intercept, "5.7611852")
        n = len(PEARSON_X)
        mx, my = sum(PEARSON_X) / n, sum(PEARSON_Y) / n
        sxx = math.fsum((v - mx) ** 2 for v in PEARSON_X)
        sxy = math.fsum(
            (a - mx) * (b - my) for a, b in zip(PEARSON_X, PEARSON_Y, strict=True)
        )
        self.assertTrue(math.isclose(fit.slope, sxy / sxx, rel_tol=RTOL))
        rss = math.fsum(
            (b - fit.predict(a)) ** 2 for a, b in zip(PEARSON_X, PEARSON_Y, strict=True)
        )
        s2 = rss / (n - 2)
        self.assertTrue(math.isclose(fit.covariance[0][0], s2 / sxx, rel_tol=1e-10))
        self.assertTrue(
            math.isclose(fit.covariance[0][1], -mx * s2 / sxx, rel_tol=1e-10)
        )

    def test_fx_05_york_pearson_zero_x_uncertainty_approaches_weighted_ls(self) -> None:
        """FX-05-YORK-PEARSON: zero x uncertainty approaches weighted LS."""
        u_y = [1.0 / math.sqrt(w) for w in YORK_WY]
        fit = york_line(PEARSON_X, PEARSON_Y, [1e-9] * 10, u_y)
        w = YORK_WY
        sw = math.fsum(w)
        mx = math.fsum(a * b for a, b in zip(w, PEARSON_X, strict=True)) / sw
        my = math.fsum(a * b for a, b in zip(w, PEARSON_Y, strict=True)) / sw
        slope = math.fsum(
            wi * (x - mx) * (y - my)
            for wi, x, y in zip(w, PEARSON_X, PEARSON_Y, strict=True)
        ) / math.fsum(wi * (x - mx) ** 2 for wi, x in zip(w, PEARSON_X, strict=True))
        self.assertTrue(math.isclose(fit.slope, slope, rel_tol=1e-9))

    def test_fx_05_deming_lambda_one_and_limit(self) -> None:
        """FX-05-DEMING: lambda one and limit."""
        x = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
        y = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]
        fit = deming_line(x, y, 1.0)
        self.assertStored(fit.slope, "0.9730548324")
        self.assertStored(fit.intercept, "0.1594268835")
        self.assertIsNone(fit.covariance)
        ols = ols_line(x, y)
        self.assertStored(ols.slope, "0.967332451")
        self.assertStored(deming_line(x, y, math.inf).slope, "0.967332451")
        self.assertStored(deming_line(x, y, 1e12).slope, "0.967332451")
        # lambda = 1 is the first principal axis: swapping the axes inverts the slope.
        self.assertTrue(
            math.isclose(deming_line(y, x, 1.0).slope, 1.0 / fit.slope, rel_tol=RTOL)
        )
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        sxx = math.fsum((v - mx) ** 2 for v in x)
        syy = math.fsum((v - my) ** 2 for v in y)
        sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        closed = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4 * sxy * sxy)) / (2 * sxy)
        self.assertTrue(
            math.isclose(deming_slope(sxx, syy, sxy, 1.0), closed, rel_tol=RTOL)
        )

    def test_deming_slope_of_extreme_ratios(self) -> None:
        """A large ratio tends to the least squares line; its square overflowed to 0."""
        for sign in (1.0, -1.0):
            for ratio in (1e30, 1e200, 1e300, 1.7e308, math.inf):
                with self.subTest(sign=sign, ratio=ratio):
                    slope = deming_slope(2.0, 8.1, sign * 4.0, ratio)
                    self.assertTrue(math.isclose(slope, sign * 2.0, rel_tol=RTOL))
            for ratio in (1e-30, 1e-300):
                with self.subTest(sign=sign, ratio=ratio):
                    slope = deming_slope(2.0, 8.1, sign * 4.0, ratio)
                    self.assertTrue(math.isclose(slope, sign * 8.1 / 4.0, rel_tol=RTOL))
        # Both forms agree where they meet, and with the axes swapped.
        below, above = (deming_slope(2.0, 8.1, 3.0, r) for r in (1.0, 1.0 + 2**-52))
        self.assertTrue(math.isclose(below, above, rel_tol=RTOL))
        swapped = deming_slope(8.1, 2.0, 3.0, 0.25)
        self.assertTrue(
            math.isclose(deming_slope(2.0, 8.1, 3.0, 4.0), 1.0 / swapped, rel_tol=RTOL)
        )

    def test_fx_05_inverse_first_order(self) -> None:
        """FX-05-INVERSE: first order."""
        cov = ((0.01, -0.004), (-0.004, 0.0064))
        res = inverse_prediction(2.0, 1.0, cov, 7.0, 0.05)
        self.assertStored(res.x, "3.0")
        g = (0.5, -0.5, -1.5)
        self.assertEqual(res.gradient, g)
        # u^2 = g_z^2 u_z^2 + g_b^2 V_bb + g_a^2 V_aa + 2 g_a g_b V_ab.
        u2 = (
            0.25 * 0.0025 + 0.25 * 0.0064 + 2.25 * 0.01 + 2 * (-1.5) * (-0.5) * (-0.004)
        )
        self.assertTrue(math.isclose(res.u_first_order, math.sqrt(u2), rel_tol=RTOL))
        self.assertStored(res.u_first_order, "0.1368393218")

    def test_fx_05_inverse_monte_carlo_reports_the_first_order_gap(self) -> None:
        """FX-05-INVERSE: monte carlo reports the first order gap."""
        cov = ((0.01, -0.004), (-0.004, 0.0064))
        res = inverse_prediction(
            2.0, 1.0, cov, 7.0, 0.05, monte_carlo_draws=400000, seed=7
        )
        # The full-size fixture states first order is low by about 1 %:
        # the gap is positive and larger than four Monte Carlo standard errors.
        self.assertGreater(
            res.relative_gap, 4.0 * res.monte_carlo_standard_error / res.u_first_order
        )
        self.assertLess(res.relative_gap, 0.03)
        with self.assertRaises(ValueError):
            inverse_prediction(2.0, 1.0, cov, 7.0, 0.05, monte_carlo_draws=5000)


# ---------------------------------------------------------------- conformity


class ConformityTests(StoredValueMixin):
    """Conformity tests."""

    def test_fx_14_specific_risk_lower_limit(self) -> None:
        """FX-14-SPECIFIC-RISK: lower limit."""
        p_c = conformance_probability(505.0, 5.0, lower=500.0)
        self.assertStored(1.0 - p_c, "0.1586552539")
        self.assertTrue(math.isclose(1.0 - p_c, NormalDist().cdf(-1.0), rel_tol=1e-12))

    def test_fx_14_specific_risk_decision_needs_explicit_thresholds(self) -> None:
        """FX-14-SPECIFIC-RISK: decision needs explicit thresholds."""
        r = decide_conformity(
            505.0, 5.0, lower=500.0, accept_threshold=0.95, reject_threshold=0.05
        )
        self.assertEqual(r.decision, ConformityDecision.INCONCLUSIVE)
        self.assertIsNone(r.specific_risk)
        r = decide_conformity(
            505.0, 5.0, lower=500.0, accept_threshold=0.8, reject_threshold=0.05
        )
        self.assertEqual(r.decision, ConformityDecision.ACCEPT)
        self.assertStored(r.specific_risk, "0.1586552539")
        with self.assertRaises(TypeError):
            decide_conformity(505.0, 5.0, lower=500.0)  # type: ignore[call-arg]

    def test_fx_14_evpi_evsi(self) -> None:
        """FX-14-EVPI-EVSI."""
        v = normal_value_of_information(0.3, 1.0, 0.5)
        self.assertStored(v.evpi, "0.2667612421")
        self.assertStored(v.evsi, "0.1974780654")
        self.assertStored(v.preposterior_sd, "0.8164965809")
        s = math.sqrt(1.0 / 1.5)
        expected = 0.3 * NormalDist().cdf(0.3 / s) + s * NormalDist().pdf(0.3 / s) - 0.3
        self.assertTrue(math.isclose(v.evsi, expected, rel_tol=RTOL))
        self.assertLessEqual(v.evsi, v.evpi)

    def test_fx_14_cal_vs_repeats(self) -> None:
        """FX-14-CAL-VS-REPEATS."""
        r_a = effective_noise_variance(10, 1.0, 0.5)
        r_b = effective_noise_variance(
            2, 1.0, 0.5, calibrations=1, calibration_variance=0.05
        )
        self.assertStored(r_a, "0.6")
        self.assertStored(r_b, "0.5454545455")
        self.assertTrue(math.isclose(r_b, 0.5 + 1.0 / 22.0, rel_tol=RTOL))
        a = normal_value_of_information(0.3, 1.0, r_a, cost=10 * 0.002)
        b = normal_value_of_information(0.3, 1.0, r_b, cost=2 * 0.002 + 0.01)
        self.assertStored(a.evsi, "0.1878311337")
        self.assertStored(b.evsi, "0.1929716729")
        self.assertStored(a.net_value, "0.1678311337")
        self.assertStored(b.net_value, "0.1789716729")
        # No number of repeats goes below the shared-offset floor.
        self.assertGreater(effective_noise_variance(10**9, 1.0, 0.5), 0.5)


# ---------------------------------------------------------------- run order and slice


CSV_TEXT = """record_id,run_id,reference,indication,unit,source_ids,timestamp,status
r1,L0-R1,0.0,0.11,mV,ref;rep,2026-12-01T09:00,ok
r2,L1-R1,1.0,2.08,mV,ref;rep,2026-12-01T09:05,ok
r3,L2-R1,2.0,4.12,mV,ref;rep,2026-12-01T09:10,ok
r4,L3-R1,3.0,6.30,mV,ref;rep,2026-12-01T09:15,ok
r5,L0-R2,0.0,0.07,mV,ref;rep,2026-12-01T09:20,ok
r6,L1-R2,1.0,,mV,ref;rep,2026-12-01T09:25,ok
r7,L2-R2,2.0,3.95,mV,ref;rep,2026-12-01T09:30,saturated
r8,L3-R2,3.0,6.26,mV,ref;rep,2026-12-01T09:35,ok
"""


class RunOrderAndSliceTests(StoredValueMixin):
    """Run order and slice tests."""

    def test_confounded_run_order_is_detected(self) -> None:
        """Confounded run order is detected."""
        std = standard_run_order([0.0, 1.0, 2.0, 3.0], 3)
        rnd = randomized_run_order([0.0, 1.0, 2.0, 3.0], 3, seed=11)
        self.assertGreater(order_level_correlation(std), 0.9)
        self.assertLess(abs(order_level_correlation(rnd)), order_level_correlation(std))
        self.assertEqual(
            rnd.to_rows(), randomized_run_order([0.0, 1.0, 2.0, 3.0], 3, 11).to_rows()
        )
        self.assertEqual(
            sorted(r.run_id for r in rnd.runs), sorted(r.run_id for r in std.runs)
        )
        with self.assertRaises(TypeError):
            randomized_run_order([0.0, 1.0], 2, None)  # type: ignore[arg-type]
        # A linear drift adds to every level in standard order; its estimated
        # level effect equals the drift slope times the level spacing in runs.
        drift = [0.1 * r.position for r in std.runs]
        fit = ols_line([r.level for r in std.runs], drift)
        self.assertTrue(math.isclose(fit.slope, 0.1 * 3, rel_tol=1e-9))

    def test_csv_import_keeps_missing_and_flagged_records(self) -> None:
        """CSV import keeps missing and flagged records."""
        table = read_indications_csv(CSV_TEXT)
        self.assertEqual(len(table.records), 8)
        self.assertEqual([r.record_id for r in table.excluded()], ["r6", "r7"])
        self.assertIsNone(table.records[5].indication)
        self.assertEqual(table.records[0].source_ids, ("ref", "rep"))
        again = read_indications_csv(records_to_csv(table.records))
        self.assertEqual(again.content_hash(), table.content_hash())
        with self.assertRaises(ValueError):
            read_indications_csv(CSV_TEXT.replace(",mV,", ",furlong,", 1))
        with self.assertRaises(ValueError):
            read_indications_csv(CSV_TEXT.replace("r2,", "r1,", 1))
        with self.assertRaises(ValueError):
            read_indications_csv("record_id,run_id,reference\nr1,a,0\n")

    def test_end_to_end_slice_reports_a_failed_holdout(self) -> None:
        """End to end slice reports a failed holdout."""
        table = read_indications_csv(CSV_TEXT)
        split = split_holdout(table, 3.0)
        cal = split.calibration
        fit = ols_line([r.reference for r in cal], [r.indication for r in cal])
        check = holdout_check(
            fit,
            [r.indication for r in split.holdout],
            3.0,
            u_indication=0.02,
            limit=2.0,
        )
        # Recompute the normalized error by hand.
        mean = sum(r.indication for r in split.holdout) / len(split.holdout)
        x_hat = (mean - fit.intercept) / fit.slope
        self.assertTrue(math.isclose(check.prediction.x, x_hat, rel_tol=RTOL))
        self.assertTrue(
            math.isclose(
                check.normalized_error,
                (x_hat - 3.0) / check.prediction.u_first_order,
                rel_tol=RTOL,
            )
        )
        self.assertFalse(check.passed)
        plan = randomized_run_order([0.0, 1.0, 2.0, 3.0], 2, seed=5)
        decision = decide_conformity(
            check.prediction.x,
            check.prediction.u_first_order,
            upper=3.05,
            accept_threshold=0.95,
            reject_threshold=0.05,
        )
        voi = {
            "10 repeats": normal_value_of_information(0.3, 1.0, 0.6, cost=0.02),
            "2 repeats + calibration": normal_value_of_information(
                0.3, 1.0, 0.5 + 1.0 / 22.0, cost=0.014
            ),
        }
        report = calibration_report(
            "Pressure transducer, slice 0",
            unit="mV",
            reference_unit="kPa",
            table=table,
            fit=fit,
            plan=plan,
            holdout=check,
            conformity=decision,
            value_of_information=voi,
            source_graph=shared_reference_graph(),
        )
        self.assertTrue(any("held-out level 3" in f for f in report.failures))
        data = json.loads(report.to_json())
        self.assertFalse(data["holdout"]["passed"])
        self.assertEqual(data["records"]["n_complete"], 6)
        self.assertEqual(len(data["records"]["excluded"]), 2)
        self.assertEqual(data["records"]["content_sha256"], table.content_hash())
        self.assertEqual(data["plan"]["seed"], 5)
        md = report.to_markdown()
        self.assertIn("**Failed checks**", md)
        self.assertIn("FAILED", md)
        self.assertLess(md.index("2 repeats + calibration"), md.index("10 repeats"))

    def test_round_to_uncertainty_follows_two_significant_digits(self) -> None:
        """Round to uncertainty follows two significant digits."""
        self.assertEqual(round_to_uncertainty(5.4799102, 0.294971), ("5.48", "0.29"))
        self.assertEqual(
            round_to_uncertainty(-0.48053341, 0.057985), ("-0.481", "0.058")
        )
        self.assertEqual(round_to_uncertainty(12345.6, 234.0), ("12350", "230"))


if __name__ == "__main__":
    unittest.main()
