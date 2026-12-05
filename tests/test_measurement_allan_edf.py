"""Tests for the NIST SP 1065 degrees of freedom of stability variances.

Every expected number is recomputed here from the printed tables of the
handbook or comes from the fixture FX-10-SP1065-SUITES
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name. The handbook prints no worked degrees-of-freedom value, so the
tests check the formulae against their printed coefficients at relative 1e-12
and the intervals against the known variance of the 1000-point suite.

References:
    [REF-RILEY-2008], [EQ-MEAS-SIG-026], [EQ-MEAS-SIG-027].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement import (
    Sp1065Edf,
    allan_confidence_interval,
    allan_edf,
    deviation_edf,
    deviation_interval,
    modified_total_variance_edf,
    sp1065_edf,
    total_variance_edf,
)

# FX-10-SP1065-SUITES: 1000-point set, overlapping and total deviation at m = 10.
OADEV_1000_M10 = 0.091599534
TOTDEV_1000_M10 = 0.091347433
# The set is uniform on (0, 1) frequency values: white FM with variance 1/12,
# so the Allan deviation at m = 10 is sqrt(1 / 12 / 10).
SIGMA_1000_M10 = math.sqrt(1.0 / 12.0 / 10.0)

REL = 1e-12


def close(test: unittest.TestCase, actual: float, expected: float) -> None:
    """Assert equality at relative 1e-12."""
    test.assertAlmostEqual(actual / expected, 1.0, delta=REL)


class TotalVarianceTests(unittest.TestCase):
    """Total variance: Table 7 (p. 41), text of p. 24, PM rule of p. 24."""

    def test_fx_10_sp1065_table7_coefficients(self) -> None:
        """FX-10-SP1065-SUITES context: ``b T/tau - c`` with Table 7."""
        for alpha, b, c in ((0, 1.50, 0.0), (-1, 1.17, 0.22), (-2, 0.93, 0.36)):
            for ratio in (5.0, 100.0, 1000.0):
                close(
                    self,
                    total_variance_edf(alpha, record_over_tau=ratio),
                    b * ratio - c,
                )

    def test_fx_10_sp1065_text_coefficients(self) -> None:
        """The three-decimal coefficients of Section 5.2.11 are a named option."""
        for alpha, b, c in ((0, 1.500, 0.0), (-1, 1.168, 0.222), (-2, 0.927, 0.358)):
            close(
                self,
                total_variance_edf(alpha, coefficients="text", record_over_tau=40.0),
                b * 40.0 - c,
            )
        # The two printings differ by less than one percent at T/tau = 40.
        for alpha in (0, -1, -2):
            a = total_variance_edf(alpha, record_over_tau=40.0)
            t = total_variance_edf(alpha, coefficients="text", record_over_tau=40.0)
            self.assertLess(abs(a / t - 1.0), 0.01)

    def test_fx_10_sp1065_pm_is_allan_plus_two(self) -> None:
        """White and flicker PM: Table 5 value plus 2 (p. 24)."""
        for alpha in (2, 1):
            got = total_variance_edf(alpha, n_phase=101, m=4)
            close(self, got, allan_edf(101, 4, alpha) + 2.0)
        # Direct white PM formula of Table 5 recomputed here.
        n, m = 101, 4
        expected = (n + 1) * (n - 2 * m) / (2.0 * (n - m)) + 2.0
        close(self, total_variance_edf(2, n_phase=n, m=m), expected)

    def test_fx_10_sp1065_missing_or_bad_arguments(self) -> None:
        """Missing ratio, PM data, unknown alpha or source raise."""
        with self.assertRaises(ValueError):
            total_variance_edf(0)
        with self.assertRaises(ValueError):
            total_variance_edf(2, record_over_tau=10.0)
        with self.assertRaises(ValueError):
            total_variance_edf(-3, record_over_tau=10.0)
        with self.assertRaises(ValueError):
            total_variance_edf(True, record_over_tau=10.0)
        with self.assertRaises(ValueError):
            total_variance_edf(0, coefficients="other", record_over_tau=10.0)
        with self.assertRaises(ValueError):
            total_variance_edf(0, record_over_tau=0.0)
        with self.assertRaises(ValueError):
            total_variance_edf(0, record_over_tau=math.nan)
        with self.assertRaises(ValueError):
            total_variance_edf(-2, record_over_tau=0.3)  # 0.93 * 0.3 - 0.36 < 0


class ModifiedTotalTests(unittest.TestCase):
    """Modified total variance, Table 8 (p. 41)."""

    TABLE = {
        2: (1.90, 2.10),
        1: (1.20, 1.40),
        0: (1.10, 1.20),
        -1: (0.85, 0.50),
        -2: (0.75, 0.31),
    }

    def test_fx_10_sp1065_table8_coefficients(self) -> None:
        """FX-10-SP1065-SUITES context: ``b T/tau - c`` with Table 8."""
        for alpha, (b, c) in self.TABLE.items():
            close(self, modified_total_variance_edf(alpha, 50.0), b * 50.0 - c)

    def test_fx_10_sp1065_table8_short_record_refused(self) -> None:
        """White PM needs ``T/tau > 2.10 / 1.90``."""
        with self.assertRaises(ValueError):
            modified_total_variance_edf(2, 1.0)
        with self.assertRaises(ValueError):
            modified_total_variance_edf(5, 50.0)


class DispatcherTests(unittest.TestCase):
    """The named option and its use with the interval functions."""

    def test_fx_10_sp1065_dispatch_records_rule(self) -> None:
        """The result names the printed rule and the noise type."""
        a = sp1065_edf("oavar", 0, n_phase=1001, m=10)
        self.assertIsInstance(a, Sp1065Edf)
        self.assertEqual((a.estimator, a.noise), ("oavar", "W FM"))
        self.assertIn("Table 5", a.formula)
        t = sp1065_edf("totvar", -1, record_over_tau=100.0)
        self.assertIn("Table 7", t.formula)
        tp = sp1065_edf("totvar", 1, n_phase=101, m=4)
        self.assertIn("plus 2", tp.formula)
        mt = sp1065_edf("mtot", 0, record_over_tau=100.0)
        close(self, mt.edf, 1.10 * 100.0 - 1.20)
        self.assertIn("Table 8", mt.formula)

    def test_fx_10_sp1065_unsupported_estimators_refused(self) -> None:
        """Estimators whose rule the text does not fully give raise."""
        for name in ("avar", "mvar", "tvar", "hvar", "theo1", "ohvar"):
            with self.assertRaises(ValueError):
                sp1065_edf(name, 0, n_phase=100, m=2, record_over_tau=50.0)
        with self.assertRaises(ValueError):
            sp1065_edf("oavar", 0)
        with self.assertRaises(ValueError):
            sp1065_edf("mtot", 0)
        with self.assertRaises(ValueError):
            sp1065_edf("totvar", 4, record_over_tau=10.0)

    def test_fx_10_sp1065_suites_1000_intervals_cover_true_sigma(self) -> None:
        """FX-10-SP1065-SUITES: m = 10 deviations of the white-FM 1000-point set.

        Overlapping Allan with Table 5 (N = 1001) and total deviation with
        Table 7 (T/tau = 1000 / 10) both cover the known deviation
        ``sqrt(1/120)`` at 95 %.
        """
        oa = sp1065_edf("oavar", 0, n_phase=1001, m=10)
        lo, hi = allan_confidence_interval(OADEV_1000_M10, oa.edf, 0.95)
        self.assertLess(lo, SIGMA_1000_M10)
        self.assertGreater(hi, SIGMA_1000_M10)
        tot = sp1065_edf("totvar", 0, record_over_tau=100.0)
        close(self, tot.edf, 150.0)
        lo_t, hi_t = allan_confidence_interval(TOTDEV_1000_M10, tot.edf, 0.95)
        self.assertLess(lo_t, SIGMA_1000_M10)
        self.assertGreater(hi_t, SIGMA_1000_M10)
        self.assertLess((hi_t - lo_t) / TOTDEV_1000_M10, 0.30)

    def test_fx_10_sp1065_choice_is_explicit(self) -> None:
        """SP 1065 and moment-matched degrees of freedom are different options.

        The interval function reports whichever the caller passed and labels
        it as supplied.
        """
        n_freq, m = 60, 4
        matched = deviation_edf(n_freq, m, "oavar")
        sp = sp1065_edf("oavar", 0, n_phase=n_freq + 1, m=m).edf
        self.assertNotEqual(matched, sp)
        self.assertLess(abs(matched / sp - 1.0), 0.05)
        y = [math.sin(0.7 * i) + 0.01 * i for i in range(n_freq)]
        a = deviation_interval(y, 1.0, m, "oavar")
        b = deviation_interval(y, 1.0, m, "oavar", edf=sp)
        self.assertEqual(a.edf_source, "moment-matched")
        self.assertEqual(b.edf_source, "supplied")
        close(self, b.edf, sp)
        self.assertNotEqual(a.lower, b.lower)


if __name__ == "__main__":
    unittest.main()
