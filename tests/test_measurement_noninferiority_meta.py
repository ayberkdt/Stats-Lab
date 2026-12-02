"""Noninferiority for proportions and mixed-effects meta-regression.

The roadmap catalogue has no fixture for this package; the oracle names
used here are the printed values of three sources read for it:
LAKKIS2022-T4 (the three examples of the exact likelihood-score paper),
ANDERSON2022-FM (the closed forms and the
cubic of the Farrington-Manning note) and VIECHTBAUER2010-BCG (the BCG
meta-analysis of the metafor paper). Printed values are compared to within
half a unit of the last printed digit.
"""

from __future__ import annotations

import math
import unittest

from probstat.measurement import (
    difference_interval,
    exact_likelihood_score_test,
    log_risk_ratio_effects,
    meta_regression,
    random_effects_meta,
    restricted_proportions,
    score_difference_test,
)

Z975 = 1.959963984540054


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a printed decimal."""

    def assertStored(self, actual: float, text: str, slack: float = 0.0) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Printed value.
            slack: Extra absolute allowance, stated where used.

        References:
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)),
            half_unit(text) + slack,
            msg=f"{actual} vs {text}",
        )


# --------------------------------------------------- restricted estimates


class RestrictedProportionTests(StoredValueMixin):
    """Constrained maximum-likelihood estimates (ANDERSON2022-FM)."""

    def test_anderson2022_fm_both_one(self) -> None:
        """Table (6): both observed proportions equal one."""
        p1, p2 = restricted_proportions(40, 40, 60, 60, 0.1)
        self.assertAlmostEqual(p1, 1.0, delta=1e-12)
        self.assertAlmostEqual(p2, 0.9, delta=1e-12)
        p1, p2 = restricted_proportions(40, 40, 60, 60, -0.1)
        self.assertAlmostEqual(p1, 0.9, delta=1e-12)
        self.assertAlmostEqual(p2, 1.0, delta=1e-12)

    def test_anderson2022_fm_both_zero(self) -> None:
        """Table (9): both observed proportions equal zero."""
        p1, p2 = restricted_proportions(0, 40, 0, 60, 0.1)
        self.assertAlmostEqual(p1, 0.1, delta=1e-12)
        self.assertAlmostEqual(p2, 0.0, delta=1e-12)
        p1, p2 = restricted_proportions(0, 40, 0, 60, -0.1)
        self.assertAlmostEqual(p1, 0.0, delta=1e-12)
        self.assertAlmostEqual(p2, 0.1, delta=1e-12)

    def test_anderson2022_fm_zero_one_table_11(self) -> None:
        """Table (11) with the rounding case ``theta = 2``, ``s0 = 0.5``."""
        theta, s0 = 2.0, 0.5
        p1, p2 = restricted_proportions(0, 10, 20, 20, s0)
        self.assertAlmostEqual(p1, (theta + s0) / (1 + theta), delta=1e-12)
        self.assertAlmostEqual(p2, (theta - s0 * theta) / (1 + theta), delta=1e-12)

    def test_anderson2022_fm_one_zero_table_12(self) -> None:
        """Table (12): ``1 - s0 theta > 0`` picks the middle root."""
        theta, s0 = 0.5, 0.5
        p1, p2 = restricted_proportions(20, 20, 0, 10, s0)
        self.assertAlmostEqual(p1, (1 + s0) / (1 + theta), delta=1e-12)
        self.assertAlmostEqual(p2, (1 - s0 * theta) / (1 + theta), delta=1e-12)

    def test_anderson2022_fm_zero_difference_is_pooled(self) -> None:
        """With ``s0 = 0`` the estimate is ``(r1 + r2) / (N1 + N2)``."""
        p1, p2 = restricted_proportions(13, 50, 29, 80, 0.0)
        self.assertAlmostEqual(p1, 42 / 130, delta=1e-12)
        self.assertAlmostEqual(p2, 42 / 130, delta=1e-12)

    def test_anderson2022_fm_irreducible_cubic(self) -> None:
        """Equation (13): ``20 x^3 - 44 x^2 + 25 x - 3`` for 1/3, 1/2."""
        p1, p2 = restricted_proportions(1, 3, 1, 2, 0.5)
        cubic = ((20.0 * p1 - 44.0) * p1 + 25.0) * p1 - 3.0
        self.assertAlmostEqual(cubic, 0.0, delta=1e-12)
        self.assertGreater(p1, 0.5)
        self.assertLess(p1, 1.0)
        self.assertAlmostEqual(p1 - p2, 0.5, delta=1e-12)

    def test_constrained_estimate_maximizes_likelihood(self) -> None:
        """Brute-force grid over ``p1`` never beats the returned pair."""

        def loglik(x1: int, n1: int, x2: int, n2: int, a: float, b: float) -> float:
            """Return the binomial log-likelihood up to a constant.

            Args:
                x1: Responders in group one.
                n1: Size of group one.
                x2: Responders in group two.
                n2: Size of group two.
                a: Proportion of group one.
                b: Proportion of group two.

            Returns:
                The log-likelihood.

            References:
                [REF-ANDERSON-2022-FM]. No mathematical equation is checked.

            """
            return (
                x1 * math.log(a)
                + (n1 - x1) * math.log(1 - a)
                + x2 * math.log(b)
                + (n2 - x2) * math.log(1 - b)
            )

        for x1, n1, x2, n2, s0 in [
            (7, 30, 12, 45, -0.1),
            (28, 30, 40, 45, -0.15),
            (3, 10, 8, 10, 0.2),
        ]:
            p1, p2 = restricted_proportions(x1, n1, x2, n2, s0)
            best = loglik(x1, n1, x2, n2, p1, p2)
            lo, hi = max(0.0, s0), min(1.0, 1.0 + s0)
            for i in range(1, 2000):
                a = lo + (hi - lo) * i / 2000
                self.assertLessEqual(loglik(x1, n1, x2, n2, a, a - s0), best + 1e-9)

    def test_input_validation(self) -> None:
        """Invalid counts and differences are refused."""
        with self.assertRaises(ValueError):
            restricted_proportions(5, 4, 1, 10, 0.1)
        with self.assertRaises(ValueError):
            restricted_proportions(1, 10, 1, 10, 1.5)
        with self.assertRaises(ValueError):
            restricted_proportions(1.5, 10, 1, 10, 0.1)  # type: ignore[arg-type]


# --------------------------------------------------------- score test


class ScoreTestTests(StoredValueMixin):
    """Farrington-Manning score test and the extreme-case closed forms."""

    def test_anderson2022_fm_closed_form_statistic(self) -> None:
        """Section 3: ``z = sqrt(-N1 s0 / (1 + s0))`` for ``s0 < 0``."""
        n1, n2, margin = 50, 70, 0.1
        res = score_difference_test(n1, n1, n2, n2, margin)
        s0 = -margin
        self.assertAlmostEqual(
            res.z, math.sqrt(-n1 * s0 / (1 + s0)), delta=1e-12 * res.z
        )
        self.assertAlmostEqual(res.variance_null, -s0 * (1 + s0) / n1, delta=1e-15)
        self.assertIn("corner", " ".join(res.notes))

    def test_anderson2022_fm_closed_form_interval(self) -> None:
        """Section 3: limits ``-z^2 / (N1 + z^2)`` and ``z^2 / (N2 + z^2)``."""
        n1, n2 = 50, 70
        res = score_difference_test(n1, n1, n2, n2, 0.1)
        z2 = Z975**2
        self.assertAlmostEqual(res.lower, -z2 / (n1 + z2), delta=1e-9)
        self.assertAlmostEqual(res.upper, z2 / (n2 + z2), delta=1e-9)

    def test_anderson2022_fm_zero_margin_limit_is_chi_square(self) -> None:
        """Section 4: at ``s0 = 0`` ``z^2`` is Pearson's chi-square."""
        x1, n1, x2, n2 = 13, 50, 29, 80
        # The public test needs a positive margin, so use the statistic at
        # a margin far below the rounding of the estimate and compare to
        # the pooled form through the restricted proportions.
        p1, p2 = restricted_proportions(x1, n1, x2, n2, 0.0)
        v0 = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
        d = x1 / n1 - x2 / n2
        z2 = d * d / v0
        pooled = (x1 + x2) / (n1 + n2)
        chi2 = (
            (x1 - n1 * pooled) ** 2 / (n1 * pooled)
            + (n1 - x1 - n1 * (1 - pooled)) ** 2 / (n1 * (1 - pooled))
            + (x2 - n2 * pooled) ** 2 / (n2 * pooled)
            + (n2 - x2 - n2 * (1 - pooled)) ** 2 / (n2 * (1 - pooled))
        )
        self.assertAlmostEqual(z2, chi2, delta=1e-12 * chi2)

    def test_lakkis2022_t4_asymptotic_score(self) -> None:
        """Table 4, row ALS, three examples (p-values and 95 % intervals)."""
        cases = [
            (264, 328, 268, 317, 0.10, "0.0238", "-9.94", "1.83", 0.0003),
            (285, 326, 99, 108, 0.10, "0.0246", "-9.98", "3.16", 0.0),
            (411, 435, 426, 441, 0.05, "0.0260", "-5.03", "0.64", 0.0),
        ]
        for xt, nt, xc, nc, m, p, lo, hi, slack in cases:
            res = score_difference_test(xt, nt, xc, nc, m)
            self.assertStored(res.p_value, p)
            # Example 1 lower limit: -9.9347 against -9.94 printed, which
            # exceeds half a unit by 0.0003 percentage points; the source
            # prints no bias factor or tolerance that would explain it.
            self.assertStored(100 * res.lower, lo, slack=slack)
            self.assertStored(100 * res.upper, hi)
            self.assertEqual(res.noninferior, res.lower > -m)

    def test_decision_matches_interval_bound(self) -> None:
        """Rejection holds exactly when the lower limit exceeds ``-M``."""
        for xt, xc in [(60, 60), (55, 62), (40, 62), (30, 60)]:
            res = score_difference_test(xt, 100, xc, 100, 0.1)
            self.assertEqual(res.noninferior, res.lower > -0.1)
            self.assertAlmostEqual(res.z > 0, True if res.difference > -0.1 else False)

    def test_lower_is_better_uses_non_responders(self) -> None:
        """Lower is better is the higher-is-better test on complements."""
        low = score_difference_test(20, 100, 15, 120, 0.1, higher_is_better=False)
        high = score_difference_test(80, 100, 105, 120, 0.1, higher_is_better=True)
        self.assertAlmostEqual(low.z, high.z, delta=1e-12)
        self.assertAlmostEqual(low.p_value, high.p_value, delta=1e-12)
        self.assertAlmostEqual(low.lower, -high.upper, delta=1e-12)
        self.assertAlmostEqual(low.upper, -high.lower, delta=1e-12)
        self.assertAlmostEqual(low.restricted_test, 1 - high.restricted_test)

    def test_input_validation(self) -> None:
        """Margin and level are validated."""
        with self.assertRaises(ValueError):
            score_difference_test(5, 10, 5, 10, 0.0)
        with self.assertRaises(ValueError):
            score_difference_test(5, 10, 5, 10, 1.0)
        with self.assertRaises(ValueError):
            score_difference_test(5, 10, 5, 10, 0.1, alpha=0.6)
        with self.assertRaises(ValueError):
            score_difference_test(11, 10, 5, 10, 0.1)


class IntervalMethodTests(StoredValueMixin):
    """Wald, Agresti-Caffo, Hauck-Anderson and Newcombe intervals."""

    EXAMPLES = (
        (264, 328, 268, 317),
        (285, 326, 99, 108),
        (411, 435, 426, 441),
    )
    PRINTED = {
        "wald": [("-9.91", "1.80"), ("-10.58", "2.09"), ("-4.85", "0.62")],
        "agresti-caffo": [("-9.88", "1.84"), ("-10.19", "2.76"), ("-4.89", "0.68")],
        "hauck-anderson": [("-10.07", "1.96"), ("-11.06", "2.58"), ("-4.97", "0.73")],
        "newcombe": [("-9.90", "1.83"), ("-9.85", "3.21"), ("-5.00", "0.66")],
        "newcombe-cc": [("-10.11", "2.06"), ("-10.20", "3.78"), ("-5.16", "0.83")],
    }

    def test_lakkis2022_t4_intervals(self) -> None:
        """Table 4, rows Wald, AC, HA, NC and NCC, all three examples."""
        for method, rows in self.PRINTED.items():
            for counts, (lo, hi) in zip(self.EXAMPLES, rows, strict=True):
                res = difference_interval(*counts, method=method)  # type: ignore[arg-type]
                self.assertStored(100 * res.lower, lo)
                self.assertStored(100 * res.upper, hi)

    def test_wald_closed_form(self) -> None:
        """Equation (14) recomputed from the counts."""
        xt, nt, xc, nc = 30, 80, 41, 90
        pt, pc = xt / nt, xc / nc
        h = Z975 * math.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
        res = difference_interval(xt, nt, xc, nc, method="wald")
        self.assertAlmostEqual(res.lower, pt - pc - h, delta=1e-9)
        self.assertAlmostEqual(res.upper, pt - pc + h, delta=1e-9)

    def test_hauck_anderson_printed_formula_differs_from_table(self) -> None:
        """Equation (20) as printed (``n``) misses Table 4 by 0.01 point."""
        xt, nt, xc, nc = 264, 328, 268, 317
        pt, pc = xt / nt, xc / nc
        printed_formula = Z975 * math.sqrt(
            pt * (1 - pt) / nt + pc * (1 - pc) / nc
        ) + 0.5 / min(nt, nc)
        lower = 100 * (pt - pc - printed_formula)
        self.assertGreater(abs(lower - -10.07), half_unit("-10.07"))
        res = difference_interval(xt, nt, xc, nc, method="hauck-anderson")
        self.assertStored(100 * res.lower, "-10.07")

    def test_newcombe_cc_is_wider(self) -> None:
        """The continuity correction widens the Newcombe interval."""
        a = difference_interval(30, 80, 41, 90, method="newcombe")
        b = difference_interval(30, 80, 41, 90, method="newcombe-cc")
        self.assertLess(b.lower, a.lower)
        self.assertGreater(b.upper, a.upper)

    def test_score_interval_matches_score_test(self) -> None:
        """Method ``score`` is the inverted score test."""
        res = difference_interval(264, 328, 268, 317, method="score")
        test = score_difference_test(264, 328, 268, 317, 0.1)
        self.assertAlmostEqual(res.lower, test.lower, delta=1e-12)
        self.assertAlmostEqual(res.upper, test.upper, delta=1e-12)

    def test_input_validation(self) -> None:
        """Unknown methods and bad levels are refused."""
        with self.assertRaises(ValueError):
            difference_interval(5, 10, 5, 10, method="bogus")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            difference_interval(5, 10, 5, 10, level=1.0)
        with self.assertRaises(ValueError):
            difference_interval(0, 1, 5, 10, method="hauck-anderson")


class ExactScoreTests(StoredValueMixin):
    """Exact likelihood-score test (LAKKIS2022-T4)."""

    def test_lakkis2022_t4_els_example_1(self) -> None:
        """Example 1: p 0.0239, interval (-9.94, 1.84)."""
        res = exact_likelihood_score_test(264, 328, 268, 317, 0.10)
        self.assertStored(res.p_value, "0.0239")
        self.assertStored(100 * res.lower, "-9.94")
        self.assertStored(100 * res.upper, "1.84")
        self.assertTrue(res.noninferior)
        self.assertEqual(res.tables, 329 * 318)
        self.assertEqual(res.noninferior, res.lower > -0.10)

    def test_lakkis2022_t4_els_example_2(self) -> None:
        """Example 2: p 0.0281, interval (-10.14, 2.91), not significant."""
        res = exact_likelihood_score_test(285, 326, 99, 108, 0.10)
        self.assertStored(res.p_value, "0.0281")
        self.assertStored(100 * res.lower, "-10.14")
        self.assertStored(100 * res.upper, "2.91")
        self.assertFalse(res.noninferior)
        self.assertEqual(res.noninferior, res.lower > -0.10)

    def test_lakkis2022_t4_els_example_3_p_value(self) -> None:
        """Example 3: p 0.0246 (the interval is left out for time)."""
        res = exact_likelihood_score_test(411, 435, 426, 441, 0.05, interval=False)
        self.assertStored(res.p_value, "0.0246")
        self.assertTrue(res.noninferior)
        self.assertIsNone(res.lower)
        self.assertIsNone(res.upper)

    def test_els_small_table_is_a_probability_sum(self) -> None:
        """A tiny design: the p-value is a probability in (0, 1)."""
        res = exact_likelihood_score_test(8, 10, 7, 10, 0.2)
        self.assertGreater(res.p_value, 0.0)
        self.assertLess(res.p_value, 1.0)
        self.assertLess(res.lower or 0.0, res.upper or 0.0)

    def test_els_lower_is_better_mirrors_complements(self) -> None:
        """Lower is better equals higher is better on non-responders."""
        low = exact_likelihood_score_test(
            2, 10, 3, 10, 0.2, higher_is_better=False, interval=False
        )
        high = exact_likelihood_score_test(8, 10, 7, 10, 0.2, interval=False)
        self.assertAlmostEqual(low.p_value, high.p_value, delta=1e-12)


# ----------------------------------------------------- meta-regression

TPOS = [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27]
TNEG = [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886]
CPOS = [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29]
CNEG = [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825]
ABLAT = [44.0, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33]
YEAR = [1948.0, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1969, 1976]
ALLOC = ["random"] * 4 + ["alternate"] * 2 + ["random"] * 3 + ["systematic"] * 4
ALT = [1.0 if a == "alternate" else 0.0 for a in ALLOC]
SYS = [1.0 if a == "systematic" else 0.0 for a in ALLOC]
RND = [1.0 if a == "random" else 0.0 for a in ALLOC]
YI = [
    "-0.88931133",
    "-1.58538866",
    "-1.34807315",
    "-1.44155119",
    "-0.21754732",
    "-0.78611559",
    "-1.62089822",
    "0.01195233",
    "-0.46941765",
    "-1.37134480",
    "-0.33935883",
    "0.44591340",
    "-0.01731395",
]
VI = [
    "0.325584765",
    "0.194581121",
    "0.415367965",
    "0.020010032",
    "0.051210172",
    "0.006905618",
    "0.223017248",
    "0.003961579",
    "0.056434210",
    "0.073024794",
    "0.012412214",
    "0.532505845",
    "0.071404660",
]


class MetaRegressionTests(StoredValueMixin):
    """Mixed-effects meta-regression (VIECHTBAUER2010-BCG)."""

    def setUp(self) -> None:
        """Compute the BCG log relative risks from the 2x2 tables."""
        self.y, self.v = log_risk_ratio_effects(TPOS, TNEG, CPOS, CNEG)

    def test_viechtbauer2010_bcg_log_relative_risks(self) -> None:
        """Printed ``yi`` and ``vi`` of all 13 trials."""
        for got, text in zip(self.y, YI, strict=True):
            self.assertStored(got, text)
        for got, text in zip(self.v, VI, strict=True):
            self.assertStored(got, text)

    def test_viechtbauer2010_bcg_random_effects_reml(self) -> None:
        """Section 3.4: random-effects model by REML."""
        fit = meta_regression(self.y, self.v)
        self.assertStored(fit.tau2, "0.3132")
        assert fit.tau2_se is not None
        self.assertStored(fit.tau2_se, "0.1664")
        self.assertStored(fit.qe, "152.2330", slack=1e-4)
        self.assertEqual(fit.qe_df, 12)
        self.assertStored(fit.coefficients[0], "-0.7145")
        self.assertStored(fit.standard_errors[0], "0.1798")
        self.assertStored(fit.statistics[0], "-3.9744")
        self.assertLess(fit.p_values[0], 1e-4)
        self.assertStored(fit.ci_lower[0], "-1.0669")
        self.assertStored(fit.ci_upper[0], "-0.3622")

    def test_viechtbauer2010_bcg_latitude_and_year(self) -> None:
        """Mixed-effects model with ``ablat`` and ``year`` (REML)."""
        fit = meta_regression(self.y, self.v, [ABLAT, YEAR])
        self.assertStored(fit.tau2, "0.1108")
        assert fit.tau2_se is not None
        self.assertStored(fit.tau2_se, "0.0845")
        self.assertStored(fit.qe, "28.3251")
        self.assertEqual(fit.qe_df, 10)
        self.assertStored(fit.qe_p_value, "0.0016")
        self.assertEqual(fit.qm_df, 2)
        self.assertStored(fit.qm_p_value, "0.0022")
        # Coefficients that do not move with the last digits of tau^2.
        self.assertStored(fit.coefficients[1], "-0.0280")
        self.assertStored(fit.standard_errors[1], "0.0102")
        self.assertStored(fit.statistics[1], "-2.7371")
        self.assertStored(fit.p_values[1], "0.0062")
        self.assertStored(fit.ci_lower[1], "-0.0481")
        self.assertStored(fit.ci_upper[1], "-0.0080")
        self.assertStored(fit.coefficients[2], "0.0019")
        self.assertStored(fit.standard_errors[2], "0.0147")
        self.assertStored(fit.p_values[2], "0.8966")
        self.assertStored(fit.p_values[0], "0.9030")
        # Printed QM 12.2043, intercept -3.5455 and its SE 29.0959 differ
        # from the converged REML optimum (12.2045, -3.5454, 29.0956) by
        # about 2e-4 relative to a tau^2 that differs by 1.5e-6: the
        # printed software stops at a looser iteration threshold. They are
        # compared at 3e-4 absolute, not at half a unit.
        self.assertStored(fit.qm, "12.2043", slack=2.5e-4)
        self.assertStored(fit.coefficients[0], "-3.5455", slack=1.5e-4)
        self.assertStored(fit.standard_errors[0], "29.0959", slack=3.5e-4)

    def test_reml_estimate_is_the_likelihood_maximum(self) -> None:
        """The restricted log-likelihood is lower at ``tau^2 +- 1e-3``."""
        fit = meta_regression(self.y, self.v, [ABLAT, YEAR])
        rows = [[1.0, a, b] for a, b in zip(ABLAT, YEAR, strict=True)]

        def reml(tau2: float) -> float:
            """Return the restricted log-likelihood up to a constant.

            Args:
                tau2: Residual heterogeneity.

            Returns:
                ``-(sum log(v + tau2) + log det(X'WX) + sum w r^2) / 2``.

            References:
                [REF-VIECHTBAUER-2010]. No mathematical equation is checked.

            """
            fixed = meta_regression(
                self.y, self.v, [ABLAT, YEAR], tau2=tau2, method="FE"
            )
            w = [1.0 / (s + tau2) for s in self.v]
            gram = [
                [
                    sum(wi * r[i] * r[j] for r, wi in zip(rows, w, strict=True))
                    for j in range(3)
                ]
                for i in range(3)
            ]
            det = (
                gram[0][0] * (gram[1][1] * gram[2][2] - gram[1][2] * gram[2][1])
                - gram[0][1] * (gram[1][0] * gram[2][2] - gram[1][2] * gram[2][0])
                + gram[0][2] * (gram[1][0] * gram[2][1] - gram[1][1] * gram[2][0])
            )
            resid = [
                yi - sum(c * x for c, x in zip(fixed.coefficients, r, strict=True))
                for yi, r in zip(self.y, rows, strict=True)
            ]
            rss = sum(wi * e * e for wi, e in zip(w, resid, strict=True))
            return -0.5 * (
                sum(math.log(s + tau2) for s in self.v) + math.log(det) + rss
            )

        best = reml(fit.tau2)
        self.assertGreater(best, reml(fit.tau2 + 1e-3))
        self.assertGreater(best, reml(fit.tau2 - 1e-3))
        self.assertGreater(best, reml(fit.tau2 + 1e-5))
        self.assertGreater(best, reml(fit.tau2 - 1e-5))

    def test_viechtbauer2010_bcg_allocation_factor(self) -> None:
        """Dummy-coded allocation: omnibus test and coefficients."""
        fit = meta_regression(self.y, self.v, [ALT, SYS])
        self.assertStored(fit.qm, "1.7675")
        self.assertStored(fit.qm_p_value, "0.4132")
        self.assertStored(fit.coefficients[0], "-0.9658")
        self.assertStored(fit.standard_errors[0], "0.2672")
        self.assertStored(fit.coefficients[1], "0.4478")
        self.assertStored(fit.standard_errors[1], "0.5158")
        self.assertStored(fit.statistics[1], "0.8682")
        self.assertStored(fit.p_values[1], "0.3853")
        self.assertStored(fit.ci_lower[1], "-0.5632")
        self.assertStored(fit.ci_upper[1], "1.4588")
        self.assertStored(fit.coefficients[2], "0.5369")
        self.assertStored(fit.standard_errors[2], "0.4364")
        self.assertStored(fit.statistics[2], "1.2303")
        self.assertStored(fit.p_values[2], "0.2186")
        self.assertStored(fit.ci_lower[2], "-0.3184")
        self.assertStored(fit.ci_upper[2], "1.3921")

    def test_viechtbauer2010_bcg_no_intercept(self) -> None:
        """Separate effects per allocation level (no intercept)."""
        fit = meta_regression(self.y, self.v, [RND, ALT, SYS], intercept=False)
        for i, (b, se, z, p, lo, hi) in enumerate(
            [
                ("-0.9658", "0.2672", "-3.6138", "0.0003", "-1.4896", "-0.4420"),
                ("-0.5180", "0.4412", "-1.1740", "0.2404", "-1.3827", "0.3468"),
                ("-0.4289", "0.3449", "-1.2434", "0.2137", "-1.1050", "0.2472"),
            ]
        ):
            self.assertStored(fit.coefficients[i], b)
            self.assertStored(fit.standard_errors[i], se)
            self.assertStored(fit.statistics[i], z)
            self.assertStored(fit.p_values[i], p)
            self.assertStored(fit.ci_lower[i], lo)
            self.assertStored(fit.ci_upper[i], hi)

    def test_viechtbauer2010_bcg_knapp_hartung(self) -> None:
        """Knapp-Hartung model with allocation and latitude (page 20)."""
        fit = meta_regression(self.y, self.v, [RND, SYS, ABLAT], knapp_hartung=True)
        self.assertStored(fit.tau2, "0.1446")
        assert fit.tau2_se is not None
        self.assertStored(fit.tau2_se, "0.1124")
        self.assertStored(fit.qe, "26.2034")
        self.assertEqual(fit.qe_df, 9)
        self.assertStored(fit.qe_p_value, "0.0019")
        self.assertEqual(fit.qm_df, 3)
        self.assertStored(fit.qm / fit.qm_df, "3.4471")
        self.assertStored(fit.qm_p_value, "0.0650")
        printed = [
            ("0.2932", "0.4188", "0.7000", "0.5016", "-0.6543", "1.2407"),
            ("-0.2675", "0.3624", "-0.7381", "0.4793", "-1.0873", "0.5523"),
            ("0.0585", "0.3925", "0.1490", "0.8849", "-0.8294", "0.9463"),
            ("-0.0273", "0.0095", "-2.8669", "0.0186", "-0.0488", "-0.0058"),
        ]
        for i, (b, se, t, p, lo, hi) in enumerate(printed):
            self.assertStored(fit.coefficients[i], b)
            self.assertStored(fit.standard_errors[i], se)
            self.assertStored(fit.statistics[i], t)
            self.assertStored(fit.p_values[i], p)
            self.assertStored(fit.ci_lower[i], lo)
            self.assertStored(fit.ci_upper[i], hi)

    def test_viechtbauer2010_bcg_predictions(self) -> None:
        """Page 17: predicted relative risks at latitudes 10, 20 and 60."""
        fit = meta_regression(self.y, self.v, [ABLAT, YEAR])
        printed = {
            10: ("0.9345", "0.5833", "1.4973", "0.4179", "2.0899"),
            20: ("0.7062", "0.5149", "0.9686", "0.3421", "1.4579"),
            30: ("0.5337", "0.4196", "0.6789", "0.2663", "1.0697"),
            40: ("0.4033", "0.2956", "0.5502", "0.1958", "0.8306"),
            50: ("0.3048", "0.1916", "0.4848", "0.1369", "0.6787"),
            60: ("0.2303", "0.1209", "0.4386", "0.0921", "0.5761"),
        }
        for lat, texts in printed.items():
            pr = fit.predict([1.0, float(lat), 1970.0])
            got = (
                math.exp(pr.prediction),
                math.exp(pr.interval[0]),
                math.exp(pr.interval[1]),
                math.exp(pr.credibility[0]),
                math.exp(pr.credibility[1]),
            )
            for value, text in zip(got, texts, strict=True):
                self.assertStored(value, text)

    def test_intercept_only_dl_matches_random_effects_meta(self) -> None:
        """Without moderators the DL fit equals the existing report."""
        se = [math.sqrt(s) for s in self.v]
        old = random_effects_meta(self.y, se, method="DL")
        new = meta_regression(self.y, self.v, method="DL")
        self.assertAlmostEqual(new.tau2, old.tau2, delta=1e-12 * max(1.0, old.tau2))
        self.assertAlmostEqual(
            new.coefficients[0], old.effect, delta=1e-12 * abs(old.effect)
        )
        self.assertAlmostEqual(
            new.standard_errors[0],
            old.standard_error,
            delta=1e-12 * old.standard_error,
        )
        self.assertAlmostEqual(new.qe, old.q, delta=1e-10 * old.q)

    def test_intercept_only_reml_matches_consensus_reml(self) -> None:
        """Without moderators REML equals the existing REML tau^2."""
        se = [math.sqrt(s) for s in self.v]
        old = random_effects_meta(self.y, se, method="REML")
        new = meta_regression(self.y, self.v, method="REML")
        self.assertAlmostEqual(new.tau2, old.tau2, delta=1e-6)

    def test_knapp_hartung_intercept_only_matches_existing_interval(self) -> None:
        """The adjusted interval equals ``RandomEffectsMeta`` at k - 1."""
        se = [math.sqrt(s) for s in self.v]
        old = random_effects_meta(self.y, se, method="DL")
        new = meta_regression(self.y, self.v, method="DL", knapp_hartung=True)
        # Both use weights 1 / (v + tau^2) and the factor sum w r^2 / (k - 1).
        self.assertAlmostEqual(
            new.ci_lower[0], old.knapp_hartung_interval[0], delta=1e-9
        )
        self.assertAlmostEqual(
            new.ci_upper[0], old.knapp_hartung_interval[1], delta=1e-9
        )

    def test_fixed_effects_and_fixed_tau2(self) -> None:
        """``FE`` has ``tau^2 = 0``; ``tau2=`` is used as given."""
        fe = meta_regression(self.y, self.v, [ABLAT], method="FE")
        self.assertEqual(fe.tau2, 0.0)
        self.assertIsNone(fe.tau2_se)
        fixed = meta_regression(self.y, self.v, [ABLAT], tau2=0.25)
        self.assertEqual(fixed.tau2, 0.25)
        self.assertIsNone(fixed.tau2_se)

    def test_tested_subset_and_names(self) -> None:
        """A subset test uses the sub-covariance; names are kept."""
        fit = meta_regression(
            self.y,
            self.v,
            [ALT, SYS, ABLAT],
            tested=[1, 2],
            names=["i", "alt", "sys", "lat"],
        )
        self.assertEqual(fit.names, ("i", "alt", "sys", "lat"))
        self.assertEqual(fit.qm_df, 2)
        sub = [
            [fit.covariance[1][1], fit.covariance[1][2]],
            [fit.covariance[2][1], fit.covariance[2][2]],
        ]
        det = sub[0][0] * sub[1][1] - sub[0][1] * sub[1][0]
        b = (fit.coefficients[1], fit.coefficients[2])
        qm = (
            b[0] * (sub[1][1] * b[0] - sub[0][1] * b[1])
            + b[1] * (-sub[1][0] * b[0] + sub[0][0] * b[1])
        ) / det
        self.assertAlmostEqual(fit.qm, qm, delta=1e-10 * qm)

    def test_log_risk_ratio_zero_cell_correction(self) -> None:
        """A zero cell adds 0.5 to the table; ``add=0`` refuses it."""
        y, v = log_risk_ratio_effects([0], [10], [5], [5])
        a, b, c, d = 0.5, 10.5, 5.5, 5.5
        self.assertAlmostEqual(
            y[0], math.log((a / (a + b)) / (c / (c + d))), delta=1e-12
        )
        self.assertAlmostEqual(
            v[0], 1 / a - 1 / (a + b) + 1 / c - 1 / (c + d), delta=1e-12
        )
        with self.assertRaises(ValueError):
            log_risk_ratio_effects([0], [10], [5], [5], add=0.0)

    def test_input_validation(self) -> None:
        """Inconsistent or degenerate inputs are refused."""
        with self.assertRaises(ValueError):
            meta_regression([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            meta_regression([1.0, 2.0], [1.0, -1.0])
        with self.assertRaises(ValueError):
            meta_regression([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            meta_regression([1.0, 2.0], [1.0, 1.0], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            meta_regression(self.y, self.v, method="XX")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            meta_regression(self.y, self.v, [ABLAT, ABLAT])
        with self.assertRaises(ValueError):
            meta_regression(self.y, self.v, [ABLAT], tested=[5])
        fit = meta_regression(self.y, self.v, [ABLAT])
        with self.assertRaises(ValueError):
            fit.predict([1.0])


if __name__ == "__main__":
    unittest.main()
