"""Tests for reliability coefficients and interlaboratory consensus (ADR-0151).

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``); the fixture
ID is in the test name. Stored values are compared within half a unit of
their last digit; Monte Carlo results are compared within a few Monte Carlo
standard errors with a fixed seed and are never expected values.

References:
    [REF-SHROUT-FLEISS-1979], [REF-COHEN-1960], [REF-FLEISS-1971],
    [REF-KRIPPENDORFF-2018], [REF-DERSIMONIAN-LAIRD-1986],
    [REF-PAULE-MANDEL-1982], [REF-POSSOLO-2015].

"""

from __future__ import annotations

import dataclasses
import itertools
import math
import random
import unittest
from statistics import median

from uncertis.measurement import (
    GeneralizabilityStudy,
    cohen_kappa,
    combine_results,
    concordance_correlation,
    consensus_monte_carlo,
    consensus_value,
    constrained_count_uncertainty,
    cronbach_alpha,
    degrees_of_equivalence,
    fleiss_kappa,
    generalizability_study,
    intraclass_correlations,
    krippendorff_alpha,
    leave_one_out,
    participant_covariance,
    proficiency_scores,
    spearman_brown,
    standard_error_of_measurement,
    uncertainty_degrees_of_freedom,
)


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place, honouring an exponent.

    References:
        [REF-JCGM-100-2008, Section 7.2.6]. No mathematical equation is
        evaluated.

    """
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.5 * 10.0 ** (-decimals + (int(exponent) if exponent else 0))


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


# ---------------------------------------------------------------- fixtures

SF_RATINGS = [
    [9.0, 2.0, 5.0, 8.0],
    [6.0, 1.0, 3.0, 2.0],
    [8.0, 4.0, 6.0, 8.0],
    [7.0, 1.0, 2.0, 6.0],
    [10.0, 5.0, 6.0, 9.0],
    [6.0, 2.0, 4.0, 7.0],
]
KAPPA_TABLE = [[20.0, 5.0, 1.0], [4.0, 15.0, 6.0], [1.0, 4.0, 19.0]]
FLEISS_COUNTS = [
    [0, 0, 0, 0, 14],
    [0, 2, 6, 4, 2],
    [0, 0, 3, 5, 6],
    [0, 3, 9, 2, 0],
    [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0],
    [3, 2, 6, 3, 0],
    [2, 5, 3, 2, 2],
    [6, 5, 2, 1, 0],
    [0, 2, 2, 3, 7],
]
KRIPP = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]
G_X = [
    6.672482, 6.6729, 6.673984, 6.674255, 6.67559, 6.67422, 6.67387,
    6.67222, 6.674252, 6.67349, 6.67234, 6.67554, 6.67191, 6.67435,
]  # fmt: skip
G_U = [
    0.000428, 0.0005, 0.000695, 9.2e-05, 0.00027, 0.00098, 0.00027,
    0.00087, 0.000124, 0.00018, 0.00014, 0.00016, 0.00099, 0.000126,
]  # fmt: skip
G_CORRELATIONS = {(0, 2): 0.351, (7, 9): 0.234}  # NIST-82/LANL-97, HUST-05/HUST-09
T_X = [4419.0, 4551.0, 4530.0, 4479.0, 4596.0, 4496.0, 4474.0, 4501.0, 4498.0]
T_X += [4521.0, 4485.0, 4497.0, 4504.0]
T_U = [183.0, 54.0, 27.0, 11.0, 66.0, 16.0, 11.0, 9.0, 11.0, 11.0, 12.0, 11.0, 9.0]
W_X = [80.44, 80.336, 80.27, 80.415, 80.387, 80.375]
W_U = [0.051, 0.067, 0.055, 0.052, 0.019, 0.023]
PCB_X = [34.3, 32.9, 34.53, 32.42, 31.9, 35.8]
PCB_U = [1.03, 0.69, 0.83, 0.29, 0.4, 0.38]
TIN_X = [10.00007, 10.02239]
TIN_U = [0.01000477, 0.01057182]
PT_X = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]
PT_U = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]


# --------------------------------------------------- intraclass correlation


class IntraclassTests(StoredValueMixin):
    """Shrout-Fleiss intraclass correlations and relatives."""

    def test_fx_06_icc_sf1979_mean_squares_and_forms(self) -> None:
        """FX-06-ICC-SF1979: the four mean squares and the six forms."""
        r = intraclass_correlations(SF_RATINGS)
        self.assertStored(r.bms, "11.24166667")
        self.assertStored(r.jms, "32.48611111")
        self.assertStored(r.ems, "1.019444444")
        self.assertStored(r.wms, "6.263888889")
        stored = {
            "ICC(1,1)": "0.1657417684",
            "ICC(2,1)": "0.2897637795",
            "ICC(3,1)": "0.7148407148",
            "ICC(1,k)": "0.4427971337",
            "ICC(2,k)": "0.6200505476",
            "ICC(3,k)": "0.9093155424",
        }
        for name, text in stored.items():
            self.assertStored(r.get(name).estimate, text)
        self.assertEqual([e.name for e in r.estimates], list(stored))

    def test_fx_06_icc_sf1979_mean_squares_by_explicit_sums(self) -> None:
        """FX-06-ICC-SF1979: the mean squares from sums written out in full."""
        rows = SF_RATINGS
        n, k = 6, 4
        grand = sum(sum(r) for r in rows) / (n * k)
        ss_p = k * sum((sum(r) / k - grand) ** 2 for r in rows)
        ss_j = n * sum((sum(r[j] for r in rows) / n - grand) ** 2 for j in range(k))
        ss_t = sum((v - grand) ** 2 for r in rows for v in r)
        r = intraclass_correlations(rows)
        self.assertAlmostEqual(r.bms, ss_p / (n - 1), delta=1e-12)
        self.assertAlmostEqual(r.jms, ss_j / (k - 1), delta=1e-12)
        self.assertAlmostEqual(
            r.ems, (ss_t - ss_p - ss_j) / ((n - 1) * (k - 1)), delta=1e-12
        )

    def test_fx_06_icc_sf1979_variance_component_ratio(self) -> None:
        """FX-06-ICC-SF1979: ICC(2,1) is the variance-component ratio."""
        r = intraclass_correlations(SF_RATINGS)
        n, k = r.targets, r.judges
        sp = (r.bms - r.ems) / k
        sj = (r.jms - r.ems) / n
        self.assertAlmostEqual(
            r.get("ICC(2,1)").estimate, sp / (sp + sj + r.ems), delta=1e-12
        )
        self.assertAlmostEqual(
            r.get("ICC(3,1)").estimate, sp / (sp + r.ems), delta=1e-12
        )

    def test_fx_06_icc_sf1979_cronbach_alpha_is_icc3k(self) -> None:
        """FX-06-ICC-SF1979: Cronbach alpha with judges as items is ICC(3,k)."""
        alpha = cronbach_alpha(SF_RATINGS)
        self.assertStored(alpha, "0.9093155424")
        self.assertAlmostEqual(
            alpha,
            intraclass_correlations(SF_RATINGS).get("ICC(3,k)").estimate,
            delta=1e-12,
        )

    def test_fx_06_icc_sf1979_average_forms_are_spearman_brown(self) -> None:
        """FX-06-ICC-SF1979: each k-form is the Spearman-Brown of its 1-form."""
        r = intraclass_correlations(SF_RATINGS)
        for case in ("1", "2", "3"):
            single, average = r.get(f"ICC({case},1)"), r.get(f"ICC({case},k)")
            self.assertAlmostEqual(
                average.estimate, spearman_brown(single.estimate, 4.0), delta=1e-12
            )
            self.assertAlmostEqual(
                average.lower, spearman_brown(single.lower, 4.0), delta=1e-9
            )
            self.assertAlmostEqual(
                average.upper, spearman_brown(single.upper, 4.0), delta=1e-9
            )

    def test_fx_06_icc_sf1979_interval_brackets_the_estimate(self) -> None:
        """FX-06-ICC-SF1979: every interval contains its point estimate."""
        for e in intraclass_correlations(SF_RATINGS).estimates:
            self.assertLess(e.lower, e.estimate, e.name)
            self.assertGreater(e.upper, e.estimate, e.name)
            self.assertEqual(e.level, 0.95)

    def test_fx_06_icc_sf1979_interval_coverage_by_simulation(self) -> None:
        """FX-06-ICC-SF1979: simulated coverage of the F intervals is near 95 %."""
        rng = random.Random(20260101)
        n, k, reps = 12, 3, 600
        hit = {"ICC(1,1)": 0, "ICC(3,1)": 0, "ICC(2,1)": 0}
        # unit target and error variances, rater variance 0.25 for case 2
        for _ in range(reps):
            targets = [rng.gauss(0.0, 1.0) for _ in range(n)]
            judge = [rng.gauss(0.0, 0.5) for _ in range(k)]
            plain = [[t + rng.gauss(0.0, 1.0) for _ in range(k)] for t in targets]
            shifted = [
                [t + judge[j] + rng.gauss(0.0, 1.0) for j in range(k)] for t in targets
            ]
            r = intraclass_correlations(plain)
            for name in ("ICC(1,1)", "ICC(3,1)"):
                hit[name] += r.get(name).lower <= 0.5 <= r.get(name).upper
            e = intraclass_correlations(shifted).get("ICC(2,1)")
            hit["ICC(2,1)"] += e.lower <= 1.0 / 2.25 <= e.upper
        for name, count in hit.items():
            self.assertTrue(0.92 <= count / reps <= 0.98, f"{name}: {count / reps}")

    def test_fx_06_icc_sf1979_near_perfect_consistency_gives_one(self) -> None:
        """FX-06-ICC-SF1979: judges that differ by constants give ICC(3,1) near 1."""
        noise = [1e-6, -2e-6, 1.5e-6, -1e-6, 0.5e-6, 2e-6, -1.5e-6, 1e-6]
        rows = [
            [v + noise[2 * i], v + 1.0 + noise[2 * i + 1], v + 2.0]
            for i, v in enumerate((1.0, 4.0, 2.0, 9.0))
        ]
        r = intraclass_correlations(rows)
        self.assertAlmostEqual(r.get("ICC(3,1)").estimate, 1.0, delta=1e-5)
        self.assertLess(r.get("ICC(2,1)").estimate, r.get("ICC(3,1)").estimate - 0.05)

    def test_exact_agreement_leaves_the_interval_undefined(self) -> None:
        """A zero residual mean square is refused, not divided by."""
        with self.assertRaises(ValueError):
            intraclass_correlations([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def test_ragged_and_tiny_matrices_are_refused(self) -> None:
        """A ragged matrix and a single judge raise."""
        with self.assertRaises(ValueError):
            intraclass_correlations([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            intraclass_correlations([[1.0], [2.0], [3.0]])

    def test_spearman_brown_and_sem(self) -> None:
        """FX-06-GTHEORY: the Spearman-Brown curve; SEM is sd sqrt(1 - R)."""
        single = 0.5 / (0.5 + 0.2)
        self.assertAlmostEqual(
            spearman_brown(single, 4.0), 0.9090909090909091, delta=1e-12
        )
        self.assertAlmostEqual(
            standard_error_of_measurement(2.0, 0.75), math.sqrt(0.25) * 2.0, delta=1e-15
        )
        with self.assertRaises(ValueError):
            standard_error_of_measurement(1.0, 1.5)


# ------------------------------------------------------------------ kappa


class KappaTests(StoredValueMixin):
    """Cohen's kappa, weighted kappa and Fleiss' kappa."""

    def test_fx_06_kappa_stored_values(self) -> None:
        """FX-06-KAPPA: p_o, p_e, kappa and both weighted kappas."""
        k0 = cohen_kappa(KAPPA_TABLE)
        self.assertStored(k0.raw_agreement, "0.72")
        self.assertStored(k0.chance_agreement, "0.3331555556")
        self.assertStored(k0.kappa, "0.5801119701")
        self.assertStored(
            cohen_kappa(KAPPA_TABLE, weights="linear").kappa, "0.6568529938"
        )
        self.assertStored(
            cohen_kappa(KAPPA_TABLE, weights="quadratic").kappa, "0.7328143555"
        )

    def test_fx_06_kappa_quadratic_weighted_equals_ccc_of_scores(self) -> None:
        """FX-06-KAPPA: quadratic weighted kappa is the CCC of integer scores."""
        a: list[float] = []
        b: list[float] = []
        for i, row in enumerate(KAPPA_TABLE):
            for j, count in enumerate(row):
                a += [float(i)] * int(count)
                b += [float(j)] * int(count)
        ccc = concordance_correlation(a, b)
        self.assertAlmostEqual(
            cohen_kappa(KAPPA_TABLE, weights="quadratic").kappa, ccc, delta=1e-12
        )
        self.assertStored(ccc, "0.7328143555")

    def test_fx_06_kappa_standard_error_matches_fleiss_cohen_everitt(self) -> None:
        """FX-06-KAPPA: the delta-method SE equals the closed non-null formula."""
        t = KAPPA_TABLE
        n = sum(sum(r) for r in t)
        p = [[v / n for v in r] for r in t]
        r_ = [sum(row) for row in p]
        c_ = [sum(p[i][j] for i in range(3)) for j in range(3)]
        p_o = sum(p[i][i] for i in range(3))
        p_e = sum(r_[i] * c_[i] for i in range(3))
        kappa = (p_o - p_e) / (1 - p_e)
        term1 = sum(
            p[i][i] * (1 - (r_[i] + c_[i]) * (1 - kappa)) ** 2 for i in range(3)
        )
        term2 = (1 - kappa) ** 2 * sum(
            p[i][j] * (c_[i] + r_[j]) ** 2 for i in range(3) for j in range(3) if i != j
        )
        term3 = (kappa - p_e * (1 - kappa)) ** 2
        expected = math.sqrt((term1 + term2 - term3) / (n * (1 - p_e) ** 2))
        self.assertAlmostEqual(cohen_kappa(t).standard_error, expected, delta=1e-12)

    def test_fx_06_kappa_weighted_se_matches_numerical_gradient(self) -> None:
        """FX-06-KAPPA: the weighted SE equals a finite-difference delta method."""
        n = 75.0
        base = [v / n for r in KAPPA_TABLE for v in r]
        for weights in ("linear", "quadratic"):
            w = [
                [
                    abs(i - j) / 2 if weights == "linear" else ((i - j) / 2) ** 2
                    for j in range(3)
                ]
                for i in range(3)
            ]

            def kappa_of(cells: list[float], w: list[list[float]] = w) -> float:
                """Return weighted kappa of 9 cell proportions.

                Args:
                    cells: Row-major cell proportions.
                    w: Disagreement weights.

                Returns:
                    The weighted kappa.

                References:
                    [EQ-MEAS-REL-004].

                """
                p = [cells[3 * i : 3 * i + 3] for i in range(3)]
                r = [sum(row) for row in p]
                c = [sum(p[i][j] for i in range(3)) for j in range(3)]
                o = sum(w[i][j] * p[i][j] for i in range(3) for j in range(3))
                e = sum(w[i][j] * r[i] * c[j] for i in range(3) for j in range(3))
                return 1.0 - o / e

            h = 1e-6
            grad = []
            for m in range(9):
                up = list(base)
                dn = list(base)
                up[m] += h
                dn[m] -= h
                grad.append((kappa_of(up) - kappa_of(dn)) / (2 * h))
            mean_g = sum(b * g for b, g in zip(base, grad, strict=True))
            var = (
                sum(b * g * g for b, g in zip(base, grad, strict=True)) - mean_g**2
            ) / n
            self.assertAlmostEqual(
                cohen_kappa(KAPPA_TABLE, weights=weights).standard_error,  # type: ignore[arg-type]
                math.sqrt(var),
                delta=1e-8,
            )

    def test_fx_06_kappa_perfect_agreement_and_independence(self) -> None:
        """FX-06-KAPPA: perfect agreement gives 1; independence gives about 0."""
        self.assertAlmostEqual(
            cohen_kappa([[10, 0, 0], [0, 7, 0], [0, 0, 3]]).kappa, 1.0, delta=1e-15
        )
        rng = random.Random(11)
        counts = [[0.0] * 3 for _ in range(3)]
        for _ in range(3000):
            counts[rng.randrange(3)][rng.randrange(3)] += 1
        k = cohen_kappa(counts)
        self.assertLess(abs(k.kappa), 4.0 * k.standard_error)

    def test_fx_06_kappa_prevalence_and_bias_indices_on_2x2(self) -> None:
        """FX-06-KAPPA: raw agreement, prevalence and bias indices accompany kappa."""
        k = cohen_kappa([[85.0, 5.0], [5.0, 5.0]])
        self.assertAlmostEqual(k.raw_agreement, 0.9, delta=1e-15)
        self.assertAlmostEqual(k.prevalence_index, 0.8, delta=1e-15)
        self.assertAlmostEqual(k.bias_index, 0.0, delta=1e-15)
        self.assertAlmostEqual(k.pabak, 0.8, delta=1e-15)
        self.assertLess(k.kappa, 0.6)  # high raw agreement, modest kappa
        self.assertIsNone(cohen_kappa(KAPPA_TABLE).prevalence_index)

    def test_fx_06_fleiss_stored_values(self) -> None:
        """FX-06-FLEISS: P_bar, P_e and kappa of the 10 x 14 x 5 table."""
        f = fleiss_kappa(FLEISS_COUNTS)
        self.assertStored(f.mean_agreement, "0.378021978")
        self.assertStored(f.chance_agreement, "0.212755102")
        self.assertStored(f.kappa, "0.2099307044")
        self.assertEqual((f.subjects, f.raters, f.categories), (10, 14, 5))

    def test_fx_06_fleiss_pair_enumeration(self) -> None:
        """FX-06-FLEISS: mean agreement from explicit rater pairs."""
        agree = 0
        pairs = 0
        for row in FLEISS_COUNTS:
            labels = [j for j, c in enumerate(row) for _ in range(c)]
            for a, b in itertools.combinations(range(14), 2):
                pairs += 1
                agree += labels[a] == labels[b]
        self.assertAlmostEqual(
            fleiss_kappa(FLEISS_COUNTS).mean_agreement, agree / pairs, delta=1e-12
        )

    def test_fx_06_fleiss_two_raters_matches_cohen_scott(self) -> None:
        """FX-06-FLEISS: with two raters kappa uses the pooled marginals."""
        counts = [[2, 0], [2, 0], [1, 1], [0, 2], [0, 2], [1, 1]]
        f = fleiss_kappa(counts)
        self.assertAlmostEqual(f.mean_agreement, 4 / 6, delta=1e-15)
        self.assertAlmostEqual(f.chance_agreement, 0.5, delta=1e-15)
        self.assertAlmostEqual(f.kappa, 1 / 3, delta=1e-15)

    def test_fleiss_unequal_raters_are_refused(self) -> None:
        """Unequal numbers of ratings per subject raise."""
        with self.assertRaises(ValueError):
            fleiss_kappa([[2, 0], [1, 2]])


# ------------------------------------------------------------ Krippendorff


class KrippendorffTests(StoredValueMixin):
    """Krippendorff's alpha with missing ratings."""

    def test_fx_06_krippendorff_four_levels(self) -> None:
        """FX-06-KRIPPENDORFF: nominal, ordinal, interval and ratio alpha."""
        stored = {
            "nominal": "0.7434210526",
            "ordinal": "0.8153875038",
            "interval": "0.8491071429",
            "ratio": "0.7974027747",
        }
        for level, text in stored.items():
            self.assertStored(
                krippendorff_alpha(KRIPP, level).alpha,  # type: ignore[arg-type]
                text,
            )

    def test_fx_06_krippendorff_units_and_pairable_values(self) -> None:
        """FX-06-KRIPPENDORFF: a unit with a single rating carries no information."""
        a = krippendorff_alpha(KRIPP, "nominal")
        # the last unit has one rating (observer 2 only) and is not pairable
        self.assertEqual(a.units_used, 11)
        self.assertAlmostEqual(a.pairable_values, 40.0, delta=1e-12)

    def test_fx_06_krippendorff_interval_complete_data_by_pairs(self) -> None:
        """FX-06-KRIPPENDORFF: complete units, alpha from explicit pair sums."""
        complete = [[row[u] for u in range(1, 9)] for row in KRIPP]
        units = list(zip(*complete, strict=True))
        m = 4
        # observed: mean squared difference between ratings of one unit
        d_o = sum(
            sum((a - b) ** 2 for a, b in itertools.permutations(col, 2)) / (m * (m - 1))
            for col in units
        ) / len(units)
        pooled = [v for col in units for v in col]
        total = len(pooled)
        d_e = sum((a - b) ** 2 for a, b in itertools.permutations(pooled, 2)) / (
            total * (total - 1)
        )
        self.assertAlmostEqual(
            krippendorff_alpha(complete, "interval").alpha, 1 - d_o / d_e, delta=1e-12
        )

    def test_fx_06_krippendorff_relabelling_and_perfect_agreement(self) -> None:
        """FX-06-KRIPPENDORFF: nominal alpha ignores labels; identical rows give 1."""
        relabelled = [[None if v is None else f"c{v}" for v in row] for row in KRIPP]
        self.assertAlmostEqual(
            krippendorff_alpha(relabelled, "nominal").alpha,
            krippendorff_alpha(KRIPP, "nominal").alpha,
            delta=1e-15,
        )
        same = [[1, 2, 3, 2, 1], [1, 2, 3, 2, 1]]
        self.assertAlmostEqual(
            krippendorff_alpha(same, "nominal").alpha, 1.0, delta=1e-15
        )

    def test_krippendorff_degenerate_data_is_refused(self) -> None:
        """No pairable unit, or identical ratings throughout, raises."""
        with self.assertRaises(ValueError):
            krippendorff_alpha([[1, None], [None, 2]])
        with self.assertRaises(ValueError):
            krippendorff_alpha([[1, 1], [1, 1]])


# ------------------------------------------------------ generalizability


class GeneralizabilityTests(StoredValueMixin):
    """One-facet D-study."""

    def test_fx_06_gtheory_stored_values(self) -> None:
        """FX-06-GTHEORY: E rho^2 and Phi for one and four raters."""
        g = GeneralizabilityStudy("p x r", 0.5, 0.05, 0.2, ())
        one, four = g.d_study(1), g.d_study(4)
        self.assertAlmostEqual(one.generalizability, 0.5 / 0.7, delta=1e-12)
        self.assertAlmostEqual(one.dependability, 0.5 / 0.75, delta=1e-12)
        self.assertAlmostEqual(four.generalizability, 0.5 / 0.55, delta=1e-12)
        self.assertAlmostEqual(four.dependability, 0.5 / 0.5625, delta=1e-12)
        self.assertStored(one.generalizability, "0.7142857143")
        self.assertStored(four.generalizability, "0.9090909091")
        self.assertStored(one.dependability, "0.6666666667")
        self.assertStored(four.dependability, "0.8888888889")

    def test_fx_06_gtheory_minimum_raters(self) -> None:
        """FX-06-GTHEORY: four raters reach E rho^2 = 0.9; three do not."""
        g = GeneralizabilityStudy("p x r", 0.5, 0.05, 0.2, ())
        self.assertEqual(g.minimum_conditions(0.9), 4)
        self.assertLess(g.d_study(3).generalizability, 0.9)
        self.assertEqual(g.minimum_conditions(0.9, "dependability"), 5)
        self.assertIsNone(g.minimum_conditions(0.99999, maximum=50))

    def test_fx_06_gtheory_spearman_brown_curve(self) -> None:
        """FX-06-GTHEORY: E rho^2 over n raters is the Spearman-Brown projection."""
        g = GeneralizabilityStudy("p x r", 0.5, 0.05, 0.2, ())
        single = g.d_study(1).generalizability
        for n in (2, 3, 4, 7):
            self.assertAlmostEqual(
                g.d_study(n).generalizability, spearman_brown(single, n), delta=1e-12
            )

    def test_fx_06_gtheory_from_ratings_equals_icc3k(self) -> None:
        """FX-06-GTHEORY: the G-study of the ratings gives ICC(3,k) at n' = k."""
        g = generalizability_study(SF_RATINGS)
        icc = intraclass_correlations(SF_RATINGS)
        self.assertAlmostEqual(
            g.d_study(4).generalizability, icc.get("ICC(3,k)").estimate, delta=1e-12
        )
        # absolute error variance includes the rater component: Phi is the
        # two-way absolute ICC(2,k)
        self.assertAlmostEqual(
            g.d_study(4).dependability, icc.get("ICC(2,k)").estimate, delta=1e-12
        )

    def test_fx_06_gtheory_nested_has_no_rater_component(self) -> None:
        """FX-06-GTHEORY: in r:p the rater effect is part of the residual."""
        g = generalizability_study(SF_RATINGS, design="r:p")
        self.assertEqual(g.sigma2_r, 0.0)
        r = intraclass_correlations(SF_RATINGS)
        self.assertAlmostEqual(g.sigma2_residual, r.wms, delta=1e-12)
        d = g.d_study(4)
        self.assertEqual(d.relative_error_variance, d.absolute_error_variance)
        self.assertAlmostEqual(
            d.generalizability, r.get("ICC(1,k)").estimate, delta=1e-12
        )

    def test_fx_06_gtheory_negative_component_is_raw_and_named(self) -> None:
        """FX-06-GTHEORY: a negative component is reported raw and truncated."""
        rows = [[1.0, 2.0, 1.5], [2.0, 1.0, 1.5], [1.5, 1.5, 1.5], [1.0, 1.0, 2.0]]
        g = generalizability_study(rows)
        self.assertLess(g.sigma2_p, 0.0)
        self.assertIn("sigma2_p", g.truncated)

    def test_fx_06_gtheory_zero_relative_denominator_is_refused(self) -> None:
        """FX-06-GTHEORY: with only facet variance, Erho^2 is 0/0 and refused."""
        g = GeneralizabilityStudy("p x r", 0.0, 1.0, 0.0, ())
        with self.assertRaises(ValueError):
            g.d_study(2)

    def test_fx_06_gtheory_facet_of_differentiation(self) -> None:
        """FX-06-GTHEORY: the symmetry principle transposes the object."""
        a = generalizability_study(SF_RATINGS, facet_of_differentiation="columns")
        b = generalizability_study([list(c) for c in zip(*SF_RATINGS, strict=True)])
        self.assertEqual(a, b)


# -------------------------------------------------------- count uncertainty


class LeukocyteTests(unittest.TestCase):
    """Counts that sum to 100 with examiner scatter (TN 1900 E24)."""

    COUNTS = [63, 18, 8, 4, 1, 1, 5]
    CV = [0.066, 0.325, 0.55, 0.688, 2.632, 1.325, 0.696]

    def test_fx_06_tn1900_e24_published_exhibit(self) -> None:
        """FX-06-TN1900-E24: u_BE, U95 and the 95 % intervals within one count."""
        sd = [c * v for c, v in zip(self.COUNTS, self.CV, strict=True)]
        for got, want in zip(
            sd, (4.158, 5.85, 4.4, 2.752, 2.632, 1.325, 3.48), strict=True
        ):
            self.assertAlmostEqual(got, want, delta=5e-4)
        r = constrained_count_uncertainty(self.COUNTS, sd, replicates=20000, seed=3)
        want_low = (49, 5, 0, 0, 0, 0, 0)
        want_high = (77, 30, 17, 10, 6, 4, 13)
        want_u = (14.0, 12.5, 8.5, 5.0, 3.0, 2.0, 6.5)
        for i in range(7):
            self.assertLessEqual(abs(r.lower[i] - want_low[i]), 1, i)
            self.assertLessEqual(abs(r.upper[i] - want_high[i]), 1, i)
            self.assertLessEqual(abs(r.expanded[i] - want_u[i]), 1.0, i)

    def test_fx_06_tn1900_e24_boundary_probability_and_constraints(self) -> None:
        """FX-06-TN1900-E24: P(lymphocytes <= 29) near 0.975; no count is negative."""
        sd = [c * v for c, v in zip(self.COUNTS, self.CV, strict=True)]
        r = constrained_count_uncertainty(self.COUNTS, sd, replicates=20000, seed=3)
        self.assertAlmostEqual(r.probability_at_most(1, 29), 0.9749, delta=0.005)
        self.assertTrue(all(s[0] >= 0 for s in r.samples))
        self.assertAlmostEqual(r.total, 100.0)

    def test_fx_06_tn1900_e24_basophil_symmetric_gaussian_is_wrong(self) -> None:
        """FX-06-TN1900-E24: a Gaussian would put 38 % of the basophil below zero."""
        # u_M = 2.13 and u_BE = 2.632 are printed values; the Gaussian share
        # below zero is Phi(-1 / sqrt(u_M^2 + u_BE^2)).
        from statistics import NormalDist

        share = NormalDist().cdf(-1.0 / math.hypot(2.13, 2.632))
        self.assertAlmostEqual(share, 0.38, delta=0.01)

    def test_fx_06_tn1900_e24_printed_root_sum_square(self) -> None:
        """FX-06-TN1900-E24: u_M = 3.13 and u_BE = 4.158 combine to 5.21."""
        self.assertAlmostEqual(math.hypot(3.13, 4.158), 5.206, delta=0.002)


# ---------------------------------------------------- random-effects fits


class ConsensusFixtureTests(StoredValueMixin):
    """Consensus values of the NIST TN 1900 examples and the PT fixture."""

    def test_fx_06_pt_consensus_estimators(self) -> None:
        """FX-06-PT-CONSENSUS: weighted mean, Q, Birge ratio and three estimators."""
        dl = consensus_value(PT_X, PT_U, method="DL")
        self.assertStored(dl.weighted_mean, "10.15581079")
        self.assertStored(dl.q, "57.58350369")
        self.assertStored(dl.birge_ratio, "3.393626488")
        self.assertStored(dl.tau2, "0.04568831717")
        self.assertStored(dl.mu, "10.24341556")
        pm = consensus_value(PT_X, PT_U, method="PM")
        self.assertStored(pm.tau2, "0.06190607542")
        self.assertStored(pm.mu, "10.24617279")
        reml = consensus_value(PT_X, PT_U, method="REML")
        self.assertStored(reml.tau2, "0.0612155")

    def test_fx_06_pt_consensus_estimators_disagree_and_are_named(self) -> None:
        """FX-06-PT-CONSENSUS: the fits keep their estimator names."""
        fits = [consensus_value(PT_X, PT_U, method=m) for m in ("DL", "PM", "REML")]  # type: ignore[arg-type]
        self.assertEqual([f.method for f in fits], ["DL", "PM", "REML"])
        self.assertEqual({f.interval().method for f in fits}, {"DL", "PM", "REML"})
        self.assertEqual(len({round(f.tau2, 6) for f in fits}), 3)

    def test_fx_06_pt_consensus_paule_mandel_root(self) -> None:
        """FX-06-PT-CONSENSUS: the PM root satisfies Q(tau^2) = n - 1 to 1e-9."""
        pm = consensus_value(PT_X, PT_U, method="PM")
        w = [1.0 / (u * u + pm.tau2) for u in PT_U]
        mu = sum(a * b for a, b in zip(w, PT_X, strict=True)) / sum(w)
        q = sum(a * (b - mu) ** 2 for a, b in zip(w, PT_X, strict=True))
        self.assertAlmostEqual(q, len(PT_X) - 1, delta=1e-9)

    def test_fx_06_pt_consensus_reml_stationary_point(self) -> None:
        """FX-06-PT-CONSENSUS: central-difference gradient of the REML likelihood."""

        def restricted(tau2: float) -> float:
            """Return the restricted log-likelihood written out directly.

            Args:
                tau2: Between-laboratory variance.

            Returns:
                ``-(sum log s + log sum w + sum w (x - mu)^2) / 2``.

            References:
                [EQ-MEAS-ILC-001].

            """
            s = [u * u + tau2 for u in PT_U]
            w = [1.0 / v for v in s]
            mu = sum(a * b for a, b in zip(w, PT_X, strict=True)) / sum(w)
            q = sum(a * (b - mu) ** 2 for a, b in zip(w, PT_X, strict=True))
            return -0.5 * (sum(math.log(v) for v in s) + math.log(sum(w)) + q)

        tau2 = consensus_value(PT_X, PT_U, method="REML").tau2
        h = 1e-6
        gradient = (restricted(tau2 + h) - restricted(tau2 - h)) / (2 * h)
        self.assertLess(abs(gradient), 1e-5)
        self.assertLess(restricted(tau2 * 1.05), restricted(tau2))
        self.assertLess(restricted(tau2 * 0.95), restricted(tau2))

    def test_fx_06_pt_consensus_dl_moment_identity(self) -> None:
        """FX-06-PT-CONSENSUS: tau^2 = (Q - (n - 1)) / (S - sum w^2 / S)."""
        w = [1.0 / (u * u) for u in PT_U]
        s = sum(w)
        mean = sum(a * b for a, b in zip(w, PT_X, strict=True)) / s
        q = sum(a * (b - mean) ** 2 for a, b in zip(w, PT_X, strict=True))
        expected = (q - 5) / (s - sum(a * a for a in w) / s)
        dl = consensus_value(PT_X, PT_U, method="DL")
        self.assertAlmostEqual(dl.tau2, expected, delta=1e-12)
        self.assertAlmostEqual(dl.tau2_unconstrained, expected, delta=1e-12)

    def test_fx_06_pt_consensus_homogeneous_case_recovers_weighted_mean(self) -> None:
        """FX-06-PT-CONSENSUS: homogeneous results give tau = 0 for every estimator."""
        u = [0.1, 0.2, 0.15, 0.3, 0.12, 0.25, 0.18, 0.22]
        z = (0.3, -0.2, 0.1, 0.0, -0.4, 0.2, 0.1, -0.1)  # standardized offsets
        x = [10.0 + ui * zi for ui, zi in zip(u, z, strict=True)]
        for method in ("DL", "PM", "ML", "REML"):
            fit = consensus_value(x, u, method=method)  # type: ignore[arg-type]
            self.assertEqual(fit.tau2, 0.0, method)
            self.assertAlmostEqual(fit.mu, fit.weighted_mean, delta=1e-12, msg=method)
            self.assertAlmostEqual(fit.u_mu, fit.u_weighted_mean, delta=1e-12)
        self.assertTrue(consensus_value(x, u, method="DL").notes)
        self.assertLess(consensus_value(x, u, method="DL").tau2_unconstrained, 0.0)

    def test_fx_06_pt_consensus_scores(self) -> None:
        """FX-06-PT-CONSENSUS: z = 1.4, zeta = 2.59973, E_n = 1.29987 together."""
        s = proficiency_scores(10.48, 0.1, 10.2, 0.04, 0.2, coverage_factor=2.0)
        self.assertStored(s.z, "1.4")
        self.assertStored(s.zeta, "2.599734734")
        self.assertStored(s.e_n, "1.299867367")
        self.assertAlmostEqual(s.e_n, s.zeta / 2.0, delta=1e-15)
        self.assertTrue(s.z_within())
        self.assertFalse(s.uncertainty_covers())

    def test_fx_06_pt_consensus_covariance_correction(self) -> None:
        """FX-06-PT-CONSENSUS: an own-result consensus adds a covariance term."""
        fit = consensus_value(PT_X, PT_U, method="DL")
        i = 3
        cov = participant_covariance(fit, i)
        naive = proficiency_scores(PT_X[i], PT_U[i], fit.mu, fit.u_mu, 0.2)
        corrected = proficiency_scores(
            PT_X[i], PT_U[i], fit.mu, fit.u_mu, 0.2, covariance=cov
        )
        # direct variance of x_i - sum(w_j x_j) for independent x_j
        weights = fit.weights
        assert weights is not None
        variances = [u * u + fit.tau2 for u in PT_U]
        direct = sum(
            ((1.0 if j == i else 0.0) - weights[j]) ** 2 * variances[j]
            for j in range(6)
        )
        # u_i^2 of the participant replaces the extra tau^2 in the direct form
        direct_zeta_var = direct - fit.tau2
        self.assertAlmostEqual(
            (PT_X[i] - fit.mu) / corrected.zeta, math.sqrt(direct_zeta_var), delta=1e-9
        )
        self.assertNotAlmostEqual(naive.zeta, corrected.zeta, places=3)
        doe = degrees_of_equivalence(fit)[i]
        self.assertAlmostEqual(doe.standard_uncertainty**2, direct, delta=1e-9)

    def test_fx_06_pt_consensus_leave_one_out(self) -> None:
        """FX-06-PT-CONSENSUS: leave-one-out refits keep the estimator."""
        fits = leave_one_out(consensus_value(PT_X, PT_U, method="PM"))
        self.assertEqual(len(fits), 6)
        self.assertTrue(all(f.method == "PM" and f.size == 5 for f in fits))
        direct = consensus_value(PT_X[1:], PT_U[1:], method="PM")
        self.assertAlmostEqual(fits[0].mu, direct.mu, delta=1e-12)

    def test_fx_06_tn1900_e21_correlated_mle(self) -> None:
        """FX-06-TN1900-E21: ML with two correlated laboratory pairs."""
        fit = consensus_value(
            G_X, G_U, method="ML", lab_effect_correlations=G_CORRELATIONS
        )
        self.assertStored(fit.mu, "6.673812")
        self.assertStored(fit.tau, "0.0010215")
        self.assertStored(fit.u_mu, "0.000307")
        self.assertStored(fit.tau / median(G_U), "3.78")
        self.assertTrue(fit.correlated)

    def test_fx_06_tn1900_e21_uncorrelated_mle_and_dl(self) -> None:
        """FX-06-TN1900-E21: the fit without correlations, and DerSimonian-Laird."""
        fit = consensus_value(G_X, G_U, method="ML")
        self.assertStored(fit.mu, "6.67378")
        self.assertStored(fit.tau, "0.00102009")
        self.assertStored(fit.u_mu, "0.000299782")
        dl = consensus_value(G_X, G_U, method="DL")
        self.assertStored(dl.mu, "6.67379")
        self.assertStored(dl.tau, "0.000946691")
        self.assertStored(dl.u_mu, "0.00027933")

    def test_fx_06_tn1900_e21_weighted_mean_and_birge(self) -> None:
        """FX-06-TN1900-E21: weighted mean, its u, Birge ratio and the factor 6.27."""
        fit = consensus_value(G_X, G_U, method="FE")
        self.assertStored(fit.weighted_mean, "6.674077")
        self.assertStored(fit.u_weighted_mean, "4.94e-5")
        self.assertStored(fit.birge_ratio, "4.96")
        self.assertStored(0.00031 / fit.u_weighted_mean, "6.27")
        self.assertEqual(fit.tau2, 0.0)
        self.assertEqual(fit.method, "FE")

    def test_fx_06_tn1900_e21_wrong_pair_changes_the_answer(self) -> None:
        """FX-06-TN1900-E21: the correlation on HUST-05/HUST-07 (not in the data)."""
        only_first = consensus_value(
            G_X, G_U, method="ML", lab_effect_correlations={(0, 2): 0.351}
        )
        self.assertStored(only_first.mu, "6.67379")  # the note's one-pair fit
        self.assertStored(only_first.tau, "0.0010253")
        # HUST-07 is not a laboratory of the data: its index is out of range
        with self.assertRaises(ValueError):
            consensus_value(
                G_X, G_U, method="ML", lab_effect_correlations={(7, 14): 0.234}
            )

    def test_fx_06_tn1900_e23_tritium(self) -> None:
        """FX-06-TN1900-E23: DL consensus, tau, Q, I^2 and both standard errors."""
        fit = consensus_value(T_X, T_U, method="DL")
        self.assertStored(fit.mu, "4497.301")
        self.assertStored(fit.tau, "9.687")
        self.assertStored(fit.q, "18.55")
        self.assertStored(fit.i2, "0.3531")
        self.assertStored(fit.u_mu, "4.79")
        self.assertStored(fit.u_kh, "4.851")
        self.assertStored(uncertainty_degrees_of_freedom(T_U, robust=True), "8.33")
        iv = fit.interval(kind="knapp-hartung")
        self.assertEqual(iv.kind, "knapp-hartung")
        self.assertAlmostEqual(iv.standard_uncertainty, fit.u_kh, delta=1e-15)

    def test_fx_06_tn1900_e23_monte_carlo_finite_dof(self) -> None:
        """FX-06-TN1900-E23: redrawing u_j and tau gives u about 5 (6.1 at dof 1)."""
        fit = consensus_value(T_X, T_U, method="DL")
        eight = consensus_monte_carlo(fit, dof=8, replicates=15000, seed=1)
        one = consensus_monte_carlo(fit, dof=1, replicates=15000, seed=1)
        # Monte Carlo standard error of a standard deviation: u / sqrt(2 R)
        mcse = 5.0 / math.sqrt(2 * 15000)
        self.assertLess(abs(eight.u - 4.99), 6 * mcse + 0.02)
        self.assertLess(abs(one.u - 6.09), 8 * mcse + 0.1)
        self.assertGreater(eight.u, fit.u_kh)
        self.assertGreater(one.u, eight.u)
        self.assertEqual(eight.tau2_law, "searle")

    def test_fx_06_tn1900_e30_w_boson(self) -> None:
        """FX-06-TN1900-E30: DL consensus, tau, Knapp-Hartung u and the t interval."""
        fit = consensus_value(W_X, W_U, method="DL")
        self.assertStored(fit.mu, "80.37842")
        self.assertStored(fit.tau, "0.01903")
        self.assertStored(fit.tau2, "0.000362")
        self.assertStored(fit.u_kh, "0.01758")
        iv = fit.interval(kind="knapp-hartung")
        self.assertStored(iv.lower, "80.3332")
        self.assertStored(iv.upper, "80.4236")
        self.assertStored(uncertainty_degrees_of_freedom(W_U), "5.643")

    def test_fx_06_tn1900_e30_monte_carlo(self) -> None:
        """FX-06-TN1900-E30: lognormal tau^2 and chi-square u_j reproduce u."""
        fit = consensus_value(W_X, W_U, method="DL")
        mc = consensus_monte_carlo(
            fit, replicates=30000, seed=1, tau2_law="lognormal", tau2_se=0.00104
        )
        self.assertLess(abs(mc.u - 0.0177), 0.0006)
        self.assertLess(abs(mc.lower - 80.3435), 0.003)
        self.assertLess(abs(mc.upper - 80.4136), 0.003)

    def test_fx_06_tn1900_e30_variance_read_as_tau_hat(self) -> None:
        """FX-06-TN1900-E30: reading 0.019 as tau^2 gives u about 0.061, not 0.018."""
        fit = consensus_value(W_X, W_U, method="DL")
        wrong = dataclasses.replace(fit, tau2=0.019, tau=math.sqrt(0.019))
        mc = consensus_monte_carlo(
            wrong, replicates=30000, seed=1, tau2_law="lognormal", tau2_se=0.00104
        )
        self.assertLess(abs(mc.u - 0.0609), 0.003)

    def test_fx_06_tn1900_e10_pcb_dl_and_reml(self) -> None:
        """FX-06-TN1900-E10: DL u = 0.745 and REML u = 0.6514 with their intervals."""
        dl = consensus_value(PCB_X, PCB_U, method="DL")
        self.assertStored(dl.mu, "33.6")
        self.assertStored(dl.tau, "1.711")
        self.assertStored(dl.u_mu, "0.745")
        self.assertStored(dl.q, "68.215")
        self.assertStored(dl.interval().lower, "32.14")
        self.assertStored(dl.interval().upper, "35.061")
        self.assertStored(dl.tau / median(PCB_U), "3.14")
        reml = consensus_value(PCB_X, PCB_U, method="REML")
        self.assertStored(reml.mu, "33.589")
        self.assertStored(reml.tau, "1.468")
        self.assertStored(reml.u_mu, "0.6514")
        self.assertStored(reml.interval().lower, "32.312")
        self.assertStored(reml.interval().upper, "34.866")

    def test_fx_06_tn1900_e10_interval_belongs_to_its_estimator(self) -> None:
        """FX-06-TN1900-E10: the DL interval is not the printed REML interval."""
        dl = consensus_value(PCB_X, PCB_U, method="DL").interval()
        reml = consensus_value(PCB_X, PCB_U, method="REML").interval()
        self.assertEqual((dl.method, reml.method), ("DL", "REML"))
        self.assertGreater(abs(dl.lower - 32.312), 0.1)
        self.assertGreater(abs(dl.upper - 34.866), 0.1)

    def test_fx_06_tn1900_e12_tin_two_results(self) -> None:
        """FX-06-TN1900-E12: average, weighted average, nu* and the GUM interval."""
        c = combine_results(TIN_X, TIN_U, [24, 28])
        self.assertStored(c.average, "10.01123")
        self.assertStored(c.u_average, "0.007278")
        self.assertStored(c.weighted_average, "10.01062")
        self.assertStored(c.u_weighted_average, "0.007267")
        assert c.effective_dof is not None
        self.assertStored(c.effective_dof, "51.98")
        self.assertStored(c.lower, "9.99663")
        self.assertStored(c.upper, "10.0258")

    def test_fx_06_tn1900_e12_tin_dl_and_knapp_hartung(self) -> None:
        """FX-06-TN1900-E12: DL, tau^2, u_KH = 0.01116 and the t(1) interval."""
        fit = consensus_value(TIN_X, TIN_U, method="DL")
        self.assertStored(fit.mu, "10.01097")
        self.assertStored(fit.tau2, "0.0001431618")
        self.assertStored(fit.u_kh, "0.01116")
        iv = fit.interval(kind="knapp-hartung")
        self.assertStored(iv.lower, "9.86921")
        self.assertStored(iv.upper, "10.1527")
        self.assertAlmostEqual(iv.quantile, 12.706204736174689, delta=1e-9)
        # with two results the Knapp-Hartung factor is exactly 1
        self.assertAlmostEqual(fit.u_kh, fit.u_mu, delta=1e-14)
        self.assertTrue(any("unidentified" in n for n in fit.notes))
        # the interval is about ten times wider than the GUM interval
        c = combine_results(TIN_X, TIN_U, [24, 28])
        self.assertGreater((iv.upper - iv.lower) / (c.upper - c.lower), 9.0)

    def test_fx_06_tn1900_e12_tin_monte_carlo_with_t_inputs(self) -> None:
        """FX-06-TN1900-E12: scaled-t Monte Carlo of the average, u = 0.007279."""
        rng = random.Random(8)
        dofs = (24.0, 28.0)
        draws = []
        for _ in range(60000):
            total = 0.0
            for x, u, nu in zip(TIN_X, TIN_U, dofs, strict=True):
                t = rng.gauss(0, 1) / math.sqrt(rng.gammavariate(nu / 2, 2) / nu)
                total += x + u * t * math.sqrt((nu - 2) / nu)
            draws.append(total / 2.0)
        mean = sum(draws) / len(draws)
        sd = math.sqrt(sum((d - mean) ** 2 for d in draws) / len(draws))
        self.assertLess(abs(sd - 0.007279), 6 * 0.007279 / math.sqrt(2 * 60000))

    def test_fx_06_tn1900_e12_tin_bootstrap_as_described(self) -> None:
        """FX-06-TN1900-E12: the bootstrap as described gives 0.0113, not 0.01283."""
        fit = consensus_value(TIN_X, TIN_U, method="DL")
        mc = consensus_monte_carlo(
            fit,
            dof=[24, 28],
            replicates=30000,
            seed=1,
            tau2_law="lognormal",
            tau2_se=0.0003522682,
        )
        self.assertLess(abs(mc.u - 0.01128), 0.0005)
        self.assertLess(abs(mc.lower - 9.98909), 0.003)
        self.assertLess(abs(mc.upper - 10.0329), 0.003)
        self.assertLess(mc.u, 0.0125)  # the printed 0.01283 is not reproduced

    def test_invalid_consensus_inputs_are_refused(self) -> None:
        """Bad estimator names, uncertainties and correlations raise."""
        with self.assertRaises(ValueError):
            consensus_value(PT_X, PT_U, method="XX")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            consensus_value(PT_X, [0.0] + PT_U[1:])
        with self.assertRaises(ValueError):
            consensus_value(PT_X, PT_U, lab_effect_correlations={(0, 1): 1.0})
        with self.assertRaises(ValueError):
            consensus_value([1.0], [1.0])
        with self.assertRaises(ValueError):
            proficiency_scores(1.0, 0.1, 1.0, 0.1, 0.2, covariance=0.1)


if __name__ == "__main__":
    unittest.main()
