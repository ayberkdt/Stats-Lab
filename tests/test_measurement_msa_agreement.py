"""Tests for measurement system analysis and method agreement (ADR-0151).

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``); the fixture
ID is in the test name. Stored values are compared within half a unit of
their last digit.

References:
    [REF-SEARLE-CASELLA-MCCULLOCH-1992], [REF-NIST-SEMATECH-MPC],
    [REF-JCGM-100-2008, Annex H.5], [REF-POSSOLO-2015].

"""

from __future__ import annotations

import hashlib
import math
import random
import unittest
from collections.abc import Sequence
from pathlib import Path

from uncertis.measurement import (
    NestedReading,
    bland_altman,
    concordance_correlation,
    crossed_gauge_study,
    gauge_biases,
    nested_levels,
    one_way_components,
    one_way_from_summaries,
    pearson_correlation,
    two_way_components,
)
from uncertis.stats.distributions import StudentT

MPC61 = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "research"
    / "measurement-roadmap"
    / "data"
    / "external"
    / "nist"
    / "MPC61.DAT"
)

GRR = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]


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


def matmul_vec(m: Sequence[Sequence[float]], v: Sequence[float]) -> list[float]:
    """Return ``m v``.

    Args:
        m: Matrix as rows.
        v: Vector.

    Returns:
        The product.

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992]. No mathematical equation is
        evaluated beyond the matrix product.

    """
    return [math.fsum(a * b for a, b in zip(row, v, strict=True)) for row in m]


def averaging_projection(labels: Sequence[object]) -> list[list[float]]:
    """Return the orthogonal projection onto the indicator columns of ``labels``.

    Args:
        labels: Group label of every observation.

    Returns:
        ``Z (Z^T Z)^-1 Z^T``: entry ``1 / n_g`` where two observations share
        a group, else zero.

    References:
        [REF-SEARLE-CASELLA-MCCULLOCH-1992]. No mathematical equation is
        evaluated beyond the projection.

    """
    sizes: dict[object, int] = {}
    for g in labels:
        sizes[g] = sizes.get(g, 0) + 1
    return [[1.0 / sizes[a] if a == b else 0.0 for b in labels] for a in labels]


def read_mpc61() -> list[NestedReading]:
    """Read the resistivity check-standard study.

    Returns:
        One reading per run, wafer, probe and day.

    References:
        [REF-NIST-SEMATECH-MPC]. No mathematical equation is evaluated.

    """
    out = []
    for number, line in enumerate(MPC61.read_text(encoding="ascii").splitlines()):
        fields = line.split()
        if number < 50 or len(fields) != 9:
            continue
        run, wafer, probe = (int(float(v)) for v in fields[:3])
        out.append(NestedReading(run, wafer, probe, float(fields[7]), float(fields[8])))
    return out


class StoredMixin(unittest.TestCase):
    """Comparison of a computed value with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` agrees with ``text`` within half a unit.

        Args:
            actual: Computed value.
            text: Stored value as written.

        References:
            [REF-JCGM-100-2008, Section 7.2.6]. No mathematical equation is
            evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )


class CrossedGaugeStudyTests(StoredMixin):
    """Balanced part x operator x replicate studies."""

    def test_fx_06_grr_balanced_anova_table(self) -> None:
        """FX-06-GRR-BALANCED: sums of squares, degrees of freedom, mean squares."""
        s = crossed_gauge_study(GRR)
        ss = {
            "P": "51.40666667",
            "O": "0.6906666667",
            "PO": "0.09933333333",
            "E": "0.21",
        }
        ms = {
            "P": "12.85166667",
            "O": "0.3453333333",
            "PO": "0.01241666667",
            "E": "0.014",
        }
        for term in ss:
            self.assertStored(s.sums_of_squares[term], ss[term])
            self.assertStored(s.mean_squares[term], ms[term])
        self.assertEqual(s.degrees_of_freedom, {"P": 4, "O": 2, "PO": 8, "E": 15})

    def test_fx_06_grr_balanced_components_and_ratios(self) -> None:
        """FX-06-GRR-BALANCED: raw components, truncated GRR, %, %SV and ndc."""
        s = crossed_gauge_study(GRR)
        expected = {
            "repeatability": "0.014",
            "interaction": "-0.0007916666667",
            "operator": "0.03329166667",
            "part": "2.139875",
        }
        for name, text in expected.items():
            self.assertStored(s.components[name], text)
        self.assertEqual(s.negative_components, ("interaction",))
        self.assertIn("interaction", s.truncation)
        self.assertStored(s.grr_variance, "0.04729166667")
        self.assertStored(s.percent_contribution, "2.162234245")
        self.assertStored(s.percent_study_variation, "14.70453755")
        self.assertStored(s.distinct_categories(1.41), "9.484643359")
        self.assertTrue(
            math.isclose(
                s.precision_to_tolerance(2.0),
                6.0 * math.sqrt(s.grr_variance) / 2.0,
                rel_tol=1e-12,
            )
        )

    def test_fx_06_grr_balanced_by_explicit_projection_matrices(self) -> None:
        """FX-06-GRR-BALANCED: SS recomputed as y^T (H_A - H_B) y on the design."""
        y, part, op, cell = [], [], [], []
        for i, row in enumerate(GRR):
            for j, reps in enumerate(row):
                for v in reps:
                    y.append(v)
                    part.append(i)
                    op.append(j)
                    cell.append((i, j))
        n = len(y)
        h_mean = averaging_projection([0] * n)
        h_part = averaging_projection(part)
        h_op = averaging_projection(op)
        h_cell = averaging_projection(cell)
        fitted = {
            k: matmul_vec(h, y)
            for k, h in [("m", h_mean), ("p", h_part), ("o", h_op), ("c", h_cell)]
        }

        def ss(vec: Sequence[float]) -> float:
            return math.fsum(v * v for v in vec)

        m, p, o, c = fitted["m"], fitted["p"], fitted["o"], fitted["c"]
        s = crossed_gauge_study(GRR)
        projected = {
            "P": ss([a - b for a, b in zip(p, m, strict=True)]),
            "O": ss([a - b for a, b in zip(o, m, strict=True)]),
            "PO": ss(
                [cc - pp - oo + mm for cc, pp, oo, mm in zip(c, p, o, m, strict=True)]
            ),
            "E": ss([a - b for a, b in zip(y, c, strict=True)]),
        }
        for term, value in projected.items():
            self.assertTrue(math.isclose(s.sums_of_squares[term], value, rel_tol=1e-10))

    def test_fx_06_grr_balanced_invariant_to_label_order(self) -> None:
        """FX-06-GRR-BALANCED: permuting parts, operators, replicates: no change."""
        rng = random.Random(5)
        parts = list(range(5))
        ops = list(range(3))
        rng.shuffle(parts)
        rng.shuffle(ops)
        shuffled = [[list(reversed(GRR[i][j])) for j in ops] for i in parts]
        a, b = crossed_gauge_study(GRR), crossed_gauge_study(shuffled)
        for name in a.components:
            self.assertTrue(
                math.isclose(
                    a.components[name], b.components[name], rel_tol=1e-10, abs_tol=1e-15
                )
            )

    def test_fx_06_grr_balanced_common_operator_bias_leaves_repeatability(self) -> None:
        """FX-06-GRR-BALANCED: an operator offset raises the operator term only."""
        biased = [
            [[v + (0.5 if j == 2 else 0.0) for v in reps] for j, reps in enumerate(row)]
            for row in GRR
        ]
        a, b = crossed_gauge_study(GRR), crossed_gauge_study(biased)
        self.assertTrue(
            math.isclose(
                a.components["repeatability"],
                b.components["repeatability"],
                rel_tol=1e-10,
            )
        )
        self.assertTrue(
            math.isclose(
                a.components["interaction"], b.components["interaction"], rel_tol=1e-9
            )
        )
        self.assertGreater(b.components["operator"], a.components["operator"])

    def test_unbalanced_study_is_refused(self) -> None:
        """A missing replicate is an error, not a silent imputation."""
        ragged = [list(map(list, row)) for row in GRR]
        ragged[0][0] = [10.1]
        with self.assertRaises(ValueError):
            crossed_gauge_study(ragged)


class NestedAndOneWayTests(StoredMixin):
    """One-way and nested layouts."""

    def test_fx_06_gum_h5_both_evaluations_and_the_f_test(self) -> None:
        """FX-06-GUM-H5: F 2.262 vs 2.124, 2.452; u 13.32 (49 dof) or 18.05 (9 dof)."""
        means = [
            10.000172,
            10.000116,
            10.000013,
            10.000144,
            10.000106,
            10.000031,
            10.00006,
            10.000125,
            10.000163,
            10.000041,
        ]
        sds_uv = [60.0, 77.0, 111.0, 101.0, 67.0, 93.0, 80.0, 73.0, 88.0, 86.0]
        r = one_way_from_summaries(means, [s * 1e-6 for s in sds_uv], 5)
        self.assertStored(r.grand_mean, "10.0000971")
        self.assertStored(math.sqrt(r.between_mean_square) * 1e6, "127.7")
        self.assertStored(math.sqrt(r.within_mean_square) * 1e6, "84.89")
        self.assertStored(r.f_statistic, "2.262")
        self.assertStored(r.critical_value(0.95), "2.124")
        self.assertStored(r.critical_value(0.975), "2.452")
        self.assertStored(r.u_mean_pooled * 1e6, "13.32")
        self.assertEqual(r.u_mean_pooled_dof, 49)
        self.assertStored(math.sqrt(r.between_variance) * 1e6, "42.64")
        self.assertStored(r.u_mean_between * 1e6, "18.05")
        self.assertEqual(r.u_mean_between_dof, 9)
        self.assertLess(r.p_value, 0.05)
        self.assertGreater(r.p_value, 0.025)

    def test_fx_06_gum5_ex12_negative_between_bottle_component_is_reported(
        self,
    ) -> None:
        """FX-06-GUM5-EX12: MS_between below MS_within, tau^2 = -3.311e-08 raw."""
        data = [
            [0.424577, 0.425167, 0.425379, 0.424522, 0.424805],
            [0.425572, 0.425411, 0.423638, 0.425301, 0.424527],
            [0.424152, 0.425517, 0.425638, 0.424207, 0.425135],
            [0.42632, 0.424672, 0.425211, 0.425533, 0.425864],
            [0.424855, 0.425079, 0.425413, 0.424729, 0.424725],
            [0.425104, 0.424773, 0.426424, 0.424266, 0.424632],
            [0.42575, 0.424917, 0.424779, 0.425086, 0.425318],
            [0.425547, 0.426483, 0.424631, 0.425968, 0.42462],
            [0.426326, 0.424646, 0.425205, 0.426302, 0.42502],
            [0.425968, 0.424069, 0.425988, 0.425489, 0.423936],
        ]
        r = one_way_components(data)
        self.assertStored(
            r.between_mean_square * r.between_degrees_of_freedom, "2.924e-06"
        )
        self.assertStored(r.between_mean_square, "3.249e-07")
        self.assertStored(
            r.within_mean_square * r.within_degrees_of_freedom, "1.962e-05"
        )
        self.assertStored(r.within_mean_square, "4.904e-07")
        self.assertStored(r.between_variance, "-3.311e-08")

    def test_fx_06_tn1900_e28_two_way_without_replication(self) -> None:
        """FX-06-TN1900-E28: MS 0.005887 and 0.0004266; tau 0.03017, sigma 0.02065."""
        table = [
            [0.02019569, -0.03183248, 0.02024823],
            [0.05340336, 0.00976185, 0.05467029],
            [0.0520385, 0.01599646, 0.0556663],
            [0.04773201, 0.01470489, 0.06270221],
            [0.02748393, -0.00244948, 0.06102522],
            [-0.03315584, -0.06014852, 0.06543755],
        ]
        r = two_way_components(table)
        self.assertStored(r.column_mean_square, "0.005887")
        self.assertStored(r.residual_mean_square, "0.0004266")
        self.assertStored(r.column_sd, "0.03017")
        self.assertStored(r.residual_sd, "0.02065")

    def test_fx_06_nist_nested_levels_and_probe_biases(self) -> None:
        """FX-06-NIST-NESTED: levels 1-3 and the ten probe-2362 biases (MPC61.DAT)."""
        digest = hashlib.sha256(MPC61.read_bytes()).hexdigest()
        self.assertEqual(
            digest, "2ab7c750254435982b166a7005c767d1c509ae7e220221302e3b82f5c0d40bb9"
        )
        readings = read_mpc61()
        probe = [rd for rd in readings if rd.gauge == 2362]
        self.assertEqual(len(probe), 60)
        lv = nested_levels(probe, repetitions=6)
        self.assertStored(lv.level1[1], "0.06751")
        self.assertStored(lv.level1[2], "0.07786")
        self.assertStored(lv.level1["pooled"], "0.07287")
        self.assertEqual(lv.level1_dof, 300)
        self.assertStored(lv.level2[1], "0.03334")
        self.assertStored(lv.level2[2], "0.03879")
        self.assertStored(lv.level2["pooled"], "0.03617")
        self.assertEqual(lv.level2_dof, 50)
        self.assertStored(lv.level3, "0.01965")
        self.assertEqual(lv.level3_dof, 5)
        biases = gauge_biases(readings, 2362)
        expected = {
            (138, 1): "-0.0372", (138, 2): "-0.0508",
            (139, 1): "-0.0094", (139, 2): "-0.0657",
            (140, 1): "-0.0261", (140, 2): "-0.0398",
            (141, 1): "-0.0252", (141, 2): "-0.0534",
            (142, 1): "-0.0383", (142, 2): "-0.0469",
        }  # fmt: skip
        for key, text in expected.items():
            self.assertStored(biases[key], text)

    def test_fx_06_nist_nested_printed_level1_is_not_reproduced(self) -> None:
        """FX-06-NIST-NESTED: printed 0.0658, 0.0758, 0.071 are an open discrepancy."""
        probe = [rd for rd in read_mpc61() if rd.gauge == 2362]
        lv = nested_levels(probe, repetitions=6)
        for computed, printed in (
            (lv.level1[1], "0.0658"),
            (lv.level1[2], "0.0758"),
            (lv.level1["pooled"], "0.071"),
        ):
            self.assertGreater(abs(computed - float(printed)), half_unit(printed))

    def test_mixed_gauges_are_refused(self) -> None:
        """Levels are per gauge; mixing probes is an error."""
        with self.assertRaises(ValueError):
            nested_levels(read_mpc61(), repetitions=6)


class AgreementTests(StoredMixin):
    """Bland-Altman analysis and concordance."""

    def test_fx_06_ccc_bias_correlation_is_not_agreement(self) -> None:
        """FX-06-CCC-BIAS: Pearson 1, concordance 0.7391304348, bias 1, sd 0."""
        x = [10.0, 12.0, 9.5, 11.0, 13.0, 10.5]
        y = [v + 1.0 for v in x]
        self.assertStored(pearson_correlation(x, y), "1.0")
        self.assertStored(concordance_correlation(x, y), "0.7391304348")
        self.assertStored(concordance_correlation(x, x), "1.0")
        ba = bland_altman(y, x)
        self.assertStored(ba.mean_difference, "1.0")
        self.assertStored(ba.sd_difference, "0.0")
        n = len(x)
        mx = sum(x) / n
        sx2 = sum((v - mx) ** 2 for v in x) / n
        self.assertTrue(
            math.isclose(
                concordance_correlation(x, y), 2 * sx2 / (2 * sx2 + 1.0), rel_tol=1e-12
            )
        )

    def test_fx_06_tn1900_e31_milk_fat_trend_and_conversion(self) -> None:
        """FX-06-TN1900-E31: r 0.9981, bias -0.000222, slope -0.02827, conversion."""
        trig = [
            0.96,
            1.16,
            0.97,
            1.01,
            1.25,
            1.22,
            1.46,
            1.66,
            1.75,
            1.72,
            1.67,
            1.67,
            1.93,
            1.99,
            2.01,
            2.28,
            2.15,
            2.29,
            2.45,
            2.4,
            2.79,
            2.77,
            2.64,
            2.73,
            2.67,
            2.61,
            3.01,
            2.93,
            3.18,
            3.18,
            3.19,
            3.12,
            3.33,
            3.51,
            3.66,
            3.95,
            4.2,
            4.05,
            4.3,
            4.74,
            4.71,
            4.71,
            4.74,
            5.23,
            6.21,
        ]
        gerber = [
            0.85,
            1.0,
            1.0,
            1.0,
            1.2,
            1.2,
            1.38,
            1.65,
            1.68,
            1.7,
            1.7,
            1.7,
            1.88,
            2.0,
            2.05,
            2.17,
            2.2,
            2.28,
            2.43,
            2.55,
            2.6,
            2.65,
            2.67,
            2.7,
            2.7,
            2.7,
            3.0,
            3.02,
            3.03,
            3.11,
            3.15,
            3.15,
            3.4,
            3.42,
            3.62,
            3.95,
            4.27,
            4.3,
            4.35,
            4.75,
            4.79,
            4.8,
            4.8,
            5.42,
            6.2,
        ]
        self.assertStored(pearson_correlation(trig, gerber), "0.9981")
        ba = bland_altman(trig, gerber, multiplier=2.0)
        self.assertStored(ba.mean_difference, "-0.000222")
        self.assertStored(ba.limits[0], "-0.1748")
        self.assertStored(ba.limits[1], "0.1744")
        self.assertStored(ba.p_value, "0.986")
        self.assertStored(ba.trend_slope, "-0.02827")
        self.assertStored(ba.trend_intercept, "0.07904")
        c0, c1, s = ba.conversion()
        self.assertStored(c0, "0.07794")
        self.assertStored(c1, "0.9721")
        self.assertStored(s, "0.07921")
        self.assertEqual(ba.multiplier, 2.0)
        self.assertLess(ba.bias_interval[0], 0.0)
        self.assertGreater(ba.bias_interval[1], 0.0)
        # At the 5 % level the trend is significant and the mean difference is not.
        critical = StudentT(ba.n - 2).quantile(0.975)
        self.assertGreater(abs(ba.trend_slope) / ba.trend_slope_se, critical)
        self.assertGreater(ba.p_value, 0.05)

    def test_bland_altman_needs_three_pairs(self) -> None:
        """Two pairs leave no residual degree of freedom for the trend."""
        with self.assertRaises(ValueError):
            bland_altman([1.0, 2.0], [1.1, 2.1])


if __name__ == "__main__":
    unittest.main()
