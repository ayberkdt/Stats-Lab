"""Tests for two-level factorial, screening and response-surface designs.

Every number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``), whose ID is in
the test name. Values stored in the fixture file are compared within half a
unit of their last stored digit; analytic identities (orthogonality, alias
words, point counts) are checked exactly or by enumeration.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement.design import (
    Factor,
    box_behnken,
    central_composite,
    check_estimability,
    decode_rows,
    definitive_screening,
    effect_column,
    foldover,
    fractional_factorial,
    full_factorial,
    lenth_test,
    multiply_words,
    paley_conference_matrix,
    plackett_burman_12,
    randomize_rows,
    two_level_effects,
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal as stored.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def dot(u: Sequence[float], v: Sequence[float]) -> float:
    """Return the inner product of two equal-length sequences.

    Args:
        u: First sequence.
        v: Second sequence.

    Returns:
        ``sum u_i v_i``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return math.fsum(a * b for a, b in zip(u, v, strict=True))


class StoredMixin(unittest.TestCase):
    """Assertion against a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` matches ``text`` to its last stored digit.

        Args:
            actual: Computed value.
            text: Stored value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), f"{actual} vs {text}"
        )


class FactorialTests(StoredMixin):
    """Full and fractional two-level factorials."""

    def test_full_factorial_is_orthogonal_in_the_full_coded_basis(self) -> None:
        """A 2^3 design has a diagonal X^T X for all eight effect columns."""
        rows = full_factorial(3)
        words = ["I"] + [
            "".join(c) for r in range(1, 4) for c in itertools.combinations("ABC", r)
        ]
        cols = [effect_column(rows, w, "ABC") for w in words]
        for i, j in itertools.combinations_with_replacement(range(8), 2):
            self.assertEqual(dot(cols[i], cols[j]), 8.0 if i == j else 0.0)

    def test_half_fraction_of_2_3_with_c_equal_ab(self) -> None:
        """2^(3-1) with C = AB: I = ABC, A = BC, B = AC, C = AB."""
        d = fractional_factorial(2, {"C": "AB"})
        self.assertEqual(d.defining_relation(), "I = ABC")
        self.assertEqual(d.aliases("A"), ("+BC",))
        self.assertEqual(d.aliases("B"), ("+AC",))
        self.assertEqual(d.aliases("C"), ("+AB",))
        self.assertEqual(d.resolution, 3)

    def test_fx_07_frac_2_4_1_defining_relation_and_aliases(self) -> None:
        """FX-07-FRAC-2-4-1: D = ABC gives I = ABCD, resolution 4."""
        d = fractional_factorial(3, {"D": "ABC"})
        self.assertEqual(d.defining_relation(), "I = ABCD")
        self.assertEqual(d.resolution, 4)
        expected = {
            "A": "BCD", "B": "ACD", "C": "ABD", "D": "ABC",
            "AB": "CD", "AC": "BD", "AD": "BC",
        }  # fmt: skip
        for effect, alias in expected.items():
            self.assertEqual(d.aliases(effect), ("+" + alias,))
        self.assertIn(("AB", "CD"), d.alias_sets(2))

    def test_fx_07_frac_2_4_1_enumeration_agrees_with_gf2_algebra(self) -> None:
        """FX-07-FRAC-2-4-1: every alias pair has identical columns on the runs."""
        d = fractional_factorial(3, {"D": "ABC"})
        for order in range(1, 5):
            for combo in itertools.combinations("ABCD", order):
                word = "".join(combo)
                for signed in d.aliases(word):
                    sign = 1.0 if signed[0] == "+" else -1.0
                    other = signed[1:]
                    a = effect_column(d.rows, word, d.factors)
                    b = (
                        effect_column(d.rows, other, d.factors)
                        if other != "I"
                        else (1.0,) * 8
                    )
                    self.assertEqual(a, tuple(sign * v for v in b))

    def test_fx_07_frac_2_4_1_analysis_refuses_aliased_terms(self) -> None:
        """FX-07-FRAC-2-4-1: AB and CD cannot be estimated separately."""
        d = fractional_factorial(3, {"D": "ABC"})
        y = [float(i) for i in range(8)]
        with self.assertRaises(ValueError):
            two_level_effects(d.rows, y, d.factors, ["A", "AB", "CD"])

    def test_negative_generator_and_word_length_pattern(self) -> None:
        """A negative generator flips the sign; two generators span three words."""
        d = fractional_factorial(3, {"D": "-ABC"})
        self.assertEqual(d.defining_words, ("-ABCD",))
        d2 = fractional_factorial(4, {"E": "ABC", "F": "BCD"})
        self.assertEqual(d2.defining_relation(), "I = ABCE = ADEF = BCDF")
        self.assertEqual(d2.word_length_pattern, (0, 3, 0, 0))
        self.assertEqual(multiply_words("ABCE", "BCDF"), "ADEF")

    def test_full_foldover_separates_main_effects_from_two_factor_interactions(
        self,
    ) -> None:
        """Folding a resolution III fraction de-aliases main effects."""
        d = fractional_factorial(2, {"C": "AB"})
        rows = foldover(d.rows)
        a = effect_column(rows, "A", "ABC")
        bc = effect_column(rows, "BC", "ABC")
        self.assertEqual(dot(a, bc), 0.0)

    def test_main_effects_only_reading_misattributes_an_interaction(self) -> None:
        """A planted AB interaction appears as C in the C = AB half fraction."""
        d = fractional_factorial(2, {"C": "AB"})
        y = [2.0 * r[0] * r[1] for r in d.rows]
        fit = two_level_effects(d.rows, y, d.factors, ["A", "B", "C"])
        self.assertEqual(fit.effects["C"], 4.0)
        self.assertEqual(fit.effects["A"], 0.0)

    def test_fx_07_nist_eddy_coefficients_effects_and_residual_sd(self) -> None:
        """FX-07-NIST-EDDY: eight coefficients, effects and the residual SD sequence."""
        y = [1.7, 4.57, 0.55, 3.39, 1.51, 4.59, 0.67, 4.29]
        fit = two_level_effects(full_factorial(3), y, "ABC")
        coefficients = {
            "I": "2.65875", "A": "1.55125", "B": "-0.43375", "C": "0.10625",
            "AB": "0.06375", "AC": "0.12375", "BC": "0.14875", "ABC": "0.07125",
        }  # fmt: skip
        for term, text in coefficients.items():
            self.assertStored(fit.coefficients[term], text)
        effects = {
            "A": "3.1025", "B": "-0.8675", "C": "0.2125", "AB": "0.1275",
            "AC": "0.2475", "BC": "0.2975", "ABC": "0.1425",
        }  # fmt: skip
        for term, text in effects.items():
            self.assertStored(fit.effects[term], text)
        sequence = [
            "1.74106",
            "0.572724",
            "0.30429",
            "0.267371",
            "0.233408",
            "0.191213",
            "0.180312",
        ]
        self.assertEqual(len(fit.residual_sd_sequence), len(sequence))
        for actual, text in zip(fit.residual_sd_sequence, sequence, strict=True):
            self.assertStored(actual, text)
        x1 = Factor("turns", 90.0, 180.0)
        self.assertEqual(decode_rows(full_factorial(1), [x1]), ((90.0,), (180.0,)))
        self.assertEqual(x1.encode(135.0), 0.0)


class ScreeningTests(StoredMixin):
    """Plackett-Burman and definitive screening designs."""

    def test_fx_07_pb12_orthogonal_with_partial_aliasing(self) -> None:
        """FX-07-PB12: X^T X = 12 I; interactions correlate +-1/3 with main effects."""
        rows = plackett_burman_12()
        self.assertEqual(len(rows), 12)
        cols = [[r[j] for r in rows] for j in range(11)]
        for i, j in itertools.combinations_with_replacement(range(11), 2):
            self.assertEqual(dot(cols[i], cols[j]), 12.0 if i == j else 0.0)
        ab = [a * b for a, b in zip(cols[0], cols[1], strict=True)]
        correlations = {round(dot(ab, cols[j]) / 12.0, 6) for j in range(2, 11)}
        self.assertEqual(correlations, {-0.333333, 0.333333})

    def test_fx_07_dsd_6_matches_the_fixture_design(self) -> None:
        """FX-07-DSD-6: 13 runs, C^T C = 5 I, fixture rows, three orthogonalities."""
        c = paley_conference_matrix(6)
        for i, j in itertools.combinations_with_replacement(range(6), 2):
            self.assertEqual(sum(r[i] * r[j] for r in c), 5 if i == j else 0)
        rows = definitive_screening(6)
        expected = [
            [0, 1, 1, 1, 1, 1], [1, 0, 1, -1, -1, 1], [1, 1, 0, 1, -1, -1],
            [1, -1, 1, 0, 1, -1], [1, -1, -1, 1, 0, 1], [1, 1, -1, -1, 1, 0],
            [0, -1, -1, -1, -1, -1], [-1, 0, -1, 1, 1, -1], [-1, -1, 0, -1, 1, 1],
            [-1, 1, -1, 0, -1, 1], [-1, 1, 1, -1, 0, -1], [-1, -1, 1, 1, -1, 0],
            [0, 0, 0, 0, 0, 0],
        ]  # fmt: skip
        self.assertEqual([list(map(int, r)) for r in rows], expected)

    def test_fx_07_dsd_6_orthogonality_for_every_supported_order(self) -> None:
        """FX-07-DSD-6: the three orthogonalities hold for m = 6, 14 and 18."""
        for m in (6, 14, 18):
            rows = definitive_screening(m)
            main = [[r[j] for r in rows] for j in range(m)]
            quad = [[v * v for v in col] for col in main]
            inter = [
                [a * b for a, b in zip(main[i], main[j], strict=True)]
                for i, j in itertools.combinations(range(m), 2)
            ]
            with self.subTest(m=m):
                for i, j in itertools.combinations(range(m), 2):
                    self.assertEqual(dot(main[i], main[j]), 0.0)
                for col in main:
                    self.assertTrue(all(dot(col, q) == 0.0 for q in quad))
                    self.assertTrue(all(dot(col, t) == 0.0 for t in inter))
        with self.assertRaises(ValueError):
            definitive_screening(8)

    def test_fx_07_lenth_two_planted_effects(self) -> None:
        """FX-07-LENTH: s0, PSE, df, ME, SME, gamma; only planted effects are active."""
        c = [
            21.5,
            -9.8,
            1.2,
            -0.6,
            0.9,
            1.5,
            -1.1,
            0.4,
            -0.3,
            0.8,
            -1.4,
            0.2,
            0.7,
            -0.5,
            1.0,
        ]
        r = lenth_test(c)
        self.assertStored(r.s0, "1.35")
        self.assertStored(r.pse, "1.2")
        self.assertStored(r.dof, "5.0")
        self.assertStored(r.margin_of_error, "3.084698203")
        self.assertStored(r.simultaneous_margin_of_error, "6.262381514")
        self.assertStored(r.gamma, "0.9982931435")
        self.assertEqual(r.active, (0, 1))

    def test_fx_07_lenth_loses_power_without_sparsity(self) -> None:
        """FX-07-LENTH: with eight of 15 contrasts active at size 5, fewer are found."""
        rng = random.Random(3)
        c = [5.0 + rng.gauss(0, 0.3) for _ in range(8)] + [
            rng.gauss(0, 0.3) for _ in range(7)
        ]
        r = lenth_test(c)
        self.assertLess(len(r.active), 8)


class ResponseSurfaceTests(StoredMixin):
    """Central composite and Box-Behnken designs."""

    def test_fx_07_ccd_bbd_point_counts_and_alpha(self) -> None:
        """FX-07-CCD-BBD: 8 factorial, 6 axial, alpha 1.681792831, 12 BBD edge runs."""
        ccd = central_composite(3, center_points=0)
        self.assertEqual(len(ccd), 14)
        axial = ccd[8:]
        self.assertEqual(len(axial), 6)
        self.assertStored(max(max(abs(v) for v in r) for r in axial), "1.681792831")
        self.assertTrue(math.isclose(abs(axial[0][0]), 8.0**0.25, rel_tol=1e-12))
        face = central_composite(3, alpha="face", center_points=2)
        self.assertEqual(max(abs(v) for r in face for v in r), 1.0)
        self.assertEqual(len(face), 16)
        bbd = box_behnken(3, center_points=3)
        self.assertEqual(len(bbd) - 3, 12)
        self.assertTrue(all(sum(v != 0.0 for v in r) == 2 for r in bbd[:12]))

    def test_rotatable_ccd_has_equal_prediction_moments(self) -> None:
        """Rotatability: the fourth moment sum x_i^4 equals 3 sum x_i^2 x_j^2."""
        ccd = central_composite(3, center_points=0)
        m4 = math.fsum(r[0] ** 4 for r in ccd)
        m22 = math.fsum(r[0] ** 2 * r[1] ** 2 for r in ccd)
        self.assertTrue(math.isclose(m4, 3.0 * m22, rel_tol=1e-12))


class BlockingTests(unittest.TestCase):
    """Estimability and seeded randomization."""

    def test_treatment_confounded_with_day_is_not_estimable(self) -> None:
        """All treated runs on day 2: the day column duplicates the treatment column."""
        treatment = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        day2 = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
        report = check_estimability(
            {"mean": [1.0] * 6, "treatment": treatment, "day2": day2}
        )
        self.assertFalse(report.estimable)
        self.assertEqual(report.dependent, ("day2",))
        crossed = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        ok = check_estimability(
            {"mean": [1.0] * 6, "treatment": treatment, "day2": crossed}
        )
        self.assertTrue(ok.estimable)

    def test_randomized_rows_are_a_reproducible_permutation(self) -> None:
        """The same seed gives the same order; the rows are a permutation."""
        rows = full_factorial(3)
        order, shuffled = randomize_rows(rows, seed=4)
        self.assertEqual(sorted(order), list(range(8)))
        self.assertEqual(randomize_rows(rows, seed=4), (order, shuffled))
        self.assertEqual(sorted(shuffled), sorted(rows))
        with self.assertRaises(TypeError):
            randomize_rows(rows, None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
