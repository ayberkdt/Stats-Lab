"""Tests for sonoluminescent parity, fold-over aliasing and inter-block information.

The roadmap names no fixture for these tools, so no ``FX-`` identifier is
used. The oracles are

* the printed numbers of NIST/SEMATECH e-Handbook section 5.6.2 (pages
  pri621 to pri62a, read from text extractions) and the 16 data rows of
  ``INN.DAT`` (https://www.itl.nist.gov/div898/handbook/datasets/INN.DAT,
  SHA-256 1ae4064cf6fcf7774498b06737f62a8368a9cd17be34c1dfad06f1269bad1db2,
  a US government work), compared at half a unit of the printed digit and
  with every non-reproduction asserted as such;
* hand-derived alias structures of small fractions (a ``2^(3-1)`` and a
  ``2^(4-1)`` design);
* an exact rational generalized-least-squares solution of the random
  block-effect model, and the variances of the intra-block, inter-block and
  combined estimators recomputed from their formulas, with a seeded
  simulation as an independent check within four Monte Carlo standard
  errors (never an expected value).

References:
    [EQ-MEAS-DOE-040], [EQ-MEAS-DOE-041], [EQ-MEAS-DOE-042],
    [EQ-MEAS-DOE-043], [EQ-MEAS-DOE-044],
    [REF-NIST-SEMATECH-SONOLUMINESCENT].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement.design import (
    affine_plane_bibd,
    alias_effect_table,
    all_subsets_bibd,
    combined_contrast_variance,
    cyclic_bibd,
    empirical_alias_sets,
    foldover_aliasing,
    fractional_factorial,
    full_factorial,
    interblock_analysis,
    interblock_weights,
    nist_label,
    word_from_nist_label,
)

# Source: NIST/SEMATECH e-Handbook of Statistical Methods, section 5.6.2.1,
# data file INN.DAT (SHA-256 of the file 1ae4064c...bad1db2). Columns: Y, then
# X1 .. X7 (design 5 = 234, 6 = 134, 7 = 123), Yates order.
INN = """
 80.6 -1 -1 -1 -1 -1 -1 -1
 66.1  1 -1 -1 -1 -1  1  1
 59.1 -1  1 -1 -1  1 -1  1
 68.9  1  1 -1 -1  1  1 -1
 75.1 -1 -1  1 -1  1  1  1
373.8  1 -1  1 -1  1 -1 -1
 66.8 -1  1  1 -1 -1  1 -1
 79.6  1  1  1 -1 -1 -1  1
114.3 -1 -1 -1  1  1  1 -1
 84.1  1 -1 -1  1  1 -1  1
 68.4 -1  1 -1  1 -1  1  1
 88.1  1  1 -1  1 -1 -1 -1
 78.1 -1 -1  1  1 -1 -1  1
327.2  1 -1  1  1 -1  1 -1
 77.6 -1  1  1  1  1 -1 -1
 61.9  1  1  1  1  1  1  1
"""
RESPONSE = tuple(float(line.split()[0]) for line in INN.strip().splitlines())
FACTORS = tuple(
    tuple(float(v) for v in line.split()[1:]) for line in INN.strip().splitlines()
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class PrintedValueMixin(unittest.TestCase):
    """Assertions against printed decimals, with the boundary case named."""

    def within_print(self, actual: float, text: str) -> bool:
        """Return whether ``actual`` rounds to the printed decimal.

        A difference of exactly half a unit (a tie in decimal rounding) counts
        as reproduced, with a slack of ``1e-9`` for floating point.

        Args:
            actual: Computed value.
            text: Printed value.

        Returns:
            ``True`` when ``|actual - printed| <= half unit``.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        return abs(actual - float(text)) <= half_unit(text) + 1e-9

    def assertPrinted(self, actual: float, text: str) -> None:
        """Assert that ``actual`` reproduces the printed decimal.

        Args:
            actual: Computed value.
            text: Printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertTrue(self.within_print(actual, text), msg=f"{actual} vs {text}")


def labelled(table_row: object) -> frozenset[str]:
    """Return the handbook labels of an alias-set row as a set.

    Args:
        table_row: A row of the alias-effect table.

    Returns:
        The labels, for example ``{"13", "27", "46"}``.

    References:
        [EQ-MEAS-DOE-040]. No mathematical equation is evaluated.

    """
    return frozenset(table_row.labels())  # type: ignore[attr-defined]


def sonoluminescent_design():
    """Return the ``2^(7-3)`` fraction with ``E = BCD``, ``F = ACD``, ``G = ABC``.

    Returns:
        The fraction in the library's letters (``A`` .. ``G`` are ``X1`` ..
        ``X7``).

    References:
        [EQ-MEAS-DOE-040], [REF-NIST-SEMATECH-SONOLUMINESCENT].

    """
    return fractional_factorial(4, {"E": "BCD", "F": "ACD", "G": "ABC"})


class LabelTests(unittest.TestCase):
    """Handbook numbering of effect words."""

    def test_nist_labels_round_trip(self) -> None:
        """``BG`` is ``27`` and every word survives a round trip."""
        self.assertEqual(nist_label("BG"), "27")
        self.assertEqual(nist_label("GB"), "27")
        self.assertEqual(nist_label("I"), "I")
        self.assertEqual(word_from_nist_label("27"), "BG")
        self.assertEqual(word_from_nist_label("72"), "BG")
        self.assertEqual(word_from_nist_label("I"), "I")
        for word in ("A", "AC", "BCE", "ABCDEFG"):
            self.assertEqual(word_from_nist_label(nist_label(word)), word)

    def test_invalid_labels_are_refused(self) -> None:
        """Zero, repeats, letters and an empty label raise."""
        for bad in ("", "0", "10", "11", "1a", "x"):
            with self.assertRaises(ValueError):
                word_from_nist_label(bad)
        with self.assertRaises(ValueError):
            nist_label("ABCDEFGHJK")


class NistSonoluminescentTests(PrintedValueMixin):
    """Parity with NIST/SEMATECH section 5.6.2."""

    def test_nist_sonoluminescent_generators_and_data_columns(self) -> None:
        """Library rows equal INN.DAT and its columns obey 5 = 234, 6 = 134, 7 = 123."""
        design = sonoluminescent_design()
        self.assertEqual(design.rows, FACTORS)
        for row in FACTORS:
            x1, x2, x3, x4, x5, x6, x7 = row
            self.assertEqual(x5, x2 * x3 * x4)
            self.assertEqual(x6, x1 * x3 * x4)
            self.assertEqual(x7, x1 * x2 * x3)
        words = {nist_label(w.lstrip("+-")) for w in design.defining_words}
        self.assertEqual(
            words, {"1237", "1256", "1346", "1457", "2345", "2467", "3567"}
        )
        self.assertEqual(design.resolution, 4)
        self.assertTrue(all(w[0] == "+" for w in design.defining_words))

    def test_nist_sonoluminescent_printed_alias_sets(self) -> None:
        """The confounded sets printed on pri623, pri625, pri626 and pri628."""
        table = alias_effect_table(sonoluminescent_design(), RESPONSE)
        two_factor = {
            frozenset(w for w in row.labels() if len(w) == 2) for row in table.effects
        }
        printed = {
            frozenset({"13", "27", "46"}),
            frozenset({"23", "45", "17"}),
            frozenset({"12", "37", "56"}),
            frozenset({"34", "16", "25"}),
            frozenset({"14", "36", "57"}),
            frozenset({"24", "35", "67"}),
            frozenset({"15", "26", "47"}),
        }
        self.assertEqual(two_factor - {frozenset()}, printed)
        # Seven sets of three two-factor interactions: 21 in all.
        self.assertEqual(sum(len(s) for s in two_factor), 21)
        # Main effects are aliased with three-factor interactions only.
        for letter in "1234567":
            row = table.effects[table.rank_of(word_from_nist_label(letter))]
            self.assertEqual(
                {len(w) for w in row.labels()}, {1, 3}, msg=f"X{letter}: {row.labels()}"
            )
        # The seven three-factor interactions not in a main-effect set.
        last = [r for r in table.effects if all(len(w) == 3 for w in r.labels())]
        self.assertEqual(len(last), 1)
        self.assertEqual(len(last[0].words), 7)

    def test_nist_sonoluminescent_mean_and_effects(self) -> None:
        """Mean 110.6063 and the effects printed on pri626 and pri62a."""
        table = alias_effect_table(sonoluminescent_design(), RESPONSE)
        self.assertEqual(table.mean, 110.60625)  # exact: 1769.7 / 16
        self.assertPrinted(table.mean, "110.6063")
        e = {
            lab: table.effect_of(word_from_nist_label(lab))
            for lab in ("2", "7", "13", "1", "3", "23", "12", "34", "14", "6", "5", "4")
        }
        # Reproduced at the printed digit.
        self.assertPrinted(e["13"], "70.0125")  # pri626
        self.assertPrinted(e["7"], "-78.1")  # pri62a
        self.assertPrinted(e["1"], "66.2")
        self.assertPrinted(e["23"], "-63.5")
        self.assertPrinted(e["12"], "-59.6")
        self.assertPrinted(e["2"], "-78.6")
        self.assertPrinted(e["6"], "-9.0")  # pri622 "about -10"
        self.assertTrue(5.0 <= e["5"] <= 10.0)  # pri622 "between 5 and 10"
        self.assertLess(abs(e["4"]), 5.0)  # pri622 "less than 5"
        # Not reproduced: pri626 prints -78.6126 (the data give -78.6125,
        # exact in decimal arithmetic: -1257.8 / 16 ... one printed unit off).
        self.assertFalse(self.within_print(e["2"], "-78.6126"))
        self.assertAlmostEqual(e["2"] - float("-78.6126"), 1e-4, places=9)
        # pri62a prints X3 = 63.5; the data give 63.8125 (63.5 is the size of
        # the X2*X3 group, -63.4625).
        self.assertFalse(self.within_print(e["3"], "63.5"))
        self.assertPrinted(e["3"], "63.8")
        self.assertPrinted(table.effect_of("BC"), "-63.5")

    def test_nist_sonoluminescent_exact_decimal_arithmetic(self) -> None:
        """The effects are exact decimals: sum of signed responses over 8."""
        design = sonoluminescent_design()
        y = [Fraction(str(v)) for v in RESPONSE]
        self.assertEqual(sum(y) / 16, Fraction("110.60625"))
        columns = {"B": "-78.6125", "G": "-78.1125", "AC": "70.0125", "A": "66.2125"}
        for word, text in columns.items():
            col = [
                math.prod(row[design.factors.index(c)] for c in word)
                for row in design.rows
            ]
            exact = sum(Fraction(int(c)) * yi for c, yi in zip(col, y, strict=True)) / 8
            self.assertEqual(exact, Fraction(text))

    def test_nist_sonoluminescent_ranked_order_of_effects(self) -> None:
        """The 15 sets appear in the order printed on pri626."""
        table = alias_effect_table(sonoluminescent_design(), RESPONSE)
        printed_order = [
            "2", "7", "13", "1", "3", "23", "12", "34", "14", "6", "5",
            "124", "4", "24", "15",
        ]  # fmt: skip
        self.assertEqual(len(table.effects), 15)
        ranks = [table.rank_of(word_from_nist_label(lab)) for lab in printed_order]
        self.assertEqual(ranks, list(range(15)))
        sizes = [abs(r.effect) for r in table.effects]
        self.assertEqual(sizes, sorted(sizes, reverse=True))
        # "a clear dividing line between the first seven effects (all
        # |effect| > 50) and the last eight" (pri626).
        self.assertTrue(all(s > 50.0 for s in sizes[:7]))
        self.assertTrue(all(s < 20.0 for s in sizes[7:]))
        # pri627 says the upper cluster has |effect| > 60: X1*X2 (59.56)
        # is in that cluster but below 60.
        self.assertLess(sizes[6], 60.0)
        self.assertGreater(sizes[5], 60.0)

    def test_nist_sonoluminescent_prediction_equation_coefficients(self) -> None:
        """pri628 coefficients are half effects; the X1 X5 label is not the data's."""
        table = alias_effect_table(sonoluminescent_design(), RESPONSE)
        printed = [
            ("2", "-39.3063"),
            ("7", "-39.0563"),
            ("13", "35.00625"),
            ("1", "33.106245"),
            ("3", "31.90625"),
            ("15", "-31.7313"),
            ("12", "-29.781"),
        ]
        computed = {
            lab: table.effects[table.rank_of(word_from_nist_label(lab))].coefficient
            for lab, _ in printed
        }
        # Computed values: -39.30625, -39.05625, 35.00625, 33.10625,
        # 31.90625 and -29.78125; the X1X5 set has coefficient -0.28125.
        self.assertPrinted(computed["2"], "-39.3063")
        self.assertPrinted(computed["7"], "-39.0563")
        self.assertPrinted(computed["13"], "35.00625")
        self.assertPrinted(computed["3"], "31.90625")
        self.assertPrinted(computed["12"], "-29.781")
        # 33.106245 is printed to six decimals; the data give 33.10625,
        # five units of the last printed digit away (a single-precision
        # artefact of the source, not reproduced at the printed digit).
        self.assertFalse(self.within_print(computed["1"], "33.106245"))
        self.assertAlmostEqual(computed["1"] - 33.106245, 5e-6, places=9)
        self.assertPrinted(computed["1"], "33.10625")
        # The printed X1 X5 coefficient -31.7313 equals half the X2*X3
        # (= X4*X5 = X1*X7) effect, -63.4625 / 2 = -31.73125; X1*X5 itself
        # has effect -0.5625 and ranks last (pri626).
        self.assertPrinted(computed["15"], "-0.28125")
        self.assertFalse(self.within_print(computed["15"], "-31.7313"))
        self.assertPrinted(table.effect_of("BC") / 2.0, "-31.7313")
        self.assertPrinted(table.effect_of("AG") / 2.0, "-31.7313")
        self.assertPrinted(table.effect_of("DE") / 2.0, "-31.7313")
        self.assertEqual(table.rank_of(word_from_nist_label("15")), 14)

    def test_nist_sonoluminescent_cumulative_residual_sd(self) -> None:
        """Residual SD falls from about 95 (mean only) to about 17 (seven terms)."""
        design = sonoluminescent_design()
        table = alias_effect_table(design, RESPONSE)
        sd = table.residual_sd
        n = len(RESPONSE)
        mean = sum(RESPONSE) / n
        baseline = math.sqrt(sum((v - mean) ** 2 for v in RESPONSE) / (n - 1))
        self.assertAlmostEqual(sd[0], baseline, places=12)
        self.assertEqual(round(sd[0]), 95)
        self.assertEqual(round(sd[7]), 17)
        self.assertAlmostEqual(sd[0], 94.91078, places=5)
        self.assertAlmostEqual(sd[7], 16.81761, places=5)
        # Strictly decreasing, with the large drops in the first seven steps.
        self.assertTrue(all(a > b for a, b in zip(sd, sd[1:], strict=False)))
        drops = [a - b for a, b in zip(sd, sd[1:], strict=False)]
        self.assertTrue(all(d > 5.0 for d in drops[:7]))
        self.assertLess(drops[7], 5.0)
        # Independent route: RSS_j = sum y^2 - n mean^2 - n sum coef^2 by
        # orthogonality of the columns.
        total = sum(v * v for v in RESPONSE) - n * mean * mean
        coefs = [r.coefficient for r in table.effects]
        for j in range(8):
            rss = total - n * sum(c * c for c in coefs[:j])
            self.assertAlmostEqual(math.sqrt(rss / (n - 1 - j)), sd[j], places=9)
        # Independent route 2: residuals of the fitted seven-term model.
        terms = table.effects[:7]
        fitted = []
        for row in design.rows:
            value = table.mean
            for t in terms:
                col = math.prod(row[design.factors.index(c)] for c in t.words[0])
                value += t.coefficient * col
            fitted.append(value)
        rss = sum((a - b) ** 2 for a, b in zip(RESPONSE, fitted, strict=True))
        self.assertAlmostEqual(math.sqrt(rss / 8), sd[7], places=9)

    def test_nist_sonoluminescent_printed_equation_with_x1x5_label(self) -> None:
        """Taken literally, the printed equation does not fit; with X2*X3 it does."""
        design = sonoluminescent_design()
        printed = [
            (-39.3063, "B"), (-39.0563, "G"), (35.00625, "AC"),
            (33.106245, "A"), (31.90625, "C"), (-31.7313, "AE"),
            (-29.781, "AB"),
        ]  # fmt: skip

        def rss(terms: list[tuple[float, str]]) -> float:
            """Return the residual sum of squares of the printed equation.

            Args:
                terms: Coefficient and word of each term.

            Returns:
                The sum of squared residuals.

            References:
                [REF-NIST-SEMATECH-SONOLUMINESCENT]. No mathematical
                equation is evaluated.

            """
            total = 0.0
            for row, y in zip(design.rows, RESPONSE, strict=True):
                value = 110.6063
                for coef, word in terms:
                    value += coef * math.prod(
                        row[design.factors.index(c)] for c in word
                    )
                total += (y - value) ** 2
            return total

        literal = math.sqrt(rss(printed) / 8)
        relabelled = math.sqrt(
            rss([(c, "BC" if w == "AE" else w) for c, w in printed]) / 8
        )
        self.assertAlmostEqual(literal, 65.38065, places=4)
        self.assertAlmostEqual(relabelled, 16.81761, places=3)
        self.assertGreater(literal, 60.0)
        self.assertLess(relabelled, 17.0)

    def test_nist_sonoluminescent_input_validation(self) -> None:
        """One response per run, finite values and a non-empty order."""
        design = sonoluminescent_design()
        with self.assertRaises(ValueError):
            alias_effect_table(design, RESPONSE[:-1])
        with self.assertRaises(ValueError):
            alias_effect_table(design, [*RESPONSE[:-1], math.nan])
        with self.assertRaises(ValueError):
            alias_effect_table(design, RESPONSE, max_order=0)
        table = alias_effect_table(design, RESPONSE, max_order=1)
        self.assertEqual(len(table.effects), 7)
        with self.assertRaises(ValueError):
            table.rank_of("AB")


class FoldoverAliasingTests(unittest.TestCase):
    """Fold-over aliasing checked against a direct column comparison."""

    def test_foldover_of_resolution_iii_fraction_by_hand(self) -> None:
        """2^(3-1), C = AB: a full fold-over gives the 2^3 with block = ABC."""
        design = fractional_factorial(2, {"C": "AB"})
        result = foldover_aliasing(design, None, max_order=3)
        self.assertEqual(result.surviving_words, ())
        self.assertEqual(result.removed_words, ("ABC",))
        self.assertTrue(result.consistent)
        self.assertFalse(result.repeats_original_runs)
        self.assertEqual(set(result.augmented.rows), set(full_factorial(3)))
        self.assertIn(("ABC", "block"), result.empirical_sets)
        # Every other word is alone: the two-factor interactions are free.
        singles = [s for s in result.empirical_sets if len(s) == 1]
        self.assertEqual(len(singles), 7)

    def test_foldover_on_one_letter_by_hand(self) -> None:
        """2^(4-1), D = ABC, fold on A: ABCD has one reversed letter and goes."""
        design = fractional_factorial(3, {"D": "ABC"})
        result = foldover_aliasing(design, "A", max_order=4)
        self.assertEqual(result.surviving_words, ())
        self.assertEqual(result.removed_words, ("ABCD",))
        self.assertTrue(result.consistent)
        self.assertEqual(result.augmented.resolution, None)
        self.assertIn(("ABCD", "block"), result.empirical_sets)

    def test_foldover_keeps_words_with_an_even_number_of_reversed_letters(
        self,
    ) -> None:
        """2^(4-1): folding on A and B keeps ABCD; the block gets nothing."""
        design = fractional_factorial(3, {"D": "ABC"})
        result = foldover_aliasing(design, "AB", max_order=4)
        self.assertEqual(result.surviving_words, ("ABCD",))
        self.assertEqual(result.removed_words, ())
        self.assertTrue(result.consistent)
        self.assertIn(("I", "ABCD"), result.empirical_sets)
        self.assertIn(("block",), result.empirical_sets)
        # Reversing two letters keeps D = ABC, so the fold-over runs are the
        # original runs again (a permutation of the same fraction).
        self.assertTrue(result.repeats_original_runs)
        for row in result.augmented.rows:
            self.assertEqual(math.prod(row), 1.0)

    def test_nist_sonoluminescent_full_foldover_repeats_the_runs(self) -> None:
        """All seven defining words are even, so a full fold-over adds no settings."""
        design = sonoluminescent_design()
        result = foldover_aliasing(design, None, max_order=4)
        self.assertEqual(len(result.surviving_words), 7)
        self.assertEqual(result.removed_words, ())
        self.assertTrue(result.repeats_original_runs)
        self.assertTrue(result.consistent)
        self.assertEqual(result.augmented.resolution, 4)
        self.assertEqual(len(set(result.augmented.rows)), 16)

    def test_nist_sonoluminescent_foldover_on_solute_separates_its_interactions(
        self,
    ) -> None:
        """Fold on X2: four defining words go to blocks, X2 terms become clear."""
        design = sonoluminescent_design()
        result = foldover_aliasing(design, "B", max_order=2)
        survivors = {nist_label(w) for w in result.surviving_words}
        removed = {nist_label(w) for w in result.removed_words}
        self.assertEqual(survivors, {"1346", "1457", "3567"})
        self.assertEqual(removed, {"1237", "1256", "2345", "2467"})
        self.assertTrue(result.consistent)
        self.assertEqual(result.augmented.resolution, 4)
        singles = {s[0] for s in result.empirical_sets if len(s) == 1}
        # X1*X2, X2*X3, X2*X4 and X2*X7 (a two-factor word containing B) are
        # each alone; X1*X3 stays aliased with X4*X6 (13 + 46).
        for lab in ("12", "23", "24", "25", "26", "27"):
            self.assertIn(word_from_nist_label(lab), singles)
        sets = {
            frozenset(nist_label(w) for w in s if w not in ("I", "block"))
            for s in result.empirical_sets
        }
        self.assertIn(frozenset({"13", "46"}), sets)

    def test_empirical_alias_sets_on_the_original_fraction(self) -> None:
        """Column comparison reproduces the algebraic alias sets of the NIST design."""
        design = sonoluminescent_design()
        sets = empirical_alias_sets(design.rows, design.factors, 2)
        by_label = {frozenset(map(nist_label, s)) for s in sets}
        self.assertIn(frozenset({"13", "27", "46"}), by_label)
        self.assertIn(frozenset({"15", "26", "47"}), by_label)
        self.assertIn(frozenset({"1"}), by_label)

    def test_foldover_rejects_unknown_letters(self) -> None:
        """A letter that is not a factor raises."""
        with self.assertRaises(ValueError):
            foldover_aliasing(fractional_factorial(3, {"D": "ABC"}), "Z")


# ---------------------------------------------------------------- BIBD


def solve_exact(
    matrix: list[list[Fraction]], rhs: list[list[Fraction]]
) -> list[list[Fraction]]:
    """Solve ``matrix X = rhs`` exactly by Gauss-Jordan elimination.

    Args:
        matrix: Square nonsingular matrix.
        rhs: Right-hand sides, one list per row.

    Returns:
        The solution ``X``.

    References:
        [EQ-MEAS-DOE-043]. No mathematical equation is evaluated beyond the
        elimination.

    """
    n = len(matrix)
    a = [row[:] + r[:] for row, r in zip(matrix, rhs, strict=True)]
    for col in range(n):
        pivot = next(i for i in range(col, n) if a[i][col] != 0)
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        a[col] = [x / scale for x in a[col]]
        for i in range(n):
            if i != col and a[i][col] != 0:
                f = a[i][col]
                a[i] = [x - f * y for x, y in zip(a[i], a[col], strict=True)]
    return [row[n:] for row in a]


def exact_gls(
    blocks: list[list[str]],
    response: list[list[float]],
    treatments: tuple[str, ...],
    sigma2: Fraction,
    sigma_b2: Fraction,
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Return GLS treatment effects (sum zero) and their covariance, exactly.

    The model ``y = mu + tau + beta + e`` has covariance
    ``sigma2 I + sigma_b2 blockdiag(J)``; the effects are coded with the last
    one equal to minus the sum of the others.

    Args:
        blocks: Treatment labels per block.
        response: Responses per block.
        treatments: Labels in the order of the returned effects.
        sigma2: Within-block variance.
        sigma_b2: Block variance.

    Returns:
        The ``v`` effects and their ``v x v`` covariance matrix.

    References:
        [EQ-MEAS-DOE-044]. No mathematical equation is evaluated beyond
        generalized least squares.

    """
    v = len(treatments)
    p = v  # mu and v - 1 free effects
    k = len(blocks[0])
    xtvx = [[Fraction(0)] * p for _ in range(p)]
    xtvy = [[Fraction(0)] for _ in range(p)]
    shrink = sigma_b2 / (sigma2 + k * sigma_b2)

    def design_row(label: str) -> list[Fraction]:
        """Return the coded design row of one observation.

        Args:
            label: Treatment label.

        Returns:
            ``(1, tau codes)``.

        References:
            [EQ-MEAS-DOE-044]. No mathematical equation is evaluated.

        """
        t = treatments.index(label)
        if t == v - 1:
            return [Fraction(1), *([Fraction(-1)] * (v - 1))]
        return [Fraction(1), *[Fraction(1 if i == t else 0) for i in range(v - 1)]]

    for block, ys in zip(blocks, response, strict=True):
        rows = [design_row(t) for t in block]
        y = [Fraction(v_) for v_ in ys]
        # V^-1 = (I - shrink J) / sigma2 within a block.
        sums = [sum(r[c] for r in rows) for c in range(p)]
        ysum = sum(y)
        for a in range(p):
            for b in range(p):
                xtvx[a][b] += (
                    sum(r[a] * r[b] for r in rows) - shrink * sums[a] * sums[b]
                ) / sigma2
            xtvy[a][0] += (
                sum(r[a] * yy for r, yy in zip(rows, y, strict=True))
                - shrink * sums[a] * ysum
            ) / sigma2
    identity = [[Fraction(int(i == j)) for j in range(p)] for i in range(p)]
    cov_beta = solve_exact(xtvx, identity)
    beta = [row[0] for row in solve_exact(xtvx, xtvy)]
    effects = [*beta[1:], -sum(beta[1:])]
    # Map beta (mu, tau_1..tau_{v-1}) to all v effects.
    lmap = [[Fraction(0)] * p for _ in range(v)]
    for i in range(v - 1):
        lmap[i][1 + i] = Fraction(1)
    for j in range(1, p):
        lmap[v - 1][j] = Fraction(-1)
    cov = [
        [
            sum(
                lmap[a][i] * cov_beta[i][j] * lmap[b][j]
                for i in range(p)
                for j in range(p)
            )
            for b in range(v)
        ]
        for a in range(v)
    ]
    return effects, cov


def simulate(
    blocks: list[list[str]],
    tau: dict[str, float],
    sigma: float,
    sigma_b: float,
    rng: random.Random,
) -> list[list[float]]:
    """Draw responses ``10 + tau + beta_j + e``.

    Args:
        blocks: Treatment labels per block.
        tau: True effect of each treatment label.
        sigma: Within-block standard deviation.
        sigma_b: Block-effect standard deviation.
        rng: Random source.

    Returns:
        One list of responses per block.

    References:
        [EQ-MEAS-DOE-043]. No mathematical equation is evaluated.

    """
    out = []
    for block in blocks:
        beta = rng.gauss(0.0, sigma_b)
        out.append([10.0 + tau[t] + beta + rng.gauss(0.0, sigma) for t in block])
    return out


TAU5 = {"0": 2.0, "1": -1.0, "2": 0.5, "3": -0.5, "4": -1.0}


def blocks_of(design: object) -> list[list[str]]:
    """Return the blocks of a design as lists of string labels.

    Args:
        design: A balanced incomplete block design.

    Returns:
        One list per block.

    References:
        [EQ-MEAS-DOE-043]. No mathematical equation is evaluated.

    """
    return [[str(t) for t in b] for b in design.blocks]  # type: ignore[attr-defined]


class InterblockTests(unittest.TestCase):
    """Intra-block, inter-block and combined estimators."""

    def test_weights_for_the_five_treatment_design(self) -> None:
        """(5, 10, 6, 3, 3): w_intra = 5 / s2 and w_inter = 1 / (s2 + 3 sb2)."""
        par = all_subsets_bibd(5, 3).parameters
        w1, w2 = interblock_weights(par, 1.0, 0.25)
        self.assertAlmostEqual(w1, 5.0, places=12)
        self.assertAlmostEqual(w2, 1.0 / 1.75, places=12)
        self.assertAlmostEqual(
            combined_contrast_variance(par, 1.0, 0.25),
            2.0 / (5.0 + 1.0 / 1.75),
            places=12,
        )
        # No block effect: the combined variance is 2 sigma^2 / r.
        self.assertAlmostEqual(
            combined_contrast_variance(par, 1.0, 0.0), 2.0 / par.r, places=12
        )
        # A huge block variance leaves 2 k sigma^2 / (lambda v).
        self.assertAlmostEqual(
            combined_contrast_variance(par, 1.0, 1e9),
            2.0 * par.k / (par.lam * par.v),
            places=6,
        )

    def test_weights_identity_r_minus_lambda(self) -> None:
        """``r - lambda = r k - lambda v`` and the combined precision formula."""
        for design in (
            all_subsets_bibd(5, 3),
            all_subsets_bibd(4, 2),
            affine_plane_bibd(3),
        ):
            p = design.parameters
            self.assertEqual(p.r - p.lam, p.r * p.k - p.lam * p.v)
            w1, w2 = interblock_weights(p, 2.0, 0.5)
            self.assertAlmostEqual(
                1.0 / (w1 + w2),
                1.0
                / (
                    p.lam * p.v / (p.k * 2.0)
                    + (p.r - p.lam) / (p.k * (2.0 + p.k * 0.5))
                ),
                places=12,
            )

    def test_weights_reject_bad_variances(self) -> None:
        """Negative or non-finite variances and complete blocks raise."""
        par = all_subsets_bibd(5, 3).parameters
        for s2, sb2 in ((-1.0, 0.0), (1.0, -0.1), (math.nan, 0.0), (1.0, math.inf)):
            with self.assertRaises(ValueError):
                interblock_weights(par, s2, sb2)

    def test_noise_free_data_recovered_exactly_by_every_estimator(self) -> None:
        """Without noise or block effects every estimate equals the truth."""
        for design, tau in (
            (all_subsets_bibd(5, 3), TAU5),
            (all_subsets_bibd(4, 2), {"0": 1.5, "1": -0.5, "2": 0.25, "3": -1.25}),
        ):
            blocks = blocks_of(design)
            y = [[10.0 + tau[t] for t in b] for b in blocks]
            for known in (None, (1.0, 0.25)):
                fit = (
                    interblock_analysis(blocks, y)
                    if known is None
                    else interblock_analysis(blocks, y, *known)
                )
                truth = [tau[t] for t in fit.treatments]
                for est in (fit.intra_effects, fit.inter_effects, fit.combined_effects):
                    for a, b in zip(est, truth, strict=True):
                        self.assertAlmostEqual(a, b, places=11)
                self.assertAlmostEqual(sum(fit.combined_effects), 0.0, places=11)

    def test_block_effects_without_error_leave_intra_exact_and_inter_biased(
        self,
    ) -> None:
        """With sigma = 0 the intra estimate is exact; the combination follows it."""
        design = all_subsets_bibd(5, 3)
        blocks = blocks_of(design)
        rng = random.Random(7)
        y = simulate(blocks, TAU5, 0.0, 1.0, rng)
        truth = [TAU5[t] for t in interblock_analysis(blocks, y, 0.0, 1.0).treatments]
        known = interblock_analysis(blocks, y, 0.0, 1.0)
        for a, b in zip(known.intra_effects, truth, strict=True):
            self.assertAlmostEqual(a, b, places=11)
        for a, b in zip(known.combined_effects, truth, strict=True):
            self.assertAlmostEqual(a, b, places=11)
        self.assertEqual(known.combined_variance, 0.0)
        self.assertTrue(math.isinf(known.weight_intra))
        err = max(abs(a - b) for a, b in zip(known.inter_effects, truth, strict=True))
        self.assertGreater(err, 0.05)  # the block effects leak into the inter estimate
        estimated = interblock_analysis(blocks, y)
        for a, b in zip(estimated.combined_effects, truth, strict=True):
            self.assertAlmostEqual(a, b, places=8)

    def test_intra_block_equals_the_existing_fixed_block_analysis(self) -> None:
        """Intra-block effects equal ``analyze_bibd`` and its error variance."""
        from uncertis.measurement.design.blocking.incomplete_blocks import analyze_bibd

        blocks = blocks_of(all_subsets_bibd(5, 3))
        y = simulate(blocks, TAU5, 1.0, 0.5, random.Random(1))
        fit = interblock_analysis(blocks, y)
        anova = analyze_bibd(blocks, y)
        self.assertEqual(fit.treatments, anova.treatments)
        for a, b in zip(fit.intra_effects, anova.treatment_effects, strict=True):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(fit.sigma2, anova.ms_error, places=12)

    def test_combined_estimate_equals_exact_gls_at_the_true_weights(self) -> None:
        """Combined effects and variances equal rational GLS (to 1e-10)."""
        s2, sb2 = Fraction(1), Fraction(1, 4)
        for design, tau, sigma, sigma_b in (
            (all_subsets_bibd(5, 3), TAU5, 1.0, 0.5),
            (affine_plane_bibd(3), {str(i): 0.3 * i - 1.2 for i in range(9)}, 1.0, 0.5),
        ):
            blocks = blocks_of(design)
            y = simulate(blocks, tau, sigma, sigma_b, random.Random(5))
            fit = interblock_analysis(blocks, y, float(s2), float(sb2))
            effects, cov = exact_gls(blocks, y, fit.treatments, s2, sb2)
            for a, b in zip(fit.combined_effects, effects, strict=True):
                self.assertAlmostEqual(a, float(b), places=10)
            for i in range(len(effects)):
                for j in range(i + 1, len(effects)):
                    var = cov[i][i] + cov[j][j] - 2 * cov[i][j]
                    self.assertAlmostEqual(fit.combined_variance, float(var), places=10)

    def test_inter_block_estimates_equal_exact_ols_on_the_block_totals(self) -> None:
        """Inter effects and the block-total variance equal an exact OLS fit."""
        blocks = blocks_of(all_subsets_bibd(5, 3))
        y = simulate(blocks, TAU5, 1.0, 0.7, random.Random(11))
        fit = interblock_analysis(blocks, y)
        p = fit.parameters
        v = p.v
        totals = [Fraction(sum(Fraction(x) for x in row)) for row in y]
        design_rows = []
        for blk in blocks:
            row = [Fraction(1)] + [Fraction(0)] * (v - 1)
            for t in blk:
                idx = fit.treatments.index(t)
                if idx == v - 1:
                    for c in range(1, v):
                        row[c] -= 1
                else:
                    row[1 + idx] += 1
            design_rows.append(row)
        xtx = [
            [sum(r[a] * r[c] for r in design_rows) for c in range(v)] for a in range(v)
        ]
        xty = [
            [sum(r[a] * t for r, t in zip(design_rows, totals, strict=True))]
            for a in range(v)
        ]
        beta = [row[0] for row in solve_exact(xtx, xty)]
        # Block totals are k mu + sum of the block's effects: the coefficients
        # of the treatment columns are the sum-zero effects themselves.
        effects = [*beta[1:], -sum(beta[1:])]
        for a, b in zip(fit.inter_effects, effects, strict=True):
            self.assertAlmostEqual(a, float(b), places=10)
        rss = sum(
            (t - sum(c * b for c, b in zip(r, beta, strict=True))) ** 2
            for r, t in zip(design_rows, totals, strict=True)
        )
        self.assertFalse(fit.truncated)
        sigma_total = fit.sigma2 + p.k * fit.sigma_b2
        self.assertAlmostEqual(float(rss) / (p.k * (p.b - p.v)), sigma_total, places=10)
        self.assertEqual(fit.df_inter, p.b - p.v)

    def test_truncation_when_blocks_carry_no_extra_variance(self) -> None:
        """A block-total variance below sigma^2 is raised to it: sigma_b^2 = 0."""
        design = all_subsets_bibd(5, 3)
        blocks = blocks_of(design)
        flagged = None
        for seed in range(40):
            y = simulate(blocks, TAU5, 1.0, 0.0, random.Random(seed))
            fit = interblock_analysis(blocks, y)
            if fit.truncated:
                flagged = fit
                break
        assert flagged is not None
        self.assertEqual(flagged.sigma_b2, 0.0)
        self.assertAlmostEqual(
            flagged.combined_variance,
            2.0 * flagged.sigma2 / flagged.parameters.r,
            places=12,
        )

    def test_simulation_variances_and_mean_squared_error(self) -> None:
        """Seeded simulation: variances within four MCSE; combined beats intra."""
        design = all_subsets_bibd(5, 3)
        blocks = blocks_of(design)
        par = design.parameters
        sigma, sigma_b, runs = 1.0, 0.5, 10_000
        rng = random.Random(20261203)
        labels = interblock_analysis(
            blocks, simulate(blocks, TAU5, 1, 0.5, rng)
        ).treatments
        truth = [TAU5[t] for t in labels]
        pairs = [(0, 1), (0, 2), (1, 4), (3, 4)]
        names = ("intra", "inter", "known", "estimated")
        sq = {n: [0.0] * len(pairs) for n in names}
        bias = {n: [0.0] * len(pairs) for n in names}
        for _ in range(runs):
            y = simulate(blocks, TAU5, sigma, sigma_b, rng)
            known = interblock_analysis(blocks, y, sigma**2, sigma_b**2)
            est = interblock_analysis(blocks, y)
            sets = {
                "intra": known.intra_effects,
                "inter": known.inter_effects,
                "known": known.combined_effects,
                "estimated": est.combined_effects,
            }
            for n, eff in sets.items():
                for q, (i, j) in enumerate(pairs):
                    d = (eff[i] - eff[j]) - (truth[i] - truth[j])
                    sq[n][q] += d * d / runs
                    bias[n][q] += d / runs
        theory = {
            "intra": 2.0 / interblock_weights(par, sigma**2, sigma_b**2)[0],
            "inter": 2.0 / interblock_weights(par, sigma**2, sigma_b**2)[1],
            "known": combined_contrast_variance(par, sigma**2, sigma_b**2),
        }
        # A contrast pair has the same variance by balance; average the pairs.
        mse = {n: sum(v) / len(pairs) for n, v in sq.items()}
        for n, expected in theory.items():
            mcse = expected * math.sqrt(2.0 / (runs * len(pairs)))
            self.assertLess(
                abs(mse[n] - expected), 4.0 * mcse, msg=f"{n}: {mse[n]} vs {expected}"
            )
            self.assertLess(
                abs(sum(bias[n]) / len(pairs)),
                4.0 * math.sqrt(expected / (runs * len(pairs))),
            )
        self.assertLess(mse["known"], mse["intra"])
        self.assertLess(mse["known"], mse["inter"])
        self.assertLess(mse["estimated"], mse["intra"])

    def test_input_validation(self) -> None:
        """Shape, BIBD, variance-pair, complete-block and degrees-of-freedom checks."""
        blocks = blocks_of(all_subsets_bibd(5, 3))
        y = [[1.0] * 3 for _ in blocks]
        with self.assertRaises(ValueError):
            interblock_analysis(blocks, y[:-1])
        with self.assertRaises(ValueError):
            interblock_analysis(blocks, y, sigma2=1.0)
        with self.assertRaises(ValueError):
            interblock_analysis(blocks, [[1.0, 2.0, math.nan]] + y[1:])
        with self.assertRaises(ValueError):
            interblock_analysis([["a", "b"], ["a", "c"]], [[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            interblock_analysis([["a", "b"], ["a", "b"]], [[1.0, 2.0], [3.0, 4.0]])
        # b = v (the Fano plane): estimating the weights is refused, known
        # weights are allowed.
        fano = blocks_of(cyclic_bibd(7, (0, 1, 3)))
        yf = simulate(
            fano, {str(i): 0.1 * i for i in range(7)}, 1.0, 0.5, random.Random(2)
        )
        with self.assertRaises(ValueError):
            interblock_analysis(fano, yf)
        fit = interblock_analysis(fano, yf, 1.0, 0.25)
        self.assertFalse(fit.estimated)
        effects, _ = exact_gls(fano, yf, fit.treatments, Fraction(1), Fraction(1, 4))
        for a, b in zip(fit.combined_effects, effects, strict=True):
            self.assertAlmostEqual(a, float(b), places=10)


if __name__ == "__main__":
    unittest.main()
