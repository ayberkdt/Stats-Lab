"""Boundary tests of the two-level factorial routines.

Expected values do not come from the code under test:

* least-squares coefficients are solved from the normal equations in exact
  rational arithmetic (``fractions.Fraction``);
* the residual standard deviations of the ``2^2`` example ``y = (1, 3, 2, 6)``
  are derived by hand in :class:`DuplicateTerms`;
* Lenth's ``s0`` and pseudo standard error of ``(0.1, 0.2, 0.3, 5, 6)`` are
  ``1.5 * 0.3`` and ``1.5 * 0.2``;
* the randomization p-value is counted by brute force over the ``C(6, 3)``
  arrangements of a balanced column, with integer arithmetic.
"""

from __future__ import annotations

import itertools
import math
import unittest
from fractions import Fraction

from uncertis.measurement.design.factorial.two_level import (
    Factor,
    check_estimability,
    column_randomization_test,
    definitive_screening,
    foldover,
    fractional_factorial,
    full_factorial,
    lenth_test,
    two_level_effects,
)


def least_squares(
    columns: list[list[Fraction]], response: list[Fraction]
) -> list[Fraction]:
    """Solve the normal equations ``X'X b = X'y`` exactly by elimination."""
    size = len(columns)
    matrix = [
        [
            sum(a * b for a, b in zip(columns[i], columns[j], strict=True))
            for j in range(size)
        ]
        + [sum(a * b for a, b in zip(columns[i], response, strict=True))]
        for i in range(size)
    ]
    for k in range(size):
        pivot = next(i for i in range(k, size) if matrix[i][k] != 0)
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        for i in range(size):
            if i != k:
                factor = matrix[i][k] / matrix[k][k]
                matrix[i] = [
                    a - factor * b for a, b in zip(matrix[i], matrix[k], strict=True)
                ]
    return [matrix[i][size] / matrix[i][i] for i in range(size)]


class EffectsOfPlusMinusOneDesigns(unittest.TestCase):
    """Coefficients equal the exact least-squares solution; other rows are refused."""

    def test_coefficients_match_exact_least_squares(self) -> None:
        """A full ``2^3`` and a ``2^(4-1)`` half fraction with several responses."""
        full = full_factorial(3)
        half = fractional_factorial(3, {"D": "ABC"})
        cases = [
            (full, "ABC", ["A", "B", "C", "AB", "AC", "BC", "ABC"]),
            (full, "ABC", ["A", "C"]),
            (half.rows, half.factors, ["A", "B", "C", "D"]),
        ]
        responses = [
            [3, 1, 4, 1, 5, 9, 2, 6],
            [10, -3, 7, 0, 2, 2, -8, 5],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ]
        for rows, names, terms in cases:
            for y in responses:
                with self.subTest(terms=terms, y=y):
                    fit = two_level_effects(rows, [float(v) for v in y], names, terms)
                    columns = [[Fraction(1)] * len(rows)] + [
                        [
                            Fraction(math.prod(row[names.index(c)] for c in term))
                            for row in rows
                        ]
                        for term in terms
                    ]
                    solved = least_squares(columns, [Fraction(v) for v in y])
                    for term, value in zip(["I", *terms], solved, strict=True):
                        self.assertEqual(Fraction(fit.coefficients[term]), value)
                    for term, value in zip(terms, solved[1:], strict=True):
                        self.assertEqual(Fraction(fit.effects[term]), 2 * value)

    def test_integer_entries_are_accepted(self) -> None:
        """Rows of Python integers ``-1`` and ``1`` are coded rows too."""
        rows = [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        fit = two_level_effects(rows, [1.0, 3.0, 2.0, 6.0], "AB")
        self.assertEqual(fit.coefficients["A"], 1.5)

    def test_a_centre_run_is_refused(self) -> None:
        """A ``2^2`` plus a centre run, ``y = 3A + 1``: refused, not 2.4."""
        rows = [*full_factorial(2), (0.0, 0.0)]
        y = [3.0 * r[0] + 1.0 for r in rows]
        with self.assertRaisesRegex(ValueError, "-1 and \\+1 only"):
            two_level_effects(rows, y, "AB", ["A", "B", "AB"])

    def test_a_definitive_screening_design_is_refused(self) -> None:
        """``definitive_screening(6)`` with ``y = 3A`` is refused, not 2.3077."""
        rows = definitive_screening(6)
        y = [3.0 * r[0] for r in rows]
        with self.assertRaisesRegex(ValueError, "-1 and \\+1 only"):
            two_level_effects(rows, y, "ABCDEF", list("ABCDEF"))

    def test_other_entries_and_non_numbers_are_refused(self) -> None:
        """Any entry that is not ``-1`` or ``+1`` is named in the message."""
        for entry in (0.5, 2.0, math.nan, math.inf):
            with self.subTest(entry=entry):
                rows = [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, entry)]
                with self.assertRaisesRegex(ValueError, "row 3, column 1"):
                    two_level_effects(rows, [1.0, 2.0, 3.0, 4.0], "AB")


class DuplicateTerms(unittest.TestCase):
    """A term listed twice is refused instead of corrupting the residuals.

    For the ``2^2`` design with ``y = (1, 3, 2, 6)`` the coefficients are
    ``I = 3``, ``A = 1.5``, ``B = 1`` and ``AB = 0.5``. The residual sums of
    squares of the nested fits are ``14``, ``5`` and ``1`` on ``3``, ``2``
    and ``1`` degrees of freedom.
    """

    Y = [1.0, 3.0, 2.0, 6.0]

    def test_the_reference_sequence_is_the_hand_value(self) -> None:
        """Terms ``A`` and ``B`` give ``(sqrt(14/3), sqrt(5/2), 1)``."""
        fit = two_level_effects(full_factorial(2), self.Y, "AB", ["A", "B"])
        want = (math.sqrt(14.0 / 3.0), math.sqrt(5.0 / 2.0), 1.0)
        for got, expected in zip(fit.residual_sd_sequence, want, strict=True):
            self.assertAlmostEqual(got, expected, delta=1e-14)

    def test_repeated_terms_are_refused(self) -> None:
        """``A, A, B``, ``AB, BA`` and ``A, B, A`` name a term twice."""
        for terms in (["A", "A", "B"], ["AB", "BA"], ["A", "B", "A"]):
            with self.subTest(terms=terms):
                with self.assertRaisesRegex(ValueError, "more than once"):
                    two_level_effects(full_factorial(2), self.Y, "AB", terms)

    def test_the_identity_word_is_still_ignored(self) -> None:
        """``I`` is the mean, always fitted; listing it is not a duplicate."""
        fit = two_level_effects(full_factorial(2), self.Y, "AB", ["I", "A", "B", "I"])
        self.assertEqual(fit.order_added, ("A", "B"))


class LenthZeroPseudoStandardError(unittest.TestCase):
    """A zero pseudo standard error is one refusal with one reason."""

    def test_the_regular_value_is_the_hand_value(self) -> None:
        """``s0 = 1.5 * 0.3``, ``PSE = 1.5 * 0.2`` for ``0.1 .. 6``."""
        result = lenth_test([0.1, 0.2, 0.3, 5.0, 6.0])
        self.assertAlmostEqual(result.s0, 0.45, delta=1e-15)
        self.assertAlmostEqual(result.pse, 0.3, delta=1e-15)
        self.assertEqual(result.active[-2:], (3, 4))

    def test_zero_medians_are_refused_with_the_reason(self) -> None:
        """Half or more of the trimmed contrasts are zero."""
        cases = (
            [0, 0, 0.1, 5, 6],
            [0, 0, 0, 5],
            [0, 0, 0],
            [0, 0, 0, 0.1, 5, 6],
            [0.0, -0.0, 0.0, 7.0, -9.0],
        )
        for contrasts in cases:
            with self.subTest(contrasts=contrasts):
                with self.assertRaisesRegex(
                    ValueError, "pseudo standard error is zero because at least half"
                ):
                    lenth_test(contrasts)

    def test_one_fewer_zero_is_not_refused(self) -> None:
        """With less than half zeros the pseudo standard error is positive."""
        for contrasts in ([0, 0.1, 0.2, 0.3, 5.0], [0, 0, 0.1, 0.2, 5.0, 6.0]):
            with self.subTest(contrasts=contrasts):
                self.assertGreater(lenth_test(contrasts).pse, 0.0)


class FoldoverColumns(unittest.TestCase):
    """Invalid fold columns are refused; valid ones reverse exactly them."""

    ROWS = full_factorial(2)

    def test_valid_columns_reverse_only_those_columns(self) -> None:
        """Folding column 1 negates column 1 of the second half only."""
        folded = foldover(self.ROWS, [1])
        half = len(self.ROWS)
        for first, second in zip(folded[:half], folded[half:], strict=True):
            self.assertEqual(second, (first[0], -first[1]))
        self.assertEqual(foldover(self.ROWS, (0, 1)), foldover(self.ROWS))

    def test_invalid_columns_are_refused(self) -> None:
        """Out-of-range, negative, text and non-integer indices all raise."""
        for columns, error in (
            ([5], ValueError),
            ([2], ValueError),
            ([-1], ValueError),
            ("0", TypeError),
            ("", TypeError),
            (("A",), TypeError),
            ([0.0], TypeError),
            ([True], TypeError),
        ):
            with self.subTest(columns=columns), self.assertRaises(error):
                foldover(self.ROWS, columns)  # type: ignore[arg-type]


class FullFactorialRelation(unittest.TestCase):
    """A design without generators has no defining word."""

    def test_full_factorial_has_no_resolution(self) -> None:
        """``resolution`` is ``None`` and the relation is the identity."""
        design = fractional_factorial(3, {})
        self.assertIsNone(design.resolution)
        self.assertEqual(design.defining_relation(), "I")

    def test_a_fraction_keeps_its_resolution(self) -> None:
        """``D = ABC`` has the single word ``ABCD``."""
        design = fractional_factorial(3, {"D": "ABC"})
        self.assertEqual(design.resolution, 4)
        self.assertEqual(design.defining_relation(), "I = ABCD")


class EstimabilityAtExtremeScales(unittest.TestCase):
    """The rank decision does not depend on the scale of the columns."""

    SCALES = (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e300)

    def test_orthogonal_columns_have_rank_two(self) -> None:
        """``I`` and ``A = (1, -1, 1, -1)`` are independent at every scale."""
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                result = check_estimability(
                    {"I": [scale] * 4, "A": [scale, -scale, scale, -scale]}
                )
                self.assertEqual(result.rank, 2)
                self.assertEqual(result.dependent, ())

    def test_a_repeated_column_is_dependent_at_every_scale(self) -> None:
        """The second of two equal columns is dependent at every scale."""
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                result = check_estimability({"I": [scale] * 2, "A": [scale] * 2})
                self.assertEqual(result.rank, 1)
                self.assertEqual(result.dependent, ("A",))

    def test_a_zero_column_is_dependent(self) -> None:
        """An all-zero column carries no information."""
        result = check_estimability({"I": [1.0, 1.0], "Z": [0.0, 0.0]})
        self.assertEqual(result.dependent, ("Z",))

    def test_negative_or_non_finite_tolerance_is_refused(self) -> None:
        """A negative ``rtol`` would call identical columns independent."""
        columns = {"I": [1.0, 1.0], "A": [1.0, 1.0]}
        for rtol in (-1.0, -1e-12, math.nan, math.inf):
            with self.subTest(rtol=rtol), self.assertRaises(ValueError):
                check_estimability(columns, rtol=rtol)
        self.assertEqual(check_estimability(columns, rtol=0.0).columns, ("I", "A"))


class FactorRangeOverflow(unittest.TestCase):
    """A factor range wider than the largest double still decodes."""

    def test_the_widest_range(self) -> None:
        """``[-1e308, 1e308]``: the centre is 0 and the ends decode exactly."""
        factor = Factor("x", -1e308, 1e308)
        self.assertEqual(factor.decode(0.0), 0.0)
        self.assertEqual(factor.decode(1.0), 1e308)
        self.assertEqual(factor.decode(-1.0), -1e308)
        self.assertEqual(factor.encode(1e308), 1.0)
        self.assertEqual(factor.encode(-1e308), -1.0)
        self.assertEqual(factor.encode(0.0), 0.0)

    def test_encode_when_the_shift_overflows(self) -> None:
        """``value - centre = 2.2e308`` overflows; the coded level is ``11/6``."""
        factor = Factor("x", -1.7e308, 0.7e308)
        self.assertAlmostEqual(factor.encode(1.7e308) / (11.0 / 6.0), 1.0, delta=1e-12)

    def test_ordinary_ranges_are_unchanged(self) -> None:
        """``[10, 20]``: centre 15, half range 5."""
        factor = Factor("x", 10.0, 20.0)
        self.assertEqual(factor.decode(0.5), 17.5)
        self.assertEqual(factor.decode(-1.0), 10.0)
        self.assertEqual(factor.encode(12.5), -0.5)


class RandomizationAtExtremeScales(unittest.TestCase):
    """The p-value of a randomization test does not depend on the scale."""

    COLUMN = [1, -1, 1, -1, 1, -1]
    VALUES = [1, 2, 3, 4, 5, 7]

    def brute_force(self) -> Fraction:
        """Return the exact two-sided p-value by listing all 20 arrangements."""
        observed = abs(
            sum(c * v for c, v in zip(self.COLUMN, self.VALUES, strict=True))
        )
        total = hits = 0
        for plus in itertools.combinations(range(6), 3):
            signs = [1 if i in plus else -1 for i in range(6)]
            statistic = abs(sum(s * v for s, v in zip(signs, self.VALUES, strict=True)))
            total += 1
            hits += statistic >= observed
        return Fraction(hits, total)

    def test_p_value_at_every_scale(self) -> None:
        """Scales from ``1e-320`` (subnormal) to ``1e300`` give the same p-value."""
        expected = float(self.brute_force())
        for scale in (1.0, 1e-100, 1e-300, 1e-310, 1e-320, 1e300):
            with self.subTest(scale=scale):
                values = [scale * v for v in self.VALUES]
                result = column_randomization_test(self.COLUMN, values)
                self.assertEqual(result.p_value, expected)

    def test_one_sided_alternatives_at_a_tiny_scale(self) -> None:
        """The one-sided p-values also survive a subnormal scale."""
        for alternative in ("greater", "less"):
            with self.subTest(alternative=alternative):
                plain = column_randomization_test(
                    self.COLUMN, self.VALUES, alternative=alternative
                )
                tiny = column_randomization_test(
                    self.COLUMN,
                    [1e-310 * v for v in self.VALUES],
                    alternative=alternative,
                )
                self.assertEqual(tiny.p_value, plain.p_value)

    def test_the_reported_statistic_is_on_the_scale_of_the_values(self) -> None:
        """``2 sum(c y) / n`` for ``y = 1e-300 * (1, ..., 7)`` is ``-4e-300 / 3``."""
        values = [1e-300 * v for v in self.VALUES]
        result = column_randomization_test(self.COLUMN, values)
        self.assertAlmostEqual(result.statistic / (-4e-300 / 3.0), 1.0, delta=1e-12)

    def test_constant_values_are_all_ties(self) -> None:
        """Equal values give statistic zero everywhere and p-value one."""
        result = column_randomization_test(self.COLUMN, [0.0] * 6)
        self.assertEqual(result.p_value, 1.0)


if __name__ == "__main__":
    unittest.main()
