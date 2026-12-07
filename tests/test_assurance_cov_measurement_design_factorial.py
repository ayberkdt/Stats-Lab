"""Guard branches of the two-level factorial design module.

Each refusal is driven through the public function and checked for its
exception type and the reason named in the message. Accepted boundary inputs
are checked against closed forms: a central composite design has ``2^k``
factorial, ``2k`` axial and the requested centre rows, with the axial distance
``(2^k)^(1/4)`` for rotatability [EQ-MEAS-DOE-003]; the physical setting of a
coded level is ``centre + coded * half_range`` [EQ-MEAS-DOE-002]; a randomization
test of two runs has the two arrangements of a ``+-1`` column, counted by hand.

References:
    [EQ-MEAS-DOE-001], [EQ-MEAS-DOE-002], [EQ-MEAS-DOE-003],
    [EQ-MEAS-DOE-005], [EQ-MEAS-DOE-010], [REF-BOX-WILSON-1951],
    [REF-LENTH-1989]. Each case states the value it expects.

"""

from __future__ import annotations

import unittest

from uncertis.measurement.design.factorial.two_level import (
    Factor,
    box_behnken,
    central_composite,
    check_estimability,
    column_randomization_test,
    decode_rows,
    effect_column,
    fractional_factorial,
    full_factorial,
    lenth_test,
    minimum_aberration,
    multiply_words,
    two_level_effects,
)


class FactorLetterGuards(unittest.TestCase):
    """Factor counts and effect letters are refused when they name nothing."""

    def test_boolean_factor_count_is_a_type_error(self) -> None:
        """``True`` is not a number of factors even though it is an int."""
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            full_factorial(True)  # type: ignore[arg-type]

    def test_factor_count_outside_the_alphabet_is_refused(self) -> None:
        """Zero and twenty-six factors exceed the 1..25 letters."""
        for k in (0, 26):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "between 1"):
                full_factorial(k)

    def test_unknown_letter_in_a_word_is_refused(self) -> None:
        """A lower-case letter is not a factor letter; ``I`` is the identity."""
        with self.assertRaisesRegex(ValueError, "unknown factor letter"):
            multiply_words("AB", "a")
        self.assertEqual(multiply_words("AB", "BI"), "A")

    def test_effect_column_with_a_letter_outside_the_design(self) -> None:
        """Word ``AC`` cannot be formed from a two-column design ``AB``."""
        rows = full_factorial(2)
        with self.assertRaisesRegex(ValueError, "not design factors"):
            effect_column(rows, "AC", "AB")


class GeneratorGuards(unittest.TestCase):
    """Generators must name the next letters and use base factors only."""

    def test_generated_letters_must_follow_the_base_letters(self) -> None:
        """With three base factors the generated letter must be ``D``."""
        with self.assertRaisesRegex(ValueError, "must be 'D' in order"):
            fractional_factorial(3, {"E": "ABC"})

    def test_generator_word_must_use_two_base_factors(self) -> None:
        """A single base letter, or a letter that is not a base factor, is refused."""
        for word in ("A", "ABE", "I"):
            with (
                self.subTest(word=word),
                self.assertRaisesRegex(ValueError, "two or more base factors"),
            ):
                fractional_factorial(3, {"D": word})


class EffectEstimationGuards(unittest.TestCase):
    """Effect estimation and Lenth's method refuse inconsistent input."""

    def test_one_response_per_row(self) -> None:
        """Three responses for four rows are refused before any fit."""
        with self.assertRaisesRegex(ValueError, "one response per row"):
            two_level_effects(full_factorial(2), [1.0, 2.0, 3.0])

    def test_lenth_needs_three_contrasts(self) -> None:
        """Two contrasts are too few for the ``m/3`` degrees of freedom."""
        with self.assertRaisesRegex(ValueError, "at least three"):
            lenth_test([1.0, 2.0])

    def test_lenth_level_must_be_inside_the_unit_interval(self) -> None:
        """Levels 0 and 1 give no finite margin and are refused."""
        for level in (0.0, 1.0):
            with (
                self.subTest(level=level),
                self.assertRaisesRegex(ValueError, "level must be in"),
            ):
                lenth_test([1.0, 2.0, 3.0], level=level)

    def test_lenth_with_zero_median_is_undefined(self) -> None:
        """All-zero contrasts give ``s0 = 0``, so the PSE is not defined."""
        with self.assertRaisesRegex(ValueError, "pseudo standard error is zero"):
            lenth_test([0.0, 0.0, 0.0, 0.0])


class ResponseSurfaceGuards(unittest.TestCase):
    """Central composite and Box-Behnken designs have a fixed row count."""

    def test_central_composite_rows_for_each_alpha(self) -> None:
        """Rows are ``2^k + 2k + centre``; the axial distance follows ``alpha``.

        For ``k = 2`` the rotatable distance is ``4^(1/4) = sqrt(2)``; the
        relative tolerance 1e-12 covers one rounding of the fourth root.
        """
        rotatable = central_composite(2, "rotatable", center_points=3)
        self.assertEqual(len(rotatable), 4 + 4 + 3)
        axial = rotatable[4:8]
        root2 = 2.0**0.5
        self.assertAlmostEqual(axial[0][0] / -root2, 1.0, delta=1e-12)
        self.assertEqual(axial[0][1], 0.0)
        self.assertAlmostEqual(axial[1][0] / root2, 1.0, delta=1e-12)
        self.assertEqual(rotatable[8:], ((0.0, 0.0),) * 3)
        face = central_composite(3, "face", center_points=0)
        self.assertEqual(len(face), 8 + 6)
        self.assertEqual(face[8], (-1.0, 0.0, 0.0))
        self.assertEqual(face[13], (0.0, 0.0, 1.0))
        custom = central_composite(2, 1.5)
        self.assertEqual(custom[4], (-1.5, 0.0))
        self.assertEqual(custom[5], (1.5, 0.0))
        self.assertEqual(len(custom), 4 + 4 + 1)

    def test_central_composite_refuses_bad_arguments(self) -> None:
        """One factor, a negative centre count or a bad alpha are refused."""
        with self.assertRaisesRegex(ValueError, "at least two factors"):
            central_composite(1)
        with self.assertRaisesRegex(ValueError, "at least two factors"):
            central_composite(True)  # type: ignore[arg-type]
        for centre in (-1, True, 1.0):
            with (
                self.subTest(center_points=centre),
                self.assertRaisesRegex(ValueError, "non-negative integer"),
            ):
                central_composite(2, center_points=centre)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "'rotatable', 'face' or a positive"):
            central_composite(2, "spherical")
        for alpha in (0.0, -1.0):
            with (
                self.subTest(alpha=alpha),
                self.assertRaisesRegex(ValueError, "alpha must be positive"),
            ):
                central_composite(2, alpha)

    def test_box_behnken_refuses_bad_arguments(self) -> None:
        """Factor counts 2, 6 and True and a negative centre count are refused."""
        for k in (2, 6, True):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "3 to 5"):
                box_behnken(k)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            box_behnken(3, center_points=-2)


class FactorAndDecodeGuards(unittest.TestCase):
    """Physical ranges and decoded rows are validated."""

    def test_empty_range_is_refused(self) -> None:
        """``low`` equal to ``high`` has zero half-range."""
        with self.assertRaisesRegex(ValueError, "low must be below high"):
            Factor("T", 5.0, 5.0)

    def test_decode_rows_width_must_match_factor_count(self) -> None:
        """A row of two entries cannot be decoded with three factors."""
        factors = [Factor("a", 0.0, 2.0)] * 3
        with self.assertRaisesRegex(ValueError, "one factor per column"):
            decode_rows([(1.0, -1.0)], factors)

    def test_decode_rows_maps_levels_to_the_range(self) -> None:
        """Level ``-1`` is ``low``, ``+1`` is ``high``, 0 is the midpoint."""
        rows = decode_rows([(-1.0, 1.0), (0.0, 0.0)], [Factor("a", 10.0, 20.0)] * 2)
        self.assertEqual(rows, ((10.0, 20.0), (15.0, 15.0)))

    def test_estimability_columns_need_equal_length(self) -> None:
        """Columns of three and two entries are refused."""
        with self.assertRaisesRegex(ValueError, "equal length"):
            check_estimability({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0]})


class MinimumAberrationGuards(unittest.TestCase):
    """The generator search refuses non-integer or empty searches."""

    def test_fraction_must_be_an_integer(self) -> None:
        """``True`` and ``1.0`` are not a number of generators."""
        for fraction in (True, 1.0):
            with (
                self.subTest(fraction=fraction),
                self.assertRaisesRegex(TypeError, "must be an integer"),
            ):
                minimum_aberration(5, fraction)  # type: ignore[arg-type]

    def test_search_with_too_few_candidate_words(self) -> None:
        """Four factors with two generators leave one base word ``AB`` for two slots.

        Two base factors admit only the word ``AB``, so there is no pair of
        distinct generator words and the search is empty.
        """
        with self.assertRaisesRegex(ValueError, "no generator set"):
            minimum_aberration(4, 2)


class RandomizationTestGuards(unittest.TestCase):
    """The column randomization test refuses inconsistent arguments."""

    def test_length_and_minimum_size(self) -> None:
        """Unequal lengths and a single run are refused."""
        with self.assertRaisesRegex(ValueError, "equal length of at least two"):
            column_randomization_test([1.0, -1.0], [1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "equal length of at least two"):
            column_randomization_test([1.0], [1.0])

    def test_alternative_must_be_known(self) -> None:
        """Only the three documented alternatives are accepted."""
        with self.assertRaisesRegex(ValueError, "alternative must be"):
            column_randomization_test([1.0, -1.0], [1.0, 2.0], alternative="both")

    def test_draws_must_be_a_positive_integer(self) -> None:
        """Zero, negative, boolean and float draw counts are refused."""
        for draws in (0, -3, True, 2.0):
            with (
                self.subTest(draws=draws),
                self.assertRaisesRegex(ValueError, "draws must be a positive integer"),
            ):
                column_randomization_test(
                    [1.0, -1.0],
                    [1.0, 2.0],
                    draws=draws,  # type: ignore[arg-type]
                )

    def test_one_stratum_label_per_entry(self) -> None:
        """Two labels for three entries are refused."""
        with self.assertRaisesRegex(ValueError, "one stratum label per entry"):
            column_randomization_test(
                [1.0, -1.0, 1.0], [1.0, 2.0, 3.0], strata=["a", "b"]
            )

    def test_two_runs_have_two_arrangements(self) -> None:
        """Two runs have two arrangements of the column.

        Column ``(+1, -1)`` over values ``(1, 3)`` has statistic
        ``2 sum(c y) / n = 2 (1 - 3) / 2 = -2``.

        The two arrangements give statistics -2 and +2; both have absolute
        value at least 2, so the two-sided exact p-value is 2/2 = 1. For the
        ``greater`` alternative +2 reaches -2 or beyond, so both qualify (p = 1);
        for ``less`` only the observed arrangement qualifies (p = 1/2).
        """
        two = column_randomization_test([1.0, -1.0], [1.0, 3.0])
        self.assertEqual(two.statistic, -2.0)
        self.assertEqual(two.p_value, 1.0)
        self.assertTrue(two.exact)
        less = column_randomization_test([1.0, -1.0], [1.0, 3.0], alternative="less")
        self.assertEqual(less.p_value, 0.5)
        greater = column_randomization_test(
            [1.0, -1.0], [1.0, 3.0], alternative="greater"
        )
        self.assertEqual(greater.p_value, 1.0)


if __name__ == "__main__":
    unittest.main()
