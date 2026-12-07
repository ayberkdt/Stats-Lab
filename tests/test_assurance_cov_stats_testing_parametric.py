"""Guard branches of the parametric tests: refusals and degenerate shortcuts.

Every refusal is driven through the public routine and checked for the
exception type and for a fragment of the message that names the reason. The
branches that return a value are checked against hand derivations written in
the test docstrings:

* the paired equivalence test must equal the one-sample equivalence test of the
  differences, because the two analyse the same numbers;
* Fisher's exact test on ``[[3, 0], [1, 2]]`` has the hypergeometric masses
  ``3/15, 9/15, 3/15`` on ``k = 1, 2, 3``, from which every p-value follows by
  addition;
* an ANOVA whose group means coincide has ``SS_between = 0``, hence ``F = 0``,
  ``p = 1`` and ``eta^2 = 0``.
"""

from __future__ import annotations

import math
import unittest
import warnings
from fractions import Fraction

from uncertis.stats.inference.testing import parametric
from uncertis.stats.inference.testing.confidence import ConfidenceInterval
from uncertis.stats.inference.testing.parametric import (
    InputRoundingWarning,
    TTestResult,
    binomial_test,
    chi_square_goodness_of_fit,
    chi_square_independence_test,
    fisher_exact_test,
    one_way_anova,
    tost_equivalence_test,
    two_sample_t_test,
    welch_satterthwaite_df,
)


class ResultAndHelperGuardTest(unittest.TestCase):
    """Validation done by the result record and by the small helpers."""

    def test_t_result_refuses_non_positive_degrees_of_freedom(self) -> None:
        """A t-test record with zero degrees of freedom is refused."""
        interval = ConfidenceInterval(0.0, 1.0, 0.95, "label")
        with self.assertRaisesRegex(ValueError, "df must be positive"):
            TTestResult(
                1.0, 0.5, 0.0, "two-sided", "m", 0.5, 0.1, 0.0, interval, 0.1, (3,)
            )

    def test_welch_df_refuses_small_sizes(self) -> None:
        """Welch degrees of freedom need at least two observations per sample."""
        with self.assertRaisesRegex(ValueError, "at least two"):
            welch_satterthwaite_df(1.0, 1, 1.0, 5)
        with self.assertRaisesRegex(ValueError, "at least two"):
            welch_satterthwaite_df(1.0, 5, 1.0, 0)

    def test_welch_df_refuses_negative_variance(self) -> None:
        """A negative sample variance cannot exist."""
        with self.assertRaisesRegex(ValueError, "non-negative"):
            welch_satterthwaite_df(-1.0, 4, 1.0, 4)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            welch_satterthwaite_df(1.0, 4, -1e-9, 4)

    def test_scale_exponent_of_constant_data_is_zero(self) -> None:
        """Data with no spread need no rescaling, whatever their size.

        ``math.frexp(0.0)`` would give exponent zero too, but the helper must
        not take the logarithm of a zero spread; a constant group is refused
        by the public tests, so the helper is called directly.
        """
        self.assertEqual(parametric._scale_exponent((1e300, 1e300), (1e300,)), 0)
        self.assertEqual(parametric._scale_exponent((0.0, 0.0)), 0)


class TTestGuardTest(unittest.TestCase):
    """Refusals of the two-sample and equivalence tests."""

    def test_two_sample_needs_two_observations_each(self) -> None:
        """One observation in either sample is refused by name."""
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            two_sample_t_test([1.0], [1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "at least two observations"):
            two_sample_t_test([1.0, 2.0, 3.0], [4.0])

    def test_two_sample_refuses_two_constant_samples(self) -> None:
        """Two constant samples have zero standard error, so t is undefined."""
        with self.assertRaisesRegex(ValueError, "both samples are constant"):
            two_sample_t_test([2.0, 2.0, 2.0], [5.0, 5.0])

    def test_one_constant_sample_is_still_allowed(self) -> None:
        """Only the pair of constant samples is refused, one is fine.

        With ``a = (2, 2, 2)`` and ``b = (1, 2, 3)`` the means are 2 and 2, the
        variances are 0 and 1, so the Welch statistic is ``0 / sqrt(1/3) = 0``
        and its degrees of freedom are ``(1/3)^2 / ((1/3)^2 / 2) = 2``.
        """
        result = two_sample_t_test([2.0, 2.0, 2.0], [1.0, 2.0, 3.0])
        self.assertEqual(result.statistic, 0.0)
        self.assertAlmostEqual(result.df, 2.0, places=12)

    def test_tost_refuses_alpha_of_one_half_or_more(self) -> None:
        """Each one-sided test needs a level below one half."""
        with self.assertRaisesRegex(ValueError, "alpha must be below one half"):
            tost_equivalence_test(
                [1.0, 2.0, 3.0], lower_bound=-1.0, upper_bound=1.0, alpha=0.5
            )

    def test_paired_tost_without_second_sample_is_refused(self) -> None:
        """The paired flag names a second sample, so omitting it is an error."""
        with self.assertRaisesRegex(ValueError, "requires a second sample"):
            tost_equivalence_test(
                [1.0, 2.0, 3.0], lower_bound=-1.0, upper_bound=1.0, paired=True
            )

    def test_paired_tost_equals_one_sample_tost_of_differences(self) -> None:
        """Paired equivalence analyses ``first - second`` as one sample.

        The differences below are exact in binary64, so the two analyses see
        identical numbers and every reported quantity must agree exactly.
        """
        first = [5.5, 6.0, 7.25, 8.0, 6.75]
        second = [5.0, 6.5, 6.75, 7.0, 6.0]
        differences = [x - y for x, y in zip(first, second, strict=True)]
        paired = tost_equivalence_test(
            first, second, lower_bound=-2.0, upper_bound=2.0, paired=True
        )
        single = tost_equivalence_test(differences, lower_bound=-2.0, upper_bound=2.0)
        self.assertEqual(paired.method, "paired TOST")
        self.assertEqual(single.method, "one-sample TOST")
        self.assertEqual(paired.estimate, single.estimate)
        self.assertEqual(paired.standard_error, single.standard_error)
        self.assertEqual(paired.df, 4.0)
        self.assertEqual(paired.lower_statistic, single.lower_statistic)
        self.assertEqual(paired.upper_statistic, single.upper_statistic)
        self.assertEqual(paired.p_value, single.p_value)
        self.assertEqual(paired.equivalent, single.equivalent)


class ChiSquareGuardTest(unittest.TestCase):
    """Validation of counts, probabilities and tables."""

    def test_count_must_be_real_and_non_negative(self) -> None:
        """Booleans and strings are the wrong type, negatives the wrong value."""
        with self.assertRaisesRegex(TypeError, r"observed\[1\] must be a real count"):
            chi_square_goodness_of_fit([3, True])
        with self.assertRaisesRegex(TypeError, "real count"):
            chi_square_goodness_of_fit([3, "4"])
        with self.assertRaisesRegex(ValueError, "non-negative finite count"):
            chi_square_goodness_of_fit([3, -1])
        with self.assertRaisesRegex(ValueError, "non-negative finite count"):
            chi_square_goodness_of_fit([3, math.inf])

    def test_goodness_of_fit_needs_two_categories(self) -> None:
        """A single category has no degrees of freedom."""
        with self.assertRaisesRegex(ValueError, "at least two categories"):
            chi_square_goodness_of_fit([10])

    def test_goodness_of_fit_needs_positive_total(self) -> None:
        """All-zero counts carry no data."""
        with self.assertRaisesRegex(ValueError, "positive total"):
            chi_square_goodness_of_fit([0, 0, 0])

    def test_probabilities_must_match_categories(self) -> None:
        """Three null probabilities for two categories are refused."""
        with self.assertRaisesRegex(ValueError, "match the number of categories"):
            chi_square_goodness_of_fit([4, 6], [0.2, 0.3, 0.5])

    def test_zero_null_probability_is_refused(self) -> None:
        """A zero null probability would divide by a zero expected count."""
        with self.assertRaisesRegex(ValueError, "null probabilities must be positive"):
            chi_square_goodness_of_fit([4, 6], [0.0, 1.0])

    def test_degrees_of_freedom_must_stay_positive(self) -> None:
        """Estimating as many parameters as ``k - 1`` leaves no degrees of freedom."""
        with self.assertRaisesRegex(ValueError, "degrees of freedom must be positive"):
            chi_square_goodness_of_fit([4, 6, 5], estimated_parameters=2)

    def test_independence_table_shape_is_checked(self) -> None:
        """Ragged tables, a single column and an empty column are refused."""
        with self.assertRaisesRegex(ValueError, "rectangular"):
            chi_square_independence_test([[1, 2, 3], [4, 5]])
        with self.assertRaisesRegex(ValueError, "at least two columns"):
            chi_square_independence_test([[1], [2]])
        with self.assertRaisesRegex(ValueError, "columns must have positive totals"):
            chi_square_independence_test([[1, 0], [2, 0]])


class FisherAndBinomialGuardTest(unittest.TestCase):
    """Refusals and the infinite odds ratio of the exact tests."""

    def test_fisher_needs_a_two_by_two_table(self) -> None:
        """A 2 x 3 or 3 x 2 table is refused."""
        with self.assertRaisesRegex(ValueError, r"2 x 2 table"):
            fisher_exact_test([[1, 2, 3], [4, 5, 6]])
        with self.assertRaisesRegex(ValueError, r"2 x 2 table"):
            fisher_exact_test([[1, 2], [3, 4], [5, 6]])

    def test_fisher_refuses_empty_margin(self) -> None:
        """A zero row or column total leaves no table to condition on."""
        with self.assertRaisesRegex(ValueError, "margins must be positive"):
            fisher_exact_test([[0, 0], [3, 4]])
        with self.assertRaisesRegex(ValueError, "margins must be positive"):
            fisher_exact_test([[2, 0], [3, 0]])

    def test_fisher_odds_ratio_is_infinite_with_an_empty_off_diagonal(self) -> None:
        """``[[3, 0], [1, 2]]`` has ``b = 0``, so the odds ratio is infinite.

        With row totals 3 and 3 and first column total 4, ``k`` runs over
        1..3 with masses ``C(3,k) C(3,4-k) / C(6,4) = 3/15, 9/15, 3/15``. The
        observed ``a = 3`` gives ``P(X >= 3) = 3/15``, ``P(X <= 3) = 1`` and
        the two-sided sum of masses not above ``3/15`` is ``6/15``.
        """
        table = [[3, 0], [1, 2]]
        two_sided = fisher_exact_test(table)
        self.assertEqual(two_sided.odds_ratio, math.inf)
        self.assertAlmostEqual(two_sided.p_value, 6 / 15, places=14)
        self.assertAlmostEqual(
            fisher_exact_test(table, alternative="greater").p_value, 3 / 15, places=14
        )
        self.assertAlmostEqual(
            fisher_exact_test(table, alternative="less").p_value, 1.0, places=14
        )

    def test_binomial_test_refuses_zero_trials(self) -> None:
        """Without trials there is nothing to test."""
        with self.assertRaisesRegex(ValueError, "trials must be positive"):
            binomial_test(0, 0)

    def test_binomial_test_refuses_more_successes_than_trials(self) -> None:
        """Successes cannot exceed trials."""
        with self.assertRaisesRegex(ValueError, "must not exceed trials"):
            binomial_test(6, 5)


class AnovaGuardTest(unittest.TestCase):
    """Refusals and special data layouts of the one-way ANOVA."""

    def test_total_observations_must_exceed_groups(self) -> None:
        """Two groups of one observation leave no degrees of freedom within."""
        with self.assertRaisesRegex(ValueError, "must exceed the number of groups"):
            one_way_anova([1.0], [2.0])

    def test_one_shot_iterables_give_the_same_result_as_lists(self) -> None:
        """Generators are materialised and the result equals the list result."""
        groups = ([1.0, 2.0, 4.0], [3.0, 5.0, 8.0], [2.0, 9.0, 7.0])
        from_lists = one_way_anova(*groups)
        from_iterators = one_way_anova(*(iter(group) for group in groups))
        self.assertEqual(from_lists.statistic, from_iterators.statistic)
        self.assertEqual(from_lists.p_value, from_iterators.p_value)

    def test_non_finite_float_next_to_exact_values_is_refused(self) -> None:
        """An infinite float among rational observations is not an observation."""
        with self.assertRaisesRegex(ValueError, "must be finite"):
            one_way_anova([Fraction(1, 2), math.inf, 3], [1, 2, 3])

    def test_equal_group_means_give_zero_f(self) -> None:
        """Groups with the same mean have ``SS_between = 0``.

        Both groups hold ``1e10 + {0.5, 2.5}``: the common mean is the same
        and ``SS_within = 4``, so ``F = 0`` and ``p = 1``. The values are not
        integers and sit near ``1e10`` where half an ulp is ``9.5e-7``, so the
        rounding-sensitivity bound is above ``1e-6`` and the warning fires.
        """
        group = [1e10 + 0.5, 1e10 + 2.5]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = one_way_anova(group, list(group))
        self.assertEqual(result.statistic, 0.0)
        self.assertEqual(result.ss_between, 0.0)
        self.assertEqual(result.ss_within, 4.0)
        self.assertAlmostEqual(result.p_value, 1.0, places=12)
        self.assertEqual(result.eta_squared, 0.0)
        self.assertTrue(
            any(issubclass(item.category, InputRoundingWarning) for item in caught)
        )


if __name__ == "__main__":
    unittest.main()
