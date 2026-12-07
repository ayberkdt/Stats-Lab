"""Discrete causal tables must keep their documented contracts at the edges.

The checks cover the Simpson reversal flag at small outcome rates, a model
whose conditional rows are accepted within the documented tolerance, counts
whose total overflows, and the refusal of an unknown variable.

Expected values come from exact rational arithmetic (``fractions``) or from
the closed form written in the test. The kidney-stone counts are the ones of
the classic study of two treatments, used here as a table with a known
reversal: treatment B looks better when stone size is ignored and treatment A
is better within each size.

References:
    [REF-PEARL-2009, Section 6.1]. The reversal is the change of sign between
    the naive and the adjusted risk difference.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.stats.causal.discrete import (
    AdjustmentComparison,
    DiscreteCausalModel,
    JointTable,
    backdoor_adjustment,
    compare_naive_and_adjusted,
)

# (stone size Z, treatment X) -> (successes, patients); X = 1 is treatment A.
KIDNEY = {
    (0, 1): (81, 87),
    (0, 0): (234, 270),
    (1, 1): (192, 263),
    (1, 0): (55, 80),
}


def scaled_counts(
    data: dict[tuple[int, int], tuple[int, int]], scale: float
) -> dict[tuple[int, int, int], float]:
    """Return cell weights with every outcome rate multiplied by ``scale``.

    The weight of ``Y = 1`` in cell ``(z, x)`` is ``n r scale`` and that of
    ``Y = 0`` is ``n (1 - r scale)``, so ``P(Y = 1 | z, x) = r scale``.

    """
    cells: dict[tuple[int, int, int], float] = {}
    for (z, x), (successes, patients) in data.items():
        rate = successes / patients * scale
        cells[(z, x, 1)] = patients * rate
        cells[(z, x, 0)] = patients * (1.0 - rate)
    return cells


def exact_differences(
    data: dict[tuple[int, int], tuple[int, int]],
) -> tuple[Fraction, Fraction]:
    """Return the exact naive and adjusted risk differences of ``X = 1`` vs 0.

    References:
        [REF-PEARL-2009, Section 6.1]. ``P(Y|x)`` pools the cells of ``x``;
        the adjusted value averages the within-cell rates over ``P(z)``.

    """
    total = sum(n for _, n in data.values())
    naive = {}
    adjusted = {}
    for x in (0, 1):
        successes = sum(s for (_, xx), (s, _) in data.items() if xx == x)
        patients = sum(n for (_, xx), (_, n) in data.items() if xx == x)
        naive[x] = Fraction(successes, patients)
        adjusted[x] = sum(
            Fraction(sum(n for (zz, _), (_, n) in data.items() if zz == z), total)
            * Fraction(data[(z, x)][0], data[(z, x)][1])
            for z in (0, 1)
        )
    return naive[1] - naive[0], adjusted[1] - adjusted[0]


def compare(table: JointTable) -> AdjustmentComparison:
    """Return the comparison of treatment 1 against 0 for outcome value 1."""
    return compare_naive_and_adjusted(
        table, "X", "Y", ("Z",), outcome_value=1, treated=1, control=0
    )


class SimpsonReversalFlag(unittest.TestCase):
    """The reversal flag depends on the signs of the differences only."""

    SCALES = (1.0, 1e-5, 1e-50, 1e-100, 1e-170, 1e-200)

    def test_kidney_stones_reverse_at_every_scale(self) -> None:
        """Naive and adjusted differences have opposite signs at every rate scale."""
        naive, adjusted = exact_differences(KIDNEY)
        self.assertLess(naive, 0)
        self.assertGreater(adjusted, 0)
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                table = JointTable.from_counts(
                    ("Z", "X", "Y"), scaled_counts(KIDNEY, scale)
                )
                result = compare(table)
                self.assertTrue(result.reversal)
                self.assertAlmostEqual(
                    result.naive_difference / (scale * float(naive)), 1.0, delta=1e-9
                )
                self.assertAlmostEqual(
                    result.adjusted_difference / (scale * float(adjusted)),
                    1.0,
                    delta=1e-9,
                )

    def test_swapped_arms_reverse_as_well(self) -> None:
        """Exchanging treated and control flips both signs and keeps the flag."""
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                table = JointTable.from_counts(
                    ("Z", "X", "Y"), scaled_counts(KIDNEY, scale)
                )
                result = compare_naive_and_adjusted(
                    table, "X", "Y", ("Z",), outcome_value=1, treated=0, control=1
                )
                self.assertGreater(result.naive_difference, 0.0)
                self.assertLess(result.adjusted_difference, 0.0)
                self.assertTrue(result.reversal)

    def test_equal_signs_do_not_reverse(self) -> None:
        """Treatment A better both naively and within sizes is not a reversal."""
        data = {
            (0, 1): (90, 100),
            (0, 0): (80, 100),
            (1, 1): (70, 100),
            (1, 0): (60, 100),
        }
        naive, adjusted = exact_differences(data)
        self.assertGreater(naive, 0)
        self.assertGreater(adjusted, 0)
        for scale in self.SCALES:
            with self.subTest(scale=scale):
                table = JointTable.from_counts(
                    ("Z", "X", "Y"), scaled_counts(data, scale)
                )
                self.assertFalse(compare(table).reversal)

    def test_a_zero_difference_is_not_a_reversal(self) -> None:
        """Identical arms give zero differences and no reversal."""
        data = {(z, x): (50, 100) for z in (0, 1) for x in (0, 1)}
        for scale in (1.0, 1e-170):
            with self.subTest(scale=scale):
                table = JointTable.from_counts(
                    ("Z", "X", "Y"), scaled_counts(data, scale)
                )
                self.assertFalse(compare(table).reversal)


class RowsAcceptedWithinTheTolerance(unittest.TestCase):
    """A model the constructor accepts must give a joint law and interventions."""

    DOMAINS = {"A": (0, 1), "B": (0, 1), "C": (0, 1)}
    PARENTS = {"A": (), "B": (), "C": ()}

    def model(self, excess: float) -> DiscreteCausalModel:
        """Return three independent roots whose rows sum to ``1 + excess``."""
        row = (0.3 + excess * 0.3, 0.7 + excess * 0.7)
        return DiscreteCausalModel(
            self.DOMAINS, self.PARENTS, {name: {(): row} for name in self.DOMAINS}
        )

    def test_joint_is_the_product_of_the_normalised_rows(self) -> None:
        """Rows within 1e-9 of one are normalised, so the joint sums to one."""
        for excess in (9e-10, -9e-10, 1e-12, 0.0):
            with self.subTest(excess=excess):
                model = self.model(excess)
                row = model.tables["A"][()]
                self.assertAlmostEqual(math.fsum(row), 1.0, delta=1e-15)
                joint = model.joint()
                self.assertAlmostEqual(
                    math.fsum(joint.probabilities.values()), 1.0, delta=1e-14
                )
                for assignment, mass in joint.probabilities.items():
                    expected = math.prod(0.3 if v == 0 else 0.7 for v in assignment)
                    self.assertAlmostEqual(mass, expected, delta=1e-14)

    def test_every_derived_law_is_available(self) -> None:
        """The interventional laws and the mutilated model work as well."""
        model = self.model(9e-10)
        interventional = model.interventional_joint({"A": 0})
        self.assertAlmostEqual(
            math.fsum(interventional.probabilities.values()), 1.0, delta=1e-14
        )
        distribution = model.interventional_distribution("B", {"A": 0})
        self.assertAlmostEqual(distribution[0], 0.3, delta=1e-14)
        self.assertAlmostEqual(distribution[1], 0.7, delta=1e-14)
        mutilated = model.intervene({"A": 0}).joint()
        self.assertAlmostEqual(
            math.fsum(mutilated.probabilities.values()), 1.0, delta=1e-14
        )

    def test_a_row_beyond_the_tolerance_is_still_refused(self) -> None:
        """A row off by more than 1e-9 is refused by the constructor."""
        with self.assertRaises(ValueError):
            self.model(2e-9)


class CountsWithAnOverflowingTotal(unittest.TestCase):
    """Counts are scale free: only their ratios matter."""

    def test_huge_counts(self) -> None:
        """Two counts of 1e308 give probabilities one half each."""
        table = JointTable.from_counts(("A",), {(0,): 1e308, (1,): 1e308})
        self.assertEqual(table.probabilities[(0,)], 0.5)
        self.assertEqual(table.probabilities[(1,)], 0.5)

    def test_ratios_survive_every_scale(self) -> None:
        """Counts in the ratio 1:3 give 1/4 and 3/4 from 5e-324 up to 1e308."""
        for scale in (5e-324, 1e-300, 1e-100, 1.0, 1e100, 1e307):
            with self.subTest(scale=scale):
                table = JointTable.from_counts(("A",), {(0,): scale, (1,): 3.0 * scale})
                self.assertAlmostEqual(table.probabilities[(0,)], 0.25, delta=1e-15)
                self.assertAlmostEqual(table.probabilities[(1,)], 0.75, delta=1e-15)


class UnknownVariableOfTheComparison(unittest.TestCase):
    """An unknown variable raises ``KeyError``, a bad value ``ValueError``."""

    def table(self) -> JointTable:
        """Return a small table over ``X`` and ``Y``."""
        return JointTable.from_counts(
            ("X", "Y"), {(0, 0): 1, (0, 1): 1, (1, 0): 1, (1, 1): 2}
        )

    def test_unknown_outcome_variable(self) -> None:
        """An outcome that is not a variable raises ``KeyError``."""
        with self.assertRaises(KeyError) as caught:
            compare_naive_and_adjusted(
                self.table(), "X", "Q", (), outcome_value=1, treated=1, control=0
            )
        self.assertIn("unknown variable", str(caught.exception))

    def test_unknown_treatment_variable(self) -> None:
        """A treatment that is not a variable raises ``KeyError``."""
        with self.assertRaises(KeyError):
            compare_naive_and_adjusted(
                self.table(), "Q", "Y", (), outcome_value=1, treated=1, control=0
            )

    def test_outcome_value_outside_the_domain(self) -> None:
        """A value outside the outcome's domain stays a ``ValueError``."""
        with self.assertRaises(ValueError):
            compare_naive_and_adjusted(
                self.table(), "X", "Y", (), outcome_value=7, treated=1, control=0
            )

    def test_backdoor_adjustment_agrees(self) -> None:
        """The adjustment itself also refuses an unknown outcome variable."""
        with self.assertRaises(KeyError):
            backdoor_adjustment(self.table(), "X", "Q", (), 0)


if __name__ == "__main__":
    unittest.main()
