"""Guard branches of the discrete causal tables and adjustment formulas.

Every refusal of ``JointTable``, ``DiscreteCausalModel``, the backdoor and
frontdoor adjustments and ``compare_naive_and_adjusted`` is driven with an
input that violates exactly one documented condition, and the exception type
and a fragment naming the reason are asserted. The skipped-stratum shortcuts
of the two adjustment formulas are checked against values derived by hand in
each docstring from dyadic probabilities, so every number is exact in binary
floating point and the comparisons use a tolerance of 1e-12 only as headroom.

References:
    [REF-PEARL-2009, Sections 1.1 and 3.3], [REF-HERNAN-ROBINS-2020, Chapter 2].

"""

from __future__ import annotations

import unittest

from uncertis.stats.causal import (
    DiscreteCausalModel,
    JointTable,
    backdoor_adjustment,
    compare_naive_and_adjusted,
    frontdoor_adjustment,
)

BINARY = (0, 1)


def table(variables, probabilities):
    """Return a binary-domain joint table over ``variables``."""
    return JointTable(variables, {name: BINARY for name in variables}, probabilities)


class JointTableRefusalTests(unittest.TestCase):
    """Constructors of ``JointTable`` refuse each malformed input by reason."""

    def test_non_string_and_empty_names_are_type_errors(self) -> None:
        """A variable name must be a non-empty string."""
        with self.assertRaisesRegex(TypeError, "non-empty strings"):
            JointTable((1,), {1: BINARY}, {(0,): 1.0})
        with self.assertRaisesRegex(TypeError, "non-empty strings"):
            JointTable(("",), {"": BINARY}, {(0,): 1.0})

    def test_empty_and_repeated_domains(self) -> None:
        """A domain without values, or with a repeated value, is refused."""
        with self.assertRaisesRegex(ValueError, "is empty"):
            JointTable(("a",), {"a": ()}, {})
        with self.assertRaisesRegex(ValueError, "repeated values"):
            JointTable(("a",), {"a": (0, 0)}, {(0,): 1.0})

    def test_no_variables(self) -> None:
        """A table over zero variables is refused."""
        with self.assertRaisesRegex(ValueError, "at least one variable"):
            JointTable((), {}, {})

    def test_repeated_variable_names(self) -> None:
        """Assignment tuples need distinct variable names."""
        with self.assertRaisesRegex(ValueError, "distinct"):
            JointTable(("a", "a"), {"a": BINARY}, {(0, 0): 1.0})

    def test_domain_keys_must_match_variables(self) -> None:
        """A domain for an unlisted variable (or a missing one) is refused."""
        with self.assertRaisesRegex(ValueError, "exactly one entry"):
            JointTable(("a", "b"), {"a": BINARY}, {(0, 0): 1.0})

    def test_assignment_outside_domains(self) -> None:
        """A probability keyed by a value outside the domain is refused."""
        with self.assertRaisesRegex(ValueError, "invalid assignment"):
            JointTable(("a",), {"a": BINARY}, {(2,): 1.0})

    def test_total_not_one(self) -> None:
        """Masses 0.25 + 0.5 sum to 0.75, so the table is not normalized."""
        with self.assertRaisesRegex(ValueError, "sum to 0.75, not one"):
            JointTable(("a",), {"a": BINARY}, {(0,): 0.25, (1,): 0.5})

    def test_from_counts_refusals(self) -> None:
        """Counts need tuple keys of the right length and a positive total."""
        with self.assertRaisesRegex(ValueError, "must be a tuple"):
            JointTable.from_counts(("a", "b"), {(0,): 1.0})
        with self.assertRaisesRegex(ValueError, "must be a tuple"):
            JointTable.from_counts(("a",), {0: 1.0})
        with self.assertRaisesRegex(ValueError, "positive total"):
            JointTable.from_counts(("a",), {(0,): 0.0, (1,): 0.0})

    def test_from_counts_with_explicit_domains_keeps_unseen_values(self) -> None:
        """Counts 1 and 3 give masses 1/4 and 3/4; an unseen value has mass 0."""
        joint = JointTable.from_counts(
            ("a",), {(0,): 1.0, (1,): 3.0}, domains={"a": (0, 1, 2)}
        )
        self.assertEqual(joint.domains["a"], (0, 1, 2))
        self.assertEqual(dict(joint.probabilities), {(0,): 0.25, (1,): 0.75, (2,): 0.0})

    def test_unknown_variable_and_bad_value_in_queries(self) -> None:
        """Queries refuse an unknown variable and a value outside its domain."""
        joint = table(("a",), {(0,): 0.5, (1,): 0.5})
        with self.assertRaisesRegex(KeyError, "unknown variable"):
            joint.probability({"z": 0})
        with self.assertRaisesRegex(ValueError, "not in the domain"):
            joint.probability({"a": 7})

    def test_marginal_needs_a_variable(self) -> None:
        """An empty variable list has no marginal."""
        joint = table(("a",), {(0,): 0.5, (1,): 0.5})
        with self.assertRaisesRegex(ValueError, "at least one variable"):
            joint.marginal(())

    def test_conditional_target_and_given_overlap(self) -> None:
        """Conditioning on the target variable itself is refused."""
        joint = table(("a",), {(0,): 0.5, (1,): 0.5})
        with self.assertRaisesRegex(ValueError, "disjoint"):
            joint.conditional("a", {"a": 0})


class DiscreteCausalModelRefusalTests(unittest.TestCase):
    """Constructor and interventions of ``DiscreteCausalModel`` refuse by reason."""

    def root_tables(self):
        """Return a one-variable model's pieces: P(a=0) = 1/4."""
        return {"a": BINARY}, {"a": ()}, {"a": {(): (0.25, 0.75)}}

    def test_key_sets_must_agree(self) -> None:
        """Parents and tables must list exactly the variables of the domains."""
        domains, _, tables = self.root_tables()
        with self.assertRaisesRegex(ValueError, "share variable names"):
            DiscreteCausalModel(domains, {}, tables)

    def test_unknown_and_repeated_parents(self) -> None:
        """A parent must be a declared variable and may be listed once."""
        domains, _, tables = self.root_tables()
        with self.assertRaisesRegex(ValueError, "include unknown"):
            DiscreteCausalModel(domains, {"a": ("z",)}, tables)
        two = {"a": BINARY, "b": BINARY}
        tables_b = {
            "a": {(): (0.5, 0.5)},
            "b": {(0, 0): (0.5, 0.5)},
        }
        with self.assertRaisesRegex(ValueError, "repeat a name"):
            DiscreteCausalModel(two, {"a": (), "b": ("a", "a")}, tables_b)

    def test_row_length_must_match_domain(self) -> None:
        """A row of one entry for a binary variable is refused before its sum."""
        domains, parents, _ = self.root_tables()
        with self.assertRaisesRegex(ValueError, "needs 2 entries"):
            DiscreteCausalModel(domains, parents, {"a": {(): (1.0,)}})

    def test_intervention_unknown_variable_and_value(self) -> None:
        """``do`` on an unknown variable or an out-of-domain value is refused."""
        domains, parents, tables = self.root_tables()
        model = DiscreteCausalModel(domains, parents, tables)
        with self.assertRaisesRegex(KeyError, "unknown variable"):
            model.interventional_joint({"z": 0})
        with self.assertRaisesRegex(ValueError, "not in the domain"):
            model.interventional_joint({"a": 5})


class AdjustmentGuardTests(unittest.TestCase):
    """Backdoor, frontdoor and comparison guards and zero-mass shortcuts."""

    def test_names_must_be_distinct(self) -> None:
        """Treatment equal to outcome is refused by name overlap."""
        joint = table(("x", "y"), {(0, 0): 0.5, (1, 1): 0.5})
        with self.assertRaisesRegex(ValueError, "must be distinct"):
            backdoor_adjustment(joint, "x", "x", (), 1)

    def test_backdoor_treatment_value_outside_domain(self) -> None:
        """A treatment value outside the domain is refused."""
        joint = table(("x", "y"), {(0, 0): 0.5, (1, 1): 0.5})
        with self.assertRaisesRegex(ValueError, "not in the domain"):
            backdoor_adjustment(joint, "x", "y", (), 9)

    def test_backdoor_skips_a_stratum_of_zero_mass(self) -> None:
        """A covariate value that never occurs contributes nothing.

        Variables (z, x, y), z is always 0 with
        P(0,0,0) = 1/4, P(0,0,1) = 1/4, P(0,1,0) = 1/8, P(0,1,1) = 3/8.
        With the stratum z = 1 skipped, P(y = 1 | do(x = 1)) =
        P(y = 1 | x = 1, z = 0) = (3/8) / (1/2) = 3/4.
        """
        joint = table(
            ("z", "x", "y"),
            {(0, 0, 0): 0.25, (0, 0, 1): 0.25, (0, 1, 0): 0.125, (0, 1, 1): 0.375},
        )
        law = backdoor_adjustment(joint, "x", "y", ("z",), 1)
        self.assertAlmostEqual(law[1], 0.75, delta=1e-12)
        self.assertAlmostEqual(law[0], 0.25, delta=1e-12)

    def test_frontdoor_needs_mediators(self) -> None:
        """An empty mediator set is refused."""
        joint = table(("x", "m", "y"), {(0, 0, 0): 1.0})
        with self.assertRaisesRegex(ValueError, "mediators must be non-empty"):
            frontdoor_adjustment(joint, "x", "y", (), 0)

    def test_frontdoor_treatment_value_outside_domain(self) -> None:
        """A treatment value outside the domain is refused."""
        joint = table(("x", "m", "y"), {(0, 0, 0): 1.0})
        with self.assertRaisesRegex(ValueError, "not in the domain"):
            frontdoor_adjustment(joint, "x", "y", ("m",), 4)

    def test_frontdoor_treatment_value_of_zero_mass(self) -> None:
        """A treatment value with P(x) = 0 fails positivity."""
        joint = table(("x", "m", "y"), {(0, 0, 0): 1.0})
        with self.assertRaisesRegex(ValueError, "positivity fails: P"):
            frontdoor_adjustment(joint, "x", "y", ("m",), 1)

    def test_frontdoor_skips_treatment_value_of_zero_mass(self) -> None:
        """A treatment value that never occurs is left out of the x' sum.

        Variables (x, m, y), x is always 0 with P(0,0,0) = 1/8, P(0,0,1) = 3/8,
        P(0,1,0) = 1/4, P(0,1,1) = 1/4. Then P(m) = 1/2 each, P(y=1 | m=0) = 3/4
        and P(y=1 | m=1) = 1/2, so for x = 0
        P(y = 1) = 1/2 * 3/4 + 1/2 * 1/2 = 5/8.
        """
        joint = table(
            ("x", "m", "y"),
            {(0, 0, 0): 0.125, (0, 0, 1): 0.375, (0, 1, 0): 0.25, (0, 1, 1): 0.25},
        )
        law = frontdoor_adjustment(joint, "x", "y", ("m",), 0)
        self.assertAlmostEqual(law[1], 0.625, delta=1e-12)
        self.assertAlmostEqual(law[0], 0.375, delta=1e-12)

    def test_frontdoor_skips_a_mediator_value_of_zero_mass(self) -> None:
        """A mediator value that never occurs given x is left out.

        Variables (x, m, y), m is always 0 with P(0,0,0) = P(0,0,1) = 1/8,
        P(1,0,0) = 1/4, P(1,0,1) = 1/2. For x = 0, P(m = 0 | x) = 1 and
        P(y = 1) = P(x'=0) P(y=1|0,0) + P(x'=1) P(y=1|1,0)
                 = 1/4 * 1/2 + 3/4 * 2/3 = 5/8.
        """
        joint = table(
            ("x", "m", "y"),
            {(0, 0, 0): 0.125, (0, 0, 1): 0.125, (1, 0, 0): 0.25, (1, 0, 1): 0.5},
        )
        law = frontdoor_adjustment(joint, "x", "y", ("m",), 0)
        self.assertAlmostEqual(law[1], 0.625, delta=1e-12)
        self.assertAlmostEqual(law[0], 0.375, delta=1e-12)

    def test_frontdoor_positivity_failure(self) -> None:
        """P(x = 1, m = 1) = 0 while P(m = 1 | x = 0) > 0 breaks positivity.

        The x' = 1 term of the adjustment would need P(y | x = 1, m = 1).
        """
        joint = table(
            ("x", "m", "y"),
            {
                (0, 0, 0): 0.125,
                (0, 0, 1): 0.125,
                (0, 1, 0): 0.25,
                (0, 1, 1): 0.25,
                (1, 0, 0): 0.125,
                (1, 0, 1): 0.125,
            },
        )
        with self.assertRaisesRegex(ValueError, "positivity fails: P"):
            frontdoor_adjustment(joint, "x", "y", ("m",), 0)

    def test_compare_refuses_an_outcome_value_outside_the_domain(self) -> None:
        """An outcome value that is not in the outcome's domain is refused."""
        joint = table(("x", "y"), {(0, 0): 0.5, (1, 1): 0.5})
        with self.assertRaisesRegex(ValueError, "is not a value of"):
            compare_naive_and_adjusted(
                joint, "x", "y", (), outcome_value=5, treated=1, control=0
            )


if __name__ == "__main__":
    unittest.main()
