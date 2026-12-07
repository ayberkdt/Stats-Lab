"""Guard branches of the discrete-site enumeration records of the PPL.

The records (:class:`DiscreteConditional`, :class:`EnumerationGroup`,
:class:`MarkovGroup`) are built by hand so that every expected value is a
brute-force sum over the paths, written out in the test docstrings:

* a truncated Poisson(2) on ``{0, ..., 3}`` has the weights ``1, 2, 2, 4/3``
  (``2^k / k!``) with total ``19/3``, so the masses are
  ``3/19, 6/19, 6/19, 4/19``;
* a two-step chain with initial weights ``(1, 3)`` and transition weights
  ``((2, 1), (1, 4))`` has the four path weights ``2, 1, 3, 12`` with total
  ``18``, hence step marginals ``(3/18, 15/18)`` and ``(5/18, 13/18)``;
* the most probable configuration is the one with the largest log-weight.
"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Categorical, IntegerSupport, Poisson
from uncertis.stats.inference.ppl import ModelSpecificationError
from uncertis.stats.inference.ppl._discrete import (
    ENUMERATION_LIMIT,
    DiscreteConditional,
    EnumerationGroup,
    LocalEnumeration,
    MarkovGroup,
    TruncatedDiscrete,
    _categorical,
    _group_support,
    finite_support_values,
    log_sum_exp,
    most_probable,
    normalized,
    recover_discrete,
)

_INF = math.inf


class _FixedGenerator:
    """A stand-in generator whose uniform draw is the largest value below one."""

    def random(self) -> float:
        """Return ``1 - 2^-53``."""
        return 1.0 - 2.0**-53


def _chain(initial_weights, transition_weights, names, children=()) -> MarkovGroup:
    """Build a two-step binary chain from positive weights (not log-weights)."""
    return MarkovGroup(
        name="chain",
        names=names,
        supports=(((0, 1),), ((0, 1),)),
        configurations=(((0,), (1,)), ((0,), (1,))),
        initial=tuple(math.log(w) if w > 0 else -_INF for w in initial_weights),
        transitions=(
            tuple(
                tuple(math.log(w) if w > 0 else -_INF for w in row)
                for row in transition_weights
            ),
        ),
        children=children,
    )


def _global(groups) -> DiscreteConditional:
    """Wrap groups in a conditional with one empty global configuration."""
    return DiscreteConditional((), (), ((),), (0.0,), (tuple(groups),))


class NumericalHelperTest(unittest.TestCase):
    """The log-sum-exp and normalisation helpers."""

    def test_log_sum_exp_of_only_negative_infinity_is_negative_infinity(self) -> None:
        """No finite term: the sum is zero and its logarithm is ``-inf``."""
        self.assertEqual(log_sum_exp([-_INF, -_INF]), -_INF)
        self.assertEqual(log_sum_exp([]), -_INF)

    def test_log_sum_exp_with_positive_infinity_is_positive_infinity(self) -> None:
        """One infinite term dominates every finite one."""
        self.assertEqual(log_sum_exp([_INF, 1.0]), _INF)

    def test_log_sum_exp_of_equal_terms(self) -> None:
        """``log(e^0 + e^0) = log 2``; the tolerance is two ulps of ``log 2``."""
        self.assertAlmostEqual(log_sum_exp([0.0, 0.0]), math.log(2.0), delta=2e-16)

    def test_normalized_refuses_all_zero_weights(self) -> None:
        """When every log-weight is ``-inf`` there is nothing to normalise."""
        with self.assertRaisesRegex(ValueError, "zero probability"):
            normalized([-_INF, -_INF])

    def test_normalized_sums_to_one(self) -> None:
        """Weights ``e^0`` and ``e^log 3`` normalise to ``1/4`` and ``3/4``."""
        values = normalized([0.0, math.log(3.0)])
        self.assertAlmostEqual(values[0], 0.25, delta=1e-15)
        self.assertAlmostEqual(values[1], 0.75, delta=1e-15)

    def test_categorical_fallback_never_returns_a_zero_weight_index(self) -> None:
        """Rounding can leave the running sum below the target.

        For weights ``(1e16, 1, 1, 0)`` the running sum stays ``1e16`` (each
        added ``1`` is below half the spacing) while the exact total is
        ``1e16 + 2``; the uniform draw ``1 - 2^-53`` puts the target at
        ``1e16`` after rounding, not below the running sum. The routine must
        then return the last index of positive weight, never index 3.
        """
        index = _categorical((1e16, 1.0, 1.0, 0.0), _FixedGenerator())  # type: ignore[arg-type]
        self.assertEqual(index, 2)


class SupportTest(unittest.TestCase):
    """Support enumeration limits and the truncated discrete law."""

    def test_large_integer_support_is_refused(self) -> None:
        """More than the enumeration limit of values cannot be enumerated."""
        with self.assertRaisesRegex(ModelSpecificationError, "at most 4096"):
            finite_support_values(IntegerSupport(0, 10**6), "s")

    def test_truncation_range_is_limited(self) -> None:
        """A range wider than the enumeration limit is refused."""
        with self.assertRaisesRegex(ValueError, "at most 4096 values"):
            TruncatedDiscrete(Poisson(2.0), 0, ENUMERATION_LIMIT + 5)

    def test_truncation_to_zero_probability_is_refused(self) -> None:
        """A base law with no mass on ``{5, 6}`` cannot be renormalised."""
        with self.assertRaisesRegex(ValueError, "zero probability"):
            TruncatedDiscrete(Categorical({0: 0.5, 1: 0.5}), 5, 6)

    def test_truncated_poisson_masses_are_renormalised_weights(self) -> None:
        """Masses ``3/19, 6/19, 6/19, 4/19`` from weights ``2^k / k!``.

        The tolerance of ``1e-12`` relative covers the exponential and the
        logarithm in the tabulation.
        """
        law = TruncatedDiscrete(Poisson(2.0), 0, 3)
        for k, expected in enumerate((3 / 19, 6 / 19, 6 / 19, 4 / 19)):
            self.assertAlmostEqual(law.pmf(k) / expected, 1.0, delta=1e-12)

    def test_values_outside_the_range_or_not_integers_have_zero_mass(self) -> None:
        """Out-of-range integers, floats and booleans are impossible."""
        law = TruncatedDiscrete(Poisson(2.0), 0, 3)
        self.assertEqual(law.log_pmf(4), -_INF)
        self.assertEqual(law.log_pmf(-1), -_INF)
        self.assertEqual(law.log_pmf(1.0), -_INF)  # type: ignore[arg-type]
        self.assertEqual(law.log_pmf(True), -_INF)
        self.assertEqual(law.pmf(4), 0.0)


class LocalEnumerationTest(unittest.TestCase):
    """The per-iteration configuration counter."""

    def test_too_many_configurations_in_one_iteration_are_refused(self) -> None:
        """Thirteen binary sites make ``2^13 = 8192`` configurations."""
        state = LocalEnumeration()
        with self.assertRaisesRegex(ModelSpecificationError, "at most 4096"):
            for i in range(13):
                state.index_for(f"z{i}", (0, 1))


class MostProbableTest(unittest.TestCase):
    """Max-product recovery over hand-built configurations."""

    def test_zero_weight_configurations_are_skipped_and_the_best_wins(self) -> None:
        """Log-weights ``(-inf, -0.2, -1, -3)``: the second configuration wins.

        It declares ``a = 1`` and leaves ``b`` undeclared (index ``-1``), so
        ``b`` is omitted from the answer.
        """
        conditional = DiscreteConditional(
            ("a", "b"),
            ((0, 1), (10, 20)),
            ((0, 0), (1, -1), (0, 1), (1, 0)),
            (-_INF, -0.2, -1.0, -3.0),
            ((), (), (), ()),
        )
        self.assertEqual(most_probable(conditional), {"a": 1})

    def test_later_better_configuration_replaces_the_earlier_one(self) -> None:
        """Log-weights ``(-3, -1)``: the second configuration wins, ``a = 1``."""
        conditional = DiscreteConditional(
            ("a",), ((0, 1),), ((0,), (1,)), (-3.0, -1.0), ((), ())
        )
        self.assertEqual(most_probable(conditional), {"a": 1})

    def test_all_zero_weights_are_refused(self) -> None:
        """When no configuration has positive probability there is no mode."""
        conditional = DiscreteConditional(
            ("a",), ((0, 1),), ((0,), (1,)), (-_INF, math.nan), ((), ())
        )
        with self.assertRaisesRegex(ValueError, "zero probability"):
            most_probable(conditional)


class RecoverDiscreteTest(unittest.TestCase):
    """Drawing and probabilities from hand-built records."""

    def test_undeclared_site_is_none_and_its_probabilities_sum_to_presence(
        self,
    ) -> None:
        """Weights ``1/2, 1/4, 1/4`` for configurations ``(1, -), (2, 0), (2, 1)``.

        The site ``z`` is undeclared in the first configuration, so its two
        conditional probabilities are ``1/4`` each, summing to the
        probability ``1/2`` that it is declared; a draw has ``z = None``
        exactly when the drawn configuration has ``k = 1``.
        """
        conditional = DiscreteConditional(
            ("k", "z"),
            ((1, 2), (0, 1)),
            ((0, -1), (1, 0), (1, 1)),
            (math.log(0.5), math.log(0.25), math.log(0.25)),
            ((), (), ()),
        )
        draws = recover_discrete([conditional] * 20, 3)
        for k, z in zip(draws.draws["k"], draws.draws["z"], strict=True):
            self.assertEqual(z is None, k == 1)
        for row in draws.probabilities["z"]:
            self.assertAlmostEqual(row[0], 0.25, delta=1e-12)
            self.assertAlmostEqual(row[1], 0.25, delta=1e-12)
        self.assertEqual(draws.names, ("k", "z"))
        self.assertAlmostEqual(math.fsum(draws.marginal("z")), 0.5, delta=1e-12)

    def test_chain_marginals_are_the_brute_force_sums(self) -> None:
        """Step marginals ``(3/18, 15/18)`` and ``(5/18, 13/18)``.

        The four path weights ``w_ij = a_i t_ij`` are ``2, 1, 3, 12``.
        """
        chain = _chain((1, 3), ((2, 1), (1, 4)), (("s0",), ("s1",)))
        draws = recover_discrete([_global([chain])] * 3, 4)
        first, second = draws.probabilities["s0"][0], draws.probabilities["s1"][0]
        for got, want in zip(first, (3 / 18, 15 / 18), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for got, want in zip(second, (5 / 18, 13 / 18), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertEqual(
            set(draws.draws["s0"]) | set(draws.draws["s1"]) <= {0, 1}, True
        )

    def test_chain_with_nested_groups_skips_impossible_states(self) -> None:
        """A state of probability zero contributes none of its nested groups.

        Initial weights ``(1, 0)`` make step 0 certain to be in state 0; its
        nested site ``w`` has two equal branches, so ``P(w) = (1/2, 1/2)``.
        At step 1 the transitions ``((1, 0), (1, 1))`` leave state 0 only
        towards state 0, and the nested group of the impossible pair
        ``(0, 1)`` carries no probability into the result.
        """
        branch = EnumerationGroup(("w",), ((0, 1),), ((0,), (1,)), (0.0, 0.0), (), ())
        impossible = EnumerationGroup(
            ("v",), ((0, 1),), ((0,), (1,)), (0.0, 0.0), (), ()
        )
        children = (((branch,), ()), ((), (impossible,), (), ()))
        chain = _chain((1, 0), ((1, 0), (1, 1)), (("s0",), ("s1",)), children=children)
        draws = recover_discrete([_global([chain])], 5)
        self.assertAlmostEqual(draws.probabilities["w"][0][0], 0.5, delta=1e-12)
        self.assertAlmostEqual(draws.probabilities["w"][0][1], 0.5, delta=1e-12)
        self.assertAlmostEqual(math.fsum(draws.probabilities["w"][0]), 1.0, delta=1e-12)

    def test_support_of_an_undrawn_nested_site_is_found_in_the_tree(self) -> None:
        """A site only declared in a branch that is not drawn still has a support.

        The outer iteration has two branches with log-weights ``(0, -30)``;
        the chain lives in the second branch and is almost never drawn, yet
        its site ``s0`` must appear with its support ``(0, 1)`` and with the
        probability ``p_1 * (3/18, 15/18)`` where ``p_1 = e^-30 / (1 + e^-30)``.
        """
        chain = _chain((1, 3), ((2, 1), (1, 4)), (("s0",), ("s1",)))
        outer = EnumerationGroup(
            ("g",), ((0, 1),), ((0,), (1,)), (0.0, -30.0), ((), (chain,)), ()
        )
        draws = recover_discrete([_global([outer])], 6)
        self.assertEqual(draws.supports["s0"], (0, 1))
        branch_probability = math.exp(-30.0) / (1.0 + math.exp(-30.0))
        row = draws.probabilities["s0"][0]
        self.assertAlmostEqual(row[0] / (branch_probability * 3 / 18), 1.0, delta=1e-9)
        self.assertAlmostEqual(row[1] / (branch_probability * 15 / 18), 1.0, delta=1e-9)

    def test_group_support_finds_chain_and_nested_sites_and_refuses_unknown(
        self,
    ) -> None:
        """The support lookup walks plate branches and chain steps."""
        chain = _chain((1, 3), ((2, 1), (1, 4)), (("s0",), ("s1",)))
        outer = EnumerationGroup(
            ("g",), ((0, 1),), ((0,), (1,)), (0.0, 0.0), ((), (chain,)), ()
        )
        conditional = _global([outer])
        self.assertEqual(_group_support(conditional, "g"), (0, 1))
        self.assertEqual(_group_support(conditional, "s1"), (0, 1))
        with self.assertRaises(KeyError):
            _group_support(conditional, "missing")

    def test_group_support_looks_inside_the_groups_nested_in_a_chain(self) -> None:
        """A site declared under a chain step is found through the chain."""
        inner = EnumerationGroup(("w",), ((5, 6),), ((0,), (1,)), (0.0, 0.0), (), ())
        chain = _chain(
            (1, 1),
            ((1, 1), (1, 1)),
            (("s0",), ("s1",)),
            children=(((inner,), ()), ((), (), (), ())),
        )
        self.assertEqual(_group_support(_global([chain]), "w"), (5, 6))


if __name__ == "__main__":
    unittest.main()
