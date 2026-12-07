"""Guard branches of the semi-Markov process module.

The cases drive construction refusals, label lookups, time-zero shortcuts, the
first-passage special cases (infinite, zero, trapped-but-unreachable classes),
the structure accessors and the simulation guards of
``uncertis.stats.processes.semi_markov``. Expected values are hand derivations
with uniform and exponential sojourn laws (means 1 and 1/2 are exact), a jump
matrix read off the kernel, and the identity ``Q_ij(t) = p_ij F_ij(t)`` with
``F`` the uniform CDF ``t / 2``.

References:
    [REF-LIMNIOS-OPRISAN-2001, Chapters 2-5] for the kernel, the embedded
    chain and mean first-passage times.

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.distributions import Exponential, Uniform
from uncertis.stats.processes import ContinuousTimeMarkovChain, SemiMarkovProcess


class NoMean:
    """A sojourn law with a CDF and no ``mean`` attribute."""

    def cdf(self, x: float) -> float:
        """Return the uniform ``(0, 2)`` CDF."""
        return min(1.0, max(0.0, x / 2.0))


class AtomAtZero:
    """A sojourn law with mean 1 and probability 1/2 at or below zero."""

    mean = 1.0

    def cdf(self, x: float) -> float:
        """Return a CDF that is already 1/2 at zero."""
        return 0.5 if x <= 0.0 else min(1.0, 0.5 + x / 4.0)


class NoQuantile:
    """A sojourn law with CDF and mean but no inverse CDF."""

    mean = 1.0

    def cdf(self, x: float) -> float:
        """Return the uniform ``(0, 2)`` CDF."""
        return min(1.0, max(0.0, x / 2.0))


def one_way() -> SemiMarkovProcess:
    """Return ``a -> b`` with a uniform ``(0, 2)`` sojourn (mean 1)."""
    return SemiMarkovProcess(("a", "b"), {("a", "b"): (1.0, Uniform(0.0, 2.0))})


def split() -> SemiMarkovProcess:
    """Return ``a -> b`` (p 0.25) and ``a -> c`` (p 0.75), uniform sojourns."""
    law = Uniform(0.0, 2.0)
    return SemiMarkovProcess(
        ("a", "b", "c"), {("a", "b"): (0.25, law), ("a", "c"): (0.75, law)}
    )


class ConstructionGuardTests(unittest.TestCase):
    """Refusals while validating states, keys, probabilities and laws."""

    def test_states_must_be_non_empty_hashable_and_distinct(self) -> None:
        """Empty, unhashable and repeated labels each name their reason."""
        with self.assertRaisesRegex(ValueError, "non-empty"):
            SemiMarkovProcess((), {})
        with self.assertRaisesRegex(TypeError, "hashable"):
            SemiMarkovProcess(([1], [2]), {})
        with self.assertRaisesRegex(ValueError, "distinct"):
            SemiMarkovProcess(("a", "a"), {})

    def test_transitions_must_be_a_mapping_of_pairs(self) -> None:
        """A list of arcs, a bare key and a triple key are refused."""
        law = Uniform(0.0, 2.0)
        with self.assertRaisesRegex(TypeError, "mapping"):
            SemiMarkovProcess(("a", "b"), [(("a", "b"), (1.0, law))])
        for key in ("ab", ("a", "b", "a")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "pairs"):
                    SemiMarkovProcess(("a", "b"), {key: (1.0, law)})

    def test_entry_must_be_a_probability_and_law_pair(self) -> None:
        """An entry that is not a 2-tuple, and a zero probability, are refused."""
        law = Uniform(0.0, 2.0)
        with self.assertRaisesRegex(ValueError, "probability, law"):
            SemiMarkovProcess(("a", "b"), {("a", "b"): (1.0, law, 3)})
        with self.assertRaisesRegex(ValueError, r"\(0, 1\]"):
            SemiMarkovProcess(("a", "b"), {("a", "b"): (0.0, law)})

    def test_sojourn_law_must_have_a_mean_and_no_mass_at_zero(self) -> None:
        """A law without ``mean`` is a type error; an atom at zero a value error."""
        with self.assertRaisesRegex(TypeError, "finite mean"):
            SemiMarkovProcess(("a", "b"), {("a", "b"): (1.0, NoMean())})
        with self.assertRaisesRegex(ValueError, "no mass at or below zero"):
            SemiMarkovProcess(("a", "b"), {("a", "b"): (1.0, AtomAtZero())})

    def test_from_ctmc_refuses_other_objects_and_skips_absorbing_states(self) -> None:
        """Only a CTMC converts; its absorbing state has no outgoing arc.

        For ``u -> d`` at rate 2 the jump is certain and the sojourn is
        exponential with mean ``1 / 2``.

        """
        with self.assertRaisesRegex(TypeError, "ContinuousTimeMarkovChain"):
            SemiMarkovProcess.from_ctmc("not a chain")
        chain = ContinuousTimeMarkovChain(("u", "d"), {("u", "d"): 2.0})
        process = SemiMarkovProcess.from_ctmc(chain)
        self.assertEqual(set(process.transitions), {("u", "d")})
        probability, law = process.transitions[("u", "d")]
        self.assertEqual(probability, 1.0)
        self.assertIsInstance(law, Exponential)
        self.assertEqual(process.mean_sojourn_times, (0.5, 0.0))
        self.assertEqual(process.absorbing_states, ("d",))


class StructureTests(unittest.TestCase):
    """Accessors of the kernel, the embedded matrix and the labels."""

    def test_embedded_matrix_gives_absorbing_rows_a_unit_diagonal(self) -> None:
        """Row ``a`` is (0, 0.25, 0.75); absorbing rows ``b`` and ``c`` are unit."""
        self.assertEqual(
            split().embedded_matrix,
            ((0.0, 0.25, 0.75), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )

    def test_mean_sojourn_and_absorbing_states(self) -> None:
        """``tau_a = 0.25 * 1 + 0.75 * 1 = 1``; the others are zero."""
        process = split()
        self.assertEqual(process.mean_sojourn_times, (1.0, 0.0, 0.0))
        self.assertEqual(process.absorbing_states, ("b", "c"))

    def test_kernel_is_probability_times_the_cdf(self) -> None:
        """At ``t = 1`` the uniform ``(0, 2)`` CDF is 1/2, so ``Q_ab = 1/8``."""
        kernel = split().kernel(1.0)
        self.assertEqual(kernel[0], (0.0, 0.125, 0.375))
        self.assertEqual(kernel[1], (0.0, 0.0, 0.0))

    def test_index_refuses_unknown_and_unhashable_labels(self) -> None:
        """Both an unknown label and an unhashable one are an unknown state."""
        process = one_way()
        self.assertEqual(process.index("b"), 1)
        for label in ("zz", [1]):
            with self.subTest(label=label):
                with self.assertRaisesRegex(ValueError, "unknown state"):
                    process.index(label)

    def test_steps_must_be_an_integer(self) -> None:
        """A float or a boolean number of steps is a type error."""
        for steps in (2.5, True):
            with self.subTest(steps=steps):
                with self.assertRaisesRegex(TypeError, "integer"):
                    one_way().transition_matrix(1.0, steps=steps)


class TimeZeroTests(unittest.TestCase):
    """At time zero nothing has moved, so no grid solve is needed."""

    def test_transition_matrix_is_the_identity(self) -> None:
        """``phi(0) = I`` with no error."""
        result = one_way().transition_matrix(0.0)
        self.assertEqual(result.matrix, ((1.0, 0.0), (0.0, 1.0)))
        self.assertEqual(result.error_estimate, 0.0)

    def test_transient_returns_the_initial_law(self) -> None:
        """``pi(0)`` is the initial law; labels and sums are checked."""
        result = one_way().transient({"a": 0.25, "b": 0.75}, 0.0)
        self.assertEqual(result.probabilities, (0.25, 0.75))
        self.assertEqual(result.error_estimate, 0.0)
        self.assertEqual(result.probability("b"), 0.75)
        self.assertEqual(result.total(["a", "b", "a"]), 1.0)
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            result.probability("z")
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            result.total(["a", "z"])

    def test_probability_at_time_zero_sums_the_initial_law(self) -> None:
        """``P(Z_0 in {a}) = 0.25`` with zero error; ``float`` gives the value."""
        estimate = one_way().probability({"a": 0.25, "b": 0.75}, ["a"], 0.0)
        self.assertEqual(estimate.value, 0.25)
        self.assertEqual(estimate.error_estimate, 0.0)
        self.assertEqual(float(estimate), 0.25)

    def test_reward_curve_needs_a_positive_horizon(self) -> None:
        """A curve on ``[0, 0]`` has no grid and is refused."""
        with self.assertRaisesRegex(ValueError, "horizon must be positive"):
            one_way().expected_reward_curve("a", [1.0, 0.0], 0.0)


class AbsorptionLookupTests(unittest.TestCase):
    """``mean_time`` of the absorption record."""

    def test_mean_time_lookup(self) -> None:
        """An absorbing start takes no time; the transient start takes ``tau``."""
        result = one_way().absorption("a")
        self.assertEqual(result.mean_time("b"), 0.0)
        self.assertAlmostEqual(result.mean_time("a"), 1.0, delta=1e-15)
        with self.assertRaisesRegex(ValueError, "start must be a transient"):
            result.mean_time("zz")


class FirstPassageTests(unittest.TestCase):
    """Mean first-passage time when the target set may be missed or is held."""

    def test_empty_target_set_is_refused(self) -> None:
        """A passage time to nothing is undefined."""
        with self.assertRaisesRegex(ValueError, "targets must be non-empty"):
            one_way().mean_first_passage_time([], "a")

    def test_target_that_may_be_missed_has_infinite_mean(self) -> None:
        """From ``a`` the jump goes to ``c`` with probability 3/4, never to ``b``."""
        self.assertEqual(split().mean_first_passage_time(["b"], "a"), math.inf)

    def test_unreachable_trap_does_not_make_the_mean_infinite(self) -> None:
        """An absorbing ``c`` that ``a`` cannot reach is ignored.

        ``a -> b`` is certain with a uniform ``(0, 2)`` sojourn of mean 1, so
        the mean passage time to ``b`` is exactly 1.

        """
        law = Uniform(0.0, 2.0)
        process = SemiMarkovProcess(("a", "b", "c"), {("a", "b"): (1.0, law)})
        result = process.mean_first_passage_time(["b"], "a")
        self.assertAlmostEqual(result, 1.0, delta=1e-15)

    def test_start_inside_the_targets_has_zero_mean(self) -> None:
        """Starting in ``b`` the target is already hit."""
        self.assertEqual(one_way().mean_first_passage_time(["b"], "b"), 0.0)


class LimitAndSimulationTests(unittest.TestCase):
    """Steady state with an absorbing class and the simulation guards."""

    def test_steady_state_of_an_absorbing_chain_is_the_absorbing_state(self) -> None:
        """Everything ends in ``b``, so the limit law is (0, 1)."""
        self.assertEqual(one_way().steady_state(), (0.0, 1.0))

    def test_jump_beyond_the_row_sum_takes_the_last_arc(self) -> None:
        """A target draw of 1.0 exceeds every cumulative sum (rounding guard).

        ``_jump`` returns the last arc and the inverse CDF of the uniform
        ``(0, 2)`` law at 0.5, which is 1.

        """
        target, sojourn = split()._jump(0, 1.0, 0.5)
        self.assertEqual(target, 2)
        self.assertAlmostEqual(sojourn, 1.0, delta=1e-15)

    def test_simulation_needs_a_quantile(self) -> None:
        """A sojourn law without an inverse CDF cannot be sampled."""
        process = SemiMarkovProcess(("a", "b"), {("a", "b"): (1.0, NoQuantile())})
        with self.assertRaisesRegex(TypeError, "quantile"):
            process.simulate("a", 5.0, seed=3)

    def test_monte_carlo_argument_guards(self) -> None:
        """Empty times and fewer than two samples are refused."""
        process = one_way()
        with self.assertRaisesRegex(ValueError, "times must be non-empty"):
            process.monte_carlo_probabilities("a", ["b"], [])
        for samples in (1, True, 2.5):
            with self.subTest(samples=samples):
                with self.assertRaisesRegex(ValueError, "at least 2"):
                    process.monte_carlo_probabilities(
                        "a", ["b"], [1.0], samples=samples
                    )


if __name__ == "__main__":
    unittest.main()
