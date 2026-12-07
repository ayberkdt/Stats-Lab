"""Guard branches of the continuous-time Markov chain module.

Each case drives one refusal, shortcut or lookup branch of
``uncertis.stats.processes.ctmc`` and compares the result with a value that is
independent of the code under test: exact rational arithmetic
(``fractions.Fraction``) for absorption and hitting probabilities, a two-state
closed form for the stationary law, or a hand derivation in the docstring.
Refusals are checked by exception type and a fragment of the reason.

References:
    [REF-NORRIS-1997, Sections 2.1-3.5] for the chain facts used,
    [REF-KEMENY-SNELL-1976, Chapter III] for ``B = (-Q_TT)^-1 Q_TA``.

"""

from __future__ import annotations

import unittest
from fractions import Fraction

from uncertis.stats.processes import ContinuousTimeMarkovChain
from uncertis.stats.processes.ctmc import (
    CTMCPath,
    OccupancySolution,
    TransientSolution,
)

# Three transient states that all communicate (s0 <-> s1, s0 <-> s2,
# s2 -> s1) and two absorbing states; every rate is an integer so that the
# exact solution is rational.
ABSORBING_RATES = {
    ("s0", "s1"): 2,
    ("s0", "s2"): 1,
    ("s1", "s0"): 1,
    ("s1", "A"): 3,
    ("s2", "s0"): 2,
    ("s2", "s1"): 1,
    ("s2", "B"): 4,
}
TRANSIENT = ("s0", "s1", "s2")
ABSORBING = ("A", "B")


def exact_absorption() -> tuple[list[list[Fraction]], list[Fraction]]:
    """Return ``B = (-Q_TT)^-1 Q_TA`` and ``m = (-Q_TT)^-1 1`` in exact rationals.

    The linear system is solved by Gauss-Jordan elimination on ``Fraction``
    entries, which involves no rounding at all.

    """
    size = len(TRANSIENT)
    exit_rate = {s: Fraction(0) for s in TRANSIENT}
    for (source, _), value in ABSORBING_RATES.items():
        exit_rate[source] += value
    matrix = [[Fraction(0)] * size for _ in range(size)]
    rhs = [[Fraction(0)] * (len(ABSORBING) + 1) for _ in range(size)]
    for i, source in enumerate(TRANSIENT):
        matrix[i][i] = exit_rate[source]
        rhs[i][len(ABSORBING)] = Fraction(1)
    for (source, target), value in ABSORBING_RATES.items():
        i = TRANSIENT.index(source)
        if target in TRANSIENT:
            matrix[i][TRANSIENT.index(target)] -= value
        else:
            rhs[i][ABSORBING.index(target)] += value
    for col in range(size):
        pivot = next(r for r in range(col, size) if matrix[r][col] != 0)
        matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
        rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        scale = matrix[col][col]
        matrix[col] = [v / scale for v in matrix[col]]
        rhs[col] = [v / scale for v in rhs[col]]
        for r in range(size):
            if r != col and matrix[r][col] != 0:
                factor = matrix[r][col]
                matrix[r] = [
                    a - factor * b for a, b in zip(matrix[r], matrix[col], strict=True)
                ]
                rhs[r] = [a - factor * b for a, b in zip(rhs[r], rhs[col], strict=True)]
    probabilities = [row[: len(ABSORBING)] for row in rhs]
    times = [row[len(ABSORBING)] for row in rhs]
    return probabilities, times


def two_state() -> ContinuousTimeMarkovChain:
    """Return the chain ``a -> b`` at rate 1 and ``b -> a`` at rate 2."""
    return ContinuousTimeMarkovChain(("a", "b"), {("a", "b"): 1.0, ("b", "a"): 2.0})


class SolutionLookupTests(unittest.TestCase):
    """Label lookups and weighted sums on the solution records."""

    def test_transient_lookup_refuses_an_unknown_label(self) -> None:
        """``probability`` and ``total`` name an unknown state in the error."""
        solution = two_state().transient("a", 0.0)
        self.assertEqual(solution.probability("a"), 1.0)
        self.assertEqual(solution.probability("b"), 0.0)
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            solution.probability("z")
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            solution.total(["a", "z"])

    def test_transient_weighted_refuses_a_wrong_length(self) -> None:
        """One value per state is required."""
        solution = two_state().transient("a", 0.0)
        with self.assertRaisesRegex(ValueError, "values length"):
            solution.weighted((1.0, 2.0, 3.0))

    def test_weighted_uses_the_l1_bound_when_rounding_is_not_small(self) -> None:
        """Rounding bound 0.6 is not below one half, so the L1 bound scales.

        The weighted value is ``0.25 * 1 + 0.75 * (-2) = -1.25`` and the
        reported bound is the L1 bound 0.3 times ``max |r| = 2``, i.e. 0.6.

        """
        solution = TransientSolution(
            ("a", "b"), 1.0, (0.25, 0.75), 0.3, 0.1, 0.6, 1.0, "series", 3
        )
        result = solution.weighted((1.0, -2.0))
        self.assertAlmostEqual(result.value, -1.25, places=14)
        self.assertAlmostEqual(result.error_bound, 0.6, places=14)

    def test_occupancy_lookup_refuses_an_unknown_label(self) -> None:
        """``time_in`` and ``total`` of an occupancy record refuse a bad label."""
        solution = two_state().expected_time_in_states("a", 0.0)
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            solution.time_in("z")
        with self.assertRaisesRegex(ValueError, "unknown state 'z'"):
            solution.total(["z"])

    def test_occupancy_record_lookup_and_total(self) -> None:
        """Occupancy 1.2 and 2.8 over a horizon of 4 sum to the horizon."""
        solution = OccupancySolution(
            ("a", "b"), 4.0, (1.2, 2.8), 0.0, 0.0, 0.0, 0.0, "exact", 0
        )
        self.assertEqual(solution.time_in("b"), 2.8)
        self.assertAlmostEqual(solution.total(["a", "b"]).value, 4.0, places=14)


class AbsorptionLookupTests(unittest.TestCase):
    """Absorption results against exact rational solutions."""

    def setUp(self) -> None:
        """Build the chain and its exact absorption solution."""
        self.chain = ContinuousTimeMarkovChain(
            (*TRANSIENT, *ABSORBING), ABSORBING_RATES
        )
        self.exact_b, self.exact_m = exact_absorption()

    def test_probabilities_and_mean_times_match_the_exact_solution(self) -> None:
        """Elimination over three coupled transient states is exact to 1e-13.

        The elimination subtracts nothing, so each result carries a relative
        error of a few units of 1.1e-16; 1e-13 relative leaves two digits of
        slack.

        """
        for start in ("s0", "s2"):
            result = self.chain.absorption(start)
            for i, source in enumerate(TRANSIENT):
                self.assertAlmostEqual(
                    result.mean_time(source) / float(self.exact_m[i]), 1.0, delta=1e-13
                )
                for k, target in enumerate(ABSORBING):
                    expected = float(self.exact_b[i][k])
                    self.assertAlmostEqual(
                        result.probability(source, target) / expected, 1.0, delta=1e-13
                    )

    def test_lookups_from_absorbing_and_unknown_states(self) -> None:
        """An absorbing start stays put; unknown or non-absorbing labels refuse."""
        result = self.chain.absorption("s0")
        self.assertEqual(result.probability("A", "A"), 1.0)
        self.assertEqual(result.probability("A", "B"), 0.0)
        self.assertEqual(result.mean_time("B"), 0.0)
        with self.assertRaisesRegex(ValueError, "target must be an absorbing"):
            result.probability("s0", "s1")
        with self.assertRaisesRegex(ValueError, "start must be a transient"):
            result.probability("nowhere", "A")
        with self.assertRaisesRegex(ValueError, "start must be a transient"):
            result.mean_time("nowhere")

    def test_chain_without_a_transient_state_is_refused(self) -> None:
        """Two absorbing states and nothing else leave nothing to absorb."""
        chain = ContinuousTimeMarkovChain(("a", "b"), {})
        with self.assertRaisesRegex(ValueError, "no transient state"):
            chain.absorption("a")


class LimitingDistributionTests(unittest.TestCase):
    """Limiting law from a start that reaches some closed classes only."""

    def test_limit_matches_the_exact_absorption_split(self) -> None:
        """Absorbing states receive the exact hitting probabilities.

        The start ``s0`` leaves the coupled transient block with the exact
        probabilities of ``B``; the limit puts them on A and B and nothing on
        the transient states.

        """
        chain = ContinuousTimeMarkovChain((*TRANSIENT, *ABSORBING), ABSORBING_RATES)
        exact_b, _ = exact_absorption()
        limit = chain.limiting_distribution("s0")
        self.assertEqual(limit[:3], (0.0, 0.0, 0.0))
        self.assertAlmostEqual(limit[3] / float(exact_b[0][0]), 1.0, delta=1e-13)
        self.assertAlmostEqual(limit[4] / float(exact_b[0][1]), 1.0, delta=1e-13)

    def test_closed_class_that_cannot_be_reached_gets_no_mass(self) -> None:
        """Starting inside class A, class B has hitting probability zero."""
        chain = ContinuousTimeMarkovChain(
            ("t", "A", "B"), {("t", "A"): 1.0, ("t", "B"): 1.0}
        )
        self.assertEqual(chain.limiting_distribution("A"), (0.0, 1.0, 0.0))

    def test_limit_mixes_an_absorbing_state_and_a_recurrent_class(self) -> None:
        """Entry probabilities 3/4 and 1/4 weight the two closed classes.

        From ``t`` the exit rates are 3 (to ``A``) and 1 (to ``u``), so the
        recurrent class ``{u, v}`` is entered with probability 1/4. Its
        stationary law solves ``pi_u * 1 = pi_v * 2``, i.e. (2/3, 1/3), so the
        limit is ``(t, u, v, A) = (0, 1/6, 1/12, 3/4)``.

        """
        chain = ContinuousTimeMarkovChain(
            ("t", "u", "v", "A"),
            {("t", "u"): 1.0, ("t", "A"): 3.0, ("u", "v"): 1.0, ("v", "u"): 2.0},
        )
        limit = chain.limiting_distribution("t")
        expected = (0.0, 1 / 6, 1 / 12, 0.75)
        for got, want in zip(limit, expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-14)

    def test_classes_of_a_chain_with_a_one_way_link(self) -> None:
        """``a <-> b`` and ``b -> c`` give classes (a, b), (c) and closed (c)."""
        chain = ContinuousTimeMarkovChain(
            ("a", "b", "c"), {("a", "b"): 1.0, ("b", "a"): 1.0, ("b", "c"): 1.0}
        )
        self.assertEqual(chain.communicating_classes(), (("a", "b"), ("c",)))
        self.assertEqual(chain.closed_classes(), (("c",),))


class ConstructionGuardTests(unittest.TestCase):
    """Refusals while building a chain and normalizing values."""

    def test_unhashable_labels_are_refused(self) -> None:
        """A list cannot key the position table."""
        with self.assertRaisesRegex(TypeError, "hashable"):
            ContinuousTimeMarkovChain(([1], [2]), {})

    def test_rate_keys_must_be_pairs(self) -> None:
        """A bare string key or a triple is not a (from, to) pair."""
        for key in ("ab", ("a", "b", "a")):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, "pairs"):
                    ContinuousTimeMarkovChain(("a", "b"), {key: 1.0})

    def test_generator_size_must_match_the_state_count(self) -> None:
        """A 3x3 generator for two labels is refused by size."""
        matrix = [[-1.0, 1.0, 0.0], [1.0, -2.0, 1.0], [0.0, 1.0, -1.0]]
        with self.assertRaisesRegex(ValueError, "generator size"):
            ContinuousTimeMarkovChain(("a", "b"), matrix)

    def test_state_values_shapes(self) -> None:
        """A sequence of the right length passes; a scalar or short one fails."""
        chain = two_state()
        self.assertEqual(chain.state_values([1, 2]), (1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "rewards length"):
            chain.state_values([1.0])
        with self.assertRaisesRegex(TypeError, "mapping or a sequence"):
            chain.state_values(5.0)


class DegenerateHorizonTests(unittest.TestCase):
    """Shortcuts of the occupancy solver and the simulator."""

    def test_zero_horizon_has_zero_occupancy(self) -> None:
        """No time passes in zero time; the answer is exact, not a series."""
        result = two_state().expected_time_in_states({"a": 0.3, "b": 0.7}, 0.0)
        self.assertEqual(result.occupancy, (0.0, 0.0))
        self.assertEqual(result.method, "exact")
        self.assertEqual(result.error_bound, 0.0)

    def test_chain_without_transitions_stays_in_its_initial_law(self) -> None:
        """Without rates the occupancy over a horizon of 4 is ``4 * pi(0)``."""
        chain = ContinuousTimeMarkovChain(("a", "b"), {})
        result = chain.expected_time_in_states({"a": 0.3, "b": 0.7}, 4.0)
        self.assertAlmostEqual(result.occupancy[0], 1.2, places=14)
        self.assertAlmostEqual(result.occupancy[1], 2.8, places=14)
        self.assertEqual(result.method, "exact")

    def test_simulation_from_an_absorbing_state_never_jumps(self) -> None:
        """An absorbing start gives the one-point path over the whole horizon."""
        chain = ContinuousTimeMarkovChain(("a", "b"), {("a", "b"): 1.0})
        path = chain.simulate("b", 5.0, seed=1)
        self.assertEqual(path.states, ("b",))
        self.assertEqual(path.times, (0.0,))
        self.assertEqual(path.state_at(5.0), "b")

    def test_path_lookup_outside_the_horizon_is_refused(self) -> None:
        """``state_at`` is defined on ``[0, horizon]`` only."""
        path = CTMCPath(("a", "b"), (0.0, 1.0), 2.0)
        self.assertEqual(path.state_at(1.5), "b")
        for moment in (-0.1, 2.5):
            with self.subTest(moment=moment):
                with self.assertRaisesRegex(ValueError, r"\[0, horizon\]"):
                    path.state_at(moment)


if __name__ == "__main__":
    unittest.main()
