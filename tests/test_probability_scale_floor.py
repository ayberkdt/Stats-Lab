"""Callers that solve a probability-scale system keep the absolute pivot floor.

ADR-0348 made the ``lu_solve`` pivot threshold ``1e-14 max|A|``. For a matrix
built from probabilities (``I - Q``, ``I - gamma P``) the old absolute floor
``1e-14 max(1, max|A|)`` was the right scale: below it a leaving probability
is comparable to the rounding error of the row sums and the solution carries a
relative error of order ``u / eps``. These tests pin that every such caller
refuses exactly what the pre-ADR ``lu_solve`` refused.

References:
    [REF-GOLUB-VANLOAN-2013, Section 3.4]; ADR-0348.

"""

from __future__ import annotations

import random
import unittest

from probstat.linalg import Matrix, lu_solve
from probstat.linalg.dense import lu_solve_probability_scale
from probstat.measurement.monitors import ewma_arl
from probstat.processes.markov import MarkovChain
from probstat.risk.markov_decision import FiniteMDP, policy_evaluation
from probstat.systems.phased_markov import discrete_mission_outcome

SINGULAR = "matrix is singular to working precision"


def _old_rule_refuses(matrix: Matrix) -> bool:
    """Copy of the pre-ADR-0348 pivot test: ``1e-14 * max(1, max|A|)``."""
    size = len(matrix)
    work = [list(row) for row in matrix]
    largest = max(max(abs(v) for v in row) for row in matrix)
    threshold = 1e-14 * max(1.0, largest)
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot_row][column]) <= threshold:
            return True
        work[column], work[pivot_row] = work[pivot_row], work[column]
        for row in range(column + 1, size):
            factor = work[row][column] / work[column][column]
            work[row][column:] = [
                a - factor * b
                for a, b in zip(work[row][column:], work[column][column:], strict=True)
            ]
    return False


def _sticky(eps: float) -> MarkovChain:
    """One transient state that leaves with probability ``eps``, rounded."""
    return MarkovChain(((1.0 - eps, eps), (0.0, 1.0)))


class AbsoluteFloorHelper(unittest.TestCase):
    """``lu_solve_probability_scale`` is the pre-ADR rule, bit for bit."""

    def test_refuses_exactly_what_the_old_rule_refused(self) -> None:
        """Random systems at probability scale, with near-singular pivots."""
        rng = random.Random(20260417)
        refused = accepted = 0
        for trial in range(1500):
            size = rng.randint(1, 5)
            scale = rng.choice((1.0, 0.5, 1e-1, 1e-2, 1e-3))
            rows = [
                [scale * rng.uniform(-1.0, 1.0) for _ in range(size)]
                for _ in range(size)
            ]
            if trial % 2 == 0:
                rows[-1] = [value + 1e-15 * rng.uniform(-1.0, 1.0) for value in rows[0]]
            matrix: Matrix = tuple(tuple(row) for row in rows)
            rhs = tuple(rng.uniform(-1.0, 1.0) for _ in range(size))
            with self.subTest(trial=trial):
                if _old_rule_refuses(matrix):
                    refused += 1
                    with self.assertRaisesRegex(ValueError, SINGULAR):
                        lu_solve_probability_scale(matrix, rhs)
                else:
                    accepted += 1
                    guarded = lu_solve_probability_scale(matrix, rhs)
                    self.assertEqual(guarded, lu_solve(matrix, rhs))
        self.assertGreater(refused, 100)
        self.assertGreater(accepted, 100)

    def test_rules_differ_only_below_unit_scale(self) -> None:
        """The scale-free rule accepts a small-scale system the floor refuses."""
        unit: Matrix = ((1.0, 1.0), (1.0, 1.0 + 5e-15))
        small: Matrix = tuple(tuple(1e-3 * v for v in row) for row in unit)
        smaller: Matrix = ((1e-3, 1e-3), (1e-3, 1e-3 * (1.0 + 1e-12)))
        for matrix in (unit, small):
            self.assertTrue(_old_rule_refuses(matrix))
            with self.assertRaisesRegex(ValueError, SINGULAR):
                lu_solve_probability_scale(matrix, (1.0, 1.0))
        # Pivot 1e-15 is above 1e-14 * max|A| = 1e-17 but below 1e-14.
        self.assertTrue(_old_rule_refuses(smaller))
        with self.assertRaisesRegex(ValueError, SINGULAR):
            lu_solve_probability_scale(smaller, (1.0, 1.0))
        self.assertEqual(len(lu_solve(smaller, (1.0, 1.0))), 2)


class MarkovCallersRefuseStickyChains(unittest.TestCase):
    """A chain whose leaving mass is below ``1e-14`` is refused, as before."""

    refused = (1.6e-16, 2e-16, 5e-16, 1e-15, 3e-15, 9.9e-15, 2.0**-50)
    accepted = (1.01e-14, 1e-13, 1e-3)

    def test_absorption_refuses_each_sticky_chain(self) -> None:
        """``(1 - eps, eps), (0, 1)`` for ``eps`` below ``1e-14``."""
        for eps in self.refused:
            with self.subTest(eps=eps), self.assertRaisesRegex(ValueError, SINGULAR):
                _sticky(eps).absorption()

    def test_absorption_still_answers_above_the_floor(self) -> None:
        """Above the floor the probability of absorption is 1 to a few percent."""
        for eps in self.accepted:
            with self.subTest(eps=eps):
                analysis = _sticky(eps).absorption()
                self.assertAlmostEqual(
                    analysis.absorption_probabilities[0][0], 1.0, delta=1e-2
                )

    def test_mission_outcome_refuses_the_chain_that_returned_1_08(self) -> None:
        """The chain of the re-review: success 0.75, failure 0.25 in truth."""
        eps = 1.6e-16
        chain = MarkovChain(
            ((1.0 - eps, 0.75 * eps, 0.25 * eps), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        with self.assertRaisesRegex(ValueError, SINGULAR):
            discrete_mission_outcome(chain, 0, [1], [2])

    def test_mean_first_passage_times_refuses_the_sticky_state(self) -> None:
        """An irreducible chain with a state that is left with probability 1.6e-16."""
        chain = MarkovChain(((1.0 - 1.6e-16, 1.6e-16), (0.5, 0.5)))
        with self.assertRaisesRegex(ValueError, SINGULAR):
            chain.mean_first_passage_times()

    def test_stationary_distribution_is_unchanged(self) -> None:
        """Its system has a row of ones, so ``max|A| >= 1`` and both rules agree."""
        chain = MarkovChain(((1.0 - 1e-13, 1e-13), (0.5, 0.5)))
        stationary = chain.stationary_distribution()
        self.assertAlmostEqual(sum(stationary), 1.0, places=12)


class OtherProbabilitySystems(unittest.TestCase):
    """Discounted and run-length systems keep the old refusal."""

    def test_policy_evaluation_refuses_a_discount_one_ulp_below_one(self) -> None:
        """``I - gamma P`` with ``P = I``, ``gamma = 1 - 2^-53``: pivot ``2^-53``."""
        mdp = FiniteMDP(
            transitions=(((1.0, 0.0), (0.0, 1.0)),),
            rewards=((1.0, 0.0),),
            discount=1.0 - 2.0**-53,
        )
        with self.assertRaisesRegex(ValueError, SINGULAR):
            policy_evaluation(mdp, ((1.0,), (1.0,)))

    def test_policy_evaluation_still_solves_a_moderate_discount(self) -> None:
        """``gamma = 0.99`` gives ``1 / (1 - gamma)`` for the rewarded state."""
        mdp = FiniteMDP(
            transitions=(((1.0, 0.0), (0.0, 1.0)),),
            rewards=((1.0, 0.0),),
            discount=0.99,
        )
        value = policy_evaluation(mdp, ((1.0,), (1.0,)))
        self.assertAlmostEqual(value[0], 100.0, delta=1e-9)

    def test_ewma_arl_refuses_a_run_length_beyond_the_floor(self) -> None:
        """Three cells with ``L = 8`` give ``max|I - P| < 1`` and a tiny pivot.

        The pre-ADR rule refused this chart (the scale-free rule returns a
        run length near ``2^52``, and other widths a negative one).
        """
        with self.assertRaisesRegex(ValueError, SINGULAR):
            ewma_arl(0.1, 8.0, n_states=3)
        with self.assertRaisesRegex(ValueError, SINGULAR):
            ewma_arl(0.1, 9.0, n_states=3)


if __name__ == "__main__":
    unittest.main()
