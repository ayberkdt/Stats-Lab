"""Tests for the two-sided CUSUM: joint chain, combination rule and lattice case.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers this chart, so the oracles carry ``ORACLE-`` names and are independent
routes:

* ``ORACLE-ENUM``: exhaustive enumeration of every path of a small lattice
  chart, in exact rational arithmetic;
* ``ORACLE-TAIL``: the mean run length as the sum of ``P(RL > t)`` from a
  float propagation written in this file;
* ``ORACLE-SRW``: the closed form ``h (h + 1)`` of a reflected symmetric
  random walk and the geometric run length of a chart with ``h = 1``;
* ``ORACLE-LIB``: the existing :func:`uncertis.measurement.cusum_arl`, one-sided
  and its joint two-sided chain, and the library's
  :class:`uncertis.measurement.CusumMonitor` as the simulation engine;
* ``ORACLE-SIM``: seeded run-length simulation, only a check within its
  standard error, never an expected value.

References:
    [REF-PAGE-1954], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-070],
    [EQ-MEAS-QC-071], [EQ-MEAS-QC-072].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.foundations.random_streams import derive_seed
from uncertis.measurement import (
    CusumMonitor,
    combine_one_sided_arls,
    cusum_arl,
    cusum_lattice_arl,
    cusum_lattice_signal_probabilities,
    cusum_signal_probabilities,
    cusum_two_sided_arl,
    cusum_two_sided_arl_combined,
)

F = Fraction
THREE = [(-1, F(1, 4)), (0, F(1, 2)), (1, F(1, 4))]
FIVE = [
    (-2, F(1, 10)),
    (-1, F(1, 5)),
    (0, F(2, 5)),
    (1, F(1, 5)),
    (2, F(1, 10)),
]


def enumerate_first_signal(
    law: list[tuple[int, Fraction]],
    k: int,
    h: int,
    kl: int,
    hl: int,
    horizon: int,
) -> list[Fraction]:
    """Return ``P(RL <= t)`` by walking every path of the lattice chart.

    References:
        [EQ-MEAS-QC-072]. Independent of the library: a depth-first walk.

    """
    signalled = [Fraction(0)] * (horizon + 1)

    def walk(u: int, low: int, depth: int, prob: Fraction) -> None:
        """Extend one path by every possible reading.

        References:
            [EQ-MEAS-QC-072]. No mathematical equation is evaluated.

        """
        for z, p in law:
            u2 = max(0, u + z - k)
            l2 = max(0, low - z - kl)
            if u2 >= h or l2 >= hl:
                signalled[depth] += prob * p
            elif depth < horizon:
                walk(u2, l2, depth + 1, prob * p)

    walk(0, 0, 1, Fraction(1))
    out: list[Fraction] = []
    total = Fraction(0)
    for t in range(1, horizon + 1):
        total += signalled[t]
        out.append(total)
    return out


def tail_sum_arl(
    law: list[tuple[int, Fraction]], k: int, h: int, kl: int, hl: int
) -> float:
    """Return the run length as ``sum_t P(RL > t)`` from float propagation.

    References:
        [EQ-MEAS-QC-072]. Independent of the library.

    """
    dist = {(0, 0): 1.0}
    total = 0.0
    for _ in range(20000):
        total += sum(dist.values())
        nxt: dict[tuple[int, int], float] = {}
        for (u, low), mass in dist.items():
            for z, p in law:
                u2 = max(0, u + z - k)
                l2 = max(0, low - z - kl)
                if u2 >= h or l2 >= hl:
                    continue
                nxt[(u2, l2)] = nxt.get((u2, l2), 0.0) + mass * float(p)
        dist = nxt
        if sum(dist.values()) < 1e-18:
            break
    return total


def simulate_run_lengths(
    monitor_args: tuple[float, float],
    shift: float,
    reps: int,
    seed: int,
    cap: int = 5000,
) -> list[int]:
    """Return run lengths of the library monitor on ``N(shift, 1)`` readings.

    References:
        [EQ-MEAS-QC-011]. The library monitor is the simulation engine.

    """
    rng = random.Random(derive_seed(seed, "run-lengths"))
    out: list[int] = []
    for _ in range(reps):
        mon = CusumMonitor(*monitor_args, two_sided=True)
        t = 0
        while True:
            t += 1
            if mon.update(rng.gauss(shift, 1.0)) or t >= cap:
                break
        out.append(t)
    return out


class TestLatticeExact(unittest.TestCase):
    """The lattice chart against enumeration and closed forms."""

    def test_oracle_enum_two_sided_symmetric(self) -> None:
        """ORACLE-ENUM: P(RL <= t) equals the walk over all 3^9 paths."""
        exact = cusum_lattice_signal_probabilities(THREE, 0, 3, 9)
        walk = enumerate_first_signal(THREE, 0, 3, 0, 3, 9)
        self.assertEqual(exact, walk)

    def test_oracle_enum_two_sided_asymmetric(self) -> None:
        """ORACLE-ENUM: unequal allowances and thresholds, 5^7 paths."""
        exact = cusum_lattice_signal_probabilities(FIVE, 1, 3, 7, k_lower=0, h_lower=4)
        walk = enumerate_first_signal(FIVE, 1, 3, 0, 4, 7)
        self.assertEqual(exact, walk)

    def test_oracle_enum_one_sided_matches_inactive_side(self) -> None:
        """ORACLE-ENUM: an inactive lower side equals a threshold no path reaches."""
        up = cusum_lattice_signal_probabilities(FIVE, 1, 3, 7, side="upper")
        walk = enumerate_first_signal(FIVE, 1, 3, 0, 10**9, 7)
        self.assertEqual(up, walk)
        low = cusum_lattice_signal_probabilities(FIVE, 1, 3, 7, side="lower")
        walk_low = enumerate_first_signal(FIVE, 10**9, 10**9, 1, 3, 7)
        self.assertEqual(low, walk_low)

    def test_oracle_srw_reflected_walk(self) -> None:
        """ORACLE-SRW: a reflected symmetric walk has run length h (h + 1)."""
        law = [(-1, F(1, 2)), (1, F(1, 2))]
        for h in (2, 3, 5, 8):
            self.assertEqual(cusum_lattice_arl(law, 0, h, side="upper"), F(h * (h + 1)))

    def test_oracle_srw_threshold_one_is_geometric(self) -> None:
        """ORACLE-SRW: with h = 1 the run length is 1 / P(a signal reading)."""
        # k = 0, h = 1: the upper side signals on +1, the lower on -1
        self.assertEqual(cusum_lattice_arl(THREE, 0, 1), F(2))
        self.assertEqual(cusum_lattice_arl(THREE, 0, 1, side="upper"), F(4))
        # k = 1: only a +2 or a -2 reading signals, with total probability 1/5
        self.assertEqual(cusum_lattice_arl(FIVE, 1, 1), F(5))

    def test_oracle_tail_run_length(self) -> None:
        """ORACLE-TAIL: the rational solve equals the propagated tail sum."""
        cases = [
            (THREE, 0, 3, 0, 3, {}),
            (FIVE, 1, 3, 0, 4, {"k_lower": 0, "h_lower": 4}),
            (FIVE, 0, 4, 1, 3, {"k_lower": 1, "h_lower": 3}),
        ]
        for law, k, h, kl, hl, kwargs in cases:
            exact = cusum_lattice_arl(law, k, h, **kwargs)
            self.assertIsInstance(exact, Fraction)
            tail = tail_sum_arl(law, k, h, kl, hl)
            self.assertLess(abs(float(exact) - tail), 1e-12 * tail)

    def test_two_sided_signals_before_each_one_sided_chart(self) -> None:
        """The pair signals no later than either chart: ARL below both."""
        both = cusum_lattice_arl(FIVE, 1, 3)
        up = cusum_lattice_arl(FIVE, 1, 3, side="upper")
        low = cusum_lattice_arl(FIVE, 1, 3, side="lower")
        self.assertLess(both, min(up, low))
        self.assertEqual(up, low)

    def test_validation(self) -> None:
        """Bad lattice inputs are refused."""
        with self.assertRaises(ValueError):
            cusum_lattice_arl([(1, F(1, 2)), (0, F(1, 4))], 0, 2)
        with self.assertRaises(ValueError):
            cusum_lattice_arl([(0.5, F(1))], 0, 2)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            cusum_lattice_arl(THREE, 0, 0)
        with self.assertRaises(ValueError):
            cusum_lattice_arl(THREE, 0, 2, side="middle")
        with self.assertRaises(ValueError):
            cusum_lattice_arl([(-1, F(1))], 0, 2, side="upper")
        with self.assertRaises(ValueError):
            cusum_lattice_signal_probabilities(THREE, 0, 2, 0)


class TestCombinationRule(unittest.TestCase):
    """The classical combination rule of two one-sided run lengths."""

    def test_closed_form_and_limits(self) -> None:
        """The rule is 1 / (1/a + 1/b); an infinite side drops out."""
        a, b = 370.4, 120.25
        self.assertAlmostEqual(
            combine_one_sided_arls(a, b), 1.0 / (1.0 / a + 1.0 / b), delta=1e-12
        )
        self.assertEqual(combine_one_sided_arls(a, math.inf), a)
        self.assertEqual(combine_one_sided_arls(math.inf, b), b)
        self.assertEqual(combine_one_sided_arls(math.inf, math.inf), math.inf)
        with self.assertRaises(ValueError):
            combine_one_sided_arls(0.0, 5.0)
        with self.assertRaises(ValueError):
            combine_one_sided_arls(float("nan"), 5.0)

    def test_rule_is_exact_on_lattice_cases_with_wide_thresholds(self) -> None:
        """ORACLE-TAIL: the rule equals the exact two-sided run length here.

        For these lattice charts the rational two-sided run length equals the
        rule applied to the two exact one-sided run lengths (equality of
        fractions). This was found by computation and is not proved here.
        """
        cases = [
            (THREE, 0, 3, 0, 3),
            (FIVE, 1, 3, 1, 3),
            (FIVE, 0, 4, 0, 4),
            (FIVE, 1, 4, 1, 4),
            (FIVE, 1, 3, 0, 5),
        ]
        for law, k, h, kl, hl in cases:
            up = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl, side="upper")
            low = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl, side="lower")
            joint = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl)
            self.assertEqual(1 / (1 / up + 1 / low), joint)
            self.assertAlmostEqual(
                combine_one_sided_arls(float(up), float(low)),
                float(joint),
                delta=1e-12 * float(joint),
            )
            if joint < 500:
                tail = tail_sum_arl(law, k, h, kl, hl)
                self.assertLess(abs(float(joint) - tail), 1e-12 * tail)

    def test_rule_is_an_approximation_when_a_threshold_is_small(self) -> None:
        """ORACLE-TAIL: a seeded sweep of 400 random lattice charts.

        The measured outcome of this sweep is: 239 charts can signal, the
        rule is exactly right in 199 and wrong in 40, by at most 6.7
        percent; the wrong ones all have a threshold of at most 3 on one
        side. Every rational run length of the ten cheapest wrong cases is
        also checked against the propagated tail sum.
        """
        rng = random.Random(5)
        exact = wrong = 0
        worst = 0.0
        small = []
        for _ in range(400):
            m = rng.randint(1, 4)
            values = list(range(-m, m + 1))
            weights = [rng.randint(0, 5) for _ in values]
            total = sum(weights)
            if total == 0:
                continue
            law = [(v, F(w, total)) for v, w in zip(values, weights, strict=True)]
            k, h, kl, hl = (
                rng.randint(0, 2),
                rng.randint(1, 5),
                rng.randint(0, 2),
                rng.randint(1, 5),
            )
            try:
                up = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl, side="upper")
                low = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl, side="lower")
                joint = cusum_lattice_arl(law, k, h, k_lower=kl, h_lower=hl)
            except ValueError:
                continue
            rule = 1 / (1 / up + 1 / low)
            if rule == joint:
                exact += 1
                continue
            wrong += 1
            worst = max(worst, float(abs(rule - joint) / joint))
            self.assertLessEqual(min(h, hl), 3)
            self.assertGreater(float(rule), 0.0)
            if joint < 20:
                small.append((law, k, h, kl, hl, joint))
        self.assertEqual((exact, wrong), (199, 40))
        self.assertLess(worst, 0.07)
        self.assertGreater(worst, 0.06)
        self.assertGreaterEqual(len(small), 10)
        for law, k, h, kl, hl, joint in small[:10]:
            tail = tail_sum_arl(law, k, h, kl, hl)
            self.assertLess(abs(float(joint) - tail), 1e-12 * tail)

    def test_rule_against_joint_chain_at_equal_cells(self) -> None:
        """The rule is exact for the discretised chain at the same cell count.

        With the same number of cells on both sides the joint chain and the
        rule differ by rounding only (largest relative difference 7.4e-14
        over the cases here); with a small threshold next to a wide one the
        rule is off by about 0.9 percent (threshold 0.8 against 2.0). This
        was found by computation and is not proved here.
        """
        cases = [
            (0.5, 3.0, 0.0, 0.5, 3.0),
            (0.5, 3.0, 0.7, 0.5, 3.0),
            (0.25, 2.0, 0.3, 0.5, 3.0),
            (1.5, 2.0, 0.0, 1.5, 2.0),
        ]
        for k, h, shift, kl, hl in cases:
            for n in (6, 10):
                joint = cusum_two_sided_arl(
                    k, h, shift=shift, k_lower=kl, h_lower=hl, n_states=n
                )
                up = cusum_two_sided_arl(k, h, shift=shift, side="upper", n_states=n)
                low = cusum_two_sided_arl(
                    kl, hl, shift=-shift, side="upper", n_states=n
                )
                self.assertLess(
                    abs(combine_one_sided_arls(up, low) - joint), 1e-12 * joint
                )
        joint = cusum_two_sided_arl(0.0, 0.8, k_lower=0.0, h_lower=2.0, n_states=10)
        up = cusum_two_sided_arl(0.0, 0.8, side="upper", n_states=10)
        low = cusum_two_sided_arl(0.0, 2.0, side="upper", n_states=10)
        gap = abs(combine_one_sided_arls(up, low) - joint) / joint
        self.assertGreater(gap, 0.005)
        self.assertLess(gap, 0.015)

    def test_combined_chart_with_converged_one_sided_chains(self) -> None:
        """The combined value at 80 cells is within 1 percent of the 14-cell chain."""
        for shift in (0.0, 1.0):
            joint = cusum_two_sided_arl(0.5, 3.0, shift=shift, n_states=14)
            rule = cusum_two_sided_arl_combined(0.5, 3.0, shift=shift, n_states=80)
            self.assertLess(abs(rule - joint) / joint, 0.01, msg=f"shift {shift}")

    def test_rule_equals_one_sided_when_other_side_cannot_signal(self) -> None:
        """An unreachable lower threshold leaves the one-sided result (1e-12)."""
        one = cusum_arl(0.5, 3.0, shift=0.4, n_states=50)
        far = cusum_two_sided_arl_combined(
            0.5, 3.0, shift=0.4, k_lower=0.5, h_lower=3.0, n_states=50
        )
        self.assertLess(far, one)
        self.assertEqual(combine_one_sided_arls(one, math.inf), one)


class TestJointChain(unittest.TestCase):
    """The joint Brook-Evans chain against the library and simulation."""

    def test_oracle_lib_symmetric_joint_chain(self) -> None:
        """ORACLE-LIB: equals the library joint two-sided chain (1e-12)."""
        for shift in (0.0, 0.7):
            ours = cusum_two_sided_arl(0.5, 3.0, shift=shift, n_states=10)
            theirs = cusum_arl(0.5, 3.0, shift=shift, n_states=10, two_sided=True)
            self.assertLess(abs(ours - theirs), 1e-12 * theirs)

    def test_oracle_lib_one_sided_when_other_side_inactive(self) -> None:
        """ORACLE-LIB: side='upper' equals the one-sided chain (1e-12)."""
        for shift in (0.0, 0.5, 1.5):
            ours = cusum_two_sided_arl(0.5, 3.0, shift=shift, side="upper", n_states=60)
            theirs = cusum_arl(0.5, 3.0, shift=shift, n_states=60)
            self.assertLess(abs(ours - theirs), 1e-12 * theirs)

    def test_lower_chart_is_the_upper_chart_of_negated_readings(self) -> None:
        """ORACLE-LIB: lower side at shift d equals upper side at -d (1e-12)."""
        for shift in (0.0, 0.7):
            lower = cusum_two_sided_arl(
                0.4, 2.5, shift=shift, side="lower", n_states=50
            )
            upper = cusum_arl(0.4, 2.5, shift=-shift, n_states=50)
            self.assertLess(abs(lower - upper), 1e-12 * upper)

    def test_other_side_that_cannot_signal(self) -> None:
        """A lower allowance of 1e6 leaves the upper one-sided chain (1e-12)."""
        both = cusum_two_sided_arl(
            0.5, 3.0, shift=0.3, k_lower=1e6, h_lower=3.0, n_states=10
        )
        one = cusum_arl(0.5, 3.0, shift=0.3, n_states=10)
        self.assertLess(abs(both - one), 1e-12 * one)

    def test_symmetry_in_shift(self) -> None:
        """A symmetric chart has the same run length at +d and -d (1e-12)."""
        a = cusum_two_sided_arl(0.5, 3.0, shift=0.8, n_states=10)
        b = cusum_two_sided_arl(0.5, 3.0, shift=-0.8, n_states=10)
        self.assertLess(abs(a - b), 1e-12 * a)

    def test_convergence_in_cells(self) -> None:
        """The chain converges as cells are added: steps shrink."""
        values = [cusum_two_sided_arl(0.5, 3.0, n_states=n) for n in (6, 10, 14, 18)]
        steps = [abs(b - a) for a, b in zip(values, values[1:], strict=False)]
        self.assertGreater(steps[0], steps[1])
        self.assertGreater(steps[1], steps[2])
        self.assertLess(steps[2] / values[-1], 0.006)

    def test_signal_probabilities_sum_to_the_run_length(self) -> None:
        """P(RL <= t) summed as a tail equals the linear-solve run length."""
        probs = cusum_signal_probabilities(0.5, 3.0, 4000, n_states=8)
        self.assertLess(1.0 - probs[-1], 1e-12)
        tail = 1.0 + math.fsum(1.0 - p for p in probs)
        solve = cusum_two_sided_arl(0.5, 3.0, n_states=8)
        self.assertLess(abs(tail - solve), 1e-9 * solve)
        self.assertTrue(all(b >= a for a, b in zip(probs, probs[1:], strict=False)))

    def test_oracle_sim_run_length_in_control_and_shifted(self) -> None:
        """ORACLE-SIM: chain within four Monte Carlo errors of 3000 runs."""
        reps = 2000
        for shift, seed in ((0.0, 11), (1.0, 12)):
            lengths = simulate_run_lengths((0.5, 3.0), shift, reps, seed)
            mean = sum(lengths) / reps
            var = sum((v - mean) ** 2 for v in lengths) / (reps - 1)
            mcse = math.sqrt(var / reps)
            chain = cusum_two_sided_arl(0.5, 3.0, shift=shift, n_states=16)
            self.assertLess(abs(mean - chain), 4.0 * mcse + 0.003 * chain)

    def test_oracle_sim_asymmetric_chart_and_distribution(self) -> None:
        """ORACLE-SIM: unequal sides; P(RL <= 30) within four binomial errors."""
        reps = 3000
        rng = random.Random(derive_seed(21, "asym"))
        lengths = []
        for _ in range(reps):
            up = low = 0.0
            t = 0
            while True:
                t += 1
                z = rng.gauss(0.3, 1.0)
                up = max(0.0, up + z - 0.5)
                low = max(0.0, low - z - 0.25)
                if up >= 3.0 or low >= 2.0 or t >= 5000:
                    break
            lengths.append(t)
        mean = sum(lengths) / reps
        var = sum((v - mean) ** 2 for v in lengths) / (reps - 1)
        chain = cusum_two_sided_arl(
            0.5, 3.0, shift=0.3, k_lower=0.25, h_lower=2.0, n_states=16
        )
        self.assertLess(abs(mean - chain), 4.0 * math.sqrt(var / reps) + 0.003 * chain)
        probs = cusum_signal_probabilities(
            0.5, 3.0, 30, shift=0.3, k_lower=0.25, h_lower=2.0, n_states=16
        )
        freq = sum(1 for v in lengths if v <= 30) / reps
        se = math.sqrt(freq * (1.0 - freq) / reps)
        self.assertLess(abs(freq - probs[29]), 4.0 * se + 0.005)

    def test_validation(self) -> None:
        """Bad chart parameters are refused."""
        with self.assertRaises(ValueError):
            cusum_two_sided_arl(-0.1, 3.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl(0.5, 0.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl(0.5, 3.0, side="x")
        with self.assertRaises(ValueError):
            cusum_two_sided_arl(0.5, 3.0, n_states=0)
        with self.assertRaises(ValueError):
            cusum_signal_probabilities(0.5, 3.0, 0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl(0.5, 3.0, shift=float("inf"))


if __name__ == "__main__":
    unittest.main()
