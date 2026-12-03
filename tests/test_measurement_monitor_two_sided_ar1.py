"""Tests for the two-sided CUSUM under autocorrelated readings.

No fixture of ``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``
covers this chart, so the oracles carry ``ORACLE-`` names and are independent
routes:

* ``ORACLE-ENUM``: exhaustive enumeration of every path of a small lattice
  chart with Markov readings, in exact rational arithmetic;
* ``ORACLE-TAIL``: the mean run length as the sum of ``P(RL > t)`` from a
  float propagation written in this file;
* ``ORACLE-IND``: the existing independent-reading chains
  (``cusum_lattice_arl``, ``cusum_two_sided_arl``) at ``phi = 0``;
* ``ORACLE-NYS``: the one-sided Nystroem solution ``cusum_arl_ar1``;
* ``ORACLE-SCAN``: an exhaustive scan over thresholds;
* ``ORACLE-SIM``: seeded run-length simulation, only a check within its
  standard error (plus the stated grid error), never an expected value.

References:
    [REF-PAGE-1954], [REF-BROOK-EVANS-1972]. Equations [EQ-MEAS-QC-080],
    [EQ-MEAS-QC-081], [EQ-MEAS-QC-082], [EQ-MEAS-QC-083].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from probstat.foundations.random_streams import derive_seed
from probstat.measurement import (
    RunLengthStudy,
    cusum_arl_ar1,
    cusum_lattice_arl,
    cusum_lattice_dar1_arl,
    cusum_lattice_dar1_limit,
    cusum_lattice_dar1_signal_probabilities,
    cusum_markov_lattice_arl,
    cusum_markov_lattice_signal_probabilities,
    cusum_two_sided_arl,
    cusum_two_sided_arl_ar1,
    cusum_two_sided_limit_ar1,
    cusum_two_sided_residual_arl,
    cusum_two_sided_run_length_study,
    cusum_two_sided_signal_probabilities_ar1,
    dar1_chain,
)

F = Fraction
THREE = [(-1, F(1, 4)), (0, F(1, 2)), (1, F(1, 4))]
FIVE = [(-2, F(1, 10)), (-1, F(1, 5)), (0, F(2, 5)), (1, F(1, 5)), (2, F(1, 10))]


def first_signal_by_prefix(
    chain: tuple[list[int], list[Fraction], list[list[Fraction]]],
    k: int,
    h: int,
    kl: int,
    hl: int,
    horizon: int,
) -> list[Fraction]:
    """Return ``P(RL <= t)`` by depth-first enumeration of reading prefixes.

    References:
        [EQ-MEAS-QC-080]. Each prefix is extended until it signals; its
        probability is added to every horizon at or after the signal.

    """
    values, initial, matrix = chain
    n = len(values)
    mass = [Fraction(0)] * horizon

    def walk(t: int, last: int, u: int, low: int, prob: Fraction) -> None:
        """Extend the prefix by the reading ``t + 1``.

        References:
            [EQ-MEAS-QC-080]. Depth-first path enumeration.

        """
        if t == horizon:
            return
        for b in range(n):
            p = prob * (initial[b] if t == 0 else matrix[last][b])
            if p == 0:
                continue
            z = values[b]
            u2 = max(0, u + z - k)
            l2 = max(0, low - z - kl)
            if u2 >= h or l2 >= hl:
                for tt in range(t, horizon):
                    mass[tt] += p
            else:
                walk(t + 1, b, u2, l2, p)

    walk(0, 0, 0, 0, Fraction(1))
    return mass


def float_tail_arl(
    chain: tuple[list[int], list[Fraction], list[list[Fraction]]],
    k: int,
    h: int,
    kl: int,
    hl: int,
    steps: int,
) -> float:
    """Return the run length as ``sum_t P(RL > t)`` by float propagation.

    References:
        [EQ-MEAS-QC-080]. ``ARL = sum_{t >= 0} P(RL > t)`` with the law of
        ``(u, l, last reading)`` propagated reading by reading.

    """
    values, initial, matrix = chain
    n = len(values)
    law: dict[tuple[int, int, int], float] = {}
    for b in range(n):
        z = values[b]
        u2, l2 = max(0, z - k), max(0, -z - kl)
        if u2 < h and l2 < hl:
            law[(u2, l2, b)] = law.get((u2, l2, b), 0.0) + float(initial[b])
    total = 1.0 + sum(law.values())
    for _ in range(steps):
        nxt: dict[tuple[int, int, int], float] = {}
        for (u, low, a), mass in law.items():
            for b in range(n):
                z = values[b]
                u2, l2 = max(0, u + z - k), max(0, low - z - kl)
                if u2 < h and l2 < hl:
                    key = (u2, l2, b)
                    nxt[key] = nxt.get(key, 0.0) + mass * float(matrix[a][b])
        law = nxt
        total += sum(law.values())
    return total


def simulate_lattice(
    chain: tuple[list[int], list[Fraction], list[list[Fraction]]],
    k: int,
    h: int,
    reps: int,
    seed: int,
) -> tuple[float, float]:
    """Return the mean and standard error of simulated lattice run lengths.

    References:
        [EQ-MEAS-QC-080]. Simulates the reading chain and the two statistics.

    """
    values, initial, matrix = chain
    rng = random.Random(derive_seed(seed, "lattice"))
    n = len(values)
    lengths = []
    for _ in range(reps):
        a = rng.choices(range(n), weights=[float(p) for p in initial])[0]
        u = low = 0
        t = 0
        while True:
            t += 1
            z = values[a]
            u, low = max(0, u + z - k), max(0, low - z - k)
            if u >= h or low >= h:
                break
            a = rng.choices(range(n), weights=[float(p) for p in matrix[a]])[0]
        lengths.append(t)
    mean = sum(lengths) / reps
    var = sum((v - mean) ** 2 for v in lengths) / (reps - 1)
    return mean, math.sqrt(var / reps)


class TestLatticeMarkov(unittest.TestCase):
    """The exact lattice chain with Markov readings."""

    def test_oracle_ind_phi_zero_equals_independent_chain(self) -> None:
        """ORACLE-IND: at phi = 0 the exact run length is the library's."""
        for law, k, h in ((THREE, 0, 3), (FIVE, 1, 3), (FIVE, 0, 4)):
            got = cusum_lattice_dar1_arl(law, 0, k, h)
            self.assertEqual(got, cusum_lattice_arl(law, k, h))
        asym = cusum_lattice_dar1_arl(FIVE, 0, 1, 3, k_lower=0, h_lower=4)
        self.assertEqual(asym, cusum_lattice_arl(FIVE, 1, 3, k_lower=0, h_lower=4))
        for side in ("upper", "lower"):
            self.assertEqual(
                cusum_lattice_dar1_arl(FIVE, F(0), 1, 3, side=side),
                cusum_lattice_arl(FIVE, 1, 3, side=side),
            )

    def test_dar1_chain_has_correlation_phi_to_the_lag(self) -> None:
        """The repeat-or-redraw chain has stationary law pi and correlation phi^t."""
        phi = F(2, 5)
        values, pi, matrix = dar1_chain(FIVE, phi)
        n = len(values)
        for j in range(n):
            self.assertEqual(sum(pi[i] * matrix[i][j] for i in range(n)), pi[j])
        mean = sum(v * p for v, p in zip(values, pi, strict=True))
        var = sum((v - mean) ** 2 * p for v, p in zip(values, pi, strict=True))
        power = [[F(int(i == j)) for j in range(n)] for i in range(n)]
        for lag in (1, 2, 3):
            power = [
                [sum(power[i][m] * matrix[m][j] for m in range(n)) for j in range(n)]
                for i in range(n)
            ]
            cov = sum(
                pi[i] * (values[i] - mean) * power[i][j] * (values[j] - mean)
                for i in range(n)
                for j in range(n)
            )
            self.assertEqual(cov / var, phi**lag)

    def test_oracle_enum_signal_probabilities_dar1(self) -> None:
        """ORACLE-ENUM: P(RL <= t) equals the walk over all 3^8 paths."""
        chain = dar1_chain(THREE, F(1, 3))
        exact = cusum_lattice_dar1_signal_probabilities(THREE, F(1, 3), 0, 2, 8)
        self.assertEqual(exact, first_signal_by_prefix(chain, 0, 2, 0, 2, 8))

    def test_oracle_enum_asymmetric_five_point(self) -> None:
        """ORACLE-ENUM: unequal sides with the five-point law, 5^6 paths."""
        chain = dar1_chain(FIVE, F(1, 2))
        exact = cusum_lattice_dar1_signal_probabilities(
            FIVE, F(1, 2), 1, 3, 6, k_lower=0, h_lower=4
        )
        self.assertEqual(exact, first_signal_by_prefix(chain, 1, 3, 0, 4, 6))

    def test_oracle_enum_general_markov_chain(self) -> None:
        """ORACLE-ENUM: a non-stationary two-state chain with a skewed start."""
        values = [-1, 2]
        initial = [F(1, 5), F(4, 5)]
        matrix = [[F(1, 3), F(2, 3)], [F(3, 4), F(1, 4)]]
        exact = cusum_markov_lattice_signal_probabilities(
            values, initial, matrix, 0, 3, 9, k_lower=1, h_lower=2
        )
        walk = first_signal_by_prefix((values, initial, matrix), 0, 3, 1, 2, 9)
        self.assertEqual(exact, walk)

    def test_oracle_tail_run_length_is_the_tail_sum(self) -> None:
        """ORACLE-TAIL: the exact run length equals the float tail sum."""
        for phi in (F(1, 3), F(3, 4)):
            chain = dar1_chain(THREE, phi)
            exact = cusum_lattice_dar1_arl(THREE, phi, 0, 3)
            tail = float_tail_arl(chain, 0, 3, 0, 3, 900)
            self.assertAlmostEqual(float(exact), tail, delta=1e-9 * tail)

    def test_dependence_does_not_move_the_run_length_monotonically(self) -> None:
        """ORACLE-TAIL: the run length of this chart falls and then rises with phi.

        With ``k = 0`` and a law that puts half its mass on zero, strong
        persistence keeps the statistics frozen at zero readings, so the
        in-control run length is not monotone in the repeat probability.
        """
        phis = [F(i, 4) for i in range(4)]
        values = [cusum_lattice_dar1_arl(THREE, p, 0, 3) for p in phis]
        for p, v in zip(phis, values, strict=True):
            tail = float_tail_arl(dar1_chain(THREE, p), 0, 3, 0, 3, 900)
            self.assertAlmostEqual(float(v), tail, delta=1e-9 * tail)
        self.assertLess(values[2], values[0])
        self.assertGreater(values[3], values[2])

    def test_oracle_sim_lattice_run_length(self) -> None:
        """ORACLE-SIM: seeded runs agree within 4 standard errors."""
        phi = F(1, 2)
        chain = dar1_chain(THREE, phi)
        exact = float(cusum_lattice_dar1_arl(THREE, phi, 0, 3))
        mean, err = simulate_lattice(chain, 0, 3, 20000, 11)
        self.assertLess(abs(mean - exact), 4.0 * err)

    def test_oracle_scan_limit_is_the_smallest_threshold(self) -> None:
        """ORACLE-SCAN: the integer search equals a scan of every threshold."""
        for side, top in (("upper", 11), ("both", 4)):
            for phi in (F(0), F(1, 2), F(3, 4)):
                scan = {
                    h: cusum_lattice_dar1_arl(THREE, phi, 0, h, side=side)
                    for h in range(1, top + 1)
                }
                targets = (6, 12, 25) if side == "upper" else (4, 6, 9)
                for target in targets:
                    if scan[top] < target:
                        continue
                    first = min(h for h, v in scan.items() if v >= target)
                    h, arl = cusum_lattice_dar1_limit(
                        THREE, phi, 0, target, side=side, h_max=top
                    )
                    self.assertEqual(h, first)
                    self.assertEqual(arl, scan[first])
                    self.assertLess(scan[first - 1] if first > 1 else 0, target)

    def test_run_length_does_not_decrease_with_the_threshold(self) -> None:
        """The monotonicity the integer search relies on, checked in exact form."""
        values = [
            cusum_lattice_dar1_arl(FIVE, F(1, 2), 1, h, side="upper")
            for h in range(1, 9)
        ]
        self.assertEqual(values, sorted(values))

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            dar1_chain(THREE, F(1))
        with self.assertRaises(ValueError):
            dar1_chain(THREE, -0.1)
        with self.assertRaises(ValueError):
            dar1_chain([(0, F(1, 2)), (0, F(1, 2))], 0.5)
        with self.assertRaises(ValueError):
            cusum_markov_lattice_arl([0, 1], [F(1, 2), F(1, 2)], [[F(1), F(0)]], 0, 2)
        with self.assertRaises(ValueError):
            cusum_markov_lattice_arl(
                [0, 1], [F(1, 2), F(1, 2)], [[F(1, 2), F(1, 2)], [F(1), F(1, 2)]], 0, 2
            )
        with self.assertRaises(ValueError):
            cusum_lattice_dar1_signal_probabilities(THREE, 0.5, 0, 2, 0)
        with self.assertRaises(ValueError):
            cusum_lattice_dar1_arl(THREE, 0.5, 1, 3)  # cannot signal
        with self.assertRaises(ValueError):
            cusum_lattice_dar1_limit(THREE, 0.5, 0, 1e9, h_max=3)
        with self.assertRaises(ValueError):
            cusum_lattice_dar1_limit(THREE, 0.5, 0, 1)


class TestGaussianGrid(unittest.TestCase):
    """The joint grid chain for Gaussian AR(1) readings."""

    def test_oracle_ind_phi_zero_equals_independent_chain(self) -> None:
        """ORACLE-IND: at phi = 0 the grid chain equals the independent chain."""
        cases = (
            dict(k=0.5, h=3.0, shift=0.0),
            dict(k=0.5, h=3.0, shift=0.7),
            dict(k=0.25, h=2.0, shift=0.0, k_lower=0.5, h_lower=3.0),
            dict(k=0.5, h=3.0, shift=-0.4, side="upper"),
        )
        for case in cases:
            ref = cusum_two_sided_arl(
                case["k"],
                case["h"],
                shift=case["shift"],
                k_lower=case.get("k_lower"),
                h_lower=case.get("h_lower"),
                side=case.get("side", "both"),
                n_states=5,
            )
            got = cusum_two_sided_arl_ar1(
                case["k"],
                case["h"],
                phi=0.0,
                shift=case["shift"],
                k_lower=case.get("k_lower"),
                h_lower=case.get("h_lower"),
                side=case.get("side", "both"),
                n_states=5,
                n_z=6,
            )
            self.assertAlmostEqual(got, ref, delta=1e-12 * ref)

    def test_oracle_tail_signal_probabilities_sum_to_the_run_length(self) -> None:
        """ORACLE-TAIL: sum of P(RL > t) from propagation equals the solve."""
        kw = dict(phi=0.5, shift=0.5, n_states=4, n_z=6)
        arl = cusum_two_sided_arl_ar1(0.5, 3.0, **kw)
        probs = cusum_two_sided_signal_probabilities_ar1(0.5, 3.0, 400, **kw)
        tail = 1.0 + sum(1.0 - p for p in probs)
        self.assertAlmostEqual(arl, tail, delta=1e-9 * arl)
        self.assertEqual(probs, sorted(probs))
        self.assertGreater(probs[0], 0.0)
        self.assertLess(probs[0], probs[-1])

    def test_oracle_nys_upper_chart_converges_to_the_nystroem_solution(self) -> None:
        """ORACLE-NYS: the one-sided grid chain approaches cusum_arl_ar1."""
        for phi in (-0.5, 0.5):
            ref = cusum_arl_ar1(0.5, 2.0, phi=phi)
            coarse = cusum_two_sided_arl_ar1(
                0.5, 2.0, phi=phi, side="upper", n_states=4, n_z=6
            )
            fine = cusum_two_sided_arl_ar1(
                0.5, 2.0, phi=phi, side="upper", n_states=10, n_z=20
            )
            self.assertLess(abs(fine / ref - 1.0), 0.02)
            self.assertLess(abs(fine - ref), abs(coarse - ref))

    def test_oracle_sim_two_sided_readings_chart(self) -> None:
        """ORACLE-SIM: the grid run length against seeded runs of the chart."""
        for phi, shift in ((0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)):
            grid = cusum_two_sided_arl_ar1(
                0.5, 3.0, phi=phi, shift=shift, n_states=6, n_z=14
            )
            study = cusum_two_sided_run_length_study(
                0.5, 3.0, phi=phi, shift=shift, n_runs=7000, seed=3
            )
            self.assertEqual(study.n_censored, 0)
            # grid error of a few percent is stated, so allow 3 percent
            self.assertLess(
                abs(grid - study.mean), 4.0 * study.standard_error + 0.03 * grid
            )

    def test_refining_the_grid_converges_to_the_simulation(self) -> None:
        """ORACLE-SIM: successive refinements shrink and end at the seeded runs."""
        grids = [
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, n_states=n, n_z=m)
            for n, m in ((3, 4), (4, 8), (5, 16), (6, 20))
        ]
        steps = [abs(b - a) for a, b in zip(grids, grids[1:], strict=False)]
        self.assertLess(steps[1], 0.2 * steps[0])
        self.assertLess(steps[2], steps[1])
        study = cusum_two_sided_run_length_study(
            0.5, 3.0, phi=0.5, n_runs=12000, seed=5
        )
        self.assertLess(
            abs(grids[-1] - study.mean), 4.0 * study.standard_error + 0.01 * grids[-1]
        )

    def test_positive_autocorrelation_shortens_the_in_control_run(self) -> None:
        """The in-control run length falls as phi grows from zero."""
        values = [
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=p, n_states=4, n_z=8)
            for p in (0.0, 0.3, 0.6)
        ]
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=1.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, n_z=1)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, z_span=0.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, n_states=0)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(-0.5, 3.0, phi=0.5)
        with self.assertRaises(ValueError):
            cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, side="middle")
        with self.assertRaises(ValueError):
            cusum_two_sided_signal_probabilities_ar1(0.5, 3.0, 0, phi=0.5)


class TestResidualChart(unittest.TestCase):
    """The chart of one-step prediction errors."""

    def test_oracle_ind_in_control_does_not_depend_on_phi(self) -> None:
        """ORACLE-IND: with phi known the in-control run is the independent one."""
        ref = cusum_two_sided_arl(0.5, 3.0, n_states=12)
        for phi in (-0.7, 0.0, 0.4, 0.9):
            got = cusum_two_sided_residual_arl(0.5, 3.0, phi=phi)
            self.assertAlmostEqual(got, ref, delta=1e-12 * ref)

    def test_oracle_ind_phi_zero_shifted(self) -> None:
        """ORACLE-IND: at phi = 0 the shifted residual chart is the independent one."""
        ref = cusum_two_sided_arl(0.5, 3.0, shift=0.8, n_states=12)
        got = cusum_two_sided_residual_arl(0.5, 3.0, phi=0.0, shift=0.8)
        self.assertAlmostEqual(got, ref, delta=1e-12 * ref)

    def test_oracle_sim_first_residual_and_later_shift(self) -> None:
        """ORACLE-SIM: the two-stage run length against simulated residual runs."""
        for phi, shift in ((0.5, 1.0), (-0.5, 1.0), (0.8, 1.5)):
            exact = cusum_two_sided_residual_arl(0.5, 3.0, phi=phi, shift=shift)
            study = cusum_two_sided_run_length_study(
                0.5,
                3.0,
                phi=phi,
                shift=shift,
                chart="residuals",
                n_runs=7000,
                seed=7,
            )
            self.assertLess(abs(exact - study.mean), 4.0 * study.standard_error)

    def test_a_persistent_shift_is_seen_less_by_the_residual_chart(self) -> None:
        """For phi > 0 the later residual shift is smaller than the reading shift."""
        direct = cusum_two_sided_residual_arl(0.5, 3.0, phi=0.0, shift=1.0)
        filtered = cusum_two_sided_residual_arl(0.5, 3.0, phi=0.6, shift=1.0)
        self.assertGreater(filtered, direct)

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            cusum_two_sided_residual_arl(0.5, 3.0, phi=-1.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_residual_arl(0.5, 3.0, phi=0.5, n_states=0)


class TestRunLengthStudy(unittest.TestCase):
    """The seeded simulation."""

    def test_same_seed_same_result(self) -> None:
        """The study is reproducible and a different seed gives another path."""
        a = cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, n_runs=300, seed=1)
        b = cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, n_runs=300, seed=1)
        c = cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, n_runs=300, seed=2)
        self.assertEqual(a, b)
        self.assertNotEqual(a.mean, c.mean)
        self.assertIsInstance(a, RunLengthStudy)

    def test_residual_filter_with_zero_coefficient_is_the_readings_chart(self) -> None:
        """A residual filter with c = 0 does nothing: same stream, same runs."""
        readings = cusum_two_sided_run_length_study(
            0.5, 3.0, phi=0.6, shift=0.5, n_runs=500, seed=4
        )
        filtered = cusum_two_sided_run_length_study(
            0.5,
            3.0,
            phi=0.6,
            shift=0.5,
            chart="residuals",
            chart_phi=0.0,
            n_runs=500,
            seed=4,
        )
        self.assertEqual(readings, filtered)

    def test_a_wrong_filter_coefficient_breaks_the_in_control_run(self) -> None:
        """ORACLE-SIM: a correct filter gives the independent run length."""
        ref = cusum_two_sided_arl(0.5, 3.0, n_states=14)
        right = cusum_two_sided_run_length_study(
            0.5, 3.0, phi=0.6, chart="residuals", n_runs=6000, seed=9
        )
        self.assertLess(abs(right.mean - ref), 4.0 * right.standard_error + 0.01 * ref)
        wrong = cusum_two_sided_run_length_study(
            0.5, 3.0, phi=0.6, chart="residuals", chart_phi=0.0, n_runs=6000, seed=9
        )
        self.assertLess(wrong.mean, 0.6 * ref)

    def test_censoring_is_reported(self) -> None:
        """A chart that cannot signal in the cap is counted as censored."""
        study = cusum_two_sided_run_length_study(
            0.5, 8.0, phi=0.2, n_runs=20, max_length=30, seed=1
        )
        self.assertEqual(study.n_censored, 20)
        self.assertEqual(study.mean, 30.0)

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, chart="both")
        with self.assertRaises(ValueError):
            cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, n_runs=1)
        with self.assertRaises(ValueError):
            cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, max_length=0)
        with self.assertRaises(ValueError):
            cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, chart_phi=1.5)


class TestLimitSearch(unittest.TestCase):
    """The threshold that gives a target run length on the grid chain."""

    def test_oracle_scan_limit_is_bracketed_by_a_scan(self) -> None:
        """ORACLE-SCAN: the root lies between the scan values that straddle it."""
        kw = dict(phi=0.5, n_states=4, n_z=6)
        target = 100.0
        limit = cusum_two_sided_limit_ar1(target, 0.5, **kw)
        arl = cusum_two_sided_arl_ar1(0.5, limit, **kw)
        self.assertAlmostEqual(math.log(arl), math.log(target), delta=1e-7)
        grid = [0.25 * i for i in range(1, 41)]
        scan = [cusum_two_sided_arl_ar1(0.5, h, **kw) for h in grid]
        self.assertEqual(scan, sorted(scan))
        first = next(i for i, v in enumerate(scan) if v >= target)
        self.assertLess(grid[first - 1], limit)
        self.assertLessEqual(limit, grid[first])

    def test_oracle_ind_phi_zero_limit_equals_bisection_on_the_independent_chain(
        self,
    ) -> None:
        """ORACLE-IND: at phi = 0 the limit is the root of the independent chain."""
        target = 150.0
        limit = cusum_two_sided_limit_ar1(target, 0.5, phi=0.0, n_states=5, n_z=4)
        low, high = 1.0, 8.0
        for _ in range(60):
            mid = 0.5 * (low + high)
            if cusum_two_sided_arl(0.5, mid, n_states=5) < target:
                low = mid
            else:
                high = mid
        self.assertAlmostEqual(limit, 0.5 * (low + high), delta=1e-6)

    def test_positive_autocorrelation_needs_a_larger_threshold(self) -> None:
        """For the same in-control run length phi > 0 needs a larger threshold."""
        kw = dict(n_states=4, n_z=6)
        h0 = cusum_two_sided_limit_ar1(100.0, 0.5, phi=0.0, **kw)
        h5 = cusum_two_sided_limit_ar1(100.0, 0.5, phi=0.5, **kw)
        self.assertGreater(h5, h0)

    def test_errors(self) -> None:
        """Invalid inputs are rejected."""
        with self.assertRaises(ValueError):
            cusum_two_sided_limit_ar1(1.0, 0.5, phi=0.5)
        with self.assertRaises(ValueError):
            cusum_two_sided_limit_ar1(100.0, 0.5, phi=0.5, tolerance=0.0)
        with self.assertRaises(ValueError):
            cusum_two_sided_limit_ar1(
                1e12, 0.5, phi=0.5, n_states=3, n_z=4, max_limit=2.0
            )


if __name__ == "__main__":
    unittest.main()
