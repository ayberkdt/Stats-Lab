"""Tests for a detection probability that depends on the number of earlier checks.

The roadmap catalogue has no fixture for this model, so no test carries an
``FX-`` identifier. Every expected number is recomputed in the test by a route
that does not use the code under test:

- the constant-probability policy of ``oot_frailty_imperfect`` (the table of
  one value, or of equal values, must reproduce it);
- a double sum over the cell of the failure and the number of the check that
  finds it, written with plain loops from the definition of the model;
- a Simpson integral of the survival function for ``E[min(X, T)]``;
- an exhaustive scan of the cost rate over the age;
- the probability of every history written as a sum over the failure interval
  and the detection index, and the normalisation of those probabilities;
- seeded renewal and history simulations, compared only within a stated number
  of Monte Carlo standard errors and never used as expected values;
- a grid of neighbouring parameter values and central differences of another
  step for the maximum and the covariance of the fit;
- the survival function of the chi-square law with one degree of freedom from
  the normal law, for the p-value of the likelihood-ratio test.

References:
    [EQ-MEAS-TRC-072], [EQ-MEAS-TRC-073], [EQ-MEAS-TRC-110],
    [EQ-MEAS-TRC-111], [EQ-MEAS-TRC-112], [EQ-MEAS-TRC-113].

"""

from __future__ import annotations

import math
import statistics
import unittest
from statistics import NormalDist

from uncertis.measurement import (
    CheckCountDetection,
    CheckHistory,
    ImperfectCheckCosts,
    check_count_cost_rate,
    check_count_cycle,
    check_history_loglikelihood,
    detection_trend_test,
    fit_check_count_detection,
    fit_fading_detection,
    imperfect_checked_cost_rate,
    imperfect_checked_cycle,
    optimal_check_count_age,
    optimal_imperfect_checked_age,
    simulate_check_count_replacement,
    simulate_check_histories,
)

COSTS = ImperfectCheckCosts(
    replacement_cost=1.0,
    failure_cost=5.0,
    undetected_cost_rate=2.0,
    downtime_detected=0.2,
    downtime_preventive=0.1,
    downtime_cost_rate=3.0,
)


def survival(x: float, eta: float, beta: float) -> float:
    """Return the Weibull survival function written out.

    Args:
        x: Time.
        eta: Scale.
        beta: Shape.

    Returns:
        ``exp(-(x / eta)^beta)``.

    References:
        [EQ-MEAS-TRC-062].

    """
    return math.exp(-((x / eta) ** beta))


def probability_at(table: tuple[float, ...], n: int) -> float:
    """Return ``p_n`` of a table with the last value held.

    Args:
        table: The probabilities.
        n: The count, at least 1.

    Returns:
        ``p_n``.

    References:
        [EQ-MEAS-TRC-110].

    """
    return table[min(n, len(table)) - 1]


def brute_cycle(
    age: float, tau: float, table: tuple[float, ...], eta: float, beta: float
) -> tuple[float, float]:
    """Return ``(L, P_d)`` by the double sum over the failure cell and the count.

    For ``age = inf`` the cells run to the horizon where the survival function
    is below ``1e-30`` and the counts to 700.

    Args:
        age: Replacement age.
        tau: Check interval.
        table: The probabilities.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        The expected operating length and the probability of a detection.

    References:
        [EQ-MEAS-TRC-110].

    """
    infinite = math.isinf(age)
    if infinite:
        cells = int(eta * 70.0 ** (1.0 / beta) / tau) + 2
        last = cells + 700
    else:
        cells = last = int(age / tau)
    length = 0.0
    detected = 0.0
    for i in range(1, cells + 1):
        c = survival((i - 1) * tau, eta, beta) - survival(i * tau, eta, beta)
        missed = 1.0
        for n in range(1, last - i + 2):
            p = probability_at(table, n)
            length += c * (i + n - 1) * tau * missed * p
            detected += c * missed * p
            missed *= 1.0 - p
        if not infinite:
            length += c * age * missed
    if not infinite:
        length += age * survival(last * tau, eta, beta)
    return length, detected


def simpson_mean_min(age: float, eta: float, beta: float, n: int = 4000) -> float:
    """Return ``E[min(X, T)] = int_0^T S`` by Simpson's rule.

    Args:
        age: Age ``T``.
        eta: Weibull scale.
        beta: Weibull shape.
        n: Even number of panels.

    Returns:
        The integral.

    References:
        [EQ-MEAS-TRC-062].

    """
    h = age / n
    total = survival(0.0, eta, beta) + survival(age, eta, beta)
    for k in range(1, n):
        total += (4.0 if k % 2 else 2.0) * survival(k * h, eta, beta)
    return total * h / 3.0


def brute_history_probability(
    history: CheckHistory,
    tau: float,
    table: tuple[float, ...],
    eta: float,
    beta: float,
) -> float:
    """Return the probability of one history by the definition.

    Found at the check ``k``: the failure lies in the cell ``i <= k`` and is
    missed at its counts ``1, ..., k - i`` and found at the count ``k - i + 1``.
    Replaced without a find after ``m`` checks: the failure is after ``m tau`` or
    lies in a cell ``i <= m`` and is missed at all its counts up to
    ``m - i + 1``.

    Args:
        history: The history.
        tau: Check interval.
        table: The probabilities.
        eta: Weibull scale.
        beta: Weibull shape.

    Returns:
        The probability of the history.

    References:
        [EQ-MEAS-TRC-112].

    """
    k = history.checks
    total = 0.0
    if history.found:
        for i in range(1, k + 1):
            c = survival((i - 1) * tau, eta, beta) - survival(i * tau, eta, beta)
            miss = 1.0
            for n in range(1, k - i + 1):
                miss *= 1.0 - probability_at(table, n)
            total += c * miss * probability_at(table, k - i + 1)
        return total
    total = survival(k * tau, eta, beta)
    for i in range(1, k + 1):
        c = survival((i - 1) * tau, eta, beta) - survival(i * tau, eta, beta)
        miss = 1.0
        for n in range(1, k - i + 2):
            miss *= 1.0 - probability_at(table, n)
        total += c * miss
    return total


class TestDetectionTable(unittest.TestCase):
    """The table of probabilities and its stated families."""

    def test_constant_and_held_last_value(self) -> None:
        """A table holds its last value for counts beyond its length."""
        det = CheckCountDetection((0.2, 0.5, 0.9))
        self.assertEqual(
            [det.probability(n) for n in (1, 2, 3, 4, 50)],
            [0.2, 0.5, 0.9, 0.9, 0.9],
        )
        self.assertEqual(det.last, 0.9)
        self.assertEqual(CheckCountDetection.constant(0.4).probabilities, (0.4,))

    def test_families_match_their_formulas(self) -> None:
        """``rising`` and ``fading`` equal their closed forms (exact arithmetic)."""
        rise = CheckCountDetection.rising(0.3, 0.6, 5)
        fade = CheckCountDetection.fading(0.8, 0.7, 5)
        for n in range(1, 6):
            self.assertAlmostEqual(
                rise.probability(n), 1.0 - 0.7 * 0.6 ** (n - 1), places=15
            )
            self.assertAlmostEqual(fade.probability(n), 0.8 * 0.7 ** (n - 1), places=15)
        self.assertEqual(rise.probability(9), rise.probability(5))

    def test_invalid_tables_are_refused(self) -> None:
        """Empty, out-of-range and too long tables, counts below 1."""
        for bad in ((), (0.2, 1.1), (-0.1,), (math.nan,)):
            with self.assertRaises(ValueError):
                CheckCountDetection(bad)
        with self.assertRaises(ValueError):
            CheckCountDetection((0.5,) * 1501)
        with self.assertRaises(ValueError):
            CheckCountDetection.constant(0.5).probability(0)
        with self.assertRaises(ValueError):
            CheckCountDetection.rising(0.3, 1.5, 4)
        with self.assertRaises(ValueError):
            CheckCountDetection.fading(0.3, 0.5, 0)


class TestPolicyAgainstConstantProbability(unittest.TestCase):
    """Check 1: with all probabilities equal the policy is the existing one."""

    def test_cycle_and_cost_rate_equal_imperfect_policy(self) -> None:
        """Every field equals ``imperfect_checked_cycle`` to 1e-10 relative."""
        worst = 0.0
        for shape in (0.7, 1.7, 3.0):
            for p in (0.3, 0.7, 1.0):
                for age in (0.9, 2.3, 5.5, math.inf):
                    if math.isinf(age) and p == 1.0:
                        continue
                    ref = imperfect_checked_cycle(age, 0.25, p, 1.5, shape, COSTS)
                    for det in (
                        CheckCountDetection.constant(p),
                        CheckCountDetection((p, p, p, p)),
                    ):
                        got = check_count_cycle(age, 0.25, det, 1.5, shape, COSTS)
                        for name in (
                            "operating_length",
                            "length",
                            "undetected",
                            "failure_probability",
                            "detected_probability",
                            "expected_cost",
                        ):
                            a = getattr(got, name)
                            b = getattr(ref, name)
                            worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
                    rate = check_count_cost_rate(
                        age, 0.25, CheckCountDetection.constant(p), 1.5, shape, COSTS
                    )
                    ref_rate = imperfect_checked_cost_rate(
                        age, 0.25, p, 1.5, shape, COSTS
                    )
                    worst = max(worst, abs(rate - ref_rate) / ref_rate)
        self.assertLess(worst, 1e-10)

    def test_age_below_first_check_never_detects(self) -> None:
        """For ``T < tau`` the cycle ends at ``T`` with probability one."""
        cyc = check_count_cycle(
            0.2, 0.5, CheckCountDetection((0.5, 0.9)), 1.5, 2.0, COSTS
        )
        self.assertEqual(cyc.detected_probability, 0.0)
        self.assertEqual(cyc.operating_length, 0.2)

    def test_optimal_age_equals_constant_policy(self) -> None:
        """The minimizer for a constant table equals that of the existing search."""
        ref = optimal_imperfect_checked_age(0.3, 0.6, 1.5, 2.2, COSTS)
        got = optimal_check_count_age(
            0.3, CheckCountDetection.constant(0.6), 1.5, 2.2, COSTS
        )
        self.assertAlmostEqual(got.age, ref.age, delta=1e-6 * ref.age)
        self.assertAlmostEqual(got.cost_rate, ref.cost_rate, delta=1e-9 * ref.cost_rate)
        self.assertEqual(got.finite_minimum, ref.finite_minimum)


class TestPolicyAgainstDoubleSum(unittest.TestCase):
    """The cycle against a double sum over the failure cell and the count."""

    def test_operating_length_and_detection_probability(self) -> None:
        """Tables that rise, fall and are not monotone, at several ages."""
        tau, eta = 0.35, 1.6
        tables = (
            (0.2, 0.5, 0.8, 0.4),
            (0.9, 0.5, 0.3, 0.1),
            (0.15, 0.35, 0.6, 0.85, 0.95),
        )
        worst = 0.0
        for table in tables:
            det = CheckCountDetection(table)
            for beta, age in ((1.8, 1.7), (1.3, 2.45), (2.6, 0.7), (0.9, 3.15)):
                length, detected = brute_cycle(age, tau, table, eta, beta)
                cyc = check_count_cycle(age, tau, det, eta, beta, COSTS)
                worst = max(
                    worst,
                    abs(cyc.operating_length - length) / length,
                    abs(cyc.detected_probability - detected),
                )
        self.assertLess(worst, 1e-12)

    def test_infinite_age_tail(self) -> None:
        """Run to detection: the closed tail equals a long double sum."""
        tau, eta, beta = 0.4, 1.3, 1.6
        for table in ((0.2, 0.5, 0.8, 0.4), (0.5,), (0.1, 0.1, 0.6)):
            length, detected = brute_cycle(math.inf, tau, table, eta, beta)
            cyc = check_count_cycle(
                math.inf, tau, CheckCountDetection(table), eta, beta, COSTS
            )
            self.assertAlmostEqual(cyc.operating_length / length, 1.0, delta=1e-10)
            self.assertAlmostEqual(cyc.detected_probability, detected, delta=1e-10)
            self.assertAlmostEqual(cyc.detected_probability, 1.0, delta=1e-10)

    def test_undetected_time_and_cost_are_the_sum_of_their_parts(self) -> None:
        """``E[U] = L - E[min(X, T)]`` with Simpson's rule, and the cost formula."""
        tau, eta, beta, age = 0.35, 1.6, 1.8, 1.7
        det = CheckCountDetection((0.2, 0.5, 0.8, 0.4))
        cyc = check_count_cycle(age, tau, det, eta, beta, COSTS)
        length, detected = brute_cycle(age, tau, det.probabilities, eta, beta)
        under = length - simpson_mean_min(age, eta, beta)
        self.assertAlmostEqual(cyc.undetected, under, delta=1e-8)
        fail = 1.0 - survival(age, eta, beta)
        down = 0.2 * detected + 0.1 * (1.0 - detected)
        cost = 1.0 + 5.0 * fail + 2.0 * under + 3.0 * down
        self.assertAlmostEqual(cyc.expected_cost, cost, delta=1e-8)
        self.assertAlmostEqual(cyc.length, length + down, delta=1e-12)
        self.assertAlmostEqual(
            check_count_cost_rate(age, tau, det, eta, beta, COSTS),
            cost / (length + down),
            delta=1e-8,
        )

    def test_count_dependence_matters(self) -> None:
        """A falling table is not the constant table of its first value."""
        fall = CheckCountDetection.fading(0.8, 0.5, 8)
        const = CheckCountDetection.constant(0.8)
        a = check_count_cycle(2.0, 0.3, fall, 1.5, 2.0, COSTS)
        b = check_count_cycle(2.0, 0.3, const, 1.5, 2.0, COSTS)
        self.assertLess(a.detected_probability, b.detected_probability - 0.01)
        self.assertGreater(a.undetected, b.undetected)

    def test_refusals(self) -> None:
        """Invalid ages, a held probability of zero at an infinite age."""
        det = CheckCountDetection((0.5, 0.0))
        with self.assertRaises(ValueError):
            check_count_cycle(math.inf, 0.3, det, 1.5, 2.0, COSTS)
        with self.assertRaises(ValueError):
            check_count_cycle(0.0, 0.3, det, 1.5, 2.0, COSTS)
        with self.assertRaises(ValueError):
            check_count_cycle(math.nan, 0.3, det, 1.5, 2.0, COSTS)
        with self.assertRaises(ValueError):
            check_count_cycle(1.0, -0.3, det, 1.5, 2.0, COSTS)
        with self.assertRaises(ValueError):
            check_count_cycle(1e6, 0.001, det, 1.5, 2.0, COSTS)
        with self.assertRaises(ValueError):
            optimal_check_count_age(0.3, det, 1.5, 2.0, COSTS)

    def test_tiny_held_probability_at_infinite_age_is_refused(self) -> None:
        """A held probability of 1e-320 gave a NaN rate; now it is refused."""
        for tiny in (1e-320, 1e-300, 1e-13):
            det = CheckCountDetection((0.5, tiny))
            with self.assertRaises(ValueError):
                check_count_cost_rate(math.inf, 0.3, det, 1.5, 2.0, COSTS)
            with self.assertRaises(ValueError):
                check_count_cycle(math.inf, 0.3, det, 1.5, 2.0, COSTS)
        ok = check_count_cost_rate(
            math.inf, 0.3, CheckCountDetection((0.5, 1e-6)), 1.5, 2.0, COSTS
        )
        self.assertTrue(math.isfinite(ok))


class TestOptimalAge(unittest.TestCase):
    """The optimal age against an exhaustive scan."""

    def test_not_above_exhaustive_scan(self) -> None:
        """No scanned age or multiple of the interval beats the reported rate."""
        tau, eta, beta = 0.3, 1.5, 2.2
        for table in ((0.2, 0.5, 0.8, 0.9), (0.9, 0.5, 0.3, 0.2)):
            det = CheckCountDetection(table)
            best = optimal_check_count_age(tau, det, eta, beta, COSTS)
            ages = [0.01 * k for k in range(1, 700)]
            ages += [tau * j for j in range(1, 24)]
            scan = min(
                (check_count_cost_rate(a, tau, det, eta, beta, COSTS), a) for a in ages
            )
            self.assertLessEqual(best.cost_rate, scan[0] + 1e-12)
            self.assertLess(scan[0] - best.cost_rate, 2e-3)
            self.assertAlmostEqual(
                best.cost_rate,
                check_count_cost_rate(best.age, tau, det, eta, beta, COSTS),
                delta=1e-14,
            )
            self.assertTrue(best.finite_minimum)

    def test_cap_is_applied(self) -> None:
        """A maximum age below the minimizer is reported as capped."""
        det = CheckCountDetection((0.2, 0.5, 0.8))
        free = optimal_check_count_age(0.3, det, 1.5, 2.2, COSTS)
        capped = optimal_check_count_age(
            0.3, det, 1.5, 2.2, COSTS, max_age=0.5 * free.age
        )
        self.assertTrue(capped.capped)
        self.assertAlmostEqual(capped.age, 0.5 * free.age, delta=1e-12)
        self.assertGreaterEqual(capped.cost_rate, free.cost_rate - 1e-12)


class TestRenewalSimulation(unittest.TestCase):
    """Check 2: the cost rate against seeded renewal simulations."""

    def test_cost_rate_within_four_standard_errors(self) -> None:
        """A rising, a falling and a non-monotone table (40000 cycles each)."""
        cases = (
            (CheckCountDetection.rising(0.25, 0.6, 6), 1.3, 11),
            (CheckCountDetection.fading(0.8, 0.7, 6), 0.95, 12),
            (CheckCountDetection((0.2, 0.7, 0.3, 0.9)), 1.9, 13),
        )
        for det, age, seed in cases:
            exact = check_count_cost_rate(age, 0.3, det, 1.5, 2.2, COSTS)
            sim = simulate_check_count_replacement(
                age, 0.3, det, 1.5, 2.2, COSTS, n_cycles=40000, seed=seed
            )
            self.assertLess(abs(sim.cost_rate - exact), 4.0 * sim.standard_error)
            self.assertLess(sim.standard_error, 0.02 * exact)

    def test_simulation_is_seeded_and_validated(self) -> None:
        """The same seed gives the same result; bad arguments are refused."""
        det = CheckCountDetection((0.3, 0.6))
        a = simulate_check_count_replacement(
            1.0, 0.3, det, 1.5, 2.0, COSTS, n_cycles=500, seed=5
        )
        b = simulate_check_count_replacement(
            1.0, 0.3, det, 1.5, 2.0, COSTS, n_cycles=500, seed=5
        )
        self.assertEqual(a.cost_rate, b.cost_rate)
        with self.assertRaises(ValueError):
            simulate_check_count_replacement(
                1.0, 0.3, det, 1.5, 2.0, COSTS, n_cycles=1, seed=5
            )
        with self.assertRaises(ValueError):
            simulate_check_count_replacement(
                math.inf, 0.3, det, 1.5, 2.0, COSTS, n_cycles=10, seed=5
            )


class TestHistoryLikelihood(unittest.TestCase):
    """Check 3: the likelihood against a brute-force sum."""

    def setUp(self) -> None:
        """Set up five checks, three table values and mixed histories."""
        self.tau = 1.0
        self.table = (0.3, 0.6, 0.9)
        self.eta, self.beta = 2.2, 1.7
        self.histories = [
            CheckHistory(1, True),
            CheckHistory(2, True),
            CheckHistory(2, True),
            CheckHistory(3, True),
            CheckHistory(4, True),
            CheckHistory(5, True),
            CheckHistory(5, True),
            CheckHistory(3, False),
            CheckHistory(5, False),
            CheckHistory(5, False),
            CheckHistory(1, False),
        ]

    def test_equals_brute_force_sum(self) -> None:
        """Log-likelihood equals the sum of logs of the brute-force probabilities."""
        det = CheckCountDetection(self.table)
        expected = math.fsum(
            math.log(
                brute_history_probability(h, self.tau, self.table, self.eta, self.beta)
            )
            for h in self.histories
        )
        got = check_history_loglikelihood(
            self.histories, self.tau, det, self.eta, self.beta
        )
        self.assertLess(abs(got - expected), 1e-12 * abs(expected))

    def test_one_value_scalar_path_equals_convolution_path(self) -> None:
        """A table of one value and one of three equal values agree."""
        a = check_history_loglikelihood(
            self.histories, self.tau, CheckCountDetection.constant(0.45), 2.2, 1.7
        )
        b = check_history_loglikelihood(
            self.histories,
            self.tau,
            CheckCountDetection((0.45, 0.45, 0.45)),
            2.2,
            1.7,
        )
        self.assertLess(abs(a - b), 1e-13 * abs(a))
        expected = math.fsum(
            math.log(brute_history_probability(h, self.tau, (0.45,), 2.2, 1.7))
            for h in self.histories
        )
        self.assertLess(abs(a - expected), 1e-12 * abs(a))

    def test_probabilities_of_all_outcomes_sum_to_one(self) -> None:
        """For every ``m`` the finds at ``1..m`` and the replacement sum to 1."""
        for table in ((0.3, 0.6, 0.9), (0.9, 0.2), (0.4,)):
            for m in (1, 3, 6):
                total = brute_history_probability(
                    CheckHistory(m, False), 0.7, table, 1.9, 1.4
                )
                for k in range(1, m + 1):
                    total += brute_history_probability(
                        CheckHistory(k, True), 0.7, table, 1.9, 1.4
                    )
                self.assertAlmostEqual(total, 1.0, delta=1e-13)
                # the code's probabilities, one history at a time
                code = 0.0
                for k in range(1, m + 1):
                    code += math.exp(
                        check_history_loglikelihood(
                            [CheckHistory(k, True)],
                            0.7,
                            CheckCountDetection(table),
                            1.9,
                            1.4,
                        )
                    )
                code += math.exp(
                    check_history_loglikelihood(
                        [CheckHistory(m, False)],
                        0.7,
                        CheckCountDetection(table),
                        1.9,
                        1.4,
                    )
                )
                self.assertAlmostEqual(code, 1.0, delta=1e-13)

    def test_simulated_histories_follow_the_probabilities(self) -> None:
        """Seeded frequencies of the outcomes are within four standard errors."""
        n = 20000
        hist = simulate_check_histories(
            n,
            self.tau,
            CheckCountDetection(self.table),
            self.eta,
            self.beta,
            (5,),
            seed=2024,
        )
        for k in range(1, 6):
            p = brute_history_probability(
                CheckHistory(k, True), self.tau, self.table, self.eta, self.beta
            )
            n_k = sum(1 for h in hist if h.found and h.checks == k)
            self.assertLess(abs(n_k - n * p), 4.0 * math.sqrt(n * p * (1.0 - p)))
        p_c = brute_history_probability(
            CheckHistory(5, False), self.tau, self.table, self.eta, self.beta
        )
        n_c = sum(1 for h in hist if not h.found)
        self.assertLess(abs(n_c - n * p_c), 4.0 * math.sqrt(n * p_c * (1.0 - p_c)))

    def test_invalid_histories_are_refused(self) -> None:
        """Counts below 1, non-integers and empty data."""
        with self.assertRaises(ValueError):
            CheckHistory(0, True)
        with self.assertRaises(ValueError):
            CheckHistory(2.5, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            CheckHistory(True, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_history_loglikelihood(
                [], 1.0, CheckCountDetection.constant(0.5), 2.0, 2.0
            )
        with self.assertRaises(ValueError):
            simulate_check_histories(
                0, 1.0, CheckCountDetection.constant(0.5), 2.0, 2.0, (3,), seed=1
            )


class TestIdentifiability(unittest.TestCase):
    """What the histories can and cannot identify."""

    def test_one_check_identifies_only_a_product(self) -> None:
        """With one check per item two parameter sets give the same likelihood."""
        tau = 1.0
        hist = [CheckHistory(1, True)] * 17 + [CheckHistory(1, False)] * 83
        eta1, beta1, p1 = 2.0, 2.0, 0.4
        f1 = 1.0 - survival(tau, eta1, beta1)
        p2 = 0.8
        # F(tau) p1 = F'(tau) p2: solve for the scale of the second set
        target = f1 * p1 / p2
        eta2 = tau / (-math.log(1.0 - target)) ** (1.0 / beta1)
        a = check_history_loglikelihood(
            hist, tau, CheckCountDetection.constant(p1), eta1, beta1
        )
        b = check_history_loglikelihood(
            hist, tau, CheckCountDetection.constant(p2), eta2, beta1
        )
        self.assertLess(abs(a - b), 1e-12 * abs(a))
        with self.assertRaises(ValueError) as ctx:
            fit_check_count_detection(hist, tau)
        self.assertIn("not identified", str(ctx.exception))

    def test_order_conditions_refuse(self) -> None:
        """No find, too few checks for the parameters, too few finds."""
        none_found = [CheckHistory(5, False)] * 30
        with self.assertRaises(ValueError):
            fit_check_count_detection(none_found, 1.0)
        two_checks = [CheckHistory(2, True)] * 10 + [CheckHistory(2, False)] * 10
        with self.assertRaises(ValueError):
            fit_check_count_detection(two_checks, 1.0)  # 3 parameters, M = 2
        few_finds = [CheckHistory(6, True)] * 2 + [CheckHistory(6, False)] * 30
        with self.assertRaises(ValueError):
            fit_check_count_detection(few_finds, 1.0, n_free=2)  # 4 parameters
        many = [CheckHistory(6, True), CheckHistory(5, True)] * 30
        with self.assertRaises(ValueError):
            fit_check_count_detection(many, 1.0, n_free=5)  # 7 parameters, M = 6
        with self.assertRaises(ValueError):
            fit_check_count_detection(many, 1.0, n_free=0)
        long_run = [CheckHistory(k, True) for k in range(1, 40)] * 3
        with self.assertRaises(ValueError) as ctx:
            fit_check_count_detection(long_run, 1.0, n_free=21)
        self.assertIn("n_free must lie in [1, 20]", str(ctx.exception))
        with self.assertRaises(ValueError) as ctx2:
            fit_check_count_detection(few_finds, 1.0)
        self.assertIn("minimum-sample rule", str(ctx2.exception))
        with self.assertRaises(ValueError):
            fit_fading_detection(two_checks, 1.0)  # 4 parameters, M = 2

    def test_perfect_detection_is_reported_at_the_boundary(self) -> None:
        """Histories of a check that always finds give ``p = 1`` and no covariance."""
        hist = simulate_check_histories(
            300, 1.0, CheckCountDetection.constant(1.0), 4.0, 2.5, (8, 10, 12), seed=3
        )
        fit = fit_check_count_detection(hist, 1.0)
        self.assertTrue(fit.at_boundary)
        self.assertIsNone(fit.covariance)
        self.assertGreater(fit.estimates[2], 0.9999)


class TestBoundaryAndScale(unittest.TestCase):
    """Search-box edges, the fading boundary and the gradient tolerance."""

    def test_runaway_shape_is_reported_at_the_boundary(self) -> None:
        """All finds at check 4: the supremum is at beta -> infinity."""
        hist = [CheckHistory(4, True)] * 30 + [CheckHistory(10, False)] * 70
        fit = fit_check_count_detection(hist, 1.0)
        self.assertTrue(fit.at_boundary)
        self.assertIsNone(fit.covariance)
        self.assertGreater(fit.beta, 33.0)
        # supremum 30 log p + 490 log (1 - p) at p = 30 / 520, analytic
        p = 30.0 / 520.0
        sup = 30.0 * math.log(p) + 490.0 * math.log(1.0 - p)
        self.assertLessEqual(fit.loglik, sup + 1e-9)
        self.assertGreater(fit.loglik, sup - 0.01)

    def test_peaked_lifetime_is_reported_at_the_boundary(self) -> None:
        """A lifetime with shape 60 (nearly a point mass) is at the boundary."""
        for seed in (1, 2):
            hist = simulate_check_histories(
                400,
                1.0,
                CheckCountDetection.constant(0.5),
                4.6,
                60.0,
                (10,),
                seed=seed,
            )
            fit = fit_check_count_detection(hist, 1.0)
            self.assertTrue(fit.at_boundary)
            self.assertIsNone(fit.covariance)
            self.assertGreater(fit.beta, 33.0)

    def test_fading_fit_reports_rho_at_the_boundary(self) -> None:
        """Under a constant probability ``rho`` runs to its upper edge."""
        hist = simulate_check_histories(
            300,
            1.0,
            CheckCountDetection.constant(0.3),
            3.5,
            2.5,
            (9, 10, 11),
            seed=5001,
        )
        fit = fit_fading_detection(hist, 1.0)
        self.assertTrue(fit.at_boundary)
        self.assertIsNone(fit.covariance)
        self.assertGreater(fit.estimates[3], 0.99)

    def test_gradient_tolerance_scales_with_the_log_likelihood(self) -> None:
        """A million items at the expected counts converge to the truth."""
        n, tau, m = 10**6, 0.5, 24
        hist: list[CheckHistory] = []
        for k in range(1, m + 1):
            p_k = brute_history_probability(
                CheckHistory(k, True), tau, (0.3,), 4.0, 2.5
            )
            hist += [CheckHistory(k, True)] * round(n * p_k)
        hist += [CheckHistory(m, False)] * (n - len(hist))
        fit = fit_check_count_detection(hist, tau)
        self.assertTrue(fit.converged)
        self.assertFalse(fit.at_boundary)
        for value, truth in zip(fit.estimates, (4.0, 2.5, 0.3), strict=True):
            self.assertAlmostEqual(value / truth, 1.0, delta=2e-4)


class TestFit(unittest.TestCase):
    """Check 4: the maximum, its covariance and seeded records."""

    TAU = 0.5
    TRUTH = (4.0, 2.5, 0.3)

    def records(self, n_records: int) -> list[object]:
        """Return the fits of seeded records of the constant-probability model.

        Args:
            n_records: Number of records.

        Returns:
            The fits.

        References:
            [EQ-MEAS-TRC-113].

        """
        det = CheckCountDetection.constant(self.TRUTH[2])
        out = []
        for s in range(n_records):
            hist = simulate_check_histories(
                600,
                self.TAU,
                det,
                self.TRUTH[0],
                self.TRUTH[1],
                (16, 20, 24),
                seed=1000 + s,
            )
            out.append(fit_check_count_detection(hist, self.TAU))
        return out

    def test_estimates_within_four_standard_errors_and_sd_matches(self) -> None:
        """Most records are within 4 SE; the SD equals the RMS reported SE."""
        n_rec = 40
        fits = self.records(n_rec)
        for k in range(3):
            inside = 0
            est = []
            ses = []
            for f in fits:
                se = f.standard_errors[k]  # type: ignore[attr-defined]
                value = f.estimates[k]  # type: ignore[attr-defined]
                self.assertIsNotNone(se)
                est.append(value)
                ses.append(se)
                if abs(value - self.TRUTH[k]) <= 4.0 * se:
                    inside += 1
            self.assertGreaterEqual(inside, 0.9 * n_rec)
            ratio = statistics.stdev(est) / math.sqrt(
                statistics.fmean(s * s for s in ses)
            )
            # two-sided: the ratio of an SD of R estimates to the true SE has
            # relative standard error about 1 / sqrt(2 R); allow three of them
            half = 3.0 / math.sqrt(2.0 * n_rec)
            self.assertGreater(ratio, 1.0 - half)
            self.assertLess(ratio, 1.0 + half)
            # the bias is small against the sampling spread of the mean
            self.assertLess(
                abs(statistics.fmean(est) - self.TRUTH[k]),
                4.0 * statistics.stdev(est) / math.sqrt(n_rec),
            )

    def test_maximum_covariance_and_grid(self) -> None:
        """No neighbouring point beats the fit; Hessian of another step agrees."""
        det = CheckCountDetection.constant(self.TRUTH[2])
        hist = simulate_check_histories(
            600, self.TAU, det, 4.0, 2.5, (16, 20, 24), seed=1001
        )
        fit = fit_check_count_detection(hist, self.TAU)
        self.assertTrue(fit.converged)
        self.assertLess(fit.gradient_norm, 1e-3)
        self.assertEqual(fit.parameter_names, ("eta", "beta", "p1"))
        eta, beta, p = fit.estimates

        def ell(e: float, b: float, q: float) -> float:
            return check_history_loglikelihood(
                hist, self.TAU, CheckCountDetection.constant(q), e, b
            )

        self.assertAlmostEqual(fit.loglik, ell(eta, beta, p), delta=1e-9)
        for de in (-0.2, -0.05, 0.0, 0.05, 0.2):
            for db in (-0.1, 0.0, 0.1):
                for dp in (-0.1, -0.02, 0.0, 0.02, 0.1):
                    q = min(max(p + dp, 1e-3), 1.0 - 1e-3)
                    self.assertLessEqual(
                        ell(eta * math.exp(de), beta * math.exp(db), q),
                        fit.loglik + 1e-9,
                    )
        # Hessian in (log eta, log beta, logit p) by central differences of
        # step 1e-3 (the code uses 1e-4); the covariance is minus its inverse
        point = [math.log(eta), math.log(beta), math.log(p / (1.0 - p))]

        def g(v: list[float]) -> float:
            return ell(math.exp(v[0]), math.exp(v[1]), 1.0 / (1.0 + math.exp(-v[2])))

        h = 1e-3
        hess = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                vals = 0.0
                for si in (1.0, -1.0):
                    for sj in (1.0, -1.0):
                        z = list(point)
                        z[i] += si * h
                        z[j] += sj * h
                        vals += si * sj * g(z)
                hess[i][j] = vals / (4.0 * h * h)
        cov = fit.covariance
        self.assertIsNotNone(cov)
        # cov * (-hess) should be the identity
        for i in range(3):
            for j in range(3):
                prod = sum(cov[i][k] * -hess[k][j] for k in range(3))  # type: ignore[index]
                self.assertAlmostEqual(prod, 1.0 if i == j else 0.0, delta=2e-3)
        # delta-method standard errors from that covariance
        p_hat = p
        se_p = p_hat * (1.0 - p_hat) * math.sqrt(cov[2][2])  # type: ignore[index]
        self.assertAlmostEqual(fit.standard_errors[2], se_p, delta=1e-12)

    def test_free_table_nests_the_constant_model(self) -> None:
        """Two free probabilities fit at least as well as one (nesting)."""
        det = CheckCountDetection((0.2, 0.5))
        hist = simulate_check_histories(1500, 0.5, det, 4.0, 2.5, (16, 20, 24), seed=0)
        one = fit_check_count_detection(hist, 0.5)
        two = fit_check_count_detection(hist, 0.5, n_free=2)
        self.assertGreaterEqual(two.loglik, one.loglik - 1e-9)
        self.assertEqual(two.parameter_names, ("eta", "beta", "p1", "p2"))
        self.assertEqual(len(two.detection.probabilities), 2)

    def test_fading_fit_recovers_a_clear_decline(self) -> None:
        """A large seeded record with ``p_n = 0.6 * 0.8^(n-1)``: within 4 SE."""
        det = CheckCountDetection.fading(0.6, 0.8, 24)
        hist = simulate_check_histories(4000, 0.5, det, 4.0, 2.5, (16, 20, 24), seed=21)
        fit = fit_fading_detection(hist, 0.5)
        self.assertEqual(fit.parameter_names, ("eta", "beta", "p1", "rho"))
        self.assertFalse(fit.at_boundary)
        for value, se, truth in zip(
            fit.estimates, fit.standard_errors, (4.0, 2.5, 0.6, 0.8), strict=True
        ):
            self.assertIsNotNone(se)
            self.assertLessEqual(abs(value - truth), 4.0 * se)  # type: ignore[operator]


class TestTrendTest(unittest.TestCase):
    """Check 5: the likelihood-ratio test of a constant against a fading p."""

    def test_p_value_formula(self) -> None:
        """The p-value is half the chi-square(1) survival, from the normal law."""
        det = CheckCountDetection.fading(0.6, 0.8, 24)
        hist = simulate_check_histories(400, 1.0, det, 3.5, 2.5, (9, 10, 11), seed=4)
        res = detection_trend_test(hist, 1.0)
        self.assertGreater(res.statistic, 1.0)
        expected = 1.0 - NormalDist().cdf(math.sqrt(res.statistic))
        self.assertAlmostEqual(res.p_value, expected, delta=1e-12)
        self.assertAlmostEqual(
            res.statistic, 2.0 * (res.fading.loglik - res.constant.loglik), delta=1e-9
        )

    def test_level_under_constant_probability_and_power(self) -> None:
        """Seeded level over 50 records and power over 10 records."""
        tau, eta, beta = 1.0, 3.5, 2.5
        const = CheckCountDetection.constant(0.3)
        n_rec = 50
        rejected = 0
        stats = []
        for s in range(n_rec):
            hist = simulate_check_histories(
                300, tau, const, eta, beta, (9, 10, 11), seed=5000 + s
            )
            res = detection_trend_test(hist, tau)
            stats.append(res.statistic)
            self.assertGreaterEqual(res.statistic, 0.0)
            if res.p_value < 0.05:
                rejected += 1
        level = rejected / n_rec
        mcse = math.sqrt(0.05 * 0.95 / n_rec)
        self.assertLess(abs(level - 0.05), 3.0 * mcse)
        # the mixture law (chi2_0 + chi2_1) / 2 has mean 1/2 and variance 5/4
        mean_stat = statistics.fmean(stats)
        self.assertLess(abs(mean_stat - 0.5), 4.0 * math.sqrt(1.25 / n_rec))
        # not degenerate: the mixture puts mass 1/2 at zero, so a fair share
        # of the statistics is positive and a fair share is zero (binomial
        # window of four standard errors around 1/2)
        positive = sum(1 for v in stats if v > 0.0)
        self.assertLess(abs(positive / n_rec - 0.5), 4.0 * 0.5 / math.sqrt(n_rec))
        self.assertGreater(max(stats), 2.0)
        fading = CheckCountDetection.fading(0.3, 0.8, 11)
        power = 0
        n_pow = 10
        for s in range(n_pow):
            hist = simulate_check_histories(
                300, tau, fading, eta, beta, (9, 10, 11), seed=7000 + s
            )
            try:
                p_value = detection_trend_test(hist, tau).p_value
            except ValueError as exc:
                # the constant fit of some seeds lies on a flat ridge (shape
                # about 21) and is refused as not identified depending on the
                # platform (seeds 7000 and 7009 on Linux with Python 3.11,
                # none on Windows); a refused record counts as not rejected,
                # so the power bound below holds on every platform
                self.assertIn("not identified", str(exc))
                continue
            if p_value < 0.05:
                power += 1
        self.assertGreaterEqual(power, 7)


if __name__ == "__main__":
    unittest.main()
