"""Tests for the one-sided normal and the Bernoulli universal-inference processes.

No fixture of the roadmap covers these constructions (the running likelihood
ratio of universal inference is classical and was not read, the one-sided
denominators and the Bernoulli forms are derived here), so every expected
number comes from a route recomputed in this file:

- the one-sided normal denominator against a numerical maximisation of the
  null likelihood (golden section over the mean, closed-form profile in the
  standard deviation) and against a random search that must never exceed it;
- equality with the two-sided process of ``universal_t_log_e_process`` where
  they coincide, the pathwise inequality ``E_one <= E_two`` and the mirror
  symmetry of the two directions;
- the e-process property: the pathwise bound by the likelihood-ratio
  martingale at null parameters, and seeded time-uniform type I error within
  Monte Carlo standard errors for several null laws;
- for the Bernoulli process the numerator against the Beta function, the
  denominator against a fine grid over the null, exact enumeration of all
  ``2^12`` paths (expectation of the e-value and time-uniform crossing
  probability for rates in the null), and the recursion over successes
  against the same enumeration;
- seeded simulation against the exact crossing probability within four
  standard errors, and the power against a shifted law.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement.design import (
    bernoulli_e_process,
    bernoulli_exact_crossing,
    bernoulli_log_e_process,
    bernoulli_log_numerator,
    one_sided_t_e_process,
    one_sided_t_log_e_process,
    predictable_normal_estimates,
    simulate_bernoulli_study,
    simulate_one_sided_t_study,
    universal_t_log_e_process,
    universal_t_log_numerator,
)

REL = 1e-12
HORIZON = 12
LOG_2PI = math.log(2.0 * math.pi)


def close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether ``a`` and ``b`` agree to a relative tolerance."""
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def golden_max(f, lo: float, hi: float) -> float:
    """Return the maximum of a unimodal function on ``[lo, hi]``."""
    g = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - g * (hi - lo)
    d = lo + g * (hi - lo)
    fc, fd = f(c), f(d)
    for _ in range(200):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = f(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = f(d)
    return max(fc, fd)


def normal_loglik(x: list[float], mu: float, var: float) -> float:
    """Return the log likelihood of normal readings."""
    return -0.5 * len(x) * (LOG_2PI + math.log(var)) - sum((v - mu) ** 2 for v in x) / (
        2.0 * var
    )


def profile(x: list[float], mu: float) -> float:
    """Return the log likelihood at ``mu`` maximised over the variance."""
    var = sum((v - mu) ** 2 for v in x) / len(x)
    return normal_loglik(x, mu, var)


class OneSidedNormalProcess(unittest.TestCase):
    """The one-sided e-process of a normal mean with unknown variance."""

    def setUp(self) -> None:
        """Draw the readings."""
        rng = random.Random(11)
        self.data = [rng.gauss(0.4, 1.3) for _ in range(15)]

    def test_denominator_against_numerical_null_maximum(self) -> None:
        """The log e-value equals the numerator minus the numerical null max."""
        numer = universal_t_log_numerator(self.data)
        for side in ("greater", "less"):
            for mu0 in (-1.0, 0.0, 0.4, 0.9, 2.0):
                logs = one_sided_t_log_e_process(self.data, mu0, alternative=side)
                for n in (1, 2, 5, 15):
                    x = self.data[:n]
                    if len(set(x)) == 1:
                        continue
                    if side == "greater":
                        fine = golden_max(lambda m, x=x: profile(x, m), mu0 - 30, mu0)
                    else:
                        fine = golden_max(lambda m, x=x: profile(x, m), mu0, mu0 + 30)
                    self.assertAlmostEqual(logs[n - 1], numer[n - 1] - fine, 7)

    def test_random_search_never_exceeds_the_closed_form_maximum(self) -> None:
        """No null parameter has a larger likelihood than the closed form."""
        rng = random.Random(5)
        x = self.data[:9]
        for mu0 in (0.0, 0.7):
            logs = one_sided_t_log_e_process(x, mu0, alternative="greater")
            numer = universal_t_log_numerator(x)
            claimed = numer[-1] - logs[-1]
            best = -math.inf
            for _ in range(4000):
                mu = mu0 - abs(rng.gauss(0.0, 1.5))
                var = math.exp(rng.gauss(0.2, 1.0))
                best = max(best, normal_loglik(x, mu, var))
            self.assertLessEqual(best, claimed + 1e-12)
            self.assertLess(claimed - best, 0.3)

    def test_two_sided_is_the_existing_process(self) -> None:
        """Alternative 'two-sided' is the earlier two-sided process."""
        a = one_sided_t_log_e_process(self.data, 0.3, alternative="two-sided")
        b = universal_t_log_e_process(self.data, 0.3)
        self.assertEqual(a, b)

    def test_equal_to_two_sided_when_the_mean_is_on_the_alternative_side(
        self,
    ) -> None:
        """The two processes coincide while the running mean exceeds mu0."""
        x = [abs(v) + 0.2 for v in self.data]
        mu0 = 0.1
        one = one_sided_t_log_e_process(x, mu0, alternative="greater")
        two = universal_t_log_e_process(x, mu0)
        for a, b in zip(one, two, strict=True):
            self.assertTrue(close(a, b))
        neg = [-v for v in x]
        one = one_sided_t_log_e_process(neg, -mu0, alternative="less")
        two = universal_t_log_e_process(neg, -mu0, prior_mean=0.0)
        for a, b in zip(one, two, strict=True):
            self.assertTrue(close(a, b))

    def test_never_exceeds_the_two_sided_value(self) -> None:
        """E_one <= E_two pathwise, with strict inequality somewhere."""
        rng = random.Random(3)
        strict = 0
        for _ in range(200):
            x = [rng.gauss(rng.uniform(-1, 1), 1.0) for _ in range(10)]
            for side in ("greater", "less"):
                one = one_sided_t_log_e_process(x, 0.0, alternative=side)
                two = universal_t_log_e_process(x, 0.0)
                for a, b in zip(one, two, strict=True):
                    self.assertLessEqual(a, b + 1e-12)
                    strict += a < b - 1e-9
        self.assertGreater(strict, 100)

    def test_mirror_symmetry(self) -> None:
        """'less' on x equals 'greater' on -x with the null and prior mirrored."""
        for restrict in (False, True):
            a = one_sided_t_log_e_process(
                self.data,
                0.25,
                alternative="less",
                prior_mean=0.4,
                restrict_estimate=restrict,
            )
            b = one_sided_t_log_e_process(
                [-v for v in self.data],
                -0.25,
                alternative="greater",
                prior_mean=-0.4,
                restrict_estimate=restrict,
            )
            for u, v in zip(a, b, strict=True):
                self.assertTrue(close(u, v))

    def test_dominated_by_the_likelihood_ratio_martingale(self) -> None:
        """Log E_n <= log M_n at null parameters (pathwise bound, 1e-9)."""
        rng = random.Random(9)
        for restrict in (False, True):
            for mu, sigma in itertools.product((-2.0, -0.5, 0.0), (0.5, 3.0)):
                for _ in range(25):
                    x = [rng.gauss(mu, sigma) for _ in range(10)]
                    logs = one_sided_t_log_e_process(
                        x, 0.0, alternative="greater", restrict_estimate=restrict
                    )
                    est = predictable_normal_estimates(x)
                    acc = 0.0
                    for n, (v, (m, s2)) in enumerate(zip(x, est, strict=True), start=1):
                        if restrict:
                            m = max(m, 0.0)
                        acc += (
                            -0.5 * (LOG_2PI + math.log(s2))
                            - (v - m) ** 2 / (2 * s2)
                            + 0.5 * (LOG_2PI + 2 * math.log(sigma))
                            + (v - mu) ** 2 / (2 * sigma**2)
                        )
                        self.assertLessEqual(logs[n - 1], acc + 1e-9)

    def test_process_object(self) -> None:
        """The stopping index and the anytime p-value follow the log values."""
        x = [1.5, 2.1, 1.8, 2.4, 2.0, 1.9, 2.3, 2.2]
        proc = one_sided_t_e_process(x, null_mean=0.0, alternative="greater")
        logs = one_sided_t_log_e_process(x, 0.0, alternative="greater")
        self.assertEqual(proc.log_e_values, logs)
        first = next(k for k, v in enumerate(logs, 1) if v >= math.log(20.0))
        self.assertEqual(proc.stop_index, first)
        self.assertTrue(proc.rejects)
        self.assertTrue(close(proc.anytime_p_value, math.exp(-max(logs))))
        flat = one_sided_t_e_process([0.1, 0.2], null_mean=5.0)
        self.assertFalse(flat.rejects)
        self.assertEqual(flat.anytime_p_value, 1.0)

    def test_constant_readings_at_the_boundary_give_zero(self) -> None:
        """When every reading equals mu0 the null maximum is infinite."""
        logs = one_sided_t_log_e_process([1.0, 1.0, 1.0], 1.0)
        self.assertEqual(logs, (-math.inf,) * 3)

    def test_validation(self) -> None:
        """Bad arguments raise ValueError."""
        with self.assertRaises(ValueError):
            one_sided_t_log_e_process([1.0], 0.0, alternative="up")
        with self.assertRaises(ValueError):
            one_sided_t_log_e_process([], 0.0)
        with self.assertRaises(ValueError):
            one_sided_t_e_process([1.0], null_mean=0.0, alpha=1.0)
        with self.assertRaises(ValueError):
            simulate_one_sided_t_study(0, 0, 1, 1)


class OneSidedNormalSimulation(unittest.TestCase):
    """Seeded type I error and power of the one-sided normal process."""

    def test_time_uniform_type_i_error_over_the_null(self) -> None:
        """The crossing rate is at most alpha plus four MCSE on null laws."""
        for restrict in (False, True):
            for mu, sigma in ((0.0, 1.0), (-0.3, 1.0), (-1.0, 2.0), (0.0, 4.0)):
                study = simulate_one_sided_t_study(
                    mu,
                    0.0,
                    sigma,
                    50,
                    alpha=0.05,
                    replications=700,
                    seed=21,
                    restrict_estimate=restrict,
                )
                self.assertLessEqual(
                    study.rejection_rate, 0.05 + 4 * study.rejection_mcse + 1e-12
                )
                self.assertLessEqual(
                    study.rejection_rate, study.two_sided_rejection_rate
                )

    def test_two_sided_process_is_invalid_for_the_composite_null(self) -> None:
        """Below the boundary the two-sided process rejects, the one-sided not."""
        study = simulate_one_sided_t_study(
            -1.0, 0.0, 1.0, 40, alpha=0.05, replications=300, seed=2
        )
        self.assertGreater(study.two_sided_rejection_rate, 0.5)
        self.assertEqual(study.rejection_rate, 0.0)

    def test_power_against_a_shifted_law(self) -> None:
        """Power at mean 0.6 is reported and never above the two-sided rate."""
        plain = simulate_one_sided_t_study(0.6, 0.0, 1.0, 60, replications=600, seed=4)
        restricted = simulate_one_sided_t_study(
            0.6, 0.0, 1.0, 60, replications=600, seed=4, restrict_estimate=True
        )
        self.assertGreater(plain.rejection_rate, 0.3)
        self.assertLessEqual(plain.rejection_rate, plain.two_sided_rejection_rate)
        self.assertEqual(
            plain.two_sided_rejection_rate, restricted.two_sided_rejection_rate
        )
        self.assertGreater(restricted.rejection_rate, 0.3)
        self.assertTrue(math.isnan(plain.exact_rejection))
        self.assertGreater(plain.mean_stop, 5.0)

    def test_study_replays_from_the_pieces(self) -> None:
        """The study equals a replay of the stream with the process function."""
        study = simulate_one_sided_t_study(
            0.5, 0.0, 1.0, 20, alternative="greater", replications=40, seed=8
        )
        rng = random.Random(8)
        hits = 0
        for _ in range(40):
            x = [rng.gauss(0.5, 1.0) for _ in range(20)]
            proc = one_sided_t_e_process(x, null_mean=0.0)
            hits += proc.rejects
        self.assertEqual(study.rejection_rate, hits / 40)


def bernoulli_paths(n: int) -> list[tuple[int, ...]]:
    """Return all zero-one paths of length ``n``."""
    return list(itertools.product((0, 1), repeat=n))


def path_probability(path: tuple[int, ...], p: float) -> float:
    """Return the probability of a path under rate ``p``."""
    s = sum(path)
    return p**s * (1.0 - p) ** (len(path) - s)


def lbeta(x: float, y: float) -> float:
    """Return ``log B(x, y)``."""
    return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)


class BernoulliProcess(unittest.TestCase):
    """The Bernoulli universal-inference e-process."""

    def test_numerator_against_the_beta_function(self) -> None:
        """A_n = log B(a + S, b + n - S) - log B(a, b) at 1e-12."""
        rng = random.Random(1)
        for a, b in ((1.0, 1.0), (0.5, 2.0), (3.0, 1.5)):
            x = [1 if rng.random() < 0.6 else 0 for _ in range(30)]
            numer = bernoulli_log_numerator(x, prior_a=a, prior_b=b)
            s = 0
            for n, v in enumerate(x, start=1):
                s += v
                want = lbeta(a + s, b + n - s) - lbeta(a, b)
                self.assertTrue(close(numer[n - 1], want))

    def test_denominator_against_a_grid_over_the_null(self) -> None:
        """The restricted maximiser beats a fine grid and is within 1e-6."""
        x = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
        numer = bernoulli_log_numerator(x)
        grid = [k / 20000 for k in range(1, 20000)]
        for side, p0 in (
            ("greater", 0.4),
            ("greater", 0.8),
            ("less", 0.4),
            ("less", 0.8),
            ("two-sided", 0.4),
        ):
            logs = bernoulli_log_e_process(x, p0, alternative=side)
            for n in (3, 7, 10):
                s = sum(x[:n])
                if side == "greater":
                    pool = [q for q in grid if q <= p0]
                elif side == "less":
                    pool = [q for q in grid if q >= p0]
                else:
                    pool = [p0]
                best = max(s * math.log(q) + (n - s) * math.log(1 - q) for q in pool)
                claimed = numer[n - 1] - logs[n - 1]
                self.assertGreaterEqual(claimed + 1e-12, best)
                self.assertLess(claimed - best, 1e-6)

    def test_two_sided_value_by_hand(self) -> None:
        """Three readings 1, 1, 0 at p0 = 0.5 and a Beta(1, 1) plug-in."""
        logs = bernoulli_log_e_process([1, 1, 0], 0.5)
        want = [
            math.log(0.5 / 0.5),
            math.log((0.5 * 2 / 3) / 0.25),
            math.log((0.5 * 2 / 3 * (1 - 3 / 4)) / 0.125),
        ]
        for a, b in zip(logs, want, strict=True):
            self.assertTrue(close(a, b))

    def test_equal_to_two_sided_when_the_rate_is_on_the_alternative_side(
        self,
    ) -> None:
        """The processes coincide while the running rate is at least p0."""
        x = [1, 1, 1, 0, 1, 1, 1, 1, 0, 1]
        two = bernoulli_log_e_process(x, 0.5)
        one = bernoulli_log_e_process(x, 0.5, alternative="greater")
        for a, b in zip(one, two, strict=True):
            self.assertTrue(close(a, b))
        flipped = [1 - v for v in x]
        less = bernoulli_log_e_process(flipped, 0.5, alternative="less")
        for a, b in zip(less, two, strict=True):
            self.assertTrue(close(a, b))

    def test_mirror_symmetry(self) -> None:
        """Swapping successes and failures mirrors the direction."""
        rng = random.Random(6)
        x = [1 if rng.random() < 0.3 else 0 for _ in range(25)]
        for restrict in (False, True):
            a = bernoulli_log_e_process(
                x,
                0.35,
                alternative="less",
                prior_a=0.7,
                prior_b=2.1,
                restrict_estimate=restrict,
            )
            b = bernoulli_log_e_process(
                [1 - v for v in x],
                0.65,
                alternative="greater",
                prior_a=2.1,
                prior_b=0.7,
                restrict_estimate=restrict,
            )
            for u, v in zip(a, b, strict=True):
                self.assertTrue(close(u, v))

    def test_never_exceeds_the_two_sided_value(self) -> None:
        """E_one <= E_two pathwise."""
        for path in bernoulli_paths(8):
            two = bernoulli_log_e_process(path, 0.4)
            for side in ("greater", "less"):
                one = bernoulli_log_e_process(path, 0.4, alternative=side)
                for a, b in zip(one, two, strict=True):
                    self.assertLessEqual(a, b + 1e-12)

    def test_process_object(self) -> None:
        """Stopping index and anytime p-value of a long run of successes."""
        x = [1] * 12
        proc = bernoulli_e_process(x, null_rate=0.5, alternative="greater")
        logs = bernoulli_log_e_process(x, 0.5, alternative="greater")
        first = next(k for k, v in enumerate(logs, 1) if v >= math.log(20.0))
        self.assertEqual(proc.stop_index, first)
        self.assertTrue(close(proc.anytime_p_value, math.exp(-max(logs))))
        self.assertFalse(bernoulli_e_process([0, 1], null_rate=0.5).rejects)

    def test_validation(self) -> None:
        """Bad arguments raise ValueError."""
        for bad in ([], [0, 2], [0.5]):
            with self.assertRaises(ValueError):
                bernoulli_log_e_process(bad, 0.5)
        for p0 in (0.0, 1.0, 1.5):
            with self.assertRaises(ValueError):
                bernoulli_log_e_process([1], p0)
        with self.assertRaises(ValueError):
            bernoulli_log_e_process([1], 0.5, alternative="up")
        with self.assertRaises(ValueError):
            bernoulli_log_e_process([1], 0.5, prior_a=0.0)
        with self.assertRaises(ValueError):
            bernoulli_log_numerator([1], restrict_estimate=True)
        with self.assertRaises(ValueError):
            bernoulli_exact_crossing(0.5, 0.5, 0)
        with self.assertRaises(ValueError):
            simulate_bernoulli_study(0.5, 0.5, 1)


class BernoulliEnumeration(unittest.TestCase):
    """Exact enumeration of all paths of length 12."""

    @classmethod
    def setUpClass(cls) -> None:
        """Enumerate the paths."""
        cls.paths = bernoulli_paths(HORIZON)

    def logs(self, side: str, p0: float, restrict: bool) -> list[tuple[float, ...]]:
        """Return the log e-values of every path."""
        return [
            bernoulli_log_e_process(
                path, p0, alternative=side, restrict_estimate=restrict
            )
            for path in self.paths
        ]

    def test_e_process_property_by_enumeration(self) -> None:
        """E[E_n] <= 1 and the crossing probability is at most alpha (null)."""
        cases = (
            ("two-sided", 0.5, (0.5,)),
            ("two-sided", 0.3, (0.3,)),
            ("greater", 0.4, (0.05, 0.2, 0.3, 0.4)),
            ("less", 0.6, (0.6, 0.7, 0.9)),
        )
        worst_cross = 0.0
        for restrict in (False, True):
            for side, p0, rates in cases:
                table = self.logs(side, p0, restrict)
                for p in rates:
                    probs = [path_probability(path, p) for path in self.paths]
                    for k in range(HORIZON):
                        mean = math.fsum(
                            w * math.exp(lg[k])
                            for w, lg in zip(probs, table, strict=True)
                        )
                        self.assertLessEqual(mean, 1.0 + 1e-12)
                        if side == "two-sided" and not restrict:
                            self.assertAlmostEqual(mean, 1.0, 12)
                    for alpha in (0.05, 0.2, 0.5):
                        thr = math.log(1.0 / alpha)
                        cross = math.fsum(
                            w
                            for w, lg in zip(probs, table, strict=True)
                            if max(lg) >= thr
                        )
                        self.assertLessEqual(cross, alpha + 1e-12)
                        if alpha == 0.2:
                            worst_cross = max(worst_cross, cross)
        self.assertGreater(worst_cross, 0.02)

    def test_the_two_sided_value_is_not_valid_in_the_composite_null(self) -> None:
        """For p below p0 the two-sided expectation exceeds one."""
        table = self.logs("two-sided", 0.4, False)
        probs = [path_probability(path, 0.1) for path in self.paths]
        mean = math.fsum(
            w * math.exp(lg[-1]) for w, lg in zip(probs, table, strict=True)
        )
        self.assertGreater(mean, 1.5)

    def test_recursion_against_enumeration(self) -> None:
        """The exact crossing probabilities equal the sum over all paths."""
        for side, p0 in (("two-sided", 0.5), ("greater", 0.4), ("less", 0.6)):
            table = self.logs(side, p0, False)
            for p in (0.2, 0.4, 0.5, 0.6, 0.85):
                for alpha in (0.05, 0.2):
                    exact = bernoulli_exact_crossing(
                        p, p0, HORIZON, alternative=side, alpha=alpha
                    )
                    thr = math.log(1.0 / alpha)
                    probs = [path_probability(path, p) for path in self.paths]
                    by_time = []
                    for k in range(HORIZON):
                        by_time.append(
                            math.fsum(
                                w
                                for w, lg in zip(probs, table, strict=True)
                                if max(lg[: k + 1]) >= thr
                            )
                        )
                    for a, b in zip(exact.crossing_by_time, by_time, strict=True):
                        self.assertTrue(close(a, b))
                    self.assertTrue(close(exact.crossing_probability, by_time[-1]))
                    mean = math.fsum(
                        w * math.exp(lg[-1]) for w, lg in zip(probs, table, strict=True)
                    )
                    self.assertTrue(close(exact.expected_e_value, mean))
                    stops = [
                        next(k for k, v in enumerate(lg, 1) if v >= thr)
                        for lg in table
                        if max(lg) >= thr
                    ]
                    if stops:
                        weight = [
                            w
                            for w, lg in zip(probs, table, strict=True)
                            if max(lg) >= thr
                        ]
                        mean_stop = math.fsum(
                            w * s for w, s in zip(weight, stops, strict=True)
                        ) / math.fsum(weight)
                        self.assertTrue(close(exact.mean_stop, mean_stop))


class BernoulliSimulation(unittest.TestCase):
    """Seeded rejection rates of the Bernoulli process."""

    def test_simulation_against_the_exact_probability(self) -> None:
        """Rates are within four MCSE of the exact crossing probability."""
        for rate, side in (
            (0.5, "greater"),
            (0.4, "greater"),
            (0.7, "greater"),
            (0.3, "less"),
            (0.5, "two-sided"),
            (0.75, "two-sided"),
        ):
            study = simulate_bernoulli_study(
                rate, 0.5, 40, alternative=side, alpha=0.1, replications=1500, seed=17
            )
            exact = bernoulli_exact_crossing(rate, 0.5, 40, alternative=side, alpha=0.1)
            self.assertEqual(study.exact_rejection, exact.crossing_probability)
            gap = abs(study.rejection_rate - exact.crossing_probability)
            self.assertLessEqual(gap, 4 * study.rejection_mcse + 1e-9)

    def test_type_i_error_over_the_null(self) -> None:
        """Simulated time-uniform type I error is at most alpha plus 4 MCSE."""
        for restrict in (False, True):
            for rate in (0.5, 0.35, 0.2):
                study = simulate_bernoulli_study(
                    rate,
                    0.5,
                    60,
                    alpha=0.05,
                    replications=800,
                    seed=23,
                    restrict_estimate=restrict,
                )
                self.assertLessEqual(
                    study.rejection_rate, 0.05 + 4 * study.rejection_mcse + 1e-12
                )

    def test_power_against_a_shifted_rate(self) -> None:
        """Exact power at rate 0.75 and the comparison with the two-sided one."""
        one = bernoulli_exact_crossing(0.75, 0.5, 60, alternative="greater")
        two = bernoulli_exact_crossing(0.75, 0.5, 60)
        self.assertGreater(one.crossing_probability, 0.7)
        self.assertLessEqual(one.crossing_probability, two.crossing_probability + 1e-12)
        sim = simulate_bernoulli_study(
            0.75, 0.5, 60, replications=800, seed=5, restrict_estimate=True
        )
        self.assertGreater(sim.rejection_rate, 0.6)
        self.assertTrue(math.isnan(sim.exact_rejection))
        plain = simulate_bernoulli_study(0.75, 0.5, 60, replications=800, seed=5)
        self.assertEqual(plain.two_sided_rejection_rate, sim.two_sided_rejection_rate)
        self.assertLessEqual(plain.rejection_rate, plain.two_sided_rejection_rate)

    def test_study_replays_from_the_pieces(self) -> None:
        """The study equals a replay of the stream with the process function."""
        study = simulate_bernoulli_study(
            0.6, 0.5, 15, alternative="greater", replications=50, seed=3
        )
        rng = random.Random(3)
        hits = 0
        for _ in range(50):
            x = [1 if rng.random() < 0.6 else 0 for _ in range(15)]
            hits += bernoulli_e_process(x, null_rate=0.5, alternative="greater").rejects
        self.assertEqual(study.rejection_rate, hits / 50)


if __name__ == "__main__":
    unittest.main()
