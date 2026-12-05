"""Tests for the Poisson and exponential universal-inference processes.

No fixture of the roadmap covers these processes (the running likelihood
ratio of universal inference is classical and was not read, the Poisson and
exponential forms, the denominators and the recursions are derived here), so
every expected number comes from a route recomputed in this file:

- the log e-value against a direct product of the Poisson probabilities or
  exponential densities built from the full formulas (``lgamma`` and
  ``exp``), for the plug-in numerator and for the Gamma mixture numerator
  (against the product of the negative binomial and Lomax predictive laws),
  with unequal exposures, for the simple and the one-sided nulls, and a hand
  value;
- the restricted maximum against a fine grid over the null;
- the one-sided process against the two-sided one (never larger, equal when
  the running estimate is on the alternative side);
- the e-process property by exact enumeration of short paths (expectation of
  the e-value, equal to one for the simple null, at most one for the
  one-sided null) and the dependence of the plug-in numerator on the path;
- the exact crossing recursion of the Poisson mixture process against a
  brute-force depth-first enumeration of all count paths with counts capped
  where the omitted mass is below ``1e-12``;
- seeded type I error (including the boundary of the one-sided null),
  agreement with the exact crossing probability and power within Monte Carlo
  standard errors (Ville's inequality is checked only by simulation);
- the confidence sequence against its definition (boundary where ``log E_n``
  equals ``log(1/alpha)``) and its time-uniform coverage against the direct
  event on a separately coded stream of draws.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement.design import (
    exponential_e_process,
    exponential_log_e_process,
    exponential_log_numerator,
    poisson_e_process,
    poisson_exact_crossing,
    poisson_log_e_process,
    poisson_log_numerator,
    rate_confidence_sequence,
    rate_log_grid,
    simulate_rate_coverage,
    simulate_rate_study,
)

REL = 1e-12


def close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether ``a`` and ``b`` agree to a relative tolerance."""
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def log_pois(x: int, mean: float) -> float:
    """Return the log Poisson probability of ``x`` with mean ``mean``."""
    if mean == 0.0:
        return 0.0 if x == 0 else -math.inf
    return x * math.log(mean) - mean - math.lgamma(x + 1.0)


def restricted_rate(k: float, t: float, null: float, side: str) -> float:
    """Return the rate that maximises the likelihood over the null."""
    if side == "greater":
        return min(k / t, null)
    if side == "less":
        return max(k / t, null)
    return null


def direct_poisson(
    counts: list[int],
    exposures: list[float],
    null: float,
    side: str,
    a: float,
    b: float,
    mixture: bool,
) -> list[float]:
    """Return ``log E_n`` from products of Poisson probabilities."""
    out: list[float] = []
    num = 0.0
    k = 0
    t = 0.0
    den_terms: list[tuple[int, float]] = []
    for x, e in zip(counts, exposures, strict=True):
        if mixture:
            # negative binomial predictive probability of x given the past
            r = a + k
            beta = b + t
            num += (
                math.lgamma(r + x)
                - math.lgamma(r)
                - math.lgamma(x + 1.0)
                + r * math.log(beta / (beta + e))
                + x * math.log(e / (beta + e))
            )
        else:
            lam = (a + k) / (b + t)
            num += log_pois(x, lam * e)
        k += x
        t += e
        den_terms.append((x, e))
        q = restricted_rate(k, t, null, side)
        den = math.fsum(log_pois(xx, q * ee) for xx, ee in den_terms)
        out.append(num - den)
    return out


def direct_exponential(
    waits: list[float],
    null: float,
    side: str,
    a: float,
    b: float,
    mixture: bool,
) -> list[float]:
    """Return ``log E_n`` from products of exponential densities."""
    out: list[float] = []
    num = 0.0
    t = 0.0
    seen: list[float] = []
    for n, x in enumerate(waits):
        if mixture:
            # Lomax predictive density of x given n readings of total t
            num += (
                math.log(a + n)
                + (a + n) * math.log(b + t)
                - (a + n + 1) * math.log(b + t + x)
            )
        else:
            lam = (a + n) / (b + t)
            num += math.log(lam) - lam * x
        t += x
        seen.append(x)
        q = restricted_rate(n + 1, t, null, side)
        den = math.fsum(math.log(q) - q * v for v in seen)
        out.append(num - den)
    return out


def brute_crossing(
    mean: float,
    null: float,
    side: str,
    alpha: float,
    horizon: int,
    cap: int,
    a: float,
    b: float,
) -> tuple[list[float], float]:
    """Return crossing probabilities by time by enumerating all count paths.

    The numerator is the product of the negative binomial predictive
    probabilities along the path and the denominator the product of Poisson
    probabilities at the restricted rate; counts above ``cap`` are dropped
    and their mass bounded.
    """
    threshold = math.log(1.0 / alpha)
    pmf = [math.exp(log_pois(x, mean)) for x in range(cap + 1)]
    tail = math.fsum(math.exp(log_pois(x, mean)) for x in range(cap + 1, 400))
    first = [0.0] * (horizon + 1)

    def walk(n: int, s: int, prob: float, num: float, logfact: float) -> None:
        """Extend a path by one count and record first crossings."""
        r = a + s
        beta = b + n
        for x in range(cap + 1):
            p = prob * pmf[x]
            step = (
                math.lgamma(r + x)
                - math.lgamma(r)
                - math.lgamma(x + 1.0)
                + r * math.log(beta / (beta + 1.0))
                + x * math.log(1.0 / (beta + 1.0))
            )
            s2 = s + x
            q = restricted_rate(s2, n + 1.0, null, side)
            lf = logfact + math.lgamma(x + 1.0)
            xlogq = 0.0 if s2 == 0 else s2 * math.log(q)
            log_den = xlogq - (n + 1) * q - lf
            if num + step - log_den >= threshold:
                first[n + 1] += p
            elif n + 1 < horizon:
                walk(n + 1, s2, p, num + step, lf)

    walk(0, 0, 1.0, 0.0, 0.0)
    cum = []
    acc = 0.0
    for k in range(1, horizon + 1):
        acc += first[k]
        cum.append(acc)
    return cum, horizon * tail


def log_e_at(model: str, x: list[float], lam: float, kind: str) -> float:
    """Return the last ``log E_n`` of the simple null at rate ``lam``."""
    if model == "poisson":
        return poisson_log_e_process(x, lam, numerator=kind)[-1]
    return exponential_log_e_process(x, lam, numerator=kind)[-1]


def poisson_stream_draw(rng: random.Random, mean: float) -> int:
    """Draw a Poisson count by inversion, coded separately from the module."""
    u = rng.random()
    k = 0
    cdf = math.exp(log_pois(0, mean))
    while u > cdf:
        k += 1
        cdf += math.exp(log_pois(k, mean))
    return k


class LogEValueTests(unittest.TestCase):
    """The log e-values against direct products and a hand value."""

    COUNTS = [3, 0, 2, 5, 1, 4, 0, 2]
    EXPOSURES = [1.0, 2.0, 0.5, 1.5, 1.0, 3.0, 0.7, 1.2]
    WAITS = [0.4, 1.3, 0.2, 0.9, 2.2, 0.1, 0.6, 1.7]

    def test_poisson_matches_direct_product(self) -> None:
        """Plug-in and mixture, three directions, unequal exposures."""
        for mixture in (False, True):
            for side in ("two-sided", "greater", "less"):
                for null in (0.8, 2.5):
                    kind = "mixture" if mixture else "plugin"
                    got = poisson_log_e_process(
                        self.COUNTS,
                        null,
                        exposures=self.EXPOSURES,
                        alternative=side,
                        prior_shape=1.7,
                        prior_rate=0.9,
                        numerator=kind,
                    )
                    want = direct_poisson(
                        self.COUNTS, self.EXPOSURES, null, side, 1.7, 0.9, mixture
                    )
                    for g, w in zip(got, want, strict=True):
                        self.assertTrue(close(g, w, 1e-11), msg=f"{kind} {side} {null}")

    def test_poisson_unit_exposures_default(self) -> None:
        """Omitting the exposures equals giving ones."""
        a = poisson_log_e_process(self.COUNTS, 1.5, numerator="mixture")
        b = poisson_log_e_process(
            self.COUNTS, 1.5, exposures=[1.0] * 8, numerator="mixture"
        )
        self.assertEqual(a, b)

    def test_exponential_matches_direct_product(self) -> None:
        """Plug-in and mixture, three directions."""
        for mixture in (False, True):
            for side in ("two-sided", "greater", "less"):
                for null in (0.5, 1.4):
                    kind = "mixture" if mixture else "plugin"
                    got = exponential_log_e_process(
                        self.WAITS,
                        null,
                        alternative=side,
                        prior_shape=2.3,
                        prior_rate=1.1,
                        numerator=kind,
                    )
                    want = direct_exponential(self.WAITS, null, side, 2.3, 1.1, mixture)
                    for g, w in zip(got, want, strict=True):
                        self.assertTrue(close(g, w, 1e-11), msg=f"{kind} {side} {null}")

    def test_numerators_against_closed_forms(self) -> None:
        """The mixture numerator and the plug-in recursion by hand."""
        counts = [3, 0, 2]
        # mixture with a = b = 1, S = 5, T = 3: log(Gamma(6) / 4^6)
        mix = poisson_log_numerator(counts, numerator="mixture")
        self.assertTrue(close(mix[-1], math.log(120.0 / 4.0**6)))
        # plug-in: rates 1/1, 4/2, 4/3 at the three steps
        plug = poisson_log_numerator(counts, numerator="plugin")
        want = (
            (3 * math.log(1.0) - 1.0)
            + (0 * math.log(2.0) - 2.0)
            + (2 * math.log(4.0 / 3.0) - 4.0 / 3.0)
        )
        self.assertTrue(close(plug[-1], want))
        # exponential: mixture a log b + lgamma(a + n) - lgamma(a) - ...
        waits = [0.5, 1.5]
        mx = exponential_log_numerator(waits, numerator="mixture")
        self.assertTrue(close(mx[-1], math.log(2.0 / 3.0**3)))
        pl = exponential_log_numerator(waits, numerator="plugin")
        want_e = (math.log(1.0) - 0.5) + (math.log(2.0 / 1.5) - 2.0 / 1.5 * 1.5)
        self.assertTrue(close(pl[-1], want_e))

    def test_hand_value(self) -> None:
        """Counts 3, 0, 2 at ``lambda_0 = 1``: ``log(120/4^6) + 3``."""
        logs = poisson_log_e_process([3, 0, 2], 1.0, numerator="mixture")
        self.assertTrue(close(logs[-1], math.log(120.0 / 4.0**6) + 3.0))

    def test_all_zero_counts_one_sided(self) -> None:
        """With no events the null maximiser is zero and the kernel is one."""
        logs = poisson_log_e_process(
            [0, 0, 0], 2.0, alternative="greater", numerator="mixture"
        )
        for n, v in enumerate(logs, start=1):
            self.assertTrue(close(v, math.log(1.0 / (1.0 + n))))
        two = poisson_log_e_process([0, 0, 0], 2.0, numerator="mixture")
        for n, (v, w) in enumerate(zip(logs, two, strict=True), start=1):
            self.assertLessEqual(v, w + 1e-15)
            self.assertTrue(close(w, math.log(1.0 / (1.0 + n)) + 2.0 * n))

    def test_restricted_maximum_against_grid(self) -> None:
        """No rate of the null beats the stated maximiser."""
        counts = [3, 0, 2, 5, 1]
        waits = self.WAITS[:5]
        for side, lo, hi in (("greater", 1e-4, 1.7), ("less", 1.7, 60.0)):
            for n in range(1, 6):
                k, t = float(sum(counts[:n])), float(n)
                best = max(
                    k * math.log(lam) - lam * t
                    for lam in (lo + (hi - lo) * j / 19999 for j in range(20000))
                )
                q = restricted_rate(k, t, 1.7, side)
                stated = (k * math.log(q) if k else 0.0) - q * t
                self.assertGreaterEqual(stated, best - 1e-12)
                self.assertLess(stated - best, 1e-5)
            k2, t2 = 5.0, math.fsum(waits)
            best_e = max(
                k2 * math.log(lam) - lam * t2
                for lam in (lo + (hi - lo) * j / 19999 for j in range(20000))
            )
            q2 = restricted_rate(k2, t2, 1.7, side)
            self.assertGreaterEqual(k2 * math.log(q2) - q2 * t2, best_e - 1e-12)

    def test_one_sided_never_exceeds_two_sided(self) -> None:
        """Pathwise ordering and equality on the alternative side."""
        rng = random.Random(11)
        for model in ("poisson", "exponential"):
            for side in ("greater", "less"):
                for kind in ("plugin", "mixture"):
                    for _ in range(40):
                        if model == "poisson":
                            x = [poisson_stream_draw(rng, 2.0) for _ in range(15)]
                            one = poisson_log_e_process(
                                x, 1.5, alternative=side, numerator=kind
                            )
                            two = poisson_log_e_process(x, 1.5, numerator=kind)
                            rate = [math.fsum(x[: n + 1]) / (n + 1) for n in range(15)]
                        else:
                            x = [rng.expovariate(2.0) for _ in range(15)]
                            one = exponential_log_e_process(
                                x, 1.5, alternative=side, numerator=kind
                            )
                            two = exponential_log_e_process(x, 1.5, numerator=kind)
                            rate = [(n + 1) / math.fsum(x[: n + 1]) for n in range(15)]
                        for v, w, r in zip(one, two, rate, strict=True):
                            self.assertLessEqual(v, w + 1e-12)
                            on_alt = r >= 1.5 if side == "greater" else r <= 1.5
                            if on_alt:
                                self.assertTrue(close(v, w, 1e-12))

    def test_validation(self) -> None:
        """Arguments outside their domain are refused."""
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, -1], 1.0)
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 1.5], 1.0)
        with self.assertRaises(ValueError):
            poisson_log_e_process([], 1.0)
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 1.0, exposures=[1.0])
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 1.0, exposures=[1.0, 0.0])
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 0.0)
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 1.0, alternative="up")
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 1.0, numerator="both")
        with self.assertRaises(ValueError):
            poisson_log_e_process([1, 2], 1.0, prior_shape=0.0)
        with self.assertRaises(ValueError):
            exponential_log_e_process([1.0, -2.0], 1.0)
        with self.assertRaises(ValueError):
            exponential_log_e_process([], 1.0)
        with self.assertRaises(ValueError):
            poisson_e_process([1, 2], null_rate=1.0, alpha=1.0)
        with self.assertRaises(ValueError):
            poisson_exact_crossing(1.0, 1.0, 0)
        with self.assertRaises(ValueError):
            poisson_exact_crossing(1.0, 1.0, 5, tail_mass=0.5)
        with self.assertRaises(ValueError):
            poisson_exact_crossing(600.0, 1.0, 5)
        with self.assertRaises(ValueError):
            rate_confidence_sequence("poisson", [1, 2], [1.0])
        with self.assertRaises(ValueError):
            rate_confidence_sequence("poisson", [1, 2], [2.0, 1.0])
        with self.assertRaises(ValueError):
            rate_confidence_sequence("exponential", [1.0], [1.0, 2.0], exposures=[1.0])
        with self.assertRaises(ValueError):
            rate_confidence_sequence("gamma", [1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            rate_log_grid(2.0, 1.0, 5)
        with self.assertRaises(ValueError):
            simulate_rate_study("poisson", 1.0, 1.0, 5, replications=3)
        with self.assertRaises(ValueError):
            simulate_rate_study("exponential", 1.0, 1.0, 5, exposures=[1.0] * 5)

    def test_process_wrapper(self) -> None:
        """The stopping index is the first crossing of ``1/alpha``."""
        x = [4, 6, 5, 7, 6, 8, 5, 9]
        logs = poisson_log_e_process(x, 2.0, alternative="greater")
        proc = poisson_e_process(x, null_rate=2.0, alternative="greater", alpha=0.05)
        want = next((n for n, v in enumerate(logs, 1) if v >= math.log(20.0)), None)
        self.assertEqual(proc.stop_index, want)
        self.assertIsNotNone(want)
        self.assertTrue(proc.rejects)
        self.assertTrue(close(proc.anytime_p_value, math.exp(-max(logs))))
        waits = [0.1, 0.2, 0.15, 0.05, 0.3, 0.1, 0.2, 0.1, 0.12, 0.08]
        pe = exponential_e_process(waits, null_rate=1.0, alternative="greater")
        le = exponential_log_e_process(waits, 1.0, alternative="greater")
        self.assertEqual(pe.log_e_values, le)


class EProcessPropertyTests(unittest.TestCase):
    """Martingale properties by exact enumeration of short paths."""

    def expectation(
        self, mean: float, null: float, side: str, kind: str, n: int, cap: int = 16
    ) -> tuple[float, float]:
        """Return ``E[E_n]`` over all count paths with counts up to the cap."""
        pmf = [math.exp(log_pois(x, mean)) for x in range(cap + 1)]
        tail = math.fsum(math.exp(log_pois(x, mean)) for x in range(cap + 1, 300))
        terms: list[float] = []

        def walk(path: list[int], prob: float) -> None:
            if len(path) == n:
                logs = poisson_log_e_process(
                    path, null, alternative=side, numerator=kind
                )
                terms.append(prob * math.exp(logs[-1]))
                return
            for x in range(cap + 1):
                walk([*path, x], prob * pmf[x])

        walk([], 1.0)
        return math.fsum(terms), n * tail

    def test_simple_null_expectation_is_one(self) -> None:
        """``E[E_3] = 1`` at the null rate, plug-in and mixture."""
        for kind in ("plugin", "mixture"):
            value, _ = self.expectation(1.3, 1.3, "two-sided", kind, 3, 22)
            self.assertLessEqual(value, 1.0 + 1e-12)
            self.assertGreater(value, 1.0 - 1e-6)

    def test_one_sided_expectation_at_most_one(self) -> None:
        """``E[E_3] <= 1`` on the boundary and inside the one-sided null."""
        for kind in ("plugin", "mixture"):
            for mean in (1.3, 0.6):
                value, _ = self.expectation(mean, 1.3, "greater", kind, 3)
                self.assertLessEqual(value, 1.0 + 1e-12)
            for mean in (1.3, 2.0):
                value, _ = self.expectation(mean, 1.3, "less", kind, 3)
                self.assertLessEqual(value, 1.0 + 1e-9)

    def test_mixture_depends_on_n_and_sum_only(self) -> None:
        """Paths with equal ``(n, S_n)`` agree for the mixture, not the plug-in."""
        p1, p2 = [0, 0, 6], [6, 0, 0]
        for side in ("two-sided", "greater"):
            m1 = poisson_log_e_process(p1, 1.0, alternative=side, numerator="mixture")
            m2 = poisson_log_e_process(p2, 1.0, alternative=side, numerator="mixture")
            self.assertTrue(close(m1[-1], m2[-1]))
            g1 = poisson_log_e_process(p1, 1.0, alternative=side, numerator="plugin")
            g2 = poisson_log_e_process(p2, 1.0, alternative=side, numerator="plugin")
            self.assertGreater(abs(g1[-1] - g2[-1]), 0.1)


class ExponentialExpectationTests(unittest.TestCase):
    """``E[E_n]`` of the exponential mixture process by numerical integration."""

    def expectation(self, rate: float, null: float, side: str, n: int) -> float:
        """Integrate ``E_n`` against the Gamma law of the total waiting time.

        The mixture value depends on the waiting times only through ``n`` and
        their sum ``T``, which is Gamma(n, rate); the integral runs over
        ``log T`` by Simpson's rule on 8000 intervals from 1e-9 to 1e9.
        """
        points = 8000
        lo, hi = math.log(1e-9), math.log(1e9)
        step = (hi - lo) / points
        total = 0.0
        for j in range(points + 1):
            t = math.exp(lo + j * step)
            log_pdf = (
                n * math.log(rate) + (n - 1) * math.log(t) - rate * t - math.lgamma(n)
            )
            log_e = exponential_log_e_process(
                [t / n] * n, null, alternative=side, numerator="mixture"
            )[-1]
            weight = 1.0 if j in (0, points) else (4.0 if j % 2 else 2.0)
            total += weight * math.exp(log_pdf + log_e + lo + j * step)
        return total * step / 3.0

    def test_simple_null_expectation_is_one(self) -> None:
        """``E[E_n] = 1`` at the null rate."""
        for n in (1, 3):
            self.assertAlmostEqual(self.expectation(1.7, 1.7, "two-sided", n), 1.0, 5)

    def test_one_sided_expectation_at_most_one(self) -> None:
        """``E[E_3] <= 1`` on the boundary and inside either null."""
        for rate in (1.7, 1.0):
            self.assertLessEqual(self.expectation(rate, 1.7, "greater", 3), 1.0 + 1e-6)
        for rate in (1.7, 2.6):
            self.assertLessEqual(self.expectation(rate, 1.7, "less", 3), 1.0 + 1e-6)
        self.assertLess(self.expectation(1.0, 1.7, "greater", 3), 0.95)


class ExactCrossingTests(unittest.TestCase):
    """The recursion over the running sum against enumeration."""

    CONFIGS = (
        (1.0, 3.0, "two-sided", 0.3),
        (1.0, 3.0, "less", 0.3),
        (1.0, 0.4, "greater", 0.3),
        (1.0, 1.0, "two-sided", 0.2),
        (0.7, 1.0, "greater", 0.25),
    )

    def test_recursion_matches_enumeration(self) -> None:
        """Probabilities by time agree within the omitted masses."""
        for mean, null, side, alpha in self.CONFIGS:
            exact = poisson_exact_crossing(
                mean,
                null,
                4,
                alternative=side,
                alpha=alpha,
                prior_shape=1.3,
                prior_rate=0.8,
            )
            brute, omitted = brute_crossing(mean, null, side, alpha, 4, 15, 1.3, 0.8)
            self.assertLess(exact.omitted_mass, 1e-12)
            self.assertLess(omitted, 1e-12)
            for e, bf in zip(exact.crossing_by_time, brute, strict=True):
                self.assertLessEqual(abs(e - bf), omitted + exact.omitted_mass + 1e-13)
            self.assertEqual(exact.crossing_probability, exact.crossing_by_time[-1])

    def test_enumeration_is_not_trivial(self) -> None:
        """The compared probabilities are neither near zero nor near one."""
        exact = poisson_exact_crossing(1.0, 3.0, 4, alpha=0.3)
        self.assertGreater(exact.crossing_probability, 0.1)
        self.assertLess(exact.crossing_probability, 0.9)
        self.assertTrue(
            all(
                b >= a
                for a, b in zip(
                    exact.crossing_by_time, exact.crossing_by_time[1:], strict=False
                )
            )
        )

    def test_truncation_bound(self) -> None:
        """A coarser truncation differs by at most its reported omitted mass."""
        fine = poisson_exact_crossing(2.0, 1.0, 12, alpha=0.1, tail_mass=1e-14)
        coarse = poisson_exact_crossing(2.0, 1.0, 12, alpha=0.1, tail_mass=1e-3)
        self.assertGreater(coarse.omitted_mass, 1e-6)
        self.assertLessEqual(coarse.omitted_mass, 1e-3 + 1e-15)
        self.assertLessEqual(coarse.crossing_probability, fine.crossing_probability)
        self.assertLessEqual(
            fine.crossing_probability - coarse.crossing_probability,
            coarse.omitted_mass + fine.omitted_mass,
        )

    def test_pruning_keeps_the_bracket(self) -> None:
        """Coarse cuts and pruned states still bracket the enumeration."""
        for mean, null, side, alpha in self.CONFIGS:
            brute, omitted = brute_crossing(mean, null, side, alpha, 4, 15, 1.3, 0.8)
            for tail in (0.1, 1e-2, 1e-4):
                coarse = poisson_exact_crossing(
                    mean,
                    null,
                    4,
                    alternative=side,
                    alpha=alpha,
                    prior_shape=1.3,
                    prior_rate=0.8,
                    tail_mass=tail,
                )
                self.assertLessEqual(coarse.crossing_probability, brute[-1] + 1e-13)
                self.assertGreaterEqual(
                    coarse.crossing_probability + coarse.omitted_mass + omitted,
                    brute[-1] - 1e-13,
                )
        fine = poisson_exact_crossing(2.0, 1.0, 14, alpha=0.1, tail_mass=1e-14)
        for tail in (0.1, 1e-3):
            coarse = poisson_exact_crossing(2.0, 1.0, 14, alpha=0.1, tail_mass=tail)
            self.assertLessEqual(coarse.crossing_probability, fine.crossing_probability)
            self.assertGreaterEqual(
                coarse.crossing_probability + coarse.omitted_mass + fine.omitted_mass,
                fine.crossing_probability,
            )
            self.assertGreater(coarse.omitted_mass, fine.omitted_mass)

    def test_work_limit_and_pruned_cost(self) -> None:
        """A call over the limit is refused, and a large mean is affordable."""
        with self.assertRaises(ValueError):
            poisson_exact_crossing(50.0, 50.0, 30, max_work=1000)
        with self.assertRaises(ValueError):
            poisson_exact_crossing(1.0, 1.0, 5, max_work=0)
        res = poisson_exact_crossing(100.0, 100.0, 20, alpha=0.05)
        self.assertLess(res.crossing_probability + res.omitted_mass, 0.05)
        self.assertLess(res.omitted_mass, 1e-9)

    def test_type_i_error_exact_below_alpha(self) -> None:
        """At the boundary and inside the null the exact crossing is below alpha."""
        for side, mean in (("greater", 2.0), ("greater", 1.0), ("less", 2.0)):
            for alpha in (0.05, 0.2):
                res = poisson_exact_crossing(
                    mean, 2.0, 60, alternative=side, alpha=alpha
                )
                self.assertLess(res.crossing_probability + res.omitted_mass, alpha)
        simple = poisson_exact_crossing(2.0, 2.0, 60, alpha=0.2)
        self.assertLess(simple.crossing_probability, 0.2)
        self.assertGreater(simple.crossing_probability, 0.01)

    def test_power_and_mean_stop(self) -> None:
        """A shifted rate crosses with high probability, early on average."""
        res = poisson_exact_crossing(4.0, 2.0, 40, alternative="greater", alpha=0.05)
        self.assertGreater(res.crossing_probability, 0.99)
        self.assertGreater(res.mean_stop, 1.0)
        self.assertLess(res.mean_stop, 15.0)
        none = poisson_exact_crossing(1.0, 100.0, 3, alternative="greater", alpha=0.01)
        self.assertEqual(none.crossing_probability, 0.0)
        self.assertTrue(math.isnan(none.mean_stop))


class SimulationTests(unittest.TestCase):
    """Seeded studies within Monte Carlo standard errors."""

    def test_type_i_error_at_the_boundary(self) -> None:
        """The crossing rate does not exceed alpha by more than four MCSE."""
        for model, rate in (("poisson", 2.0), ("exponential", 2.0)):
            for kind in ("plugin", "mixture"):
                for side in ("greater", "less", "two-sided"):
                    study = simulate_rate_study(
                        model,
                        rate,
                        rate,
                        40,
                        alternative=side,
                        alpha=0.1,
                        replications=500,
                        seed=5,
                        numerator=kind,
                    )
                    slack = 4.0 * max(study.rejection_mcse, 0.0087)
                    self.assertLess(study.rejection_rate, 0.1 + slack)
                    self.assertLessEqual(
                        study.rejection_rate, study.two_sided_rejection_rate + 1e-12
                    )

    def test_type_i_error_inside_the_null(self) -> None:
        """Deeper in the one-sided null the process rarely crosses."""
        study = simulate_rate_study(
            "poisson", 1.0, 2.0, 40, alpha=0.1, replications=1000, seed=6
        )
        self.assertLess(study.rejection_rate, 0.02)
        self.assertGreater(study.two_sided_rejection_rate, 0.5)
        study_e = simulate_rate_study(
            "exponential", 1.0, 2.0, 40, alpha=0.1, replications=1000, seed=6
        )
        self.assertLess(study_e.rejection_rate, 0.02)

    def test_type_i_error_inside_the_null_less(self) -> None:
        """For the null ``lambda >= lambda_0`` a rate above it rarely crosses."""
        for model in ("poisson", "exponential"):
            study = simulate_rate_study(
                model,
                4.0,
                2.0,
                40,
                alternative="less",
                alpha=0.1,
                replications=1000,
                seed=6,
            )
            self.assertLess(study.rejection_rate, 0.02)
            self.assertGreater(study.two_sided_rejection_rate, 0.5)

    def test_exposures_in_the_poisson_study(self) -> None:
        """Unequal exposures keep the type I error below alpha."""
        exposures = [0.5 + 0.1 * (i % 7) for i in range(30)]
        study = simulate_rate_study(
            "poisson",
            1.5,
            1.5,
            30,
            alpha=0.1,
            replications=1000,
            seed=8,
            exposures=exposures,
        )
        self.assertLess(study.rejection_rate, 0.1 + 4.0 * 0.0095)

    def test_study_matches_exact_crossing(self) -> None:
        """The simulated rate lies within four MCSE of the exact recursion."""
        for mean, side in ((2.0, "greater"), (3.0, "greater"), (3.0, "two-sided")):
            study = simulate_rate_study(
                "poisson",
                mean,
                2.0,
                25,
                alternative=side,
                alpha=0.1,
                replications=1500,
                seed=3,
                numerator="mixture",
                exact=True,
            )
            exact = poisson_exact_crossing(mean, 2.0, 25, alternative=side, alpha=0.1)
            self.assertAlmostEqual(study.exact_rejection, exact.crossing_probability)
            self.assertLessEqual(
                abs(study.rejection_rate - exact.crossing_probability),
                4.0 * max(study.rejection_mcse, 0.005),
            )
        plug = simulate_rate_study("poisson", 2.0, 2.0, 5, replications=10, exact=True)
        self.assertTrue(math.isnan(plug.exact_rejection))
        off = simulate_rate_study(
            "poisson", 2.0, 2.0, 5, replications=10, numerator="mixture"
        )
        self.assertTrue(math.isnan(off.exact_rejection))
        long = simulate_rate_study(
            "poisson", 2.0, 2.0, 401, replications=10, numerator="mixture", exact=True
        )
        self.assertTrue(math.isnan(long.exact_rejection))

    def test_power(self) -> None:
        """A rate above the null is detected."""
        for model in ("poisson", "exponential"):
            study = simulate_rate_study(
                model, 3.0, 1.5, 40, alpha=0.05, replications=600, seed=4
            )
            self.assertGreater(study.rejection_rate, 0.8)
            self.assertGreater(study.mean_stop, 1.0)
            self.assertLess(study.mean_stop, 25.0)
            wrong = simulate_rate_study(
                model,
                3.0,
                1.5,
                40,
                alternative="less",
                alpha=0.05,
                replications=300,
                seed=4,
            )
            self.assertEqual(wrong.rejection_rate, 0.0)

    def test_seed_reproducibility(self) -> None:
        """The same seed gives the same study and another seed another one."""
        a = simulate_rate_study("poisson", 2.0, 1.0, 10, replications=50, seed=1)
        b = simulate_rate_study("poisson", 2.0, 1.0, 10, replications=50, seed=1)
        c = simulate_rate_study("poisson", 2.0, 1.0, 10, replications=50, seed=2)
        # exact_rejection is nan here; dataclass equality treats nan as
        # unequal on Python 3.13, so the records are compared by repr.
        self.assertEqual(repr(a), repr(b))
        self.assertNotEqual(a.mean_stop, c.mean_stop)


class ConfidenceSequenceTests(unittest.TestCase):
    """The inverted e-process."""

    GRID = rate_log_grid(0.02, 200.0, 60)

    def test_grid(self) -> None:
        """Endpoints and geometric spacing."""
        g = rate_log_grid(0.5, 8.0, 7)
        self.assertEqual(g[0], 0.5)
        self.assertEqual(g[-1], 8.0)
        for lo, hi in zip(g, g[1:], strict=False):
            self.assertTrue(close(hi / lo, 16.0 ** (1.0 / 6.0)))

    def test_boundaries_solve_the_inequality(self) -> None:
        """Ends satisfy ``log E_n = log(1/alpha)`` and the set is the interval."""
        rng = random.Random(21)
        for model, kind in (("poisson", "plugin"), ("exponential", "mixture")):
            if model == "poisson":
                x = [float(poisson_stream_draw(rng, 3.0)) for _ in range(25)]
            else:
                x = [rng.expovariate(3.0) for _ in range(25)]
            alpha = 0.1
            seq = rate_confidence_sequence(
                model, x, self.GRID, alpha=alpha, numerator=kind
            )
            thr = math.log(1.0 / alpha)
            for n in range(25):
                self.assertFalse(seq.lower_clipped[n] or seq.upper_clipped[n])
                prefix = x[: n + 1]

                def f(
                    lam: float,
                    prefix: list[float] = prefix,
                    kind: str = kind,
                    model: str = model,
                ) -> float:
                    return log_e_at(model, prefix, lam, kind)

                lo, hi = seq.lower[n], seq.upper[n]
                self.assertLess(lo, hi)
                self.assertAlmostEqual(f(lo), thr, places=8)
                self.assertAlmostEqual(f(hi), thr, places=8)
                mid = 0.5 * (lo + hi)
                self.assertLess(f(mid), thr)
                self.assertGreaterEqual(f(lo * 0.99), thr)
                self.assertGreaterEqual(f(hi * 1.01), thr)
            self.assertLess(seq.upper[-1] - seq.lower[-1], seq.upper[4] - seq.lower[4])

    def test_contains_the_running_estimate_and_running_intersection(self) -> None:
        """The estimate ``K / T`` is inside and the intersection is nested."""
        x = [2.0, 5.0, 3.0, 1.0, 4.0, 6.0, 2.0, 3.0]
        seq = rate_confidence_sequence("poisson", x, self.GRID, alpha=0.2)
        for n in range(8):
            est = math.fsum(x[: n + 1]) / (n + 1)
            self.assertLess(seq.lower[n], est)
            self.assertGreater(seq.upper[n], est)
            self.assertGreaterEqual(seq.running_lower[n], seq.lower[n])
            self.assertLessEqual(seq.running_upper[n], seq.upper[n])
            if n:
                self.assertGreaterEqual(seq.running_lower[n], seq.running_lower[n - 1])
                self.assertLessEqual(seq.running_upper[n], seq.running_upper[n - 1])

    def test_grid_edges_are_flagged(self) -> None:
        """A grid narrower than the set is clipped, not silently shrunk."""
        seq = rate_confidence_sequence("poisson", [2, 3], [1.5, 3.0], alpha=0.2)
        self.assertTrue(seq.lower_clipped[0] or seq.upper_clipped[0])
        far = rate_confidence_sequence("poisson", [50, 60], [0.1, 0.2], alpha=0.2)
        self.assertTrue(all(math.isnan(v) for v in far.lower))
        self.assertTrue(all(math.isnan(v) for v in far.running_upper))

    def test_empty_running_intersection_is_flagged(self) -> None:
        """Sets that stop overlapping give ``nan`` and ``running_empty``."""
        grid = rate_log_grid(0.01, 1000.0, 50)
        seq = rate_confidence_sequence(
            "poisson", [0] * 15 + [12] * 15, grid, alpha=0.05, numerator="mixture"
        )
        first = seq.running_empty.index(True)
        self.assertGreater(first, 0)
        self.assertFalse(any(seq.running_empty[:first]))
        self.assertTrue(all(seq.running_empty[first:]))
        for n in range(30):
            if n < first:
                self.assertLessEqual(seq.running_lower[n], seq.running_upper[n])
            else:
                self.assertTrue(math.isnan(seq.running_lower[n]))
                self.assertTrue(math.isnan(seq.running_upper[n]))
        self.assertTrue(
            all(lo < hi for lo, hi in zip(seq.lower, seq.upper, strict=True))
        )
        self.assertTrue(
            seq.upper[first] < seq.running_lower[first - 1]
            or seq.lower[first] > seq.running_upper[first - 1]
        )
        ok = rate_confidence_sequence("poisson", [3, 4, 2, 5], grid, alpha=0.05)
        self.assertFalse(any(ok.running_empty))

    def test_exposures_enter_the_sequence(self) -> None:
        """Doubling every exposure halves the estimated rate."""
        a = rate_confidence_sequence(
            "poisson", [4, 6, 5], self.GRID, numerator="mixture"
        )
        b = rate_confidence_sequence(
            "poisson", [4, 6, 5], self.GRID, exposures=[2.0] * 3, numerator="mixture"
        )
        self.assertLess(b.upper[-1], a.upper[-1])
        self.assertLess(b.lower[-1], a.lower[-1])

    def test_time_uniform_coverage(self) -> None:
        """Coverage is at least ``1 - alpha`` within MCSE and matches the event."""
        for model, rate, kind in (
            ("poisson", 2.0, "plugin"),
            ("poisson", 2.0, "mixture"),
            ("exponential", 2.0, "plugin"),
            ("exponential", 2.0, "mixture"),
        ):
            alpha = 0.2
            reps = 250
            study = simulate_rate_coverage(
                model,
                rate,
                self.GRID,
                30,
                alpha=alpha,
                replications=reps,
                seed=9,
                numerator=kind,
            )
            self.assertGreaterEqual(
                study.coverage, 1.0 - alpha - 4.0 * max(study.coverage_mcse, 0.005)
            )
            self.assertEqual(study.empty_sets, 0)
            self.assertEqual(study.running_coverage, study.coverage)
            self.assertGreater(study.mean_width, 0.0)
            # the direct event on a separately coded stream of the same seed
            rng = random.Random(9)
            held = 0
            thr = math.log(1.0 / alpha)
            for _ in range(reps):
                if model == "poisson":
                    x = [float(poisson_stream_draw(rng, rate)) for _ in range(30)]
                    logs = poisson_log_e_process(x, rate, numerator=kind)
                else:
                    x = [rng.expovariate(rate) for _ in range(30)]
                    logs = exponential_log_e_process(x, rate, numerator=kind)
                held += all(v < thr for v in logs)
            self.assertEqual(round(study.coverage * reps), held)


if __name__ == "__main__":
    unittest.main()
