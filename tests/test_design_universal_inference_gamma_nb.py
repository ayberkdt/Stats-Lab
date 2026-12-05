"""Tests for the gamma-rate and negative binomial universal-inference processes.

No fixture of the roadmap covers these processes (the running likelihood
ratio of universal inference is classical and was not read, the gamma and
negative binomial forms, the denominators and the studies are derived here),
so every expected number comes from a route recomputed in this file:

- the log e-value against a direct product of full gamma densities or
  negative binomial probabilities (``lgamma``, ``exp``), for the plug-in
  numerator and for the mixture numerator (against the product of the
  compound-gamma and beta negative binomial predictive laws), for the simple
  and the one-sided nulls and two null values each, and two hand values;
- the predictive laws against a quadrature of the conditional law over the
  conjugate posterior;
- the restricted maximum against a fine grid over the null;
- the one-sided process against the two-sided one (never larger, equal when
  the running estimate is on the alternative side), the dependence of the
  plug-in numerator on the path and the independence of the mixture;
- shape 1 equal to the exponential process of the existing module, integer
  shape 3 (mixture numerator) equal to the exponential process on the split
  readings at the ends of the blocks, and size 1 (mixture numerator) equal to
  the Bernoulli process on the unrolled trials at the ends of the blocks;
- each numerator as a probability law (mass one by trapezoid quadrature for
  the gamma readings and by exact enumeration for the counts), the
  expectation of the e-value (one for the simple null, below one for a
  one-sided null) by the same routes for paths of up to three readings;
- seeded type I error at the boundary and inside the one-sided null, power
  and the stopping-time table against a separately coded stream of the same
  draws (Ville's inequality is checked only by simulation);
- the refusals.
"""

from __future__ import annotations

import math
import random
import unittest
from decimal import Decimal, getcontext
from itertools import product

from uncertis.measurement.design import (
    bernoulli_log_e_process,
    exponential_log_e_process,
    gamma_rate_e_process,
    gamma_rate_log_e_process,
    gamma_rate_log_numerator,
    negative_binomial_e_process,
    negative_binomial_log_e_process,
    negative_binomial_log_numerator,
    simulate_gamma_nb_study,
)
from uncertis.measurement.design.universal_inference.gamma_negative_binomial import (
    _nb_draw,
)

REL = 1e-12
SIDES = ("two-sided", "greater", "less")
KINDS = ("plugin", "mixture")

# Settings shared by the studies (the measured numbers of the ADR use them).
BOUNDARY_REPS = 800
BOUNDARY_HORIZON = 40
POWER_REPS = 1000
POWER_HORIZON = 100
GAMMA_POWER = (2.0, 1.5, 1.0)  # shape, true rate, null rate
NB_POWER = (3.0, 3.0, 2.0)  # size, true mean, null mean


def close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether ``a`` and ``b`` agree to a relative tolerance."""
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def log_gamma_density(x: float, k: float, lam: float) -> float:
    """Return the log density of a gamma reading with shape ``k``, rate ``lam``."""
    return k * math.log(lam) + (k - 1.0) * math.log(x) - lam * x - math.lgamma(k)


def log_nb_pmf(x: int, r: float, p: float) -> float:
    """Return the log probability of ``x`` failures before ``r`` successes."""
    return (
        math.lgamma(x + r)
        - math.lgamma(x + 1.0)
        - math.lgamma(r)
        + r * math.log(p)
        + (x * math.log1p(-p) if x else 0.0)
    )


def log_beta(x: float, y: float) -> float:
    """Return the log Beta function."""
    return math.lgamma(x) + math.lgamma(y) - math.lgamma(x + y)


def gamma_rate_max(k: float, n: int, t: float, null: float, side: str) -> float:
    """Return the rate that maximises the gamma likelihood over the null."""
    if side == "greater":
        return min(k * n / t, null)
    if side == "less":
        return max(k * n / t, null)
    return null


def nb_mean_max(n: int, s: int, null: float, side: str) -> float:
    """Return the mean that maximises the likelihood over the null (mean scale)."""
    if side == "greater":
        return min(s / n, null)
    if side == "less":
        return max(s / n, null)
    return null


def log_gamma_predictive(x: float, k: float, a: float, b: float) -> float:
    """Return the log compound-gamma density of ``x`` for a Gamma(a, b) rate."""
    return (
        (k - 1.0) * math.log(x)
        - math.lgamma(k)
        + a * math.log(b)
        + math.lgamma(a + k)
        - math.lgamma(a)
        - (a + k) * math.log(b + x)
    )


def log_nb_predictive(x: int, r: float, a: float, b: float) -> float:
    """Return the log beta negative binomial probability of ``x``."""
    return (
        math.lgamma(x + r)
        - math.lgamma(x + 1.0)
        - math.lgamma(r)
        + log_beta(a + r, b + x)
        - log_beta(a, b)
    )


def direct_gamma(
    waits: list[float],
    k: float,
    null: float,
    side: str,
    a: float,
    b: float,
    mixture: bool,
) -> list[float]:
    """Return ``log E_n`` from products of full gamma densities."""
    out: list[float] = []
    num = 0.0
    t = 0.0
    for n, x in enumerate(waits):
        if mixture:
            num += log_gamma_predictive(x, k, a + k * n, b + t)
        else:
            lam = (a + k * n) / (b + t)
            num += log_gamma_density(x, k, lam)
        t += x
        q = gamma_rate_max(k, n + 1, t, null, side)
        den = math.fsum(log_gamma_density(v, k, q) for v in waits[: n + 1])
        out.append(num - den)
    return out


def direct_nb(
    counts: list[int],
    r: float,
    null: float,
    side: str,
    a: float,
    b: float,
    mixture: bool,
) -> list[float]:
    """Return ``log E_n`` from products of full negative binomial laws."""
    out: list[float] = []
    num = 0.0
    s = 0
    for n, x in enumerate(counts):
        if mixture:
            num += log_nb_predictive(x, r, a + r * n, b + s)
        else:
            p = (a + r * n) / (a + b + r * n + s)
            num += log_nb_pmf(x, r, p)
        s += x
        mu = nb_mean_max(n + 1, s, null, side)
        q = r / (r + mu)
        den = math.fsum(log_nb_pmf(v, r, q) for v in counts[: n + 1])
        out.append(num - den)
    return out


def trapezoid_log(f: object, lo: float, hi: float, step: float) -> float:
    """Return the trapezoid sum of ``x f(x)`` over ``x = exp(s)``, ``s`` in a range."""
    assert callable(f)
    m = round((hi - lo) / step)
    total = 0.0
    for j in range(m + 1):
        s = lo + j * step
        x = math.exp(s)
        total += (0.5 if j in (0, m) else 1.0) * x * f(x)
    return total * step


def simpson(f: object, lo: float, hi: float, m: int) -> float:
    """Return the Simpson sum of ``f`` over ``[lo, hi]`` with ``m`` (even) steps."""
    assert callable(f)
    h = (hi - lo) / m
    total = f(lo) + f(hi)
    for j in range(1, m):
        total += (4.0 if j % 2 else 2.0) * f(lo + j * h)
    return total * h / 3.0


def gamma_sample(seed: int, n: int, k: float, lam: float) -> list[float]:
    """Return ``n`` gamma readings."""
    rng = random.Random(seed)
    return [rng.gammavariate(k, 1.0 / lam) for _ in range(n)]


def nb_sample(seed: int, n: int, r: float, mu: float) -> list[int]:
    """Return ``n`` negative binomial counts by a gamma-Poisson mixture."""
    rng = random.Random(seed)
    out: list[int] = []
    for _ in range(n):
        lam = rng.gammavariate(r, mu / r)
        # Knuth's product method for the Poisson count.
        limit = math.exp(-lam)
        x = 0
        prod = rng.random()
        while prod > limit:
            x += 1
            prod *= rng.random()
        out.append(x)
    return out


class DirectProducts(unittest.TestCase):
    """The e-values against products of full densities and probabilities."""

    def test_gamma_against_density_products(self) -> None:
        """Gamma log e-values equal the direct products at 1e-12."""
        worst = 0.0
        for k, rate, seed in ((0.7, 1.2, 1), (2.5, 0.8, 2), (6.0, 2.0, 3)):
            waits = gamma_sample(seed, 14, k, rate)
            for null in (0.6 * rate, 1.4 * rate):
                for side in SIDES:
                    for kind in KINDS:
                        got = gamma_rate_log_e_process(
                            waits,
                            null,
                            shape=k,
                            alternative=side,
                            prior_shape=2.0,
                            prior_rate=1.5,
                            numerator=kind,
                        )
                        want = direct_gamma(
                            waits, k, null, side, 2.0, 1.5, kind == "mixture"
                        )
                        for g, w in zip(got, want, strict=True):
                            worst = max(worst, abs(g - w) / max(1.0, abs(w)))
        self.assertLess(worst, 1e-12)

    def test_negative_binomial_against_probability_products(self) -> None:
        """Negative binomial log e-values equal the direct products at 1e-12."""
        worst = 0.0
        for r, mu, seed in ((0.8, 1.5, 4), (2.0, 3.0, 5), (5.5, 0.7, 6)):
            counts = nb_sample(seed, 14, r, mu)
            for null in (0.6 * mu, 1.4 * mu):
                for side in SIDES:
                    for kind in KINDS:
                        got = negative_binomial_log_e_process(
                            counts,
                            null,
                            size=r,
                            alternative=side,
                            prior_a=2.0,
                            prior_b=1.5,
                            numerator=kind,
                        )
                        want = direct_nb(
                            counts, r, null, side, 2.0, 1.5, kind == "mixture"
                        )
                        for g, w in zip(got, want, strict=True):
                            worst = max(worst, abs(g - w) / max(1.0, abs(w)))
        self.assertLess(worst, 1e-12)

    def test_hand_values(self) -> None:
        """One reading by hand: gamma ``0.5 - 2 log 2`` and a negative binomial."""
        got = gamma_rate_log_e_process([0.5], 2.0, shape=2.0)[0]
        self.assertTrue(close(got, 0.5 - 2.0 * math.log(2.0)))
        # r = 3, count 2, mu_0 = 2 (p_0 = 0.6), Beta(1, 1) plug-in p = 1/2.
        want = -5.0 * math.log(2.0) - 3.0 * math.log(0.6) - 2.0 * math.log(0.4)
        nb = negative_binomial_log_e_process([2], 2.0, size=3.0)[0]
        self.assertTrue(close(nb, want))
        self.assertAlmostEqual(nb, -0.100678, places=6)

    def test_predictive_laws_against_quadrature(self) -> None:
        """The compound-gamma and beta negative binomial laws integrate out."""
        k, a, b, x = 2.5, 3.0, 2.0, 0.9

        def gamma_integrand(lam: float) -> float:
            log_prior = (
                a * math.log(b) + (a - 1.0) * math.log(lam) - b * lam - math.lgamma(a)
            )
            return math.exp(log_gamma_density(x, k, lam) + log_prior)

        got = trapezoid_log(lambda lam: gamma_integrand(lam), -30.0, 12.0, 0.01)
        self.assertTrue(close(got, math.exp(log_gamma_predictive(x, k, a, b)), 1e-9))
        r, a2, b2 = 2.5, 4.0, 3.0
        for count in (0, 1, 4, 9):

            def nb_integrand(p: float, count: int = count) -> float:
                log_prior = (
                    (a2 - 1.0) * math.log(p)
                    + (b2 - 1.0) * math.log(1.0 - p)
                    - log_beta(a2, b2)
                )
                return math.exp(log_nb_pmf(count, r, p) + log_prior)

            eps = 1e-12
            val = simpson(nb_integrand, eps, 1.0 - eps, 4000)
            want = math.exp(log_nb_predictive(count, r, a2, b2))
            self.assertTrue(close(val, want, 1e-8))

    def test_numerator_functions_are_the_numerators(self) -> None:
        """``log E_n = A_n - denominator`` with the denominator recomputed."""
        waits = gamma_sample(7, 9, 2.0, 1.3)
        counts = nb_sample(8, 9, 2.0, 2.5)
        for kind in KINDS:
            for side in SIDES:
                a_g = gamma_rate_log_numerator(waits, shape=2.0, numerator=kind)
                e_g = gamma_rate_log_e_process(
                    waits, 1.0, shape=2.0, alternative=side, numerator=kind
                )
                a_n = negative_binomial_log_numerator(counts, size=2.0, numerator=kind)
                e_n = negative_binomial_log_e_process(
                    counts, 2.0, size=2.0, alternative=side, numerator=kind
                )
                t = 0.0
                s = 0
                for n, (x, c) in enumerate(zip(waits, counts, strict=True), 1):
                    t += x
                    s += c
                    q = gamma_rate_max(2.0, n, t, 1.0, side)
                    den_g = 2.0 * n * math.log(q) - q * t
                    self.assertTrue(close(a_g[n - 1] - den_g, e_g[n - 1]))
                    p = 2.0 / (2.0 + nb_mean_max(n, s, 2.0, side))
                    den_n = 2.0 * n * math.log(p) + (
                        s * math.log(1.0 - p) if s else 0.0
                    )
                    self.assertTrue(close(a_n[n - 1] - den_n, e_n[n - 1]))


class MaximiserAndSides(unittest.TestCase):
    """The restricted maximum, the one-sided order and the path dependence."""

    def test_gamma_denominator_against_grid(self) -> None:
        """No rate of the null beats the denominator and the grid gets close."""
        k, null = 2.5, 1.0
        waits = gamma_sample(11, 10, k, 1.6)
        t = math.fsum(waits)
        n = len(waits)
        for side, lo, hi in (("greater", 1e-4, null), ("less", null, 12.0)):
            num = gamma_rate_log_numerator(waits, shape=k)[-1]
            den = (
                num
                - gamma_rate_log_e_process(waits, null, shape=k, alternative=side)[-1]
            )
            grid = [lo + (hi - lo) * j / 20000 for j in range(20001)]
            best = max(k * n * math.log(q) - q * t for q in grid)
            self.assertLessEqual(best, den + 1e-12)
            self.assertLess(den - best, 1e-6)

    def test_negative_binomial_denominator_against_grid(self) -> None:
        """No mean of the null beats the denominator and the grid gets close."""
        r, null = 2.5, 2.0
        for seed, mu in ((12, 3.5), (13, 0.9)):
            counts = nb_sample(seed, 10, r, mu)
            for side, lo, hi in (("greater", 1e-4, null), ("less", null, 15.0)):
                num = negative_binomial_log_numerator(counts, size=r)[-1]
                den = (
                    num
                    - negative_binomial_log_e_process(
                        counts, null, size=r, alternative=side
                    )[-1]
                )
                # the module drops the factor Gamma(x + r) / (x! Gamma(r))
                den += math.fsum(
                    math.lgamma(c + r) - math.lgamma(c + 1.0) - math.lgamma(r)
                    for c in counts
                )
                grid = [lo + (hi - lo) * j / 4000 for j in range(4001)]
                best = max(
                    math.fsum(log_nb_pmf(c, r, r / (r + m)) for c in counts)
                    for m in grid
                )
                self.assertLessEqual(best, den + 1e-12)
                self.assertLess(den - best, 1e-5)

    def test_one_sided_never_exceeds_two_sided(self) -> None:
        """Pathwise order, with equality on the alternative side of the null."""
        for seed in range(6):
            waits = gamma_sample(20 + seed, 12, 1.5, 0.5 + 0.4 * seed)
            counts = nb_sample(30 + seed, 12, 2.0, 0.5 + 0.7 * seed)
            for kind in KINDS:
                two = gamma_rate_log_e_process(waits, 1.0, shape=1.5, numerator=kind)
                nb_two = negative_binomial_log_e_process(
                    counts, 2.0, size=2.0, numerator=kind
                )
                for side in ("greater", "less"):
                    one = gamma_rate_log_e_process(
                        waits, 1.0, shape=1.5, alternative=side, numerator=kind
                    )
                    nb_one = negative_binomial_log_e_process(
                        counts, 2.0, size=2.0, alternative=side, numerator=kind
                    )
                    t = 0.0
                    s = 0
                    for n, (x, c) in enumerate(zip(waits, counts, strict=True), 1):
                        t += x
                        s += c
                        self.assertLessEqual(one[n - 1], two[n - 1] + 1e-12)
                        self.assertLessEqual(nb_one[n - 1], nb_two[n - 1] + 1e-12)
                        rate = 1.5 * n / t
                        if (side == "greater") == (rate >= 1.0):
                            self.assertTrue(close(one[n - 1], two[n - 1]))
                        mean = s / n
                        if (side == "greater") == (mean >= 2.0):
                            self.assertTrue(close(nb_one[n - 1], nb_two[n - 1]))

    def test_plugin_depends_on_the_path_and_mixture_does_not(self) -> None:
        """Counts 0, 0, 6 and 6, 0, 0 differ for the plug-in only."""
        a = negative_binomial_log_numerator([0, 0, 6], size=2.0)
        b = negative_binomial_log_numerator([6, 0, 0], size=2.0)
        self.assertGreater(abs(a[-1] - b[-1]), 0.05)
        a = negative_binomial_log_numerator([0, 0, 6], size=2.0, numerator="mixture")
        b = negative_binomial_log_numerator([6, 0, 0], size=2.0, numerator="mixture")
        self.assertTrue(close(a[-1], b[-1]))
        a = gamma_rate_log_numerator([0.2, 0.2, 5.0], shape=2.0)
        b = gamma_rate_log_numerator([5.0, 0.2, 0.2], shape=2.0)
        self.assertGreater(abs(a[-1] - b[-1]), 0.05)
        a = gamma_rate_log_numerator([0.2, 0.2, 5.0], shape=2.0, numerator="mixture")
        b = gamma_rate_log_numerator([5.0, 0.2, 0.2], shape=2.0, numerator="mixture")
        self.assertTrue(close(a[-1], b[-1]))

    def test_stop_index_and_anytime_p_value(self) -> None:
        """The stopping decision matches the log e-values."""
        waits = gamma_sample(40, 40, 2.0, 2.2)
        proc = gamma_rate_e_process(
            waits, shape=2.0, null_rate=1.0, alternative="greater", alpha=0.05
        )
        logs = gamma_rate_log_e_process(waits, 1.0, shape=2.0, alternative="greater")
        cut = math.log(20.0)
        first = next(n for n, v in enumerate(logs, 1) if v >= cut)
        self.assertEqual(proc.stop_index, first)
        self.assertTrue(close(proc.anytime_p_value, math.exp(-max(logs))))
        counts = nb_sample(41, 60, 3.0, 4.0)
        nb = negative_binomial_e_process(
            counts, size=3.0, null_mean=2.0, alternative="greater", alpha=0.05
        )
        nb_logs = negative_binomial_log_e_process(
            counts, 2.0, size=3.0, alternative="greater"
        )
        self.assertEqual(
            nb.stop_index, next(n for n, v in enumerate(nb_logs, 1) if v >= cut)
        )
        self.assertEqual(nb.alternative, "greater")
        self.assertTrue(nb.rejects)


class ExistingModules(unittest.TestCase):
    """Equalities with the exponential and Bernoulli processes."""

    def test_shape_one_is_the_exponential_process(self) -> None:
        """Shape 1 reproduces the exponential e-process at 1e-12."""
        waits = gamma_sample(50, 15, 1.0, 1.3)
        worst = 0.0
        for kind in KINDS:
            for side in SIDES:
                got = gamma_rate_log_e_process(
                    waits,
                    1.1,
                    shape=1.0,
                    alternative=side,
                    prior_shape=2.0,
                    prior_rate=0.5,
                    numerator=kind,
                )
                want = exponential_log_e_process(
                    waits,
                    1.1,
                    alternative=side,
                    prior_shape=2.0,
                    prior_rate=0.5,
                    numerator=kind,
                )
                for g, w in zip(got, want, strict=True):
                    worst = max(worst, abs(g - w))
        self.assertLess(worst, 1e-12)

    def test_integer_shape_is_the_exponential_process_on_pieces(self) -> None:
        """Shape 3 on block sums equals the exponential process on the pieces."""
        rng = random.Random(51)
        pieces = [rng.expovariate(1.4) for _ in range(36)]
        sums = [math.fsum(pieces[3 * j : 3 * j + 3]) for j in range(12)]
        for side in SIDES:
            got = gamma_rate_log_e_process(
                sums, 1.2, shape=3.0, alternative=side, numerator="mixture"
            )
            want = exponential_log_e_process(
                pieces, 1.2, alternative=side, numerator="mixture"
            )
            for j, g in enumerate(got):
                self.assertTrue(close(g, want[3 * j + 2], 1e-11))

    def test_size_one_is_the_bernoulli_process_on_trials(self) -> None:
        """Size 1 (mixture) equals the Bernoulli process at the block ends."""
        counts = [0, 3, 1, 0, 0, 5, 2, 1]
        mu0 = 1.5
        bits: list[float] = []
        ends: list[int] = []
        for c in counts:
            bits.extend([0.0] * c + [1.0])
            ends.append(len(bits) - 1)
        flip = {"two-sided": "two-sided", "greater": "less", "less": "greater"}
        for side in SIDES:
            got = negative_binomial_log_e_process(
                counts,
                mu0,
                size=1.0,
                alternative=side,
                prior_a=2.0,
                prior_b=1.5,
                numerator="mixture",
            )
            want = bernoulli_log_e_process(
                bits,
                1.0 / (1.0 + mu0),
                alternative=flip[side],
                prior_a=2.0,
                prior_b=1.5,
            )
            for g, i in zip(got, ends, strict=True):
                self.assertTrue(close(g, want[i], 1e-11))

    def test_size_one_plugin_with_zero_counts_is_the_bernoulli_plugin(self) -> None:
        """Counts all zero give one success per reading for both plug-ins."""
        got = negative_binomial_log_e_process(
            [0] * 8, 0.5, size=1.0, prior_a=2.0, prior_b=1.5
        )
        want = bernoulli_log_e_process([1.0] * 8, 1.0 / 1.5, prior_a=2.0, prior_b=1.5)
        for g, w in zip(got, want, strict=True):
            self.assertTrue(close(g, w, 1e-11))


class ExpectationOfTheEValue(unittest.TestCase):
    """The numerators are laws and the e-value has expectation at most one."""

    def test_negative_binomial_enumeration(self) -> None:
        """Expectation of ``E_n`` under the boundary, paths of up to 3 counts."""
        r, mu0, cap = 2.0, 1.0, 24
        p0 = r / (r + mu0)
        pmf = [math.exp(log_nb_pmf(x, r, p0)) for x in range(cap + 1)]
        self.assertGreater(math.fsum(pmf), 1.0 - 1e-10)
        # omitted mass of the beta negative binomial law beyond the cap; by
        # exchangeability each of n readings has this marginal under the mixture
        tail = 1.0 - math.fsum(
            math.exp(log_nb_predictive(x, r, 14.0, 10.0)) for x in range(cap + 1)
        )
        cases = ((1, "plugin"), (1, "mixture"), (2, "plugin"), (2, "mixture"))
        for n, kind in (*cases, (3, "mixture")):
            parts_two: list[float] = []
            parts_one: list[float] = []
            prob: list[float] = []
            for path in product(range(cap + 1), repeat=n):
                w = math.prod(pmf[x] for x in path)
                logs = [
                    negative_binomial_log_e_process(
                        list(path),
                        mu0,
                        size=r,
                        alternative=side,
                        numerator=kind,
                        prior_a=14.0,
                        prior_b=10.0,
                    )[-1]
                    for side in ("two-sided", "greater")
                ]
                parts_two.append(w * math.exp(logs[0]))
                parts_one.append(w * math.exp(logs[1]))
                prob.append(w)
            two = math.fsum(parts_two)
            one = math.fsum(parts_one)
            self.assertGreater(math.fsum(prob), 1.0 - 1e-9)
            # simple null: expectation one up to the omitted paths
            self.assertLessEqual(two, 1.0 + 1e-12)
            # the plug-in tail is geometric, the mixture tail polynomial
            floor = 1.0 - n * tail - 1e-9 if kind == "mixture" else 1.0 - 1e-7
            self.assertGreater(two, floor)
            # one-sided null: below the two-sided value, strictly below one
            self.assertLessEqual(one, two + 1e-12)
            self.assertLess(one, 1.0 - 1e-3)

    def test_gamma_quadrature(self) -> None:
        """Expectation of ``E_n`` for one and two readings by quadrature."""
        k, lam0 = 2.0, 1.0
        lo, hi = -14.0, 14.0

        def log_e(xs: list[float], side: str, kind: str) -> float:
            # a prior shape of 4 keeps the tail of the mixture law thin
            return gamma_rate_log_e_process(
                xs,
                lam0,
                shape=k,
                alternative=side,
                numerator=kind,
                prior_shape=4.0,
                prior_rate=4.0,
            )[-1]

        for kind in KINDS:
            m_two = trapezoid_log(
                lambda x, kind=kind: math.exp(
                    log_gamma_density(x, k, lam0) + log_e([x], "two-sided", kind)
                ),
                lo,
                hi,
                0.01,
            )
            m_one = trapezoid_log(
                lambda x, kind=kind: math.exp(
                    log_gamma_density(x, k, lam0) + log_e([x], "greater", kind)
                ),
                lo,
                hi,
                0.01,
            )
            self.assertAlmostEqual(m_two, 1.0, places=6)
            self.assertLess(m_one, m_two - 1e-3)
            self.assertGreater(m_one, 0.5)

            # two readings: the numerator has total mass one under the null
            step = 0.2
            lo2 = lo / 2
            size = int(-lo2 / step * 2) + 1
            xs = [math.exp(lo2 + j * step) for j in range(size)]
            tot = 0.0
            tot_one = 0.0
            for i, x1 in enumerate(xs):
                for j, x2 in enumerate(xs):
                    wgt = (
                        (0.5 if i in (0, size - 1) else 1.0)
                        * (0.5 if j in (0, size - 1) else 1.0)
                        * x1
                        * x2
                        * step
                        * step
                    )
                    logf = log_gamma_density(x1, k, lam0) + log_gamma_density(
                        x2, k, lam0
                    )
                    tot += wgt * math.exp(logf + log_e([x1, x2], "two-sided", kind))
                    tot_one += wgt * math.exp(logf + log_e([x1, x2], "greater", kind))
            self.assertAlmostEqual(tot, 1.0, places=3)
            self.assertLess(tot_one, tot - 1e-3)


class SimulationValidityAndPower(unittest.TestCase):
    """Seeded type I error, power and the stopping-time table."""

    def check_boundary(
        self,
        model: str,
        known: float,
        truth: float,
        null: float,
        side: str,
        kinds: tuple[str, ...] = ("plugin",),
    ) -> None:
        """Assert the crossing rate is at most alpha plus 4 MCSE."""
        for kind in kinds:
            study = simulate_gamma_nb_study(
                model,
                known,
                truth,
                null,
                BOUNDARY_HORIZON,
                alternative=side,
                alpha=0.1,
                replications=BOUNDARY_REPS,
                seed=17,
                numerator=kind,
            )
            # Monte Carlo error at the bound alpha, the scale under the null
            mcse = math.sqrt(0.1 * 0.9 / BOUNDARY_REPS)
            self.assertLessEqual(study.rejection_rate, 0.1 + 4.0 * mcse)

    def test_gamma_type_one_error(self) -> None:
        """At the boundary and inside the null of both one-sided nulls."""
        self.check_boundary("gamma", 2.5, 1.0, 1.0, "greater", KINDS)
        self.check_boundary("gamma", 2.5, 1.0, 1.0, "less")
        self.check_boundary("gamma", 2.5, 1.0, 1.0, "two-sided")
        self.check_boundary("gamma", 0.6, 0.8, 1.0, "greater")

    def test_negative_binomial_type_one_error(self) -> None:
        """At the boundary and inside the null of both one-sided nulls."""
        self.check_boundary("negative-binomial", 2.0, 3.0, 3.0, "greater", KINDS)
        self.check_boundary("negative-binomial", 2.0, 3.0, 3.0, "less")
        self.check_boundary("negative-binomial", 2.0, 3.0, 3.0, "two-sided")
        self.check_boundary("negative-binomial", 0.7, 2.0, 3.0, "greater")

    def test_power_and_stopping_time_table(self) -> None:
        """Power against the stated alternatives and a monotone table."""
        for model, (known, truth, null) in (
            ("gamma", GAMMA_POWER),
            ("negative-binomial", NB_POWER),
        ):
            study = simulate_gamma_nb_study(
                model,
                known,
                truth,
                null,
                POWER_HORIZON,
                alpha=0.05,
                replications=POWER_REPS,
                seed=23,
            )
            self.assertGreater(study.rejection_rate, 0.9)
            self.assertEqual(study.checkpoints[-1], POWER_HORIZON)
            self.assertEqual(
                list(study.cumulative_rejection),
                sorted(study.cumulative_rejection),
            )
            self.assertAlmostEqual(
                study.cumulative_rejection[-1], study.rejection_rate, places=12
            )
            self.assertEqual(list(study.stop_quantiles), sorted(study.stop_quantiles))
            self.assertLess(study.stop_quantiles[0], study.stop_quantiles[-1])
            self.assertLess(1.0, study.mean_stop)
            self.assertLess(study.mean_stop, POWER_HORIZON)
            # the wrong direction cannot reject on the same data
            wrong = simulate_gamma_nb_study(
                model,
                known,
                truth,
                null,
                POWER_HORIZON,
                alternative="less",
                alpha=0.05,
                replications=200,
                seed=23,
            )
            mcse = math.sqrt(0.05 * 0.95 / 200)
            self.assertLessEqual(wrong.rejection_rate, 0.05 + 4.0 * mcse)

    def replicate(
        self, model: str, known: float, truth: float, null: float, side: str
    ) -> None:
        """Recompute a study from separately coded draws and products."""
        horizon, reps, seed, alpha = 40, 60, 5, 0.05
        marks = (5, 10, 20, 40)
        levels = (0.1, 0.5, 0.9)
        study = simulate_gamma_nb_study(
            model,
            known,
            truth,
            null,
            horizon,
            alternative=side,
            alpha=alpha,
            replications=reps,
            seed=seed,
            checkpoints=marks,
            levels=levels,
        )
        rng = random.Random(seed)
        cut = math.log(1.0 / alpha)
        stops: list[int | None] = []
        for _ in range(reps):
            if model == "gamma":
                x = [rng.gammavariate(known, 1.0 / truth) for _ in range(horizon)]
                logs = direct_gamma(x, known, null, side, 1.0, 1.0, False)
            else:
                p = known / (known + truth)
                counts: list[int] = []
                for _ in range(horizon):
                    u = rng.random()
                    cdf = 0.0
                    c = 0
                    while True:
                        cdf += math.exp(log_nb_pmf(c, known, p))
                        if cdf >= u or c > 100000:
                            break
                        c += 1
                    counts.append(c)
                logs = direct_nb(counts, known, null, side, 1.0, 1.0, False)
            stops.append(next((j for j, v in enumerate(logs, 1) if v >= cut), None))
        hits = sorted(s for s in stops if s is not None)
        self.assertGreater(len(hits), 0)
        self.assertEqual(study.rejection_rate, len(hits) / reps)
        self.assertTrue(close(study.mean_stop, math.fsum(hits) / len(hits)))
        for c, got in zip(marks, study.cumulative_rejection, strict=True):
            self.assertEqual(got, sum(1 for s in hits if s <= c) / reps)
        for level, got in zip(levels, study.stop_quantiles, strict=True):
            need = math.ceil(level * reps - 1e-9)
            want = float(hits[need - 1]) if need <= len(hits) else math.nan
            if math.isnan(want):
                self.assertTrue(math.isnan(got))
            else:
                self.assertEqual(got, want)

    def test_gamma_study_against_separate_stream(self) -> None:
        """The gamma study equals a recomputation from the same draws."""
        self.replicate("gamma", 2.0, 2.0, 1.0, "greater")
        self.replicate("gamma", 0.8, 0.5, 1.0, "less")

    def test_negative_binomial_study_against_separate_stream(self) -> None:
        """The negative binomial study equals a recomputation from the same draws."""
        self.replicate("negative-binomial", 2.0, 5.0, 2.0, "greater")
        self.replicate("negative-binomial", 1.5, 0.6, 3.0, "less")


class SamplerAndEdgeCases(unittest.TestCase):
    """The negative binomial sampler and extreme arguments."""

    def test_sampler_distribution(self) -> None:
        """Mean and binned chi-square of 20000 draws against the pmf."""
        for r, mu, seed in ((2.0, 3.0, 71), (0.7, 2.0, 72)):
            p = r / (r + mu)
            rng = random.Random(seed)
            n = 20000
            draws = [
                _nb_draw(rng, r, mu / (r + mu), -r * math.log1p(mu / r))
                for _ in range(n)
            ]
            mean = math.fsum(draws) / n
            mcse = math.sqrt((mu + mu * mu / r) / n)
            self.assertLess(abs(mean - mu), 4.0 * mcse)
            probs: list[float] = []
            while sum(probs) < 1.0 - 1e-3 and len(probs) < 60:
                probs.append(math.exp(log_nb_pmf(len(probs), r, p)))
            edge = len(probs)
            probs.append(1.0 - math.fsum(probs))
            counts = [0] * len(probs)
            for d in draws:
                counts[min(d, edge)] += 1
            stat = math.fsum(
                (c - n * q) ** 2 / (n * q)
                for c, q in zip(counts, probs, strict=True)
                if n * q >= 5.0
            )
            df = sum(1 for q in probs if n * q >= 5.0) - 1
            self.assertLessEqual(abs(stat - df), 4.0 * math.sqrt(2.0 * df))

    def test_sampler_fails_fast_when_mass_is_lost(self) -> None:
        """A start probability that is too small raises instead of spinning."""
        r, mu = 2.0, 3.0
        rng = random.Random(1)
        lost = -r * math.log1p(mu / r) + math.log(0.5)
        with self.assertRaises(RuntimeError):
            for _ in range(200):
                _nb_draw(rng, r, mu / (r + mu), lost)

    def test_small_gamma_shape_study_runs(self) -> None:
        """A shape of 0.01 underflows some draws to zero and still runs."""
        study = simulate_gamma_nb_study(
            "gamma", 0.01, 0.5, 1.0, 50, replications=1000, seed=1
        )
        self.assertTrue(0.0 <= study.rejection_rate <= 1.0)
        self.assertEqual(study.replications, 1000)

    def test_huge_size_stays_finite_and_is_stable(self) -> None:
        """A size of 1e17 gives finite values that agree with 1e14."""
        counts = [1, 0, 2]
        for side in SIDES:
            got = [
                negative_binomial_log_e_process(
                    counts,
                    2.0,
                    size=r,
                    alternative=side,
                    prior_a=r,
                    prior_b=1.0,
                )
                for r in (1e17, 1e14)
            ]
            for a, b in zip(got[0], got[1], strict=True):
                self.assertTrue(math.isfinite(a))
                self.assertLess(abs(a - b), 1e-9)
            plain = negative_binomial_log_e_process(
                counts, 2.0, size=1e17, alternative=side
            )
            self.assertTrue(all(math.isfinite(v) for v in plain))
        with self.assertRaises(ValueError):
            negative_binomial_log_e_process(counts, 2.0, size=1e17, numerator="mixture")

    def test_plugin_numerator_against_decimal(self) -> None:
        """The plug-in numerator equals a 60-digit sum at extreme priors."""
        getcontext().prec = 60
        counts = [3, 0, 5, 2]
        r = 2.0
        for a, b in ((1e-8, 1.0), (1e-8, 1e4), (1e-12, 1e4), (1e-4, 1e4)):
            got = negative_binomial_log_numerator(counts, size=r, prior_a=a, prior_b=b)
            total = Decimal(0)
            running = 0
            want: list[float] = []
            for i, x in enumerate(counts):
                succ = Decimal(a) + Decimal(r) * i
                fail = Decimal(b) + running
                whole = succ + fail
                total += Decimal(r) * (succ / whole).ln()
                total += Decimal(x) * (fail / whole).ln()
                running += x
                want.append(float(total))
            for g, w in zip(got, want, strict=True):
                self.assertLessEqual(abs(g - w), 1e-12 * max(1.0, abs(w)))

    def test_less_alternative_with_underflowing_reading(self) -> None:
        """A first reading near the smallest float no longer overflows k / T."""
        got = gamma_rate_log_e_process(
            [5e-311, 1.0], 1.0, shape=0.01, alternative="less"
        )
        self.assertTrue(all(math.isfinite(v) for v in got))
        # the log form agrees with the direct form where both are finite
        direct = gamma_rate_log_e_process(
            [1e-300, 1.0], 1.0, shape=0.01, alternative="less"
        )
        q = 0.01 / 1e-300
        num = gamma_rate_log_numerator([1e-300], shape=0.01)[0]
        want = num - (0.01 * math.log(q) - q * 1e-300)
        self.assertTrue(close(direct[0], want, 1e-12))
        study = simulate_gamma_nb_study(
            "gamma", 0.01, 1.0, 1.0, 50, alternative="less", replications=1000, seed=1
        )
        self.assertEqual(study.replications, 1000)

    def test_study_sampler_at_huge_size(self) -> None:
        """Draws at size 1e17 have the mean 3 and the study matches size 1e6."""
        r, mu, n = 1e17, 3.0, 20000
        rng = random.Random(81)
        draws = [
            _nb_draw(rng, r, mu / (r + mu), -r * math.log1p(mu / r)) for _ in range(n)
        ]
        mean = math.fsum(draws) / n
        self.assertLess(abs(mean - mu), 4.0 * math.sqrt(mu / n))
        rates = []
        for size in (1e6, 1e17):
            study = simulate_gamma_nb_study(
                "negative-binomial",
                size,
                3.0,
                2.0,
                60,
                replications=200,
                seed=5,
                prior_a=size,
                prior_b=1.0,
            )
            rates.append(study.rejection_rate)
        self.assertLess(abs(rates[0] - rates[1]), 0.05)
        self.assertGreater(rates[1], 0.3)

    def test_tiny_negative_binomial_size_is_refused(self) -> None:
        """A size below 0.01 is refused by the study with a ValueError."""
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study("negative-binomial", 1e-3, 5.0, 4.0, 20)

    def test_huge_shape_is_refused(self) -> None:
        """A shape whose product with the readings overflows is refused."""
        with self.assertRaises(ValueError):
            gamma_rate_log_e_process([1.0, 2.0], 1.0, shape=1e308)
        with self.assertRaises(ValueError):
            gamma_rate_log_numerator([1.0, 2.0], shape=1e308)


class Refusals(unittest.TestCase):
    """Invalid arguments are refused."""

    def test_gamma_refusals(self) -> None:
        """Readings, shape, null, level, prior and options are validated."""
        ok = [0.5, 1.5]
        nan = math.nan
        inf = math.inf
        bad_waits: list[list[float]] = [
            [],
            [0.0, 1.0],
            [-1.0],
            [nan],
            [inf],
            [1.0, nan],
        ]
        for w in bad_waits:
            with self.assertRaises(ValueError):
                gamma_rate_log_e_process(w, 1.0, shape=2.0)
            with self.assertRaises(ValueError):
                gamma_rate_log_numerator(w, shape=2.0)
        for shape in (0.0, -1.0, nan, inf):
            with self.assertRaises(ValueError):
                gamma_rate_log_e_process(ok, 1.0, shape=shape)
            with self.assertRaises(ValueError):
                gamma_rate_log_numerator(ok, shape=shape)
        for null in (0.0, -1.0, nan, inf):
            with self.assertRaises(ValueError):
                gamma_rate_log_e_process(ok, null, shape=2.0)
        for alpha in (0.0, 1.0, nan):
            with self.assertRaises(ValueError):
                gamma_rate_e_process(ok, shape=2.0, null_rate=1.0, alpha=alpha)
        for prior in (0.0, nan, -1.0):
            with self.assertRaises(ValueError):
                gamma_rate_log_e_process(ok, 1.0, shape=2.0, prior_shape=prior)
            with self.assertRaises(ValueError):
                gamma_rate_log_e_process(ok, 1.0, shape=2.0, prior_rate=prior)
        with self.assertRaises(ValueError):
            gamma_rate_log_e_process(ok, 1.0, shape=2.0, alternative="up")
        with self.assertRaises(ValueError):
            gamma_rate_log_e_process(ok, 1.0, shape=2.0, numerator="grid")

    def test_negative_binomial_refusals(self) -> None:
        """Counts, size, null, level, prior and options are validated."""
        ok = [0, 3, 1]
        nan = math.nan
        inf = math.inf
        bad_counts: list[list[float]] = [[], [-1], [1.5], [nan], [inf], [2, nan]]
        for c in bad_counts:
            with self.assertRaises(ValueError):
                negative_binomial_log_e_process(c, 1.0, size=2.0)
            with self.assertRaises(ValueError):
                negative_binomial_log_numerator(c, size=2.0)
        for size in (0.0, -1.0, nan, inf):
            with self.assertRaises(ValueError):
                negative_binomial_log_e_process(ok, 1.0, size=size)
            with self.assertRaises(ValueError):
                negative_binomial_log_numerator(ok, size=size)
        for null in (0.0, -1.0, nan, inf):
            with self.assertRaises(ValueError):
                negative_binomial_log_e_process(ok, null, size=2.0)
        for alpha in (0.0, 1.0, nan):
            with self.assertRaises(ValueError):
                negative_binomial_e_process(ok, size=2.0, null_mean=1.0, alpha=alpha)
        for prior in (0.0, nan, -1.0):
            with self.assertRaises(ValueError):
                negative_binomial_log_e_process(ok, 1.0, size=2.0, prior_a=prior)
            with self.assertRaises(ValueError):
                negative_binomial_log_e_process(ok, 1.0, size=2.0, prior_b=prior)
        with self.assertRaises(ValueError):
            negative_binomial_log_e_process(ok, 1.0, size=2.0, alternative="up")
        with self.assertRaises(ValueError):
            negative_binomial_log_e_process(ok, 1.0, size=2.0, numerator="grid")

    def test_study_refusals(self) -> None:
        """Study arguments are validated."""
        nan = math.nan
        base = ("gamma", 2.0, 1.5, 1.0, 20)
        simulate_gamma_nb_study(*base, replications=10)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study("poisson", 2.0, 1.5, 1.0, 20)
        for idx in (1, 2, 3):
            for bad in (0.0, -1.0, nan, math.inf):
                args = list(base)
                args[idx] = bad
                with self.assertRaises(ValueError):
                    simulate_gamma_nb_study(*args, replications=10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study("gamma", 2.0, 1.5, 1.0, 1)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, replications=9)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, replications=2_000_000)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, alpha=nan)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, prior_a=nan)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, prior_b=0.0)
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, checkpoints=[5, 4])
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, checkpoints=[5, 21])
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, levels=[0.5, 0.2])
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study(*base, levels=[0.5, 1.5])
        with self.assertRaises(ValueError):
            simulate_gamma_nb_study("negative-binomial", 2.0, 600.0, 1.0, 20)


if __name__ == "__main__":
    unittest.main()
