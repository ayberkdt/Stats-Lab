"""Tests for Wald sequential tests, exact operating curves and futility plans.

Every expected number comes from the NIST/SEMATECH handbook page on
sequential sampling plans (printed constants and table, oracle name
``NIST-PMC26``; it is not in the fixture catalogue of the measurement
roadmap, so the name carries no ``FX-`` prefix) or from a formula recomputed
here by a different route: enumeration of all item sequences, a fine
composite Simpson integral, the identity ``E[exp(h Z)] = 1`` and seeded
simulation. Printed values are compared within half a unit of the last
printed digit; analytic values at relative 1e-12 or the stated tolerance;
simulations are independent checks within four standard errors, with fixed
seeds, never expected values.

References:
    [REF-NIST-SEMATECH-SEQUENTIAL], [REF-LAN-DEMETS-1983].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    binomial_sequential_decide,
    binomial_sequential_exact,
    binomial_sequential_plan,
    binomial_wald_approximation,
    conditional_power,
    conditional_power_futility_boundaries,
    futility_boundaries,
    group_sequential_operating_characteristics,
    normal_sequential_decide,
    normal_sequential_exact,
    normal_sequential_plan,
    normal_wald_approximation,
    one_sided_futility_plan,
    sequential_plan_table,
)

N01 = NormalDist()

# NIST/SEMATECH e-Handbook 6.2.6, printed table for n = 1..26 (x = impossible),
# read from the text extraction: rows of (n, accept, reject) in two columns.
PRINTED_TABLE: dict[int, tuple[int | None, int | None]] = {
    **{1: (None, None)},
    **{n: (None, 2) for n in range(2, 20)},
    **{n: (None, 3) for n in range(20, 24)},
    **{n: (0, 3) for n in range(24, 27)},
}


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


class NistPlanTests(StoredValueMixin):
    """The printed NIST example: p1 = 0.01, p2 = 0.10, alpha = 0.05, beta = 0.10."""

    def setUp(self) -> None:
        """Build the printed plan.

        References:
            [REF-NIST-SEMATECH-SEQUENTIAL]. No mathematical equation is
            evaluated.

        """
        self.plan = binomial_sequential_plan(0.01, 0.10, 0.05, 0.10)

    def test_nist_pmc26_constants(self) -> None:
        """k, h1, h2 and s equal the printed formulas; lines equal the print."""
        p1, p2, a, b = 0.01, 0.10, 0.05, 0.10
        k = math.log(p2 * (1 - p1) / (p1 * (1 - p2)))
        self.assertAlmostEqual(self.plan.k / k, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            self.plan.h1 / (math.log((1 - a) / b) / k), 1.0, delta=1e-12
        )
        self.assertAlmostEqual(
            self.plan.h2 / (math.log((1 - b) / a) / k), 1.0, delta=1e-12
        )
        self.assertAlmostEqual(
            self.plan.s / (math.log((1 - p1) / (1 - p2)) / k), 1.0, delta=1e-12
        )
        self.assertStored(self.plan.h1, "0.939")
        self.assertStored(self.plan.h2, "1.205")
        self.assertStored(self.plan.s, "0.04")

    def test_nist_pmc26_table(self) -> None:
        """The table for n = 1..26 equals the printed one."""
        rows = sequential_plan_table(self.plan, 26)
        self.assertEqual(len(rows), 26)
        for row in rows:
            self.assertEqual(
                (row.accept, row.reject), PRINTED_TABLE[row.n], msg=f"n = {row.n}"
            )

    def test_nist_pmc26_table_from_printed_rounded_lines(self) -> None:
        """The printed rounded lines give the same integers (independent route)."""
        for n in range(1, 27):
            acc = math.floor(-0.939 + 0.04 * n)
            rej = math.ceil(1.205 + 0.04 * n)
            want_a, want_r = PRINTED_TABLE[n]
            self.assertEqual(acc if acc >= 0 else None, want_a, msg=f"n = {n}")
            self.assertEqual(rej if rej <= n else None, want_r, msg=f"n = {n}")

    def test_nist_pmc26_text_values(self) -> None:
        """Per the text, n = 1 gives -1 and 2 and n = 24 gives 0 and 3."""
        self.assertEqual(math.floor(self.plan.accept_line(1)), -1)
        self.assertEqual(math.ceil(self.plan.reject_line(1)), 2)
        self.assertEqual(self.plan.accept_number(24), 0)
        self.assertEqual(self.plan.reject_number(24), 3)

    def test_table_range_and_errors(self) -> None:
        """A table can start later; bad ranges and bad inputs are refused."""
        rows = sequential_plan_table(self.plan, 26, 20)
        self.assertEqual([r.n for r in rows], list(range(20, 27)))
        with self.assertRaises(ValueError):
            sequential_plan_table(self.plan, 5, 6)
        with self.assertRaises(ValueError):
            binomial_sequential_plan(0.1, 0.05, 0.05, 0.1)
        with self.assertRaises(ValueError):
            binomial_sequential_plan(0.01, 0.1, 0.6, 0.5)
        with self.assertRaises(ValueError):
            binomial_sequential_plan(0.0, 0.1, 0.05, 0.1)

    def test_decide_follows_the_table(self) -> None:
        """All good items accept at n = 24; two early defectives reject at 2."""
        good = [0] * 40
        res = binomial_sequential_decide(self.plan, good)
        self.assertEqual((res.decision, res.n, res.truncated), ("accept", 24, False))
        res = binomial_sequential_decide(self.plan, [1, 1, 0, 0])
        self.assertEqual((res.decision, res.n), ("reject", 2))
        res = binomial_sequential_decide(self.plan, [0] * 10)
        self.assertEqual((res.decision, res.n), ("continue", 10))
        res = binomial_sequential_decide(self.plan, [0, 1, 0, 0, 0, 0], truncation=6)
        self.assertEqual((res.decision, res.n, res.truncated), ("reject", 6, True))
        with self.assertRaises(ValueError):
            binomial_sequential_decide(self.plan, [0, 2])


class BinomialExactTests(unittest.TestCase):
    """Exact outcome law of the truncated binomial test."""

    def setUp(self) -> None:
        """Build the printed plan.

        References:
            [REF-NIST-SEMATECH-SEQUENTIAL]. No mathematical equation is
            evaluated.

        """
        self.plan = binomial_sequential_plan(0.01, 0.10, 0.05, 0.10)

    def test_enumeration_of_all_sequences(self) -> None:
        """Dynamic programming equals the sum over all 2^n item sequences."""
        n_max = 14
        for p in (0.1, 0.3, 0.55):
            acc = rej = asn = 0.0
            for seq in itertools.product((0, 1), repeat=n_max):
                weight = p ** sum(seq) * (1 - p) ** (n_max - sum(seq))
                res = binomial_sequential_decide(self.plan, seq, truncation=n_max)
                asn += weight * res.n
                if res.decision == "accept":
                    acc += weight
                else:
                    rej += weight
            out = binomial_sequential_exact(self.plan, p, n_max)
            self.assertAlmostEqual(out.p_accept, acc, delta=1e-12)
            self.assertAlmostEqual(out.p_reject, rej, delta=1e-12)
            self.assertAlmostEqual(out.expected_sample_size, asn, delta=1e-11)
            self.assertAlmostEqual(out.p_accept + out.p_reject, 1.0, delta=1e-12)

    def test_exact_error_rates_below_nominal(self) -> None:
        """Truncated at 3 x 52 = 156 (rule of thumb), the exact errors are below."""
        at_p1 = binomial_sequential_exact(self.plan, 0.01, 156)
        at_p2 = binomial_sequential_exact(self.plan, 0.10, 156)
        self.assertAlmostEqual(at_p1.p_reject, 0.0220557, delta=5e-8)
        self.assertAlmostEqual(at_p2.p_accept, 0.0996376, delta=5e-8)
        self.assertLess(at_p1.p_reject, self.plan.alpha)
        self.assertLess(at_p2.p_accept, self.plan.beta)
        self.assertLess(at_p1.undecided_before_truncation, 2e-4)

    def test_likelihood_ratio_bounds_on_boundary_exits(self) -> None:
        """A P0(reject at boundary) <= P1(...) and P1(accept) <= B P0(accept)."""
        big_a = math.exp(self.plan.log_upper)
        big_b = math.exp(self.plan.log_lower)
        low = binomial_sequential_exact(self.plan, 0.01, 156)
        high = binomial_sequential_exact(self.plan, 0.10, 156)
        self.assertLessEqual(big_a * low.reject_at_boundary, high.reject_at_boundary)
        self.assertLessEqual(high.accept_at_boundary, big_b * low.accept_at_boundary)
        # and the classical consequences for the boundary exits
        self.assertLessEqual(low.reject_at_boundary, self.plan.alpha / 0.9)
        self.assertLessEqual(high.accept_at_boundary, self.plan.beta / 0.95)

    def test_simulation_agrees_with_exact(self) -> None:
        """Seeded simulation of accept share and ASN within four MCSE."""
        for p in (0.01, 0.04, 0.10):
            out = binomial_sequential_exact(self.plan, p, 156)
            rng = random.Random(20261203 + int(1000 * p))
            reps = 8000
            accepts = 0
            sizes = []
            for _ in range(reps):
                draws = [1 if rng.random() < p else 0 for _ in range(156)]
                res = binomial_sequential_decide(self.plan, draws, truncation=156)
                accepts += res.decision == "accept"
                sizes.append(res.n)
            share = accepts / reps
            mcse = math.sqrt(out.p_accept * (1 - out.p_accept) / reps)
            self.assertLess(abs(share - out.p_accept), 4 * mcse + 1e-12)
            mean = sum(sizes) / reps
            var = sum((x - mean) ** 2 for x in sizes) / (reps - 1)
            self.assertLess(
                abs(mean - out.expected_sample_size), 4 * math.sqrt(var / reps)
            )

    def test_invalid_arguments(self) -> None:
        """Rates outside (0, 1) and a zero truncation are refused."""
        with self.assertRaises(ValueError):
            binomial_sequential_exact(self.plan, 0.0, 10)
        with self.assertRaises(ValueError):
            binomial_sequential_exact(self.plan, 0.1, 0)


class BinomialWaldTests(unittest.TestCase):
    """Wald's approximations for the binomial plan."""

    def setUp(self) -> None:
        """Build the printed plan.

        References:
            [REF-NIST-SEMATECH-SEQUENTIAL]. No mathematical equation is
            evaluated.

        """
        self.plan = binomial_sequential_plan(0.01, 0.10, 0.05, 0.10)

    def test_identity_root(self) -> None:
        """The root h satisfies p a^h + (1 - p) b^h = 1 at 1e-10."""
        a = self.plan.p2 / self.plan.p1
        b = (1 - self.plan.p2) / (1 - self.plan.p1)
        for p in (0.002, 0.01, 0.03, 0.08, 0.1, 0.3, 0.7):
            res = binomial_wald_approximation(self.plan, p)
            value = p * a**res.h + (1 - p) * b**res.h
            self.assertAlmostEqual(value, 1.0, delta=1e-10, msg=f"p = {p}")

    def test_hypotheses_give_nominal_levels(self) -> None:
        """At p1 and p2 the approximate OC is 1 - alpha and beta (h = +-1)."""
        low = binomial_wald_approximation(self.plan, 0.01)
        high = binomial_wald_approximation(self.plan, 0.10)
        self.assertAlmostEqual(low.h, 1.0, delta=1e-9)
        self.assertAlmostEqual(high.h, -1.0, delta=1e-9)
        self.assertAlmostEqual(low.p_accept, 0.95, delta=1e-9)
        self.assertAlmostEqual(high.p_accept, 0.10, delta=1e-9)

    def test_limit_at_the_slope(self) -> None:
        """The curves are continuous at p = s, where h = 0."""
        s = self.plan.s
        at = binomial_wald_approximation(self.plan, s)
        near = binomial_wald_approximation(self.plan, s * (1 + 1e-6))
        self.assertEqual(at.h, 0.0)
        self.assertAlmostEqual(at.p_accept, near.p_accept, delta=1e-5)
        self.assertAlmostEqual(
            at.expected_sample_size / near.expected_sample_size, 1.0, delta=1e-4
        )
        la, lb = self.plan.log_upper, self.plan.log_lower
        self.assertAlmostEqual(at.p_accept, la / (la - lb), delta=1e-12)

    def test_oc_is_decreasing(self) -> None:
        """The approximate acceptance probability falls as p grows."""
        values = [
            binomial_wald_approximation(self.plan, p).p_accept
            for p in (0.005, 0.01, 0.02, 0.04, 0.08, 0.1, 0.2)
        ]
        self.assertTrue(all(x > y for x, y in zip(values, values[1:], strict=False)))

    def test_approximation_against_exact(self) -> None:
        """Approximate and exact curves agree to the stated, reported tolerance.

        Numbers (truncation 156): at p = 0.01 approximate OC 0.95000 against
        exact 0.97794 and ASN 27.96 against 30.21; at p = 0.10 OC 0.10000
        against 0.09964 and ASN 16.45 against 22.37; at p = 0.04 OC 0.5587
        against 0.6156 and ASN 29.61 against 38.79. The approximation ignores
        the overshoot, so its ASN is too small.
        """
        for p, oc_tol, asn_tol in (
            (0.01, 0.03, 0.09),
            (0.10, 0.01, 0.30),
            (0.04, 0.07, 0.25),
        ):
            exact = binomial_sequential_exact(self.plan, p, 156)
            approx = binomial_wald_approximation(self.plan, p)
            self.assertLess(abs(approx.p_accept - exact.p_accept), oc_tol)
            self.assertLess(approx.expected_sample_size, exact.expected_sample_size)
            self.assertLess(
                1 - approx.expected_sample_size / exact.expected_sample_size, asn_tol
            )


class NormalPlanTests(unittest.TestCase):
    """Wald test for a normal mean with known variance."""

    def setUp(self) -> None:
        """Build a plan with a standardized shift of 0.75.

        References:
            [EQ-MEAS-PLAN-042]. No mathematical equation is evaluated.

        """
        self.plan = normal_sequential_plan(10.0, 11.5, 2.0, 0.05, 0.10)

    def test_limits(self) -> None:
        """The limits log A and log B equal the definitions."""
        self.assertAlmostEqual(self.plan.log_upper, math.log(0.9 / 0.05), delta=1e-14)
        self.assertAlmostEqual(self.plan.log_lower, math.log(0.1 / 0.95), delta=1e-14)

    def test_identity_root(self) -> None:
        """The root h satisfies E exp(h Z) = exp(h m + h^2 v / 2) = 1 at 1e-12."""
        v = self.plan.increment_variance()
        for mu in (9.0, 10.0, 10.5, 10.75, 11.0, 11.5, 13.0):
            res = normal_wald_approximation(self.plan, mu)
            m = self.plan.increment_mean(mu)
            self.assertAlmostEqual(res.h * m + 0.5 * res.h**2 * v, 0.0, delta=1e-12)

    def test_hypotheses_give_nominal_levels(self) -> None:
        """At mu0 and mu1 the approximate OC is 1 - alpha and beta."""
        low = normal_wald_approximation(self.plan, 10.0)
        high = normal_wald_approximation(self.plan, 11.5)
        self.assertAlmostEqual(low.h, 1.0, delta=1e-12)
        self.assertAlmostEqual(high.h, -1.0, delta=1e-12)
        self.assertAlmostEqual(low.p_accept, 0.95, delta=1e-12)
        self.assertAlmostEqual(high.p_accept, 0.10, delta=1e-12)

    def test_asn_at_midpoint(self) -> None:
        """At the midpoint ASN is -log A log B over the second moment."""
        res = normal_wald_approximation(self.plan, 10.75)
        want = -self.plan.log_upper * self.plan.log_lower / (1.5 / 2.0) ** 2
        self.assertEqual(res.h, 0.0)
        self.assertAlmostEqual(res.expected_sample_size / want, 1.0, delta=1e-12)

    def test_exact_first_steps_by_simpson(self) -> None:
        """P(accept at step 2) equals a fine Simpson integral (independent)."""
        plan = normal_sequential_plan(0.0, 1.0, 1.0, 0.05, 0.10)
        mu = 0.3
        lo, hi = plan.log_lower, plan.log_upper
        m = plan.increment_mean(mu)
        sd = math.sqrt(plan.increment_variance())

        def integrand(x: float) -> float:
            """Return the density of S_1 times P(S_2 <= log B | S_1 = x).

            Args:
                x: Value of the first score.

            Returns:
                The integrand.

            References:
                [EQ-MEAS-PLAN-043].

            """
            return N01.pdf((x - m) / sd) / sd * N01.cdf((lo - x - m) / sd)

        count = 4000
        step = (hi - lo) / count
        total = integrand(lo) + integrand(hi)
        for i in range(1, count):
            total += (4 if i % 2 else 2) * integrand(lo + i * step)
        step2 = total * step / 3.0
        one = N01.cdf((lo - m) / sd)
        two = normal_sequential_exact(plan, mu, 2)
        self.assertAlmostEqual(two.accept_at_boundary - one, step2, delta=1e-12)

    def test_exact_one_reading(self) -> None:
        """With truncation 1 the outcome is a set of normal cdf values."""
        mu = 0.2
        plan = normal_sequential_plan(0.0, 1.0, 1.0, 0.05, 0.10)
        out = normal_sequential_exact(plan, mu, 1)
        m = plan.increment_mean(mu)
        sd = 1.0
        mid = 0.5 * (plan.log_lower + plan.log_upper)
        self.assertAlmostEqual(
            out.accept_at_boundary, N01.cdf((plan.log_lower - m) / sd), delta=1e-14
        )
        self.assertAlmostEqual(
            out.reject_at_boundary, 1 - N01.cdf((plan.log_upper - m) / sd), delta=1e-14
        )
        self.assertAlmostEqual(
            out.accept_at_truncation,
            N01.cdf((mid - m) / sd) - N01.cdf((plan.log_lower - m) / sd),
            delta=1e-14,
        )
        self.assertAlmostEqual(out.p_accept + out.p_reject, 1.0, delta=1e-14)
        self.assertEqual(out.expected_sample_size, 1.0)

    def test_exact_panel_doubling(self) -> None:
        """Doubling the quadrature panels changes nothing beyond 1e-9."""
        for mu in (10.0, 10.75):
            base = normal_sequential_exact(self.plan, mu, 40)
            fine = normal_sequential_exact(self.plan, mu, 40, panels=24)
            self.assertAlmostEqual(base.p_accept, fine.p_accept, delta=1e-9)
            self.assertAlmostEqual(
                base.expected_sample_size, fine.expected_sample_size, delta=1e-8
            )
            self.assertAlmostEqual(base.p_accept + base.p_reject, 1.0, delta=1e-9)

    def test_exact_error_rates_and_bounds(self) -> None:
        """Exact error rates are below nominal; likelihood-ratio bounds hold.

        Numbers (standardized shift 1, truncation 100): reject share at mu0
        0.029341 against 0.05 and accept share at mu1 0.057310 against 0.10.
        """
        plan = normal_sequential_plan(0.0, 1.0, 1.0, 0.05, 0.10)
        low = normal_sequential_exact(plan, 0.0, 100)
        high = normal_sequential_exact(plan, 1.0, 100)
        self.assertAlmostEqual(low.p_reject, 0.029341, delta=5e-7)
        self.assertAlmostEqual(high.p_accept, 0.057310, delta=5e-7)
        self.assertLess(low.p_reject, plan.alpha)
        self.assertLess(high.p_accept, plan.beta)
        big_a = math.exp(plan.log_upper)
        big_b = math.exp(plan.log_lower)
        self.assertLessEqual(big_a * low.reject_at_boundary, high.reject_at_boundary)
        self.assertLessEqual(high.accept_at_boundary, big_b * low.accept_at_boundary)

    def test_exact_against_simulation(self) -> None:
        """Seeded simulation of accept share and ASN within four MCSE."""
        n_max = 60
        for mu in (10.0, 11.5):
            out = normal_sequential_exact(self.plan, mu, n_max)
            rng = random.Random(7120 + int(10 * mu))
            reps = 8000
            accepts = 0
            sizes = []
            for _ in range(reps):
                data = [rng.gauss(mu, 2.0) for _ in range(n_max)]
                res = normal_sequential_decide(self.plan, data, truncation=n_max)
                accepts += res.decision == "accept"
                sizes.append(res.n)
            share = accepts / reps
            mcse = math.sqrt(out.p_accept * (1 - out.p_accept) / reps)
            self.assertLess(abs(share - out.p_accept), 4 * mcse)
            mean = sum(sizes) / reps
            var = sum((x - mean) ** 2 for x in sizes) / (reps - 1)
            self.assertLess(
                abs(mean - out.expected_sample_size), 4 * math.sqrt(var / reps)
            )

    def test_approximation_against_exact(self) -> None:
        """Approximate and exact curves agree to the stated tolerance.

        Numbers (standardized shift 1, truncation 120): at mu0 approximate
        OC 0.95000 against exact 0.97066 and ASN 3.988 against 5.565; at the
        midpoint OC 0.56215 against 0.55071 and ASN 6.507 against 10.091.
        """
        plan = normal_sequential_plan(0.0, 1.0, 1.0, 0.05, 0.10)
        for mu, oc_tol in ((0.0, 0.025), (0.5, 0.015), (1.0, 0.045)):
            exact = normal_sequential_exact(plan, mu, 120)
            approx = normal_wald_approximation(plan, mu)
            self.assertLess(abs(approx.p_accept - exact.p_accept), oc_tol)
            self.assertLess(approx.expected_sample_size, exact.expected_sample_size)

    def test_invalid_arguments(self) -> None:
        """Equal means, non-positive sigma and bad risks are refused."""
        with self.assertRaises(ValueError):
            normal_sequential_plan(1.0, 1.0, 1.0, 0.05, 0.1)
        with self.assertRaises(ValueError):
            normal_sequential_plan(0.0, 1.0, 0.0, 0.05, 0.1)
        with self.assertRaises(ValueError):
            normal_sequential_plan(0.0, 1.0, 1.0, 0.5, 0.5)

    def test_decide_orientation(self) -> None:
        """Readings at mu1 reject, readings at mu0 accept, short data continue."""
        res = normal_sequential_decide(self.plan, [11.5] * 30)
        self.assertEqual(res.decision, "reject")
        res = normal_sequential_decide(self.plan, [10.0] * 30)
        self.assertEqual(res.decision, "accept")
        res = normal_sequential_decide(self.plan, [10.75] * 3)
        self.assertEqual((res.decision, res.n), ("continue", 3))
        down = normal_sequential_plan(5.0, 4.0, 1.0, 0.05, 0.1)
        self.assertEqual(normal_sequential_decide(down, [4.0] * 30).decision, "reject")
        self.assertEqual(normal_sequential_decide(down, [5.0] * 30).decision, "accept")


class FutilityPlanTests(unittest.TestCase):
    """One-sided plan with a conditional-power futility boundary."""

    LOOKS = [0.25, 0.5, 0.75, 1.0]

    @classmethod
    def setUpClass(cls) -> None:
        """Build a four-look plan with an O'Brien-Fleming-type efficacy bound.

        References:
            [EQ-MEAS-PLAN-012], [EQ-MEAS-PLAN-044].

        """
        base = futility_boundaries(
            cls.LOOKS, alpha=0.025, power=0.9, sides=1, futility_looks=[]
        )
        cls.theta = base.drift
        cls.eff = base.efficacy_boundaries
        cls.plan = one_sided_futility_plan(
            cls.eff, cls.LOOKS, drift=cls.theta, threshold=0.2
        )

    def test_conditional_power_at_the_boundary(self) -> None:
        """The conditional power at each futility boundary equals gamma."""
        for t, a in zip(
            self.LOOKS[:-1], self.plan.futility_boundaries[:-1], strict=True
        ):
            cp = conditional_power(a * math.sqrt(t), t, self.eff[-1], self.theta)
            self.assertAlmostEqual(cp, 0.2, delta=1e-12)

    def test_conditional_power_by_simulation(self) -> None:
        """P(B(1) >= c | B(t) = boundary) is 0.2 within four MCSE (independent)."""
        rng = random.Random(4242)
        reps = 100000
        for t, a in zip(
            self.LOOKS[:-1], self.plan.futility_boundaries[:-1], strict=True
        ):
            b = a * math.sqrt(t)
            sd = math.sqrt(1 - t)
            hits = sum(
                b + rng.gauss(self.theta * (1 - t), sd) >= self.eff[-1]
                for _ in range(reps)
            )
            mcse = math.sqrt(0.2 * 0.8 / reps)
            self.assertLess(abs(hits / reps - 0.2), 4 * mcse)

    def test_last_boundary_is_final_critical_value(self) -> None:
        """The last futility entry is the last efficacy boundary."""
        self.assertEqual(self.plan.futility_boundaries[-1], self.eff[-1])
        direct = conditional_power_futility_boundaries(
            self.eff[-1], self.LOOKS, self.theta, 0.2
        )
        self.assertEqual(direct, self.plan.futility_boundaries)

    def test_futility_lowers_both_rejection_rates(self) -> None:
        """Type I error and power with futility are below those without.

        Numbers: type I 0.024574 against 0.025000; power 0.897123 against
        0.900000.
        """
        p = self.plan
        self.assertAlmostEqual(p.type_i_error_without_futility, 0.025, delta=1e-9)
        self.assertAlmostEqual(p.power_without_futility, 0.9, delta=1e-9)
        self.assertLess(p.type_i_error, p.type_i_error_without_futility)
        self.assertLess(p.power, p.power_without_futility)
        self.assertAlmostEqual(p.type_i_error, 0.024574, delta=5e-7)
        self.assertAlmostEqual(p.power, 0.897123, delta=5e-7)

    def test_expected_information(self) -> None:
        """Futility stops cut the expected information under the null a lot."""
        p = self.plan
        self.assertAlmostEqual(
            p.null.expected_information_fraction, 0.69558, delta=5e-6
        )
        self.assertAlmostEqual(
            p.alternative.expected_information_fraction, 0.75538, delta=5e-6
        )
        free = group_sequential_operating_characteristics(
            self.eff, self.LOOKS, drift=0.0, sides=1
        )
        self.assertLess(
            p.null.expected_information_fraction, free.expected_information_fraction
        )

    def test_two_look_power_loss_bound(self) -> None:
        """Without early efficacy, the power loss is at most gamma P(futility stop).

        Derived here: the loss is E[CP; B_1 <= boundary] and CP <= gamma on
        that set. The fixed-sample power is the independent closed form
        1 - Phi(c - theta).
        """
        theta, gamma, c = 3.0, 0.1, 2.0
        plan = one_sided_futility_plan(
            [40.0, c], [0.5, 1.0], drift=theta, threshold=gamma
        )
        fixed = 1.0 - N01.cdf(c - theta)
        self.assertAlmostEqual(plan.power_without_futility, fixed, delta=1e-9)
        loss = fixed - plan.power
        stop = plan.alternative.futility_stop[0]
        self.assertGreater(loss, 0.0)
        self.assertLessEqual(loss, gamma * stop)
        self.assertAlmostEqual(loss, 0.000219, delta=5e-7)

    def test_stopping_probabilities_by_simulation(self) -> None:
        """Exact stop probabilities per look agree with a seeded simulation."""
        rng = random.Random(99)
        reps = 100000
        for theta, oc in ((0.0, self.plan.null), (self.theta, self.plan.alternative)):
            eff = [0] * 4
            fut = [0] * 4
            for _ in range(reps):
                b = 0.0
                last = 0.0
                for k, t in enumerate(self.LOOKS):
                    b += rng.gauss(theta * (t - last), math.sqrt(t - last))
                    last = t
                    z = b / math.sqrt(t)
                    if z >= self.eff[k]:
                        eff[k] += 1
                        break
                    if k < 3 and z <= self.plan.futility_boundaries[k]:
                        fut[k] += 1
                        break
                    if k == 3:
                        fut[k] += 1
            for k in range(4):
                for count, exact in (
                    (eff[k], oc.efficacy_stop[k]),
                    (fut[k], oc.futility_stop[k]),
                ):
                    mcse = math.sqrt(exact * (1 - exact) / reps)
                    self.assertLess(abs(count / reps - exact), 4 * mcse + 1e-6)

    def test_invalid_arguments(self) -> None:
        """Bad thresholds, drifts, looks and an empty continuation region fail."""
        with self.assertRaises(ValueError):
            one_sided_futility_plan(self.eff, self.LOOKS, drift=0.0, threshold=0.2)
        with self.assertRaises(ValueError):
            one_sided_futility_plan(self.eff, self.LOOKS, drift=3.0, threshold=1.0)
        with self.assertRaises(ValueError):
            one_sided_futility_plan([2.0, 2.0], [0.5], drift=3.0, threshold=0.2)
        with self.assertRaises(ValueError):
            conditional_power_futility_boundaries(2.0, [0.5, 0.9], 3.0, 0.2)
        with self.assertRaises(ValueError):
            conditional_power(0.0, 1.0, 2.0, 3.0)
        # a threshold so high that the boundary passes the efficacy boundary
        with self.assertRaises(ValueError):
            one_sided_futility_plan(
                [2.0, 2.0, 2.0, 2.0], self.LOOKS, drift=0.1, threshold=0.99
            )


if __name__ == "__main__":
    unittest.main()
