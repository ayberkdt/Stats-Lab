"""Tests for conformity with non-normal errors, many items and vector retest.

Stored numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the ID in
the test name and are compared within half a unit of the last stored digit:
FX-14-SPECIFIC-RISK and FX-14-GLOBAL-RISK are reproduced by the new code
with a normal error. Results derived in this package (non-normal error
laws, the probability that all of ``k`` items conform, the retest of a
vector specification and the look-ahead stopping rule) have no stored value;
each is checked against a formula recomputed here by a different route
(closed forms for the uniform and mixture errors, Simpson sums, a one-factor
quadrature written in the test, an independent continuous backward
induction) and by seeded simulation within four standard errors, never used
as an expected value.

References:
    [REF-JCGM-106-2012], [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.engineering.risk import (
    TwoSidedSpec,
    VectorSpec,
    all_conform_probability,
    equicorrelated_all_conform_probability,
    global_conformity_risks,
    global_risks_nonnormal,
    items_common_correlation,
    items_posterior,
    lookahead_decision,
    normal_error,
    pair_conformance_probabilities,
    pair_posterior,
    scale_mixture_error,
    sequential_conformity_plan,
    simulate_all_conform_probability,
    specific_risks_nonnormal,
    student_t_error,
    two_sided_decision,
    two_sided_retest_gain,
    two_sided_retest_value,
    uniform_error,
    vector_best_retest,
    vector_decision,
    vector_retest_gain,
    vector_retest_value,
)
from uncertis.engineering.risk.conformity._shared import after_sd as _after_sd
from uncertis.engineering.risk.conformity.nonnormal import (
    GaussianItems,
    MeasurementErrorLaw,
    _band,
    _subset_after_loss,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.engineering.risk.conformity.two_sided import PairModel
from uncertis.numerics import integrate

N01 = NormalDist()


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Comparison of a computed number with a stored decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert agreement within half a unit of the last stored digit.

        Args:
            actual: The computed value.
            text: The stored decimal as written.

        References:
            [REF-JCGM-106-2012]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def simpson(f: Callable[[float], float], a: float, b: float, n: int = 4000) -> float:
    """Return the composite Simpson sum of ``f`` over ``[a, b]``.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        n: Even number of panels.

    Returns:
        The Simpson approximation, an integrator independent of the library.

    References:
        [EQ-MEAS-CONF-021]. No registry equation is evaluated.

    """
    if not a < b:
        return 0.0
    h = (b - a) / n
    acc = f(a) + f(b)
    for i in range(1, n):
        acc += (4.0 if i % 2 else 2.0) * f(a + i * h)
    return acc * h / 3.0


def sample_error(law: MeasurementErrorLaw, rng: random.Random) -> float:
    """Draw one error from a law by its textbook construction.

    Args:
        law: The error law.
        rng: Seeded generator.

    Returns:
        One draw: a normal, a ratio of a normal to a scaled chi-square root
        (Student-t), a uniform on its support or a normal of a randomly
        chosen component.

    References:
        [EQ-MEAS-CONF-020]. No registry equation is evaluated.

    """
    if law.kind == "normal":
        return rng.gauss(0.0, law.sd)
    if law.kind == "student_t":
        nu = float(law.dof or 0.0)
        scale = law.sd * math.sqrt((nu - 2.0) / nu)
        chi2 = 2.0 * rng.gammavariate(nu / 2.0, 1.0)
        return scale * rng.gauss(0.0, 1.0) / math.sqrt(chi2 / nu)
    if law.kind == "uniform":
        a = law.sd * math.sqrt(3.0)
        return rng.uniform(-a, a)
    total = sum(w * r * r for w, r in zip(law.weights, law.relative_sds, strict=True))
    level = law.sd / math.sqrt(total)
    pick = rng.random()
    acc = 0.0
    for w, r in zip(law.weights, law.relative_sds, strict=True):
        acc += w
        if pick <= acc:
            return rng.gauss(0.0, level * r)
    return rng.gauss(0.0, level * law.relative_sds[-1])


# -------------------------------------------------------- non-normal errors

LAWS = {
    "t5": student_t_error(0.25, 5.0),
    "uniform": uniform_error(0.25),
    "mixture": scale_mixture_error(0.25, [0.8, 0.2], [1.0, 3.0]),
}


class ErrorLawTests(unittest.TestCase):
    """Every law is a unit-mass density with the stated standard deviation."""

    def test_density_mass_and_variance_by_independent_simpson(self) -> None:
        """Each pdf integrates to one and has variance ``sd^2`` (Simpson)."""
        for name, law in LAWS.items():
            a = law.half_width if law.half_width is not None else 60.0 * law.sd
            mass = simpson(law.pdf, -a, a, 40000)
            var = simpson(lambda x, law=law: x * x * law.pdf(x), -a, a, 40000)
            tol = 1e-9 if name == "uniform" else 1e-4
            self.assertAlmostEqual(mass, 1.0, delta=tol, msg=name)
            self.assertAlmostEqual(var, law.sd**2, delta=tol * 0.1, msg=name)

    def test_cdf_matches_the_integral_of_the_pdf(self) -> None:
        """``F(x) - F(0)`` equals the Simpson integral of the pdf."""
        for name, law in LAWS.items():
            for x in (0.1, 0.3, 0.4):
                direct = simpson(law.pdf, 0.0, x, 4000)
                self.assertAlmostEqual(
                    law.cdf(x) - law.cdf(0.0), direct, delta=1e-8, msg=name
                )

    def test_invalid_laws_are_rejected(self) -> None:
        """Out-of-range fields raise ``ValueError``."""
        with self.assertRaises(ValueError):
            student_t_error(0.25, 2.0)
        with self.assertRaises(ValueError):
            uniform_error(0.0)
        with self.assertRaises(ValueError):
            scale_mixture_error(0.25, [0.5, 0.4], [1.0, 2.0])
        with self.assertRaises(ValueError):
            scale_mixture_error(0.25, [0.5, 0.5], [1.0])


class SpecificRiskTests(StoredValueMixin):
    """Specific risks after one reading with a non-normal error."""

    def test_fx_14_specific_risk_normal_error_wide_prior(self) -> None:
        """FX-14-SPECIFIC-RISK: reading 505, u = 5, limit 500, 0.1586552539."""
        r = specific_risks_nonnormal(505.0, 505.0, 1e6, normal_error(5.0), lower=500.0)
        self.assertStored(r.consumer_risk_if_accepted, "0.1586552539")
        self.assertAlmostEqual(
            r.producer_risk_if_rejected, 1.0 - 0.1586552539, delta=1e-9
        )

    def test_normal_error_matches_the_conjugate_normal_posterior(self) -> None:
        """A normal error gives the normal posterior at 1e-10."""
        mu, s, u, y = 500.0, 20.0, 5.0, 507.0
        post_var = 1.0 / (1.0 / s**2 + 1.0 / u**2)
        post_mean = post_var * (mu / s**2 + y / u**2)
        sd = math.sqrt(post_var)
        want = N01.cdf((530.0 - post_mean) / sd) - N01.cdf((500.0 - post_mean) / sd)
        got = specific_risks_nonnormal(
            y, mu, s, normal_error(u), lower=500.0, upper=530.0
        )
        self.assertAlmostEqual(got.conformance_probability, want, delta=1e-10)

    def test_uniform_error_is_a_truncated_normal(self) -> None:
        """A rectangular error gives the prior truncated to ``y +- u sqrt 3``."""
        mu, s, u, y = 500.0, 20.0, 5.0, 505.0
        a = u * math.sqrt(3.0)
        top, bot = N01.cdf((y + a - mu) / s), N01.cdf((y - a - mu) / s)
        inside = N01.cdf((min(530.0, y + a) - mu) / s) - N01.cdf(
            (max(500.0, y - a) - mu) / s
        )
        got = specific_risks_nonnormal(
            y, mu, s, uniform_error(u), lower=500.0, upper=530.0
        )
        self.assertAlmostEqual(
            got.conformance_probability, inside / (top - bot), delta=1e-10
        )
        # the limit 500 cuts the support: lower part of the band is excluded
        self.assertLess(got.conformance_probability, 1.0)
        self.assertAlmostEqual(
            got.marginal_density, (top - bot) / (2.0 * a), delta=1e-10
        )

    def test_mixture_error_is_a_mixture_of_conjugate_posteriors(self) -> None:
        """The posterior is a mixture of normals with evidence weights."""
        mu, s, u, y = 500.0, 20.0, 5.0, 507.0
        law = scale_mixture_error(u, [0.8, 0.2], [1.0, 3.0])
        level = u / math.sqrt(0.8 * 1.0 + 0.2 * 9.0)
        comps = [(0.8, level * 1.0), (0.2, level * 3.0)]
        num = den = 0.0
        for w, v in comps:
            ev = w * N01.pdf((y - mu) / math.hypot(s, v)) / math.hypot(s, v)
            pv = 1.0 / (1.0 / s**2 + 1.0 / v**2)
            pm = pv * (mu / s**2 + y / v**2)
            psd = math.sqrt(pv)
            den += ev
            num += ev * (N01.cdf((530.0 - pm) / psd) - N01.cdf((500.0 - pm) / psd))
        got = specific_risks_nonnormal(y, mu, s, law, lower=500.0, upper=530.0)
        self.assertAlmostEqual(got.conformance_probability, num / den, delta=1e-9)
        self.assertAlmostEqual(got.marginal_density, den, delta=1e-10)

    def test_student_t_error_against_a_simpson_sum(self) -> None:
        """A Student-t error agrees with a Simpson ratio at 1e-8."""
        mu, s, y = 500.0, 20.0, 505.0
        law = student_t_error(5.0, 4.0)

        def w(q: float) -> float:
            """Return the unnormalised posterior density at ``q``.

            References:
                [EQ-MEAS-CONF-020].

            """
            return N01.pdf((q - mu) / s) * law.pdf(y - q)

        want = simpson(w, 500.0, 530.0, 20000) / simpson(
            w, mu - 12 * s, mu + 12 * s, 40000
        )
        got = specific_risks_nonnormal(y, mu, s, law, lower=500.0, upper=530.0)
        self.assertAlmostEqual(got.conformance_probability, want, delta=1e-8)

    def test_large_dof_recovers_the_normal_error(self) -> None:
        """The specific risk of a t error tends to the normal one like ``1/nu``."""
        args = (505.0, 500.0, 20.0)
        ref = specific_risks_nonnormal(
            *args, normal_error(5.0), lower=500.0, upper=530.0
        ).conformance_probability
        diffs = []
        for nu in (300.0, 3000.0, 30000.0):
            got = specific_risks_nonnormal(
                *args, student_t_error(5.0, nu), lower=500.0, upper=530.0
            ).conformance_probability
            diffs.append(abs(got - ref))
        self.assertLess(diffs[2], 1e-5)
        self.assertAlmostEqual(diffs[0] / diffs[1], 10.0, delta=0.6)
        self.assertAlmostEqual(diffs[1] / diffs[2], 10.0, delta=0.6)

    def test_total_probability_of_conformity_over_the_readings(self) -> None:
        """``int p(y) P(q in T | y) dy`` is the prior conformance probability.

        The reading density integrates to one (the range is cut at 7.5 standard
        deviations, the heavy t tail beyond it is about 4e-6). A rectangular
        error has kinks
        in ``y``, so that case is split there and summed by Simpson.

        """
        mu, s = 500.0, 20.0
        want = N01.cdf((530.0 - mu) / s) - N01.cdf((500.0 - mu) / s)
        for law in (student_t_error(5.0, 4.0), uniform_error(5.0)):
            span = 7.5 * math.hypot(s, law.sd)
            a = law.half_width
            kinks = [] if a is None else [500.0 - a, 500.0 + a, 530.0 - a, 530.0 + a]
            edges = [mu - span, *kinks, mu + span]
            mass = total = 0.0
            for x, z in zip(edges[:-1], edges[1:], strict=True):
                n = 2 * math.ceil((z - x) / 4.5)
                h = (z - x) / n
                for i in range(n + 1):
                    w = (1.0 if i in (0, n) else 4.0 if i % 2 else 2.0) * h / 3.0
                    r = specific_risks_nonnormal(
                        x + i * h, mu, s, law, lower=500.0, upper=530.0
                    )
                    mass += w * r.marginal_density
                    total += w * r.marginal_density * r.conformance_probability
            self.assertAlmostEqual(mass, 1.0, delta=1e-5, msg=law.kind)
            self.assertAlmostEqual(total, want, delta=1e-5, msg=law.kind)

    def test_invalid_inputs(self) -> None:
        """A missing limit, reversed limits and a prior sd of zero raise."""
        with self.assertRaises(ValueError):
            specific_risks_nonnormal(1.0, 0.0, 1.0, normal_error(1.0))
        with self.assertRaises(ValueError):
            specific_risks_nonnormal(
                1.0, 0.0, 1.0, normal_error(1.0), lower=2.0, upper=1.0
            )
        with self.assertRaises(ValueError):
            specific_risks_nonnormal(1.0, 0.0, 0.0, normal_error(1.0), lower=0.0)


class GlobalRiskTests(StoredValueMixin):
    """Global consumer's and producer's risks with a non-normal error."""

    def test_fx_14_global_risk_normal_error(self) -> None:
        """FX-14-GLOBAL-RISK: process N(10, 1), [8, 12], u = 0.25."""
        r = global_risks_nonnormal(10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0)
        self.assertStored(r.consumer_risk, "0.008006084834")
        self.assertStored(r.producer_risk, "0.01485088421")
        self.assertStored(r.conditional_consumer_risk, "0.008448312275")
        g = global_risks_nonnormal(
            10.0,
            1.0,
            normal_error(0.25),
            lower=8.0,
            upper=12.0,
            accept_lower=8.5,
            accept_upper=11.5,
        )
        self.assertStored(g.consumer_risk, "0.0001946147747")
        self.assertStored(g.producer_risk, "0.1003044463")

    def test_normal_error_equals_the_existing_global_risks(self) -> None:
        """The normal law reproduces ``global_conformity_risks`` at 1e-12."""
        a = global_risks_nonnormal(10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0)
        b = global_conformity_risks(10.0, 1.0, 0.25, lower=8.0, upper=12.0)
        for name in ("consumer_risk", "producer_risk", "probability_accept"):
            self.assertAlmostEqual(
                getattr(a, name), getattr(b, name), delta=1e-12 * getattr(b, name)
            )

    def test_student_t_large_dof_tends_to_the_normal_results(self) -> None:
        """The t error approaches the normal results like ``1/nu``.

        At ``nu = 30000`` both risks are within 1e-7 of the normal ones.
        """
        ref = global_risks_nonnormal(
            10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0
        )
        diffs = []
        for nu in (3000.0, 30000.0):
            r = global_risks_nonnormal(
                10.0, 1.0, student_t_error(0.25, nu), lower=8.0, upper=12.0
            )
            diffs.append(
                (
                    abs(r.consumer_risk - ref.consumer_risk),
                    abs(r.producer_risk - ref.producer_risk),
                )
            )
        self.assertLess(max(diffs[1]), 1e-7)
        self.assertAlmostEqual(diffs[0][0] / diffs[1][0], 10.0, delta=0.3)
        self.assertAlmostEqual(diffs[0][1] / diffs[1][1], 10.0, delta=0.3)

    def test_mixture_is_the_mixture_of_normal_risks(self) -> None:
        """Linearity in the error law: risks are weighted normal risks."""
        law = LAWS["mixture"]
        level = 0.25 / math.sqrt(0.8 * 1.0 + 0.2 * 9.0)
        want_c = want_p = 0.0
        for w, rel in ((0.8, 1.0), (0.2, 3.0)):
            r = global_conformity_risks(10.0, 1.0, level * rel, lower=8.0, upper=12.0)
            want_c += w * r.consumer_risk
            want_p += w * r.producer_risk
        got = global_risks_nonnormal(10.0, 1.0, law, lower=8.0, upper=12.0)
        self.assertAlmostEqual(got.consumer_risk, want_c, delta=1e-11)
        self.assertAlmostEqual(got.producer_risk, want_p, delta=1e-11)

    def test_uniform_error_against_a_simpson_sum_and_guard_band(self) -> None:
        """A rectangular error matches Simpson; a wide guard band removes risk.

        A guard band of 0.5 exceeds the half-width 0.433, so the consumer's
        risk is exactly zero.

        """
        law = LAWS["uniform"]
        a = law.half_width
        assert a is not None

        def accept(q: float) -> float:
            """Return ``P(accept | q)`` for acceptance ``[8, 12]``.

            References:
                [EQ-MEAS-CONF-021].

            """
            return law.cdf(12.0 - q) - law.cdf(8.0 - q)

        def dens(q: float) -> float:
            """Return the N(10, 1) density.

            References:
                [EQ-MEAS-CONF-021].

            """
            return N01.pdf(q - 10.0)

        # only the tails beyond the tolerance count: q > 12 and q < 8
        consumer = simpson(lambda q: dens(q) * accept(q), 12.0, 12.0 + a, 4000)
        consumer += simpson(lambda q: dens(q) * accept(q), 8.0 - a, 8.0, 4000)
        producer = simpson(lambda q: dens(q) * (1.0 - accept(q)), 8.0, 8.0 + a, 4000)
        producer += simpson(lambda q: dens(q) * (1.0 - accept(q)), 12.0 - a, 12.0, 4000)
        got = global_risks_nonnormal(10.0, 1.0, law, lower=8.0, upper=12.0)
        self.assertAlmostEqual(got.consumer_risk, consumer, delta=1e-9)
        self.assertAlmostEqual(got.producer_risk, producer, delta=1e-9)
        guarded = global_risks_nonnormal(
            10.0, 1.0, law, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        self.assertEqual(guarded.consumer_risk, 0.0)
        self.assertGreater(guarded.producer_risk, got.producer_risk)

    def test_heavier_tails_move_risk_the_other_way_for_t5(self) -> None:
        """At the same sd a t(5) error has smaller risks than the normal here.

        Fewer large errors near the limits lower both risks.

        """
        ref = global_risks_nonnormal(
            10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0
        )
        t5 = global_risks_nonnormal(10.0, 1.0, LAWS["t5"], lower=8.0, upper=12.0)
        self.assertLess(t5.consumer_risk, ref.consumer_risk)
        self.assertLess(t5.producer_risk, ref.producer_risk)

    def test_seeded_simulation_within_four_mcse(self) -> None:
        """A simulation of 100 000 items agrees for each non-normal law."""
        n = 100_000
        rules = ((8.0, 12.0), (8.5, 11.5))
        for i, (name, law) in enumerate(LAWS.items()):
            rng = random.Random(20261203 + i)
            cons = [0, 0]
            prod = [0, 0]
            for _ in range(n):
                q = rng.gauss(10.0, 1.0)
                y = q + sample_error(law, rng)
                conform = 8.0 <= q <= 12.0
                for r, (lo, hi) in enumerate(rules):
                    accepted = lo <= y <= hi
                    cons[r] += accepted and not conform
                    prod[r] += (not accepted) and conform
            for r, (lo, hi) in enumerate(rules):
                exact = global_risks_nonnormal(
                    10.0,
                    1.0,
                    law,
                    lower=8.0,
                    upper=12.0,
                    accept_lower=lo,
                    accept_upper=hi,
                )
                for est, value in (
                    (cons[r] / n, exact.consumer_risk),
                    (prod[r] / n, exact.producer_risk),
                ):
                    se = math.sqrt(max(value * (1.0 - value), 1e-12) / n)
                    self.assertLessEqual(
                        abs(est - value), 4.0 * se, msg=f"{name} rule={r}"
                    )

    def test_invalid_inputs(self) -> None:
        """No limit, reversed limits and non-positive sd raise."""
        with self.assertRaises(ValueError):
            global_risks_nonnormal(0.0, 1.0, normal_error(1.0))
        with self.assertRaises(ValueError):
            global_risks_nonnormal(0.0, 0.0, normal_error(1.0), lower=-1.0, upper=1.0)
        with self.assertRaises(ValueError):
            global_risks_nonnormal(0.0, 1.0, normal_error(1.0), lower=1.0, upper=-1.0)


# ------------------------------------------------- several correlated items


def equicorrelated(k: int, sd: float, rho: float) -> tuple[tuple[float, ...], ...]:
    """Return an exchangeable covariance matrix.

    Args:
        k: Number of items.
        sd: Common standard deviation.
        rho: Common correlation.

    Returns:
        The ``k x k`` matrix.

    References:
        [EQ-MEAS-CONF-022]. No registry equation is evaluated.

    """
    return tuple(
        tuple(sd * sd * (1.0 if i == j else rho) for j in range(k)) for i in range(k)
    )


class ItemsTests(unittest.TestCase):
    """Probability that all of ``k`` correlated items conform."""

    def test_two_items_equal_the_pair_results(self) -> None:
        """At ``k = 2`` the posterior and the joint probability equal the pair code."""
        model = PairModel((10.0, 10.0), (1.0, 1.0), 0.3, (0.25, 0.25), 0.5)
        read = (10.2, 9.7)
        pp = pair_posterior(model, read)
        err = 0.0625
        ip = items_posterior(
            [10.0, 10.0],
            [[1.0, 0.3], [0.3, 1.0]],
            [[err, 0.5 * err], [0.5 * err, err]],
            read,
        )
        for i in (0, 1):
            self.assertAlmostEqual(ip.mean[i], pp.mean[i], delta=1e-12)
            self.assertAlmostEqual(ip.sd[i], pp.sd[i], delta=1e-12)
        self.assertAlmostEqual(
            ip.covariance[0][1] / (ip.sd[0] * ip.sd[1]), pp.correlation, delta=1e-12
        )
        both = pair_conformance_probabilities(pp, lower=9.5, upper=10.5).both
        got = all_conform_probability(ip, lower=9.5, upper=10.5)
        self.assertEqual(got.method, "quadrature")
        self.assertAlmostEqual(got.probability, both, delta=1e-12)
        sim = simulate_all_conform_probability(
            ip.mean, ip.covariance, lower=9.5, upper=10.5, samples=300_000, seed=3
        )
        self.assertLessEqual(abs(sim.probability - both), 4.0 * sim.standard_error)

    def test_three_item_orthant_probabilities(self) -> None:
        """For ``k = 3`` and zero limits the classical orthant formula holds.

        ``P = 1/8 + (asin r12 + asin r13 + asin r23) / (4 pi)`` is a classical
        closed form quoted here as an independent check, not a source read in
        this work; ``rho = 0.5`` gives exactly 1/4.
        """
        for rho in (0.5, 0.3, 0.8):
            want = 1.0 / 8.0 + 3.0 * math.asin(rho) / (4.0 * math.pi)
            got = equicorrelated_all_conform_probability(
                (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), rho, lower=0.0
            )
            self.assertAlmostEqual(got, want, delta=1e-12)
        half = equicorrelated_all_conform_probability(
            (0.0,) * 3, (1.0,) * 3, 0.5, lower=0.0
        )
        self.assertAlmostEqual(half, 0.25, delta=1e-12)

    def test_limits_of_the_correlation(self) -> None:
        """Zero correlation is the product; unit correlation an intersection."""
        mean, sd = (0.0, 0.5, -0.3), (1.0, 0.8, 1.2)
        lo, hi = (-1.0, -0.5, -2.0), (1.5, 1.2, 1.0)
        prod = 1.0
        for m, s, a, b in zip(mean, sd, lo, hi, strict=True):
            prod *= N01.cdf((b - m) / s) - N01.cdf((a - m) / s)
        got0 = equicorrelated_all_conform_probability(mean, sd, 0.0, lower=lo, upper=hi)
        self.assertAlmostEqual(got0, prod, delta=1e-13)
        got1 = equicorrelated_all_conform_probability(mean, sd, 1.0, lower=lo, upper=hi)
        z_hi = min((b - m) / s for m, s, b in zip(mean, sd, hi, strict=True))
        z_lo = max((a - m) / s for m, s, a in zip(mean, sd, lo, strict=True))
        self.assertAlmostEqual(got1, N01.cdf(z_hi) - N01.cdf(z_lo), delta=1e-13)
        near = equicorrelated_all_conform_probability(
            mean, sd, 1.0 - 1e-9, lower=lo, upper=hi
        )
        self.assertAlmostEqual(near, got1, delta=1e-5)

    def test_exchangeable_k4_against_simulation(self) -> None:
        """Four items with unequal means, sds and limits agree with simulation."""
        mean = (0.1, -0.2, 0.0, 0.3)
        sd = (1.0, 0.7, 1.3, 0.9)
        rho = 0.4
        cov = tuple(
            tuple(sd[i] * sd[j] * (1.0 if i == j else rho) for j in range(4))
            for i in range(4)
        )
        lo, hi = (-1.5, -1.0, -2.0, -1.2), (1.8, 1.2, 2.2, 1.5)
        exact = equicorrelated_all_conform_probability(
            mean, sd, rho, lower=lo, upper=hi
        )
        sim = simulate_all_conform_probability(
            mean, cov, lower=lo, upper=hi, samples=150_000, seed=11
        )
        self.assertLessEqual(abs(sim.probability - exact), 4.0 * sim.standard_error)
        auto = all_conform_probability(GaussianItems(mean, cov), lower=lo, upper=hi)
        self.assertEqual(auto.method, "quadrature")
        self.assertAlmostEqual(auto.probability, exact, delta=1e-12)

    def test_general_correlation_by_simulation_and_one_factor_quadrature(self) -> None:
        """A non-exchangeable correlation uses simulation.

        A one-factor model with unequal loadings has an independent
        quadrature written in this test.

        """
        load = (0.8, 0.5, 0.3)
        sd = (1.0, 1.2, 0.8)
        mean = (0.0, 0.2, -0.1)
        cov = tuple(
            tuple(
                sd[i] * sd[j] * (1.0 if i == j else load[i] * load[j]) for j in range(3)
            )
            for i in range(3)
        )
        lo, hi = (-1.2, -1.5, -1.0), (1.4, 1.6, 1.1)

        def cond(z: float) -> float:
            """Return ``phi(z) prod_i P(item i conforms | Z_0 = z)``.

            References:
                [EQ-MEAS-CONF-022].

            """
            out = N01.pdf(z)
            for i in range(3):
                rest = math.sqrt(1.0 - load[i] ** 2)
                shift = mean[i] + sd[i] * load[i] * z
                out *= N01.cdf((hi[i] - shift) / (sd[i] * rest)) - N01.cdf(
                    (lo[i] - shift) / (sd[i] * rest)
                )
            return out

        want = simpson(cond, -9.0, 9.0, 4000)
        items = GaussianItems(mean, cov)
        self.assertIsNone(items_common_correlation(items))
        got = all_conform_probability(
            items, lower=lo, upper=hi, samples=150_000, seed=5
        )
        self.assertEqual(got.method, "simulation")
        self.assertLessEqual(abs(got.probability - want), 4.0 * got.standard_error)
        self.assertGreater(got.standard_error, 0.0)

    def test_posterior_of_three_items_by_an_inverse_form(self) -> None:
        """The posterior of three items equals an inverse-form computation.

        The covariance is ``(Sq^-1 + Se^-1)^-1`` and the mean
        ``C (Sq^-1 mu + Se^-1 y)``, with an explicit 3 x 3 inverse.

        """

        def inv3(m: list[list[float]]) -> list[list[float]]:
            """Return the inverse of a 3 x 3 matrix by cofactors.

            References:
                [EQ-MEAS-CONF-022]. No registry equation is evaluated.

            """
            det = (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            )
            c = [[0.0] * 3 for _ in range(3)]
            for i in range(3):
                for j in range(3):
                    r = [x for x in range(3) if x != i]
                    s = [x for x in range(3) if x != j]
                    minor = (
                        m[r[0]][s[0]] * m[r[1]][s[1]] - m[r[0]][s[1]] * m[r[1]][s[0]]
                    )
                    c[j][i] = (-1.0) ** (i + j) * minor / det
            return c

        sq = [[1.0, 0.3, 0.2], [0.3, 1.4, 0.1], [0.2, 0.1, 0.9]]
        se = [[0.1, 0.04, 0.04], [0.04, 0.1, 0.04], [0.04, 0.04, 0.1]]
        mu = [0.0, 0.5, -0.4]
        y = [0.3, 0.1, -0.8]
        got = items_posterior(mu, sq, se, y)
        pq, pe = inv3(sq), inv3(se)
        cov = inv3([[pq[i][j] + pe[i][j] for j in range(3)] for i in range(3)])
        rhs = [
            sum(pq[i][j] * mu[j] + pe[i][j] * y[j] for j in range(3)) for i in range(3)
        ]
        mean = [sum(cov[i][j] * rhs[j] for j in range(3)) for i in range(3)]
        for i in range(3):
            self.assertAlmostEqual(got.mean[i], mean[i], delta=1e-12)
            for j in range(3):
                self.assertAlmostEqual(got.covariance[i][j], cov[i][j], delta=1e-12)

    def test_shared_calibration_changes_the_probability_for_five_items(self) -> None:
        """A shared offset changes the probability that five items all conform.

        The quadrature agrees with simulation and differs from the
        independent product.

        """
        k, u2, shared = 5, 0.04, 0.2
        prior_cov = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
        err_cov = [
            [u2 * (1.0 if i == j else 0.0) + shared for j in range(k)] for i in range(k)
        ]
        post = items_posterior(
            [0.0] * k, prior_cov, err_cov, [0.4, 0.9, -0.2, 0.5, 0.7]
        )
        got = all_conform_probability(
            post, lower=-1.0, upper=1.0, samples=150_000, seed=9
        )
        self.assertEqual(got.method, "quadrature")
        sim = simulate_all_conform_probability(
            post.mean, post.covariance, lower=-1.0, upper=1.0, samples=150_000, seed=9
        )
        self.assertLessEqual(
            abs(sim.probability - got.probability), 4.0 * sim.standard_error
        )
        self.assertGreater(abs(got.probability - got.independent_product), 1e-2)

    def test_invalid_inputs(self) -> None:
        """Negative exchangeable correlation, missing limits, bad matrices."""
        with self.assertRaises(ValueError):
            equicorrelated_all_conform_probability(
                (0.0, 0.0), (1.0, 1.0), -0.2, lower=-1.0
            )
        with self.assertRaises(ValueError):
            equicorrelated_all_conform_probability((0.0, 0.0), (1.0, 1.0), 0.2)
        with self.assertRaises(ValueError):
            GaussianItems((0.0, 0.0), ((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaises(ValueError):
            items_posterior([0.0], [[1.0]], [[1.0]], [0.0, 1.0])
        with self.assertRaises(ValueError):
            simulate_all_conform_probability((0.0,), ((1.0,),), lower=0.0, samples=10)


# ------------------------------------------------ retest of a vector spec

SPEC2 = VectorSpec((0.0, 0.0), (2.0, 2.0), 10.0, 4.0, 0.05)


def posterior_after(m: float, s: float, noise: float, y2: float) -> tuple[float, float]:
    """Return the posterior mean and sd after one more reading ``y2``.

    Args:
        m: Current posterior mean.
        s: Current posterior standard deviation.
        noise: Noise standard deviation of the new reading.
        y2: The new reading.

    Returns:
        The precision-weighted mean and the new standard deviation.

    References:
        [EQ-MEAS-VOI-001]. Precision weighting of two normal sources.

    """
    w1, w2 = 1.0 / (s * s), 1.0 / (noise * noise)
    return (w1 * m + w2 * y2) / (w1 + w2), math.sqrt(1.0 / (w1 + w2))


class VectorRetestTests(unittest.TestCase):
    """Optional second reading of the components of a vector specification."""

    def test_decision_reduces_to_the_scalar_decision(self) -> None:
        """One component equals ``two_sided_decision``; two use the product."""
        sp1 = VectorSpec((0.0,), (2.0,), 10.0, 4.0)
        ss = TwoSidedSpec(0.0, 2.0, 10.0, 4.0)
        for m in (0.1, 1.0, 1.9, 2.4):
            a = vector_decision([m], [0.4], sp1)
            b = two_sided_decision(m, 0.4, ss)
            self.assertEqual(a.action, b.action)
            self.assertAlmostEqual(a.expected_loss, b.expected_loss, delta=1e-14)
        d = vector_decision([0.3, 1.5], [0.4, 0.3], SPEC2)
        p = _band(0.3, 0.4, 0.0, 2.0) * _band(1.5, 0.3, 0.0, 2.0)
        self.assertAlmostEqual(d.conformance_probability, p, delta=1e-15)

    def test_one_component_gain_equals_the_scalar_gain(self) -> None:
        """At ``k = 1`` the closed form is ``two_sided_retest_gain`` at 1e-12."""
        sp1 = VectorSpec((0.0,), (2.0,), 10.0, 4.0, 0.05)
        ss = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.05)
        for m in (-0.2, 0.2, 0.9, 1.5, 2.1):
            a = vector_retest_gain([m], [0.4], [0.3], sp1, [0])
            b = two_sided_retest_gain(m, 0.4, 0.3, ss)
            self.assertAlmostEqual(a, b, delta=1e-12)

    def test_subset_expected_loss_by_simulation_of_the_second_readings(self) -> None:
        """At a fixed state the closed forms agree with simulated second readings.

        One and two components, new posterior means drawn directly, within
        four standard errors.

        """
        means, sds, noise = [0.2, 1.7], [0.4, 0.35], [0.3, 0.25]
        afters = [_after_sd(s, n) for s, n in zip(sds, noise, strict=True)]
        rng = random.Random(20261203)
        n = 40_000
        for subset in ((0,), (1,), (0, 1)):
            total = total2 = 0.0
            for _ in range(n):
                ms, ss = list(means), list(sds)
                for i in subset:
                    tau = math.sqrt(sds[i] ** 2 - afters[i] ** 2)
                    ms[i] = means[i] + tau * rng.gauss(0.0, 1.0)
                    ss[i] = afters[i]
                loss = vector_decision(ms, ss, SPEC2).expected_loss
                total += loss
                total2 += loss * loss
            est = total / n
            se = math.sqrt((total2 / n - est * est) / n)
            exact = _subset_after_loss(means, sds, afters, SPEC2, subset, 16)
            self.assertLessEqual(abs(est - exact), 4.0 * se, msg=str(subset))

    def test_pair_closed_form_against_a_brute_force_tensor_rule(self) -> None:
        """The nested rule equals a plain two-dimensional rule.

        It has also converged in ``inner_order`` to 1e-6.

        """
        means, sds, noise = [0.2, 1.7], [0.4, 0.35], [0.3, 0.25]
        afters = [_after_sd(s, n) for s, n in zip(sds, noise, strict=True)]
        taus = [math.sqrt(sds[i] ** 2 - afters[i] ** 2) for i in (0, 1)]
        nodes, weights = _legendre_rule(12)
        edges = [-8.0 + 16.0 * i / 64 for i in range(65)]
        pts = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            half, mid = 0.5 * (b - a), 0.5 * (b + a)
            pts.extend(
                (mid + half * t, w * half * N01.pdf(mid + half * t))
                for t, w in zip(nodes, weights, strict=True)
            )
        brute = 0.0
        for z1, w1 in pts:
            p1 = _band(means[0] + taus[0] * z1, afters[0], 0.0, 2.0)
            for z2, w2 in pts:
                p2 = _band(means[1] + taus[1] * z2, afters[1], 0.0, 2.0)
                prob = p1 * p2
                brute += w1 * w2 * min(10.0 * (1.0 - prob), 4.0 * prob)
        got = _subset_after_loss(means, sds, afters, SPEC2, (0, 1), 16)
        self.assertAlmostEqual(got, brute, delta=1e-4)
        fine = _subset_after_loss(means, sds, afters, SPEC2, (0, 1), 48)
        self.assertAlmostEqual(got, fine, delta=1e-6)

    def test_the_component_near_its_limit_is_read_again(self) -> None:
        """A component at the centre of its interval is not worth reading.

        One near a limit is, and reading both pays more only when both are close.

        """
        sds, noise = [0.35, 0.35], [0.25, 0.25]
        near = vector_best_retest([1.0, 0.05], sds, noise, SPEC2)
        self.assertEqual(near.components, (1,))
        both = vector_best_retest([0.05, 1.95], sds, noise, SPEC2)
        self.assertEqual(both.components, (0, 1))
        far = vector_best_retest([1.0, 1.0], sds, noise, SPEC2)
        self.assertEqual(far.components, ())
        self.assertEqual(far.gain, 0.0)
        self.assertGreater(near.gain, 0.0)
        one_only = vector_best_retest([0.05, 1.95], sds, noise, SPEC2, max_components=1)
        self.assertLess(one_only.gain, both.gain)

    def test_one_component_value_against_the_scalar_retest_value(self) -> None:
        """At ``k = 1`` the retest value converges to the scalar value.

        The one-reading cost is exact; the option value error shrinks with
        the order.

        """
        sp1 = VectorSpec((0.0,), (2.0,), 10.0, 4.0, 0.05)
        ss = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.05)
        ref = two_sided_retest_value(1.0, 0.6, 0.5, 0.3, ss)
        errs = []
        for order in (4, 8, 16):
            v = vector_retest_value([1.0], [0.6], [0.5], [0.3], sp1, order=order)
            self.assertAlmostEqual(
                v.expected_cost_one_reading, ref.expected_cost_one_reading, delta=1e-12
            )
            errs.append(abs(v.value_of_option - ref.value_of_option))
            self.assertAlmostEqual(
                v.expected_cost_one_reading - v.value_of_option,
                v.expected_cost_optional_retest,
                delta=1e-14,
            )
        self.assertLess(errs[0], 2e-2)
        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[2], 2e-3)

    def test_limits_of_the_retest_cost(self) -> None:
        """A prohibitive cost buys nothing; the option value falls with the cost."""
        args = ([1.0, 1.1], [0.6, 0.6], [0.5, 0.5], [0.3, 0.3])
        free = vector_retest_value(
            *args, VectorSpec((0.0, 0.0), (2.0, 2.0), 10.0, 4.0, 0.0), order=4
        )
        some = vector_retest_value(*args, SPEC2, order=4)
        dear = vector_retest_value(
            *args, VectorSpec((0.0, 0.0), (2.0, 2.0), 10.0, 4.0, 100.0), order=4
        )
        self.assertEqual(dear.value_of_option, 0.0)
        self.assertEqual(dear.probability_retest, 0.0)
        self.assertEqual(
            dear.expected_cost_optional_retest, dear.expected_cost_one_reading
        )
        self.assertGreater(some.value_of_option, 0.0)
        self.assertGreater(free.value_of_option, some.value_of_option)
        self.assertLessEqual(
            some.expected_cost_optional_retest, some.expected_cost_one_reading
        )

    def test_expected_cost_by_seeded_simulation_of_the_policy(self) -> None:
        """The expected cost of the policy agrees with a seeded simulation.

        Realised cost with one retest allowed, and the first-stage average of
        the exact conditional cost, both within four standard errors.

        """
        mu, sg, n1, n2 = [1.0, 1.1], [0.6, 0.6], [0.5, 0.5], [0.3, 0.3]
        v = vector_retest_value(mu, sg, n1, n2, SPEC2, order=12, max_components=1)
        s1 = [_after_sd(sg[i], n1[i]) for i in (0, 1)]
        rng = random.Random(20261204)
        n = 3000
        real: list[float] = []
        cond: list[float] = []
        for _ in range(n):
            q = [rng.gauss(mu[i], sg[i]) for i in (0, 1)]
            ms = []
            for i in (0, 1):
                y1 = q[i] + rng.gauss(0.0, n1[i])
                w0, w1 = 1.0 / sg[i] ** 2, 1.0 / n1[i] ** 2
                ms.append((w0 * mu[i] + w1 * y1) / (w0 + w1))
            ch = vector_best_retest(ms, s1, n2, SPEC2, max_components=1)
            cond.append(ch.total_cost_after)
            sds = list(s1)
            for i in ch.components:
                ms[i], sds[i] = posterior_after(
                    ms[i], s1[i], n2[i], q[i] + rng.gauss(0.0, n2[i])
                )
            act = vector_decision(ms, sds, SPEC2).action
            ok = all(0.0 <= q[i] <= 2.0 for i in (0, 1))
            loss = (
                SPEC2.false_accept_loss if (act == "accept" and not ok) else 0.0
            ) + (SPEC2.false_reject_loss if (act == "reject" and ok) else 0.0)
            real.append(loss + SPEC2.retest_cost * len(ch.components))
        for sample in (real, cond):
            est = sum(sample) / n
            se = math.sqrt(sum((x - est) ** 2 for x in sample) / (n - 1) / n)
            self.assertLessEqual(abs(est - v.expected_cost_optional_retest), 4.0 * se)

    def test_invalid_inputs(self) -> None:
        """Bad sizes, spec values and subsets raise ``ValueError``."""
        with self.assertRaises(ValueError):
            VectorSpec((0.0,), (0.0,), 1.0, 1.0)
        with self.assertRaises(ValueError):
            VectorSpec((0.0,), (1.0,), 0.0, 1.0)
        with self.assertRaises(ValueError):
            vector_decision([0.0], [0.4], SPEC2)
        with self.assertRaises(ValueError):
            vector_best_retest(
                [0.0, 0.0], [0.4, 0.4], [0.3, 0.3], SPEC2, max_components=3
            )
        with self.assertRaises(ValueError):
            vector_retest_gain([0.0, 0.0], [0.4, 0.4], [0.3, 0.3], SPEC2, [0, 0])


# --------------------------------------------------- sequential stopping

SEQ = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.02)


class SequentialTests(unittest.TestCase):
    """One-step look-ahead against exhaustive backward induction."""

    def test_one_reading_horizon_is_exact(self) -> None:
        """With one reading allowed look-ahead and optimum coincide.

        Both equal the continuous ``loss_now - max(gain, 0)`` up to the grid
        error.

        """
        plan = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 1, grid_points=401)
        self.assertEqual(plan.lookahead_cost, plan.optimal_cost)
        gain = two_sided_retest_gain(1.0, 0.8, 0.6, SEQ)
        exact = plan.no_reading_cost - max(gain, 0.0)
        self.assertAlmostEqual(plan.optimal_cost, exact, delta=5e-4)
        fine = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 1, grid_points=801)
        self.assertLess(abs(fine.optimal_cost - exact), abs(plan.optimal_cost - exact))

    def test_two_readings_against_a_continuous_backward_induction(self) -> None:
        """An independent continuous computation of the two-reading optimum.

        ``V_1(m) = l_1(m) - max(gain, 0)`` integrated against the first step.

        """
        plan = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 2, grid_points=401)
        s0 = 0.8
        s1 = _after_sd(s0, 0.6)
        s2 = _after_sd(s1, 0.6)
        tau = math.sqrt(s0 * s0 - s1 * s1)

        def v1(m: float) -> float:
            """Return the optimal cost-to-go after one reading at mean ``m``.

            References:
                [EQ-MEAS-CONF-024].

            """
            stop = two_sided_decision(m, s1, SEQ).expected_loss
            return stop - max(two_sided_retest_gain(m, s1, 0.6, SEQ), 0.0)

        def density_v1(m: float) -> float:
            """Return the density of the first posterior mean times ``V_1``.

            References:
                [EQ-MEAS-CONF-024].

            """
            return N01.pdf((m - 1.0) / tau) / tau * v1(m)

        cuts = [-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
        pieces = sum(
            integrate(density_v1, a, b, abs_tol=1e-12, rel_tol=1e-10).value
            for a, b in zip([-9.0, *cuts], [*cuts, 11.0], strict=True)
        )
        stop0 = two_sided_decision(1.0, s0, SEQ).expected_loss
        self.assertAlmostEqual(plan.no_reading_cost, stop0, delta=1e-12)
        self.assertAlmostEqual(
            plan.optimal_cost, min(stop0, SEQ.retest_cost + pieces), delta=1e-3
        )
        self.assertGreater(s2, 0.0)

    def test_optimum_never_exceeds_lookahead_and_the_gap_opens(self) -> None:
        """Backward induction is no worse than look-ahead at every horizon.

        The gap is zero for one or two readings and positive from three on.

        """
        gaps = []
        for n in range(1, 7):
            plan = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, n)
            gaps.append(plan.lookahead_cost - plan.optimal_cost)
            self.assertGreaterEqual(gaps[-1], -1e-14)
            self.assertLessEqual(plan.optimal_cost, plan.no_reading_cost)
            self.assertGreaterEqual(
                plan.optimal_readings, plan.lookahead_readings - 1e-12
            )
        self.assertLess(gaps[0], 1e-12)
        self.assertLess(gaps[1], 1e-12)
        self.assertGreater(gaps[2], 1e-3)
        self.assertGreater(gaps[5], gaps[3])

    def test_myopic_failure_is_found_by_the_dynamic_programme(self) -> None:
        """One noisy reading never pays but several together do.

        Look-ahead stops at once; the optimum reads.

        """
        spec = TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.05)
        d = lookahead_decision(2.2, 0.8, 1.6, spec)
        self.assertNotEqual(d.action, "continue")
        self.assertLessEqual(d.gain, 0.0)
        plan = sequential_conformity_plan(2.2, 0.8, 1.6, spec, 5, grid_points=201)
        self.assertEqual(plan.lookahead_readings, 0.0)
        self.assertEqual(plan.lookahead_cost, plan.no_reading_cost)
        self.assertGreater(plan.optimal_readings, 0.5)
        self.assertGreater(plan.no_reading_cost - plan.optimal_cost, 0.1)

    def test_grid_rule_matches_the_continuous_look_ahead_decision(self) -> None:
        """Away from the boundary the grid flags equal ``lookahead_decision``."""
        plan = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 3, grid_points=401)
        sd_n = plan.posterior_sds
        agree = total = 0
        for n in (1, 2):
            for x, flag in zip(plan.grid, plan.lookahead_continue[n], strict=True):
                if abs(x - 1.0) > 2.0:
                    continue
                cont = lookahead_decision(x, sd_n[n], 0.6, SEQ).action == "continue"
                agree += cont == flag
                total += 1
        self.assertGreater(agree / total, 0.97)

    def test_continuation_region_surrounds_the_limits(self) -> None:
        """At the last reading the optimal policy reads only near a limit.

        Not at the centre of the interval and not far outside it.

        """
        plan = sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 3, grid_points=401)
        flags = dict(zip(plan.grid, plan.optimal_continue[2], strict=True))
        near = [x for x in flags if abs(x - 0.0) < 0.05 or abs(x - 2.0) < 0.05]
        self.assertTrue(all(flags[x] for x in near))
        far = [x for x in flags if abs(x - 1.0) < 0.03 or x < -3.0 or x > 5.0]
        self.assertFalse(any(flags[x] for x in far))

    def test_invalid_inputs(self) -> None:
        """Bad horizons, grids and standard deviations raise."""
        with self.assertRaises(ValueError):
            sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 0)
        with self.assertRaises(ValueError):
            sequential_conformity_plan(1.0, 0.8, 0.6, SEQ, 2, grid_points=10)
        with self.assertRaises(ValueError):
            sequential_conformity_plan(1.0, 0.0, 0.6, SEQ, 2)


if __name__ == "__main__":
    unittest.main()
