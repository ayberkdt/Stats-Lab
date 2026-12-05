"""Tests for two-sided conformity: JCGM 106 results, a retest, correlated items.

Printed or stored numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the ID in
the test name and are compared within half a unit of the last stored digit.
Results derived in this package (the two-sided retest and the correlated
pair) have no stored value: each is checked against a formula recomputed in
the test by a different route (a bivariate normal closed form, brute-force
grid normalisation, tensor quadrature) and by seeded simulation within four
standard errors, never used as an expected value.

References:
    [REF-JCGM-106-2012], [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    InspectionOutcomes,
    PairModel,
    TwoSidedSpec,
    acceptance_upper_for_consumer_risk,
    capability_conformance_probability,
    central_fraction_for_conformance,
    conformance_probability,
    global_conformity_risks,
    global_risks_for_prior_density,
    inspection_outcomes,
    measurement_capability_index,
    pair_conformance_probabilities,
    pair_global_risks,
    pair_posterior,
    two_sided_decision,
    two_sided_retest_gain,
    two_sided_retest_value,
)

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


def gamma_4_4(t: float) -> float:
    """Return the gamma(4, 4) density printed as expression (22).

    Args:
        t: Radial error motion in micrometres.

    Returns:
        ``(128 / 3) t^3 exp(-4 t)`` for ``t > 0``, else zero.

    References:
        [REF-JCGM-106-2012, expression (22)]. No registry equation is
        evaluated.

    """
    return 128.0 / 3.0 * t**3 * math.exp(-4.0 * t) if t > 0.0 else 0.0


RESISTOR = {
    "process_mean": 1500.0,
    "process_sd": 0.12,
    "measurement_sd": 0.04,
    "lower": 1499.8,
    "upper": 1500.2,
    "accept_lower": 1499.82,
    "accept_upper": 1500.18,
}


class PrintedJcgm106Tests(StoredValueMixin):
    """Capability index, inspection outcomes and the printed risk examples."""

    def test_fx_14_jcgm106_capability_expression_14(self) -> None:
        """FX-14-JCGM106: expression (14) equals the normal formula (11)."""
        lower, upper, um = 12.5, 16.3, 0.2375
        cm = measurement_capability_index(lower, upper, um)
        self.assertAlmostEqual(cm, 4.0, places=14)
        for m in (12.5, 13.1, 14.4, 16.0, 16.3, 17.0):
            y = (m - lower) / (upper - lower)
            direct = conformance_probability(m, um, lower=lower, upper=upper)
            self.assertAlmostEqual(
                capability_conformance_probability(y, cm), direct, delta=1e-13
            )
        # Cm >= 4 means u_m <= T / 16
        self.assertAlmostEqual(
            measurement_capability_index(0.0, 1.0, 1.0 / 16.0), 4.0, places=14
        )

    def test_fx_14_jcgm106_central_tenth_for_cm_1(self) -> None:
        """FX-14-JCGM106: Cm = 1 reaches 95 % only for 0.45 <= y <= 0.55."""
        band = central_fraction_for_conformance(1.0, 0.95)
        assert band is not None
        self.assertStored(band[0], "0.45")
        self.assertStored(band[1], "0.55")
        for y in band:
            self.assertAlmostEqual(
                capability_conformance_probability(y, 1.0), 0.95, places=12
            )
        # the central 10 % of the tolerance interval, as printed
        self.assertAlmostEqual(band[1] - band[0], 0.10, delta=0.01)
        # at Cm = 0.5 even the centre misses 95 %
        self.assertIsNone(central_fraction_for_conformance(0.5, 0.95))

    def test_fx_14_jcgm106_resistor_outcomes(self) -> None:
        """FX-14-JCGM106: the four resistor outcomes per 100 items.

        Printed: 90 conform, 10 do not; 83 accepted and 7 rejected among the
        conforming; 1 accepted and 9 rejected among the others; 84 accepted
        and 16 rejected; 83/84 about 99 %; 7/16 about 44 %. The printed list
        subtracts rounded entries, so 83, 84 and 16 are checked within one
        item and the others by rounding.
        """
        out = inspection_outcomes(**RESISTOR)
        self.assertIsInstance(out, InspectionOutcomes)
        ac, rc, an, rn = out.per_hundred()
        self.assertAlmostEqual(ac + rc + an + rn, 100.0, places=10)
        self.assertEqual(round(ac + rc), 90)
        self.assertEqual(round(an + rn), 10)
        self.assertEqual(round(rc), 7)
        self.assertEqual(round(an), 1)
        self.assertEqual(round(rn), 9)
        self.assertLess(abs(ac - 83.0), 1.0)
        self.assertLess(abs(ac + an - 84.0), 1.0)
        self.assertLess(abs(rc + rn - 16.0), 1.0)
        self.assertAlmostEqual(out.conforming_among_accepted, 0.99, delta=0.01)
        self.assertAlmostEqual(out.conforming_among_rejected, 0.44, delta=0.01)
        # stored risks of the fixture
        self.assertStored(out.reject_conforming, "0.069027")
        self.assertStored(out.accept_nonconforming, "0.0098783")
        self.assertStored(ac + rc, "90.442")

    def test_fx_14_global_risk_outcomes_sum_to_conditional(self) -> None:
        """FX-14-GLOBAL-RISK: conditional consumer's risk from the outcomes."""
        out = inspection_outcomes(
            10.0, 1.0, 0.25, lower=8.0, upper=12.0, accept_lower=8.0, accept_upper=12.0
        )
        self.assertStored(out.accept_nonconforming, "0.008006084834")
        self.assertStored(out.reject_conforming, "0.01485088421")
        conditional = out.accept_nonconforming / (
            out.accept_conforming + out.accept_nonconforming
        )
        self.assertStored(conditional, "0.008448312275")
        self.assertAlmostEqual(1.0 - out.conforming_among_accepted, conditional, 14)

    def test_fx_14_jcgm106_risks_against_capability_index(self) -> None:
        """FX-14-JCGM106 (9.5.6): R_C and R_P in % at Cm = 2 and Cm = 10."""
        tolerance = 1.0
        printed = (("2", "0.1", "1.5"), ("10", "0.04", "0.07"))
        for cm_text, rc_text, rp_text in printed:
            cm = float(cm_text)
            rc_printed, rp_printed = float(rc_text), float(rp_text)
            um = tolerance / (4.0 * cm)
            r = global_conformity_risks(0.0, tolerance / 6.0, um, lower=-0.5, upper=0.5)
            self.assertAlmostEqual(
                r.consumer_risk * 100.0, rc_printed, delta=half_unit(rc_text)
            )
            self.assertAlmostEqual(
                r.producer_risk * 100.0, rp_printed, delta=half_unit(rp_text)
            )

    def test_fx_14_jcgm106_bearing_nonconformance_probability(self) -> None:
        """FX-14-JCGM106: gamma(4, 4) mass above 2 um is 0.04238 (printed 0.042)."""
        erlang_tail = math.exp(-8.0) * (1.0 + 8.0 + 32.0 + 512.0 / 6.0)
        r = global_risks_for_prior_density(
            gamma_4_4,
            0.25,
            lower=0.0,
            upper=2.0,
            accept_lower=0.0,
            accept_upper=2.0,
            support_lower=0.0,
        )
        self.assertAlmostEqual(r.probability_nonconforming, erlang_tail, delta=1e-12)
        self.assertStored(r.probability_nonconforming, "0.04238")
        self.assertStored(r.probability_nonconforming, "0.042")

    def test_fx_14_jcgm106_bearing_guard_band_solution(self) -> None:
        """FX-14-JCGM106: r = 0.6563, A = 1.672 um and R_P = 0.07549 for R_C = 0.1 %."""
        a_root = acceptance_upper_for_consumer_risk(
            gamma_4_4,
            0.25,
            lower=0.0,
            upper=2.0,
            accept_lower=0.0,
            target=0.001,
            bracket=(1.0, 2.0),
            support_lower=0.0,
        )
        r = (2.0 - a_root) / (2.0 * 0.25)
        self.assertStored(r, "0.6563")
        self.assertStored(a_root, "1.672")
        # printed: r about 0.65 and A = 1.7 um
        self.assertAlmostEqual(r, 0.65, delta=0.01)
        self.assertAlmostEqual(a_root, 1.7, delta=0.03)
        at_stored = 2.0 - 2.0 * 0.6563 * 0.25
        # expression (23) keeps the lower acceptance limit 0, expression (24)
        # rejects only above A: the printed R_P is the upper rejection alone
        upper_only = global_risks_for_prior_density(
            gamma_4_4,
            0.25,
            lower=0.0,
            upper=2.0,
            accept_lower=-math.inf,
            accept_upper=at_stored,
            support_lower=0.0,
        )
        self.assertStored(upper_only.producer_risk, "0.07549")
        full = global_risks_for_prior_density(
            gamma_4_4,
            0.25,
            lower=0.0,
            upper=2.0,
            accept_lower=0.0,
            accept_upper=at_stored,
            support_lower=0.0,
        )
        self.assertStored(full.consumer_risk, "0.001")
        # readings below zero are also rejected under the stated interval
        self.assertGreater(full.producer_risk, upper_only.producer_risk + 0.01)

    def test_fx_14_jcgm106_bearing_rejected_items_mostly_conform_by_count(self) -> None:
        """FX-14-JCGM106: the conditional share is about 0.64, not R_P itself."""
        at_stored = 2.0 - 2.0 * 0.6563 * 0.25
        r = global_risks_for_prior_density(
            gamma_4_4,
            0.25,
            lower=0.0,
            upper=2.0,
            accept_lower=-math.inf,
            accept_upper=at_stored,
            support_lower=0.0,
        )
        rejected_nonconforming = r.probability_nonconforming - r.consumer_risk
        share = r.producer_risk / (r.producer_risk + rejected_nonconforming)
        self.assertAlmostEqual(share, 0.64, delta=0.01)
        self.assertGreater(share, 5.0 * r.producer_risk)


# --------------------------------------------------------- the retest


SPEC = TwoSidedSpec(8.0, 12.0, 10.0, 1.0, 0.05)
PRIOR = (10.0, 1.0)
NOISE = (0.5, 0.5)


def terminal_loss(mean: float, sd: float, spec: TwoSidedSpec) -> float:
    """Return the smaller expected loss of accept and reject from the formula.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation.
        spec: Limits and losses.

    Returns:
        ``min(fa P(nonconforming), fr P(conforming))``.

    References:
        [EQ-MEAS-CONF-013]. Recomputed here independently of the library.

    """
    pc = N01.cdf((spec.upper - mean) / sd) - N01.cdf((spec.lower - mean) / sd)
    return min(spec.false_accept_loss * (1.0 - pc), spec.false_reject_loss * pc)


def expected_after_by_quadrature(
    mean: float, sd_now: float, sd_after: float, spec: TwoSidedSpec
) -> float:
    """Return the expected terminal loss after a reading by Gauss-Legendre.

    The accepted set is located by this test's own bisection and the
    integral is split there; no bivariate normal function is used.

    Args:
        mean: Current posterior mean.
        sd_now: Current posterior standard deviation.
        sd_after: Posterior standard deviation after the reading.
        spec: Limits and losses.

    Returns:
        ``E loss(m')`` with ``m' ~ N(mean, sd_now^2 - sd_after^2)``.

    References:
        [EQ-MEAS-CONF-013]. Recomputed here independently of the library.

    """
    tau = math.sqrt(sd_now**2 - sd_after**2)
    centre = 0.5 * (spec.lower + spec.upper)
    accept_bar = spec.false_accept_loss / (
        spec.false_accept_loss + spec.false_reject_loss
    )

    def conf(m: float) -> float:
        """Return the conformance probability at posterior mean ``m``.

        References:
            [EQ-MEAS-CONF-001].

        """
        return N01.cdf((spec.upper - m) / sd_after) - N01.cdf(
            (spec.lower - m) / sd_after
        )

    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if conf(centre + mid) >= accept_bar:
            lo = mid
        else:
            hi = mid
    half = lo
    cuts = [mean - 12.0 * tau, centre - half, centre + half, mean + 12.0 * tau]
    cuts = sorted(cuts)
    total = 0.0
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        # composite midpoint rule on 4000 cells; the integrand is smooth here
        n = 4000
        h = (b - a) / n
        acc = 0.0
        for i in range(n):
            m = a + (i + 0.5) * h
            acc += terminal_loss(m, sd_after, spec) * N01.pdf((m - mean) / tau) / tau
        total += acc * h
    return total


class TwoSidedRetestTests(unittest.TestCase):
    """Derived value of an optional second reading, two-sided tolerance."""

    def test_decision_matches_loss_comparison(self) -> None:
        """The action is the cheaper of accept and reject; a tie accepts."""
        d = two_sided_decision(10.0, 0.5, SPEC)
        self.assertEqual(d.action, "accept")
        self.assertAlmostEqual(
            d.expected_loss, terminal_loss(10.0, 0.5, SPEC), delta=1e-15
        )
        far = two_sided_decision(13.0, 0.5, SPEC)
        self.assertEqual(far.action, "reject")
        self.assertAlmostEqual(far.expected_loss, terminal_loss(13.0, 0.5, SPEC), 15)

    def test_closed_form_gain_matches_numerical_integral(self) -> None:
        """The bivariate-normal expected loss equals direct quadrature."""
        s1 = 0.4472135954999579
        sn = 0.5
        s2 = math.sqrt(s1**2 * sn**2 / (s1**2 + sn**2))
        for m1 in (8.0, 8.4, 9.3, 10.0, 11.1, 11.9, 12.4):
            expected = expected_after_by_quadrature(m1, s1, s2, SPEC)
            gain = two_sided_retest_gain(m1, s1, sn, SPEC)
            now = terminal_loss(m1, s1, SPEC)
            self.assertAlmostEqual(gain, now - expected - SPEC.retest_cost, delta=3e-6)

    def test_retest_is_bought_near_each_decision_boundary_only(self) -> None:
        """Two symmetric intervals around the first-stage boundaries; none elsewhere."""
        v = two_sided_retest_value(*PRIOR, *NOISE, SPEC)
        self.assertEqual(len(v.retest_intervals), 2)
        (a1, b1), (a2, b2) = v.retest_intervals
        self.assertAlmostEqual(a1 + b2, 20.0, delta=1e-9)
        self.assertAlmostEqual(b1 + a2, 20.0, delta=1e-9)
        accept = v.first_accept_interval
        assert accept is not None
        # each interval brackets the accept/reject boundary of the first stage
        self.assertTrue(a1 < accept[0] < b1 and a2 < accept[1] < b2)
        for m in (a1, b1, a2, b2):
            self.assertAlmostEqual(
                two_sided_retest_gain(m, v.first_posterior_sd, NOISE[1], SPEC),
                0.0,
                delta=1e-9,
            )
        self.assertLess(two_sided_retest_gain(10.0, v.first_posterior_sd, 0.5, SPEC), 0)
        self.assertLess(two_sided_retest_gain(14.0, v.first_posterior_sd, 0.5, SPEC), 0)

    def test_posterior_sds_and_costs_are_ordered(self) -> None:
        """Two readings sharpen the posterior; the option never has negative value."""
        v = two_sided_retest_value(*PRIOR, *NOISE, SPEC)
        self.assertAlmostEqual(v.first_posterior_sd, math.sqrt(1.0 * 0.25 / 1.25), 14)
        self.assertAlmostEqual(
            v.second_posterior_sd, 1.0 / math.sqrt(1.0 + 4.0 + 4.0), places=14
        )
        self.assertGreater(v.value_of_option, 0.0)
        self.assertAlmostEqual(
            v.expected_cost_one_reading - v.expected_cost_optional_retest,
            v.value_of_option,
            places=14,
        )
        self.assertGreater(v.probability_retest, 0.0)
        self.assertLess(v.probability_retest, 1.0)

    def test_one_reading_cost_matches_quadrature(self) -> None:
        """Expected loss after the first reading equals the numerical integral."""
        v = two_sided_retest_value(*PRIOR, *NOISE, SPEC)
        brute = expected_after_by_quadrature(10.0, 1.0, v.first_posterior_sd, SPEC)
        self.assertAlmostEqual(v.expected_cost_one_reading, brute, delta=3e-6)

    def test_free_retest_equals_value_of_information(self) -> None:
        """With zero cost the option equals the preposterior value of the reading."""
        free = TwoSidedSpec(8.0, 12.0, 10.0, 1.0, 0.0)
        v = two_sided_retest_value(*PRIOR, *NOISE, free)
        both = expected_after_by_quadrature(10.0, 1.0, v.second_posterior_sd, free)
        self.assertAlmostEqual(v.expected_cost_optional_retest, both, delta=5e-6)
        self.assertGreater(v.value_of_option, 0.0)
        self.assertEqual(v.probability_retest, 1.0)

    def test_prohibitive_cost_never_retests(self) -> None:
        """A cost above the largest possible saving removes the retest."""
        dear = TwoSidedSpec(8.0, 12.0, 10.0, 1.0, 50.0)
        v = two_sided_retest_value(*PRIOR, *NOISE, dear)
        self.assertEqual(v.retest_intervals, ())
        self.assertEqual(v.value_of_option, 0.0)
        self.assertEqual(v.probability_retest, 0.0)
        self.assertEqual(v.expected_cost_one_reading, v.expected_cost_optional_retest)

    def test_value_falls_with_cost_and_rises_with_retest_precision(self) -> None:
        """Monotone in the retest cost and in the retest precision."""
        values = []
        for cost in (0.0, 0.05, 0.2):
            spec = TwoSidedSpec(8.0, 12.0, 10.0, 1.0, cost)
            values.append(two_sided_retest_value(*PRIOR, *NOISE, spec).value_of_option)
        self.assertEqual(values, sorted(values, reverse=True))
        sharp = two_sided_retest_value(*PRIOR, 0.5, 0.2, SPEC).value_of_option
        blunt = two_sided_retest_value(*PRIOR, 0.5, 2.0, SPEC).value_of_option
        self.assertGreater(
            sharp, two_sided_retest_value(*PRIOR, *NOISE, SPEC).value_of_option
        )
        self.assertGreater(
            two_sided_retest_value(*PRIOR, *NOISE, SPEC).value_of_option, blunt
        )

    def test_simulation_of_both_policies_within_four_mcse(self) -> None:
        """A seeded simulation of the realised cost agrees with both closed forms."""
        v = two_sided_retest_value(*PRIOR, *NOISE, SPEC)
        rng = random.Random(20261202)
        n = 120_000
        s1 = v.first_posterior_sd
        s2 = v.second_posterior_sd
        w1 = 1.0 / PRIOR[1] ** 2
        costs_one: list[float] = []
        costs_opt: list[float] = []

        def realised(action: str, q: float) -> float:
            """Return the realised decision loss for a true value ``q``.

            References:
                [EQ-MEAS-CONF-013].

            """
            inside = SPEC.lower <= q <= SPEC.upper
            if action == "accept":
                return 0.0 if inside else SPEC.false_accept_loss
            return SPEC.false_reject_loss if inside else 0.0

        for _ in range(n):
            q = rng.gauss(PRIOR[0], PRIOR[1])
            y1 = q + rng.gauss(0.0, NOISE[0])
            w_noise = 1.0 / NOISE[0] ** 2
            m1 = (w1 * PRIOR[0] + w_noise * y1) / (w1 + w_noise)
            one = realised(two_sided_decision(m1, s1, SPEC).action, q)
            costs_one.append(one)
            if any(a <= m1 <= b for a, b in v.retest_intervals):
                y2 = q + rng.gauss(0.0, NOISE[1])
                prec1 = 1.0 / s1**2
                prec2 = 1.0 / NOISE[1] ** 2
                m2 = (prec1 * m1 + prec2 * y2) / (prec1 + prec2)
                costs_opt.append(
                    realised(two_sided_decision(m2, s2, SPEC).action, q)
                    + SPEC.retest_cost
                )
            else:
                costs_opt.append(one)

        def check(values: list[float], expected: float) -> None:
            """Assert the sample mean is within four standard errors.

            References:
                [EQ-MEAS-CONF-013].

            """
            mean = sum(values) / n
            var = sum((x - mean) ** 2 for x in values) / (n - 1)
            self.assertLess(abs(mean - expected), 4.0 * math.sqrt(var / n))

        check(costs_one, v.expected_cost_one_reading)
        check(costs_opt, v.expected_cost_optional_retest)

    def test_invalid_inputs_are_refused(self) -> None:
        """Reversed limits, non-positive losses, noise and grid are refused."""
        with self.assertRaises(ValueError):
            TwoSidedSpec(12.0, 8.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            TwoSidedSpec(8.0, 12.0, 0.0, 1.0)
        with self.assertRaises(ValueError):
            TwoSidedSpec(8.0, 12.0, 1.0, 1.0, -0.1)
        with self.assertRaises(ValueError):
            two_sided_retest_value(10.0, 1.0, 0.0, 0.5, SPEC)
        with self.assertRaises(ValueError):
            two_sided_retest_value(10.0, 1.0, 0.5, 0.5, SPEC, grid_points=5)
        with self.assertRaises(ValueError):
            two_sided_decision(10.0, 0.0, SPEC)


# ------------------------------------------------ correlated pair of items


MODEL = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.5)


class CorrelatedPairTests(unittest.TestCase):
    """Derived posterior, joint conformance and lot risks for two items."""

    def test_posterior_equals_brute_force_grid_normalisation(self) -> None:
        """Mean, standard deviations and correlation from a normalised 2-D grid."""
        model = PairModel((10.0, 10.5), (1.0, 0.8), 0.3, (0.5, 0.4), -0.6)
        y = (10.7, 9.9)
        post = pair_posterior(model, y)
        q11, q12, q22 = model.process_covariance
        e1, e2 = model.error_sd
        rho_e = model.error_correlation
        det_q = q11 * q22 - q12 * q12
        det_e = (e1 * e2) ** 2 * (1.0 - rho_e**2)
        lo, hi, n = 6.5, 13.5, 421
        h = (hi - lo) / (n - 1)
        total = 0.0
        pts = []
        for i in range(n):
            a = lo + i * h
            for j in range(n):
                b = lo + j * h
                d1, d2 = a - model.process_mean[0], b - model.process_mean[1]
                logq = (
                    -0.5 * (q22 * d1 * d1 - 2 * q12 * d1 * d2 + q11 * d2 * d2) / det_q
                )
                r1, r2 = y[0] - a, y[1] - b
                loge = -0.5 * (
                    (
                        e2 * e2 * r1 * r1
                        - 2 * rho_e * e1 * e2 * r1 * r2
                        + e1 * e1 * r2 * r2
                    )
                    / det_e
                    * (1.0)
                )
                w = math.exp(logq + loge)
                pts.append((a, b, w))
                total += w
        m1 = sum(a * w for a, _, w in pts) / total
        m2 = sum(b * w for _, b, w in pts) / total
        c11 = sum((a - m1) ** 2 * w for a, _, w in pts) / total
        c22 = sum((b - m2) ** 2 * w for _, b, w in pts) / total
        c12 = sum((a - m1) * (b - m2) * w for a, b, w in pts) / total
        self.assertAlmostEqual(post.mean[0], m1, delta=1e-9)
        self.assertAlmostEqual(post.mean[1], m2, delta=1e-9)
        self.assertAlmostEqual(post.sd[0], math.sqrt(c11), delta=1e-9)
        self.assertAlmostEqual(post.sd[1], math.sqrt(c22), delta=1e-9)
        self.assertAlmostEqual(post.correlation, c12 / math.sqrt(c11 * c22), delta=1e-9)

    def test_independent_errors_and_process_reduce_to_one_item(self) -> None:
        """No correlation anywhere: the posterior factorises into two items."""
        model = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.0)
        post = pair_posterior(model, (10.4, 9.7))
        w0, wm = 1.0, 1.0 / 0.0625
        expect_sd = math.sqrt(1.0 / (w0 + wm))
        self.assertAlmostEqual(post.sd[0], expect_sd, delta=1e-14)
        self.assertAlmostEqual(post.correlation, 0.0, delta=1e-14)
        self.assertAlmostEqual(
            post.mean[0], (w0 * 10.0 + wm * 10.4) / (w0 + wm), delta=1e-13
        )
        cp = pair_conformance_probabilities(post, lower=8.0, upper=12.0)
        self.assertAlmostEqual(cp.both, cp.first * cp.second, delta=1e-14)

    def test_joint_conformance_matches_tensor_quadrature(self) -> None:
        """The bivariate rectangle probability equals a 2-D Gauss-Legendre sum."""
        model = PairModel((10.0, 10.0), (1.0, 1.0), 0.4, (0.5, 0.5), 0.7)
        post = pair_posterior(model, (11.6, 8.5))
        cp = pair_conformance_probabilities(post, lower=8.0, upper=12.0)
        n = 400
        h = 4.0 / n
        sd1, sd2, rho = post.sd[0], post.sd[1], post.correlation
        det = 1.0 - rho * rho
        simpson = [
            1.0 if k in (0, n) else (4.0 if k % 2 else 2.0) for k in range(n + 1)
        ]
        total = 0.0
        for i in range(n + 1):
            z1 = (8.0 + i * h - post.mean[0]) / sd1
            for j in range(n + 1):
                z2 = (8.0 + j * h - post.mean[1]) / sd2
                q = (z1 * z1 - 2 * rho * z1 * z2 + z2 * z2) / det
                total += simpson[i] * simpson[j] * math.exp(-0.5 * q)
        brute = total * (h / 3.0) ** 2 / (2 * math.pi * sd1 * sd2 * math.sqrt(det))
        self.assertAlmostEqual(cp.both, brute, delta=1e-8)
        # marginals equal the single-item formula
        self.assertAlmostEqual(
            cp.first,
            conformance_probability(post.mean[0], sd1, lower=8.0, upper=12.0),
            delta=1e-13,
        )
        self.assertLessEqual(cp.both, min(cp.first, cp.second) + 1e-15)

    def test_positive_correlation_raises_joint_probability(self) -> None:
        """Both items near the same limit conform together more often."""
        weak = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.5, 0.5), 0.0)
        strong = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.5, 0.5), 0.9)
        y = (11.8, 11.8)
        cw = pair_conformance_probabilities(
            pair_posterior(weak, y), lower=8.0, upper=12.0
        )
        cs = pair_conformance_probabilities(
            pair_posterior(strong, y), lower=8.0, upper=12.0
        )
        self.assertGreater(cs.both, cs.independent_both)
        self.assertGreater(cs.both - cs.independent_both, cw.both - cw.independent_both)

    def test_independent_lot_risks_factorise_exactly(self) -> None:
        """FX-14-GLOBAL-RISK: with no correlation the lot is the item squared."""
        model = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.0)
        lot = pair_global_risks(
            model, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        one = inspection_outcomes(
            10.0, 1.0, 0.25, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        p_acc = one.accept_conforming + one.accept_nonconforming
        p_conf = one.accept_conforming + one.reject_conforming
        self.assertAlmostEqual(lot.probability_accept, p_acc**2, delta=1e-11)
        self.assertAlmostEqual(lot.probability_both_conforming, p_conf**2, delta=1e-11)
        self.assertAlmostEqual(
            lot.accept_and_both_conforming, one.accept_conforming**2, delta=1e-11
        )
        self.assertAlmostEqual(
            lot.consumer_risk, p_acc**2 - one.accept_conforming**2, delta=1e-11
        )
        self.assertAlmostEqual(
            lot.producer_risk, p_conf**2 - one.accept_conforming**2, delta=1e-11
        )

    def test_quadrature_order_is_converged(self) -> None:
        """Doubling the nodes changes the lot risks by less than 1e-12."""
        a = pair_global_risks(
            MODEL, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5, order=48
        )
        b = pair_global_risks(
            MODEL, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5, order=96
        )
        self.assertAlmostEqual(a.consumer_risk, b.consumer_risk, delta=1e-12)
        self.assertAlmostEqual(a.producer_risk, b.producer_risk, delta=1e-12)

    def test_correlated_lot_risks_within_four_mcse(self) -> None:
        """A seeded simulation of 250000 lots agrees with the quadrature."""
        model = PairModel((10.0, 10.0), (1.0, 1.0), 0.3, (0.25, 0.25), 0.8)
        lot = pair_global_risks(
            model, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        rng = random.Random(20261203)
        n = 250_000
        consumer = producer = accept = 0
        for _ in range(n):
            z = rng.gauss(0.0, 1.0)
            q1 = 10.0 + z
            q2 = 10.0 + 0.3 * z + math.sqrt(1.0 - 0.09) * rng.gauss(0.0, 1.0)
            shared = rng.gauss(0.0, 1.0)
            c = math.sqrt(0.8)
            d = math.sqrt(0.2)
            y1 = q1 + 0.25 * (c * shared + d * rng.gauss(0.0, 1.0))
            y2 = q2 + 0.25 * (c * shared + d * rng.gauss(0.0, 1.0))
            ok = 8.0 <= q1 <= 12.0 and 8.0 <= q2 <= 12.0
            acc = 8.5 <= y1 <= 11.5 and 8.5 <= y2 <= 11.5
            accept += acc
            consumer += acc and not ok
            producer += (not acc) and ok

        def mcse(p: float) -> float:
            """Return the binomial standard error of a proportion.

            References:
                [EQ-MEAS-CONF-014].

            """
            return math.sqrt(p * (1.0 - p) / n)

        self.assertLess(
            abs(accept / n - lot.probability_accept), 4 * mcse(lot.probability_accept)
        )
        self.assertLess(
            abs(consumer / n - lot.consumer_risk), 4 * mcse(lot.consumer_risk)
        )
        self.assertLess(
            abs(producer / n - lot.producer_risk), 4 * mcse(lot.producer_risk)
        )

    def test_error_correlation_changes_lot_risk_but_not_item_risk(self) -> None:
        """Marginal item risks are free of the correlation; the lot's are not."""
        none = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.0)
        shared = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.9)
        kwargs = {
            "lower": 8.0,
            "upper": 12.0,
            "accept_lower": 8.5,
            "accept_upper": 11.5,
        }
        a = pair_global_risks(none, **kwargs)
        b = pair_global_risks(shared, **kwargs)
        item = global_conformity_risks(
            10.0, 1.0, 0.25, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        # per-item acceptance probability is the same for both models
        self.assertAlmostEqual(
            math.sqrt(a.probability_accept), item.probability_accept, delta=1e-11
        )
        self.assertNotAlmostEqual(
            a.probability_accept, b.probability_accept, delta=1e-4
        )
        self.assertGreater(b.probability_accept, a.probability_accept)
        # joint probabilities add up
        for r in (a, b):
            self.assertAlmostEqual(
                r.consumer_risk + r.accept_and_both_conforming, r.probability_accept
            )

    def test_invalid_pair_inputs_are_refused(self) -> None:
        """Bad correlations, singular readings and open acceptance limits."""
        with self.assertRaises(ValueError):
            PairModel((0.0, 0.0), (1.0, 1.0), 1.5, (1.0, 1.0), 0.0)
        with self.assertRaises(ValueError):
            PairModel((0.0, 0.0), (1.0, 1.0), 1.0, (1.0, 1.0), 1.0)
        with self.assertRaises(ValueError):
            PairModel((0.0, 0.0), (0.0, 1.0), 0.0, (1.0, 1.0), 0.0)
        post = pair_posterior(MODEL, (10.0, 10.0))
        with self.assertRaises(ValueError):
            pair_conformance_probabilities(post)
        with self.assertRaises(ValueError):
            pair_conformance_probabilities(post, lower=12.0, upper=8.0)
        with self.assertRaises(ValueError):
            pair_global_risks(
                MODEL,
                lower=8.0,
                upper=12.0,
                accept_lower=8.5,
                accept_upper=math.inf,
            )
        with self.assertRaises(ValueError):
            pair_global_risks(MODEL, lower=8.0, upper=12.0, order=4)


if __name__ == "__main__":
    unittest.main()
