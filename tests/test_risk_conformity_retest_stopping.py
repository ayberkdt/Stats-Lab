"""Tests for a retest rule for shaped regions and stopping with a heavy-tailed error.

No roadmap fixture covers these results; every expected number is recomputed here by a
different route or checked by seeded simulation within four standard errors, which is
never used as an expected value. The retest rule is compared with the single-reading
risks of ``uncertis.engineering.risk.region_global_risks`` when the doubt zone is empty,
with the probabilities of the first reading as region probabilities, with a conditioning
on the first reading in polar coordinates for circles, and with simulation for an
ellipse and a triangle. The stopping rule is compared with
``uncertis.engineering.risk.global_risks_nonnormal`` for one reading, with a recursion
on the sufficient statistic for a normal error, with the prior average of its operating
characteristic, and with simulation.

References:
    [EQ-MEAS-CONF-090], [EQ-MEAS-CONF-091], [EQ-MEAS-CONF-092],
    [EQ-MEAS-CONF-093].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.engineering.risk import (
    ConvexPolygon,
    Ellipse,
    global_risks_nonnormal,
    laplace_reading_error,
    normal_error,
    normal_reading_error,
    region_global_risks,
    region_probability,
    region_retest_risks,
    simulate_region_retest,
    simulate_stopping_rule,
    specific_risks_nonnormal,
    stopping_operating_characteristic,
    stopping_rule_risks,
    student_t_error,
    student_t_reading_error,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule

_STANDARD = NormalDist()
_SQ = ((0.25, 0.05), (0.05, 0.16))
_SE = ((0.04, 0.01), (0.01, 0.03))


def within_se(testcase: unittest.TestCase, est: float, se: float, exact: float) -> None:
    """Assert that an estimate is within four standard errors of a value.

    Args:
        testcase: The test case.
        est: Simulated estimate.
        se: Its standard error.
        exact: The value computed by quadrature.

    References:
        [EQ-MEAS-CONF-090]. No mathematical equation is evaluated.

    """
    testcase.assertLessEqual(abs(est - exact), 4.0 * se + 1e-12)


class TestRegionRetest(unittest.TestCase):
    """Retest rule for elliptical and polygonal regions."""

    def test_empty_doubt_zone_equals_single_reading(self) -> None:
        """Both scales one give the risks of ``region_global_risks`` (1e-12)."""
        tol = Ellipse((0.0, 0.0), 1.0, 0.7, 0.3)
        acc = Ellipse((0.0, 0.0), 0.9, 0.63, 0.3)
        one = region_global_risks(tol, acc, (0.0, 0.0), _SQ, _SE)
        r = region_retest_risks(tol, acc, (0.0, 0.0), _SQ, _SE)
        self.assertAlmostEqual(r.consumer_risk, one.consumer_risk, delta=1e-12)
        self.assertAlmostEqual(r.producer_risk, one.producer_risk, delta=1e-12)
        self.assertEqual(r.expected_readings, 1.0)

    def test_nearly_empty_doubt_zone_is_continuous(self) -> None:
        """A doubt zone of relative width 1e-6 changes the risks by under 1e-5."""
        tol = ConvexPolygon(((-1.0, -0.8), (1.1, -0.7), (0.1, 0.9)))
        acc = tol.scaled(0.85)
        one = region_global_risks(tol, acc, (0.1, 0.0), _SQ, _SE, order=8)
        r = region_retest_risks(
            tol,
            acc,
            (0.1, 0.0),
            _SQ,
            _SE,
            inner_scale=1.0,
            outer_scale=1.000001,
            order=8,
        )
        self.assertAlmostEqual(r.consumer_risk, one.consumer_risk, delta=1e-5)
        self.assertAlmostEqual(r.producer_risk, one.producer_risk, delta=1e-5)
        self.assertLess(r.expected_readings - 1.0, 1e-4)

    def test_first_reading_probabilities_are_region_probabilities(self) -> None:
        """The first-step probabilities are region probabilities (1e-12)."""
        tol = Ellipse((0.0, 0.0), 1.0, 0.7, 0.3)
        acc = Ellipse((0.0, 0.0), 0.9, 0.63, 0.3)
        r = region_retest_risks(
            tol, acc, (0.0, 0.0), _SQ, _SE, inner_scale=0.8, outer_scale=1.25, order=8
        )
        s1 = tuple(tuple(_SQ[i][j] + _SE[i][j] for j in range(2)) for i in range(2))
        p_in = region_probability(acc.scaled(0.8), (0.0, 0.0), s1, order=8)
        p_out = region_probability(acc.scaled(1.25), (0.0, 0.0), s1, order=8)
        self.assertAlmostEqual(r.accept_at_first, p_in, delta=1e-12)
        self.assertAlmostEqual(r.probability_retest, p_out - p_in, delta=1e-12)
        self.assertAlmostEqual(r.expected_readings, 1.0 + p_out - p_in, delta=1e-12)
        self.assertAlmostEqual(
            r.probability_accept, r.accept_at_first + r.accept_after_retest, delta=1e-12
        )
        both = r.accept_and_conform
        self.assertAlmostEqual(
            r.consumer_risk, r.probability_accept - both, delta=1e-12
        )
        self.assertAlmostEqual(
            r.producer_risk, r.probability_conform - both, delta=1e-12
        )

    def test_circle_acceptance_by_conditioning_on_first_reading(self) -> None:
        """P(accept) for circles equals a polar integral given the first reading."""
        centre = (0.2, -0.1)
        radius = 1.0
        tol = Ellipse(centre, radius, radius)
        acc = Ellipse(centre, 0.9, 0.9)
        sq = ((0.2, 0.04), (0.04, 0.15))
        se = ((0.05, -0.01), (-0.01, 0.04))
        mu = (0.1, 0.0)
        inner, outer = 0.8, 1.3
        r = region_retest_risks(
            tol, acc, mu, sq, se, inner_scale=inner, outer_scale=outer, about=centre
        )
        # route 2: condition on y1, then ybar | y1 ~ N((y1 + m1) / 2, (S1 + Se) / 4)
        sy = tuple(tuple(sq[i][j] + se[i][j] for j in range(2)) for i in range(2))
        det = sq[0][0] * sq[1][1] - sq[0][1] ** 2
        pq = ((sq[1][1] / det, -sq[0][1] / det), (-sq[0][1] / det, sq[0][0] / det))
        dete = se[0][0] * se[1][1] - se[0][1] ** 2
        pe = ((se[1][1] / dete, -se[0][1] / dete), (-se[0][1] / dete, se[0][0] / dete))
        prec = tuple(tuple(pq[i][j] + pe[i][j] for j in range(2)) for i in range(2))
        dp = prec[0][0] * prec[1][1] - prec[0][1] ** 2
        s1 = ((prec[1][1] / dp, -prec[0][1] / dp), (-prec[0][1] / dp, prec[0][0] / dp))
        cov2 = tuple(
            tuple(0.25 * (s1[i][j] + se[i][j]) for j in range(2)) for i in range(2)
        )
        det_y = sy[0][0] * sy[1][1] - sy[0][1] ** 2
        inv_y = (
            (sy[1][1] / det_y, -sy[0][1] / det_y),
            (-sy[0][1] / det_y, sy[0][0] / det_y),
        )
        nodes, weights = _legendre_rule(12)
        total = 0.0
        r_lo, r_hi = inner * 0.9, outer * 0.9
        for rn, rw in zip(nodes, weights, strict=True):
            rad = 0.5 * (r_hi - r_lo) * rn + 0.5 * (r_hi + r_lo)
            for tn, tw in zip(nodes, weights, strict=True):
                th = math.pi * (tn + 1.0)
                y = (centre[0] + rad * math.cos(th), centre[1] + rad * math.sin(th))
                d = (y[0] - mu[0], y[1] - mu[1])
                quad = d[0] * (inv_y[0][0] * d[0] + inv_y[0][1] * d[1]) + d[1] * (
                    inv_y[1][0] * d[0] + inv_y[1][1] * d[1]
                )
                dens = math.exp(-0.5 * quad) / (2.0 * math.pi * math.sqrt(det_y))
                m1 = (
                    s1[0][0]
                    * (
                        pq[0][0] * mu[0]
                        + pq[0][1] * mu[1]
                        + pe[0][0] * y[0]
                        + pe[0][1] * y[1]
                    )
                    + s1[0][1]
                    * (
                        pq[1][0] * mu[0]
                        + pq[1][1] * mu[1]
                        + pe[1][0] * y[0]
                        + pe[1][1] * y[1]
                    ),
                    s1[1][0]
                    * (
                        pq[0][0] * mu[0]
                        + pq[0][1] * mu[1]
                        + pe[0][0] * y[0]
                        + pe[0][1] * y[1]
                    )
                    + s1[1][1]
                    * (
                        pq[1][0] * mu[0]
                        + pq[1][1] * mu[1]
                        + pe[1][0] * y[0]
                        + pe[1][1] * y[1]
                    ),
                )
                mean2 = (0.5 * (y[0] + m1[0]), 0.5 * (y[1] + m1[1]))
                pa = region_probability(acc, mean2, cov2, order=10)
                total += 0.5 * (r_hi - r_lo) * rw * math.pi * tw * rad * dens * pa
        # the doubt annulus here is between radius inner*0.9 and outer*0.9
        self.assertAlmostEqual(r.accept_after_retest, total, delta=5e-5)

    def test_simulation_ellipse_and_triangle(self) -> None:
        """Risks and readings agree with seeded simulation within four SE."""
        cases = [
            (
                Ellipse((0.0, 0.0), 1.0, 0.7, 0.3),
                Ellipse((0.0, 0.0), 0.9, 0.63, 0.3),
                (0.0, 0.0),
                0.8,
                1.2,
            ),
            (
                ConvexPolygon(((-1.0, -0.8), (1.1, -0.7), (0.1, 0.9))),
                ConvexPolygon(((-1.0, -0.8), (1.1, -0.7), (0.1, 0.9))).scaled(0.85),
                (0.1, 0.0),
                0.7,
                1.3,
            ),
        ]
        for tol, acc, mu, lo, hi in cases:
            exact = region_retest_risks(
                tol, acc, mu, _SQ, _SE, inner_scale=lo, outer_scale=hi, order=8
            )
            sim = simulate_region_retest(
                tol, acc, mu, _SQ, _SE, 12000, 5, inner_scale=lo, outer_scale=hi
            )
            within_se(self, sim.consumer_risk, sim.consumer_se, exact.consumer_risk)
            within_se(self, sim.producer_risk, sim.producer_se, exact.producer_risk)
            within_se(
                self, sim.probability_accept, sim.accept_se, exact.probability_accept
            )
            within_se(
                self, sim.expected_readings, sim.readings_se, exact.expected_readings
            )

    def test_retest_shortens_the_gap_to_two_readings(self) -> None:
        """A wide doubt zone lowers the consumer's risk below the single reading."""
        tol = Ellipse((0.0, 0.0), 1.0, 0.7, 0.3)
        acc = Ellipse((0.0, 0.0), 1.0, 0.7, 0.3)
        one = region_global_risks(tol, acc, (0.0, 0.0), _SQ, _SE, order=8)
        r = region_retest_risks(
            tol, acc, (0.0, 0.0), _SQ, _SE, inner_scale=0.6, outer_scale=1.5, order=8
        )
        self.assertLess(r.consumer_risk, one.consumer_risk)
        self.assertGreater(r.expected_readings, 1.0)

    def test_validation(self) -> None:
        """Scales out of range and bad covariances are rejected."""
        tol = Ellipse((0.0, 0.0), 1.0, 0.7)
        with self.assertRaises(ValueError):
            region_retest_risks(tol, tol, (0.0, 0.0), _SQ, _SE, inner_scale=1.1)
        with self.assertRaises(ValueError):
            region_retest_risks(tol, tol, (0.0, 0.0), _SQ, _SE, outer_scale=0.9)
        with self.assertRaises(ValueError):
            region_retest_risks(tol, tol, (0.0, 0.0), ((1.0, 2.0), (2.0, 1.0)), _SE)
        with self.assertRaises(ValueError):
            simulate_region_retest(tol, tol, (0.0, 0.0), _SQ, _SE, 1, 1)


def _accept_interval(
    law_t: bool, cut: float, lower: float, upper: float
) -> tuple[float, float]:
    """Return the readings whose single-reading conformance probability is ``cut``.

    Args:
        law_t: Student-t error with 5 degrees of freedom if true, else normal.
        cut: The threshold.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.

    Returns:
        The two ends of the accepted set of readings (prior ``N(0, 1)``).

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    law = student_t_error(1.0, 5.0) if law_t else normal_error(1.0)

    def f(y: float) -> float:
        """Return the conformance probability at a reading.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        return specific_risks_nonnormal(
            y, 0.0, 1.0, law, lower=lower, upper=upper
        ).conformance_probability

    a, b = -4.0, 6.0
    for _ in range(40):
        m1, m2 = a + (b - a) / 3.0, b - (b - a) / 3.0
        if f(m1) < f(m2):
            a = m1
        else:
            b = m2
    peak = 0.5 * (a + b)

    def root(x0: float, x1: float) -> float:
        """Bisect for the threshold crossing.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        for _ in range(40):
            mid = 0.5 * (x0 + x1)
            if (f(mid) >= cut) == (f(x0) >= cut):
                x0 = mid
            else:
                x1 = mid
        return 0.5 * (x0 + x1)

    return root(peak, peak - 10.0), root(peak, peak + 10.0)


def _normal_two_readings(
    cut_accept: float,
    cut_reject: float,
    final_cut: float,
    lower: float,
    upper: float,
) -> tuple[float, float, float]:
    """Return ``P(accept)``, ``E[N]`` and the consumer's risk for two normal readings.

    The prior is ``N(0, 1)`` and the error ``N(0, 1)``. The conformance
    probability of a normal state is symmetric and unimodal in its mean about
    the middle of the tolerance interval, so every accepted set of readings is
    an interval found by bisection on the half-width; the remaining integrals
    are smooth and use a fine composite Gauss-Legendre rule.

    Args:
        cut_accept: Accept at the first reading when ``p >= cut_accept``.
        cut_reject: Reject at the first reading when ``p <= cut_reject``.
        final_cut: Accept at the second reading when ``p >= final_cut``.
        lower: Lower tolerance limit.
        upper: Upper tolerance limit.

    Returns:
        ``(P(accept), E[N], P(accept and not conform))``.

    References:
        [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

    """
    cdf = _STANDARD.cdf
    mid = 0.5 * (lower + upper)

    def prob(m: float, sd: float) -> float:
        """Return the conformance probability of a normal state.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        return cdf((upper - m) / sd) - cdf((lower - m) / sd)

    def delta(cut: float, sd: float) -> float:
        """Return the half-width of the means with ``p >= cut``.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        lo, hi = 0.0, 50.0
        for _ in range(200):
            m = 0.5 * (lo + hi)
            if prob(mid + m, sd) >= cut:
                lo = m
            else:
                hi = m
        return lo

    def integrate(f: Callable[[float], float], a: float, b: float) -> float:
        """Integrate by 60 Gauss-Legendre panels of 12 nodes.

        References:
            [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

        """
        nodes, weights = _legendre_rule(12)
        h = (b - a) / 60
        return math.fsum(
            0.5 * h * w * f(a + (k + 0.5) * h + 0.5 * h * x)
            for k in range(60)
            for x, w in zip(nodes, weights, strict=True)
        )

    sd1, sd2 = math.sqrt(0.5), math.sqrt(1.0 / 3.0)
    sdp = math.sqrt(1.5)
    d_acc, d_rej = delta(cut_accept, sd1), delta(cut_reject, sd1)
    d_last = delta(min(cut_accept, final_cut), sd2)
    pdf1 = lambda y: _STANDARD.pdf(y / math.sqrt(2.0)) / math.sqrt(2.0)  # noqa: E731
    a1 = (2.0 * (mid - d_acc), 2.0 * (mid + d_acc))
    acc = cdf(a1[1] / math.sqrt(2.0)) - cdf(a1[0] / math.sqrt(2.0))
    cons = integrate(lambda y: pdf1(y) * (1.0 - prob(0.5 * y, sd1)), *a1)
    reads = 1.0
    for lo, hi in (
        (2.0 * (mid + d_acc), 2.0 * (mid + d_rej)),
        (2.0 * (mid - d_rej), 2.0 * (mid - d_acc)),
    ):
        reads += cdf(hi / math.sqrt(2.0)) - cdf(lo / math.sqrt(2.0))

        def inner(y1: float, part: int) -> float:
            """Return the density of ``y1`` times a second-reading integral.

            References:
                [EQ-MEAS-CONF-092]. No mathematical equation is evaluated.

            """
            m1 = 0.5 * y1
            y2a, y2b = 3.0 * (mid - d_last) - y1, 3.0 * (mid + d_last) - y1
            if part == 0:
                mass = cdf((y2b - m1) / sdp) - cdf((y2a - m1) / sdp)
            else:
                mass = integrate(
                    lambda y2: (
                        _STANDARD.pdf((y2 - m1) / sdp)
                        / sdp
                        * (1.0 - prob((y1 + y2) / 3.0, sd2))
                    ),
                    y2a,
                    y2b,
                )
            return pdf1(y1) * mass

        acc += integrate(lambda y: inner(y, 0), lo, hi)
        cons += integrate(lambda y: inner(y, 1), lo, hi)
    return acc, reads, cons


class TestStoppingRule(unittest.TestCase):
    """Posterior-probability stopping with a Student-t or Laplace error."""

    def test_one_reading_equals_global_risks_nonnormal(self) -> None:
        """One reading equals the single-reading acceptance interval risks."""
        for use_t, tol in ((True, 1.2e-2),):
            lo, hi = _accept_interval(use_t, 0.9, -1.0, 1.5)
            law_old = student_t_error(1.0, 5.0) if use_t else normal_error(1.0)
            ref = global_risks_nonnormal(
                0.0,
                1.0,
                law_old,
                lower=-1.0,
                upper=1.5,
                accept_lower=lo,
                accept_upper=hi,
            )
            law = (
                student_t_reading_error(1.0, 5.0)
                if use_t
                else normal_reading_error(1.0)
            )
            out = stopping_rule_risks(
                0.0,
                1.0,
                law,
                -1.0,
                1.5,
                accept_bound=0.9,
                reject_bound=0.0,
                max_readings=1,
                final_cut=0.9,
                reading_panels=24,
            )
            self.assertAlmostEqual(
                out.probability_accept, ref.probability_accept, delta=tol
            )
            self.assertAlmostEqual(out.consumer_risk, ref.consumer_risk, delta=tol)
            self.assertAlmostEqual(out.producer_risk, ref.producer_risk, delta=tol)
            self.assertAlmostEqual(
                out.probability_conform, ref.probability_conforming, delta=1e-9
            )

    def test_normal_error_two_readings_by_sufficient_statistic(self) -> None:
        """Two normal readings equal the recursion on the posterior mean."""
        acc, reads, cons = _normal_two_readings(0.9, 0.1, 0.5, -1.0, 1.5)
        out = stopping_rule_risks(
            0.0,
            1.0,
            normal_reading_error(1.0),
            -1.0,
            1.5,
            accept_bound=0.9,
            reject_bound=0.1,
            max_readings=2,
            reading_panels=24,
        )
        self.assertAlmostEqual(out.probability_accept, acc, delta=4e-3)
        self.assertAlmostEqual(out.expected_readings, reads, delta=6e-3)
        self.assertAlmostEqual(out.consumer_risk, cons, delta=4e-3)

    def test_probabilities_add_up(self) -> None:
        """Accept plus reject is one and the count distribution has mean E[N]."""
        for law in (
            student_t_reading_error(1.0, 5.0),
            laplace_reading_error(1.0),
        ):
            out = stopping_rule_risks(
                0.0,
                1.0,
                law,
                -1.0,
                1.5,
                accept_bound=0.9,
                reject_bound=0.1,
                max_readings=3,
            )
            self.assertAlmostEqual(out.total_probability, 1.0, delta=3e-3)
            self.assertAlmostEqual(
                sum(out.readings_distribution), out.total_probability, delta=1e-12
            )
            self.assertAlmostEqual(
                out.expected_readings,
                sum((k + 1) * v for k, v in enumerate(out.readings_distribution)),
                delta=1e-12,
            )

    def test_simulation_student_t_and_laplace(self) -> None:
        """The rule agrees with seeded simulation within four standard errors."""
        for law in (student_t_reading_error(1.0, 5.0), laplace_reading_error(1.0)):
            kw = {"accept_bound": 0.9, "reject_bound": 0.1, "max_readings": 3}
            out = stopping_rule_risks(0.0, 1.0, law, -1.0, 1.5, **kw)
            sim = simulate_stopping_rule(0.0, 1.0, law, -1.0, 1.5, 1500, 11, **kw)
            within_se(
                self, sim.probability_accept, sim.accept_se, out.probability_accept
            )
            within_se(self, sim.consumer_risk, sim.consumer_se, out.consumer_risk)
            within_se(self, sim.producer_risk, sim.producer_se, out.producer_risk)
            within_se(
                self, sim.expected_readings, sim.readings_se, out.expected_readings
            )

    def test_operating_characteristic_prior_average_and_simulation(self) -> None:
        """The prior average of the operating characteristic is the acceptance."""
        law = student_t_reading_error(1.0, 5.0)
        kw = {"accept_bound": 0.9, "reject_bound": 0.1, "max_readings": 2}
        out = stopping_rule_risks(0.0, 1.0, law, -1.0, 1.5, reading_panels=12, **kw)
        nodes, weights = _legendre_rule(16)
        acc = reads = 0.0
        for x, w in zip(nodes, weights, strict=True):
            q = 6.0 * x
            dens = 6.0 * w * _STANDARD.pdf(q)
            oc = stopping_operating_characteristic(
                q, 0.0, 1.0, law, -1.0, 1.5, reading_panels=12, **kw
            )
            acc += dens * oc.probability_accept
            reads += dens * oc.expected_readings
            self.assertAlmostEqual(oc.total_probability, 1.0, delta=3e-3)
        self.assertAlmostEqual(acc, out.probability_accept, delta=1e-2)
        self.assertAlmostEqual(reads, out.expected_readings, delta=2e-2)
        oc = stopping_operating_characteristic(
            0.4, 0.0, 1.0, law, -1.0, 1.5, reading_panels=16, **kw
        )
        sim = simulate_stopping_rule(
            0.0, 1.0, law, -1.0, 1.5, 4000, 3, true_value=0.4, **kw
        )
        within_se(self, sim.probability_accept, sim.accept_se, oc.probability_accept)
        within_se(self, sim.expected_readings, sim.readings_se, oc.expected_readings)

    def test_normal_limit_of_student_t(self) -> None:
        """As the degrees of freedom grow the results tend to the normal error."""
        kw = {
            "accept_bound": 0.9,
            "reject_bound": 0.1,
            "max_readings": 2,
            "reading_panels": 12,
        }
        base = stopping_rule_risks(0.0, 1.0, normal_reading_error(1.0), -1.0, 1.5, **kw)
        gaps = []
        for nu in (8.0, 80.0, 8000.0, 800000.0):
            out = stopping_rule_risks(
                0.0, 1.0, student_t_reading_error(1.0, nu), -1.0, 1.5, **kw
            )
            gaps.append(
                max(
                    abs(out.probability_accept - base.probability_accept),
                    abs(out.consumer_risk - base.consumer_risk),
                    abs(out.expected_readings - base.expected_readings),
                )
            )
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])
        self.assertLess(gaps[2], 1e-5)
        self.assertLess(gaps[3], 1e-7)

    def test_heavy_tails_change_the_rule(self) -> None:
        """A Student-t error with 5 degrees of freedom differs from the normal."""
        kw = {"accept_bound": 0.9, "reject_bound": 0.1, "max_readings": 2}
        a = stopping_rule_risks(0.0, 1.0, normal_reading_error(1.0), -1.0, 1.5, **kw)
        b = stopping_rule_risks(
            0.0, 1.0, student_t_reading_error(1.0, 5.0), -1.0, 1.5, **kw
        )
        self.assertGreater(abs(a.expected_readings - b.expected_readings), 0.02)

    def test_validation(self) -> None:
        """Invalid laws and rule parameters are rejected."""
        law = normal_reading_error(1.0)
        with self.assertRaises(ValueError):
            student_t_reading_error(1.0, 2.0)
        with self.assertRaises(ValueError):
            laplace_reading_error(0.0)
        base = {"accept_bound": 0.9, "reject_bound": 0.1, "max_readings": 2}
        with self.assertRaises(ValueError):
            stopping_rule_risks(0.0, 1.0, law, 1.0, 0.0, **base)
        with self.assertRaises(ValueError):
            stopping_rule_risks(
                0.0,
                1.0,
                law,
                -1.0,
                1.0,
                accept_bound=0.1,
                reject_bound=0.9,
                max_readings=2,
            )
        with self.assertRaises(ValueError):
            stopping_rule_risks(
                0.0,
                1.0,
                law,
                -1.0,
                1.0,
                accept_bound=0.9,
                reject_bound=0.1,
                max_readings=9,
            )
        with self.assertRaises(ValueError):
            simulate_stopping_rule(0.0, 1.0, law, -1.0, 1.0, 1, 1, **base)


if __name__ == "__main__":
    unittest.main()
