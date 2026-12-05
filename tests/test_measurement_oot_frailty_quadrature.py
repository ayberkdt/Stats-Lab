"""Tests for the gamma shared frailty of narrow-interval groups by quadrature.

The roadmap catalogue has no fixture for this model, so no test carries an
``FX-`` identifier. Most expected numbers are recomputed in the test by a route
that does not use the code under test; the checks that compare the code with
itself are named as such (self-consistency checks):

- the rule against the raw moments ``E Z^j = prod_(i<j) (1 + i theta)`` of the
  gamma law, the Laplace transform ``E exp(-s Z) = (1 + theta s)^(-1/theta)``
  and a ``2 x 2`` matrix whose eigenvalues are known;
- the likelihood against the closed form of
  :func:`uncertis.measurement.traceability.oot_frailty_imperfect.frailty_weibull_loglikelihood`
  for groups that it accepts, the closed forms of a group of one record, an
  adaptive Simpson integral over the frailty written in this file with the
  standard library only (for groups of 8 to 20 narrow intervals that the
  closed form refuses), and the interval-censored Weibull likelihood for a
  vanishing variance;
- the scores against the analytic scores of the closed form (independent) and
  against central differences of the public likelihood (a self-consistency
  check, sound because the likelihood is checked independently above);
- the slope of the log-likelihood at zero variance against the closed-form
  and interval-censored likelihoods (independent) and, for the narrow-group
  slope check, against the difference quotient of the quadrature likelihood
  itself (self-consistency);
- the fit against the closed-form fit (independent) and, as self-consistency
  checks, against zero scores computed by central differences of the public
  likelihood, no better neighbour, second differences of the public
  likelihood for the covariance, the survival function against the rule of
  :func:`gamma_frailty_rule`, and the truth within its standard errors on
  seeded data.

Simulation (a seeded generator of groups) is only compared within a stated
number of standard errors and is never an expected value.

References:
    [REF-KLEIN-MOESCHBERGER-2003], [EQ-MEAS-TRC-030], [EQ-MEAS-TRC-070],
    [EQ-MEAS-TRC-071], [EQ-MEAS-TRC-130], [EQ-MEAS-TRC-131],
    [EQ-MEAS-TRC-132], [EQ-MEAS-TRC-133], [EQ-MEAS-TRC-134].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable

from uncertis.measurement import (
    IntervalOotRecord,
    fit_frailty_weibull,
    fit_quadrature_frailty,
    frailty_variance_slope,
    frailty_weibull_loglikelihood,
    frailty_weibull_scores,
    gamma_frailty_rule,
    interval_weibull_loglikelihood,
    quadrature_frailty_loglikelihood,
    quadrature_frailty_scores,
)
from uncertis.measurement.traceability import oot_frailty_quadrature as quad_module

R = IntervalOotRecord

CLOSED_FORM_SETS = [(2.0, 1.8, 0.6), (1.5, 2.5, 0.05), (2.5, 0.8, 2.5)]


def draw_groups(
    rng: random.Random,
    n_groups: int,
    size: int,
    eta: float,
    beta: float,
    theta: float,
    step: float,
    horizon: float,
) -> list[list[IntervalOotRecord]]:
    """Draw interval records of groups that share a gamma frailty.

    Args:
        rng: Random source.
        n_groups: Number of groups.
        size: Records per group.
        eta: Conditional scale.
        beta: Conditional shape.
        theta: Variance of the frailty (positive).
        step: Distance between checks.
        horizon: Last check; a time beyond it is right-censored there.

    Returns:
        The groups; a time is ``eta (E / Z)^(1 / beta)`` with ``E`` standard
        exponential and ``Z`` gamma of mean one and variance ``theta``.

    References:
        [EQ-MEAS-TRC-070]. Simulation by the definition of the model.

    """
    out: list[list[IntervalOotRecord]] = []
    for _ in range(n_groups):
        z = rng.gammavariate(1.0 / theta, theta)
        group: list[IntervalOotRecord] = []
        for _ in range(size):
            t = eta * (rng.expovariate(1.0) / z) ** (1.0 / beta)
            lower = 0.0
            k = 1
            while True:
                upper = step * k
                if upper >= horizon:
                    group.append(R(lower, math.inf))
                    break
                if t <= upper:
                    group.append(R(lower, upper))
                    break
                lower = upper
                k += 1
        out.append(group)
    return out


def log_gamma_density(z: float, theta: float) -> float:
    """Return the log density of the gamma law of mean one, written out here.

    Args:
        z: Positive point.
        theta: Variance.

    Returns:
        ``k log k - log Gamma(k) + (k - 1) log z - k z`` with ``k = 1 / theta``.

    References:
        [EQ-MEAS-TRC-130].

    """
    k = 1.0 / theta
    return k * math.log(k) - math.lgamma(k) + (k - 1.0) * math.log(z) - k * z


def log_conditional(
    group: list[IntervalOotRecord], eta: float, beta: float, z: float
) -> float:
    """Return the log of the product of the record terms given the frailty.

    The terms are written as plain survival functions (the difference of two
    exponentials for an interval), not in the form of the code under test.

    Args:
        group: Records of one group.
        eta: Scale.
        beta: Shape.
        z: Frailty value.

    Returns:
        ``log prod_i term_i(z)``, ``-inf`` if a term is not positive.

    References:
        [EQ-MEAS-TRC-070].

    """
    total = 0.0
    for r in group:
        h_low = (r.lower / eta) ** beta
        if r.lower == r.upper:
            h = beta / eta * (r.lower / eta) ** (beta - 1.0)
            total += math.log(z * h) - z * h_low
        elif math.isinf(r.upper):
            total += -z * h_low
        else:
            h_up = (r.upper / eta) ** beta
            diff = math.exp(-z * h_low) - math.exp(-z * h_up)
            if diff <= 0.0:
                return -math.inf
            total += math.log(diff)
    return total


def simpson(
    f: Callable[[float], float], a: float, b: float, tol: float, depth: int
) -> float:
    """Return the integral by adaptive Simpson with Richardson correction.

    Args:
        f: Integrand.
        a: Lower limit.
        b: Upper limit.
        tol: Absolute tolerance over ``[a, b]``, halved at each bisection
            down to a floor of ``1e-17``.
        depth: Largest number of bisections.

    Returns:
        The integral of ``f`` over ``[a, b]``.

    References:
        [EQ-MEAS-TRC-131]. Adaptive Simpson rule (classical, not read).

    """

    def rec(
        lo: float,
        hi: float,
        flo: float,
        fmid: float,
        fhi: float,
        whole: float,
        eps: float,
        level: int,
    ) -> float:
        """Refine one panel.

        Args:
            lo: Left end.
            hi: Right end.
            flo: Integrand at ``lo``.
            fmid: Integrand at the midpoint.
            fhi: Integrand at ``hi``.
            whole: Simpson value of the panel.
            eps: Tolerance of the panel.
            level: Remaining bisections.

        Returns:
            The refined integral of the panel.

        References:
            [EQ-MEAS-TRC-131].

        """
        mid = 0.5 * (lo + hi)
        f1 = f(0.5 * (lo + mid))
        f2 = f(0.5 * (mid + hi))
        left = (mid - lo) / 6.0 * (flo + 4.0 * f1 + fmid)
        right = (hi - mid) / 6.0 * (fmid + 4.0 * f2 + fhi)
        delta = left + right - whole
        if level <= 0 or abs(delta) <= 15.0 * eps:
            return left + right + delta / 15.0
        half = max(0.5 * eps, 1e-17)
        return rec(lo, mid, flo, f1, fmid, left, half, level - 1) + rec(
            mid, hi, fmid, f2, fhi, right, half, level - 1
        )

    mid = 0.5 * (a + b)
    fa, fm, fb = f(a), f(mid), f(b)
    whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb)
    return rec(a, b, fa, fm, fb, whole, tol, depth)


def group_by_integral(
    group: list[IntervalOotRecord], eta: float, beta: float, theta: float
) -> float:
    """Return the log marginal likelihood of one group by integrating the frailty.

    The integrand is the gamma density times the product of the conditional
    record terms, scaled by its largest value on a grid and integrated by
    adaptive Simpson over 256 panels of ``(0, zmax]``.

    Args:
        group: Records of one group.
        eta: Scale.
        beta: Shape.
        theta: Variance of the frailty.

    Returns:
        ``log E[prod_i term_i(Z)]``.

    References:
        [EQ-MEAS-TRC-131]. Quadrature of the definition.

    """
    zmax = 1.0 + 60.0 * theta + 20.0 * math.sqrt(theta)

    def log_f(z: float) -> float:
        """Return the log of the integrand.

        Args:
            z: Frailty value.

        Returns:
            ``-inf`` at ``z = 0``.

        References:
            [EQ-MEAS-TRC-131].

        """
        if z <= 0.0:
            return -math.inf
        return log_gamma_density(z, theta) + log_conditional(group, eta, beta, z)

    grid = [zmax * (i + 0.5) / 1500.0 for i in range(1500)]
    ref = max(log_f(z) for z in grid)

    def scaled(z: float) -> float:
        """Return the integrand divided by its largest grid value.

        Args:
            z: Frailty value.

        Returns:
            The scaled integrand.

        References:
            [EQ-MEAS-TRC-131].

        """
        value = log_f(z)
        return 0.0 if value == -math.inf else math.exp(value - ref)

    panels = 256
    total = 0.0
    for i in range(panels):
        lo = zmax * i / panels
        hi = zmax * (i + 1) / panels
        total += simpson(scaled, lo, hi, 1e-13 / panels, 25)
    return ref + math.log(total)


def central_scores(
    groups: list[list[IntervalOotRecord]],
    point: tuple[float, float, float],
    step: float,
) -> list[float]:
    """Return central differences of the public likelihood in the log parameters.

    Args:
        groups: The groups.
        point: ``(log eta, log beta, log theta)``.
        step: Step in the log parameters.

    Returns:
        The three derivatives.

    References:
        [EQ-MEAS-TRC-132]. Numerical differentiation of the public likelihood.

    """
    out = []
    for i in range(3):
        values = []
        for sign in (1.0, -1.0):
            p = list(point)
            p[i] += sign * step
            values.append(
                quadrature_frailty_loglikelihood(
                    groups, math.exp(p[0]), math.exp(p[1]), math.exp(p[2])
                ).loglik
            )
        out.append((values[0] - values[1]) / (2.0 * step))
    return out


def rel(a: float, b: float) -> float:
    """Return the relative difference of two numbers.

    Args:
        a: First number.
        b: Second number.

    Returns:
        ``|a - b| / max(|b|, 1)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return abs(a - b) / max(abs(b), 1.0)


class RuleTests(unittest.TestCase):
    """The Gauss rule of the gamma frailty."""

    def test_moments_laplace_and_normalization(self) -> None:
        """Raw moments up to degree ``2 m - 1`` and the Laplace transform.

        References:
            [EQ-MEAS-TRC-130].

        """
        for theta in (1e-4, 0.05, 0.6, 3.0, 50.0):
            for order in (3, 8, 20):
                rule = gamma_frailty_rule(theta, order)
                self.assertEqual(len(rule.nodes), order)
                self.assertLess(abs(math.fsum(rule.weights) - 1.0), 1e-14)
                self.assertTrue(all(w > 0.0 for w in rule.weights))
                self.assertTrue(all(z > 0.0 for z in rule.nodes))
                self.assertEqual(list(rule.nodes), sorted(rule.nodes))
                for j in range(min(2 * order, 9)):
                    got = math.fsum(
                        w * z**j for z, w in zip(rule.nodes, rule.weights, strict=True)
                    )
                    want = 1.0
                    for i in range(j):
                        want *= 1.0 + i * theta
                    self.assertLess(abs(got / want - 1.0), 1e-12)
        for theta in (0.05, 0.6, 3.0):
            rule = gamma_frailty_rule(theta, 80)
            for s in (0.2, 0.7, 2.0):
                got = math.fsum(
                    w * math.exp(-s * z)
                    for z, w in zip(rule.nodes, rule.weights, strict=True)
                )
                want = (1.0 + theta * s) ** (-1.0 / theta)
                self.assertLess(abs(got / want - 1.0), 1e-12)

    def test_order_is_the_number_of_nodes_kept(self) -> None:
        """Nodes of zero weight are dropped and ``order`` counts the rest.

        References:
            [EQ-MEAS-TRC-130].

        """
        rule = gamma_frailty_rule(1.0, 256)
        self.assertEqual(rule.order, len(rule.nodes))
        self.assertEqual(rule.order, len(rule.weights))
        self.assertLess(rule.order, 256)
        small = gamma_frailty_rule(0.5, 8)
        self.assertEqual(small.order, 8)

    def test_one_node_is_the_mean(self) -> None:
        """The rule of one node is the point 1 with weight 1.

        References:
            [EQ-MEAS-TRC-130].

        """
        rule = gamma_frailty_rule(0.7, 1)
        self.assertEqual(rule.nodes, (1.0,))
        self.assertEqual(rule.weights, (1.0,))

    def test_tridiagonal_eigenvalues_of_a_known_matrix(self) -> None:
        """The matrix ``[[2, 1], [1, 2]]`` has eigenvalues 1 and 3.

        References:
            [EQ-MEAS-TRC-130].

        """
        values, first = quad_module._tridiagonal_first_row([2.0, 2.0], [1.0])
        pairs = sorted(zip(values, first, strict=True))
        self.assertAlmostEqual(pairs[0][0], 1.0, places=14)
        self.assertAlmostEqual(pairs[1][0], 3.0, places=14)
        for _, f in pairs:
            self.assertAlmostEqual(f * f, 0.5, places=14)

    def test_rule_refuses_bad_arguments(self) -> None:
        """Non-positive or non-finite variances and orders out of range.

        References:
            [EQ-MEAS-TRC-130].

        """
        for theta in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                gamma_frailty_rule(theta, 8)
        for order in (0, -3, 2001):
            with self.assertRaises(ValueError):
                gamma_frailty_rule(0.5, order)
        with self.assertRaises(ValueError):
            gamma_frailty_rule(0.5, 8.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            gamma_frailty_rule(0.5, True)


class LikelihoodTests(unittest.TestCase):
    """The marginal likelihood by quadrature."""

    def test_equals_the_closed_form_on_groups_it_accepts(self) -> None:
        """Groups of 1 to 6 records on checks every 0.5, group by group.

        The closed form is the signed sum of ``2^m`` terms of
        ``oot_frailty_imperfect``; its own rounding error is the larger part
        of the difference, so the window is the quadrature estimate plus
        ``1e-9`` (the closed form lets its terms cancel by seven digits, so a
        rounding of that size is allowed; the largest difference measured
        here is 5e-11).

        References:
            [EQ-MEAS-TRC-131], [EQ-MEAS-TRC-070].

        """
        rng = random.Random(2026)
        largest = 0.0
        count = 0
        for size in (1, 2, 3, 4, 5, 6):
            for group in draw_groups(rng, 6, size, 2.0, 1.8, 0.6, 0.5, 4.0):
                for eta, beta, theta in CLOSED_FORM_SETS:
                    try:
                        want = frailty_weibull_loglikelihood([group], eta, beta, theta)
                    except ValueError:
                        continue
                    got = quadrature_frailty_loglikelihood([group], eta, beta, theta)
                    diff = abs(got.loglik - want)
                    self.assertLessEqual(diff, got.error_estimate + 1e-9)
                    largest = max(largest, diff)
                    count += 1
        self.assertGreaterEqual(count, 90)
        self.assertLess(largest, 1e-9)

    def test_mixed_exact_censored_and_interval_records(self) -> None:
        """A group with every kind of record against the closed form.

        References:
            [EQ-MEAS-TRC-131].

        """
        groups = [
            [R(1.2, 1.2), R(0.5, 1.0), R(2.5, math.inf), R(0.0, 0.5)],
            [R(0.8, 0.8), R(1.1, 1.1), R(0.4, 0.9)],
            [R(1.0, 1.5), R(0.0, 0.5), R(0.5, 1.0)],
        ]
        for eta, beta, theta in CLOSED_FORM_SETS:
            got = quadrature_frailty_loglikelihood(groups, eta, beta, theta)
            want = frailty_weibull_loglikelihood(groups, eta, beta, theta)
            self.assertLess(rel(got.loglik, want), 1e-10)
            self.assertEqual(got.n_groups, 3)
            self.assertEqual(got.n_records, 10)

    def test_group_of_one_record_has_closed_forms(self) -> None:
        """Exact, right-censored and interval single records.

        References:
            [EQ-MEAS-TRC-131].

        """
        eta, beta = 1.7, 2.2
        for theta in (0.05, 0.6, 3.0):
            k = 1.0 / theta
            t = 1.3
            h_t = (t / eta) ** beta
            hz = beta / eta * (t / eta) ** (beta - 1.0)
            got = quadrature_frailty_loglikelihood([[R(t, t)]], eta, beta, theta)
            want = math.log(hz) - (k + 1.0) * math.log1p(theta * h_t)
            self.assertLess(abs(got.loglik - want), 1e-13)
            got = quadrature_frailty_loglikelihood([[R(t, math.inf)]], eta, beta, theta)
            self.assertLess(abs(got.loglik + k * math.log1p(theta * h_t)), 1e-13)
            lo, hi = 0.9, 1.0
            h_lo = (lo / eta) ** beta
            h_hi = (hi / eta) ** beta
            got = quadrature_frailty_loglikelihood([[R(lo, hi)]], eta, beta, theta)
            want = math.log((1.0 + theta * h_lo) ** (-k) - (1.0 + theta * h_hi) ** (-k))
            self.assertLess(abs(got.loglik - want), 1e-12)

    def test_narrow_groups_equal_an_adaptive_integral(self) -> None:
        """Groups of 8 to 20 intervals of width 0.05 to 0.1, refused by the closed form.

        References:
            [EQ-MEAS-TRC-131].

        """
        rng = random.Random(31)
        largest = 0.0
        cases = [
            (8, 0.1, 0.6),
            (12, 0.1, 0.05),
            (12, 0.1, 3.0),
            (16, 0.05, 0.6),
            (20, 0.05, 0.6),
            (20, 0.05, 3.0),
        ]
        groups: dict[tuple[int, float], list[IntervalOotRecord]] = {}
        for size, step, theta in cases:
            if (size, step) not in groups:
                groups[(size, step)] = draw_groups(
                    rng, 1, size, 2.0, 1.8, 0.6, step, 15.0
                )[0]
            group = groups[(size, step)]
            narrow = [r for r in group if 0.0 < r.lower < r.upper < math.inf]
            self.assertGreaterEqual(len(narrow), size - 1)
            self.assertLessEqual(max(r.upper - r.lower for r in narrow), step + 1e-12)
            with self.assertRaises(ValueError):
                frailty_weibull_loglikelihood([group], 2.0, 1.8, theta)
            got = quadrature_frailty_loglikelihood([group], 2.0, 1.8, theta)
            want = group_by_integral(group, 2.0, 1.8, theta)
            self.assertLess(abs(got.loglik - want), 1e-9)
            self.assertLessEqual(got.error_estimate, 1e-10)
            largest = max(largest, abs(got.loglik - want))
        self.assertLess(largest, 1e-9)

    def test_error_estimate_covers_the_true_error_of_a_coarse_rule(self) -> None:
        """With a loose tolerance the estimate exceeds the true error.

        A group of wide intervals converges slowly, so a rule of 16 nodes has
        a visible error; the estimate (the difference of the rules of 8 and 16
        nodes) is at least the true error of the value of 16 nodes.

        References:
            [EQ-MEAS-TRC-131].

        """
        group = [R(0.0, 6.0), R(1.0, 5.0), R(0.0, 3.0), R(2.0, 6.0)]
        for theta in (0.05, 0.6, 3.0):
            got = quadrature_frailty_loglikelihood(
                [group], 2.0, 1.8, theta, tolerance=1e3, max_order=16
            )
            want = group_by_integral(group, 2.0, 1.8, theta)
            self.assertEqual(got.order, 16)
            self.assertGreater(got.error_estimate, 1e-9)
            self.assertLessEqual(abs(got.loglik - want), got.error_estimate)

    def test_the_order_grows_until_the_estimate_is_small(self) -> None:
        """Wide intervals need a larger order than narrow ones.

        References:
            [EQ-MEAS-TRC-131].

        """
        narrow = draw_groups(random.Random(1), 1, 12, 2.0, 1.8, 0.6, 0.1, 6.0)
        wide = [[R(0.0, 6.0), R(1.0, 5.0), R(0.0, 3.0), R(2.0, 6.0)]]
        a = quadrature_frailty_loglikelihood(narrow, 2.0, 1.8, 0.6)
        b = quadrature_frailty_loglikelihood(wide, 2.0, 1.8, 0.6)
        self.assertLessEqual(a.error_estimate, 1e-10)
        self.assertLessEqual(b.error_estimate, 1e-10)
        self.assertLess(a.order, b.order)
        self.assertLessEqual(b.order, 256)
        want = group_by_integral(wide[0], 2.0, 1.8, 0.6)
        self.assertLess(abs(b.loglik - want), 1e-9)

    def test_refuses_when_the_estimate_stays_above_the_tolerance(self) -> None:
        """Wide intervals and a large variance at the largest order.

        References:
            [EQ-MEAS-TRC-131].

        """
        wide = [[R(0.0, 6.0), R(1.0, 5.0)], [R(0.0, 3.0), R(0.0, 5.0), R(2.0, 6.0)]]
        with self.assertRaises(ValueError) as caught:
            quadrature_frailty_loglikelihood(wide, 2.0, 1.8, 50.0)
        self.assertIn("error estimate", str(caught.exception))
        loose = quadrature_frailty_loglikelihood(wide, 2.0, 1.8, 50.0, tolerance=1e-4)
        self.assertGreater(loose.error_estimate, 1e-10)
        self.assertLessEqual(loose.error_estimate, 1e-4)

    def test_the_returned_order_never_exceeds_max_order(self) -> None:
        """A largest order that is not 16 * 2^j is rounded down.

        References:
            [EQ-MEAS-TRC-131].

        """
        wide = [[R(0.0, 6.0), R(1.0, 5.0), R(0.0, 3.0), R(2.0, 6.0)]]
        for top in (16, 20, 31, 32, 33, 63, 100):
            got = quadrature_frailty_loglikelihood(
                wide, 2.0, 1.8, 0.6, tolerance=1e3, max_order=top
            )
            self.assertEqual(got.order, 16)
        # the group needs 128 nodes: with a largest order of 100 the order
        # stops at 64 and the call is refused, it does not return 128
        with self.assertRaises(ValueError):
            quadrature_frailty_loglikelihood(wide, 2.0, 1.8, 0.6, max_order=100)
        loose = quadrature_frailty_loglikelihood(
            wide, 2.0, 1.8, 0.6, tolerance=1e-4, max_order=100
        )
        self.assertLessEqual(loose.order, 64)
        self.assertLessEqual(loose.error_estimate, 1e-4)

    def test_the_order_grows_with_the_number_of_intervals(self) -> None:
        """Forty narrow intervals need more nodes than twelve.

        The interval factors are not absorbed into the gamma law, so the
        order grows with their number; the value still equals the integral.

        References:
            [EQ-MEAS-TRC-131].

        """
        rng = random.Random(41)
        small = draw_groups(rng, 1, 12, 2.0, 1.8, 0.6, 0.05, 15.0)[0]
        big = draw_groups(rng, 1, 40, 2.0, 1.8, 0.6, 0.05, 15.0)[0]
        a = quadrature_frailty_loglikelihood([small], 2.0, 1.8, 0.6)
        b = quadrature_frailty_loglikelihood([big], 2.0, 1.8, 0.6)
        self.assertGreater(b.order, a.order)
        self.assertGreaterEqual(b.order, 64)
        self.assertLessEqual(b.error_estimate, 1e-10)
        self.assertLess(abs(b.loglik - group_by_integral(big, 2.0, 1.8, 0.6)), 1e-9)

    def test_vanishing_variance_is_the_interval_likelihood(self) -> None:
        """The difference from the interval-censored likelihood is linear in theta.

        References:
            [EQ-MEAS-TRC-131], [EQ-MEAS-TRC-133], [EQ-MEAS-TRC-030].

        """
        groups = draw_groups(random.Random(11), 10, 6, 2.0, 1.8, 0.4, 0.1, 6.0)
        flat = [r for g in groups for r in g]
        base = interval_weibull_loglikelihood(flat, 2.0, 1.8)
        slope = frailty_variance_slope(groups, 2.0, 1.8)
        errors = []
        for theta in (1e-4, 1e-5, 1e-6, 1e-8):
            got = quadrature_frailty_loglikelihood(groups, 2.0, 1.8, theta).loglik
            errors.append((got - base) / theta / slope - 1.0)
        # the quotient tends to the slope with an error that is linear in theta
        self.assertAlmostEqual(errors[0] / errors[1], 10.0, delta=0.05)
        self.assertAlmostEqual(errors[1] / errors[2], 10.0, delta=0.05)
        self.assertLess(abs(errors[0]), 3e-3)
        self.assertLess(abs(errors[2]), 3e-5)
        # at 1e-8 the quotient is rounding (one ulp of the log-likelihood over
        # theta times the slope is 1e-8; measured 2e-7), not truncation
        self.assertLess(abs(errors[3]), 5e-6)

    def test_slope_is_checked_against_the_closed_form_group_sum(self) -> None:
        """The slope at zero equals the limit of the closed-form differences.

        References:
            [EQ-MEAS-TRC-133].

        """
        groups = [
            [R(1.2, 1.2), R(0.5, 1.0), R(2.5, math.inf), R(0.0, 0.5)],
            [R(0.8, 0.8), R(1.1, 1.1), R(0.4, 0.9)],
            [R(1.0, 1.5), R(0.0, 0.5), R(0.5, 1.0)],
        ]
        flat = [r for g in groups for r in g]
        base = interval_weibull_loglikelihood(flat, 2.0, 1.8)
        slope = frailty_variance_slope(groups, 2.0, 1.8)
        theta = 1e-6
        diff = frailty_weibull_loglikelihood(groups, 2.0, 1.8, theta) - base
        self.assertLess(abs(diff / theta / slope - 1.0), 1e-4)

    def test_refuses_what_it_cannot_evaluate(self) -> None:
        """NaN ends, ``a > b``, bad parameters, empty groups and bad options.

        References:
            [EQ-MEAS-TRC-131].

        """
        good = [[R(0.5, 1.0), R(1.0, 1.5)]]
        with self.assertRaises(ValueError):
            R(math.nan, 1.0)
        with self.assertRaises(ValueError):
            R(0.5, math.nan)
        with self.assertRaises(ValueError):
            R(2.0, 1.0)
        for lower, upper in ((math.nan, 1.0), (0.5, math.nan), (2.0, 1.0)):
            bad = R(0.5, 1.0)
            object.__setattr__(bad, "lower", lower)
            object.__setattr__(bad, "upper", upper)
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood([[bad, R(1.0, 1.5)]], 2.0, 1.8, 0.6)
        with self.assertRaises(ValueError):
            quadrature_frailty_loglikelihood(
                [[(0.5, 1.0)]],  # type: ignore[list-item]
                2.0,
                1.8,
                0.6,
            )
        for theta in (0.0, -0.5, math.nan, math.inf):
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood(good, 2.0, 1.8, theta)
        for eta, beta in ((0.0, 1.8), (-1.0, 1.8), (math.nan, 1.8), (2.0, 0.0)):
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood(good, eta, beta, 0.6)
        for eta, beta in ((math.inf, 1.8), (2.0, math.nan), (2.0, math.inf)):
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood(good, eta, beta, 0.6)
        with self.assertRaises(ValueError):
            quadrature_frailty_loglikelihood([], 2.0, 1.8, 0.6)
        with self.assertRaises(ValueError):
            quadrature_frailty_loglikelihood([[]], 2.0, 1.8, 0.6)
        for tol in (0.0, -1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood(good, 2.0, 1.8, 0.6, tolerance=tol)
        for top in (8, 2001, True):
            with self.assertRaises(ValueError):
                quadrature_frailty_loglikelihood(good, 2.0, 1.8, 0.6, max_order=top)
        with self.assertRaises(ValueError):
            quadrature_frailty_scores(good, 2.0, 1.8, 0.0)
        with self.assertRaises(ValueError):
            frailty_variance_slope(good, math.nan, 1.8)
        with self.assertRaises(ValueError):
            fit_quadrature_frailty(good, theta=-0.1)
        with self.assertRaises(ValueError):
            fit_quadrature_frailty(good, theta=math.nan)


class ScoreTests(unittest.TestCase):
    """Scores in the log parameters."""

    def test_scores_equal_the_analytic_scores_of_the_closed_form(self) -> None:
        """Groups that the closed form accepts, three parameter sets.

        References:
            [EQ-MEAS-TRC-132], [EQ-MEAS-TRC-071].

        """
        groups = [
            [R(1.2, 1.2), R(0.5, 1.0), R(2.5, math.inf), R(0.0, 0.5)],
            [R(0.8, 0.8), R(1.1, 1.1), R(0.4, 0.9)],
            [R(1.0, 1.5), R(0.0, 0.5), R(0.5, 1.0)],
            [R(0.5, 1.0), R(1.5, 2.0), R(2.0, math.inf)],
        ]
        for point in CLOSED_FORM_SETS:
            got = quadrature_frailty_scores(groups, *point)
            want = frailty_weibull_scores(groups, *point)
            for a, b in zip(got, want, strict=True):
                self.assertLess(rel(a, b), 1e-8)

    def test_scores_of_narrow_groups_equal_central_differences(self) -> None:
        """Groups of 12 narrow intervals, against differences of the likelihood.

        References:
            [EQ-MEAS-TRC-132].

        """
        groups = draw_groups(random.Random(4), 3, 12, 2.0, 1.8, 0.6, 0.1, 6.0)
        for point in ((2.0, 1.8, 0.6), (1.6, 2.4, 0.2)):
            got = quadrature_frailty_scores(groups, *point)
            want = central_scores(groups, tuple(math.log(v) for v in point), 1e-4)  # type: ignore[arg-type]
            for a, b in zip(got, want, strict=True):
                self.assertLess(rel(a, b), 1e-6)

    def test_scores_with_exact_times_equal_central_differences(self) -> None:
        """A group of 25 exact times mixed with intervals.

        References:
            [EQ-MEAS-TRC-132].

        """
        rng = random.Random(8)
        times = [2.0 * rng.expovariate(1.0) ** (1.0 / 1.8) for _ in range(25)]
        group = [R(t, t) for t in times] + [R(0.5, 0.6), R(1.0, 1.1), R(3.0, math.inf)]
        point = (2.0, 1.8, 0.4)
        got = quadrature_frailty_scores([group], *point)
        want = central_scores([group], tuple(math.log(v) for v in point), 1e-4)  # type: ignore[arg-type]
        for a, b in zip(got, want, strict=True):
            self.assertLess(rel(a, b), 1e-6)
        like = quadrature_frailty_loglikelihood([group], *point)
        self.assertLess(abs(like.loglik - group_by_integral(group, *point)), 1e-9)


class FitTests(unittest.TestCase):
    """Maximum likelihood with the boundary and the convergence report."""

    def test_groups_of_twelve_recover_the_truth_within_the_errors(self) -> None:
        """16 groups of 12 narrow intervals, truth (2, 1.8, 0.6).

        Checks the maximum (scores by differences of the public likelihood,
        no better neighbour), the covariance against second differences, and
        the truth within three standard errors in the log parameters.

        References:
            [EQ-MEAS-TRC-134], [EQ-MEAS-TRC-132].

        """
        groups = draw_groups(random.Random(3), 16, 12, 2.0, 1.8, 0.6, 0.1, 6.0)
        fit = fit_quadrature_frailty(groups)
        self.assertTrue(fit.converged)
        self.assertFalse(fit.at_boundary)
        self.assertFalse(fit.theta_held)
        self.assertEqual(fit.n_starts, 3)
        self.assertEqual(fit.n_agree, 3)
        self.assertLess(fit.gradient_norm, 1e-6)
        self.assertLessEqual(fit.quadrature_error, 1e-10)
        self.assertEqual(fit.n_groups, 16)
        self.assertEqual(fit.n_records, 192)
        self.assertEqual(fit.notes, ())
        x0 = (math.log(fit.eta), math.log(fit.beta), math.log(fit.theta))

        def value(x: tuple[float, float, float]) -> float:
            """Return the public log-likelihood at the log parameters.

            Args:
                x: ``(log eta, log beta, log theta)``.

            Returns:
                The marginal log-likelihood.

            References:
                [EQ-MEAS-TRC-131].

            """
            return quadrature_frailty_loglikelihood(
                groups, math.exp(x[0]), math.exp(x[1]), math.exp(x[2])
            ).loglik

        self.assertLess(abs(value(x0) - fit.loglik), 1e-9)
        for score in central_scores(groups, x0, 1e-4):
            self.assertLess(abs(score), 1e-5)
        for i in range(3):
            for step in (0.02, -0.02):
                p = list(x0)
                p[i] += step
                self.assertLess(value((p[0], p[1], p[2])), fit.loglik)
        h = 1e-3
        info = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for j in range(3):
                total = 0.0
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    p = list(x0)
                    p[i] += si * h
                    p[j] += sj * h
                    total += value((p[0], p[1], p[2])) * si * sj
                info[i][j] = -total / (4.0 * h * h)
        cov = fit.covariance
        assert cov is not None
        for i in range(3):
            for j in range(3):
                prod = sum(cov[i][k] * info[k][j] for k in range(3))
                self.assertLess(abs(prod - (1.0 if i == j else 0.0)), 1e-3)
        truth = (2.0, 1.8, 0.6)
        for i in range(3):
            z = (x0[i] - math.log(truth[i])) / math.sqrt(cov[i][i])
            self.assertLess(abs(z), 3.0)
        self.assertGreater(fit.lr_statistic, 3.84)
        self.assertGreater(fit.loglik, fit.loglik_no_frailty)
        rule = gamma_frailty_rule(fit.theta, 80)
        for t in (0.5, 1.0, 2.0, 4.0):
            h_t = (t / fit.eta) ** fit.beta
            avg = math.fsum(
                w * math.exp(-z * h_t)
                for z, w in zip(rule.nodes, rule.weights, strict=True)
            )
            self.assertLess(abs(fit.survival(t) / avg - 1.0), 1e-12)
        with self.assertRaises(ValueError):
            fit.survival(-1.0)

    def test_fit_agrees_with_the_closed_form_fit_on_small_groups(self) -> None:
        """Groups of three on checks every 0.5, which the closed form accepts.

        References:
            [EQ-MEAS-TRC-134], [EQ-MEAS-TRC-071].

        """
        groups = draw_groups(random.Random(3), 8, 3, 2.0, 1.8, 0.6, 0.5, 4.0)
        a = fit_quadrature_frailty(groups)
        b = fit_frailty_weibull(groups)
        self.assertTrue(a.converged)
        self.assertTrue(b.converged)
        self.assertLess(abs(a.loglik - b.loglik), 1e-7)
        for x, y in ((a.eta, b.eta), (a.beta, b.beta), (a.theta, b.theta)):
            self.assertLess(rel(x, y), 1e-4)

    def test_held_variance_tends_to_the_interval_fit(self) -> None:
        """A held theta of 1e-6 gives the parameters of the fit without frailty.

        References:
            [EQ-MEAS-TRC-134], [EQ-MEAS-TRC-133].

        """
        groups = draw_groups(random.Random(11), 10, 6, 2.0, 1.8, 0.4, 0.1, 6.0)
        free = fit_quadrature_frailty(groups, theta=0.0)
        self.assertTrue(free.theta_held)
        self.assertFalse(free.at_boundary)
        self.assertEqual(free.theta, 0.0)
        small = fit_quadrature_frailty(groups, theta=1e-6)
        self.assertTrue(small.theta_held)
        self.assertTrue(small.converged)
        self.assertEqual(small.theta, 1e-6)
        self.assertLess(abs(math.log(small.eta / free.eta)), 1e-4)
        self.assertLess(abs(math.log(small.beta / free.beta)), 1e-4)
        gain = small.loglik - free.loglik
        self.assertLess(
            abs(
                gain / 1e-6 / frailty_variance_slope(groups, free.eta, free.beta) - 1.0
            ),
            5e-2,
        )
        held = fit_quadrature_frailty(groups, theta=0.5)
        self.assertTrue(held.converged)
        self.assertEqual(held.theta, 0.5)
        self.assertIsNotNone(held.covariance)
        self.assertEqual(held.n_agree, 1)
        x0 = (math.log(held.eta), math.log(held.beta), math.log(0.5))
        scores = central_scores(groups, x0, 1e-4)
        self.assertLess(abs(scores[0]), 1e-5)
        self.assertLess(abs(scores[1]), 1e-5)

    def test_negative_dependence_gives_a_confirmed_boundary(self) -> None:
        """Pairs with one early and one late record: no shared frailty.

        The slope at zero variance is negative, which confirms the boundary,
        and equals the difference quotient of the likelihood at a small
        variance.

        References:
            [EQ-MEAS-TRC-134], [EQ-MEAS-TRC-133].

        """
        rng = random.Random(5)
        groups = []
        for _ in range(5):
            a = rng.uniform(0.3, 1.0)
            b = rng.uniform(2.5, 4.0)
            groups.append([R(a - 0.25, a + 0.25), R(b - 0.5, b + 0.5)])
        fit = fit_quadrature_frailty(groups)
        self.assertTrue(fit.at_boundary)
        self.assertEqual(fit.theta, 0.0)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.loglik, fit.loglik_no_frailty)
        self.assertEqual(fit.lr_statistic, 0.0)
        self.assertIsNotNone(fit.boundary_slope)
        assert fit.boundary_slope is not None
        self.assertLess(fit.boundary_slope, 0.0)
        flat = [r for g in groups for r in g]
        base = interval_weibull_loglikelihood(flat, fit.eta, fit.beta)
        self.assertLess(abs(base - fit.loglik), 1e-6)
        small = quadrature_frailty_loglikelihood(groups, fit.eta, fit.beta, 1e-7)
        quotient = (small.loglik - base) / 1e-7
        self.assertLess(abs(quotient / fit.boundary_slope - 1.0), 1e-4)
        self.assertGreater(fit.survival(1.0), 0.0)
        self.assertEqual(fit.survival(0.0), 1.0)

    def test_no_convergence_is_claimed_at_the_edge_of_the_range(self) -> None:
        """Two groups of four identical records push the variance to 1e3.

        References:
            [EQ-MEAS-TRC-134].

        """
        groups = [[R(0.5, 1.0)] * 4, [R(1.0, 1.5)] * 4]
        fit = fit_quadrature_frailty(groups)
        self.assertFalse(fit.converged)
        self.assertGreater(fit.theta, 900.0)
        self.assertTrue(any("upper edge" in note for note in fit.notes))

    def test_estimate_above_the_tolerance_is_reported(self) -> None:
        """A tolerance below the quadrature noise gives ``converged = False``.

        References:
            [EQ-MEAS-TRC-134].

        """
        groups = draw_groups(random.Random(3), 6, 4, 2.0, 1.8, 0.6, 0.2, 5.0)
        good = fit_quadrature_frailty(groups)
        self.assertTrue(good.converged)
        self.assertEqual(good.notes, ())
        fit = fit_quadrature_frailty(groups, tolerance=1e-17, max_order=16)
        self.assertFalse(fit.converged)
        self.assertEqual(fit.order, 16)
        self.assertGreater(fit.quadrature_error, 1e-17)
        self.assertTrue(any("quadrature error estimate" in n for n in fit.notes))
        self.assertLess(rel(fit.theta, good.theta), 1e-6)

    def test_the_reported_order_is_the_order_of_the_last_run(self) -> None:
        """After the last escalation the fit does not report the next order.

        With an unreachable tolerance the order doubles three times, from 16
        to 128, and the solution and the estimate are those of 128 nodes.

        References:
            [EQ-MEAS-TRC-134].

        """
        groups = draw_groups(random.Random(3), 6, 4, 2.0, 1.8, 0.6, 0.2, 5.0)
        free = fit_quadrature_frailty(groups, tolerance=1e-17)
        self.assertEqual(free.order, 128)
        self.assertFalse(free.converged)
        self.assertTrue(any("order 128" in n for n in free.notes))
        held = fit_quadrature_frailty(groups, theta=0.6, tolerance=1e-17)
        self.assertEqual(held.order, 128)
        self.assertFalse(held.converged)
        self.assertTrue(any("order 128" in n for n in held.notes))
        capped = fit_quadrature_frailty(groups, tolerance=1e-17, max_order=100)
        self.assertLessEqual(capped.order, 64)


if __name__ == "__main__":
    unittest.main()
