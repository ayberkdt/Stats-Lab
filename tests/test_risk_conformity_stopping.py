"""Tests for finite stopping, unknown noise variance and skew-normal errors.

Stored numbers come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the ID in
the test name and are compared within half a unit of the last stored digit:
FX-14-SPECIFIC-RISK and FX-14-GLOBAL-RISK are reproduced by the skew-normal
code at zero skewness. The other results are derived in this package and have
no stored value; each is checked against a formula or computation written in
this file by a different route (enumeration of every stopping policy,
adaptive quadrature of the hierarchical model, a Simpson-free closed form for
the skew-normal density) and by seeded simulation within four standard
errors, never used as an expected value.

References:
    [REF-JCGM-106-2012], [REF-RAIFFA-SCHLAIFER-1961].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.engineering.risk import (
    DiscreteConformityProblem,
    NormalInverseGamma,
    SkewNormalError,
    TwoSidedSpec,
    concentrated_prior,
    evaluate_discrete_policy,
    global_risks_nonnormal,
    global_risks_skew_normal,
    normal_error,
    optimal_stopping_discrete,
    sequential_conformity_plan,
    simulate_discrete_policy,
    simulate_unknown_variance_policy,
    specific_risks_nonnormal,
    specific_risks_skew_normal,
    two_sided_retest_gain,
    unknown_variance_stopping,
)
from uncertis.engineering.risk.conformity.nonnormal import _band
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.engineering.risk.conformity.stopping import _angle_rule
from uncertis.numerics import integrate
from uncertis.stats.distributions import StudentT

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

    def assertRel(self, actual: float, expected: float, tol: float) -> None:
        """Assert agreement to a relative tolerance.

        Args:
            actual: The computed value.
            expected: The reference value.
            tol: Relative tolerance.

        References:
            [REF-JCGM-106-2012]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected),
            tol * max(abs(expected), 1e-300),
            msg=f"{actual} vs {expected}",
        )


# ------------------------------------------- finite cost-based stopping

PRIOR3 = (0.3, 0.4, 0.3)
CONFORMING3 = (False, True, False)
LIKE_BINARY = ((0.85, 0.15), (0.5, 0.5), (0.15, 0.85))
LIKE_TERNARY = ((0.7, 0.2, 0.1), (0.25, 0.5, 0.25), (0.1, 0.2, 0.7))


def problem(likelihood: tuple[tuple[float, ...], ...], horizon: int, cost: float):
    """Return the three-point test problem.

    Args:
        likelihood: Reading distributions of the three support points.
        horizon: Largest number of readings.
        cost: Cost of one reading.

    Returns:
        The problem with losses 1 (false accept) and 1.5 (false reject).

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    return DiscreteConformityProblem(
        PRIOR3, CONFORMING3, likelihood, cost, 1.0, 1.5, horizon
    )


def cost_of_path(
    prob: DiscreteConformityProblem,
    i: int,
    seq: tuple[int, ...],
    policy: dict[tuple[int, ...], str],
) -> float:
    """Return the realised cost of one true value and one reading sequence.

    The policy is followed along the sequence from the empty history; the
    cost is the readings taken plus the loss of the final decision.

    Args:
        prob: The problem.
        i: Index of the true value.
        seq: A full-length sequence of reading classes.
        policy: Action for every history.

    Returns:
        The realised total cost.

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    taken = 0
    while True:
        action = policy[seq[:taken]]
        if action == "continue":
            taken += 1
            continue
        loss = 0.0
        if action == "accept" and not prob.conforming[i]:
            loss = prob.false_accept_loss
        if action == "reject" and prob.conforming[i]:
            loss = prob.false_reject_loss
        return prob.reading_cost * taken + loss


def path_probability(
    prob: DiscreteConformityProblem, i: int, seq: tuple[int, ...]
) -> float:
    """Return ``P(q_i) prod_t likelihood[i][seq_t]``.

    Args:
        prob: The problem.
        i: Index of the true value.
        seq: A sequence of reading classes.

    Returns:
        The joint probability of the true value and the sequence.

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    p = prob.prior[i]
    for j in seq:
        p *= prob.likelihood[i][j]
    return p


def expected_cost_by_paths(
    prob: DiscreteConformityProblem, policy: dict[tuple[int, ...], str]
) -> float:
    """Return the expected cost summed over true values and full sequences.

    Reading sequences beyond the point where the policy stops are summed
    out, because the realised cost does not depend on them.

    Args:
        prob: The problem.
        policy: Action for every history.

    Returns:
        The expected total cost.

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    total = 0.0
    for i in range(len(prob.prior)):
        for seq in itertools.product(range(prob.classes), repeat=prob.horizon):
            total += path_probability(prob, i, seq) * cost_of_path(prob, i, seq, policy)
    return total


def all_histories(classes: int, horizon: int) -> list[tuple[int, ...]]:
    """Return every history of length zero to ``horizon``.

    Args:
        classes: Number of reading classes.
        horizon: Largest history length.

    Returns:
        The histories, shortest first.

    References:
        [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

    """
    out: list[tuple[int, ...]] = []
    for n in range(horizon + 1):
        out.extend(itertools.product(range(classes), repeat=n))
    return out


class TestFiniteStopping(StoredValueMixin):
    """The optimal stopping policy of a finite conformity problem."""

    def test_all_policies_horizon_two_three_classes(self) -> None:
        """Enumerate all 3^4 * 2^9 action tables; the minimum is the optimum.

        There are 4 histories with three actions and 9 full-length histories
        with two; each of the 41,472 tables is scored by summing over the true
        value and every reading sequence, a route that uses no minimisation.

        References:
            [EQ-MEAS-CONF-030].

        """
        prob = problem(LIKE_TERNARY, 2, 0.05)
        plan = optimal_stopping_discrete(prob)
        inner = all_histories(3, 1)
        leaves = [h for h in all_histories(3, 2) if len(h) == 2]
        best = math.inf
        count = 0
        for early in itertools.product(("continue", "accept", "reject"), repeat=4):
            for late in itertools.product(("accept", "reject"), repeat=9):
                table = dict(zip(inner, early, strict=True))
                table.update(zip(leaves, late, strict=True))
                best = min(best, expected_cost_by_paths(prob, table))
                count += 1
        self.assertEqual(count, 3**4 * 2**9)
        self.assertRel(plan.optimal_cost, best, 1e-12)
        self.assertLess(plan.optimal_cost, plan.no_reading_cost)

    def test_all_policy_trees_horizon_three_binary(self) -> None:
        """Enumerate every stopping tree of three binary readings.

        A policy is a tree: at each node stop (accept or reject) or read and
        give a subtree to each class. The costs of all 1,446 trees are listed
        by recursion over subtrees without taking a minimum until the end.

        References:
            [EQ-MEAS-CONF-030].

        """
        prob = problem(LIKE_BINARY, 3, 0.04)
        plan = optimal_stopping_discrete(prob)

        def weights(h: tuple[int, ...]) -> list[float]:
            """Return the joint weights of the true values and history ``h``.

            References:
                [EQ-MEAS-CONF-030].

            """
            return [
                prob.prior[i] * math.prod(prob.likelihood[i][j] for j in h)
                for i in range(3)
            ]

        def trees(h: tuple[int, ...]) -> list[float]:
            """Return the cost of every policy tree rooted at history ``h``.

            References:
                [EQ-MEAS-CONF-030].

            """
            w = weights(h)
            bad = sum(x for x, ok in zip(w, prob.conforming, strict=True) if not ok)
            good = sum(x for x, ok in zip(w, prob.conforming, strict=True) if ok)
            out = [prob.false_accept_loss * bad, prob.false_reject_loss * good]
            if len(h) < prob.horizon:
                left, right = trees(h + (0,)), trees(h + (1,))
                out.extend(
                    prob.reading_cost * sum(w) + a + b for a in left for b in right
                )
            return out

        costs = trees(())
        self.assertEqual(len(costs), 1446)
        self.assertRel(plan.optimal_cost, min(costs), 1e-12)
        # no other tree is cheaper and the optimum is strictly better than
        # deciding at once
        self.assertLess(plan.optimal_cost, plan.no_reading_cost)

    def test_optimal_policy_cost_by_paths_and_by_the_library(self) -> None:
        """The plan's own rule costs its optimum by two further routes.

        References:
            [EQ-MEAS-CONF-030].

        """
        prob = problem(LIKE_BINARY, 3, 0.04)
        plan = optimal_stopping_discrete(prob)
        by_paths = expected_cost_by_paths(prob, plan.policy)
        self.assertRel(by_paths, plan.optimal_cost, 1e-12)
        cost, reads = evaluate_discrete_policy(prob, plan.action)
        self.assertRel(cost, plan.optimal_cost, 1e-12)
        self.assertRel(reads, plan.expected_readings, 1e-12)
        # expected readings by paths: sum of probability times readings taken
        total = 0.0
        for i in range(3):
            for seq in itertools.product(range(2), repeat=3):
                n = 0
                while plan.policy[seq[:n]] == "continue":
                    n += 1
                total += path_probability(prob, i, seq) * n
        self.assertRel(total, plan.expected_readings, 1e-12)

    def test_seeded_simulation_of_the_optimal_policy(self) -> None:
        """Simulated realised cost agrees with the optimum within 4 MCSE.

        References:
            [EQ-MEAS-CONF-030].

        """
        prob = problem(LIKE_BINARY, 3, 0.04)
        plan = optimal_stopping_discrete(prob)
        sim = simulate_discrete_policy(prob, plan, 120_000, seed=14027)
        self.assertLess(abs(sim.mean - plan.optimal_cost), 4.0 * sim.standard_error)
        # the simulated mean number of readings has standard error below 0.003
        self.assertLess(abs(sim.mean_readings - plan.expected_readings), 0.012)

    def test_limits_zero_horizon_prohibitive_cost_and_perfect_reading(self) -> None:
        """Horizon 0 and a prohibitive cost give no reading; perfect is free.

        References:
            [EQ-MEAS-CONF-030].

        """
        none = optimal_stopping_discrete(problem(LIKE_BINARY, 0, 0.04))
        self.assertEqual(none.expected_readings, 0.0)
        # loss of accepting: 1 * 0.6; of rejecting: 1.5 * 0.4 = 0.6; accept wins ties
        self.assertAlmostEqual(none.no_reading_cost, 0.6, places=15)
        self.assertAlmostEqual(none.optimal_cost, 0.6, places=15)
        dear = optimal_stopping_discrete(problem(LIKE_BINARY, 3, 5.0))
        self.assertEqual(dear.expected_readings, 0.0)
        self.assertAlmostEqual(dear.optimal_cost, dear.no_reading_cost, places=15)
        # three points, three classes, a reading that identifies the point
        exact = DiscreteConformityProblem(
            PRIOR3,
            CONFORMING3,
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            0.0,
            1.0,
            1.5,
            1,
        )
        self.assertAlmostEqual(optimal_stopping_discrete(exact).optimal_cost, 0.0, 15)

    def test_value_of_more_readings_is_monotone(self) -> None:
        """A larger horizon never costs more; a fixed-n rule never beats it.

        References:
            [EQ-MEAS-CONF-030].

        """
        values = [
            optimal_stopping_discrete(problem(LIKE_BINARY, h, 0.04)).optimal_cost
            for h in range(5)
        ]
        for a, b in zip(values[:-1], values[1:], strict=True):
            self.assertLessEqual(b, a + 1e-15)
        prob = problem(LIKE_BINARY, 3, 0.04)
        best = optimal_stopping_discrete(prob).optimal_cost

        def fixed(n: int) -> Callable[[tuple[int, ...]], str]:
            """Return the rule that reads ``n`` times, then accepts if mostly 0.

            References:
                [EQ-MEAS-CONF-030].

            """

            def rule(h: tuple[int, ...]) -> str:
                """Return the action after history ``h``.

                References:
                    [EQ-MEAS-CONF-030].

                """
                if len(h) < n:
                    return "continue"
                return "accept" if 1 <= sum(h) <= n - 1 else "reject"

            return rule

        for n in range(4):
            cost, _ = evaluate_discrete_policy(prob, fixed(n))
            self.assertGreaterEqual(cost, best - 1e-15)

    def test_validation(self) -> None:
        """Invalid problems and rules are refused.

        References:
            [EQ-MEAS-CONF-030]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            DiscreteConformityProblem(
                (0.5, 0.4), (True, False), ((1.0,), (1.0,)), 0.0, 1.0, 1.0, 1
            )
        with self.assertRaises(ValueError):
            DiscreteConformityProblem(
                (0.5, 0.5), (True, False), ((0.5, 0.4), (1.0, 0.0)), 0.0, 1.0, 1.0, 1
            )
        with self.assertRaises(ValueError):
            DiscreteConformityProblem(
                (0.5, 0.5), (True, False), ((0.5, 0.5), (1.0, 0.0)), -1.0, 1.0, 1.0, 1
            )
        prob = problem(LIKE_BINARY, 1, 0.04)
        with self.assertRaises(ValueError):
            evaluate_discrete_policy(prob, lambda h: "continue")


# ------------------------------------------------ unknown noise variance

SPEC = TwoSidedSpec(9.0, 11.0, 10.0, 5.0, 0.05)
STATE = NormalInverseGamma(10.6, 1.0, 2.5, 0.4)


def gamma_pdf(u: float, shape: float, rate: float) -> float:
    """Return the Gamma density of a precision with a given rate.

    Args:
        u: Positive precision.
        shape: Shape ``a``.
        rate: Rate ``b``.

    Returns:
        ``b^a u^(a-1) exp(-b u) / Gamma(a)``.

    References:
        [EQ-MEAS-CONF-031]. The density of ``1 / sigma^2`` under the inverse
        gamma prior.

    """
    if u <= 0.0:
        return 0.0
    return math.exp(
        shape * math.log(rate)
        + (shape - 1.0) * math.log(u)
        - rate * u
        - math.lgamma(shape)
    )


def quad_split(f: Callable[[float], float], lo: float, hi: float, pieces: int) -> float:
    """Integrate ``f`` over ``[lo, hi]`` on equal pieces with the library rule.

    Args:
        f: Integrand.
        lo: Lower end.
        hi: Upper end.
        pieces: Number of equal pieces.

    Returns:
        The sum of adaptive integrals.

    References:
        [EQ-MEAS-CONF-032]. No registry equation is evaluated.

    """
    edges = [lo + (hi - lo) * k / pieces for k in range(pieces + 1)]
    return sum(
        integrate(f, a, b, abs_tol=1e-15, rel_tol=1e-12).value
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    )


class TestNormalInverseGamma(StoredValueMixin):
    """Conjugate update and conformity probability under unknown variance."""

    def test_update_is_order_free_and_equals_the_batch_form(self) -> None:
        """Sequential and batch updates agree for every order of the data.

        References:
            [EQ-MEAS-CONF-031].

        """
        data = [10.4, 10.9, 10.1, 9.7]
        batch = STATE.update_batch(data)
        for order in itertools.permutations(data):
            seq = STATE
            for y in order:
                seq = seq.update(y)
            for a, b in zip(
                (seq.mean, seq.kappa, seq.shape, seq.scale),
                (batch.mean, batch.kappa, batch.shape, batch.scale),
                strict=True,
            ):
                self.assertRel(a, b, 1e-12)

    def test_posterior_density_ratios_follow_bayes_rule(self) -> None:
        """The updated density ratio equals prior-times-likelihood ratio.

        Two points ``(q, sigma^2)`` give the same ratio from the updated
        normal-inverse-gamma density and from Bayes' rule, which does not use
        the update formulas.

        References:
            [EQ-MEAS-CONF-031].

        """
        data = [10.4, 10.9, 10.1]
        post = STATE.update_batch(data)

        def density(st: NormalInverseGamma, q: float, v: float) -> float:
            """Return the joint density of ``(q, v)`` under a state.

            References:
                [EQ-MEAS-CONF-031].

            """
            ig = (
                st.scale**st.shape
                / math.gamma(st.shape)
                * v ** (-st.shape - 1.0)
                * math.exp(-st.scale / v)
            )
            return (
                ig
                * N01.pdf((q - st.mean) / math.sqrt(v / st.kappa))
                / math.sqrt(v / st.kappa)
            )

        def bayes(q: float, v: float) -> float:
            """Return prior density times the likelihood of the data.

            References:
                [EQ-MEAS-CONF-031].

            """
            like = math.prod(
                N01.pdf((y - q) / math.sqrt(v)) / math.sqrt(v) for y in data
            )
            return density(STATE, q, v) * like

        for (q1, v1), (q2, v2) in [
            ((10.3, 0.2), (10.8, 0.5)),
            ((9.9, 0.9), (10.5, 0.1)),
            ((10.5, 0.3), (10.5, 0.7)),
        ]:
            self.assertRel(
                density(post, q1, v1) / density(post, q2, v2),
                bayes(q1, v1) / bayes(q2, v2),
                1e-11,
            )

    def test_conformance_probability_by_quadrature_over_precision(self) -> None:
        """The Student-t band equals the integral over the noise precision.

        References:
            [EQ-MEAS-CONF-031].

        """
        post = STATE.update_batch([10.4, 10.9])
        lo, hi = 9.0, 11.0

        def band(u: float) -> float:
            """Return ``P(lo < q < hi | sigma^2 = 1 / u)``.

            References:
                [EQ-MEAS-CONF-031].

            """
            s = 1.0 / math.sqrt(post.kappa * u)
            return N01.cdf((hi - post.mean) / s) - N01.cdf((lo - post.mean) / s)

        def f(u: float) -> float:
            """Return the Gamma density of the precision times the band.

            References:
                [EQ-MEAS-CONF-031].

            """
            return gamma_pdf(u, post.shape, post.scale) * band(u)

        ref = quad_split(f, 0.0, 400.0, 400)
        self.assertRel(post.conformance_probability(lo, hi), ref, 1e-9)
        # one-sided limits
        self.assertRel(
            post.conformance_probability(lo, None),
            quad_split(
                lambda u: (
                    gamma_pdf(u, post.shape, post.scale)
                    * (1.0 - N01.cdf((lo - post.mean) * math.sqrt(post.kappa * u)))
                ),
                0.0,
                400.0,
                400,
            ),
            1e-9,
        )

    def test_conformance_probability_by_simulation(self) -> None:
        """Hierarchical draws agree within four standard errors.

        References:
            [EQ-MEAS-CONF-031].

        """
        rng = random.Random(14031)
        n = 100_000
        hits = 0
        for _ in range(n):
            u = rng.gammavariate(STATE.shape, 1.0 / STATE.scale)
            q = rng.gauss(STATE.mean, 1.0 / math.sqrt(STATE.kappa * u))
            hits += 9.0 <= q <= 11.0
        p = STATE.conformance_probability(9.0, 11.0)
        se = math.sqrt(p * (1.0 - p) / n)
        self.assertLess(abs(hits / n - p), 4.0 * se)

    def test_next_reading_is_student_t(self) -> None:
        """The predictive distribution function equals the precision integral.

        References:
            [EQ-MEAS-CONF-031].

        """
        law = StudentT(STATE.dof, STATE.mean, STATE.reading_scale)
        for t in (9.0, 10.6, 11.7):

            def f(u: float, t: float = t) -> float:
                """Return the Gamma density times ``P(y <= t | sigma^2)``.

                References:
                    [EQ-MEAS-CONF-031].

                """
                s = math.sqrt((STATE.kappa + 1.0) / (STATE.kappa * u))
                return gamma_pdf(u, STATE.shape, STATE.scale) * N01.cdf(
                    (t - STATE.mean) / s
                )

            self.assertRel(law.cdf(t), quad_split(f, 0.0, 400.0, 400), 1e-9)

    def test_prior_concentrates_on_the_known_variance_result(self) -> None:
        """The error against the normal band falls like ``1 / shape``.

        References:
            [EQ-MEAS-CONF-031].

        """
        data = [10.4, 10.9, 10.1]
        errors = []
        for shape in (100.0, 1000.0, 10_000.0, 100_000.0):
            post = concentrated_prior(10.6, 0.5, 0.4, shape).update_batch(data)
            known = NormalDist(post.mean, 0.4 / math.sqrt(post.kappa))
            errors.append(
                post.conformance_probability(9.0, 11.0)
                - (known.cdf(11.0) - known.cdf(9.0))
            )
        # error * shape is constant (the leading 1 / shape term)
        scaled = [e * s for e, s in zip(errors, (100.0, 1000.0, 1e4, 1e5), strict=True)]
        self.assertLess(abs(scaled[3] / scaled[2] - 1.0), 2e-3)
        self.assertLess(abs(scaled[2] / scaled[1] - 1.0), 2e-2)
        self.assertLess(abs(errors[3]), 1e-7)
        self.assertEqual(
            [abs(a) > abs(b) for a, b in zip(errors[:-1], errors[1:], strict=True)],
            [True, True, True],
        )

    def test_validation(self) -> None:
        """Out-of-range parameters are refused.

        References:
            [EQ-MEAS-CONF-031]. No mathematical equation is evaluated.

        """
        for bad in ((0.0, 0.0, 1.0, 1.0), (0.0, 1.0, 0.0, 1.0), (0.0, 1.0, 1.0, 0.0)):
            with self.assertRaises(ValueError):
                NormalInverseGamma(*bad)
        with self.assertRaises(ValueError):
            concentrated_prior(0.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            STATE.conformance_probability(None, None)
        with self.assertRaises(ValueError):
            STATE.update_batch([])


class TestUnknownVarianceStopping(StoredValueMixin):
    """Backward induction with the normal-inverse-gamma state."""

    def test_rule_weights_sum_to_one(self) -> None:
        """Each Student-t angle rule integrates the density to one.

        References:
            [EQ-MEAS-CONF-032].

        """
        for dof in (3.0, 5.0, 6.0, 7.5):
            total = sum(w for _, w in _angle_rule(dof, 8, 12))
            self.assertLess(abs(total - 1.0), 1e-8, msg=str(dof))
        self.assertLess(len(_legendre_rule(12)[0]) - 12, 1)

    def test_one_reading_by_adaptive_quadrature_of_the_predictive(self) -> None:
        """One-step cost equals an adaptive integral over the next reading.

        The reference integrates the Student-t density of the next reading
        against the stop loss of the posterior from the batch update, on 20
        pieces over plus and minus 60 reading scales, with the library's
        adaptive rule; the angle rule converges toward it as nodes grow.

        References:
            [EQ-MEAS-CONF-032].

        """
        law = StudentT(STATE.dof, STATE.mean, STATE.reading_scale)

        def stop(y: float) -> float:
            """Return the stop loss of the state after reading ``y``.

            References:
                [EQ-MEAS-CONF-032].

            """
            p = STATE.update_batch([y]).conformance_probability(9.0, 11.0)
            return min(10.0 * (1.0 - p), 5.0 * p)

        s = STATE.reading_scale
        ref = quad_split(
            lambda y: law.pdf(y) * stop(y),
            STATE.mean - 60.0 * s,
            STATE.mean + 60.0 * s,
            20,
        )
        errors = []
        for panels, order in ((8, 12), (16, 16), (32, 20), (64, 24)):
            r = unknown_variance_stopping(STATE, SPEC, 1, panels=panels, order=order)
            errors.append(abs(r.continuation_cost - (ref + SPEC.retest_cost)))
        # measured: 3.7e-4, 3.7e-5, 5.1e-6, 9.8e-7 (the value function has kinks)
        for err, bound in zip(errors, (5e-4, 5e-5, 1e-5, 2e-6), strict=True):
            self.assertLess(err, bound)
        self.assertEqual(errors, sorted(errors, reverse=True))

    def test_one_step_loss_by_simulation_of_the_hierarchical_model(self) -> None:
        """Draw the noise, the value and a reading, then score the posterior.

        References:
            [EQ-MEAS-CONF-032].

        """
        rng = random.Random(14032)
        n = 12_000
        total = total_sq = 0.0
        for _ in range(n):
            u = rng.gammavariate(STATE.shape, 1.0 / STATE.scale)
            sd = 1.0 / math.sqrt(u)
            q = rng.gauss(STATE.mean, sd / math.sqrt(STATE.kappa))
            y = rng.gauss(q, sd)
            p = STATE.update_batch([y]).conformance_probability(9.0, 11.0)
            loss = min(10.0 * (1.0 - p), 5.0 * p)
            total += loss
            total_sq += loss * loss
        mean = total / n
        se = math.sqrt((total_sq / n - mean * mean) / n)
        r = unknown_variance_stopping(STATE, SPEC, 1, panels=24, order=20)
        self.assertLess(abs(mean - (r.continuation_cost - SPEC.retest_cost)), 4.0 * se)

    def test_optimal_policy_by_simulation(self) -> None:
        """Realised cost of the optimal rule agrees within four MCSE.

        The root decision is to read; the second reading is decided state by
        state with the remaining horizon.

        References:
            [EQ-MEAS-CONF-032].

        """
        for horizon, n in ((1, 1000), (2, 500)):
            r = unknown_variance_stopping(STATE, SPEC, horizon, panels=4, order=8)
            self.assertEqual(r.action, "continue")
            sim = simulate_unknown_variance_policy(
                STATE, SPEC, horizon, n, seed=14032 + horizon, panels=4, order=8
            )
            self.assertLess(abs(sim.mean - r.optimal_cost), 4.0 * sim.standard_error)
            self.assertLess(abs(sim.mean_readings - r.expected_readings), 0.15)

    def test_value_properties(self) -> None:
        """Values fall with the horizon, never exceed the stop loss, and stop.

        References:
            [EQ-MEAS-CONF-032].

        """
        v = [
            unknown_variance_stopping(STATE, SPEC, h, panels=4, order=8)
            for h in range(3)
        ]
        self.assertEqual(v[0].action, v[0].stop_action)
        self.assertEqual(v[0].optimal_cost, v[0].stop_loss)
        self.assertLessEqual(v[1].optimal_cost, v[0].optimal_cost)
        self.assertLessEqual(v[2].optimal_cost, v[1].optimal_cost + 1e-12)
        centre = NormalInverseGamma(10.0, 40.0, 30.0, 0.5)
        done = unknown_variance_stopping(centre, SPEC, 1, panels=4, order=8)
        self.assertEqual(done.action, "accept")
        costly = TwoSidedSpec(9.0, 11.0, 10.0, 5.0, 50.0)
        stop = unknown_variance_stopping(STATE, costly, 2, panels=4, order=8)
        self.assertNotEqual(stop.action, "continue")
        self.assertEqual(stop.optimal_cost, stop.stop_loss)

    def test_prior_concentrates_on_the_known_variance_plan(self) -> None:
        """The one-reading and two-reading costs approach the grid plan.

        At one reading the known-variance cost is the exact gain of the retest
        rule, and the difference falls like ``1 / shape`` down to the
        quadrature floor; at two readings both sides are numerical and agree
        to the size of their quadrature and grid errors.

        References:
            [EQ-MEAS-CONF-032], [EQ-MEAS-CONF-024].

        """
        gain = two_sided_retest_gain(10.6, 0.5, 0.4, SPEC)
        p0 = _band(10.6, 0.5, SPEC.lower, SPEC.upper)
        exact = min(10.0 * (1.0 - p0), 5.0 * p0) - max(gain, 0.0)
        diffs = []
        for shape in (100.0, 1000.0, 10_000.0, 100_000.0):
            prior = concentrated_prior(10.6, 0.5, 0.4, shape)
            r = unknown_variance_stopping(prior, SPEC, 1, panels=24, order=20)
            diffs.append(r.optimal_cost - exact)
        self.assertGreater(abs(diffs[0]), abs(diffs[1]))
        self.assertGreater(abs(diffs[1]), abs(diffs[2]))
        self.assertGreater(abs(diffs[2]), abs(diffs[3]))
        # the floor is the quadrature error of the 480-node angle rule
        self.assertLess(abs(diffs[3]), 2e-5)
        plan2 = sequential_conformity_plan(10.6, 0.5, 0.4, SPEC, 2, grid_points=401)
        prior = concentrated_prior(10.6, 0.5, 0.4, 1e5)
        r2 = unknown_variance_stopping(prior, SPEC, 2, panels=5, order=8)
        self.assertLess(abs(r2.optimal_cost - plan2.optimal_cost), 1e-3)

    def test_validation(self) -> None:
        """Invalid horizons and rules are refused.

        References:
            [EQ-MEAS-CONF-032]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            unknown_variance_stopping(STATE, SPEC, -1)
        with self.assertRaises(ValueError):
            unknown_variance_stopping(STATE, SPEC, 1, panels=0)
        with self.assertRaises(ValueError):
            simulate_unknown_variance_policy(STATE, SPEC, 1, 1, seed=1)


# ------------------------------------------------------ skew-normal errors


def gl_integral(
    f: Callable[[float], float], a: float, b: float, panels: int = 4
) -> float:
    """Integrate ``f`` over ``[a, b]`` by equal panels of 24 Gauss-Legendre nodes.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        panels: Number of equal panels.

    Returns:
        The composite rule value.

    References:
        [EQ-MEAS-CONF-035]. No registry equation is evaluated.

    """
    nodes, weights = _legendre_rule(24)
    total = 0.0
    for p in range(panels):
        lo = a + (b - a) * p / panels
        hi = a + (b - a) * (p + 1) / panels
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        total += half * sum(
            w * f(mid + half * x) for x, w in zip(nodes, weights, strict=True)
        )
    return total


def sn_density(x: float, sd: float, alpha: float) -> float:
    """Return the zero-mean skew-normal density written from its definition.

    The scale and shift come from the mean and variance of the standard
    skew-normal law, ``delta sqrt(2 / pi)`` and ``1 - 2 delta^2 / pi``, a
    classical result quoted here and verified by quadrature in the tests.

    Args:
        x: Evaluation point.
        sd: Standard deviation of the error.
        alpha: Shape.

    Returns:
        ``(2 / omega) phi(z) Phi(alpha z)``, with ``Phi`` from ``math.erf``.

    References:
        [EQ-MEAS-CONF-033].

    """
    delta = alpha / math.sqrt(1.0 + alpha * alpha)
    omega = sd / math.sqrt(1.0 - 2.0 * delta * delta / math.pi)
    xi = -omega * delta * math.sqrt(2.0 / math.pi)
    z = (x - xi) / omega
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    big_phi = 0.5 * (1.0 + math.erf(alpha * z / math.sqrt(2.0)))
    return 2.0 * phi * big_phi / omega


def sn_cdf_quad(x: float, sd: float, alpha: float) -> float:
    """Return ``P(e <= x)`` by integrating the density.

    Args:
        x: Evaluation point.
        sd: Standard deviation of the error.
        alpha: Shape.

    Returns:
        The integral of :func:`sn_density` from ``-16 sd`` to ``x`` by a
        fixed Gauss-Legendre rule.

    References:
        [EQ-MEAS-CONF-033].

    """
    lo = -16.0 * sd
    if x <= lo:
        return 0.0
    return gl_integral(lambda t: sn_density(t, sd, alpha), lo, min(x, 16.0 * sd), 16)


class TestSkewNormalError(StoredValueMixin):
    """The zero-mean skew-normal reading error."""

    def test_density_mean_variance_and_distribution_function(self) -> None:
        """Mass one, mean zero and variance ``u^2``; the cdf integrates the pdf.

        References:
            [EQ-MEAS-CONF-033].

        """
        for alpha in (-6.0, -1.0, 0.0, 2.5, 12.0):
            e = SkewNormalError(0.4, alpha)
            m0 = quad_split(e.pdf, -6.0, 6.0, 24)
            m1 = quad_split(lambda t, e=e: t * e.pdf(t), -6.0, 6.0, 24)
            m2 = quad_split(lambda t, e=e: t * t * e.pdf(t), -6.0, 6.0, 24)
            self.assertLess(abs(m0 - 1.0), 1e-10)
            self.assertLess(abs(m1), 1e-10)
            self.assertRel(m2, 0.16, 1e-9)
            for x in (-0.9, -0.2, 0.0, 0.35, 1.1):
                self.assertRel(e.pdf(x), sn_density(x, 0.4, alpha), 1e-12)
                self.assertLess(
                    abs(e.cdf(x) - sn_cdf_quad(x, 0.4, alpha)),
                    1e-10,
                    msg=f"{alpha} {x}",
                )
            self.assertEqual(e.cdf(-math.inf), 0.0)
            self.assertEqual(e.cdf(math.inf), 1.0)

    def test_zero_shape_is_the_normal_error(self) -> None:
        """At ``alpha = 0`` the density and distribution function are normal.

        References:
            [EQ-MEAS-CONF-033].

        """
        e = SkewNormalError(0.4, 0.0)
        self.assertEqual(e.xi, 0.0)
        self.assertRel(e.omega, 0.4, 1e-15)
        for x in (-1.0, 0.1, 0.8):
            self.assertRel(e.pdf(x), N01.pdf(x / 0.4) / 0.4, 1e-14)
            self.assertRel(e.cdf(x), N01.cdf(x / 0.4), 1e-12)

    def test_draws_match_the_distribution_within_mcse(self) -> None:
        """Seeded draws reproduce mean, variance and the distribution function.

        The stochastic representation is a classical identity used only to
        draw; agreement with the density and distribution function derived
        from the stated density checks both.

        References:
            [EQ-MEAS-CONF-033].

        """
        e = SkewNormalError(0.5, 4.0)
        rng = random.Random(14033)
        n = 200_000
        xs = [e.draw(rng) for _ in range(n)]
        mean = sum(xs) / n
        var = sum((x - mean) ** 2 for x in xs) / (n - 1)
        self.assertLess(abs(mean), 4.0 * 0.5 / math.sqrt(n))
        # standard error of the variance: sd^2 sqrt((kurt - 1) / n); kurt < 3.9
        self.assertLess(abs(var - 0.25), 4.0 * 0.25 * math.sqrt(2.9 / n))
        for t in (-0.5, 0.0, 0.4, 1.0):
            p = e.cdf(t)
            freq = sum(x <= t for x in xs) / n
            self.assertLess(abs(freq - p), 4.0 * math.sqrt(p * (1.0 - p) / n))

    def test_validation(self) -> None:
        """A non-positive sd is refused.

        References:
            [EQ-MEAS-CONF-033]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            SkewNormalError(0.0, 1.0)
        with self.assertRaises(ValueError):
            SkewNormalError(1.0, math.inf)


def ref_specific(
    y: float, mu: float, s: float, sd: float, alpha: float, lo: float, hi: float
) -> tuple[float, float]:
    """Return posterior conformance probability and reading density by quadrature.

    Args:
        y: Reading.
        mu: Prior mean.
        s: Prior standard deviation.
        sd: Error standard deviation.
        alpha: Error shape.
        lo: Lower tolerance limit.
        hi: Upper tolerance limit.

    Returns:
        ``(P(q in [lo, hi] | y), density of y)`` from adaptive integrals of
        the prior times the density written in this file.

    References:
        [EQ-MEAS-CONF-034].

    """

    def weight(q: float) -> float:
        """Return prior density times the error density of ``y - q``.

        References:
            [EQ-MEAS-CONF-034].

        """
        return N01.pdf((q - mu) / s) / s * sn_density(y - q, sd, alpha)

    a = min(mu - 12.0 * s, y - 14.0 * sd)
    b = max(mu + 12.0 * s, y + 14.0 * sd)
    total = quad_split(weight, a, b, 80)
    inside = quad_split(weight, max(lo, a), min(hi, b), 40)
    return inside / total, total


class TestSkewedSpecificRisks(StoredValueMixin):
    """Specific risks of a skew-normal reading with a normal prior."""

    def test_fx_14_specific_risk_at_zero_shape(self) -> None:
        """FX-14-SPECIFIC-RISK: reading 505, u = 5, limit 500, flat prior.

        References:
            [EQ-MEAS-CONF-034], [REF-JCGM-106-2012, Section 7.4].

        """
        r = specific_risks_skew_normal(
            505.0, 505.0, 1e6, SkewNormalError(5.0, 0.0), lower=500.0
        )
        self.assertStored(r.consumer_risk_if_accepted, "0.1586552539")

    def test_equals_the_normal_error_at_zero_shape(self) -> None:
        """All outputs equal ``specific_risks_nonnormal`` with a normal error.

        References:
            [EQ-MEAS-CONF-034].

        """
        for y in (9.4, 10.2, 10.9):
            a = specific_risks_skew_normal(
                y, 10.0, 0.3, SkewNormalError(0.5, 0.0), lower=9.5, upper=10.5
            )
            b = specific_risks_nonnormal(
                y, 10.0, 0.3, normal_error(0.5), lower=9.5, upper=10.5
            )
            self.assertRel(a.conformance_probability, b.conformance_probability, 1e-9)
            self.assertRel(a.marginal_density, b.marginal_density, 1e-9)

    def test_against_quadrature_for_several_shapes(self) -> None:
        """Closed form against adaptive integrals of prior times error density.

        References:
            [EQ-MEAS-CONF-034].

        """
        worst = 0.0
        for alpha in (-4.0, 2.5, 8.0):
            for y in (9.4, 10.2, 10.9):
                p, dens = ref_specific(y, 10.0, 0.3, 0.5, alpha, 9.5, 10.5)
                r = specific_risks_skew_normal(
                    y, 10.0, 0.3, SkewNormalError(0.5, alpha), lower=9.5, upper=10.5
                )
                worst = max(worst, abs(r.conformance_probability - p) / p)
                self.assertRel(r.conformance_probability, p, 1e-8)
                self.assertRel(r.marginal_density, dens, 1e-9)
                self.assertEqual(r.producer_risk_if_rejected, r.conformance_probability)
                self.assertAlmostEqual(
                    r.consumer_risk_if_accepted, 1.0 - r.conformance_probability, 15
                )
        self.assertLess(worst, 1e-8)

    def test_one_sided_limits(self) -> None:
        """A single limit equals the quadrature on a half line.

        References:
            [EQ-MEAS-CONF-034].

        """
        p, _ = ref_specific(10.2, 10.0, 0.3, 0.5, 3.0, 9.6, 1e3)
        r = specific_risks_skew_normal(
            10.2, 10.0, 0.3, SkewNormalError(0.5, 3.0), lower=9.6
        )
        self.assertRel(r.conformance_probability, p, 1e-8)
        q, _ = ref_specific(10.2, 10.0, 0.3, 0.5, 3.0, -1e3, 10.4)
        r2 = specific_risks_skew_normal(
            10.2, 10.0, 0.3, SkewNormalError(0.5, 3.0), upper=10.4
        )
        self.assertRel(r2.conformance_probability, q, 1e-8)

    def test_total_probability_identity(self) -> None:
        """The prior conformance probability is the mean of the posterior one.

        ``int p(y) P(q in T | y) dy`` equals ``P(q in T)`` under the prior.

        References:
            [EQ-MEAS-CONF-034].

        """
        e = SkewNormalError(0.5, 3.0)

        def f(y: float) -> float:
            """Return density of ``y`` times the conformance probability.

            References:
                [EQ-MEAS-CONF-034].

            """
            try:
                r = specific_risks_skew_normal(y, 10.0, 0.3, e, lower=9.5, upper=10.5)
            except ValueError:  # a reading with numerically zero density
                return 0.0
            return r.marginal_density * r.conformance_probability

        total = quad_split(f, 5.5, 14.5, 36)
        prior = N01.cdf((10.5 - 10.0) / 0.3) - N01.cdf((9.5 - 10.0) / 0.3)
        self.assertRel(total, prior, 1e-7)

    def test_mirror_symmetry(self) -> None:
        """Reflecting reading, prior and limits reverses the sign of the shape.

        References:
            [EQ-MEAS-CONF-034].

        """
        a = specific_risks_skew_normal(
            10.2, 10.0, 0.3, SkewNormalError(0.5, 3.0), lower=9.5, upper=10.7
        )
        b = specific_risks_skew_normal(
            -10.2, -10.0, 0.3, SkewNormalError(0.5, -3.0), lower=-10.7, upper=-9.5
        )
        self.assertRel(a.conformance_probability, b.conformance_probability, 1e-10)
        self.assertRel(a.marginal_density, b.marginal_density, 1e-10)

    def test_skewness_changes_the_decision_risk(self) -> None:
        """A positive shape moves the posterior mass relative to the normal case.

        Computed against the quadrature, not an inequality alone: the
        difference to the normal result exceeds 0.01 for the reading near the
        upper limit.

        References:
            [EQ-MEAS-CONF-034].

        """
        y = 10.45
        skew = specific_risks_skew_normal(
            y, 10.0, 0.5, SkewNormalError(0.5, 6.0), lower=9.5, upper=10.5
        )
        flat = specific_risks_skew_normal(
            y, 10.0, 0.5, SkewNormalError(0.5, 0.0), lower=9.5, upper=10.5
        )
        p, _ = ref_specific(y, 10.0, 0.5, 0.5, 6.0, 9.5, 10.5)
        self.assertRel(skew.conformance_probability, p, 1e-8)
        self.assertGreater(
            abs(skew.conformance_probability - flat.conformance_probability), 0.01
        )

    def test_validation(self) -> None:
        """Missing or reversed limits and a bad prior are refused.

        References:
            [EQ-MEAS-CONF-034]. No mathematical equation is evaluated.

        """
        e = SkewNormalError(0.5, 1.0)
        with self.assertRaises(ValueError):
            specific_risks_skew_normal(10.0, 10.0, 0.3, e)
        with self.assertRaises(ValueError):
            specific_risks_skew_normal(10.0, 10.0, 0.3, e, lower=2.0, upper=1.0)
        with self.assertRaises(ValueError):
            specific_risks_skew_normal(10.0, 10.0, 0.0, e, lower=1.0)
        with self.assertRaises(ValueError):
            specific_risks_skew_normal(-1e6, 10.0, 0.3, e, lower=1.0, upper=2.0)


class TestSkewedGlobalRisks(StoredValueMixin):
    """Global risks with a skew-normal reading error."""

    def test_fx_14_global_risk_at_zero_shape(self) -> None:
        """FX-14-GLOBAL-RISK: N(10, 1), [8, 12], u = 0.25, w = 0 and 2 u.

        References:
            [EQ-MEAS-CONF-035], [REF-JCGM-106-2012, Section 9.5.2].

        """
        e = SkewNormalError(0.25, 0.0)
        r0 = global_risks_skew_normal(10.0, 1.0, e, lower=8.0, upper=12.0)
        self.assertStored(r0.consumer_risk, "0.008006084834")
        self.assertStored(r0.producer_risk, "0.01485088421")
        self.assertStored(r0.conditional_consumer_risk, "0.008448312275")
        r2 = global_risks_skew_normal(
            10.0, 1.0, e, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
        )
        self.assertStored(r2.consumer_risk, "0.0001946147747")
        self.assertStored(r2.producer_risk, "0.1003044463")

    def test_equals_the_normal_error_results(self) -> None:
        """At ``alpha = 0`` the risks equal ``global_risks_nonnormal``.

        References:
            [EQ-MEAS-CONF-035].

        """
        a = global_risks_skew_normal(
            10.0, 0.3, SkewNormalError(0.25, 0.0), lower=9.4, upper=10.6
        )
        b = global_risks_nonnormal(10.0, 0.3, normal_error(0.25), lower=9.4, upper=10.6)
        self.assertRel(a.consumer_risk, b.consumer_risk, 1e-9)
        self.assertRel(a.producer_risk, b.producer_risk, 1e-9)
        self.assertRel(a.probability_accept, b.probability_accept, 1e-9)

    def test_against_a_two_stage_quadrature(self) -> None:
        """Risks against Gauss-Legendre over the true value with an inner cdf.

        The inner distribution function is the integral of the density written
        in this file, so the bivariate-normal route of the library is not
        used by the reference.

        References:
            [EQ-MEAS-CONF-035].

        """
        sd, alpha, mu, sp = 0.25, 3.0, 10.0, 0.4
        lo, hi, alo, ahi = 9.5, 10.5, 9.6, 10.4

        def accept(q: float) -> float:
            """Return ``P(accept | q)`` from integrals of the density.

            References:
                [EQ-MEAS-CONF-035].

            """
            return sn_cdf_quad(ahi - q, sd, alpha) - sn_cdf_quad(alo - q, sd, alpha)

        def g0(q: float) -> float:
            """Return the process density.

            References:
                [EQ-MEAS-CONF-035].

            """
            return N01.pdf((q - mu) / sp) / sp

        left = mu - 8.0 * sp
        right = mu + 8.0 * sp
        consumer = gl_integral(lambda q: g0(q) * accept(q), left, lo) + gl_integral(
            lambda q: g0(q) * accept(q), hi, right
        )
        producer = gl_integral(lambda q: g0(q) * (1.0 - accept(q)), lo, hi)
        r = global_risks_skew_normal(
            mu,
            sp,
            SkewNormalError(sd, alpha),
            lower=lo,
            upper=hi,
            accept_lower=alo,
            accept_upper=ahi,
        )
        self.assertRel(r.consumer_risk, consumer, 1e-8)
        self.assertRel(r.producer_risk, producer, 1e-8)
        total = gl_integral(lambda q: g0(q) * accept(q), left, right)
        self.assertRel(r.probability_accept, total, 1e-8)

    def test_seeded_simulation(self) -> None:
        """Simulated items agree within four standard errors.

        References:
            [EQ-MEAS-CONF-035].

        """
        sd, alpha, mu, sp = 0.25, 3.0, 10.0, 0.4
        lo, hi, alo, ahi = 9.5, 10.5, 9.6, 10.4
        e = SkewNormalError(sd, alpha)
        r = global_risks_skew_normal(
            mu, sp, e, lower=lo, upper=hi, accept_lower=alo, accept_upper=ahi
        )
        rng = random.Random(14035)
        n = 200_000
        cons = prod = 0
        for _ in range(n):
            q = rng.gauss(mu, sp)
            y = q + e.draw(rng)
            ok = alo <= y <= ahi
            inside = lo <= q <= hi
            cons += ok and not inside
            prod += (not ok) and inside
        for freq, p in ((cons / n, r.consumer_risk), (prod / n, r.producer_risk)):
            self.assertLess(abs(freq - p), 4.0 * math.sqrt(p * (1.0 - p) / n))

    def test_mirror_symmetry(self) -> None:
        """Reflecting the process, limits and shape swaps nothing in the risks.

        References:
            [EQ-MEAS-CONF-035].

        """
        a = global_risks_skew_normal(
            10.0,
            0.4,
            SkewNormalError(0.25, 3.0),
            lower=9.5,
            upper=10.5,
            accept_lower=9.6,
            accept_upper=10.4,
        )
        b = global_risks_skew_normal(
            -10.0,
            0.4,
            SkewNormalError(0.25, -3.0),
            lower=-10.5,
            upper=-9.5,
            accept_lower=-10.4,
            accept_upper=-9.6,
        )
        self.assertRel(a.consumer_risk, b.consumer_risk, 1e-9)
        self.assertRel(a.producer_risk, b.producer_risk, 1e-9)

    def test_validation(self) -> None:
        """Missing limits, reversed limits and a bad process sd are refused.

        References:
            [EQ-MEAS-CONF-035]. No mathematical equation is evaluated.

        """
        e = SkewNormalError(0.25, 1.0)
        with self.assertRaises(ValueError):
            global_risks_skew_normal(10.0, 0.4, e)
        with self.assertRaises(ValueError):
            global_risks_skew_normal(10.0, 0.4, e, lower=2.0, upper=1.0)
        with self.assertRaises(ValueError):
            global_risks_skew_normal(10.0, 0.0, e, lower=1.0)


if __name__ == "__main__":
    unittest.main()
