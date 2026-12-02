"""Tests for multi-parent traceability chains and censored drift estimation.

Expected numbers come from the roadmap fixtures
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with the ID in
the test name, from the closed forms recomputed here, or from hand
arithmetic written in the docstring:

* FX-15-SHARED-STANDARD: a tree chain, now stated as a DAG, reproduces the
  stored correlation and uncertainties (within half a unit of the last
  stored digit);
* a diamond (two parents sharing one ancestor) is worked by hand;
* the likelihood of an all-exact history is the ordinary least-squares one,
  so the fit equals the closed-form line with ``sigma^2 = RSS / n``;
* censored histories are checked against an independent Nelder-Mead
  maximization of a separately coded likelihood (``statistics.NormalDist``),
  a vanishing numerical gradient, and a tiny-interval limit.

Monte Carlo (a seeded simulated history) is an independent recovery check
within a few standard errors, never an expected value.

References:
    [REF-JCGM-100-2008], [REF-ILAC-G24-2022], [EQ-MEAS-TRC-001],
    [EQ-MEAS-TRC-002], [EQ-MEAS-TRC-004], [EQ-MEAS-TRC-005].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from statistics import NormalDist

from probstat.measurement import (
    DagNode,
    DriftObservation,
    ParentLink,
    TraceabilityDag,
    TraceabilityGraph,
    TraceabilityNode,
    fit_linear_drift,
)

NORM = NormalDist()


def cdf(z: float) -> float:
    """Return the standard normal distribution function via ``erfc``.

    ``statistics.NormalDist.cdf`` uses ``1 + erf`` and loses the lower
    tail, so the oracle uses ``erfc``.

    Args:
        z: Point.

    Returns:
        ``Phi(z)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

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
            [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def chain_dag() -> TraceabilityDag:
    """Return the FX-15-SHARED-STANDARD chain as a DAG.

    Returns:
        National standard 0.01, laboratory calibration 0.015 and two
        instruments with own uncertainties 0.02 and 0.025.

    References:
        [EQ-MEAS-TRC-001]. No mathematical equation is evaluated.

    """
    return TraceabilityDag(
        [
            DagNode("national", 0.01, "K"),
            DagNode("lab", 0.015, "K", (ParentLink("national"),)),
            DagNode("A", 0.02, "K", (ParentLink("lab"),)),
            DagNode("B", 0.025, "K", (ParentLink("lab"),)),
        ]
    )


class DagTests(StoredValueMixin):
    """Propagation through a directed acyclic graph."""

    def test_fx_15_shared_standard_as_dag(self) -> None:
        """FX-15-SHARED-STANDARD: 0.391609, 0.0320156, 0.0409268, ...

        References:
            [EQ-MEAS-TRC-004], [EQ-MEAS-TRC-001].

        """
        dag = chain_dag()
        self.assertStored(dag.correlation("A", "B"), "0.391609")
        self.assertStored(
            dag.combination_variance({"A": 1.0, "B": -1.0}) ** 0.5, "0.0320156"
        )
        independent = math.sqrt(dag.variance("A") + dag.variance("B"))
        self.assertStored(independent, "0.0409268")
        self.assertStored(
            dag.combination_variance({"A": 0.5, "B": 0.5}) ** 0.5, "0.0241091"
        )
        mean_independent = 0.5 * independent
        self.assertStored(mean_independent, "0.0204634")
        self.assertStored(dag.standard_uncertainty("lab"), "0.0180278")

    def test_dag_equals_source_graph_and_tree_conversion(self) -> None:
        """The DAG covariance equals the tree graph and its SourceGraph.

        References:
            [EQ-MEAS-TRC-004], [EQ-MEAS-TRC-001].

        """
        tree = TraceabilityGraph(
            [
                TraceabilityNode("national", 0.01, "K"),
                TraceabilityNode("lab", 0.015, "K", "national"),
                TraceabilityNode("A", 0.02, "K", "lab"),
                TraceabilityNode("B", 0.025, "K", "lab"),
            ]
        )
        reference = tree.source_graph(["A", "B"]).covariance()
        for dag in (chain_dag(), TraceabilityDag.from_tree(tree)):
            exported = dag.source_graph(["A", "B"]).covariance()
            for i, a in enumerate(("A", "B")):
                for j, b in enumerate(("A", "B")):
                    self.assertAlmostEqual(
                        dag.covariance(a, b) / reference[i][j], 1.0, delta=1e-12
                    )
                    self.assertAlmostEqual(
                        exported[i][j] / reference[i][j], 1.0, delta=1e-12
                    )

    def test_diamond_shared_ancestor_counted_once(self) -> None:
        """Hand calculation for ``X = c1 P1 + c2 P2`` with a shared parent S.

        ``u_S = 0.01``, ``u_P1 = 0.02``, ``u_P2 = 0.03``, ``u_X = 0.01``,
        ``c1 = c2 = 1/2``. Total sensitivity to S is ``c1 + c2 = 1``::

            Var(X) = 1 * 1e-4 + 0.25 * 4e-4 + 0.25 * 9e-4 + 1e-4 = 5.25e-4
            independent parents: 1e-4 + 0.25 * (1e-4 + 4e-4)
                                      + 0.25 * (1e-4 + 9e-4) = 4.75e-4
            the difference is 2 c1 c2 u_S^2 = 0.5e-4

        References:
            [EQ-MEAS-TRC-004].

        """
        dag = TraceabilityDag(
            [
                DagNode("S", 0.01, "K"),
                DagNode("P1", 0.02, "K", (ParentLink("S"),)),
                DagNode("P2", 0.03, "K", (ParentLink("S"),)),
                DagNode("X", 0.01, "K", (ParentLink("P1", 0.5), ParentLink("P2", 0.5))),
            ]
        )
        self.assertEqual(
            dag.sensitivities("X"), {"X": 1.0, "P1": 0.5, "S": 1.0, "P2": 0.5}
        )
        self.assertAlmostEqual(dag.variance("X") / 5.25e-4, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            dag.independent_parents_variance("X") / 4.75e-4, 1.0, delta=1e-12
        )
        self.assertEqual(dag.shared_ancestors("P1", "P2"), ("S",))
        self.assertEqual(dag.shared_ancestors("X", "S"), ("S",))
        # P1 and P2 covariance is exactly the shared ancestor's variance
        self.assertAlmostEqual(dag.covariance("P1", "P2") / 1e-4, 1.0, delta=1e-12)

    def test_opposite_sensitivities_cancel_the_shared_ancestor(self) -> None:
        """With ``c1 = 1, c2 = -1`` the ancestor cancels in ``x = P1 - P2``.

        Hand value: ``Var = u_P1^2 + u_P2^2 + u_X^2`` with ``S`` absent,
        while treating parents as independent would add ``2 u_S^2``.

        References:
            [EQ-MEAS-TRC-004].

        """
        dag = TraceabilityDag(
            [
                DagNode("S", 0.01, "K"),
                DagNode("P1", 0.02, "K", (ParentLink("S"),)),
                DagNode("P2", 0.03, "K", (ParentLink("S"),)),
                DagNode("X", 0.0, "K", (ParentLink("P1", 1.0), ParentLink("P2", -1.0))),
            ]
        )
        self.assertEqual(dag.sensitivities("X")["S"], 0.0)
        self.assertAlmostEqual(dag.variance("X") / (4e-4 + 9e-4), 1.0, delta=1e-12)
        self.assertAlmostEqual(
            dag.independent_parents_variance("X") / (4e-4 + 9e-4 + 2e-4),
            1.0,
            delta=1e-12,
        )

    def test_deep_dag_sums_over_all_paths(self) -> None:
        """Two paths of different depth add: ``w = c_ab c_bd + c_ad``.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        dag = TraceabilityDag(
            [
                DagNode("a", 0.1, "m"),
                DagNode("b", 0.0, "m", (ParentLink("a", 2.0),)),
                DagNode("d", 0.0, "m", (ParentLink("b", 3.0), ParentLink("a", -1.5))),
            ]
        )
        self.assertEqual(dag.sensitivities("d")["a"], 2.0 * 3.0 - 1.5)
        self.assertAlmostEqual(dag.standard_uncertainty("d"), 0.1 * 4.5, places=14)
        self.assertEqual(dag.topological_order()[0], "a")

    def test_explicit_error_correlation(self) -> None:
        """``Var(P1 + P2) = u1^2 + u2^2 + 2 rho u1 u2`` for correlated roots.

        References:
            [EQ-MEAS-TRC-004].

        """
        nodes = [
            DagNode("P1", 0.02, "K"),
            DagNode("P2", 0.03, "K"),
            DagNode("X", 0.0, "K", (ParentLink("P1"), ParentLink("P2"))),
        ]
        dag = TraceabilityDag(nodes, {("P2", "P1"): 0.5})
        expected = 4e-4 + 9e-4 + 2 * 0.5 * 0.02 * 0.03
        self.assertAlmostEqual(dag.variance("X") / expected, 1.0, delta=1e-12)
        self.assertAlmostEqual(dag.correlation("P1", "P2"), 0.5, places=14)
        with self.assertRaises(ValueError):
            dag.source_graph(["X"])

    def test_non_psd_error_correlations_are_refused(self) -> None:
        """Pairwise correlations 1, 1 and -1 cannot be a correlation matrix.

        The pattern of FX-09-PAIRWISE-NONPSD (minimum eigenvalue -1) applied
        to three own errors.

        References:
            [EQ-MEAS-TRC-004].

        """
        nodes = [DagNode(i, 0.01, "K") for i in ("a", "b", "c")]
        with self.assertRaises(ValueError):
            TraceabilityDag(nodes, {("a", "b"): 1.0, ("a", "c"): 1.0, ("b", "c"): -1.0})

    def test_graph_refusals(self) -> None:
        """Cycles, missing parents, duplicates and unit changes are refused.

        References:
            [EQ-MEAS-TRC-004]. No mathematical equation is evaluated.

        """
        with self.assertRaisesRegex(ValueError, "cycle"):
            TraceabilityDag(
                [
                    DagNode("a", 0.1, "K", (ParentLink("b"),)),
                    DagNode("b", 0.1, "K", (ParentLink("a"),)),
                ]
            )
        with self.assertRaisesRegex(ValueError, "missing upstream"):
            TraceabilityDag([DagNode("a", 0.1, "K", (ParentLink("zz"),))])
        with self.assertRaises(ValueError):
            TraceabilityDag([DagNode("a", 0.1, "K"), DagNode("a", 0.2, "K")])
        with self.assertRaises(ValueError):
            TraceabilityDag(
                [DagNode("a", 0.1, "K"), DagNode("b", 0.1, "V", (ParentLink("a"),))]
            )
        with self.assertRaises(ValueError):
            DagNode("a", 0.1, "K", (ParentLink("a"),))
        with self.assertRaises(ValueError):
            DagNode("a", 0.1, "K", (ParentLink("b"), ParentLink("b")))
        with self.assertRaises(ValueError):
            DagNode("a", -0.1, "K")
        with self.assertRaises(ValueError):
            chain_dag().variance("nope")
        broken = TraceabilityGraph([TraceabilityNode("A", 0.1, "K", "ghost")])
        with self.assertRaises(ValueError):
            TraceabilityDag.from_tree(broken)


# ------------------------------------------------- independent likelihood


def reference_loglik(theta: Sequence[float], obs: Sequence[DriftObservation]) -> float:
    """Return the log likelihood coded independently with ``NormalDist``.

    Args:
        theta: ``(a, b, log sigma)``.
        obs: Observations.

    Returns:
        Sum of log densities (exact) and log interval probabilities.

    References:
        [EQ-MEAS-TRC-005].

    """
    a, b, s = theta
    sigma = math.exp(s)
    total = 0.0
    for o in obs:
        mu = a + b * o.time
        if o.lower == o.upper:
            total += math.log(NORM.pdf((o.lower - mu) / sigma) / sigma)
            continue
        hi = 1.0 if o.upper == math.inf else cdf((o.upper - mu) / sigma)
        lo = 0.0 if o.lower == -math.inf else cdf((o.lower - mu) / sigma)
        total += math.log(hi - lo)
    return total


def nelder_mead(
    f: Callable[[Sequence[float]], float], start: Sequence[float], scale: float
) -> list[float]:
    """Maximize ``f`` by the Nelder-Mead simplex method.

    Args:
        f: Objective to maximize.
        start: Starting point.
        scale: Initial simplex edge.

    Returns:
        The best vertex after the simplex has collapsed.

    References:
        [REF-PROBSTAT-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(start)
    pts = [list(start)]
    for i in range(n):
        p = list(start)
        p[i] += scale
        pts.append(p)
    vals = [-f(p) for p in pts]
    for _ in range(4000):
        order = sorted(range(n + 1), key=lambda k: vals[k])
        pts = [pts[k] for k in order]
        vals = [vals[k] for k in order]
        if (
            abs(vals[-1] - vals[0]) < 1e-14
            and max(abs(pts[-1][i] - pts[0][i]) for i in range(n)) < 1e-9
        ):
            break
        cen = [sum(p[i] for p in pts[:-1]) / n for i in range(n)]
        refl = [cen[i] + (cen[i] - pts[-1][i]) for i in range(n)]
        fr = -f(refl)
        if fr < vals[0]:
            exp = [cen[i] + 2.0 * (cen[i] - pts[-1][i]) for i in range(n)]
            fe = -f(exp)
            pts[-1], vals[-1] = (exp, fe) if fe < fr else (refl, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = refl, fr
        else:
            con = [cen[i] + 0.5 * (pts[-1][i] - cen[i]) for i in range(n)]
            fc = -f(con)
            if fc < vals[-1]:
                pts[-1], vals[-1] = con, fc
            else:
                for k in range(1, n + 1):
                    pts[k] = [
                        pts[0][i] + 0.5 * (pts[k][i] - pts[0][i]) for i in range(n)
                    ]
                    vals[k] = -f(pts[k])
    best = min(range(n + 1), key=lambda k: vals[k])
    return pts[best]


def simulated_history(seed: int, n: int = 40) -> list[DriftObservation]:
    """Return a seeded history with upper out-of-tolerance entries.

    Args:
        seed: Generator seed.
        n: Number of inspections.

    Returns:
        Inspections of ``dev = 0.02 + 0.03 t + N(0, 0.05^2)`` at uniform
        times in ``[0, 12]``; deviations of 0.3 or more are interval
        entries ``[0.3, inf)``.

    References:
        [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        t = rng.uniform(0.0, 12.0)
        d = 0.02 + 0.03 * t + rng.gauss(0.0, 0.05)
        out.append(
            DriftObservation.exact(t, d)
            if d < 0.3
            else DriftObservation.out_of_tolerance(t, 0.3)
        )
    return out


class DriftFitTests(unittest.TestCase):
    """Maximum likelihood with exact and interval entries."""

    def test_all_exact_equals_ordinary_least_squares(self) -> None:
        """With no censoring the MLE is OLS with ``sigma^2 = RSS / n``.

        References:
            [EQ-MEAS-TRC-005].

        """
        times = [0.5, 1.0, 2.0, 3.5, 5.0, 6.0, 8.0, 9.5, 11.0]
        dev = [0.03, 0.07, 0.06, 0.13, 0.15, 0.24, 0.22, 0.31, 0.35]
        fit = fit_linear_drift(
            [DriftObservation.exact(t, d) for t, d in zip(times, dev, strict=True)]
        )
        n = len(times)
        tm, dm = sum(times) / n, sum(dev) / n
        slope = sum((t - tm) * (d - dm) for t, d in zip(times, dev, strict=True)) / sum(
            (t - tm) ** 2 for t in times
        )
        icpt = dm - slope * tm
        rss = sum((d - icpt - slope * t) ** 2 for t, d in zip(times, dev, strict=True))
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.slope / slope, 1.0, delta=1e-8)
        self.assertAlmostEqual(fit.intercept / icpt, 1.0, delta=1e-7)
        self.assertAlmostEqual(fit.sigma / math.sqrt(rss / n), 1.0, delta=1e-8)
        self.assertEqual((fit.n_exact, fit.n_censored), (9, 0))
        # asymptotic variance of the slope: sigma^2 / sum (t - tm)^2
        expected_se = fit.sigma / math.sqrt(sum((t - tm) ** 2 for t in times))
        assert fit.slope_standard_error is not None
        self.assertAlmostEqual(fit.slope_standard_error / expected_se, 1.0, delta=1e-5)

    def test_tiny_intervals_approach_the_exact_fit(self) -> None:
        """Intervals of width 1e-7 around the values give the exact-data fit.

        References:
            [EQ-MEAS-TRC-005].

        """
        times = [0.5, 1.0, 2.0, 3.5, 5.0, 6.0, 8.0, 9.5, 11.0]
        dev = [0.03, 0.07, 0.06, 0.13, 0.15, 0.24, 0.22, 0.31, 0.35]
        exact = fit_linear_drift(
            [DriftObservation.exact(t, d) for t, d in zip(times, dev, strict=True)]
        )
        near = [
            DriftObservation(t, d - 5e-8, d + 5e-8)
            for t, d in zip(times[:4], dev[:4], strict=True)
        ]
        near += [
            DriftObservation.exact(t, d)
            for t, d in zip(times[4:], dev[4:], strict=True)
        ]
        fit = fit_linear_drift(near)
        self.assertAlmostEqual(fit.slope, exact.slope, delta=1e-5)
        self.assertAlmostEqual(fit.sigma, exact.sigma, delta=1e-5)

    def test_censored_fit_matches_independent_maximizer(self) -> None:
        """The Newton fit and a Nelder-Mead run on a separate likelihood agree.

        The history has right-censored ``[0.3, inf)`` entries and one
        finite interval; both the objective and the optimizer are coded
        independently of the module.

        References:
            [EQ-MEAS-TRC-005].

        """
        hist = simulated_history(5)
        hist.append(DriftObservation(7.0, 0.1, 0.25))
        self.assertGreater(sum(o.censored for o in hist), 5)
        fit = fit_linear_drift(hist)
        self.assertTrue(fit.converged)
        theta_hat = [fit.intercept, fit.slope, math.log(fit.sigma)]
        ref_best = nelder_mead(
            lambda th: reference_loglik(th, hist), [0.0, 0.02, math.log(0.1)], 0.02
        )
        self.assertAlmostEqual(
            fit.log_likelihood, reference_loglik(theta_hat, hist), places=9
        )
        self.assertGreaterEqual(
            fit.log_likelihood, reference_loglik(ref_best, hist) - 1e-9
        )
        self.assertAlmostEqual(ref_best[1], fit.slope, delta=2e-5)
        self.assertAlmostEqual(ref_best[0], fit.intercept, delta=2e-4)
        self.assertAlmostEqual(ref_best[2], theta_hat[2], delta=2e-4)

    def test_score_is_zero_and_estimate_is_a_maximum(self) -> None:
        """Finite-difference gradient of the independent likelihood vanishes.

        References:
            [EQ-MEAS-TRC-005].

        """
        hist = simulated_history(8)
        fit = fit_linear_drift(hist)
        theta = [fit.intercept, fit.slope, math.log(fit.sigma)]
        for i in range(3):
            h = 1e-6
            up = list(theta)
            dn = list(theta)
            up[i] += h
            dn[i] -= h
            grad = (reference_loglik(up, hist) - reference_loglik(dn, hist)) / (2 * h)
            self.assertLess(abs(grad), 1e-3, msg=f"component {i}: {grad}")
        for i in range(3):
            for sign in (-1.0, 1.0):
                moved = list(theta)
                moved[i] += sign * 0.01
                self.assertLess(reference_loglik(moved, hist), fit.log_likelihood)

    def test_dropping_censored_entries_biases_the_slope_down(self) -> None:
        """Discarding out-of-tolerance entries underestimates the drift.

        Seeded demonstration on the simulated history: the fit that keeps
        the interval entries has a larger slope than the one that drops
        them, and lies closer to the generating slope 0.03.

        References:
            [EQ-MEAS-TRC-005].

        """
        hist = simulated_history(5)
        kept = fit_linear_drift(hist)
        dropped = fit_linear_drift([o for o in hist if not o.censored])
        self.assertGreater(kept.slope, dropped.slope)
        self.assertLess(abs(kept.slope - 0.03), abs(dropped.slope - 0.03))

    def test_recovery_of_generating_parameters_within_standard_errors(self) -> None:
        """Seeded Monte Carlo: truth within 4 asymptotic standard errors.

        An independent check of the estimator and its covariance, repeated
        over 12 seeds; it is not an expected value.

        References:
            [EQ-MEAS-TRC-005].

        """
        for seed in range(12):
            fit = fit_linear_drift(simulated_history(100 + seed, 60))
            assert fit.covariance is not None
            se_b = math.sqrt(fit.covariance[1][1])
            self.assertLess(abs(fit.slope - 0.03), 4.0 * se_b, msg=f"seed {seed}")

    def test_out_of_tolerance_probability_formula(self) -> None:
        """Without parameter uncertainty the probability is the normal tail sum.

        ``P = Phi((m - L)/s) + Phi((-L - m)/s)`` with ``m = a + b t``.

        References:
            [EQ-MEAS-TRC-005], [EQ-MEAS-TRC-002].

        """
        fit = fit_linear_drift(simulated_history(5))
        for t in (0.0, 4.0, 9.0, 15.0):
            m = fit.intercept + fit.slope * t
            expected = cdf((m - 0.3) / fit.sigma) + cdf((-0.3 - m) / fit.sigma)
            got = fit.out_of_tolerance_probability(t, 0.3, parameter_uncertainty=False)
            self.assertAlmostEqual(got / expected, 1.0, delta=1e-9)
        with_param = fit.out_of_tolerance_probability(15.0, 0.3)
        without = fit.out_of_tolerance_probability(
            15.0, 0.3, parameter_uncertainty=False
        )
        self.assertNotEqual(with_param, without)
        self.assertGreater(fit.predictive_sd(15.0), fit.sigma)

    def test_unidentified_histories_are_refused(self) -> None:
        """Too few exact entries, one time, or an exact line are refused.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            fit_linear_drift([DriftObservation.exact(1.0, 0.1)])
        with self.assertRaises(ValueError):
            fit_linear_drift(
                [
                    DriftObservation.exact(1.0, 0.1),
                    DriftObservation.exact(1.0, 0.12),
                    DriftObservation.exact(1.0, 0.09),
                ]
            )
        with self.assertRaises(ValueError):
            fit_linear_drift(
                [
                    DriftObservation.exact(1.0, 0.1),
                    DriftObservation.out_of_tolerance(2.0, 0.3),
                    DriftObservation.out_of_tolerance(3.0, 0.3),
                ]
            )
        with self.assertRaises(ValueError):
            fit_linear_drift(
                [
                    DriftObservation.exact(t, 0.1 + 0.02 * t)
                    for t in (1.0, 2.0, 3.0, 4.0)
                ]
            )

    def test_observation_validation(self) -> None:
        """Bad times, reversed intervals and sides are refused.

        References:
            [EQ-MEAS-TRC-005]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            DriftObservation(-1.0, 0.0, 0.1)
        with self.assertRaises(ValueError):
            DriftObservation(1.0, 0.2, 0.1)
        with self.assertRaises(ValueError):
            DriftObservation(1.0, math.inf, math.inf)
        with self.assertRaises(ValueError):
            DriftObservation.out_of_tolerance(1.0, 0.0)
        with self.assertRaises(ValueError):
            DriftObservation.out_of_tolerance(1.0, 0.3, side="both")
        low = DriftObservation.out_of_tolerance(1.0, 0.3, side="lower")
        self.assertEqual((low.lower, low.upper), (-math.inf, -0.3))
        self.assertTrue(low.censored)


if __name__ == "__main__":
    unittest.main()
