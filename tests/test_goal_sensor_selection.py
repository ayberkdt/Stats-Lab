"""Tests of goal-oriented greedy sensor selection with the matrix-free QoI covariance.

Every reference comes from a route that does not use the code under test: the
data-space formula ``G C0 G' - G C0 A_S' (A_S C0 A_S' + R_S)^-1 A_S C0 G'`` in
exact ``Fraction`` arithmetic, the dense routes ``greedy_linear_design`` and
``exhaustive_linear_design`` (which form the posterior covariance), and, for
``n = 1000``, the same dense routes on the data-space model of the pair
``(A x, G x)``.
"""

from __future__ import annotations

import itertools
import math
import unittest
from fractions import Fraction

from probstat import design, inverse, linalg

Q = Fraction

# ---------------------------------------------------------------------------
# Exact dense reference (independent of the code under test)
# ---------------------------------------------------------------------------


def tr(a):
    """Return the transpose of a list-of-lists matrix."""
    return [list(col) for col in zip(*a, strict=True)]


def mm(a, b):
    """Return the product of two Fraction matrices."""
    bt = tr(b)
    return [
        [sum((x * y for x, y in zip(row, col, strict=True)), Q(0)) for col in bt]
        for row in a
    ]


def inv(a):
    """Return the inverse by Gauss-Jordan elimination in exact arithmetic."""
    n = len(a)
    work = [list(row) + [Q(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [x / scale for x in work[col]]
        for r in range(n):
            if r != col and work[r][col] != 0:
                f = work[r][col]
                work[r] = [x - f * y for x, y in zip(work[r], work[col], strict=True)]
    return [row[n:] for row in work]


def fmat(rows):
    """Return a matrix of Fractions."""
    return [[Q(x) for x in row] for row in rows]


def exact_value(a, p, g, variances, weights, subset):
    """Return ``J(S) = sum_i w_i (G C_S G')_ii`` exactly (data-space formula).

    ``C0 = P P'``; the code under test works in prior-whitened coordinates
    with conjugate gradients and never forms this matrix.
    """
    c0 = mm(p, tr(p))
    gc0 = mm(g, c0)
    prior = mm(gc0, tr(g))
    if not subset:
        return sum((w * prior[i][i] for i, w in enumerate(weights)), Q(0))
    rows = [a[i] for i in subset]
    ac0 = mm(rows, c0)
    s = mm(ac0, tr(rows))
    for k, i in enumerate(subset):
        s[k][k] += Q(variances[i])
    cross = mm(ac0, tr(g))
    reduced = mm(mm(tr(cross), inv(s)), cross)
    return sum((w * (prior[i][i] - reduced[i][i]) for i, w in enumerate(weights)), Q(0))


def as_floats(rows):
    """Return rows of floats."""
    return tuple(tuple(float(x) for x in row) for row in rows)


def scaled_goal(g, weights):
    """Return ``diag(sqrt w) G`` so that ``trace(Q C Q') = sum_i w_i (G C G')_ii``."""
    return [[math.sqrt(w) * x for x in row] for w, row in zip(weights, g, strict=True)]


def covariance_of(p):
    """Return ``P P'`` as floats."""
    n = len(p)
    return tuple(
        tuple(math.fsum(p[i][k] * p[j][k] for k in range(len(p[0]))) for j in range(n))
        for i in range(n)
    )


# ---------------------------------------------------------------------------
# A small case with integer data: greedy is not optimal here
# ---------------------------------------------------------------------------

A_SMALL = [
    [3, 0, -2, 2, -2, -1],
    [-2, 3, 1, -2, 2, -2],
    [-2, 2, 2, 1, -2, 2],
    [0, 0, 1, -3, 0, -3],
    [-3, -3, -3, 1, -1, -2],
    [2, 2, 0, -1, 0, 3],
    [1, 0, -1, 1, -2, 2],
    [-3, -2, -2, 0, 1, 2],
]
P_SMALL = [
    [3, 0, 0, 0, 0, 0],
    [1, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, -1, 3, 0, 0],
    [0, 0, 0, -1, 1, 0],
    [0, 0, 0, 0, 0, 2],
]
G_SMALL = [
    [1, -1, -2, -2, -1, 0],
    [0, 2, 2, -1, -2, 0],
    [-1, 1, 0, 2, 2, -1],
]
VAR_SMALL = [4, 1, 1, 2, 2, 4, 2, 1]
W_SMALL = [1, 2, 1]


def small_run(**overrides):
    """Run the selection on the small case (budget 4, weights 1, 2, 1)."""
    arguments = {
        "prior_factor": as_floats(P_SMALL),
        "qoi": as_floats(G_SMALL),
        "budget": 4,
        "weights": [float(w) for w in W_SMALL],
    }
    arguments.update(overrides)
    return design.greedy_goal_sensor_design(
        as_floats(A_SMALL), [float(v) for v in VAR_SMALL], **arguments
    )


def small_dense_references(budget=4):
    """Return the dense greedy and exhaustive results of the small case."""
    kwargs = {
        "prior_covariance": covariance_of(as_floats(P_SMALL)),
        "criterion": "goal",
        "goal": scaled_goal(G_SMALL, W_SMALL),
    }
    greedy = design.greedy_linear_design(
        as_floats(A_SMALL), [float(v) for v in VAR_SMALL], budget=budget, **kwargs
    )
    best = design.exhaustive_linear_design(
        as_floats(A_SMALL), [float(v) for v in VAR_SMALL], size=budget, **kwargs
    )
    return greedy, best


class DenseAgreementTest(unittest.TestCase):
    """Selection and criterion values against the dense routes and exact values."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run the selection and the dense references once."""
        cls.result = small_run()
        cls.dense, cls.best = small_dense_references()

    def test_selection_equals_the_dense_goal_greedy(self) -> None:
        """Same indices, same criterion path, every step resolved."""
        result = self.result
        self.assertEqual(result.indices, self.dense.indices)
        self.assertEqual(result.stop_reason, "budget_reached")
        for ours, theirs in zip(result.values, self.dense.values, strict=True):
            self.assertLess(abs(ours - theirs), 1e-8)
        for ours, theirs in zip(result.gains, self.dense.gains, strict=True):
            self.assertLess(abs(ours - theirs), 1e-8)
        self.assertLess(abs(result.initial_value - self.dense.initial_value), 1e-9)
        self.assertEqual(result.resolved, (True, True, True, True))
        # The margins are far above the CG error bound, so no tie decides a step.
        self.assertTrue(all(m > 100 * result.value_error_bound for m in result.margins))

    def test_every_criterion_value_is_exact_within_the_stated_bound(self) -> None:
        """Each computed candidate value against the exact Fraction value."""
        result = self.result
        floats = [float(v) for v in VAR_SMALL]
        chosen: list[int] = []
        for step, index in enumerate(result.indices):
            for j in range(len(A_SMALL)):
                if j in chosen:
                    self.assertTrue(math.isnan(result.candidate_values[step][j]))
                    continue
                exact = exact_value(
                    A_SMALL, P_SMALL, G_SMALL, floats, W_SMALL, (*chosen, j)
                )
                error = abs(result.candidate_values[step][j] - float(exact))
                self.assertLessEqual(error, result.value_error_bound)
                self.assertLess(error, 1e-10)
            chosen.append(index)
        # The recorded path is the exact value of the chosen prefixes.
        for step in range(len(result.indices)):
            exact = exact_value(
                A_SMALL, P_SMALL, G_SMALL, floats, W_SMALL, result.indices[: step + 1]
            )
            self.assertLess(abs(result.values[step] - float(exact)), 1e-10)
        prior = exact_value(A_SMALL, P_SMALL, G_SMALL, floats, W_SMALL, ())
        self.assertLess(abs(result.initial_value - float(prior)), 1e-12)

    def test_the_error_bound_is_ten_tolerances_of_the_prior_trace(self) -> None:
        """``e = 10 tol sum_i w_i (G C0 G')_ii`` with the exact prior covariance."""
        c0 = mm(P_SMALL, tr(P_SMALL))
        prior = mm(mm(G_SMALL, c0), tr(G_SMALL))
        trace = sum(w * prior[i][i] for i, w in enumerate(W_SMALL))
        self.assertAlmostEqual(
            self.result.value_error_bound / (10 * 1e-10), float(trace), places=9
        )

    def test_a_loose_tolerance_stays_inside_the_bound(self) -> None:
        """At tolerance 1e-3 every computed value is within ``e`` of the exact one."""
        loose = small_run(tolerance=1e-3)
        floats = [float(v) for v in VAR_SMALL]
        for j in range(len(A_SMALL)):
            exact = float(exact_value(A_SMALL, P_SMALL, G_SMALL, floats, W_SMALL, (j,)))
            error = abs(loose.candidate_values[0][j] - exact)
            self.assertLessEqual(error, loose.value_error_bound)
        self.assertGreater(loose.value_error_bound, self.result.value_error_bound)

    def test_greedy_is_not_optimal_here_and_the_optimum_is_exact(self) -> None:
        """Greedy 20.05 against the exhaustive optimum 15.54 (a different set)."""
        self.assertEqual(self.best.indices, (2, 3, 5, 7))
        self.assertEqual(sorted(self.result.indices), [2, 3, 4, 7])
        exact_best = exact_value(
            A_SMALL,
            P_SMALL,
            G_SMALL,
            [float(v) for v in VAR_SMALL],
            W_SMALL,
            (2, 3, 5, 7),
        )
        self.assertLess(abs(self.best.value - float(exact_best)), 1e-9)
        self.assertGreater(self.result.values[-1], self.best.value + 1.0)
        # The ranking of the exhaustive oracle contains the greedy set, after the best.
        ranking = dict(self.best.ranking)
        greedy_value = ranking[tuple(sorted(self.result.indices))]
        self.assertLess(abs(greedy_value - self.result.values[-1]), 1e-8)
        self.assertGreater(greedy_value, self.best.value)

    def test_unweighted_trace_and_a_weighted_subset_of_quantities(self) -> None:
        """Weights ``None`` equal all ones; a zero weight drops a quantity."""
        plain = small_run(weights=None)
        ones = small_run(weights=[1.0, 1.0, 1.0])
        self.assertEqual(plain.indices, ones.indices)
        self.assertEqual(plain.values, ones.values)
        reference = design.greedy_linear_design(
            as_floats(A_SMALL),
            [float(v) for v in VAR_SMALL],
            prior_covariance=covariance_of(as_floats(P_SMALL)),
            budget=4,
            criterion="goal",
            goal=G_SMALL,
        )
        self.assertEqual(plain.indices, reference.indices)
        dropped = small_run(weights=[1.0, 0.0, 1.0])
        reference = design.greedy_linear_design(
            as_floats(A_SMALL),
            [float(v) for v in VAR_SMALL],
            prior_covariance=covariance_of(as_floats(P_SMALL)),
            budget=4,
            criterion="goal",
            goal=[G_SMALL[0], G_SMALL[2]],
        )
        self.assertEqual(dropped.indices, reference.indices)
        for ours, theirs in zip(dropped.values, reference.values, strict=True):
            self.assertLess(abs(ours - theirs), 1e-8)

    def test_the_final_covariance_is_the_qoi_covariance_of_the_selection(self) -> None:
        """``covariance`` equals the exact ``G C_S G'`` of the final design."""
        result = self.result
        floats = [float(v) for v in VAR_SMALL]
        rows = [A_SMALL[i] for i in result.indices]
        c0 = mm(P_SMALL, tr(P_SMALL))
        ac0 = mm(rows, c0)
        s = mm(ac0, tr(rows))
        for k, i in enumerate(result.indices):
            s[k][k] += Q(floats[i])
        cross = mm(ac0, tr(G_SMALL))
        prior = mm(mm(G_SMALL, c0), tr(G_SMALL))
        reduced = mm(mm(tr(cross), inv(s)), cross)
        for i in range(3):
            for j in range(3):
                exact = float(prior[i][j] - reduced[i][j])
                self.assertLess(abs(result.covariance[i][j] - exact), 1e-10)
                self.assertLess(
                    abs(result.prior_covariance[i][j] - float(prior[i][j])), 1e-12
                )

    def test_budget_prefixes_and_candidate_subsets(self) -> None:
        """A smaller budget is a prefix; ``candidates`` restricts the choice."""
        short = small_run(budget=2)
        self.assertEqual(short.indices, self.result.indices[:2])
        restricted = small_run(candidates=[0, 1, 2, 3, 4], budget=3)
        reference = design.greedy_linear_design(
            [as_floats(A_SMALL)[i] for i in range(5)],
            [float(VAR_SMALL[i]) for i in range(5)],
            prior_covariance=covariance_of(as_floats(P_SMALL)),
            budget=3,
            criterion="goal",
            goal=scaled_goal(G_SMALL, W_SMALL),
        )
        self.assertEqual(restricted.indices, reference.indices)
        self.assertTrue(set(restricted.indices) <= {0, 1, 2, 3, 4})
        self.assertEqual(restricted.candidate_count, 5)
        self.assertEqual(restricted.step_evaluations, (5, 4, 3))


class GreedyDiffersFromExhaustiveTest(unittest.TestCase):
    """Two unit-noise rows beat the single row that measures the goal directly."""

    A = [[1, 0], [-2, -2], [2, -2]]
    G = [[2, 0]]

    def test_exact_values_of_greedy_and_exhaustive(self) -> None:
        """Greedy ends at 10/7 on {0, 1}; the pair {1, 2} gives 4/9."""
        p = [[1, 0], [0, 1]]
        var = [1.0, 1.0, 1.0]
        # Exact values by the data-space formula: 4 C_11 for the goal 2 x_1.
        self.assertEqual(exact_value(self.A, p, self.G, var, [1], (0,)), Q(2))
        self.assertEqual(exact_value(self.A, p, self.G, var, [1], (0, 1)), Q(10, 7))
        self.assertEqual(exact_value(self.A, p, self.G, var, [1], (1, 2)), Q(4, 9))
        values = {
            pair: exact_value(self.A, p, self.G, var, [1], pair)
            for pair in itertools.combinations(range(3), 2)
        }
        self.assertEqual(min(values, key=values.get), (1, 2))
        result = design.greedy_goal_sensor_design(
            as_floats(self.A),
            var,
            prior_factor=as_floats(p),
            qoi=as_floats(self.G),
            budget=2,
        )
        self.assertEqual(result.indices, (0, 1))
        self.assertLess(abs(result.values[0] - 2.0), 1e-12)
        # Round 1: rows 1 and 2 give 20/9 against 2; round 2: rows 1 and 2 tie exactly.
        self.assertLess(abs(result.margins[0] - 2 / 9), 1e-12)
        self.assertEqual(result.margins[1], 0.0)
        self.assertEqual(result.resolved, (True, False))
        self.assertLess(abs(result.values[1] - 10 / 7), 1e-12)
        best = design.exhaustive_linear_design(
            as_floats(self.A),
            var,
            prior_covariance=as_floats(p),
            size=2,
            criterion="goal",
            goal=as_floats(self.G),
        )
        self.assertEqual(best.indices, (1, 2))
        self.assertLess(abs(best.value - 4 / 9), 1e-12)
        self.assertGreater(result.values[-1], best.value + 0.9)
        dense = design.greedy_linear_design(
            as_floats(self.A),
            var,
            prior_covariance=as_floats(p),
            budget=2,
            criterion="goal",
            goal=as_floats(self.G),
        )
        self.assertEqual(dense.indices, result.indices)


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------


class CountsTest(unittest.TestCase):
    """Solve and application counts against independent reasoning and a wrapper."""

    def test_counts_are_those_of_the_loop_structure(self) -> None:
        """Three solves per evaluation; N, N-1, ... evaluations per step."""
        a = linalg.CountingOperator(linalg.DenseOperator(as_floats(A_SMALL)))
        g = linalg.CountingOperator(linalg.DenseOperator(as_floats(G_SMALL)))
        p = linalg.CountingOperator(linalg.DenseOperator(as_floats(P_SMALL)))
        result = design.greedy_goal_sensor_design(
            a,
            [float(v) for v in VAR_SMALL],
            prior_factor=p,
            qoi=g,
            budget=3,
        )
        evaluations = (8, 7, 6)
        self.assertEqual(result.step_evaluations, evaluations)
        self.assertEqual(result.evaluations, 21)
        self.assertEqual(result.step_solves, tuple(3 * e for e in evaluations))
        self.assertEqual(result.solves, 63)
        # Every solve costs its iterations plus two applications (start and the
        # true-residual check); the totals agree with the per-step sums.
        self.assertEqual(
            result.precision_applications, result.cg_iterations + 2 * result.solves
        )
        self.assertEqual(
            result.precision_applications, sum(result.step_precision_applications)
        )
        # Independent counts from wrappers placed around the user's operators.
        self.assertEqual(a.counts.forward, result.precision_applications)
        self.assertEqual(a.counts.transpose, result.precision_applications)
        self.assertEqual(result.forward_counts, a.counts)
        self.assertEqual(result.factor_counts, p.counts)
        self.assertEqual(result.qoi_counts, g.counts)
        self.assertEqual(g.counts.forward, 0)
        self.assertEqual(g.counts.transpose, result.solves)
        self.assertEqual(p.counts.forward, result.precision_applications)
        self.assertEqual(
            p.counts.transpose, result.precision_applications + result.solves
        )

    def test_each_solve_converges_within_a_small_multiple_of_the_dimension(
        self,
    ) -> None:
        """At most 2 r iterations per solve; true residuals within the check."""
        result = small_run()
        self.assertLessEqual(result.cg_iterations, result.solves * 2 * 6)
        self.assertLessEqual(result.max_relative_residual, 10 * result.tolerance)

    def test_a_rejected_last_round_is_counted_and_has_no_index(self) -> None:
        """Candidates that carry no information about the goal stop the run."""
        # Goal x_1, unit prior; rows e_1, e_2, e_2: after e_1 nothing is gained.
        a = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        result = design.greedy_goal_sensor_design(
            a,
            [1.0, 1.0, 1.0],
            prior_factor=((1.0, 0.0), (0.0, 1.0)),
            qoi=((1.0, 0.0),),
            budget=3,
        )
        self.assertEqual(result.indices, (0,))
        self.assertEqual(result.stop_reason, "no_resolved_gain")
        self.assertEqual(result.step_evaluations, (3, 2))
        self.assertEqual(len(result.candidate_values), 2)
        self.assertEqual(result.evaluations, 5)
        self.assertEqual(result.solves, 5)
        self.assertLess(abs(result.values[0] - 0.5), 1e-12)
        self.assertEqual(result.resolved[1], False)
        self.assertLess(abs(result.covariance[0][0] - 0.5), 1e-12)


class TiesTest(unittest.TestCase):
    """Exact ties go to the lowest index and are reported unresolved."""

    def test_identical_rows_tie_exactly(self) -> None:
        """Rows 1 and 3 are equal and best; the lowest index wins, margin 0."""
        a = [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
        result = design.greedy_goal_sensor_design(
            a,
            [1.0, 1.0, 1.0, 1.0],
            prior_factor=((2.0, 0.0), (0.0, 1.0)),
            qoi=((1.0, 0.0),),
            budget=1,
        )
        self.assertEqual(result.indices, (1,))
        self.assertEqual(result.margins, (0.0,))
        self.assertEqual(result.resolved, (False,))
        self.assertEqual(result.candidate_values[0][1], result.candidate_values[0][3])
        # Exact value: the prior variance 4 becomes 4/(1 + 4) = 4/5.
        self.assertLess(abs(result.values[0] - 0.8), 1e-12)


class NearTiesTest(unittest.TestCase):
    """Differences below the stated error bound are not decided by the routine."""

    def test_a_gain_below_twice_the_bound_is_not_taken(self) -> None:
        """An exact gain of about 1e-10 stops the run; it is positive, not resolved."""
        delta = 2.0**-15
        p = [[1, 0], [Q(1, 2), 1]]
        a = [[1, 0], [0, Q(delta)]]
        g = [[1, 0]]
        exact_one = exact_value(a, p, g, [1, 1], [1], (0,))
        exact_two = exact_value(a, p, g, [1, 1], [1], (0, 1))
        exact_gain = exact_one - exact_two
        self.assertEqual(exact_one, Q(1, 2))
        self.assertGreater(exact_gain, 0)
        result = design.greedy_goal_sensor_design(
            as_floats(a),
            [1.0, 1.0],
            prior_factor=as_floats(p),
            qoi=as_floats(g),
            budget=2,
        )
        # The prior trace is G C0 G' = 1, so e = 10 * 1e-10 = 1e-9.
        self.assertLess(abs(result.value_error_bound - 1e-9), 1e-15)
        self.assertLess(exact_gain, 2 * Q(result.value_error_bound))
        self.assertEqual(result.indices, (0,))
        self.assertEqual(result.stop_reason, "no_resolved_gain")
        self.assertEqual(result.resolved, (True, False))

    def test_a_margin_below_twice_the_bound_is_reported_unresolved(self) -> None:
        """Rows (1, 0) and (1, eps): the margin is eps^2 / (4 + 2 eps^2), 5.8e-11."""
        eps = 2.0**-16
        result = design.greedy_goal_sensor_design(
            [[1.0, 0.0], [1.0, eps]],
            [1.0, 1.0],
            prior_factor=((1.0, 0.0), (0.0, 1.0)),
            qoi=((1.0, 0.0),),
            budget=1,
        )
        exact_margin = Q(eps) ** 2 / (2 * (2 + Q(eps) ** 2))
        self.assertEqual(result.indices, (0,))
        self.assertLess(abs(result.margins[0] - float(exact_margin)), 1e-13)
        self.assertGreater(result.margins[0], 0.0)
        self.assertLess(result.margins[0], 2 * result.value_error_bound)
        self.assertEqual(result.resolved, (False,))


# ---------------------------------------------------------------------------
# The rank-one identity (derived here) against recomputation
# ---------------------------------------------------------------------------


class RankOneIdentityTest(unittest.TestCase):
    """``M_new = M - u u'/(s^2 + d)`` with ``u = G C a``, ``d = a' C a``."""

    def test_identity_against_recomputation_and_its_solve_count(self) -> None:
        """Appending the candidate row gives ``u`` and ``d``; the update matches."""
        a = as_floats(A_SMALL)
        p = as_floats(P_SMALL)
        g = as_floats(G_SMALL)
        variances = [float(v) for v in VAR_SMALL]
        current = (2, 5)
        noise = linalg.DiagonalCovariance([variances[i] for i in current])
        base = inverse.qoi_posterior_covariance(
            tuple(a[i] for i in current), noise=noise, prior_factor=p, qoi=g
        )
        for j in (0, 1, 3, 4, 6, 7):
            augmented = inverse.qoi_posterior_covariance(
                tuple(a[i] for i in current),
                noise=noise,
                prior_factor=p,
                qoi=(*g, a[j]),
            )
            u = [augmented.latent_covariance[i][3] for i in range(3)]
            d = augmented.latent_covariance[3][3]
            updated = [
                [
                    base.latent_covariance[i][k] - u[i] * u[k] / (variances[j] + d)
                    for k in range(3)
                ]
                for i in range(3)
            ]
            trial = (*current, j)
            recomputed = inverse.qoi_posterior_covariance(
                tuple(a[i] for i in trial),
                noise=linalg.DiagonalCovariance([variances[i] for i in trial]),
                prior_factor=p,
                qoi=g,
            )
            for i in range(3):
                for k in range(3):
                    self.assertLess(
                        abs(updated[i][k] - recomputed.latent_covariance[i][k]), 1e-9
                    )
            # Not cheaper: q + 1 solves against q for the recomputation.
            self.assertEqual(augmented.solves, recomputed.solves + 1)

    def test_identity_against_exact_fractions(self) -> None:
        """The same identity with exact ``u`` and ``d`` from the data-space formula."""
        var = [Q(v) for v in VAR_SMALL]
        c0 = mm(P_SMALL, tr(P_SMALL))
        current = (2, 5)
        j = 3

        def cov_of(g_rows, subset):
            """Return ``G C_S G'`` exactly."""
            prior = mm(mm(g_rows, c0), tr(g_rows))
            rows = [A_SMALL[i] for i in subset]
            ac0 = mm(rows, c0)
            s = mm(ac0, tr(rows))
            for k, i in enumerate(subset):
                s[k][k] += var[i]
            cross = mm(ac0, tr(g_rows))
            reduced = mm(mm(tr(cross), inv(s)), cross)
            return [
                [prior[i][k] - reduced[i][k] for k in range(len(g_rows))]
                for i in range(len(g_rows))
            ]

        base = cov_of(G_SMALL, current)
        both = cov_of([*G_SMALL, A_SMALL[j]], current)
        u = [both[i][3] for i in range(3)]
        d = both[3][3]
        after = cov_of(G_SMALL, (*current, j))
        for i in range(3):
            for k in range(3):
                self.assertEqual(base[i][k] - u[i] * u[k] / (var[j] + d), after[i][k])


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class RefusalTest(unittest.TestCase):
    """Invalid inputs are refused; nothing is returned for them."""

    def call(self, **overrides):
        """Call the routine on the small case with overrides."""
        arguments = {
            "operator": as_floats(A_SMALL),
            "noise_variances": [float(v) for v in VAR_SMALL],
            "prior_factor": as_floats(P_SMALL),
            "qoi": as_floats(G_SMALL),
            "budget": 2,
        }
        arguments.update(overrides)
        operator = arguments.pop("operator")
        variances = arguments.pop("noise_variances")
        return design.greedy_goal_sensor_design(operator, variances, **arguments)

    def test_an_empty_candidate_set_is_refused(self) -> None:
        """No eligible candidate."""
        with self.assertRaisesRegex(ValueError, "candidate set is empty"):
            self.call(candidates=[])
        with self.assertRaises((ValueError, TypeError)):
            self.call(operator=(), noise_variances=[])

    def test_a_budget_larger_than_the_candidates_is_refused(self) -> None:
        """Without repeats the budget cannot exceed the number of candidates."""
        with self.assertRaisesRegex(ValueError, "exceeds the 8 eligible"):
            self.call(budget=9)
        with self.assertRaisesRegex(ValueError, "exceeds the 3 eligible"):
            self.call(budget=4, candidates=[0, 1, 2])

    def test_a_zero_budget_and_a_wrong_type_are_refused(self) -> None:
        """Budget 0 and non-integers."""
        with self.assertRaisesRegex(ValueError, "budget must be positive"):
            self.call(budget=0)
        with self.assertRaises(TypeError):
            self.call(budget=2.0)
        with self.assertRaises(TypeError):
            self.call(budget=True)
        with self.assertRaises(ValueError):
            self.call(budget=-1)

    def test_a_zero_goal_is_refused(self) -> None:
        """A zero quantity matrix, zero weights, or a goal outside the prior range."""
        with self.assertRaisesRegex(ValueError, "zero prior variance"):
            self.call(qoi=((0.0,) * 6, (0.0,) * 6))
        with self.assertRaisesRegex(ValueError, "at least one weight must be positive"):
            self.call(weights=[0.0, 0.0, 0.0])
        # A quantity that the rank deficient prior cannot see has zero variance.
        a = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "zero prior variance"):
            design.greedy_goal_sensor_design(
                a,
                [1.0, 1.0],
                prior_factor=((1.0,), (0.0,)),
                qoi=((0.0, 1.0),),
                budget=1,
            )

    def test_invalid_weights_variances_and_candidates_are_refused(self) -> None:
        """Shapes, signs and index types."""
        with self.assertRaisesRegex(ValueError, "weights has 2 entries"):
            self.call(weights=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            self.call(weights=[1.0, -1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "finite and non-negative"):
            self.call(weights=[1.0, math.nan, 1.0])
        with self.assertRaisesRegex(ValueError, "noise_variances has 3 entries"):
            self.call(noise_variances=[1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            self.call(noise_variances=[1.0] * 7 + [0.0])
        with self.assertRaisesRegex(ValueError, "out of range"):
            self.call(candidates=[0, 8])
        with self.assertRaisesRegex(ValueError, "must not repeat"):
            self.call(candidates=[0, 1, 1])
        with self.assertRaises(TypeError):
            self.call(candidates=[0, 1.0])
        with self.assertRaises(TypeError):
            self.call(candidates=[True, 1])

    def test_dimension_mismatches_and_the_tolerance_come_from_the_qoi_route(
        self,
    ) -> None:
        """Errors of the reused routine are not swallowed."""
        with self.assertRaises(ValueError):
            self.call(qoi=((1.0, 0.0, 0.0),))
        with self.assertRaises(ValueError):
            self.call(qoi=())
        with self.assertRaises(ValueError):
            self.call(tolerance=0.0)
        with self.assertRaisesRegex(ValueError, "no convergence"):
            self.call(max_iterations=1)


class ExportTest(unittest.TestCase):
    """The public names are exported."""

    def test_names_are_exported(self) -> None:
        """Both names are in the package namespace and ``__all__``."""
        for name in ("greedy_goal_sensor_design", "GoalSensorDesignResult"):
            self.assertIn(name, design.__all__)
            self.assertTrue(hasattr(design, name))


# ---------------------------------------------------------------------------
# A larger case without any n x n object
# ---------------------------------------------------------------------------


class DenseConversion(AssertionError):
    """Raised by the sentinel when an operator is applied to a unit vector."""


def guarded(shape, forward, transpose):
    """Return an operator that raises if a unit vector is applied (materialization)."""

    def refuse_unit(vector):
        """Raise when ``vector`` looks like a column of the identity."""
        if (
            len(vector) > 2
            and sum(1 for x in vector if x != 0.0) == 1
            and max(vector) == 1.0
        ):
            raise DenseConversion("unit vector applied: dense conversion")

    def apply_forward(v):
        """Apply the forward action."""
        refuse_unit(v)
        return forward(v)

    def apply_transpose(u):
        """Apply the transpose action."""
        refuse_unit(u)
        return transpose(u)

    return linalg.CallbackOperator(
        shape, apply_forward, apply_transpose, name="sentinel"
    )


def deconvolution_problem(n, m, *, guard=True, width=4.0):
    """Return ``(A, P)``: ``m`` blurred point readings of a signal, Brownian prior.

    ``A`` samples ``m`` points of a Gaussian blur of the length-``n`` signal;
    ``P`` is the scaled cumulative sum, so ``C0 = P P'`` has entries
    ``min(i, j)/n``. Both are written out here, not taken from the library.
    """
    kernel = [math.exp(-0.5 * (k / width) ** 2) for k in range(-9, 10)]
    total = sum(kernel)
    kernel = [k / total for k in kernel]
    step = n // m
    indices = [step // 2 + step * j for j in range(m)]

    def forward(x):
        """Return the blurred values at the sample points."""
        return [
            math.fsum(kernel[k] * x[i - k + 9] for k in range(19) if 0 <= i - k + 9 < n)
            for i in indices
        ]

    def transpose(y):
        """Return ``A'y``."""
        out = [0.0] * n
        for i, value in zip(indices, y, strict=True):
            for k in range(19):
                j = i - k + 9
                if 0 <= j < n:
                    out[j] += kernel[k] * value
        return out

    scale = 1.0 / math.sqrt(n)

    def cumulative(v):
        """Return the scaled running sum."""
        running = 0.0
        out = []
        for x in v:
            running += x
            out.append(scale * running)
        return out

    def reverse_cumulative(v):
        """Return the transpose of the scaled running sum."""
        running = 0.0
        out = []
        for x in reversed(v):
            running += x
            out.append(scale * running)
        return out[::-1]

    if guard:
        return (
            guarded((m, n), forward, transpose),
            guarded((n, n), cumulative, reverse_cumulative),
        )
    return (
        linalg.CallbackOperator((m, n), forward, transpose),
        linalg.CallbackOperator((n, n), cumulative, reverse_cumulative),
    )


class LargerCaseTest(unittest.TestCase):
    """``n = 1000``: no dense conversion, the dense routes on the data-space model."""

    N_STATE = 1000
    N_CAND = 10
    NOISE = 0.02**2
    WEIGHTS = [1.0, 2.0, 1.0]

    @classmethod
    def setUpClass(cls) -> None:
        """Build the problem, run the selection, and build the dense references."""
        n, m = cls.N_STATE, cls.N_CAND
        cls.a, cls.p = deconvolution_problem(n, m, guard=True)
        cls.g = [
            [1.0 / 51 if abs(j - i) <= 25 else 0.0 for j in range(n)]
            for i in (100, 500, 900)
        ]
        cls.result = design.greedy_goal_sensor_design(
            cls.a,
            [cls.NOISE] * m,
            prior_factor=cls.p,
            qoi=cls.g,
            budget=3,
            weights=cls.WEIGHTS,
        )
        # Reference: the data-space model of the pair (A x, G x) with prior
        # covariance [[A C0 A', A C0 G'], [G C0 A', G C0 G']]. The unguarded
        # copies of the operators are applied to the m + q vectors it needs,
        # which is legitimate; the model has dimension m + q = 15, not n.
        plain_a, plain_p = deconvolution_problem(n, m, guard=False)

        def c0(v):
            """Return ``P P' v``."""
            return plain_p.matvec(plain_p.rmatvec(v))

        a_rows = []
        for j in range(m):
            e = [0.0] * m
            e[j] = 1.0
            a_rows.append(plain_a.rmatvec(e))
        c0_rows = [c0(row) for row in a_rows]
        c0_goal = [c0(row) for row in cls.g]
        size = m + 3
        sigma = [[0.0] * size for _ in range(size)]
        for i in range(m):
            for j in range(m):
                sigma[i][j] = math.fsum(
                    x * y for x, y in zip(a_rows[i], c0_rows[j], strict=True)
                )
            for k in range(3):
                value = math.fsum(
                    x * y for x, y in zip(a_rows[i], c0_goal[k], strict=True)
                )
                sigma[i][m + k] = value
                sigma[m + k][i] = value
        for k in range(3):
            for k2 in range(3):
                sigma[m + k][m + k2] = math.fsum(
                    x * y for x, y in zip(cls.g[k], c0_goal[k2], strict=True)
                )
        cls.sigma = [tuple(row) for row in sigma]
        cls.model_rows = [
            tuple(1.0 if c == j else 0.0 for c in range(size)) for j in range(m)
        ]
        cls.model_goal = [
            tuple(math.sqrt(cls.WEIGHTS[k]) if c == m + k else 0.0 for c in range(size))
            for k in range(3)
        ]
        cls.dense = design.greedy_linear_design(
            cls.model_rows,
            [cls.NOISE] * m,
            prior_covariance=cls.sigma,
            budget=3,
            criterion="goal",
            goal=cls.model_goal,
        )
        cls.best = design.exhaustive_linear_design(
            cls.model_rows,
            [cls.NOISE] * m,
            prior_covariance=cls.sigma,
            size=3,
            criterion="goal",
            goal=cls.model_goal,
        )

    def test_no_dense_conversion_and_the_counts(self) -> None:
        """The sentinels did not fire; applications are far fewer than n per solve."""
        result = self.result
        self.assertEqual(result.dimension, 1000)
        self.assertEqual(result.step_evaluations, (10, 9, 8))
        self.assertEqual(result.solves, 3 * 27)
        self.assertTrue(result.cg_iterations / result.solves < 100)
        self.assertLessEqual(result.max_relative_residual, 10 * result.tolerance)
        self.assertEqual(result.forward_counts.forward, result.precision_applications)

    def test_the_sentinel_does_fire_on_materialization(self) -> None:
        """Materializing the guarded prior factor raises: the guard is not vacuous."""
        with self.assertRaises(DenseConversion):
            linalg.materialize(self.p, max_entries=10**7)

    def test_a_loose_tolerance_stays_inside_the_bound_at_n_1000(self) -> None:
        """The last round at tolerance 1e-3 against exact Fraction values."""
        m = self.N_CAND
        loose = design.greedy_goal_sensor_design(
            self.a,
            [self.NOISE] * m,
            prior_factor=self.p,
            qoi=self.g,
            budget=3,
            weights=self.WEIGHTS,
            tolerance=1e-3,
        )
        self.assertEqual(loose.indices, self.result.indices)
        self.assertGreater(
            loose.value_error_bound, 1e-3 * self.result.value_error_bound
        )
        base = loose.indices[:2]
        for j in range(m):
            if j in base:
                continue
            subset = (*base, j)
            sub = [
                [
                    Q(self.sigma[i][k]) + (Q(self.NOISE) if i == k else Q(0))
                    for k in subset
                ]
                for i in subset
            ]
            cross = [[Q(self.sigma[i][m + k]) for k in range(3)] for i in subset]
            reduced = mm(mm(tr(cross), inv(sub)), cross)
            exact = sum(
                w * (Q(self.sigma[m + k][m + k]) - reduced[k][k])
                for k, w in enumerate(self.WEIGHTS)
            )
            error = abs(loose.candidate_values[2][j] - float(exact))
            self.assertLessEqual(error, loose.value_error_bound)

    def test_selection_and_values_equal_the_dense_data_space_route(self) -> None:
        """Same set, same path, within the stated bound; greedy against exhaustive."""
        result = self.result
        self.assertEqual(result.indices, self.dense.indices)
        self.assertEqual(result.resolved, (True, True, True))
        for ours, theirs in zip(result.values, self.dense.values, strict=True):
            self.assertLess(abs(ours - theirs), 1e-8)
        self.assertLess(abs(result.initial_value - self.dense.initial_value), 1e-9)
        # The optimum of the exhaustive oracle is never worse than greedy.
        self.assertLessEqual(self.best.value, result.values[-1] + 1e-9)


if __name__ == "__main__":
    unittest.main()
