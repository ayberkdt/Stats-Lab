"""Tests of the worst-case expectation over a type-p Wasserstein ball (MR-11-08).

Every expected value comes from a route written in this file: hand solutions in
``fractions.Fraction``, an enumeration of all bases (vertices) of the linear
program solved by Gaussian elimination in ``Fraction``, the one-parameter
Lagrangian of the budget row minimized over its breakpoints (a different
algorithm from the simplex method under test), the total-variation
correspondence (``worst_case_expectation_tv``, a different module), and the
exact transport solver of ``uncertis.stats.information`` for the distance of the
returned distribution. Nothing is taken from the module under test except the
object being tested.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.core import MODULE_STABILITY
from uncertis.engineering.risk import (
    MAX_WASSERSTEIN_ORDER,
    WASSERSTEIN_METRICS,
    WassersteinWorstCase,
    ground_distance_matrix,
    wasserstein_dual_bound,
    worst_case_expectation_tv,
    worst_case_expectation_wasserstein,
    worst_case_expectation_wasserstein_points,
)
from uncertis.stats.information import discrete_wasserstein, exact_transport

F = Fraction


def solve_square(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction] | None:
    """Solve ``a x = b`` by Gauss-Jordan elimination in exact arithmetic.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution, or ``None`` when the matrix is singular.

    """
    size = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(size):
        pivot = next((r for r in range(col, size) if m[r][col] != 0), None)
        if pivot is None:
            return None
        m[col], m[pivot] = m[pivot], m[col]
        scale = m[col][col]
        m[col] = [v / scale for v in m[col]]
        for r in range(size):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][size] for i in range(size)]


def vertex_enumeration(
    losses: list[Fraction],
    cost: list[list[Fraction]],
    weights: list[Fraction],
    budget: Fraction,
) -> Fraction | None:
    """Return the optimum of the LP by trying every basis (every vertex).

    Variables are the ``n m`` plan entries and one slack; constraints are the
    ``n`` row sums and the budget row. Every choice of ``n + 1`` columns is a
    candidate basis; the feasible basic solutions are the vertices.

    Args:
        losses: Candidate losses.
        cost: Ground costs ``c_ij``.
        weights: Atom probabilities.
        budget: ``B``.

    Returns:
        The maximum loss over the vertices, or ``None`` if there is none.

    """
    n, m = len(weights), len(losses)
    columns = n * m + 1
    matrix = [[F(0)] * columns for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            matrix[i][i * m + j] = F(1)
            matrix[n][i * m + j] = cost[i][j]
    matrix[n][n * m] = F(1)
    rhs = [*weights, budget]
    objective = [losses[k % m] for k in range(n * m)] + [F(0)]
    best: Fraction | None = None
    for chosen in itertools.combinations(range(columns), n + 1):
        sub = [[matrix[r][c] for c in chosen] for r in range(n + 1)]
        x = solve_square(sub, rhs)
        if x is None or any(v < 0 for v in x):
            continue
        value = sum((objective[c] * v for c, v in zip(chosen, x, strict=True)), F(0))
        if best is None or value > best:
            best = value
    return best


def lagrangian_optimum(
    losses: list[Fraction],
    cost: list[list[Fraction]],
    weights: list[Fraction],
    budget: Fraction,
) -> Fraction:
    """Return the optimum as the minimum of the dual over its breakpoints.

    ``g(lambda) = lambda B + sum_i p_i max_j (L_j - lambda c_ij)`` is convex and
    piecewise linear; for a feasible budget its minimum is attained at zero or
    at a breakpoint ``(L_j - L_k) / (c_ij - c_ik) > 0`` and equals the optimum
    of the linear program (strong duality of a bounded feasible LP).

    Args:
        losses: Candidate losses.
        cost: Ground costs.
        weights: Atom probabilities.
        budget: ``B`` (at least ``sum_i p_i min_j c_ij``).

    Returns:
        The minimum of ``g`` over zero and all breakpoints.

    """
    candidates = {F(0)}
    for row in cost:
        for j, k in itertools.permutations(range(len(losses)), 2):
            dc = row[j] - row[k]
            dl = losses[j] - losses[k]
            if dc != 0 and dl / dc > 0:
                candidates.add(dl / dc)

    def g(lam: Fraction) -> Fraction:
        total = lam * budget
        for p_i, row in zip(weights, cost, strict=True):
            total += p_i * max(
                loss - lam * c for loss, c in zip(losses, row, strict=True)
            )
        return total

    return min(g(lam) for lam in candidates)


def min_budget(weights: list[Fraction], cost: list[list[Fraction]]) -> Fraction:
    """Return ``sum_i p_i min_j c_ij``, the smallest feasible budget.

    Args:
        weights: Atom probabilities.
        cost: Ground costs.

    Returns:
        The exact smallest budget with a feasible plan.

    """
    return sum((w * min(row) for w, row in zip(weights, cost, strict=True)), F(0))


def radius_for(budget: Fraction, order: int) -> float:
    """Return the smallest float radius whose exact power reaches the budget.

    Args:
        budget: Target ``B``.
        order: Integer order.

    Returns:
        A float ``r`` with ``Fraction(r) ** order >= budget``.

    """
    r = math.pow(float(budget), 1.0 / order)
    while F(r) ** order < budget:
        r = math.nextafter(r, math.inf)
    return r


def exact_instance(
    seed: int, n: int, m: int, top: int = 4
) -> tuple[list[Fraction], list[list[int]], list[Fraction], list[int]]:
    """Return a small random instance with integer losses, distances, weights.

    Args:
        seed: Random seed.
        n: Number of atoms.
        m: Number of candidates.
        top: Largest integer used for distances and losses.

    Returns:
        Losses, distances (ints), the exactly normalized weights and the
        integer weights they come from (what the module is given).

    """
    rng = random.Random(seed)
    losses = [F(rng.randint(0, top)) for _ in range(m)]
    distances = [[rng.randint(0, top) for _ in range(m)] for _ in range(n)]
    raw = [rng.randint(0, 5) for _ in range(n)]
    if sum(raw) == 0:
        raw[0] = 1
    total = sum(raw)
    return losses, distances, [F(w, total) for w in raw], raw


class HandSolvedTests(unittest.TestCase):
    """Cases solved by hand in exact arithmetic."""

    def test_two_atoms_type_one(self) -> None:
        """Atoms {0, 1} (1/2 each), candidates {0, 1}, losses (0, 10), rho 1/4."""
        result = worst_case_expectation_wasserstein(
            [0.0, 10.0], [[0.0, 1.0], [1.0, 0.0]], None, 0.25
        )
        # Moving mass t from the loss-0 atom to the loss-10 candidate costs t
        # and gains 10 t; the budget 1/4 allows t = 1/4: 5 + 10/4.
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.value_exact, F(15, 2))
        self.assertEqual(result.weights_exact, (F(1, 4), F(3, 4)))
        self.assertEqual(result.attained_cost, 0.25)
        self.assertEqual(result.dual_gap, 0.0)
        self.assertEqual(result.multiplier_exact, F(10))

    def test_one_atom_squared_cost_hull(self) -> None:
        """One atom at 0, candidates 0, 1, 2 with losses 0, 3, 4, order 2.

        Costs are (0, 1, 4). The value is the concave envelope of the points
        (cost, loss) = (0, 0), (1, 3), (4, 4) evaluated at the budget rho^2.
        """
        cases = {
            0.5: F(3, 4),  # B = 1/4: 3 * 1/4 on the first segment
            1.0: F(3),  # B = 1
            1.5: F(41, 12),  # B = 9/4: 3 (7/12) + 4 (5/12)
            2.0: F(4),  # B = 4: all mass on the loss-4 candidate
            3.0: F(4),  # saturated
        }
        for radius, expected in cases.items():
            with self.subTest(radius=radius):
                result = worst_case_expectation_wasserstein(
                    [0.0, 3.0, 4.0], [[0.0, 1.0, 2.0]], None, radius, order=2.0
                )
                self.assertEqual(result.value_exact, expected)
                self.assertTrue(result.converged)
        # The slope of the envelope is the multiplier: 3 on the first segment,
        # 1/3 on the second.
        low = worst_case_expectation_wasserstein(
            [0.0, 3.0, 4.0], [[0.0, 1.0, 2.0]], None, 0.5, order=2.0
        )
        high = worst_case_expectation_wasserstein(
            [0.0, 3.0, 4.0], [[0.0, 1.0, 2.0]], None, 1.5, order=2.0
        )
        self.assertEqual(low.multiplier_exact, F(3))
        self.assertEqual(high.multiplier_exact, F(1, 3))

    def test_squared_order_differs_from_unsquared_radius(self) -> None:
        """Using rho instead of rho^p would give 3 at radius 1.5, not 41/12.

        With order 1 and radius 1.5 the budget is 3/2; the envelope of
        (0, 0), (1, 3), (2, 4) has slopes 3 and 1, so the value is
        3 + 1/2 = 7/2, a different number; the order matters.
        """
        order_one = worst_case_expectation_wasserstein(
            [0.0, 3.0, 4.0], [[0.0, 1.0, 2.0]], None, 1.5, order=1.0
        )
        self.assertEqual(order_one.value_exact, F(7, 2))

    def test_rho_zero_is_the_empirical_expectation(self) -> None:
        """With every atom among the candidates, rho = 0 keeps the mass."""
        atoms = [0.0, 1.0, 3.0]
        weights = [0.5, 0.25, 0.25]
        loss = [2.0, 7.0, 1.0]
        result = worst_case_expectation_wasserstein_points(
            atoms, weights, atoms, loss, 0.0, order=2.0
        )
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.value_exact, F(1) + F(7, 4) + F(1, 4))
        self.assertEqual(result.weights_exact, (F(1, 2), F(1, 4), F(1, 4)))
        self.assertEqual(result.attained_cost, 0.0)

    def test_large_radius_reaches_the_maximum_loss(self) -> None:
        """A radius at or above the saturation radius gives max L exactly."""
        atoms = [0.0, 1.0, 3.0]
        support = [0.0, 1.0, 3.0, 5.0]
        loss = [2.0, 7.0, 1.0, 9.0]
        weights = [0.5, 0.25, 0.25]
        # Everything moved to 5: cost 1/2 * 5 + 1/4 * 4 + 1/4 * 2 = 4.
        at = worst_case_expectation_wasserstein_points(
            atoms, weights, support, loss, 4.0, order=1.0
        )
        self.assertEqual(at.value_exact, F(9))
        self.assertTrue(at.saturated)
        self.assertEqual(at.max_loss_radius, 4.0)
        self.assertEqual(at.weights_exact, (F(0), F(0), F(0), F(1)))
        below = worst_case_expectation_wasserstein_points(
            atoms, weights, support, loss, 3.5, order=1.0
        )
        self.assertFalse(below.saturated)
        self.assertLess(below.value_exact, F(9))
        beyond = worst_case_expectation_wasserstein_points(
            atoms, weights, support, loss, 100.0, order=1.0
        )
        self.assertEqual(beyond.value_exact, F(9))

    def test_infeasible_radius_is_certified(self) -> None:
        """Atoms that cannot reach a candidate within the radius: no plan."""
        # Atom 0 weighs 1; the nearest candidate is at distance 2; B_min = 2.
        args = ([0.0, 5.0], [[2.0, 3.0]], None)
        below = worst_case_expectation_wasserstein(*args, 1.9)
        self.assertEqual(below.status, "infeasible_certified")
        self.assertIsNone(below.value)
        self.assertEqual(below.plan, ())
        self.assertEqual(below.min_radius, 2.0)
        self.assertFalse(below.converged)
        at = worst_case_expectation_wasserstein(*args, 2.0)
        self.assertEqual(at.status, "converged")
        self.assertEqual(at.value_exact, F(0))
        self.assertEqual(at.budget_slack, 0.0)
        above = worst_case_expectation_wasserstein(*args, 3.0)
        self.assertEqual(above.value_exact, F(5))


class IndependentRouteTests(unittest.TestCase):
    """Agreement with vertex enumeration and with the Lagrangian route."""

    def test_vertex_enumeration_small_cases(self) -> None:
        """The optimum equals the best of all vertices (n = 2, m = 3 and 3 x 3)."""
        checked = 0
        for seed in range(40):
            n, m = (2, 3) if seed % 2 == 0 else (3, 3)
            losses, dist, weights, raw = exact_instance(seed, n, m)
            cost = [[F(d) for d in row] for row in dist]
            low = min_budget(weights, cost)
            for extra in (F(0), F(1, 3), F(1), F(5, 2)):
                radius = radius_for(low + extra, 1)
                budget = F(radius)
                expected = vertex_enumeration(losses, cost, weights, budget)
                result = worst_case_expectation_wasserstein(
                    [float(v) for v in losses],
                    [[float(d) for d in row] for row in dist],
                    [float(w) for w in raw],
                    radius,
                )
                self.assertIsNotNone(expected)
                self.assertEqual(result.status, "converged")
                self.assertEqual(result.value_exact, expected, (seed, extra))
                checked += 1
        self.assertGreaterEqual(checked, 100)

    def test_lagrangian_route_with_ties_and_zero_weights(self) -> None:
        """Many ties (distances in 0..2), zero weights, orders 1 and 2.

        Sizes run over ``n`` in 2..6 and ``m`` in 2..7, with both orders at
        several candidate counts (``m`` is drawn independently of the order).

        Ties are what make a simplex method cycle without an anti-cycling
        rule; the dual minimum over breakpoints is an independent route.
        """
        for seed in range(80):
            n, m = 2 + seed % 5, 2 + (seed * 7 // 5) % 6
            losses, dist, weights, raw = exact_instance(100 + seed, n, m, top=2)
            order = 1.0 + (seed // 6) % 2
            cost = [[F(d) ** int(order) for d in row] for row in dist]
            low = min_budget(weights, cost)
            for step in (0.0, 0.25, 0.5, 1.0, 2.0):
                radius = radius_for(low, int(order)) + step
                budget = F(radius) ** int(order)
                expected = lagrangian_optimum(losses, cost, weights, budget)
                result = worst_case_expectation_wasserstein(
                    [float(v) for v in losses],
                    [[float(d) for d in row] for row in dist],
                    [float(w) for w in raw],
                    radius,
                    order=order,
                )
                self.assertEqual(result.status, "converged", (seed, step))
                self.assertEqual(result.value_exact, expected, (seed, step, order))

    def test_dual_certificate_and_weak_duality(self) -> None:
        """The multiplier closes the gap; any other multiplier bounds from above."""
        rng = random.Random(7)
        for seed in range(25):
            losses, dist, weights, raw = exact_instance(300 + seed, 4, 5)
            cost = [[F(d) for d in row] for row in dist]
            low = min_budget(weights, cost)
            radius = radius_for(low, 1) + 0.75
            args = (
                [float(v) for v in losses],
                [[float(d) for d in row] for row in dist],
                [float(w) for w in raw],
                radius,
            )
            result = worst_case_expectation_wasserstein(*args)
            self.assertEqual(result.dual_gap, 0.0)
            self.assertEqual(result.dual_value, result.value)
            at_optimum = wasserstein_dual_bound(
                *args, multiplier=result.multiplier_exact or 0
            )
            self.assertEqual(at_optimum, result.value)
            for _ in range(5):
                lam = rng.uniform(0.0, 6.0)
                self.assertGreaterEqual(
                    wasserstein_dual_bound(*args, multiplier=lam) + 1e-12,
                    result.value or 0.0,
                )

    def test_plan_is_feasible_and_a_vertex(self) -> None:
        """Rows sum to the weights, entries are non-negative, support is small."""
        for seed in range(30):
            n, m = 4, 5
            losses, dist, weights, raw = exact_instance(500 + seed, n, m)
            cost = [[F(d) for d in row] for row in dist]
            low = min_budget(weights, cost)
            result = worst_case_expectation_wasserstein(
                [float(v) for v in losses],
                [[float(d) for d in row] for row in dist],
                [float(w) for w in raw],
                radius_for(low, 1) + 0.5,
            )
            plan = result.plan_exact
            for i in range(n):
                self.assertEqual(sum(plan[i], F(0)), weights[i])
                self.assertTrue(all(v >= 0 for v in plan[i]))
            spent = sum(
                (plan[i][j] * cost[i][j] for i in range(n) for j in range(m)), F(0)
            )
            self.assertLessEqual(spent, F(result.budget))
            self.assertEqual(float(spent), result.attained_cost)
            nonzero = sum(1 for row in plan for v in row if v != 0)
            self.assertLessEqual(nonzero, n + 1)
            self.assertEqual(result.marginal_residual, 0.0)
            self.assertGreaterEqual(result.min_plan_entry or 0.0, 0.0)
            self.assertAlmostEqual(math.fsum(result.weights), 1.0, places=14)


class StructureTests(unittest.TestCase):
    """Monotonicity, concavity and the total-variation correspondence."""

    def test_value_is_nondecreasing_and_concave_in_the_radius(self) -> None:
        """For order 1 the value is concave and non-decreasing in rho."""
        for seed in range(10):
            losses, dist, _weights, raw = exact_instance(700 + seed, 4, 5)
            values = []
            for k in range(0, 21):
                r = worst_case_expectation_wasserstein(
                    [float(v) for v in losses],
                    [[float(d) for d in row] for row in dist],
                    [float(w) for w in raw],
                    k / 4,
                )
                if r.status == "converged":
                    values.append(r.value_exact)
            self.assertGreaterEqual(len(values), 6)
            for a, b in zip(values, values[1:], strict=False):
                self.assertLessEqual(a, b)
            for a, b, c in zip(values, values[1:], values[2:], strict=False):
                self.assertGreaterEqual(b - a, c - b)

    def test_total_variation_correspondence(self) -> None:
        """Discrete metric, candidates = atoms: the type-1 ball is the TV ball.

        For distributions p and q on the same finite set and the 0-1 distance,
        ``min over couplings of P(X != Y) = 1 - sum_i min(p_i, q_i) =
        ||p - q||_1 / 2`` (coupling lemma, derived in the ADR). Hence
        ``W_1(p, q) <= rho`` iff ``||q - p||_1 <= 2 rho``, and the value equals
        ``worst_case_expectation_tv(L, p, rho, convention="tv")``. The match is
        asserted for order 1 and for order 3 (``0 ** 3 = 0`` and ``1 ** 3 = 1``
        leave the cost unchanged, so the budget is ``rho ** 3``).
        """
        rng = random.Random(11)
        for _ in range(15):
            n = rng.randint(2, 6)
            losses = [rng.uniform(-3.0, 5.0) for _ in range(n)]
            raw = [rng.uniform(0.05, 1.0) for _ in range(n)]
            weights = [w / math.fsum(raw) for w in raw]
            atoms = [float(i) for i in range(n)]
            distances = ground_distance_matrix(atoms, atoms, metric="discrete")
            for rho in (0.0, 0.05, 0.2, 0.5, 0.9, 1.0, 1.5):
                reference = worst_case_expectation_tv(
                    losses, weights, rho, convention="tv"
                ).value
                result = worst_case_expectation_wasserstein(
                    losses, distances, weights, rho
                )
                self.assertEqual(result.status, "converged")
                self.assertAlmostEqual(result.value or math.nan, reference, delta=1e-10)
        # Order 3 rescales the radius: budget rho ** 3, so rho3 = rho ** (1/3).
        losses = [0.0, 10.0]
        distances = ground_distance_matrix([0.0, 1.0], [0.0, 1.0], metric="discrete")
        third = worst_case_expectation_wasserstein(
            losses, distances, None, 0.5, order=3.0
        )
        self.assertEqual(third.value_exact, F(5) + F(10) * F(1, 8))
        self.assertEqual(
            worst_case_expectation_tv(losses, None, 0.125, convention="tv").value,
            float(third.value_exact or 0),
        )

    def test_transport_distance_of_the_worst_distribution(self) -> None:
        """An independent exact transport solve: W_p(P, q*) <= rho."""
        atoms = [0.0, 0.5, 2.0, 3.5]
        weights = [0.1, 0.4, 0.3, 0.2]
        support = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        for order in (1.0, 2.0):
            for radius in (0.0, 0.3, 0.75, 1.5):
                result = worst_case_expectation_wasserstein_points(
                    atoms,
                    weights,
                    support,
                    lambda z: (z[0] - 1.0) ** 2 - 0.3 * z[0],
                    radius,
                    order=order,
                )
                self.assertEqual(result.status, "converged")
                distance = discrete_wasserstein(
                    atoms, weights, support, result.weights, p=order
                )
                self.assertLessEqual(distance, radius + 1e-9)
                self.assertLessEqual(distance, (result.plan_radius or 0.0) + 1e-9)
                # With a positive multiplier the plan minimizes the cost among
                # couplings with the same second marginal, so a spent budget is
                # the transport distance. With multiplier 0 it need not be (see
                # test_spent_budget_with_zero_multiplier).
                if (
                    result.budget_slack == 0.0
                    and radius > 0.0
                    and (result.multiplier or 0.0) > 0.0
                ):
                    self.assertAlmostEqual(distance, radius, delta=1e-6)
                # Lipschitz sanity bound: |L(z) - L(x)| <= K |z - x| on [0, 4]
                # with K = 2 * 3 + 0.3 for the quadratic; value <= mean + K rho
                # for order 1 (derived in the ADR, checked here as a bound only).
                if order == 1.0:
                    base = math.fsum(
                        w * ((x - 1.0) ** 2 - 0.3 * x)
                        for w, x in zip(weights, atoms, strict=True)
                    )
                    self.assertLessEqual(result.value or math.inf, base + 6.3 * radius)

    def test_spent_budget_with_zero_multiplier(self) -> None:
        """A spent budget is not the transport distance when lambda = 0.

        Order 1, losses (1, 1, 2, 2), two atoms with weights 3:1 and radius
        3/2: the optimum is reached with the whole budget used but the
        multiplier is zero, and the exact transport distance of the returned
        law is 5/4, below the radius.
        """
        distances = [[2.0, 0.0, 2.0, 0.0], [2.0, 2.0, 1.0, 0.0]]
        result = worst_case_expectation_wasserstein(
            [1.0, 1.0, 2.0, 2.0], distances, [3.0, 1.0], 1.5
        )
        self.assertEqual(result.status, "converged")
        self.assertEqual(result.budget_slack, 0.0)
        self.assertEqual(result.multiplier, 0.0)
        transport = exact_transport([0.75, 0.25], result.weights, distances)
        self.assertAlmostEqual(transport.cost, 1.25, delta=1e-9)
        self.assertLess(transport.cost, 1.5)

    def test_points_wrapper_matches_matrix_form(self) -> None:
        """Vector atoms and the Euclidean metric against a matrix call."""
        atoms = [(0.0, 0.0), (1.0, 0.0)]
        support = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
        loss = [0.0, 1.0, 2.0, 5.0]
        by_points = worst_case_expectation_wasserstein_points(
            atoms, None, support, loss, 1.0
        )
        distances = [[math.dist(a, z) for z in support] for a in atoms]
        by_matrix = worst_case_expectation_wasserstein(loss, distances, None, 1.0)
        self.assertEqual(by_points.value_exact, by_matrix.value_exact)
        self.assertEqual(by_points.plan_exact, by_matrix.plan_exact)

    def test_ground_distance_matrix(self) -> None:
        """Hand values of every metric."""
        a = [(0.0, 0.0)]
        b = [(3.0, 4.0), (0.0, 0.0)]
        self.assertEqual(ground_distance_matrix(a, b), ((5.0, 0.0),))
        self.assertEqual(ground_distance_matrix(a, b, metric="l1"), ((7.0, 0.0),))
        self.assertEqual(ground_distance_matrix(a, b, metric="linf"), ((4.0, 0.0),))
        self.assertEqual(ground_distance_matrix(a, b, metric="discrete"), ((1.0, 0.0),))
        custom = ground_distance_matrix(a, b, metric=lambda u, v: abs(u[0] - v[0]))
        self.assertEqual(custom, ((3.0, 0.0),))
        self.assertEqual(ground_distance_matrix([1.0, 2.0], [4.0]), ((3.0,), (2.0,)))
        self.assertEqual(
            set(WASSERSTEIN_METRICS), {"euclidean", "l1", "linf", "discrete"}
        )


class ReportedRadiusTests(unittest.TestCase):
    """``min_radius`` and ``max_loss_radius`` are feasible when fed back."""

    def test_reviewer_example_feeds_back(self) -> None:
        """A non-dyadic case where the rounded-to-nearest root was infeasible."""
        losses = [0.0, 1.0]
        distances = [
            [0.029240811702558746, 1.5133184193561031],
            [2.695910930395495, 0.25163579507717304],
        ]
        first = worst_case_expectation_wasserstein(losses, distances, [1, 2], 5.0)
        # The nearest-rounded root 0.1775041339523016 is infeasible itself.
        old = worst_case_expectation_wasserstein(
            losses, distances, [1, 2], 0.1775041339523016
        )
        self.assertEqual(old.status, "infeasible_certified")
        self.assertGreater(first.min_radius, 0.1775041339523016)
        again = worst_case_expectation_wasserstein(
            losses, distances, [1, 2], first.min_radius
        )
        self.assertEqual(again.status, "converged")
        self.assertEqual(again.budget_slack, 0.0)
        below = worst_case_expectation_wasserstein(
            losses, distances, [1, 2], math.nextafter(first.min_radius, 0.0)
        )
        self.assertEqual(below.status, "infeasible_certified")

    def test_random_feedback(self) -> None:
        """Both radii fed back: feasible, saturated; one float lower: not."""
        rng = random.Random(5)
        for trial in range(300):
            order = (1.0, 2.0, 3.0, 1.5, 2.5)[trial % 5]
            n, m = rng.randint(1, 3), rng.randint(1, 4)
            losses = [rng.uniform(-1.0, 2.0) for _ in range(m)]
            distances = [[rng.uniform(0.0, 3.0) for _ in range(m)] for _ in range(n)]
            weights = [rng.randint(1, 5) for _ in range(n)]
            info = worst_case_expectation_wasserstein(
                losses, distances, weights, 100.0, order=order
            )
            fed = worst_case_expectation_wasserstein(
                losses, distances, weights, info.min_radius, order=order
            )
            self.assertNotEqual(fed.status, "infeasible_certified", trial)
            sat = worst_case_expectation_wasserstein(
                losses, distances, weights, info.max_loss_radius, order=order
            )
            self.assertTrue(sat.saturated, trial)
            self.assertEqual(sat.value, max(losses), trial)
            if order == int(order) and info.min_radius > 0.0:
                lower = worst_case_expectation_wasserstein(
                    losses,
                    distances,
                    weights,
                    math.nextafter(info.min_radius, 0.0),
                    order=order,
                )
                self.assertEqual(lower.status, "infeasible_certified", trial)


class FailureAndValidationTests(unittest.TestCase):
    """Honest labels and refused inputs."""

    def test_pivot_cap_reports_a_bracket_not_success(self) -> None:
        """With no pivots allowed the result is not 'converged' but bracketed."""
        args = ([0.0, 10.0], [[0.0, 1.0], [1.0, 0.0]], None, 0.25)
        capped = worst_case_expectation_wasserstein(*args, max_pivots=0)
        self.assertEqual(capped.status, "max_iterations")
        self.assertFalse(capped.converged)
        self.assertEqual(capped.value_exact, F(5))
        self.assertGreater(capped.dual_gap or 0.0, 0.0)
        self.assertGreaterEqual(capped.dual_value or 0.0, 7.5)
        self.assertIn("pivot cap", capped.message)

    def test_invalid_inputs(self) -> None:
        """Each invalid input raises ValueError (or TypeError for a type)."""
        good = ([0.0, 1.0], [[0.0, 1.0]], None, 1.0)
        bad_calls = [
            lambda: worst_case_expectation_wasserstein([], [[]], None, 1.0),
            lambda: worst_case_expectation_wasserstein([0.0], [], None, 1.0),
            lambda: worst_case_expectation_wasserstein([0.0, 1.0], [[0.0]], None, 1.0),
            lambda: worst_case_expectation_wasserstein(
                [0.0, 1.0], [[0.0, -1.0]], None, 1.0
            ),
            lambda: worst_case_expectation_wasserstein(
                [0.0, math.nan], [[0.0, 1.0]], None, 1.0
            ),
            lambda: worst_case_expectation_wasserstein(*good[:3], -1.0),
            lambda: worst_case_expectation_wasserstein(*good[:3], math.inf),
            lambda: worst_case_expectation_wasserstein(*good[:3], 1.0, order=0.5),
            lambda: worst_case_expectation_wasserstein(
                *good[:3], 1.0, order=MAX_WASSERSTEIN_ORDER + 1.0
            ),
            lambda: worst_case_expectation_wasserstein(
                good[0], good[1], [1.0, 1.0], 1.0
            ),
            lambda: worst_case_expectation_wasserstein(good[0], good[1], [-1.0], 1.0),
            lambda: worst_case_expectation_wasserstein(good[0], good[1], [0.0], 1.0),
            lambda: worst_case_expectation_wasserstein(*good, max_variables=1),
            lambda: worst_case_expectation_wasserstein(
                [0.0, 1.0], [[0.0, 1.0]], None, 1e10, order=64.0
            ),
            lambda: worst_case_expectation_wasserstein(
                [0.0, 1.0], [[1e6, 2e6]], None, 3e6, order=64.0
            ),
            lambda: wasserstein_dual_bound(*good, multiplier=-1.0),
            lambda: ground_distance_matrix([1.0], [(1.0, 2.0)]),
            lambda: ground_distance_matrix([], [1.0]),
            lambda: ground_distance_matrix([1.0], [2.0], metric="nope"),
            lambda: ground_distance_matrix([1.0], [2.0], metric=lambda a, b: -1.0),
            lambda: worst_case_expectation_wasserstein_points(
                [0.0], None, [0.0, 1.0], [1.0], 1.0
            ),
        ]
        for index, call in enumerate(bad_calls):
            with self.subTest(index=index), self.assertRaises(ValueError):
                call()
        with self.assertRaises(TypeError):
            worst_case_expectation_wasserstein([0.0, True], [[0.0, 1.0]], None, 1.0)  # type: ignore[list-item]

    def test_registration_and_exports(self) -> None:
        """The module is experimental and its result type is exported."""
        self.assertEqual(
            MODULE_STABILITY["engineering.risk.measures.wasserstein_dro"],
            "experimental",
        )
        self.assertTrue(issubclass(WassersteinWorstCase, object))


if __name__ == "__main__":
    unittest.main()
