"""Tests for SVRG and SAGA on finite sums (ADR-0437).

Expected values come from routes that do not use the code under test: exact
``Fraction`` arithmetic (the optimum of a ridge least-squares problem, the
optimum on a box by active-set enumeration, and a replay of both algorithms on
the recorded sample identifiers), closed forms derived in the ADR, and the
fixtures MI-47 and MI-48 of document 10 run through the finite-sum route.
Convergence is asserted on envelopes with a wide margin, never on last digits.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from probstat.foundations import RandomStream
from probstat.optimization import (
    PowerDecayStep,
    VarianceReducedResult,
    saga_minimize,
    sample_ids,
    sgd_minimize,
    svrg_minimize,
    uniform_component_objective,
)

Vector = tuple[float, ...]


def _solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a small linear system exactly by Gauss-Jordan elimination."""
    k = len(rhs)
    rows = [row[:] + [value] for row, value in zip(matrix, rhs, strict=True)]
    for i in range(k):
        pivot = next(r for r in range(i, k) if rows[r][i] != 0)
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for r in range(k):
            if r != i:
                factor = rows[r][i] / rows[i][i]
                rows[r] = [
                    a - factor * c for a, c in zip(rows[r], rows[i], strict=True)
                ]
    return [rows[i][k] / rows[i][i] for i in range(k)]


class RidgeProblem:
    """``f_i(x) = (a_i.x - b_i)^2 / 2 + (lam / 2) |x|^2`` with rational data."""

    def __init__(
        self, n: int = 24, d: int = 3, lam: Fraction = Fraction(1, 2), seed: int = 5
    ) -> None:
        """Draw rational data from the seed and solve exactly."""
        rng = random.Random(seed)
        self.n, self.d, self.lam = n, d, lam
        self.a = [[Fraction(rng.randint(-6, 6), 4) for _ in range(d)] for _ in range(n)]
        self.b = [Fraction(rng.randint(-8, 8), 4) for _ in range(n)]
        self.af = [[float(v) for v in row] for row in self.a]
        self.bf = [float(v) for v in self.b]
        self.lf = float(lam)
        n_ = Fraction(n)
        self.hessian = [
            [
                sum(self.a[i][r] * self.a[i][c] for i in range(n)) / n_
                + (lam if r == c else 0)
                for c in range(d)
            ]
            for r in range(d)
        ]
        self.linear = [
            sum(self.a[i][r] * self.b[i] for i in range(n)) / n_ for r in range(d)
        ]
        self.optimum = _solve(self.hessian, self.linear)
        self.smoothness = max(sum(v * v for v in row) + self.lf for row in self.af)

    def component(self, x: Vector, i: int) -> tuple[float, Vector]:
        """Float loss and gradient of component ``i``."""
        r = sum(p * q for p, q in zip(self.af[i], x, strict=True)) - self.bf[i]
        loss = 0.5 * r * r + 0.5 * self.lf * sum(v * v for v in x)
        return loss, tuple(
            r * p + self.lf * q for p, q in zip(self.af[i], x, strict=True)
        )

    def exact_gradient_i(self, x: list[Fraction], i: int) -> list[Fraction]:
        """Exact gradient of component ``i`` at an exact point."""
        r = sum(p * q for p, q in zip(self.a[i], x, strict=True)) - self.b[i]
        return [r * p + self.lam * q for p, q in zip(self.a[i], x, strict=True)]

    def exact_value(self, x: list[Fraction]) -> Fraction:
        """Exact objective at an exact point."""
        total = Fraction(0)
        for i in range(self.n):
            r = sum(p * q for p, q in zip(self.a[i], x, strict=True)) - self.b[i]
            total += r * r / 2 + self.lam / 2 * sum(q * q for q in x)
        return total / self.n

    def gap(self, x: Vector) -> float:
        """Exact objective gap ``F(x) - F*`` of a float point, as a float."""
        exact = [Fraction(v) for v in x]
        return float(self.exact_value(exact) - self.exact_value(self.optimum))


def replay(
    problem: RidgeProblem,
    method: str,
    ids_by_epoch: list[list[int]],
    step: Fraction,
    x0: list[Fraction],
    picks: list[int] | None = None,
) -> tuple[list[Fraction], list[list[Fraction]] | None]:
    """Run SVRG or SAGA exactly in rational arithmetic on given identifiers."""
    n = problem.n
    x = list(x0)
    if method == "saga":
        table = [problem.exact_gradient_i(x, i) for i in range(n)]
        mean = [sum(table[i][j] for i in range(n)) / n for j in range(problem.d)]
        for ids in ids_by_epoch:
            for i in ids:
                g = problem.exact_gradient_i(x, i)
                x = [
                    xj - step * (gj - tj + mj)
                    for xj, gj, tj, mj in zip(x, g, table[i], mean, strict=True)
                ]
                mean = [
                    mj + (gj - tj) / n
                    for mj, gj, tj in zip(mean, g, table[i], strict=True)
                ]
                table[i] = g
        return x, table
    for e, ids in enumerate(ids_by_epoch):
        anchor = list(x)
        grads = [problem.exact_gradient_i(anchor, i) for i in range(n)]
        mu = [sum(grads[i][j] for i in range(n)) / n for j in range(problem.d)]
        chosen = list(anchor)
        for t, i in enumerate(ids, start=1):
            g = problem.exact_gradient_i(x, i)
            x = [
                xj - step * (gj - hj + mj)
                for xj, gj, hj, mj in zip(x, g, grads[i], mu, strict=True)
            ]
            if picks is not None and t == picks[e]:
                chosen = list(x)
        if picks is not None:
            x = chosen
    return x, None


def full_ids(n: int, seed: int, epochs: int, m: int) -> list[list[int]]:
    """Return identifiers by the documented lineage, recomputed here."""
    out = []
    for e in range(epochs):
        root = RandomStream(seed).child("variance_reduced", "ids", e)
        seq: list[int] = []
        for block in range((m + 255) // 256):
            rng = root.child(block).generator()
            seq.extend(rng.randrange(n) for _ in range(256))
        out.append(seq[:m])
    return out


class SampleIdTests(unittest.TestCase):
    """Deterministic identifiers that do not depend on how work is split."""

    def test_lineage_and_range(self) -> None:
        """Lineage and range."""
        ids = sample_ids(7, 11, 3, 0, 600)
        self.assertEqual(list(ids), full_ids(7, 11, 4, 600)[3])
        self.assertTrue(all(0 <= i < 7 for i in ids))

    def test_slices_equal_the_long_request(self) -> None:
        """Slices equal the long request."""
        whole = sample_ids(50, 3, 2, 0, 1000)
        for start, count in ((0, 1), (255, 3), (256, 256), (700, 300), (999, 1)):
            self.assertEqual(
                sample_ids(50, 3, 2, start, count), whole[start : start + count]
            )
        self.assertEqual(sample_ids(50, RandomStream(3), 2, 10, 20), whole[10:30])

    def test_epochs_and_seeds_differ(self) -> None:
        """Epochs and seeds differ."""
        self.assertNotEqual(
            sample_ids(1000, 1, 0, 0, 40), sample_ids(1000, 1, 1, 0, 40)
        )
        self.assertNotEqual(
            sample_ids(1000, 1, 0, 0, 40), sample_ids(1000, 2, 0, 0, 40)
        )

    def test_roughly_uniform(self) -> None:
        """Roughly uniform."""
        counts = [0] * 5
        for i in sample_ids(5, 0, 0, 0, 5000):
            counts[i] += 1
        self.assertTrue(all(800 < c < 1200 for c in counts), counts)

    def test_empty_and_invalid(self) -> None:
        """Empty and invalid."""
        self.assertEqual(sample_ids(4, 0, 0, 0, 0), ())
        for args in (
            (0, 0, 0, 0, 1),
            (4, 0, -1, 0, 1),
            (4, 0, 0, -1, 1),
            (4, 0, 0, 0, -1),
        ):
            with self.assertRaises(ValueError):
                sample_ids(*args)


class ExactReplayTests(unittest.TestCase):
    """The float algorithms follow the exact rational recursion."""

    def setUp(self) -> None:
        """Build the problem data."""
        self.p = RidgeProblem(n=10, d=3)
        self.step = Fraction(1, 16)
        self.x0 = [Fraction(0)] * 3

    def _close(self, got: Vector, want: list[Fraction], tol: float = 1e-10) -> None:
        """Close."""
        for a, b in zip(got, want, strict=True):
            self.assertAlmostEqual(a, float(b), delta=tol)

    def test_svrg_last_matches_exact_replay(self) -> None:
        """Svrg last matches exact replay."""
        r = svrg_minimize(
            self.p.component,
            10,
            (0.0,) * 3,
            step_size=float(self.step),
            epochs=3,
            steps_per_epoch=17,
            record_ids=True,
            seed=4,
        )
        ids = full_ids(10, 4, 3, 17)
        self.assertEqual(r.sample_ids, tuple(i for e in ids for i in e))
        want, _ = replay(self.p, "svrg", ids, self.step, self.x0)
        self._close(r.x, want)

    def test_svrg_random_snapshot_matches_exact_replay(self) -> None:
        """Svrg random snapshot matches exact replay."""
        r = svrg_minimize(
            self.p.component,
            10,
            (0.0,) * 3,
            step_size=float(self.step),
            epochs=3,
            steps_per_epoch=17,
            snapshot="random",
            record_ids=True,
            seed=4,
        )
        picks = [
            RandomStream(4)
            .child("variance_reduced", "snapshot", e)
            .generator()
            .randrange(17)
            for e in range(3)
        ]
        self.assertTrue(all(0 <= p < 17 for p in picks))
        self.assertTrue(any(p != 0 for p in picks))
        want, _ = replay(
            self.p, "svrg", full_ids(10, 4, 3, 17), self.step, self.x0, picks
        )
        self._close(r.x, want)

    def test_random_snapshot_can_return_the_snapshot_itself(self) -> None:
        """Option II draws t in 0..m-1, so t = 0 returns the epoch's snapshot."""
        m = 17
        seed = next(
            s
            for s in range(1000)
            if RandomStream(s)
            .child("variance_reduced", "snapshot", 0)
            .generator()
            .randrange(m)
            == 0
        )
        start = (0.25, -0.5, 0.125)
        r = svrg_minimize(
            self.p.component,
            10,
            start,
            step_size=float(self.step),
            epochs=1,
            steps_per_epoch=m,
            snapshot="random",
            seed=seed,
        )
        self.assertEqual(r.x, start)
        self.assertEqual(r.iterations, m)
        # t = m would be a different point: the last-iterate rule moves away.
        last = svrg_minimize(
            self.p.component,
            10,
            start,
            step_size=float(self.step),
            epochs=1,
            steps_per_epoch=m,
            seed=seed,
        )
        self.assertNotEqual(last.x, start)
        # every pick over many seeds stays in 0..m-1 and both ends occur
        picks = {
            RandomStream(s)
            .child("variance_reduced", "snapshot", 0)
            .generator()
            .randrange(m)
            for s in range(400)
        }
        self.assertEqual((min(picks), max(picks)), (0, m - 1))

    def test_saga_matches_exact_replay_and_table(self) -> None:
        """Saga matches exact replay and table."""
        r = saga_minimize(
            self.p.component,
            10,
            (0.0,) * 3,
            step_size=float(self.step),
            epochs=3,
            steps_per_epoch=13,
            record_ids=True,
            seed=9,
        )
        want, table = replay(self.p, "saga", full_ids(10, 9, 3, 13), self.step, self.x0)
        self._close(r.x, want)
        assert table is not None and r.gradient_table is not None
        for row, exact_row in zip(r.gradient_table, table, strict=True):
            self._close(row, exact_row)
        mean = [sum(row[j] for row in table) / 10 for j in range(3)]
        assert r.table_mean_drift is not None and r.table_mean is not None
        self.assertLess(r.table_mean_drift, 1e-12)
        self._close(r.table_mean, mean)


class ExactOptimumTests(unittest.TestCase):
    """Convergence to the exact optimum and the geometric envelope."""

    def setUp(self) -> None:
        """Build the problem data."""
        self.p = RidgeProblem(n=24, d=3)

    def test_both_methods_reach_the_exact_optimum(self) -> None:
        """Both methods reach the exact optimum."""
        opt = [float(v) for v in self.p.optimum]
        eta = 0.1 / self.p.smoothness
        for result in (
            svrg_minimize(
                self.p.component, 24, (0.0,) * 3, step_size=eta, epochs=30, seed=1
            ),
            saga_minimize(
                self.p.component, 24, (0.0,) * 3, step_size=2 * eta, epochs=80, seed=1
            ),
        ):
            for a, b in zip(result.x, opt, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-8)
            self.assertFalse(result.converged)
            self.assertEqual(result.status, "max_iterations")

    def test_interpolation_case_recovers_the_generating_point(self) -> None:
        """Interpolation case recovers the generating point."""
        rng = random.Random(2)
        truth = [Fraction(1, 2), Fraction(-3, 4), Fraction(2)]
        a = [[Fraction(rng.randint(-6, 6), 4) for _ in range(3)] for _ in range(20)]
        b = [sum(p * q for p, q in zip(row, truth, strict=True)) for row in a]
        af = [[float(v) for v in row] for row in a]
        bf = [float(v) for v in b]

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            r = sum(p * q for p, q in zip(af[i], x, strict=True)) - bf[i]
            return 0.5 * r * r, tuple(r * p for p in af[i])

        smooth = max(sum(v * v for v in row) for row in af)
        for result in (
            svrg_minimize(comp, 20, (0.0,) * 3, step_size=0.1 / smooth, epochs=60),
            saga_minimize(comp, 20, (0.0,) * 3, step_size=0.2 / smooth, epochs=200),
        ):
            for got, want in zip(result.x, truth, strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-6)

    def test_gap_contracts_geometrically_per_epoch(self) -> None:
        """One-epoch restarts with fresh seeds stay under a 0.3^s envelope.

        Empirical: with step 0.1/L, m = 48, L = 6 and strong convexity 1.21 of the
        average the alpha of Johnson and Zhang's Theorem 1 is above 1, so this
        setting lies outside the theorem; the observed ratios (about 0.13 to
        0.16) leave a wide margin and nothing is claimed from the paper.
        """
        eta = 0.1 / self.p.smoothness
        gap0 = self.p.gap((0.0,) * 3)
        for seed in range(5):
            x: Vector = (0.0,) * 3
            for epoch in range(1, 9):
                x = svrg_minimize(
                    self.p.component,
                    24,
                    x,
                    step_size=eta,
                    epochs=1,
                    seed=seed * 100 + epoch,
                ).x
                self.assertLess(
                    self.p.gap(x), max(gap0 * 0.3**epoch, 1e-12), (seed, epoch)
                )

    def test_monitored_trace_is_an_envelope(self) -> None:
        """Monitored traces stay under 0.3^s (SVRG) and 0.6^s (SAGA) envelopes.

        Empirical, outside the theorems' conditions: the SAGA step 0.2/L exceeds
        1/(2 (mu n + L)) for the component modulus 0.5, and Johnson and Zhang's
        alpha is above 1 here; the margins are wide and no rate is claimed.
        """
        eta = 0.1 / self.p.smoothness
        trace_svrg = svrg_minimize(
            self.p.component,
            24,
            (0.0,) * 3,
            step_size=eta,
            epochs=8,
            monitor=True,
            seed=3,
        ).objective_trace
        saga_eta = 0.2 / self.p.smoothness
        trace_saga = saga_minimize(
            self.p.component,
            24,
            (0.0,) * 3,
            step_size=saga_eta,
            epochs=24,
            monitor=True,
            seed=3,
        ).objective_trace
        fstar = float(self.p.exact_value(self.p.optimum))
        for trace, rho in ((trace_svrg, 0.3), (trace_saga, 0.6)):
            gap0 = trace[0] - fstar
            self.assertGreater(gap0, 1e-2)
            for s, value in enumerate(trace):
                self.assertLessEqual(value - fstar, max(gap0 * rho**s, 1e-11), s)

    def test_equal_budget_comparison_with_sgd(self) -> None:
        """The gap is far below SGD's at equal gradient-evaluation count."""
        eta = 0.1 / self.p.smoothness
        x0 = (0.0,) * 3
        runs = {
            "svrg": svrg_minimize(
                self.p.component, 24, x0, step_size=eta, epochs=12, seed=1
            ),
            "saga": saga_minimize(
                self.p.component, 24, x0, step_size=2 * eta, epochs=40, seed=1
            ),
        }
        objective = uniform_component_objective(self.p.component, 24)
        for name, result in runs.items():
            budget = result.gradient_evaluations
            best = math.inf
            for step in (
                0.05 / self.p.smoothness,
                0.2 / self.p.smoothness,
                PowerDecayStep(2.0, 10.0, 1.0),
            ):
                s = sgd_minimize(
                    objective, x0, iterations=budget, step_size=step, seed=1
                )
                self.assertEqual(s.gradient_evaluations, budget)
                best = min(best, self.p.gap(s.x))
            ours = self.p.gap(result.x)
            self.assertLess(ours * 100.0, best, (name, ours, best))


class FixtureThroughFiniteSumTests(unittest.TestCase):
    """MI-47 and MI-48 of document 10 through the variance-reduced route."""

    def test_mi47_two_point_mean(self) -> None:
        """Mi47 two point mean."""
        xi = (-1.0, 3.0)

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            return 0.5 * (x[0] - xi[i]) ** 2, (x[0] - xi[i],)

        for result in (
            svrg_minimize(comp, 2, (5.0,), step_size=0.25, epochs=40, seed=2),
            saga_minimize(comp, 2, (5.0,), step_size=0.25, epochs=60, seed=2),
        ):
            self.assertAlmostEqual(result.x[0], 1.0, delta=1e-9)

    def test_mi48_box_optimum_at_the_bound(self) -> None:
        """Mi48 box optimum at the bound."""
        xi = (2.0, 4.0)

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            return 0.5 * (x[0] - xi[i]) ** 2, (x[0] - xi[i],)

        for result in (
            svrg_minimize(
                comp, 2, (0.0,), step_size=0.25, epochs=10, bounds=(0.0, 1.0)
            ),
            saga_minimize(
                comp, 2, (0.0,), step_size=0.25, epochs=10, bounds=(0.0, 1.0)
            ),
        ):
            self.assertEqual(result.x, (1.0,))
            self.assertGreater(result.projected_steps, 0)
            self.assertEqual(result.gradient_mapping_trace, ())


def box_optimum(
    p: RidgeProblem, lower: list[Fraction], upper: list[Fraction]
) -> list[Fraction]:
    """Exact box-constrained minimizer by enumeration of active sets."""
    d = p.d
    for state in itertools.product("flu", repeat=d):
        free = [j for j in range(d) if state[j] == "f"]
        x = [lower[j] if s == "l" else upper[j] for j, s in enumerate(state)]
        if free:
            matrix = [[p.hessian[r][c] for c in free] for r in free]
            rhs = [
                p.linear[r]
                - sum(p.hessian[r][c] * x[c] for c in range(d) if c not in free)
                for r in free
            ]
            for j, v in zip(free, _solve(matrix, rhs), strict=True):
                x[j] = v
        if any(x[j] < lower[j] or x[j] > upper[j] for j in range(d)):
            continue
        grad = [
            sum(p.hessian[r][c] * x[c] for c in range(d)) - p.linear[r]
            for r in range(d)
        ]
        if all(
            (s == "f" and g == 0) or (s == "l" and g >= 0) or (s == "u" and g <= 0)
            for s, g in zip(state, grad, strict=True)
        ):
            return x
    raise AssertionError("no KKT point found")


class BoxTests(unittest.TestCase):
    """Projection onto a box against an exact active-set enumeration."""

    def test_box_solution_and_feasibility(self) -> None:
        """Box solution and feasibility."""
        p = RidgeProblem(n=24, d=3)
        lo = [Fraction(-1, 16), Fraction(-1), Fraction(-2)]
        up = [Fraction(1), Fraction(1), Fraction(-9, 20)]
        want = box_optimum(p, lo, up)
        self.assertEqual(want[0], lo[0])
        self.assertEqual(want[2], up[2])
        bounds = ([float(v) for v in lo], [float(v) for v in up])
        eta = 0.1 / p.smoothness
        for result in (
            svrg_minimize(
                p.component,
                24,
                (0.0, 0.0, -1.0),
                step_size=eta,
                epochs=40,
                bounds=bounds,
                monitor=True,
                seed=7,
            ),
            saga_minimize(
                p.component,
                24,
                (0.0, 0.0, -1.0),
                step_size=2 * eta,
                epochs=100,
                bounds=bounds,
                monitor=True,
                seed=7,
            ),
        ):
            for got, exact in zip(result.x, want, strict=True):
                self.assertAlmostEqual(got, float(exact), delta=1e-7)
            for j, v in enumerate(result.x):
                self.assertTrue(float(lo[j]) <= v <= float(up[j]))
            self.assertGreater(result.projected_steps, 0)
            self.assertLess(result.gradient_mapping_trace[-1], 1e-6)
            self.assertGreater(result.gradient_mapping_trace[0], 0.1)

    def test_infeasible_start_is_refused(self) -> None:
        """Infeasible start is refused."""
        p = RidgeProblem(n=4, d=3)
        with self.assertRaises(ValueError):
            svrg_minimize(
                p.component,
                4,
                (5.0, 0.0, 0.0),
                step_size=0.01,
                epochs=1,
                bounds=(-1.0, 1.0),
            )
        with self.assertRaises(ValueError):
            saga_minimize(
                p.component,
                4,
                (5.0, 0.0, 0.0),
                step_size=0.01,
                epochs=1,
                bounds=(-1.0, 1.0),
            )


class CountingTests(unittest.TestCase):
    """Costs and memory are reported and separate from monitoring."""

    def setUp(self) -> None:
        """Build the problem data."""
        self.p = RidgeProblem(n=6, d=3)
        self.calls = 0

    def comp(self, x: Vector, i: int) -> tuple[float, Vector]:
        """Count the call, then evaluate the component."""
        self.calls += 1
        return self.p.component(x, i)

    def test_svrg_counts(self) -> None:
        """Svrg counts."""
        r = svrg_minimize(
            self.comp, 6, (0.0,) * 3, step_size=0.02, epochs=4, steps_per_epoch=5
        )
        self.assertEqual(self.calls, 4 * (6 + 2 * 5))
        self.assertEqual(r.gradient_evaluations, 64)
        self.assertEqual((r.full_gradient_passes, r.full_gradient_evaluations), (4, 24))
        self.assertEqual(
            (r.iterations, r.epochs_completed, r.monitoring_evaluations), (20, 4, 0)
        )
        self.assertEqual(r.table_floats, 9)
        self.assertEqual(r.objective_trace, ())
        self.assertEqual(r.failure_rate, 0.0)

    def test_svrg_random_snapshot_holds_one_more_vector(self) -> None:
        """The chosen iterate adds d floats: 4 d with snapshot random."""
        r = svrg_minimize(
            self.comp,
            6,
            (0.0,) * 3,
            step_size=0.02,
            epochs=1,
            steps_per_epoch=3,
            snapshot="random",
        )
        self.assertEqual(r.table_floats, 12)

    def test_full_pass_means_are_exactly_rounded_and_use_constant_memory(self) -> None:
        """The monitored values equal math.fsum means; peak memory is not O(n d)."""
        import tracemalloc

        n, d = 4000, 20
        rng = random.Random(1)
        data = [
            [rng.uniform(-1, 1) * 10 ** rng.randint(-8, 8) for _ in range(d)]
            for _ in range(n)
        ]

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Return fixed gradients with wildly different magnitudes."""
            return data[i][0], tuple(data[i])

        r = svrg_minimize(
            comp,
            n,
            (0.0,) * d,
            step_size=1e-30,
            epochs=1,
            steps_per_epoch=1,
            monitor=True,
        )
        want = [math.fsum(row[j] for row in data) / n for j in range(d)]
        self.assertEqual(r.gradient_mapping_trace[0], math.hypot(*want))
        self.assertEqual(r.objective_trace[0], math.fsum(row[0] for row in data) / n)
        tracemalloc.start()
        try:
            svrg_minimize(
                comp, n, (0.0,) * d, step_size=1e-30, epochs=1, steps_per_epoch=1
            )
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # holding the n gradients of d floats would need about n d 8 = 640 kB of
        # floats alone (more with the list overhead); the streaming sums need a
        # small multiple of d
        self.assertLess(peak, 150_000, peak)

    def test_svrg_monitor_adds_one_pass_only(self) -> None:
        """Svrg monitor adds one pass only."""
        r = svrg_minimize(
            self.comp,
            6,
            (0.0,) * 3,
            step_size=0.02,
            epochs=4,
            steps_per_epoch=5,
            monitor=True,
        )
        self.assertEqual(self.calls, 64 + 6)
        self.assertEqual((r.gradient_evaluations, r.monitoring_evaluations), (64, 6))
        self.assertEqual(len(r.objective_trace), 5)
        self.assertEqual(len(r.gradient_mapping_trace), 5)

    def test_saga_counts_and_memory(self) -> None:
        """Saga counts and memory."""
        r = saga_minimize(
            self.comp, 6, (0.0,) * 3, step_size=0.02, epochs=4, steps_per_epoch=5
        )
        self.assertEqual(self.calls, 6 + 20)
        self.assertEqual(r.gradient_evaluations, 26)
        self.assertEqual((r.full_gradient_passes, r.full_gradient_evaluations), (1, 6))
        self.assertEqual(r.table_floats, 7 * 3)
        assert r.gradient_table is not None
        self.assertEqual(len(r.gradient_table), 6)

    def test_saga_monitor_costs_a_pass_per_boundary(self) -> None:
        """Saga monitor costs a pass per boundary."""
        r = saga_minimize(
            self.comp,
            6,
            (0.0,) * 3,
            step_size=0.02,
            epochs=4,
            steps_per_epoch=5,
            monitor=True,
        )
        self.assertEqual((r.gradient_evaluations, r.monitoring_evaluations), (26, 30))
        self.assertEqual(self.calls, 56)
        self.assertEqual(len(r.objective_trace), 5)

    def test_digest_matches_the_identifiers_and_the_seed(self) -> None:
        """Digest matches the identifiers and the seed."""
        a = svrg_minimize(
            self.comp, 6, (0.0,) * 3, step_size=0.02, epochs=2, seed=5, record_ids=True
        )
        b = svrg_minimize(
            self.comp, 6, (0.0,) * 3, step_size=0.02, epochs=2, seed=RandomStream(5)
        )
        c = svrg_minimize(self.comp, 6, (0.0,) * 3, step_size=0.02, epochs=2, seed=6)
        self.assertEqual(a.sample_id_digest, b.sample_id_digest)
        self.assertNotEqual(a.sample_id_digest, c.sample_id_digest)
        self.assertEqual(repr(a.x), repr(b.x))
        self.assertIsNone(b.sample_ids)
        self.assertEqual(
            a.sample_ids, tuple(i for e in full_ids(6, 5, 2, 12) for i in e)
        )


class ToleranceTests(unittest.TestCase):
    """A stationarity statement only from an exact full gradient."""

    def setUp(self) -> None:
        """Build the problem data."""
        self.p = RidgeProblem(n=12, d=3)

    def _exact_gradient_norm(self, x: Vector) -> float:
        """Exact gradient norm."""
        exact = [Fraction(v) for v in x]
        grads = [self.p.exact_gradient_i(exact, i) for i in range(self.p.n)]
        mean = [sum(g[j] for g in grads) / self.p.n for j in range(3)]
        return math.sqrt(float(sum(v * v for v in mean)))

    def test_converged_is_certified_by_an_exact_gradient(self) -> None:
        """Converged is certified by an exact gradient."""
        eta = 0.1 / self.p.smoothness
        for result in (
            svrg_minimize(
                self.p.component,
                12,
                (0.0,) * 3,
                step_size=eta,
                epochs=60,
                tolerance=1e-6,
                seed=1,
            ),
            saga_minimize(
                self.p.component,
                12,
                (0.0,) * 3,
                step_size=2 * eta,
                epochs=200,
                tolerance=1e-6,
                seed=1,
            ),
        ):
            self.assertEqual(result.status, "converged")
            self.assertTrue(result.converged)
            self.assertLess(result.epochs_completed, 60)
            self.assertLess(self._exact_gradient_norm(result.x), 1.1e-6)
            self.assertLessEqual(result.gradient_mapping_trace[-1], 1e-6)

    def test_unreachable_tolerance_does_not_converge(self) -> None:
        """Unreachable tolerance does not converge."""
        r = svrg_minimize(
            self.p.component, 12, (0.0,) * 3, step_size=0.01, epochs=2, tolerance=1e-12
        )
        self.assertEqual((r.status, r.converged), ("max_iterations", False))
        self.assertEqual(len(r.gradient_mapping_trace), 3)

    def test_optimal_start_converges_at_boundary_zero(self) -> None:
        """Optimal start converges at boundary zero."""
        start = tuple(float(v) for v in self.p.optimum)
        for run in (svrg_minimize, saga_minimize):
            r = run(
                self.p.component, 12, start, step_size=0.01, epochs=3, tolerance=1e-12
            )
            self.assertEqual(
                (r.status, r.iterations, r.epochs_completed), ("converged", 0, 0)
            )


class NonfiniteTests(unittest.TestCase):
    """A failing component is counted and never dropped."""

    def setUp(self) -> None:
        """Build the problem data."""
        self.p = RidgeProblem(n=8, d=3)

    def test_always_failing_component(self) -> None:
        """Always failing component."""

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            if i == 5:
                return math.nan, (0.0, 0.0, 0.0)
            return self.p.component(x, i)

        for run in (svrg_minimize, saga_minimize):
            with self.assertRaises(ValueError) as caught:
                run(comp, 8, (0.0,) * 3, step_size=0.02, epochs=2)
            self.assertIn("sample 5", str(caught.exception))
            r = run(comp, 8, (0.0,) * 3, step_size=0.02, epochs=2, on_nonfinite="stop")
            self.assertEqual(r.status, "nonfinite")
            self.assertFalse(r.converged)
            self.assertEqual((r.nonfinite_evaluations, r.failed_sample_ids), (1, (5,)))
            self.assertEqual(r.failure_rate, 1 / 6)
            self.assertEqual((r.x, r.iterations), ((0.0, 0.0, 0.0), 0))
            self.assertIn("sample 5", r.stop_reason)

    def test_failure_mid_run_undoes_the_step_that_made_the_point(self) -> None:
        """The reported SAGA state is the last one with a finite evaluation."""
        state = {"calls": 0}

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            state["calls"] += 1
            if state["calls"] == 8 + 6:
                return 0.0, (math.inf, 0.0, 0.0)
            return self.p.component(x, i)

        r = saga_minimize(
            comp,
            8,
            (0.0,) * 3,
            step_size=1 / 16,
            epochs=3,
            on_nonfinite="stop",
            record_ids=True,
            seed=2,
        )
        ids = full_ids(8, 2, 1, 8)[0]
        self.assertEqual(
            (r.status, r.failure_kind, r.nonfinite_evaluations),
            ("nonfinite", "component", 1),
        )
        # the failing evaluation was the sixth step's, made at the iterate of
        # step 5; step 5 is undone, so state and counters are those of step 4
        self.assertEqual(r.iterations, 4)
        self.assertEqual(r.sample_ids, tuple(ids[:4]))
        self.assertEqual(r.failed_sample_ids, (ids[5],))
        self.assertIn("undone", r.stop_reason)
        want, table = replay(
            self.p, "saga", [ids[:4]], Fraction(1, 16), [Fraction(0)] * 3
        )
        for a, b in zip(r.x, want, strict=True):
            self.assertAlmostEqual(a, float(b), delta=1e-10)
        assert table is not None and r.gradient_table is not None
        assert r.table_mean is not None
        for row, exact_row in zip(r.gradient_table, table, strict=True):
            for a, b in zip(row, exact_row, strict=True):
                self.assertAlmostEqual(a, float(b), delta=1e-10)
        for j in range(3):
            self.assertAlmostEqual(
                r.table_mean[j], float(sum(row[j] for row in table) / 8), delta=1e-12
            )
        self.assertEqual(r.failure_rate, 1 / 14)
        self.assertEqual(r.epochs_completed, 0)

    def test_svrg_failure_mid_epoch(self) -> None:
        """An SVRG failure at an iterate undoes its step; at the anchor it does not."""
        ids = full_ids(8, 3, 1, 16)[0]
        for fail_call, kept, undone in ((13, 1, True), (14, 2, False)):
            state = {"calls": 0}

            def comp(
                x: Vector, i: int, state: dict[str, int] = state, fail: int = fail_call
            ) -> tuple[float, Vector]:
                """Count the call, then evaluate the component."""
                state["calls"] += 1
                if state["calls"] == fail:
                    return math.nan, (0.0, 0.0, 0.0)
                return self.p.component(x, i)

            r = svrg_minimize(
                comp,
                8,
                (0.0,) * 3,
                step_size=1 / 16,
                epochs=2,
                on_nonfinite="stop",
                record_ids=True,
                seed=3,
            )
            # calls 1-8 are the snapshot pass; step t uses calls 7 + 2t, 8 + 2t
            self.assertEqual(r.status, "nonfinite")
            self.assertEqual(r.iterations, kept, fail_call)
            self.assertEqual(r.sample_ids, tuple(ids[:kept]))
            self.assertEqual(r.failed_sample_ids, (ids[2],))
            self.assertEqual(("undone" in r.stop_reason), undone)
            want, _ = replay(
                self.p, "svrg", [ids[:kept]], Fraction(1, 16), [Fraction(0)] * 3
            )
            for a, b in zip(r.x, want, strict=True):
                self.assertAlmostEqual(a, float(b), delta=1e-10)
            self.assertEqual((r.epochs_completed, r.full_gradient_passes), (0, 1))

    def test_divergence_returns_a_finite_iterate_and_does_not_blame_data(self) -> None:
        """A diverging step size ends with a finite, evaluable iterate."""
        xi = (-1.0, 3.0, 0.5)

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Return the loss and gradient of one quadratic."""
            r = x[0] - xi[i]
            return 0.5 * r * r, (r,)

        for run in (svrg_minimize, saga_minimize):
            r = run(
                comp, 3, (0.0,), step_size=3.5, epochs=2000, on_nonfinite="stop", seed=1
            )
            self.assertEqual((r.status, r.failure_kind), ("nonfinite", "component"))
            self.assertTrue(all(math.isfinite(v) for v in r.x))
            self.assertTrue(math.isfinite(comp(r.x, 0)[0]), r.x)
            self.assertIn("diverged iterate", r.stop_reason)
            with self.assertRaises(ValueError):
                run(comp, 3, (0.0,), step_size=3.5, epochs=2000, seed=1)

    def test_a_step_that_overflows_is_refused(self) -> None:
        """A non-finite trial iterate is never reported; no sample is blamed."""

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Return a huge but finite gradient."""
            return 0.0, (1e307,)

        for run in (svrg_minimize, saga_minimize):
            r = run(comp, 2, (0.0,), step_size=1e3, epochs=1, on_nonfinite="stop")
            self.assertEqual((r.status, r.failure_kind), ("nonfinite", "iterate"))
            self.assertEqual((r.x, r.iterations), ((0.0,), 0))
            self.assertEqual((r.nonfinite_evaluations, r.failed_sample_ids), (0, ()))
            with self.assertRaises(ValueError):
                run(comp, 2, (0.0,), step_size=1e3, epochs=1)

    def test_failure_in_a_monitoring_pass_is_counted(self) -> None:
        """A monitoring failure is counted as monitoring and keeps the iterate."""
        state = {"calls": 0}

        def comp(x: Vector, i: int) -> tuple[float, Vector]:
            """Count the call, then evaluate the component."""
            state["calls"] += 1
            if state["calls"] == 8 + 5:
                return math.inf, (0.0, 0.0, 0.0)
            return self.p.component(x, i)

        r = saga_minimize(
            comp,
            8,
            (0.0,) * 3,
            step_size=0.02,
            epochs=2,
            monitor=True,
            on_nonfinite="stop",
        )
        self.assertEqual((r.status, r.nonfinite_evaluations), ("nonfinite", 1))
        self.assertEqual(r.monitoring_evaluations, 5)
        self.assertEqual((r.gradient_evaluations, r.iterations), (8, 0))
        self.assertEqual(r.x, (0.0, 0.0, 0.0))

    def test_wrong_gradient_length_is_an_error_not_a_failure(self) -> None:
        """Wrong gradient length is an error not a failure."""
        with self.assertRaises(ValueError):
            svrg_minimize(
                lambda x, i: (0.0, (1.0,)),
                3,
                (0.0, 0.0),
                step_size=0.1,
                epochs=1,
                on_nonfinite="stop",
            )


class ValidationTests(unittest.TestCase):
    """Invalid settings are refused."""

    def test_invalid_arguments(self) -> None:
        """Invalid arguments."""
        p = RidgeProblem(n=4, d=3)
        base = dict(step_size=0.1, epochs=1)
        for run in (svrg_minimize, saga_minimize):
            for override in (
                {"step_size": 0.0},
                {"step_size": math.nan},
                {"epochs": 0},
                {"steps_per_epoch": 0},
                {"tolerance": -1.0},
                {"on_nonfinite": "skip"},
                {"epochs": True},
            ):
                kwargs = {**base, **override}
                with self.assertRaises(ValueError, msg=str(override)):
                    run(p.component, 4, (0.0,) * 3, **kwargs)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run(p.component, 0, (0.0,) * 3, **base)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run(p.component, 4, (math.nan, 0.0, 0.0), **base)  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                run(p.component, 4, (), **base)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            svrg_minimize(
                p.component, 4, (0.0,) * 3, step_size=0.1, epochs=1, snapshot="x"
            )

    def test_step_size_has_no_default(self) -> None:
        """Step size has no default."""
        p = RidgeProblem(n=4, d=3)
        with self.assertRaises(TypeError):
            svrg_minimize(p.component, 4, (0.0,) * 3, epochs=1)  # type: ignore[call-arg]

    def test_uniform_component_objective(self) -> None:
        """Uniform component objective."""
        p = RidgeProblem(n=5, d=3)
        draw = uniform_component_objective(p.component, 5)
        stream = RandomStream(8)
        index = stream.child("component").generator().randrange(5)
        loss, grad = draw((0.5, 0.0, -0.5), stream)
        want_loss, want_grad = p.component((0.5, 0.0, -0.5), index)
        self.assertEqual((loss, tuple(grad)), (want_loss, want_grad))
        with self.assertRaises(ValueError):
            uniform_component_objective(p.component, 0)

    def test_result_type(self) -> None:
        """Result type."""
        p = RidgeProblem(n=4, d=3)
        r = svrg_minimize(p.component, 4, (0.0,) * 3, step_size=0.02, epochs=1)
        self.assertIsInstance(r, VarianceReducedResult)
        self.assertEqual(r.method, "svrg")
        self.assertIsNone(r.gradient_table)
        self.assertIsNone(r.table_mean_drift)


if __name__ == "__main__":
    unittest.main()
