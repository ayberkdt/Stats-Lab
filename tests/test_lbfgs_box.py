"""Tests of limited-memory BFGS and the projected box method (MI-12 to MI-17).

Expected values come from routes that do not use the modules under test:
exact ``fractions.Fraction`` linear algebra, closed forms of quadratics, an
explicit dense BFGS update written here, and enumeration of the active sets
of small convex box problems.
"""

from __future__ import annotations

import math
import os
import random
import tracemalloc
import unittest
from fractions import Fraction
from unittest import mock

import uncertis.numerics.optimize.unconstrained.lbfgs as lbfgs_module
from uncertis.numerics.optimize import (
    BoxResult,
    OptimizationResult,
    box_kkt_report,
    minimize_bfgs,
    minimize_box_projected,
    minimize_lbfgs,
    projected_gradient_residual,
    two_loop_direction,
)
from uncertis.numerics.optimize.unconstrained.box_projected import (
    _free_mask,
    _restricted_records,
)
from uncertis.numerics.optimize.unconstrained.lbfgs import _safeguarded_pair

SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


def _quadratic(diagonal, linear):
    """Return value and gradient of ``0.5 x'Dx - b'x`` (test-side closed form)."""

    def value(x):
        return math.fsum(
            0.5 * d * v * v - b * v for d, v, b in zip(diagonal, x, linear, strict=True)
        )

    def grad(x):
        return [d * v - b for d, v, b in zip(diagonal, x, linear, strict=True)]

    return value, grad


def _rosenbrock(x):
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def _rosenbrock_gradient(x):
    return [
        -400.0 * x[0] * (x[1] - x[0] ** 2) - 2.0 * (1.0 - x[0]),
        200.0 * (x[1] - x[0] ** 2),
    ]


def _extended_rosenbrock(x):
    return sum(
        100.0 * (x[i + 1] - x[i] ** 2) ** 2 + (1.0 - x[i]) ** 2
        for i in range(0, len(x), 2)
    )


def _extended_rosenbrock_gradient(x):
    out = [0.0] * len(x)
    for i in range(0, len(x), 2):
        out[i] = -400.0 * x[i] * (x[i + 1] - x[i] ** 2) - 2.0 * (1.0 - x[i])
        out[i + 1] = 200.0 * (x[i + 1] - x[i] ** 2)
    return out


def _explicit_bfgs_inverse(pairs, gamma):
    """Dense inverse BFGS matrix from ``gamma I`` and exact pairs (Fractions)."""
    n = len(pairs[0][0])
    identity = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    h = [[gamma * identity[i][j] for j in range(n)] for i in range(n)]
    for s, y in pairs:
        rho = 1 / sum(a * b for a, b in zip(s, y, strict=True))
        left = [
            [identity[i][j] - rho * s[i] * y[j] for j in range(n)] for i in range(n)
        ]
        right = [
            [identity[i][j] - rho * y[i] * s[j] for j in range(n)] for i in range(n)
        ]
        product = [
            [sum(left[i][k] * h[k][j] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        h = [
            [
                sum(product[i][k] * right[k][j] for k in range(n)) + rho * s[i] * s[j]
                for j in range(n)
            ]
            for i in range(n)
        ]
    return h


class TwoLoopTests(unittest.TestCase):
    """The two-loop recursion against an explicit dense BFGS matrix."""

    def test_matches_dense_inverse_update_in_fractions(self):
        """The recursion equals the dense inverse update built here (MI-12 support)."""
        rng = random.Random(7)
        for n, count in ((3, 1), (4, 2), (5, 3), (6, 5)):
            pairs = []
            while len(pairs) < count:
                s = [Fraction(rng.randint(-5, 5)) for _ in range(n)]
                y = [Fraction(rng.randint(-5, 5)) for _ in range(n)]
                if sum(a * b for a, b in zip(s, y, strict=True)) > 0:
                    pairs.append((s, y))
            gamma = Fraction(3, 7)
            vector = [Fraction(rng.randint(-9, 9)) for _ in range(n)]
            dense = _explicit_bfgs_inverse(pairs, gamma)
            expected = [
                sum(dense[i][j] * vector[j] for j in range(n)) for i in range(n)
            ]
            got = two_loop_direction(
                [float(v) for v in vector],
                [([float(a) for a in s], [float(b) for b in y]) for s, y in pairs],
                scale=float(gamma),
            )
            for e, g in zip(expected, got, strict=True):
                self.assertAlmostEqual(float(e), g, delta=1e-10 * (1 + abs(float(e))))

    def test_default_scale_is_sy_over_yy_of_newest_pair(self):
        """The default ``gamma`` is ``s'y / y'y`` of the newest pair (Fractions)."""
        pairs = [([1.0, 0.0], [2.0, 1.0]), ([0.0, 3.0], [1.0, 4.0])]
        gamma = Fraction(12, 17)  # (0*1 + 3*4) / (1 + 16)
        dense = _explicit_bfgs_inverse(
            [([Fraction(a) for a in s], [Fraction(b) for b in y]) for s, y in pairs],
            gamma,
        )
        v = [2.0, -3.0]
        expected = [
            sum(dense[i][j] * Fraction(v[j]) for j in range(2)) for i in range(2)
        ]
        got = two_loop_direction(v, pairs)
        for e, g in zip(expected, got, strict=True):
            self.assertAlmostEqual(float(e), g, places=12)

    def test_no_pairs_is_identity_scaled(self):
        """Without pairs the result is the vector (``gamma = 1``) or ``gamma v``."""
        self.assertEqual(two_loop_direction([1.0, -2.0], []), (1.0, -2.0))
        self.assertEqual(two_loop_direction([1.0, -2.0], [], scale=2.0), (2.0, -4.0))

    def test_refuses_nonpositive_curvature_and_bad_input(self):
        """A pair with ``s'y <= 0``, a bad scale or mismatched lengths is refused."""
        with self.assertRaises(ValueError):
            two_loop_direction([1.0, 0.0], [([1.0, 0.0], [-1.0, 0.0])])
        with self.assertRaises(ValueError):
            two_loop_direction([1.0, 0.0], [], scale=0.0)
        with self.assertRaises(ValueError):
            two_loop_direction([1.0, 0.0], [([1.0], [1.0])])


class CurvatureSafeguardTests(unittest.TestCase):
    """Skip and damp policies of the curvature safeguard."""

    def test_skip_refuses_nonpositive_curvature(self):
        """``skip`` drops negative and nearly orthogonal pairs, keeps good ones."""
        self.assertIsNone(_safeguarded_pair((1.0, 0.0), (-1.0, 0.0), 1.0, "skip"))
        self.assertIsNone(_safeguarded_pair((1.0, 0.0), (1e-14, 1.0), 1.0, "skip"))
        kept = _safeguarded_pair((1.0, 0.0), (2.0, 1.0), 1.0, "skip")
        self.assertEqual(kept, ((2.0, 1.0), 2.0, "plain"))

    def test_damp_restores_curvature_to_a_fifth_of_sbs(self):
        """Damped curvature equals ``0.2 s'Bs`` (Fractions), with ``B = I/gamma``."""
        s = (Fraction(2), Fraction(1))
        y = (Fraction(-1), Fraction(1, 2))
        gamma = Fraction(1, 2)
        sbs = sum(a * a for a in s) / gamma  # 10
        sy = sum(a * b for a, b in zip(s, y, strict=True))  # -3/2 < 0.2 * 10
        theta = Fraction(4, 5) * sbs / (sbs - sy)
        expected_y = tuple(
            theta * b + (1 - theta) * a / gamma for a, b in zip(s, y, strict=True)
        )
        expected_curvature = sum(a * b for a, b in zip(s, expected_y, strict=True))
        self.assertEqual(expected_curvature, Fraction(1, 5) * sbs)
        got = _safeguarded_pair((2.0, 1.0), (-1.0, 0.5), float(gamma), "damp")
        assert got is not None
        repaired, curvature, kind = got
        self.assertEqual(kind, "damped")
        self.assertAlmostEqual(curvature, float(expected_curvature), places=12)
        for a, b in zip(repaired, expected_y, strict=True):
            self.assertAlmostEqual(a, float(b), places=12)

    def test_damp_keeps_a_good_pair_and_the_policy_is_validated(self):
        """A pair with enough curvature is unchanged; unknown policy is refused."""
        got = _safeguarded_pair((1.0, 0.0), (3.0, 1.0), 1.0, "damp")
        self.assertEqual(got, ((3.0, 1.0), 3.0, "plain"))
        small = _safeguarded_pair((1.0, 0.0), (0.1, 5.0), 1.0, "damp")
        self.assertEqual(small, ((0.1, 5.0), 0.1, "plain"))
        with self.assertRaises(ValueError):
            minimize_lbfgs(
                lambda x: x[0] ** 2, lambda x: [2 * x[0]], [1.0], curvature="x"
            )


def _armijo_only_search(function, gradient, x, value, g, direction, slope, initial):
    """Backtracking on the Armijo condition only (test-side stand-in).

    Unlike the strong-Wolfe search it can return a pair with ``s'y <= 0`` on a
    nonconvex function, which is what the safeguard exists for.
    """
    alpha = initial
    for _ in range(60):
        point = tuple(xi + alpha * di for xi, di in zip(x, direction, strict=True))
        trial = function(point)
        if trial <= value + 1e-4 * alpha * slope:
            return alpha, point, trial, tuple(gradient(point))
        alpha *= 0.5
    return None


class SafeguardEndToEndTests(unittest.TestCase):
    """The safeguard inside the iteration, with a search that can break curvature."""

    def _run(self, policy):
        with mock.patch.object(lbfgs_module, "_strong_wolfe", _armijo_only_search):
            return minimize_lbfgs(
                _rosenbrock,
                _rosenbrock_gradient,
                (-1.2, 1.0),
                curvature=policy,
                memory=5,
                max_iterations=3000,
            )

    def test_skip_counts_and_still_converges(self):
        """``skip`` drops a nonpositive-curvature pair, counts it, and converges."""
        result = self._run("skip")
        self.assertGreaterEqual(result.skipped_updates, 1)
        self.assertEqual(result.damped_updates, 0)
        self.assertTrue(result.converged)
        for v in result.x:
            self.assertAlmostEqual(v, 1.0, places=6)

    def test_damp_counts_and_still_converges(self):
        """``damp`` repairs a nonpositive-curvature pair, counts it, and converges."""
        result = self._run("damp")
        self.assertGreaterEqual(result.damped_updates, 1)
        self.assertEqual(result.skipped_updates, 0)
        self.assertTrue(result.converged)
        for v in result.x:
            self.assertAlmostEqual(v, 1.0, places=6)

    def test_inconsistent_gradient_is_never_success(self):
        """A gradient that is not the derivative of f ends in stagnation."""

        def wrong(x):
            return [
                v + 5.0 * math.sin(13.0 * x[0] + 7.0 * x[1] + i)
                for i, v in enumerate(_rosenbrock_gradient(x))
            ]

        result = minimize_lbfgs(
            _rosenbrock, wrong, (-1.2, 1.0), memory=4, max_iterations=60
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "stagnation")
        self.assertIn(result.stop_reason, ("line_search", "resolution"))


class QuadraticFixtureTests(unittest.TestCase):
    """MI-12: the diagonal quadratic with a linear term."""

    def test_mi12_solution_objective_and_scaled_residual(self):
        """MI-12: ``x* = (1, 0.2, 0.03)``, ``f* = -0.745`` (derived: -b'D^-1 b / 2)."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        result = minimize_lbfgs(value, grad, (0.0, 0.0, 0.0), memory=5)
        self.assertIsInstance(result, OptimizationResult)
        self.assertTrue(result.converged)
        self.assertEqual((result.status, result.stop_reason), ("converged", "gradient"))
        for got, want in zip(result.x, (1.0, 0.2, 0.03), strict=True):
            self.assertAlmostEqual(got, want, places=8)
        exact = -Fraction(1, 2) * (Fraction(1) + Fraction(4, 10) + Fraction(9, 100))
        self.assertEqual(exact, Fraction(-745, 1000))
        self.assertAlmostEqual(result.value, float(exact), places=12)
        scaled = result.gradient_norm / math.sqrt(1.0 + 4.0 + 9.0)
        self.assertLess(scaled, 1e-8)

    def test_result_is_the_evaluated_point_not_a_stale_one(self):
        """``value`` and ``gradient`` are those of ``x`` exactly (never stale)."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        for budget in (None, 4, 9):
            result = minimize_lbfgs(
                value, grad, (3.0, -2.0, 1.0), max_function_evaluations=budget
            )
            self.assertEqual(result.value, value(result.x))
            self.assertEqual(tuple(result.gradient), tuple(grad(result.x)))
            self.assertAlmostEqual(
                result.gradient_norm,
                math.sqrt(sum(g * g for g in result.gradient)),
                delta=1e-14 * (1.0 + result.gradient_norm),
            )

    def test_counts_match_an_independent_counter(self):
        """Evaluation counts equal the calls made (counted in the test)."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        calls = {"f": 0, "g": 0}

        def f(x):
            calls["f"] += 1
            return value(x)

        def g(x):
            calls["g"] += 1
            return grad(x)

        result = minimize_lbfgs(f, g, (0.0, 0.0, 0.0), memory=3)
        self.assertEqual(result.function_evaluations, calls["f"])
        self.assertEqual(result.gradient_evaluations, calls["g"])
        self.assertEqual(result.evaluations, calls["f"] + calls["g"])

    def test_memory_cap_and_small_memory(self):
        """At most ``memory`` pairs are stored; memory 1 still converges."""
        value, grad = _quadratic((1.0, 10.0, 100.0, 1000.0), (1.0, 1.0, 1.0, 1.0))
        for memory in (1, 2, 3):
            result = minimize_lbfgs(
                value,
                grad,
                (0.0,) * 4,
                memory=memory,
                max_iterations=2000,
                gradient_tolerance=1e-6,
            )
            self.assertTrue(result.converged, memory)
            self.assertLessEqual(result.history_size, memory)
            for got, d in zip(result.x, (1.0, 10.0, 100.0, 1000.0), strict=True):
                self.assertAlmostEqual(got, 1.0 / d, delta=2e-6)

    def test_budget_and_iteration_limits_are_not_success(self):
        """A budget or an iteration limit never sets ``converged``."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        budget = minimize_lbfgs(
            value, grad, (5.0, 5.0, 5.0), max_function_evaluations=2
        )
        self.assertFalse(budget.converged)
        self.assertEqual(
            (budget.status, budget.stop_reason), ("budget_exhausted", "budget")
        )
        self.assertLessEqual(budget.function_evaluations, 2)
        limited = minimize_lbfgs(value, grad, (5.0, 5.0, 5.0), max_iterations=1)
        self.assertFalse(limited.converged)
        self.assertEqual(limited.status, "max_iterations")
        self.assertEqual(limited.iterations, 1)

    def test_exact_start_returns_with_zero_iterations(self):
        """A start at the minimizer returns immediately with one evaluation each."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        result = minimize_lbfgs(value, grad, (1.0, 0.2, 0.03), gradient_tolerance=1e-12)
        self.assertEqual(result.iterations, 0)
        self.assertEqual(
            (result.function_evaluations, result.gradient_evaluations), (1, 1)
        )
        self.assertTrue(result.converged)

    def test_refusals(self):
        """Bad input and non-finite starts are refused."""
        f, g = (lambda x: x[0] ** 2), (lambda x: [2.0 * x[0]])
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, g, [])
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, g, [1.0], memory=0)
        with self.assertRaises(TypeError):
            minimize_lbfgs(f, g, [1.0], memory=2.5)
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, g, [1.0], gradient_tolerance=-1.0)
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, g, [1.0], max_function_evaluations=0)
        with self.assertRaises(ValueError):
            minimize_lbfgs(lambda x: math.inf, g, [1.0])
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, lambda x: [math.nan], [1.0])
        with self.assertRaises(ValueError):
            minimize_lbfgs(f, lambda x: [1.0, 2.0], [1.0])


class BenchmarkFunctionTests(unittest.TestCase):
    """MI-16: Rosenbrock, extended Rosenbrock, ill-scaled quadratic."""

    def test_mi16_rosenbrock_and_comparison_with_bfgs(self):
        """MI-16: optimum (1, 1), f = 0; counts reported against ``minimize_bfgs``."""
        lbfgs = minimize_lbfgs(_rosenbrock, _rosenbrock_gradient, (-1.2, 1.0))
        bfgs = minimize_bfgs(
            _rosenbrock,
            (-1.2, 1.0),
            gradient=_rosenbrock_gradient,
            gradient_tolerance=1e-8,
        )
        self.assertTrue(lbfgs.converged)
        self.assertTrue(bfgs.converged)
        for r in (lbfgs, bfgs):
            for v in r.x:
                self.assertAlmostEqual(v, 1.0, places=6)
        # The two runs use the same stopping tolerance; counts are recorded in
        # the ADR, not asserted against each other.
        self.assertGreater(lbfgs.evaluations, 0)
        self.assertGreater(bfgs.evaluations, 0)

    def test_mi16_extended_rosenbrock(self):
        """MI-16: the extended Rosenbrock function of 20 variables, optimum all ones."""
        n = 20
        start = tuple(-1.2 if i % 2 == 0 else 1.0 for i in range(n))
        result = minimize_lbfgs(
            _extended_rosenbrock,
            _extended_rosenbrock_gradient,
            start,
            memory=10,
            max_iterations=1000,
        )
        self.assertTrue(result.converged)
        for v in result.x:
            self.assertAlmostEqual(v, 1.0, places=5)
        self.assertLess(result.value, 1e-12)

    def test_mi16_ill_scaled_quadratic(self):
        """MI-16: scales ``1, 1e2, 1e4``; minimizer at ones (closed form)."""
        scales = (1.0, 1e2, 1e4)

        def f(x):
            return sum(s * (v - 1.0) ** 2 for s, v in zip(scales, x, strict=True))

        def g(x):
            return [2.0 * s * (v - 1.0) for s, v in zip(scales, x, strict=True)]

        result = minimize_lbfgs(f, g, (0.0, 0.0, 0.0), memory=5)
        self.assertTrue(result.converged)
        for v in result.x:
            self.assertAlmostEqual(v, 1.0, places=8)

    def test_damped_policy_also_converges_on_rosenbrock(self):
        """The ``damp`` policy reaches the same minimizer."""
        result = minimize_lbfgs(
            _rosenbrock, _rosenbrock_gradient, (-1.2, 1.0), curvature="damp"
        )
        self.assertTrue(result.converged)
        for v in result.x:
            self.assertAlmostEqual(v, 1.0, places=6)


class LargeScaleTests(unittest.TestCase):
    """MI-17: operator-only diagonal quadratic, no dense matrix, O(n m) memory."""

    def _run(self, n, memory):
        diagonal = [1.0 + 33.0 * (i % 4) for i in range(n)]
        linear = [1.0 + 0.5 * (i % 7) for i in range(n)]
        value, grad = _quadratic(diagonal, linear)
        tracemalloc.start()
        try:
            result = minimize_lbfgs(
                value, grad, (0.0,) * n, memory=memory, gradient_tolerance=1e-4
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(result.converged)
        worst = max(
            abs(x - b / d) for x, b, d in zip(result.x, linear, diagonal, strict=True)
        )
        # |x - x*|_i = |g_i| / d_i <= 1e-4 for d_i >= 1.
        self.assertLess(worst, 1e-4)
        self.assertLessEqual(result.history_size, memory)
        # A dense n x n matrix of Python floats would need at least 8 n^2 bytes
        # (1.28e8 for n = 4000); the history is 2 m n pointers plus the vectors in
        # flight. Peak traced memory stays far below the dense size.
        self.assertLess(peak, 400 * n * (memory + 4))
        self.assertLess(peak, 8 * n * n / 20)
        return result

    def test_mi17_four_thousand_unknowns_fast_tier(self):
        """MI-17 at ``n = 4000``: converges, history capped, no dense storage."""
        result = self._run(4_000, 5)
        self.assertLess(result.iterations, 60)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_mi17_hundred_thousand_unknowns_slow_tier(self):
        """MI-17 at ``n = 1e5``: a dense Hessian would need 8e10 bytes."""
        self._run(100_000, 5)


class ProjectedResidualTests(unittest.TestCase):
    """MI-13: projected gradient and KKT signs on the box."""

    def test_mi13_solution_signs_and_zero_residual(self):
        """MI-13: ``x* = (1, 0)``, ``g = (-1, 1)``, multipliers (1 upper, 1 lower)."""
        f = lambda x: 0.5 * ((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2)  # noqa: E731
        g = lambda x: [x[0] - 2.0, x[1] + 1.0]  # noqa: E731
        result = minimize_box_projected(f, g, (0.5, 0.5), 0.0, 1.0)
        self.assertIsInstance(result, BoxResult)
        self.assertTrue(result.converged)
        self.assertEqual(result.x, (1.0, 0.0))
        self.assertEqual(tuple(result.gradient), (-1.0, 1.0))
        report = result.kkt
        self.assertTrue(report.satisfied)
        self.assertEqual(report.upper_multipliers, (1.0, 0.0))
        self.assertEqual(report.lower_multipliers, (0.0, 1.0))
        self.assertEqual(
            (report.at_upper, report.at_lower, report.free), ((0,), (1,), ())
        )
        for t in (1e-3, 0.5, 1.0, 7.0):
            residual = projected_gradient_residual(
                result.x, result.gradient, 0.0, 1.0, step=t
            )
            self.assertEqual(residual, (0.0, 0.0))

    def test_wrong_sign_at_a_bound_is_not_kkt(self):
        """At ``(0, 1)`` the gradient points out of the box: signs fail."""
        g = (-2.0, 2.0)  # grad of 0.5||x - (2, -1)||^2 at (0, 1)
        report = box_kkt_report((0.0, 1.0), g, 0.0, 1.0)
        self.assertFalse(report.satisfied)
        self.assertEqual(report.sign_violation, 2.0)
        residual = projected_gradient_residual((0.0, 1.0), g, 0.0, 1.0)
        self.assertEqual(residual, (-1.0, 1.0))

    def test_residual_closed_form_and_fixed_coordinate(self):
        """``G_t`` equals ``(x - clip(x - t g)) / t``; a fixed coordinate gives 0."""
        x, g = (0.25, 0.5, 1.0, 3.0), (1.0, -0.5, -2.0, 4.0)
        lower, upper = (0.0, 0.0, 0.0, 3.0), (1.0, 1.0, 1.0, 3.0)
        t = 0.5
        got = projected_gradient_residual(x, g, lower, upper, step=t)
        want = tuple(
            (xi - min(max(xi - t * gi, a), b)) / t
            for xi, gi, a, b in zip(x, g, lower, upper, strict=True)
        )
        self.assertEqual(got, want)
        self.assertEqual(got[3], 0.0)
        report = box_kkt_report(x, g, lower, upper, tolerance=10.0)
        self.assertEqual(report.lower_multipliers[3], 4.0)
        self.assertEqual(report.upper_multipliers[3], 0.0)

    def test_free_coordinate_needs_zero_gradient(self):
        """A free coordinate with a nonzero gradient is a stationarity violation."""
        report = box_kkt_report((0.5,), (0.25,), 0.0, 1.0, tolerance=1e-3)
        self.assertEqual(report.free, (0,))
        self.assertEqual(report.stationarity_violation, 0.25)
        self.assertFalse(report.satisfied)
        self.assertTrue(box_kkt_report((0.5,), (0.0,), 0.0, 1.0).satisfied)

    def test_infeasible_point_is_reported(self):
        """A point outside the box has a bound violation."""
        report = box_kkt_report((1.5,), (0.0,), 0.0, 1.0)
        self.assertEqual(report.bound_violation, 0.5)
        self.assertFalse(report.satisfied)

    def test_residual_refusals(self):
        """Non-positive step, length mismatch and inverted bounds are refused."""
        with self.assertRaises(ValueError):
            projected_gradient_residual((0.0,), (1.0,), 0.0, 1.0, step=0.0)
        with self.assertRaises(ValueError):
            projected_gradient_residual((0.0,), (1.0, 2.0), 0.0, 1.0)
        with self.assertRaises(ValueError):
            projected_gradient_residual((0.0,), (1.0,), 1.0, 0.0)
        with self.assertRaises(TypeError):
            projected_gradient_residual((0.0,), (1.0,), True, 1.0)


def _enumerate_box_qp(h, q, lower, upper):
    """Solve ``min 0.5 x'Hx + q'x`` on a box by enumerating active sets.

    Exact Fractions. Every coordinate is at its lower bound, upper bound or
    free; a pattern is accepted when the free subsystem solution lies in the
    box and the multipliers have the right signs. ``H`` is positive definite
    so the accepted pattern is unique.
    """
    n = len(q)
    import itertools

    for pattern in itertools.product((0, 1, 2), repeat=n):
        free = [i for i in range(n) if pattern[i] == 2]
        x = [None] * n
        for i in range(n):
            if pattern[i] == 0:
                x[i] = lower[i]
            elif pattern[i] == 1:
                x[i] = upper[i]
        if free:
            m = len(free)
            a = [[h[i][j] for j in free] for i in free]
            rhs = [
                -q[i] - sum(h[i][j] * x[j] for j in range(n) if pattern[j] != 2)
                for i in free
            ]
            # Gauss-Jordan in Fractions.
            aug = [row[:] + [r] for row, r in zip(a, rhs, strict=True)]
            for col in range(m):
                piv = next(r for r in range(col, m) if aug[r][col] != 0)
                aug[col], aug[piv] = aug[piv], aug[col]
                p = aug[col][col]
                aug[col] = [v / p for v in aug[col]]
                for r in range(m):
                    if r != col and aug[r][col] != 0:
                        f = aug[r][col]
                        aug[r] = [
                            u - f * v for u, v in zip(aug[r], aug[col], strict=True)
                        ]
            for k, i in enumerate(free):
                x[i] = aug[k][m]
        if any(x[i] < lower[i] or x[i] > upper[i] for i in range(n)):
            continue
        g = [q[i] + sum(h[i][j] * x[j] for j in range(n)) for i in range(n)]
        ok = True
        for i in range(n):
            if pattern[i] == 0 and g[i] < 0:
                ok = False
            if pattern[i] == 1 and g[i] > 0:
                ok = False
        if ok:
            return x
    raise AssertionError("no active set satisfied the KKT conditions")


class BoxSolverTests(unittest.TestCase):
    """The projected box method against enumeration and closed forms."""

    def test_random_convex_qps_against_active_set_enumeration(self):
        """Eight random 4-variable convex box QPs equal the enumerated optimum."""
        rng = random.Random(2026)
        for _ in range(8):
            n = 4
            m = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
            h = [
                [
                    sum(m[k][i] * m[k][j] for k in range(n)) + (2 if i == j else 0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            q = [rng.randint(-20, 20) for _ in range(n)]
            lower = [rng.randint(-3, 0) for _ in range(n)]
            upper = [lo + rng.randint(1, 4) for lo in lower]
            exact = _enumerate_box_qp(
                [[Fraction(v) for v in row] for row in h],
                [Fraction(v) for v in q],
                [Fraction(v) for v in lower],
                [Fraction(v) for v in upper],
            )
            points = []

            def f(x, h=h, q=q, points=points):
                points.append(tuple(x))
                return 0.5 * sum(
                    x[i] * h[i][j] * x[j] for i in range(4) for j in range(4)
                ) + sum(qi * xi for qi, xi in zip(q, x, strict=True))

            def g(x, h=h, q=q):
                return [q[i] + sum(h[i][j] * x[j] for j in range(4)) for i in range(4)]

            start = tuple(float(lo) for lo in lower)
            result = minimize_box_projected(
                f,
                g,
                start,
                lower,
                upper,
                memory=4,
                gradient_tolerance=1e-6,
                max_iterations=2000,
            )
            self.assertTrue(result.converged, result)
            for got, want in zip(result.x, exact, strict=True):
                self.assertAlmostEqual(got, float(want), places=5)
            self.assertTrue(result.kkt.satisfied)
            for point in points:
                for xi, lo, up in zip(point, lower, upper, strict=True):
                    self.assertTrue(
                        lo <= xi <= up, "objective evaluated outside the box"
                    )

    def test_constrained_rosenbrock_closed_form(self):
        """MI-16: Rosenbrock with ``x1 <= 0.5``: optimum ``(0.5, 0.25)``, 0.25."""
        result = minimize_box_projected(
            _rosenbrock,
            _rosenbrock_gradient,
            (-1.2, 1.0),
            (-2.0, -2.0),
            (0.5, 2.0),
            memory=8,
            max_iterations=2000,
            gradient_tolerance=1e-8,
        )
        self.assertTrue(result.converged, result)
        self.assertAlmostEqual(result.x[0], 0.5, places=8)
        self.assertAlmostEqual(result.x[1], 0.25, places=6)
        self.assertAlmostEqual(result.value, 0.25, places=8)
        # d/dx1 at the solution is -2 (1 - x1) = -1 <= 0: upper multiplier 1.
        self.assertAlmostEqual(result.kkt.upper_multipliers[0], 1.0, places=5)
        self.assertTrue(result.kkt.satisfied)

    def test_closed_form_diagonal_quadratic_with_fixed_coordinate(self):
        """A separable quadratic gives ``clip(b/d)``; a fixed coordinate stays."""
        diagonal = (1.0, 4.0, 9.0, 2.0, 5.0)
        linear = (3.0, -2.0, 0.9, 1.0, 5.0)
        lower = (0.0, 0.0, 0.0, 0.7, -1.0)
        upper = (1.0, 1.0, 1.0, 0.7, 0.5)
        value, grad = _quadratic(diagonal, linear)
        result = minimize_box_projected(
            value, grad, (0.5, 0.5, 0.5, 0.7, 0.0), lower, upper, memory=0
        )
        self.assertTrue(result.converged)
        want = tuple(
            min(max(b / d, lo), up)
            for d, b, lo, up in zip(diagonal, linear, lower, upper, strict=True)
        )
        for got, w in zip(result.x, want, strict=True):
            self.assertAlmostEqual(got, w, places=8)
        self.assertEqual(result.x[3], 0.7)
        self.assertTrue(result.kkt.satisfied)

    def test_unbounded_matches_lbfgs_minimizer(self):
        """With no bounds the method finds the unconstrained minimum (MI-12)."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        result = minimize_box_projected(value, grad, (0.0, 0.0, 0.0), None, None)
        self.assertTrue(result.converged)
        for got, want in zip(result.x, (1.0, 0.2, 0.03), strict=True):
            self.assertAlmostEqual(got, want, places=7)

    def test_statuses_and_refusals(self):
        """Budget and iteration limits are not success; bad input is refused."""
        value, grad = _quadratic((1.0, 10.0), (1.0, 2.0))
        budget = minimize_box_projected(
            value, grad, (0.0, 0.0), -5.0, 5.0, max_function_evaluations=1
        )
        self.assertFalse(budget.converged)
        self.assertEqual(budget.status, "budget_exhausted")
        self.assertEqual(budget.value, value(budget.x))
        limited = minimize_box_projected(
            value, grad, (4.0, 4.0), -5.0, 5.0, max_iterations=0
        )
        self.assertEqual((limited.status, limited.converged), ("max_iterations", False))
        with self.assertRaises(ValueError):
            minimize_box_projected(value, grad, (6.0, 0.0), -5.0, 5.0)
        with self.assertRaises(ValueError):
            minimize_box_projected(value, grad, (0.0, 0.0), 1.0, 0.0)
        with self.assertRaises(ValueError):
            minimize_box_projected(value, grad, (0.0, 0.0), -1.0, 1.0, memory=-1)
        with self.assertRaises(ValueError):
            minimize_box_projected(value, grad, (0.0, 0.0), [0.0], 1.0)

    def test_large_box_problem_has_no_dense_storage(self):
        """MI-17 (box): ``n = 4000`` diagonal quadratic, closed-form clipped optimum."""
        n = 4_000
        diagonal = [1.0 + 33.0 * (i % 4) for i in range(n)]
        linear = [1.0 + 0.5 * (i % 7) for i in range(n)]
        upper = [0.01 + 0.01 * (i % 5) for i in range(n)]
        value, grad = _quadratic(diagonal, linear)
        tracemalloc.start()
        try:
            result = minimize_box_projected(
                value,
                grad,
                (0.0,) * n,
                0.0,
                upper,
                memory=5,
                gradient_tolerance=1e-5,
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(result.converged)
        for x, b, d, u in zip(result.x, linear, diagonal, upper, strict=True):
            self.assertAlmostEqual(x, min(max(b / d, 0.0), u), delta=2e-5)
        self.assertLessEqual(result.history_size, 5)
        self.assertLess(peak, 8 * n * n / 20)
        self.assertLess(peak, 400 * n * 9)


def _box_stress_problems(count):
    """Seeded random ill-conditioned box QPs (same stream as the review script)."""
    rng = random.Random(11)
    problems = []
    for _ in range(count):
        n = rng.choice([2, 5, 10])
        kind = rng.choice(["qp", "nonconvex", "illqp"])
        if kind in ("qp", "illqp"):
            scale = [
                10 ** rng.uniform(0, 6 if kind == "illqp" else 1) for _ in range(n)
            ]
            m = [[rng.gauss(0, 1) for _ in range(n)] for _ in range(n)]
            h = [
                [
                    sum(m[k][i] * m[k][j] for k in range(n)) * 0.1
                    + (scale[i] if i == j else 0.0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            q = [rng.gauss(0, 10) for _ in range(n)]

            def f(x, h=h, q=q, n=n):
                return 0.5 * sum(
                    x[i] * h[i][j] * x[j] for i in range(n) for j in range(n)
                ) + sum(a * b for a, b in zip(q, x, strict=True))

            def g(x, h=h, q=q, n=n):
                return [q[i] + sum(h[i][j] * x[j] for j in range(n)) for i in range(n)]

        else:
            a = [rng.uniform(0.5, 5) for _ in range(n)]

            def f(x, a=a, n=n):
                return sum(
                    math.sin(ai * xi) + 0.05 * xi * xi
                    for ai, xi in zip(a, x, strict=True)
                ) + 0.3 * sum(x[i] * x[(i + 1) % n] for i in range(n))

            def g(x, a=a, n=n):
                return [
                    ai * math.cos(ai * x[i])
                    + 0.1 * x[i]
                    + 0.3 * (x[(i + 1) % n] + x[(i - 1) % n])
                    for i, ai in enumerate(a)
                ]

        lo = [rng.uniform(-3, 0) for _ in range(n)]
        hi = [lower + rng.uniform(0.5, 4) for lower in lo]
        x0 = [rng.uniform(lower, upper) for lower, upper in zip(lo, hi, strict=True)]
        problems.append((f, g, x0, lo, hi))
    return problems


class BoxReviewRegressionTests(unittest.TestCase):
    """Cancellation-free residual, Cauchy retry, budget commit, helper units."""

    def test_small_gradient_on_a_large_coordinate_is_not_converged(self):
        """A linear objective with no minimizer is never reported converged."""
        result = minimize_box_projected(
            lambda x: 5e-8 * x[0], lambda x: [5e-8], [1e9], -1e12, None
        )
        self.assertFalse(result.converged)
        self.assertNotEqual(result.status, "converged")
        self.assertEqual(
            projected_gradient_residual([1e9], [5e-8], None, None), (5e-8,)
        )
        self.assertFalse(result.kkt.satisfied)

    def test_residual_branches(self):
        """Each branch of the componentwise residual equals its closed form."""
        res = projected_gradient_residual(
            (0.5, 0.0, 1.0, 0.0, 1.0), (0.25, 3.0, -3.0, -3.0, 3.0), 0.0, 1.0, step=2.0
        )
        # interior: g; lower bound with g > 0: 0; upper with g < 0: 0;
        # lower with g < 0 and t = 2: z = 6 >= u, (x - u) / t = -0.5;
        # upper with g > 0: z = -5 <= l, (x - l) / t = 0.5.
        self.assertEqual(res, (0.25, 0.0, 0.0, -0.5, 0.5))

    def test_converged_implies_kkt_satisfied(self):
        """``converged`` is never reported while the KKT report fails."""
        value, grad = _quadratic((1.0, 4.0, 9.0), (3.0, -2.0, 0.9))
        cases = [
            (value, grad, (0.5, 0.5, 0.5), 0.0, 1.0),
            (value, grad, (0.5, 0.5, 0.5), -5.0, 5.0),
            (_rosenbrock, _rosenbrock_gradient, (-1.2, 1.0), (-2.0, -2.0), (0.5, 2.0)),
            (
                lambda x: 0.5 * ((x[0] - 2.0) ** 2 + (x[1] + 1.0) ** 2),
                lambda x: [x[0] - 2.0, x[1] + 1.0],
                (0.5, 0.5),
                0.0,
                1.0,
            ),
        ]
        for f, g, x0, lo, up in cases:
            for memory in (0, 5):
                result = minimize_box_projected(
                    f,
                    g,
                    x0,
                    lo,
                    up,
                    memory=memory,
                    gradient_tolerance=1e-6,
                    max_iterations=2000,
                )
                if result.converged:
                    self.assertTrue(result.kkt.satisfied, result)
        for f, g, x0, lo, up in _box_stress_problems(12):
            result = minimize_box_projected(
                f, g, x0, lo, up, gradient_tolerance=1e-6, max_iterations=2000
            )
            if result.converged:
                self.assertTrue(result.kkt.satisfied, result)

    def test_backtracking_stop_survives_a_restart(self):
        """A ``backtracking`` stop is a property of the point, not of the step.

        On two seeded problems the first run used to stop with a carried Cauchy
        step although a restart from the returned point made progress.
        """
        problems = _box_stress_problems(85)
        for index in (0, 84):
            f, g, x0, lo, up = problems[index]
            first = minimize_box_projected(
                f,
                g,
                x0,
                lo,
                up,
                memory=5,
                max_iterations=3000,
                gradient_tolerance=1e-7,
            )
            if first.stop_reason == "backtracking":
                again = minimize_box_projected(
                    f,
                    g,
                    first.x,
                    lo,
                    up,
                    memory=5,
                    max_iterations=3000,
                    gradient_tolerance=1e-7,
                )
                self.assertEqual(again.stop_reason, "backtracking", index)
                self.assertEqual(again.iterations, 0, index)

    def test_budget_stop_keeps_the_best_accepted_point(self):
        """The returned value is the lowest value evaluated, for every budget."""
        for budget in range(1, 45):
            seen = []

            def f(x, seen=seen):
                seen.append(_rosenbrock(x))
                return seen[-1]

            result = minimize_box_projected(
                f,
                _rosenbrock_gradient,
                (-1.2, 1.0),
                (-2.0, -2.0),
                (0.5, 2.0),
                memory=8,
                max_function_evaluations=budget,
            )
            self.assertEqual(result.value, _rosenbrock(result.x))
            self.assertLessEqual(result.value, min(seen) + 1e-12, budget)
            if result.stop_reason != "budget":
                break

    def test_free_mask_uses_the_gradient_sign(self):
        """On a bound the coordinate is free exactly when descent points inward."""
        lo, up = (0.0, 0.0, 0.0, 0.0, 2.0), (1.0, 1.0, 1.0, 1.0, 2.0)
        point = (0.0, 0.0, 1.0, 1.0, 2.0)
        grad = (1.0, -1.0, -1.0, 1.0, 5.0)
        # lower+g>0 pinned; lower+g<0 free; upper+g<0 pinned; upper+g>0 free;
        # fixed coordinate never free.
        self.assertEqual(
            _free_mask(point, grad, lo, up), [False, True, False, True, False]
        )

    def test_restricted_pairs_need_positive_curvature(self):
        """Pairs with restricted curvature ``s'y <= 0`` are dropped."""
        pairs = [
            ((1.0, 1.0, 0.0), (2.0, -5.0, 1.0)),  # free (0, 1): 2 - 5 < 0
            ((1.0, 0.0, 1.0), (3.0, 7.0, 1.0)),  # free (0, 1): 3 > 0
        ]
        records = _restricted_records(pairs, (0, 1))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][:2], ((1.0, 0.0), (3.0, 7.0)))
        self.assertEqual(records[0][2], 1.0 / 3.0)

    def test_stale_value_for_every_stop_reason(self):
        """``value``, ``gradient`` and the residual belong to the returned point."""
        f_inf_x0 = (0.3, 0.4)

        def only_at_start(x):
            return 1.0 if tuple(x) == f_inf_x0 else math.inf

        value, grad = _quadratic((1.0, 10.0), (1.0, 2.0))
        runs = [
            minimize_box_projected(value, grad, (0.0, 0.0), -5.0, 5.0),
            minimize_box_projected(
                value, grad, (4.0, 4.0), -5.0, 5.0, max_iterations=1
            ),
            minimize_box_projected(
                value, grad, (4.0, 4.0), -5.0, 5.0, max_function_evaluations=2
            ),
            minimize_box_projected(
                value, grad, (4.0, 4.0), -5.0, 5.0, max_function_evaluations=3
            ),
            minimize_box_projected(
                only_at_start, lambda x: [1.0, 1.0], f_inf_x0, -5.0, 5.0
            ),
        ]
        reasons = {r.stop_reason for r in runs}
        self.assertEqual(
            reasons, {"projected_gradient", "max_iterations", "budget", "backtracking"}
        )
        for r in runs[:4]:
            self.assertEqual(r.value, value(r.x))
            self.assertEqual(tuple(r.gradient), tuple(grad(r.x)))
        self.assertEqual(runs[4].value, 1.0)
        self.assertEqual(runs[4].x, f_inf_x0)

    def test_budget_in_the_large_box_case(self):
        """An explicit budget stops the large box run with a consistent result."""
        n = 4_000
        diagonal = [1.0 + 33.0 * (i % 4) for i in range(n)]
        linear = [1.0 + 0.5 * (i % 7) for i in range(n)]
        value, grad = _quadratic(diagonal, linear)
        result = minimize_box_projected(
            value, grad, (0.0,) * n, 0.0, 0.05, max_function_evaluations=3
        )
        self.assertEqual(result.status, "budget_exhausted")
        self.assertFalse(result.converged)
        self.assertLessEqual(result.function_evaluations, 3)
        self.assertEqual(result.value, value(result.x))


class LBFGSReviewRegressionTests(unittest.TestCase):
    """Damping guard, scale-aware resolution label, retry, stale value."""

    def test_damping_denominator_guard(self):
        """A tiny positive ``s'y`` with a large ``gamma`` is skipped, not damped."""
        self.assertIsNone(_safeguarded_pair((1.0, 0.0), (1e-11, 1.0), 1e11, "damp"))
        self.assertIsNone(_safeguarded_pair((1.0, 0.0), (1e-11, 1.0), 1e12, "damp"))
        got = _safeguarded_pair((1.0, 0.0), (1e-11, 1.0), 1.0, "damp")
        assert got is not None
        self.assertEqual(got[2], "damped")
        self.assertAlmostEqual(got[1], 0.2, places=12)

    def test_resolution_and_line_search_labels_are_pinned(self):
        """A large constant gives ``resolution``; a wrong gradient ``line_search``."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))
        shifted = minimize_lbfgs(
            lambda x: value(x) + 1e9,
            grad,
            (0.0, 0.0, 0.0),
            gradient_tolerance=1e-13,
            memory=5,
        )
        self.assertEqual(
            (shifted.status, shifted.stop_reason, shifted.converged),
            ("stagnation", "resolution", False),
        )

        def wrong(x):
            return [
                v + 5.0 * math.sin(13.0 * x[0] + 7.0 * x[1] + i)
                for i, v in enumerate(_rosenbrock_gradient(x))
            ]

        bad = minimize_lbfgs(
            _rosenbrock, wrong, (-1.2, 1.0), memory=4, max_iterations=60
        )
        self.assertEqual((bad.status, bad.stop_reason), ("stagnation", "line_search"))
        # Same wrong gradient on a large constant: the estimated decrease
        # (about 0.5) is far above the rounding estimate 16 eps |f| (about 4e-5).
        shifted_bad = minimize_lbfgs(
            lambda x: _rosenbrock(x) + 1e9,
            wrong,
            (-1.2, 1.0),
            memory=4,
            max_iterations=60,
        )
        self.assertEqual(shifted_bad.stop_reason, "line_search")

    def test_label_does_not_depend_on_the_scale_of_f(self):
        """Scaling ``f`` by ``1e-3, 1, 1e3`` (tolerance scaled) keeps the label."""
        # The tolerance 1e-12 k is below the gradient the rounding of exp allows;
        # at 1e-8 k one platform's libm reached it for k = 1e3.
        c = (0.5, 2.0, 7.0, 0.1)
        labels = []
        for k in (1e-3, 1.0, 1e3):

            def f(x, k=k):
                return k * math.fsum(
                    math.exp(v) - ci * v for v, ci in zip(x, c, strict=True)
                )

            def g(x, k=k):
                return [k * (math.exp(v) - ci) for v, ci in zip(x, c, strict=True)]

            r = minimize_lbfgs(
                f, g, [1.0, -1.0, 0.0, 2.0], memory=3, gradient_tolerance=1e-12 * k
            )
            self.assertFalse(r.converged)
            labels.append(r.stop_reason)
        self.assertEqual(len(set(labels)), 1, labels)

    def test_steepest_descent_retry_after_a_failed_history_search(self):
        """A failing search along the quasi-Newton direction is retried."""

        def history_fails(function, gradient, x, value, g, direction, slope, initial):
            if direction != tuple(-gi for gi in g):
                return None
            return _armijo_only_search(
                function, gradient, x, value, g, direction, slope, initial
            )

        value, grad = _quadratic((1.0, 10.0), (1.0, 2.0))
        with mock.patch.object(lbfgs_module, "_strong_wolfe", history_fails):
            result = minimize_lbfgs(
                value, grad, (0.0, 0.0), max_iterations=5000, gradient_tolerance=1e-6
            )
        self.assertTrue(result.converged)

    def test_stale_value_for_every_stop_reason(self):
        """``value`` and ``gradient`` belong to the returned point for all stops."""
        value, grad = _quadratic((1.0, 10.0, 100.0), (1.0, 2.0, 3.0))

        def shifted(x):
            return value(x) + 1e9

        def wrong(x):
            return [
                v + 5.0 * math.sin(13.0 * x[0] + 7.0 * x[1] + i)
                for i, v in enumerate(_rosenbrock_gradient(x))
            ]

        runs = [
            (value, grad, minimize_lbfgs(value, grad, (3.0, -2.0, 1.0))),
            (
                value,
                grad,
                minimize_lbfgs(value, grad, (3.0, -2.0, 1.0), max_iterations=2),
            ),
            (
                value,
                grad,
                minimize_lbfgs(
                    value, grad, (3.0, -2.0, 1.0), max_function_evaluations=3
                ),
            ),
            (
                shifted,
                grad,
                minimize_lbfgs(
                    shifted, grad, (0.0, 0.0, 0.0), gradient_tolerance=1e-13, memory=5
                ),
            ),
            (
                _rosenbrock,
                wrong,
                minimize_lbfgs(
                    _rosenbrock, wrong, (-1.2, 1.0), memory=4, max_iterations=60
                ),
            ),
        ]
        self.assertEqual(
            {r.stop_reason for _, _, r in runs},
            {"gradient", "max_iterations", "budget", "resolution", "line_search"},
        )
        for f, g, r in runs:
            self.assertEqual(r.value, f(r.x))
            self.assertEqual(tuple(r.gradient), tuple(g(r.x)))

    def test_budget_in_the_large_case(self):
        """An explicit budget stops the large run with a consistent result."""
        n = 4_000
        diagonal = [1.0 + 33.0 * (i % 4) for i in range(n)]
        linear = [1.0 + 0.5 * (i % 7) for i in range(n)]
        value, grad = _quadratic(diagonal, linear)
        result = minimize_lbfgs(
            value, grad, (0.0,) * n, memory=5, max_function_evaluations=3
        )
        self.assertEqual(result.status, "budget_exhausted")
        self.assertLessEqual(result.function_evaluations, 3)
        self.assertEqual(result.value, value(result.x))
        self.assertFalse(result.converged)


if __name__ == "__main__":
    unittest.main()
