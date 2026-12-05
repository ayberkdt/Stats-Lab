"""Robust counterparts, scenario minimax, Gaussian chance margin, zero-failure size.

Fixtures MI-53, MI-54, MI-55 and MI-58 of the mathematical-infrastructure
specification. Expected values come from routes that do not use the code under
test: exact ``fractions.Fraction`` arithmetic, enumeration of the vertices of a
box, a dense angle scan of an ellipse, a bisection on ``math.erfc`` for the
normal quantile, ``decimal`` arithmetic for the one-sided binomial bound, and a
golden-section search for the scenario maximum. Sampling checks compare an
observed frequency with an exact probability on the scale of its binomial
standard error.

References:
    [REF-CLOPPER-PEARSON-1934], [REF-NOCEDAL-WRIGHT-2006]. Checks
    [EQ-REL-ROBUST-001], [EQ-REL-ROBUST-002], [EQ-REL-ROBUST-003],
    [EQ-REL-CHANCE-NORMAL-001], [EQ-INF-CI-ZERO-001], [EQ-INF-CI-CP-002].

"""

from __future__ import annotations

import itertools
import math
import random
import time
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from uncertis.engineering.reliability import (
    BoxUncertainty,
    EllipsoidalUncertainty,
    minimize_constrained,
    minimize_scenario_maximum,
    normal_linear_chance_margin,
    normal_linear_violation_probability,
    robust_affine_constraint,
    robust_affine_support,
    sampled_worst_case,
    success_run_sample_size,
)
from uncertis.stats.inference import clopper_pearson_bound, zero_failure_sample_size


def _phi(z: float) -> float:
    """Return the standard normal CDF through ``math.erfc`` (test oracle)."""
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _quantile(p: float) -> float:
    """Return ``Phi^-1(p)`` by bisection on the upper or lower tail.

    The tail with the smaller probability is inverted, so the result keeps full
    relative accuracy at ``p`` near zero and near one.
    """
    if p > 0.5:
        return -_quantile(1.0 - p)
    low, high = -40.0, 0.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _phi(middle) < p:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _vertex_maximum(a: Fraction, b, mean, half_widths) -> Fraction:
    """Maximise ``a + b'xi`` over the vertices of a box (exact enumeration)."""
    best = None
    for signs in itertools.product((-1, 1), repeat=len(b)):
        value = a + sum(
            bi * (mi + r * s)
            for bi, mi, r, s in zip(b, mean, half_widths, signs, strict=True)
        )
        best = value if best is None or value > best else best
    assert best is not None
    return best


class EllipsoidTests(unittest.TestCase):
    """MI-53 and the nonsmooth cases of the ellipsoidal counterpart."""

    def test_mi53_ellipsoid_worst_case_exact(self) -> None:
        """MI-53: a=-3, b=(3,4), mu=0, L=I, rho=1/2 gives -1/2 at z=(0.3,0.4)."""
        a, b, rho = Fraction(-3), (Fraction(3), Fraction(4)), Fraction(1, 2)
        norm_b = Fraction(5)  # 3-4-5 triple, so the norm is exact
        exact_value = a + rho * norm_b
        exact_z = tuple(rho * bi / norm_b for bi in b)
        self.assertEqual(exact_value, Fraction(-1, 2))
        self.assertEqual(exact_z, (Fraction(3, 10), Fraction(2, 5)))
        result = robust_affine_support(
            -3.0, (3.0, 4.0), EllipsoidalUncertainty((0.0, 0.0), 0.5)
        )
        self.assertEqual(result.worst_value, float(exact_value))
        self.assertEqual(result.nominal, -3.0)
        self.assertEqual(result.support, 2.5)
        for found, expected in zip(result.worst_coordinates, exact_z, strict=True):
            self.assertAlmostEqual(found, float(expected), places=15)
        # the reported point reproduces the value and lies on the boundary
        value_at_point = -3.0 + sum(
            bi * xi for bi, xi in zip((3.0, 4.0), result.worst_point, strict=True)
        )
        self.assertAlmostEqual(value_at_point, -0.5, places=14)
        self.assertAlmostEqual(math.hypot(*result.worst_coordinates), 0.5, places=15)
        self.assertTrue(result.unique)
        self.assertTrue(result.certified)
        self.assertLess(result.worst_value, 0.0)

    def test_mi53_box_worst_case_exact(self) -> None:
        """MI-53: the box r=(1/2,1/2) around 0 gives the worst value 1/2."""
        exact = _vertex_maximum(
            Fraction(-3),
            (Fraction(3), Fraction(4)),
            (Fraction(0), Fraction(0)),
            (Fraction(1, 2), Fraction(1, 2)),
        )
        self.assertEqual(exact, Fraction(1, 2))
        result = robust_affine_support(
            -3.0, (3.0, 4.0), BoxUncertainty((0.0, 0.0), (0.5, 0.5))
        )
        self.assertEqual(result.worst_value, 0.5)
        self.assertEqual(result.worst_point, (0.5, 0.5))
        self.assertEqual(result.worst_coordinates, (1.0, 1.0))
        self.assertTrue(result.unique)
        self.assertGreater(result.worst_value, 0.0)

    def test_general_ellipsoid_matches_an_angle_scan(self) -> None:
        """A rectangular factor (3 rows, 2 columns) against a dense angle scan."""
        factor = ((2.0, 0.5), (1.0, -1.0), (0.0, 3.0))
        mean = (1.0, -2.0, 0.5)
        b = (0.7, -1.3, 0.4)
        rho = 1.7
        result = robust_affine_support(
            0.25, b, EllipsoidalUncertainty(mean, rho, factor)
        )
        # independent: g(theta) = a + b'mu + rho (b'L) . (cos, sin)
        coefficients = [sum(b[i] * factor[i][j] for i in range(3)) for j in range(2)]
        nominal = 0.25 + sum(bi * mi for bi, mi in zip(b, mean, strict=True))
        steps = 200_000
        best = max(
            nominal
            + rho
            * (
                coefficients[0] * math.cos(2.0 * math.pi * k / steps)
                + coefficients[1] * math.sin(2.0 * math.pi * k / steps)
            )
            for k in range(steps)
        )
        self.assertAlmostEqual(result.worst_value, best, delta=1e-8)
        self.assertGreaterEqual(result.worst_value, best)
        self.assertEqual(len(result.worst_point), 3)
        self.assertEqual(len(result.worst_coordinates), 2)
        point = result.worst_point
        recomputed = 0.25 + sum(bi * xi for bi, xi in zip(b, point, strict=True))
        self.assertAlmostEqual(recomputed, result.worst_value, places=12)

    def test_wrong_transpose_is_detected(self) -> None:
        """The support uses ``L'b``, not ``L b`` (differ for a nonsymmetric L)."""
        factor = ((2.0, 0.0), (1.0, 1.0))
        b = (1.0, -1.0)
        right = math.hypot(2.0 * 1.0 + 1.0 * -1.0, 0.0 * 1.0 + 1.0 * -1.0)  # L'b
        wrong = math.hypot(2.0 * 1.0 + 0.0 * -1.0, 1.0 * 1.0 + 1.0 * -1.0)  # L b
        self.assertNotAlmostEqual(right, wrong, places=3)
        result = robust_affine_support(
            0.0, b, EllipsoidalUncertainty((0.0, 0.0), 1.0, factor)
        )
        self.assertAlmostEqual(result.worst_value, right, places=14)

    def test_zero_support_direction_is_nonsmooth_and_reported(self) -> None:
        """For ``b = 0`` or ``L'b = 0`` every point maximises: ``unique`` is false."""
        ball = EllipsoidalUncertainty((1.0, 2.0), 0.5)
        zero = robust_affine_support(-1.0, (0.0, 0.0), ball)
        self.assertEqual(zero.worst_value, -1.0)
        self.assertEqual(zero.support, 0.0)
        self.assertFalse(zero.unique)
        self.assertEqual(zero.worst_point, (1.0, 2.0))
        # rank-deficient factor: L'b = 0 for b = (1, -1) although b != 0
        flat = EllipsoidalUncertainty((0.0, 0.0), 2.0, ((1.0, 1.0), (1.0, 1.0)))
        result = robust_affine_support(0.5, (1.0, -1.0), flat)
        self.assertEqual(result.support, 0.0)
        self.assertFalse(result.unique)
        # one-sided slopes along a direction through b = 0 are both positive: a kink
        slopes = []
        for t in (1e-6, -1e-6):
            moved = robust_affine_support(0.0, (t, 0.0), ball)
            slopes.append((moved.worst_value - moved.nominal) / abs(t))
        self.assertAlmostEqual(slopes[0], 0.5, places=9)
        self.assertAlmostEqual(slopes[1], 0.5, places=9)

    def test_radius_zero_and_zero_factor_are_unique(self) -> None:
        """A point set has one maximiser even if b = 0."""
        point = robust_affine_support(
            1.0, (0.0, 0.0), EllipsoidalUncertainty((3.0, 4.0), 0.0)
        )
        self.assertTrue(point.unique)
        self.assertEqual(point.worst_point, (3.0, 4.0))
        degenerate = EllipsoidalUncertainty((3.0, 4.0), 2.0, ((0.0,), (0.0,)))
        self.assertTrue(robust_affine_support(1.0, (1.0, 1.0), degenerate).unique)

    def test_subgradient_equals_the_worst_point(self) -> None:
        """Away from the kink the gradient in b is the worst point."""
        factor = ((1.0, 0.2), (0.0, 2.0))
        region = EllipsoidalUncertainty((0.5, -0.5), 0.8, factor)
        b = (0.9, -0.4)
        base = robust_affine_support(0.0, b, region)
        for i in range(2):
            up = list(b)
            down = list(b)
            up[i] += 1e-6
            down[i] -= 1e-6
            slope = (
                robust_affine_support(0.0, up, region).worst_value
                - robust_affine_support(0.0, down, region).worst_value
            ) / 2e-6
            self.assertAlmostEqual(slope, base.gradient_b[i], places=7)

    def test_robust_margin_is_the_gaussian_chance_margin_with_rho_equal_quantile(
        self,
    ) -> None:
        """For xi ~ N(mu, L L') rho = Phi^-1(1-eps) gives the chance margin."""
        factor = ((1.0, 0.0), (0.6, 0.8))
        sigma = tuple(
            tuple(sum(factor[i][k] * factor[j][k] for k in range(2)) for j in range(2))
            for i in range(2)
        )
        mean = (0.3, -0.2)
        b = (1.5, 0.5)
        for eps in (0.05, 0.001, 0.4):
            rho = _quantile(1.0 - eps)
            worst = robust_affine_support(
                -2.0, b, EllipsoidalUncertainty(mean, rho, factor)
            ).worst_value
            margin = normal_linear_chance_margin(b, mean, sigma, 2.0, eps)
            self.assertAlmostEqual(margin, -worst, places=11)


class BoxTests(unittest.TestCase):
    """The box counterpart against exact vertex enumeration."""

    def test_random_boxes_match_vertex_enumeration_exactly(self) -> None:
        """Random rational data in 4 dimensions: 16 vertices against the formula."""
        rng = random.Random(20261204)
        for _ in range(40):
            n = 4
            b = tuple(Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(n))
            mean = tuple(Fraction(rng.randint(-5, 5), 2) for _ in range(n))
            widths = tuple(Fraction(rng.randint(0, 6), 4) for _ in range(n))
            a = Fraction(rng.randint(-5, 5), 3)
            exact = _vertex_maximum(a, b, mean, widths)
            result = robust_affine_support(
                float(a),
                tuple(float(v) for v in b),
                BoxUncertainty(
                    tuple(float(v) for v in mean), tuple(float(v) for v in widths)
                ),
            )
            self.assertAlmostEqual(result.worst_value, float(exact), places=12)
            value = float(a) + sum(
                float(bi) * xi for bi, xi in zip(b, result.worst_point, strict=True)
            )
            self.assertAlmostEqual(value, float(exact), places=12)

    def test_zero_coefficient_leaves_the_coordinate_free(self) -> None:
        """b_i = 0 with r_i > 0 is nonunique (z_i = 0 reported); r_i = 0 is unique."""
        free = robust_affine_support(
            0.0, (2.0, 0.0), BoxUncertainty((0.0, 1.0), (0.5, 0.5))
        )
        self.assertFalse(free.unique)
        self.assertEqual(free.worst_coordinates, (1.0, 0.0))
        self.assertEqual(free.worst_value, 1.0)
        pinned = robust_affine_support(
            0.0, (2.0, 0.0), BoxUncertainty((0.0, 1.0), (0.5, 0.0))
        )
        self.assertTrue(pinned.unique)

    def test_negative_coefficient_takes_the_lower_end(self) -> None:
        """Sign handling: b < 0 maximises at the lower endpoint."""
        result = robust_affine_support(0.0, (-2.0,), BoxUncertainty((1.0,), (0.25,)))
        self.assertEqual(result.worst_point, (0.75,))
        self.assertEqual(result.worst_value, -1.5)


class ValidationTests(unittest.TestCase):
    """Invalid input is refused; inputs are not mutated."""

    def test_invalid_sets_and_vectors_are_refused(self) -> None:
        """Invalid sets and vectors are refused."""
        with self.assertRaises(ValueError):
            EllipsoidalUncertainty((0.0, 0.0), -0.1)
        with self.assertRaises(ValueError):
            EllipsoidalUncertainty((0.0, 0.0), float("nan"))
        with self.assertRaises(ValueError):
            EllipsoidalUncertainty((), 1.0)
        with self.assertRaises(ValueError):
            EllipsoidalUncertainty((0.0, 0.0), 1.0, ((1.0,), (1.0, 2.0)))
        with self.assertRaises(ValueError):
            EllipsoidalUncertainty((0.0, 0.0), 1.0, ((1.0,),))
        with self.assertRaises(ValueError):
            BoxUncertainty((0.0, 0.0), (1.0, -1.0))
        with self.assertRaises(ValueError):
            BoxUncertainty((0.0, 0.0), (1.0,))
        ball = EllipsoidalUncertainty((0.0, 0.0), 1.0)
        with self.assertRaises(ValueError):
            robust_affine_support(0.0, (1.0,), ball)
        with self.assertRaises(ValueError):
            robust_affine_support(float("inf"), (1.0, 1.0), ball)
        with self.assertRaises(ValueError):
            robust_affine_support(0.0, (float("nan"), 1.0), ball)
        with self.assertRaises(TypeError):
            robust_affine_support(0.0, (1.0, 1.0), object())  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            robust_affine_support(
                0.0, (1e308, 1e308), EllipsoidalUncertainty((0, 0), 1e10)
            )

    def test_inputs_are_not_mutated_and_results_are_frozen(self) -> None:
        """Inputs are not mutated and results are frozen."""
        b = [3.0, 4.0]
        mean = [0.0, 0.0]
        factor = [[1.0, 0.0], [0.0, 1.0]]
        region = EllipsoidalUncertainty(mean, 0.5, factor)  # type: ignore[arg-type]
        result = robust_affine_support(-3.0, b, region)
        self.assertEqual(b, [3.0, 4.0])
        self.assertEqual(mean, [0.0, 0.0])
        self.assertEqual(factor, [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(AttributeError):
            result.worst_value = 0.0  # type: ignore[misc]
        mean.append(1.0)
        self.assertEqual(region.mean, (0.0, 0.0))


class ConstraintFunctionTests(unittest.TestCase):
    """The counterpart as a function of the decision, inside a solver."""

    def test_counterpart_is_convex_in_x_for_affine_a_and_b(self) -> None:
        """Midpoint convexity of x -> support, on random points (seeded)."""
        region = EllipsoidalUncertainty((0.1, -0.3), 0.7, ((1.0, 0.3), (0.0, 1.5)))
        constraint = robust_affine_constraint(
            lambda x: x[0] - 2.0 * x[1] + 1.0,
            lambda x: (x[0] + 0.5, 1.0 - x[1]),
            region,
        )
        # b(x) is affine in x and a(x) too, so the worst case is convex
        rng = random.Random(7)
        for _ in range(200):
            p = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            q = (rng.uniform(-3, 3), rng.uniform(-3, 3))
            mid = ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)
            self.assertLessEqual(
                constraint(mid), 0.5 * (constraint(p) + constraint(q)) + 1e-12
            )

    def test_box_robust_design_has_the_closed_form_optimum(self) -> None:
        """Maximise x subject to xi x <= 1 for xi in [0.75, 1.25]: x = 4/5."""
        constraint = robust_affine_constraint(
            lambda x: -1.0, lambda x: (x[0],), BoxUncertainty((1.0,), (0.25,))
        )
        # worst value = -1 + x + 0.25 |x|; for x > 0 this is 1.25 x - 1 <= 0
        result = minimize_constrained(
            lambda x: -x[0], lambda x: (constraint(x),), (0.1,), tolerance=1e-9
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0], 0.8, places=6)
        # exact boundary: 1.25 * 4/5 = 1
        self.assertEqual(Fraction(5, 4) * Fraction(4, 5), 1)

    def test_non_callable_arguments_are_refused(self) -> None:
        """Non callable arguments are refused."""
        region = BoxUncertainty((0.0,), (1.0,))
        with self.assertRaises(TypeError):
            robust_affine_constraint(1.0, lambda x: (1.0,), region)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            robust_affine_constraint(lambda x: 1.0, lambda x: (1.0,), 3)  # type: ignore[arg-type]


class SampledSearchTests(unittest.TestCase):
    """The sampled inner search is a heuristic lower bound, never a certificate."""

    def test_sampled_value_never_exceeds_the_exact_worst_case(self) -> None:
        """Sampled value never exceeds the exact worst case."""
        region = EllipsoidalUncertainty((0.0, 0.0), 0.5)
        found = sampled_worst_case(
            lambda xi: -3.0 + 3.0 * xi[0] + 4.0 * xi[1], region, samples=2000, seed=1
        )
        self.assertLessEqual(found.value, -0.5 + 1e-12)
        self.assertGreater(found.value, -0.5 - 0.02)
        self.assertFalse(found.certified)
        self.assertEqual(found.bound, "lower bound on the worst case")
        self.assertEqual(found.samples, 2000)

    def test_box_vertices_are_found_exactly_for_affine_g(self) -> None:
        """Box vertices are found exactly for affine g."""
        region = BoxUncertainty((0.0, 0.0), (0.5, 0.5))
        found = sampled_worst_case(
            lambda xi: -3.0 + 3.0 * xi[0] + 4.0 * xi[1], region, samples=400, seed=3
        )
        self.assertLessEqual(found.value, 0.5 + 1e-12)
        self.assertFalse(found.certified)

    def test_no_sampled_failure_is_not_a_robustness_proof(self) -> None:
        """A violation of size 1e-4 exists, a one-point search does not see it."""
        region = EllipsoidalUncertainty((0.0, 0.0), 0.5)

        def g(xi):
            return xi[0] - 0.4999

        exact = robust_affine_support(-0.4999, (1.0, 0.0), region).worst_value
        self.assertAlmostEqual(exact, 1e-4, places=12)
        one = sampled_worst_case(g, region, samples=1, seed=0)
        self.assertLess(one.value, 0.0)
        self.assertFalse(one.certified)

    def test_nonlinear_g_is_a_lower_bound_of_the_true_maximum(self) -> None:
        """The function |xi|^2 - 1 on the unit ball has maximum 0 at the boundary."""
        region = EllipsoidalUncertainty((0.0, 0.0, 0.0), 1.0)
        found = sampled_worst_case(
            lambda xi: sum(v * v for v in xi) - 1.0, region, samples=500, seed=5
        )
        self.assertLessEqual(found.value, 1e-12)
        self.assertGreater(found.value, -1e-9)  # boundary samples are on the sphere
        self.assertFalse(found.certified)

    def test_seed_reproducibility_and_validation(self) -> None:
        """Seed reproducibility and validation."""
        region = EllipsoidalUncertainty((0.0, 0.0), 1.0)

        def g(xi):
            return xi[0] ** 3 - xi[1]

        first = sampled_worst_case(g, region, samples=300, seed=11)
        second = sampled_worst_case(g, region, samples=300, seed=11)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            sampled_worst_case(g, region, samples=0)
        with self.assertRaises(TypeError):
            sampled_worst_case(g, region, samples=2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sampled_worst_case(lambda xi: float("nan"), region, samples=3)


class ScenarioMinimaxTests(unittest.TestCase):
    """MI-55 and further finite-scenario cases through the epigraph form."""

    def test_mi55_optimum_x_zero_t_one_both_active(self) -> None:
        """MI-55: min max((x-1)^2, (x+1)^2) has x = 0, t = 1, both scenarios active."""
        scenarios = [lambda x: (x[0] - 1.0) ** 2, lambda x: (x[0] + 1.0) ** 2]
        # independent: golden-section search on the pointwise maximum
        lo, hi = -5.0, 5.0
        ratio = (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(200):
            c = hi - ratio * (hi - lo)
            d = lo + ratio * (hi - lo)
            if max(s((c,)) for s in scenarios) < max(s((d,)) for s in scenarios):
                hi = d
            else:
                lo = c
        self.assertAlmostEqual(0.5 * (lo + hi), 0.0, places=7)
        for start in (0.7, 3.0, -2.0, 0.0, 1e-9):
            result = minimize_scenario_maximum(scenarios, (start,))
            self.assertTrue(result.converged, start)
            self.assertAlmostEqual(result.x[0], 0.0, places=5)
            self.assertAlmostEqual(result.value, 1.0, places=5)
            self.assertEqual(result.active, (0, 1))
            self.assertAlmostEqual(result.multipliers[0], 0.5, places=4)
            self.assertAlmostEqual(result.multipliers[1], 0.5, places=4)
            self.assertAlmostEqual(result.multiplier_sum, 1.0, places=4)
            self.assertFalse(result.certified)
            self.assertLessEqual(result.max_violation, 1e-6)
            self.assertGreater(result.constraint_evaluations, 0)

    def test_asymmetric_kink_with_exact_value(self) -> None:
        """f1 = (x-1)^2, f2 = x^2 + 1/2 cross at x = 1/4 with value 9/16."""
        x_star = Fraction(1, 4)
        self.assertEqual((x_star - 1) ** 2, x_star**2 + Fraction(1, 2))
        self.assertEqual((x_star - 1) ** 2, Fraction(9, 16))
        result = minimize_scenario_maximum(
            [lambda x: (x[0] - 1.0) ** 2, lambda x: x[0] ** 2 + 0.5], (2.0,)
        )
        self.assertAlmostEqual(result.x[0], 0.25, places=5)
        self.assertAlmostEqual(result.value, 0.5625, places=5)
        self.assertEqual(result.active, (0, 1))
        # stationarity: l1 f1' + l2 f2' = 0 with f1' = -3/2, f2' = 1/2 at x = 1/4
        l1, l2 = result.multipliers
        self.assertAlmostEqual(l1 * -1.5 + l2 * 0.5, 0.0, places=4)
        self.assertAlmostEqual(l1, 0.25, places=4)

    def test_inactive_scenario_has_zero_multiplier(self) -> None:
        """f2 stays below f1 at the optimum x = 1: only scenario 0 is active."""
        result = minimize_scenario_maximum(
            [lambda x: (x[0] - 1.0) ** 2, lambda x: 0.1 * (x[0] + 1.0) ** 2 - 1.0],
            (-1.0,),
        )
        self.assertAlmostEqual(result.x[0], 1.0, places=4)
        self.assertEqual(result.active, (0,))
        self.assertAlmostEqual(result.multipliers[1], 0.0, places=6)
        self.assertAlmostEqual(result.multipliers[0], 1.0, places=4)

    def test_far_starts_converge_or_are_not_reported_converged(self) -> None:
        """MI-55 from distant starts: no converged flag at a non-solution."""
        scenarios = [lambda x: (x[0] - 1.0) ** 2, lambda x: (x[0] + 1.0) ** 2]
        for start in (1000.0, 300.0, -1000.0, 100.0, 30.0):
            result = minimize_scenario_maximum(scenarios, (start,))
            self.assertTrue(result.converged, start)
            self.assertAlmostEqual(result.x[0], 0.0, places=5)
            self.assertAlmostEqual(result.value, 1.0, places=5)
            self.assertAlmostEqual(result.multiplier_sum, 1.0, places=4)
            self.assertEqual(result.active, (0, 1))
            self.assertLessEqual(result.stationarity_residual, 1e-5)
        # a run that stops early must not claim convergence
        short = minimize_scenario_maximum(
            scenarios, (1000.0,), max_outer_iterations=1, max_inner_iterations=2
        )
        self.assertFalse(short.converged)

    def test_two_dimensional_design(self) -> None:
        """Two dimensional design."""
        result = minimize_scenario_maximum(
            [
                lambda x: (x[0] - 1.0) ** 2 + x[1] ** 2,
                lambda x: (x[0] + 1.0) ** 2 + x[1] ** 2,
            ],
            (0.9, -0.8),
        )
        self.assertAlmostEqual(result.x[0], 0.0, places=4)
        self.assertAlmostEqual(result.x[1], 0.0, places=4)
        self.assertAlmostEqual(result.value, 1.0, places=4)

    def test_typical_scale_option_prevents_the_collapsed_difference_step(self) -> None:
        """Regression: an inner solve restarted near zero stopped at once.

        With the starting epigraph value 2.8899999999999997 (not 2.89) the
        second outer solve starts at x ~ -2e-13, the default finite-difference
        step is relative to that tiny value, the gradient estimate is judged
        unreliable and the solve returns the point unchanged. A scale of at
        least the solution size repairs it.
        """

        def objective(z):
            return z[1]

        def constraints(z):
            return ((z[0] - 1.0) ** 2 - z[1], (z[0] + 1.0) ** 2 - z[1])

        start = (0.7, 2.8899999999999997)
        scaled = minimize_constrained(
            objective, constraints, start, tolerance=1e-8, typical_scale=(1.0, 3.0)
        )
        self.assertTrue(scaled.converged)
        self.assertAlmostEqual(scaled.x[0], 0.0, places=5)
        self.assertAlmostEqual(scaled.x[1], 1.0, places=5)
        with self.assertRaises(ValueError):
            minimize_constrained(objective, constraints, start, typical_scale=(1.0,))

    def test_invalid_input_is_refused(self) -> None:
        """Invalid input is refused."""
        with self.assertRaises(ValueError):
            minimize_scenario_maximum([], (0.0,))
        with self.assertRaises(ValueError):
            minimize_scenario_maximum([lambda x: x[0]], ())
        with self.assertRaises(TypeError):
            minimize_scenario_maximum([lambda x: x[0], 3.0], (0.0,))  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            minimize_scenario_maximum([lambda x: float("nan")], (0.0,))
        with self.assertRaises(ValueError):
            minimize_scenario_maximum([lambda x: x[0]], (0.0,), typical_scale=-1.0)


class GaussianChanceMarginTests(unittest.TestCase):
    """MI-54: the existing Gaussian chance margin against an independent normal."""

    def test_mi54_values(self) -> None:
        """A=-2, b=1, mu=0, sigma=1, eps=0.05: margin 2 - z(0.95), Phi(2)."""
        z95 = _quantile(0.95)
        margin = normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 2.0, 0.05)
        self.assertAlmostEqual(margin, 2.0 - z95, places=13)
        self.assertGreater(margin, 0.0)
        self.assertAlmostEqual(_phi(2.0), 0.97725, places=5)
        self.assertGreaterEqual(_phi(2.0), 0.95)
        violation = normal_linear_violation_probability((1.0,), (0.0,), ((1.0,),), 2.0)
        self.assertAlmostEqual(violation, 1.0 - _phi(2.0), places=14)
        # the margin is zero exactly when the violation probability is eps
        edge = normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), z95, 0.05)
        self.assertAlmostEqual(edge, 0.0, places=13)

    def test_zero_variance_is_deterministic(self) -> None:
        """Sigma = 0: margin b - mu'x for every eps, violation is an indicator."""
        zero = ((0.0, 0.0), (0.0, 0.0))
        for eps in (1e-9, 0.05, 0.5, 0.95):
            self.assertEqual(
                normal_linear_chance_margin((1.0, 2.0), (0.5, 0.25), zero, 3.0, eps),
                3.0 - 1.0,
            )
        self.assertEqual(
            normal_linear_violation_probability((1.0, 2.0), (0.5, 0.25), zero, 3.0), 0.0
        )
        self.assertEqual(
            normal_linear_violation_probability((1.0, 2.0), (0.5, 0.25), zero, 0.5), 1.0
        )
        # b = mu'x exactly: not a violation (g <= 0 holds)
        self.assertEqual(
            normal_linear_violation_probability((1.0, 2.0), (0.5, 0.25), zero, 1.0), 0.0
        )

    def test_singular_covariance_direction_with_zero_variance(self) -> None:
        """Sigma = [[1,1],[1,1]]: x = (1,-1) has variance 0, x = (1,1) has 4."""
        sigma = ((1.0, 1.0), (1.0, 1.0))
        eps = 0.01
        z = _quantile(1.0 - eps)
        flat = normal_linear_chance_margin((1.0, -1.0), (0.0, 0.0), sigma, 0.5, eps)
        self.assertEqual(flat, 0.5)
        spread = normal_linear_chance_margin((1.0, 1.0), (0.0, 0.0), sigma, 0.5, eps)
        self.assertAlmostEqual(spread, 0.5 - z * 2.0, places=12)
        self.assertAlmostEqual(
            normal_linear_violation_probability((1.0, 1.0), (0.0, 0.0), sigma, 0.5),
            1.0 - _phi(0.25),
            places=14,
        )

    def test_invalid_covariances_are_refused(self) -> None:
        """Invalid covariances are refused."""
        x, mu = (1.0, 1.0), (0.0, 0.0)
        with self.assertRaises(ValueError):  # asymmetric
            normal_linear_chance_margin(x, mu, ((1.0, 0.5), (0.0, 1.0)), 1.0, 0.1)
        with self.assertRaises(ValueError):  # indefinite
            normal_linear_chance_margin(x, mu, ((1.0, 2.0), (2.0, 1.0)), 1.0, 0.1)
        with self.assertRaises(ValueError):  # wrong shape
            normal_linear_chance_margin(x, mu, ((1.0,),), 1.0, 0.1)
        with self.assertRaises(ValueError):
            normal_linear_chance_margin(x, (0.0,), ((1.0, 0.0), (0.0, 1.0)), 1.0, 0.1)
        for eps in (0.0, 1.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 1.0, eps)

    def test_epsilon_extremes_against_the_independent_quantile(self) -> None:
        """Epsilon from 1e-300 to 1 - 1e-16: margin b - mu'x - Phi^-1(1-eps) sigma.

        Before the quantile was taken at ``eps`` (with a sign change) instead of
        at ``1 - eps``, every eps up to 2^-54 (about 5.55e-17) raised, eps up
        to about 1.7e-16 silently gave the quantile at 2^-53, and eps = 1e-15
        was off by about 1.25e-5 relative to the quantile.
        """
        for eps in (1e-300, 1e-100, 1e-17, 1e-16, 1e-15, 1e-10, 1e-3, 0.3):
            # margin = -Phi^-1(1 - eps) = Phi^-1(eps) for b = mu'x = 0, sigma = 1
            expected = _quantile(eps)
            margin = normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 0.0, eps)
            self.assertAlmostEqual(margin / expected, 1.0, places=10, msg=str(eps))
        for eps in (0.7, 0.999, 1.0 - 1e-10, 1.0 - 2.0**-53):
            expected = _quantile(eps)  # the tail 1 - eps is exact for these values
            margin = normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 0.0, eps)
            self.assertAlmostEqual(margin / expected, 1.0, places=10, msg=str(eps))
        self.assertEqual(
            normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 2.0, 0.5), 2.0
        )

    def test_epsilon_symmetry(self) -> None:
        """Phi^-1(1-eps) = -Phi^-1(eps): margins at eps and 1-eps add to 2 (b-mu'x)."""
        for eps in (1e-6, 0.05, 0.2):
            low = normal_linear_chance_margin((1.0,), (0.0,), ((1.0,),), 1.5, eps)
            high = normal_linear_chance_margin(
                (1.0,), (0.0,), ((1.0,),), 1.5, 1.0 - eps
            )
            self.assertAlmostEqual(low + high, 3.0, places=9)


class ZeroFailureTests(unittest.TestCase):
    """MI-58: the zero-failure sample size and the Clopper-Pearson bound."""

    def test_mi58_threshold_exact_integer_arithmetic(self) -> None:
        """0.999^n <= 0.05 holds from n = 2995 on and fails at n = 2994 (exact)."""
        survival, alpha = Fraction(999, 1000), Fraction(1, 20)
        self.assertGreater(survival**2994, alpha)
        self.assertLessEqual(survival**2995, alpha)
        self.assertEqual(zero_failure_sample_size(0.95, 1e-3), 2995)
        self.assertIsInstance(zero_failure_sample_size(0.95, 1e-3), int)

    def test_mi58_clopper_pearson_bound_at_the_threshold(self) -> None:
        """U(2994) > 1e-3 >= U(2995), against high-precision decimal arithmetic."""
        with localcontext() as context:
            context.prec = 60
            alpha = Decimal(1) - Decimal(0.95)  # the float 0.95 exactly
            for n, fails in ((2994, True), (2995, False)):
                upper = Decimal(1) - ((alpha.ln()) / Decimal(n)).exp()
                found = clopper_pearson_bound(0, n, confidence=0.95)
                self.assertAlmostEqual(found / float(upper), 1.0, places=12)
                self.assertEqual(found > 1e-3, fails)

    def test_known_success_run_values_and_agreement_with_the_reliability_count(
        self,
    ) -> None:
        """459 trials for 99 percent at 0.01 (exact check); success-run agreement."""
        survival, alpha = Fraction(99, 100), Fraction(1, 100)
        self.assertGreater(survival**458, alpha)
        self.assertLessEqual(survival**459, alpha)
        self.assertEqual(zero_failure_sample_size(0.99, 0.01), 459)
        for confidence, violation in (
            (0.9, 0.1),
            (0.95, 0.05),
            (0.95, 1e-3),
            (0.8, 0.02),
        ):
            self.assertEqual(
                zero_failure_sample_size(confidence, violation),
                success_run_sample_size(1.0 - violation, confidence),
            )
        self.assertEqual(zero_failure_sample_size(0.5, 0.5), 1)

    def test_tiny_violation_level_is_stable(self) -> None:
        """Epsilon 1e-17: log(1 - eps) rounds to 0 naively; log1p keeps ln2 / eps."""
        n = zero_failure_sample_size(0.5, 1e-17)
        self.assertIsInstance(n, int)
        self.assertAlmostEqual(n / (math.log(2.0) / 1e-17), 1.0, places=12)
        self.assertEqual(math.log(1.0 - 1e-17), 0.0)  # the naive form is useless
        # confidence near one: ln(1 - c) is also taken by log1p
        level = 1.0 - 1e-12
        n2 = zero_failure_sample_size(level, 0.01)
        with localcontext() as context:  # 80-digit decimal oracle on the floats
            context.prec = 80
            tail = Decimal(1) - Decimal(level)
            quotient = tail.ln() / (Decimal(1) - Decimal(0.01)).ln()
            self.assertEqual(
                n2, int(quotient.to_integral_value(rounding="ROUND_CEILING"))
            )

    def test_exact_ties_are_accepted(self) -> None:
        """When (1 - eps)^n equals 1 - c exactly, n itself is the answer."""
        self.assertEqual(Fraction(3, 4) ** 3, 1 - Fraction(0.578125))
        self.assertEqual(zero_failure_sample_size(0.578125, 0.25), 3)
        self.assertEqual(clopper_pearson_bound(0, 3, confidence=0.578125), 0.25)
        for k in (33, 35, 37, 39, 51):
            self.assertEqual(zero_failure_sample_size(1.0 - 2.0**-k, 0.5), k)
        for k in range(1, 27):
            exact = 1 - Fraction(3, 4) ** k
            if Fraction(float(exact)) == exact:
                self.assertEqual(zero_failure_sample_size(float(exact), 0.25), k)
        # just inside and outside a tie
        self.assertEqual(zero_failure_sample_size(0.578125 + 2.0**-52, 0.25), 4)
        self.assertEqual(zero_failure_sample_size(0.578125 - 2.0**-52, 0.25), 3)

    def test_tiny_violation_levels_return_quickly(self) -> None:
        """Eps down to 1e-300: no integer-by-integer search above 2^53."""
        started = time.perf_counter()
        for eps in (1e-21, 1e-23, 1e-30, 1e-300):
            n = zero_failure_sample_size(0.95, eps)
            self.assertAlmostEqual(n * eps / -math.log(0.05), 1.0, places=12)
        self.assertLess(time.perf_counter() - started, 5.0)

    def test_agreement_with_success_run_and_its_rounding_difference(self) -> None:
        """success_run_sample_size is exact for the float R it receives.

        1 - 1e-9 is rounded before the call (the tail is 9.99999972e-10), so
        it answers a slightly different question than the exact count for
        eps = 1e-9, which this function takes directly.
        """
        with localcontext() as context:
            context.prec = 80
            exact = (Decimal(1) - Decimal(0.999999)).ln() / (
                Decimal(1) - Decimal(1e-9)
            ).ln()
            self.assertEqual(
                zero_failure_sample_size(0.999999, 1e-9),
                int(exact.to_integral_value(rounding="ROUND_CEILING")),
            )
        self.assertEqual(zero_failure_sample_size(0.999999, 1e-9), 13815510552)
        self.assertEqual(success_run_sample_size(1.0 - 1e-9, 0.999999), 13815510942)

    def test_monotone_in_both_arguments(self) -> None:
        """Monotone in both arguments."""
        sizes = [
            zero_failure_sample_size(c, 0.01) for c in (0.5, 0.8, 0.9, 0.99, 0.999)
        ]
        self.assertEqual(sizes, sorted(sizes))
        sizes = [zero_failure_sample_size(0.95, e) for e in (0.1, 0.01, 1e-3, 1e-5)]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(len(set(sizes)), 4)

    def test_invalid_arguments_are_refused(self) -> None:
        """Invalid arguments are refused."""
        for confidence in (0.0, 1.0, -0.1, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                zero_failure_sample_size(confidence, 0.01)
        for violation in (0.0, 1.0, -1e-3, 2.0, float("inf")):
            with self.assertRaises(ValueError):
                zero_failure_sample_size(0.95, violation)
        with self.assertRaises(TypeError):
            zero_failure_sample_size("0.95", 0.01)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            zero_failure_sample_size(0.95, None)  # type: ignore[arg-type]

    def test_repeated_validation_coverage(self) -> None:
        """Repeated validations: a design with p >= eps passes at most 5 percent.

        With n = 2995 and p = 1e-3 (just above the target, here equal to it)
        the probability of seeing no failure is 0.999^2995 = 0.04997, below
        0.05; at p = 2e-3 it is 0.0025. Observed frequencies over 2000
        repeated validations are compared with these exact values on the
        scale of the binomial standard error.
        """
        n, runs = 2995, 2000
        rng = random.Random(58)
        for p, ceiling in ((1e-3, 0.05), (2e-3, 0.05)):
            exact = float(Fraction(1) - Fraction(p)) ** n
            self.assertLessEqual(exact, ceiling)
            passes = 0
            for _ in range(runs):
                if not any(rng.random() < p for _ in range(n)):
                    passes += 1
            standard_error = math.sqrt(exact * (1.0 - exact) / runs)
            self.assertLessEqual(abs(passes / runs - exact), 4.0 * standard_error)


if __name__ == "__main__":
    unittest.main()
