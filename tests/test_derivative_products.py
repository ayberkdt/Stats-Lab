"""Tests for the derivative products and the strict kink policy (AF-04, ADR-0343).

Expected values come from exact ``fractions.Fraction`` arithmetic on the
hand-derived Jacobians and Hessians written in this file, never from the
code under test. The function-valued checks (dot test, Hessian symmetry,
Taylor ladder) use closed-form derivatives recomputed here.
"""

from __future__ import annotations

import asyncio
import math
import pickle
import random
import sys
import threading
import unittest
from dataclasses import FrozenInstanceError
from fractions import Fraction as Q

from uncertis.numerics import (
    DerivativeProduct,
    Dual,
    NonDifferentiableError,
    admath,
    derivative,
    gradient,
    hessian,
    hessian_vector_product,
    jacobian_vector_product,
    reverse_gradient,
    strict_kinks,
    value_and_hvp,
    value_and_vjp,
    value_gradient_and_hessian,
)
from uncertis.numerics.autodiff._kink_policy import strict_kinks_active

# ---------------------------------------------------------------------------
# AF-04: F(x, y) = (x^2 + 3xy, exp(y) + x), f(x, y) = x^2 + 3xy + 2y^2
# ---------------------------------------------------------------------------


def af04_vector(p):
    """Return F(x, y) = (x^2 + 3 x y, exp(y) + x)."""
    x, y = p
    return (x * x + 3.0 * x * y, admath.exp(y) + x)


def af04_scalar(p):
    """Return f(x, y) = x^2 + 3 x y + 2 y^2."""
    x, y = p
    return x * x + 3.0 * x * y + 2.0 * y * y


def af04_jacobian(x, y):
    """Return the exact Jacobian at (x, y) with exp(0) = 1 (Fractions)."""
    assert y == 0
    return [[2 * x + 3 * y, 3 * x], [Q(1), Q(1)]]


def matvec(matrix, vector):
    """Return matrix @ vector in exact arithmetic."""
    return [sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix]


def exact(values):
    """Return a tuple of Fractions for floats that are exact binary values."""
    return tuple(Q(v) for v in values)


def dot(a, b):
    """Return the inner product of two equal-length sequences."""
    return sum(x * y for x, y in zip(a, b, strict=True))


class Af04ExactTests(unittest.TestCase):
    """AF-04: exact values of F, J, Jv, J'w, the dot identity, gradient and Hv."""

    def setUp(self):
        """Fix the point and directions of the fixture."""
        self.point = (2.0, 0.0)
        self.v = (1.0, -2.0)
        self.w = (3.0, 4.0)

    def test_af_04_jacobian_vector_product(self):
        """J v = (-8, -1) and F = (4, 3), equal to the exact matrix product."""
        result = jacobian_vector_product(af04_vector, self.point, self.v)
        jac = af04_jacobian(Q(2), Q(0))
        self.assertEqual(jac, [[4, 6], [1, 1]])
        self.assertEqual(exact(result.product), tuple(matvec(jac, [Q(1), Q(-2)])))
        self.assertEqual(result.product, (-8.0, -1.0))
        self.assertEqual(result.value, (4.0, 3.0))
        self.assertEqual(result.kind, "jvp")
        self.assertEqual(result.function_evaluations, 1)
        self.assertEqual(result.backward_sweeps, 0)

    def test_af_04_vector_jacobian_product(self):
        """J' w = (16, 22) and F = (4, 3) from one recording and one sweep."""
        result = value_and_vjp(af04_vector, self.point, self.w)
        jac = af04_jacobian(Q(2), Q(0))
        transpose = [[jac[0][0], jac[1][0]], [jac[0][1], jac[1][1]]]
        self.assertEqual(exact(result.product), tuple(matvec(transpose, [Q(3), Q(4)])))
        self.assertEqual(result.product, (16.0, 22.0))
        self.assertEqual(result.value, (4.0, 3.0))
        self.assertEqual(result.kind, "vjp")
        self.assertEqual((result.function_evaluations, result.backward_sweeps), (1, 1))

    def test_af_04_dot_identity_is_minus_28(self):
        """W' (J v) = v' (J' w) = -28 exactly."""
        forward = jacobian_vector_product(af04_vector, self.point, self.v).product
        backward = value_and_vjp(af04_vector, self.point, self.w).product
        self.assertEqual(dot(self.w, forward), -28.0)
        self.assertEqual(dot(self.v, backward), -28.0)
        # independent: 3 * (-8) + 4 * (-1) and 1 * 16 + (-2) * 22
        self.assertEqual(3 * -8 + 4 * -1, -28)
        self.assertEqual(1 * 16 - 2 * 22, -28)

    def test_af_04_gradient_and_hessian_vector_product(self):
        """Gradient (4, 6), Hessian [[2, 3], [3, 4]], H v = (-4, -5)."""
        hessian = [[Q(2), Q(3)], [Q(3), Q(4)]]
        x, y = Q(2), Q(0)
        self.assertEqual((2 * x + 3 * y, 3 * x + 4 * y), (4, 6))
        self.assertEqual(matvec(hessian, [Q(1), Q(-2)]), [-4, -5])
        self.assertEqual(reverse_gradient(af04_scalar, self.point), (4.0, 6.0))
        self.assertEqual(gradient(af04_scalar, self.point), (4.0, 6.0))
        result = value_and_hvp(af04_scalar, self.point, self.v)
        self.assertEqual(result.product, (-4.0, -5.0))
        self.assertEqual(result.value, 4.0)
        self.assertEqual(result.kind, "hvp")
        self.assertEqual((result.function_evaluations, result.backward_sweeps), (1, 1))
        # the wrapper does not change the product of the unchanged driver
        self.assertEqual(
            result.product, hessian_vector_product(af04_scalar, self.point, self.v)
        )


# ---------------------------------------------------------------------------
# Nonlinear checks with closed-form derivatives
# ---------------------------------------------------------------------------


def nonlinear_vector(p):
    """Return a map R^4 -> R^3 with products, exp, sin and log."""
    x0, x1, x2, x3 = p
    return (
        admath.sin(x0) * x1 + admath.exp(x2 * x3),
        x0 * x1 * x2 - admath.log(1.0 + x3 * x3),
        x0 * x0 + x1 * x3,
    )


def nonlinear_jacobian(p):
    """Return the closed-form Jacobian of ``nonlinear_vector``."""
    x0, x1, x2, x3 = p
    e = math.exp(x2 * x3)
    return [
        [math.cos(x0) * x1, math.sin(x0), x3 * e, x2 * e],
        [x1 * x2, x0 * x2, x0 * x1, -2.0 * x3 / (1.0 + x3 * x3)],
        [2.0 * x0, x3, 0.0, x1],
    ]


def nonlinear_scalar(p):
    """Return a smooth scalar function of R^3."""
    x0, x1, x2 = p
    return admath.exp(x0 * x1) + admath.log(1.0 + x2 * x2) * x0 + x1**3 * x2


def nonlinear_gradient_hessian(p):
    """Return the closed-form gradient and Hessian of ``nonlinear_scalar``."""
    x0, x1, x2 = p
    e = math.exp(x0 * x1)
    s = 1.0 + x2 * x2
    gradient_ = [
        x1 * e + math.log(s),
        x0 * e + 3.0 * x1 * x1 * x2,
        2.0 * x0 * x2 / s + x1**3,
    ]
    hessian_ = [
        [x1 * x1 * e, e + x0 * x1 * e, 2.0 * x2 / s],
        [e + x0 * x1 * e, x0 * x0 * e + 6.0 * x1 * x2, 3.0 * x1 * x1],
        [2.0 * x2 / s, 3.0 * x1 * x1, 2.0 * x0 * (1.0 - x2 * x2) / (s * s)],
    ]
    return gradient_, hessian_


def float_matvec(matrix, vector):
    """Return matrix @ vector in floats."""
    return [
        math.fsum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix
    ]


class NonlinearProductTests(unittest.TestCase):
    """Closed-form agreement, the dot test, and Hessian symmetry."""

    def test_products_match_closed_form_jacobian(self):
        """J v and J' w equal the hand-derived Jacobian products."""
        rng = random.Random(20261204)
        for _ in range(5):
            p = [rng.uniform(-1.0, 1.0) for _ in range(4)]
            v = [rng.uniform(-1.0, 1.0) for _ in range(4)]
            w = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            jac = nonlinear_jacobian(p)
            jac_t = [list(col) for col in zip(*jac, strict=True)]
            jv = jacobian_vector_product(nonlinear_vector, p, v).product
            jtw = value_and_vjp(nonlinear_vector, p, w).product
            for got, want in zip(jv, float_matvec(jac, v), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-13)
            for got, want in zip(jtw, float_matvec(jac_t, w), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-13)

    def test_dot_test_on_random_vectors(self):
        """W' (J v) = v' (J' w) for random v, w, with J v forward and J' w reverse."""
        rng = random.Random(7)
        for _ in range(20):
            p = [rng.uniform(-1.5, 1.5) for _ in range(4)]
            v = [rng.uniform(-2.0, 2.0) for _ in range(4)]
            w = [rng.uniform(-2.0, 2.0) for _ in range(3)]
            jv = jacobian_vector_product(nonlinear_vector, p, v).product
            jtw = value_and_vjp(nonlinear_vector, p, w).product
            left = math.fsum(a * b for a, b in zip(w, jv, strict=True))
            right = math.fsum(a * b for a, b in zip(v, jtw, strict=True))
            scale = math.fsum(abs(a * b) for a, b in zip(w, jv, strict=True)) + 1e-300
            self.assertLessEqual(abs(left - right), 1e-13 * scale + 1e-14)

    def test_value_is_the_function_value(self):
        """The recorded value equals the plain-float evaluation."""
        p = [0.3, -0.7, 0.2, 0.9]
        plain = nonlinear_vector(tuple(p))
        for result in (
            jacobian_vector_product(nonlinear_vector, p, [0.0] * 4),
            value_and_vjp(nonlinear_vector, p, [0.0] * 3),
        ):
            for got, want in zip(result.value, plain, strict=True):
                self.assertAlmostEqual(got, want, delta=1e-15)

    def test_hessian_vector_product_matches_closed_form_and_is_symmetric(self):
        """H v equals the closed form and u' (H v) = v' (H u)."""
        rng = random.Random(11)
        for _ in range(10):
            p = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            u = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            v = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            _, hess = nonlinear_gradient_hessian(p)
            hv = value_and_hvp(nonlinear_scalar, p, v).product
            hu = value_and_hvp(nonlinear_scalar, p, u).product
            for got, want in zip(hv, float_matvec(hess, v), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-12)
            left = math.fsum(a * b for a, b in zip(u, hv, strict=True))
            right = math.fsum(a * b for a, b in zip(v, hu, strict=True))
            self.assertAlmostEqual(left, right, delta=1e-12)


class TaylorLadderTests(unittest.TestCase):
    """The remainder of the first-order Taylor model scales like h^2."""

    @staticmethod
    def slope(steps, errors):
        """Return the least-squares slope of log(error) on log(step)."""
        xs = [math.log(h) for h in steps]
        ys = [math.log(e) for e in errors]
        mx, my = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
        num = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True))
        den = math.fsum((a - mx) ** 2 for a in xs)
        return num / den

    def test_directional_remainder_is_second_order(self):
        """||F(x+hv) - F(x) - h J v|| has slope 2 over 1e-1 .. 1e-4."""
        p = [0.4, -0.3, 0.6, 0.5]
        v = [0.7, 0.2, -0.5, 0.4]
        base = nonlinear_vector(tuple(p))
        jv = jacobian_vector_product(nonlinear_vector, p, v).product
        # The roundoff floor of the remainder is about 1e-16; the remainder at
        # h = 1e-4 is about 1e-9, so the ladder stays above it. Below 1e-5 the
        # cancellation in F(x+hv) - F(x) would flatten the slope, so it is not
        # used.
        steps = [10.0 ** (-1.0 - 0.25 * k) for k in range(13)]  # 1e-1 .. 1e-4
        errors = []
        for h in steps:
            moved = nonlinear_vector(
                tuple(a + h * b for a, b in zip(p, v, strict=True))
            )
            residual = [m - b - h * j for m, b, j in zip(moved, base, jv, strict=True)]
            errors.append(math.sqrt(math.fsum(r * r for r in residual)))
        self.assertGreater(min(errors), 1e-12)
        slope = self.slope(steps, errors)
        self.assertGreaterEqual(slope, 1.8)
        self.assertLessEqual(slope, 2.2)

    def test_scalar_second_order_remainder_is_third_order(self):
        """f(x+hv) - f(x) - h g'v - h^2/2 v'Hv has slope 3 using the HVP."""
        p = [0.4, -0.3, 0.6]
        v = [0.5, 0.3, -0.4]
        base = nonlinear_scalar(tuple(p))
        grad, _ = nonlinear_gradient_hessian(p)
        directional = math.fsum(a * b for a, b in zip(grad, v, strict=True))
        hv = value_and_hvp(nonlinear_scalar, p, v).product
        curvature = math.fsum(a * b for a, b in zip(v, hv, strict=True))
        steps = [10.0 ** (-1.0 - 0.2 * k) for k in range(11)]  # 1e-1 .. 1e-3
        errors = []
        for h in steps:
            moved = nonlinear_scalar(
                tuple(a + h * b for a, b in zip(p, v, strict=True))
            )
            errors.append(abs(moved - base - h * directional - 0.5 * h * h * curvature))
        self.assertGreater(min(errors), 1e-14)
        slope = self.slope(steps, errors)
        self.assertGreaterEqual(slope, 2.8)
        self.assertLessEqual(slope, 3.2)


# ---------------------------------------------------------------------------
# Strict kink policy
# ---------------------------------------------------------------------------


def abs_at_zero(p):
    """Return |x0| + x1^2, a function with a kink at x0 = 0."""
    return abs(p[0]) + p[1] * p[1]


def hypot_at_origin(p):
    """Return hypot(x0, x1), a function with a kink at the origin."""
    return admath.hypot(p[0], p[1])


class StrictKinkTests(unittest.TestCase):
    """abs and hypot at a kink: convention 0 by default, an error when strict."""

    def test_default_keeps_the_convention_in_both_modes(self):
        """Outside the context abs(0) and hypot(0, 0) have derivative 0."""
        self.assertFalse(strict_kinks_active())
        self.assertEqual(derivative(abs, 0.0), 0.0)
        self.assertEqual(gradient(abs_at_zero, (0.0, 3.0)), (0.0, 6.0))
        self.assertEqual(reverse_gradient(abs_at_zero, (0.0, 3.0)), (0.0, 6.0))
        self.assertEqual(gradient(hypot_at_origin, (0.0, 0.0)), (0.0, 0.0))
        self.assertEqual(reverse_gradient(hypot_at_origin, (0.0, 0.0)), (0.0, 0.0))
        self.assertEqual(
            jacobian_vector_product(lambda p: (abs(p[0]),), (0.0,), (1.0,)).product,
            (0.0,),
        )
        self.assertEqual(
            value_and_hvp(abs_at_zero, (0.0, 3.0), (1.0, 1.0)).product, (0.0, 2.0)
        )

    def test_strict_raises_in_forward_and_reverse_mode(self):
        """Every driver refuses abs(0) and hypot(0, 0) inside the context."""
        with strict_kinks():
            self.assertTrue(strict_kinks_active())
            with self.assertRaises(NonDifferentiableError):
                derivative(abs, 0.0)
            with self.assertRaises(NonDifferentiableError):
                gradient(abs_at_zero, (0.0, 3.0))
            with self.assertRaises(NonDifferentiableError):
                reverse_gradient(abs_at_zero, (0.0, 3.0))
            with self.assertRaises(NonDifferentiableError):
                gradient(hypot_at_origin, (0.0, 0.0))
            with self.assertRaises(NonDifferentiableError):
                reverse_gradient(hypot_at_origin, (0.0, 0.0))
            with self.assertRaises(NonDifferentiableError):
                jacobian_vector_product(lambda p: (abs(p[0]),), (0.0,), (1.0,))
            with self.assertRaises(NonDifferentiableError):
                value_and_vjp(lambda p: (abs(p[0]),), (0.0,), (1.0,))
            with self.assertRaises(NonDifferentiableError):
                value_and_hvp(abs_at_zero, (0.0, 3.0), (1.0, 1.0))
            with self.assertRaises(NonDifferentiableError) as caught:
                admath.fabs(Dual(0.0, (1.0,)))
            self.assertIn("kink", str(caught.exception))
            self.assertIsInstance(caught.exception, ValueError)
        self.assertFalse(strict_kinks_active())

    def test_strict_changes_nothing_away_from_a_kink(self):
        """Away from the kink the results are identical inside and outside."""
        p = (0.5, -2.0)
        outside = (
            gradient(abs_at_zero, p),
            reverse_gradient(abs_at_zero, p),
            gradient(hypot_at_origin, p),
            value_and_hvp(abs_at_zero, p, (1.0, 2.0)).product,
        )
        with strict_kinks():
            inside = (
                gradient(abs_at_zero, p),
                reverse_gradient(abs_at_zero, p),
                gradient(hypot_at_origin, p),
                value_and_hvp(abs_at_zero, p, (1.0, 2.0)).product,
            )
        self.assertEqual(inside, outside)
        self.assertEqual(outside[0], (1.0, -4.0))

    def test_context_is_restored_after_an_exception_and_nests(self):
        """The previous policy returns after an error, also for nested blocks."""
        with self.assertRaises(RuntimeError):
            with strict_kinks():
                raise RuntimeError("boom")
        self.assertFalse(strict_kinks_active())
        self.assertEqual(derivative(abs, 0.0), 0.0)
        with strict_kinks():
            with strict_kinks():
                self.assertTrue(strict_kinks_active())
            self.assertTrue(strict_kinks_active())
            with self.assertRaises(NonDifferentiableError):
                derivative(abs, 0.0)
        self.assertFalse(strict_kinks_active())
        with strict_kinks():
            with self.assertRaises(NonDifferentiableError):
                derivative(abs, 0.0)
        self.assertEqual(derivative(abs, 0.0), 0.0)

    def test_policy_does_not_leak_to_another_thread(self):
        """A thread running while this one is strict still sees the default."""
        entered = threading.Event()
        finished = threading.Event()
        seen = {}

        def worker():
            """Evaluate abs(0) in both modes while the main thread is strict.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            entered.wait(10)
            seen["active"] = strict_kinks_active()
            seen["forward"] = derivative(abs, 0.0)
            seen["reverse"] = reverse_gradient(lambda p: abs(p[0]), (0.0,))
            finished.set()

        thread = threading.Thread(target=worker)
        thread.start()
        with strict_kinks():
            entered.set()
            self.assertTrue(finished.wait(10))
            with self.assertRaises(NonDifferentiableError):
                derivative(abs, 0.0)
        thread.join(10)
        self.assertEqual(seen, {"active": False, "forward": 0.0, "reverse": (0.0,)})

    def test_policy_set_in_another_thread_does_not_reach_this_one(self):
        """Strictness entered in a worker is invisible to the main thread."""
        inside = threading.Event()
        release = threading.Event()
        flags = {}

        def worker():
            """Hold the strict policy open until released.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            with strict_kinks():
                flags["worker"] = strict_kinks_active()
                inside.set()
                release.wait(10)

        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(inside.wait(10))
        self.assertFalse(strict_kinks_active())
        self.assertEqual(derivative(abs, 0.0), 0.0)
        release.set()
        thread.join(10)
        self.assertTrue(flags["worker"])

    def test_existing_error_class_is_reused(self):
        """The raised class is the public NonDifferentiableError of reverse mode."""
        from uncertis.numerics.autodiff import reverse as reverse_autodiff

        self.assertIs(NonDifferentiableError, reverse_autodiff.NonDifferentiableError)
        self.assertEqual(
            NonDifferentiableError.__module__, "uncertis.numerics.autodiff.reverse"
        )


# ---------------------------------------------------------------------------
# Large analogue: one pass, counted evaluations
# ---------------------------------------------------------------------------


class LargeAnalogueTests(unittest.TestCase):
    """n = 1000: one function call and one tangent for a JVP, counted."""

    n = 1000

    def vector(self, counter, tangent_lengths=None):
        """Return F_i = x_i x_{i+1} + sin(x_i) wrapped to count its calls."""
        n = self.n

        def function(p):
            """Count the call and evaluate the cyclic map.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            counter.append(1)
            if tangent_lengths is not None:
                tangent_lengths.extend(len(s.tangent) for s in p)
            return tuple(p[i] * p[(i + 1) % n] + admath.sin(p[i]) for i in range(n))

        return function

    def test_jvp_makes_one_pass_with_one_tangent(self):
        """One call; each seed carries one tangent entry, so n entries, not n*n."""
        rng = random.Random(3)
        x = [rng.uniform(-1.0, 1.0) for _ in range(self.n)]
        v = [rng.uniform(-1.0, 1.0) for _ in range(self.n)]
        calls, lengths = [], []
        result = jacobian_vector_product(self.vector(calls, lengths), x, v)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.function_evaluations, 1)
        self.assertEqual(lengths, [1] * self.n)  # sum n; a Jacobian needs n * n
        n = self.n
        for i in (0, 1, 499, n - 1):
            j = (i + 1) % n
            want = v[i] * x[j] + x[i] * v[j] + math.cos(x[i]) * v[i]
            self.assertAlmostEqual(result.product[i], want, delta=1e-13)

    def test_vjp_and_hvp_make_one_call_and_one_sweep(self):
        """One call and one sweep each; products match the closed form."""
        n = self.n
        rng = random.Random(5)
        x = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        w = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        calls = []
        vjp = value_and_vjp(self.vector(calls), x, w)
        self.assertEqual(
            (len(calls), vjp.function_evaluations, vjp.backward_sweeps), (1, 1, 1)
        )
        for k in (0, 7, n - 1):
            # column k of J: dF_k/dx_k = x_{k+1} + cos x_k, dF_{k-1}/dx_k = x_{k-1}
            want = w[k] * (x[(k + 1) % n] + math.cos(x[k])) + w[k - 1] * x[k - 1]
            self.assertAlmostEqual(vjp.product[k], want, delta=1e-13)

        hvp_calls = []

        def energy(p):
            """Return sum x_i^4/4 + x_i x_{i+1}, counting calls.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            hvp_calls.append(1)
            return sum((p[i] ** 4) * 0.25 + p[i] * p[(i + 1) % n] for i in range(n))

        v = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        hvp = value_and_hvp(energy, x, v)
        self.assertEqual(len(hvp_calls), 1)
        self.assertEqual((hvp.function_evaluations, hvp.backward_sweeps), (1, 1))
        for k in (0, 3, n - 1):
            want = 3.0 * x[k] ** 2 * v[k] + v[(k + 1) % n] + v[k - 1]
            self.assertAlmostEqual(hvp.product[k], want, delta=1e-12)


class RecordAndShapeTests(unittest.TestCase):
    """The record is immutable and bad shapes are refused."""

    def test_record_is_frozen_and_validates_kind(self):
        """Fields cannot be reassigned; an unknown kind is refused."""
        result = jacobian_vector_product(af04_vector, (2.0, 0.0), (1.0, -2.0))
        self.assertIsInstance(result, DerivativeProduct)
        with self.assertRaises(FrozenInstanceError):
            result.kind = "vjp"
        with self.assertRaises(ValueError):
            DerivativeProduct("jacobian", "m", 0.0, (), 1, 0)

    def test_shape_and_value_errors(self):
        """Wrong lengths, non-finite entries and non-sequences are refused."""
        with self.assertRaises(ValueError):
            jacobian_vector_product(af04_vector, (2.0, 0.0), (1.0,))
        with self.assertRaises(ValueError):
            jacobian_vector_product(af04_vector, (2.0, 0.0), (1.0, math.nan))
        with self.assertRaises(ValueError):
            value_and_vjp(af04_vector, (2.0, 0.0), (1.0,))
        with self.assertRaises(ValueError):
            value_and_vjp(af04_vector, (2.0, 0.0), (1.0, math.inf))
        with self.assertRaises(TypeError):
            value_and_vjp(af04_vector, (2.0, 0.0), "ab")
        with self.assertRaises(ValueError):
            value_and_hvp(af04_scalar, (2.0, 0.0), (1.0,))
        with self.assertRaises(TypeError):
            jacobian_vector_product(af04_scalar, (2.0, 0.0), (1.0, 1.0))

    def test_constant_outputs_have_zero_product(self):
        """An output that does not depend on x has value and zero product."""
        result = jacobian_vector_product(lambda p: (5.0, p[0]), (1.0,), (3.0,))
        self.assertEqual(result.value, (5.0, 1.0))
        self.assertEqual(result.product, (0.0, 3.0))
        result = value_and_vjp(lambda p: (5.0, p[0]), (1.0,), (2.0, 3.0))
        self.assertEqual(result.value, (5.0, 1.0))
        self.assertEqual(result.product, (3.0,))


class ReviewFixTests(unittest.TestCase):
    """NaN is not a kink, sweeps are counted, contexts follow ContextVar rules."""

    def test_nan_is_not_a_kink_in_strict_mode(self):
        """Abs of NaN gives the same result inside and outside strict mode."""
        nan = math.nan

        def forward():
            """Return value and tangent of abs of a NaN dual.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            result = abs(Dual(nan, (1.0,)))
            return repr(result.value), result.tangent

        def reverse():
            """Return the reverse gradient of abs of a NaN product.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            return repr(reverse_gradient(lambda p: abs(p[0] * math.inf), (0.0,)))

        outside = (forward(), reverse())
        with strict_kinks():
            inside = (forward(), reverse())
        self.assertEqual(inside, outside)
        self.assertEqual(outside[0], ("nan", (0.0,)))

    def test_backward_sweeps_are_counted(self):
        """A constant scalar output makes no sweep; a variable output makes one."""
        constant = value_and_hvp(lambda p: 3.0, (1.0,), (1.0,))
        self.assertEqual(constant.value, 3.0)
        self.assertEqual(constant.product, (0.0,))
        self.assertEqual(constant.backward_sweeps, 0)
        self.assertEqual(constant.function_evaluations, 1)
        self.assertEqual(
            value_and_hvp(af04_scalar, (2.0, 0.0), (1.0, 1.0)).backward_sweeps, 1
        )
        # the vector-Jacobian driver always sweeps once, also for constants
        self.assertEqual(
            value_and_vjp(lambda p: (5.0,), (1.0,), (2.0,)).backward_sweeps, 1
        )

    def test_thread_started_inside_the_block_starts_with_the_default(self):
        """A new thread has an empty context unless the interpreter copies it."""
        if getattr(sys.flags, "thread_inherit_context", 0):
            self.skipTest("this interpreter copies the context into new threads")
        seen = []

        def worker():
            """Record the policy seen by a thread started inside the block.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            seen.append(strict_kinks_active())

        with strict_kinks():
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join(10)
        self.assertEqual(seen, [False])

    def test_asyncio_task_created_inside_the_block_inherits_it(self):
        """Documented ContextVar behaviour: a task copies the current context."""

        async def probe():
            """Return the policy seen inside a task.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            return strict_kinks_active()

        with strict_kinks():
            inherited = asyncio.run(probe())
        self.assertTrue(inherited)
        self.assertFalse(asyncio.run(probe()))

    def test_strict_mode_on_nested_forward_drivers(self):
        """Hessian and value_gradient_and_hessian refuse abs(0) when strict."""
        point = (0.0, 3.0)
        self.assertEqual(hessian(abs_at_zero, point), ((0.0, 0.0), (0.0, 2.0)))
        self.assertEqual(value_gradient_and_hessian(abs_at_zero, point)[1], (0.0, 6.0))
        with strict_kinks():
            with self.assertRaises(NonDifferentiableError):
                hessian(abs_at_zero, point)
            with self.assertRaises(NonDifferentiableError):
                value_gradient_and_hessian(abs_at_zero, point)
            with self.assertRaises(NonDifferentiableError):
                hessian(hypot_at_origin, (0.0, 0.0))

    def test_error_class_pickles_by_its_public_path(self):
        """The class and an instance round-trip through pickle."""
        self.assertIs(
            pickle.loads(pickle.dumps(NonDifferentiableError)), NonDifferentiableError
        )
        error = pickle.loads(pickle.dumps(NonDifferentiableError("kink")))
        self.assertIs(type(error), NonDifferentiableError)
        self.assertEqual(error.args, ("kink",))

    def test_hvp_seeds_carry_one_tangent_per_input(self):
        """Large case: every input of the HVP recording has a length-1 tangent."""
        n = 1000
        lengths = []

        def energy(p):
            """Record the tangent length of each input and return a sum of squares.

            References:
                [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

            """
            lengths.extend(len(v.value.tangent) for v in p)
            return sum(v * v for v in p)

        result = value_and_hvp(energy, [0.5] * n, [1.0] * n)
        self.assertEqual(lengths, [1] * n)
        self.assertEqual(result.product, (2.0,) * n)


if __name__ == "__main__":
    unittest.main()
