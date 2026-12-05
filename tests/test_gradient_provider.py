"""Tests for the gradient-provider protocol and its adapters (ADR-0373).

Expected values come from routes that do not use the code under test:

- the hand-derived gradient of a cubic polynomial, evaluated in exact
  ``fractions.Fraction`` arithmetic;
- the closed form of the discrete RK4 map for ``x' = -theta x`` (one step
  multiplies the state by ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24``,
  ``z = -theta h``), in ``Fraction``;
- the closed-form event time of a falling body, written in the test;
- stored ``float.hex`` literals of the legacy routes on a grid of ordinary
  points (values made only of ``+ - *``, which are correctly rounded
  everywhere), taken from ``value_and_gradient`` and ``reverse_gradient``
  before the adapters existed;
- a central difference rule written in this file.

An adapter must return exactly the numbers of the route it wraps, so those
checks use ``==`` on floats, not a tolerance.
"""

from __future__ import annotations

import math
import pickle
import unittest
from collections.abc import Sequence
from dataclasses import FrozenInstanceError
from fractions import Fraction as Q

from test_ode_event_adjoint import FALL_THETA, FALL_Y0, fall_event, fall_exact, fall_rhs

from uncertis.numerics import (
    GRADIENT_METHODS,
    ApproximateGradientError,
    AutodiffUnsupportedError,
    EvaluatorGradientProvider,
    ExactOnlyProvider,
    GradientComparison,
    GradientEvaluator,
    GradientProvider,
    GradientResult,
    NonDifferentiableError,
    ProductGradientProvider,
    Rk4AdjointProvider,
    Rk4EventAdjointProvider,
    admath,
    compare_gradients,
    jacobian_vector_product,
    rk4_adjoint_gradient,
    rk4_event_adjoint_gradient,
    value_and_gradient,
    value_and_vjp,
)

POINTS = [(0.1, 0.3, 0.7), (1.5, -2.25, 0.125), (-0.6, 0.9, 3.3)]

# value, forward gradient, reverse gradient of poly at POINTS, from the legacy
# routes (value_and_gradient, reverse_gradient) on the base commit.
POLY_LITERALS = [
    (
        "0x1.b9db22d0e5604p-1",
        ("0x1.eb851eb851eb8p-1", "-0x1.8f5c28f5c28f4p-2", "0x1.4000000000000p+1"),
        ("0x1.eb851eb851eb8p-1", "-0x1.8f5c28f5c28f4p-2", "0x1.4000000000000p+1"),
    ),
    (
        "-0x1.dc00000000000p+3",
        ("-0x1.b000000000000p+3", "0x1.a800000000000p+2", "0x1.6000000000000p+1"),
        ("-0x1.b000000000000p+3", "0x1.a800000000000p+2", "0x1.6000000000000p+1"),
    ),
    (
        "0x1.18395810624ddp+4",
        ("0x1.9eb851eb851ecp+0", "-0x1.2f5c28f5c28f6p+2", "0x1.8999999999999p+3"),
        ("0x1.9eb851eb851ecp+0", "-0x1.2f5c28f5c28f5p+2", "0x1.8999999999999p+3"),
    ),
]


def poly(p: Sequence[float]) -> float:
    """Return ``x^2 y + 3 x y + 2 z^2 - y z`` (operators only).

    References:
        [EQ-AD-DUAL-001].

    """
    return p[0] * p[0] * p[1] + 3.0 * p[0] * p[1] + 2.0 * p[2] * p[2] - p[1] * p[2]


def poly_gradient(p: Sequence[float]) -> tuple[float, ...]:
    """Return the hand-derived gradient ``(2xy + 3y, x^2 + 3x - z, 4z - y)``.

    References:
        [EQ-AD-DUAL-001].

    """
    x, y, z = p
    return (2.0 * x * y + 3.0 * y, x * x + 3.0 * x - z, 4.0 * z - y)


def exact_poly(p: Sequence[float]) -> tuple[Q, tuple[Q, Q, Q]]:
    """Return the value and gradient of ``poly`` in exact rational arithmetic.

    References:
        [EQ-AD-DUAL-001].

    """
    x, y, z = (Q(v) for v in p)
    return (
        x * x * y + 3 * x * y + 2 * z * z - y * z,
        (2 * x * y + 3 * y, x * x + 3 * x - z, 4 * z - y),
    )


def central(function: object, x: tuple[float, ...]) -> list[float]:
    """Return the central-difference gradient with step ``1e-5`` (2 d calls).

    References:
        [EQ-OPT-FD-001].

    """
    assert callable(function)
    h = 1e-5
    out = []
    for i in range(len(x)):
        up = list(x)
        down = list(x)
        up[i] += h
        down[i] -= h
        out.append((function(tuple(up)) - function(tuple(down))) / (2.0 * h))
    return out


def exp_float(p: Sequence[float]) -> float:
    """Return ``exp(x) y`` with ``math.exp`` (rejects dual numbers).

    References:
        [EQ-AD-DUAL-001].

    """
    return math.exp(p[0]) * p[1]


def exp_dual(p: Sequence[float]) -> float:
    """Return ``exp(x) y`` with ``admath.exp`` (supports duals).

    References:
        [EQ-AD-DUAL-001].

    """
    return admath.exp(p[0]) * p[1]  # type: ignore[no-any-return]


class Counted:
    """Count the calls of a function and pass the result through.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    def __init__(self, function: object) -> None:
        """Store the function.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.function = function
        self.calls = 0

    def __call__(self, x: object) -> object:
        """Count and call.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.calls += 1
        assert callable(self.function)
        return self.function(x)


class Hand:
    """A hand-written provider that returns a fixed result per call.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """

    route = "hand"

    def __init__(self, results: list[GradientResult]) -> None:
        """Store the results to return, in order.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        self.results = list(results)

    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return the next stored result.

        References:
            [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

        """
        return self.results.pop(0)


def result(
    value: float, gradient: tuple[float, ...] | None, **fields: object
) -> GradientResult:
    """Build a result with defaults for the unimportant fields.

    References:
        [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

    """
    base: dict[str, object] = {
        "method": "analytic",
        "exact": True,
        "step": None,
        "function_evaluations": 0,
        "backward_sweeps": 0,
        "requested": "analytic",
    }
    base.update(fields)
    return GradientResult(value=value, gradient=gradient, **base)  # type: ignore[arg-type]


class ProtocolTests(unittest.TestCase):
    """The protocol and the result record."""

    def test_adapters_satisfy_the_protocol(self) -> None:
        """Every adapter, and a hand-written class, is a GradientProvider."""
        adapters = [
            EvaluatorGradientProvider(poly, "forward"),
            ProductGradientProvider(poly),
            Rk4AdjointProvider(
                lambda t, x, th: [-th[0] * x[0]],
                [1.0],
                step=0.1,
                steps=2,
                terminal_cost=lambda x, th: x[0],
            ),
            Rk4EventAdjointProvider(
                fall_rhs, fall_event, lambda t, x, th: t, [1.0], step=0.1
            ),
            ExactOnlyProvider(EvaluatorGradientProvider(poly, "forward")),
            Hand([]),
        ]
        for adapter in adapters:
            self.assertIsInstance(adapter, GradientProvider)
            self.assertIsInstance(adapter.route, str)
        self.assertNotIsInstance(object(), GradientProvider)
        self.assertNotIsInstance(poly, GradientProvider)

    def test_result_is_frozen_and_validated(self) -> None:
        """Unknown method, an exact step, negative counts and bad steps fail."""
        good = result(1.0, (2.0,))
        with self.assertRaises(FrozenInstanceError):
            good.value = 3.0  # type: ignore[misc]
        self.assertEqual(
            GRADIENT_METHODS,
            ("forward", "reverse", "adjoint", "finite-difference", "analytic"),
        )
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), method="autodiff")
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), step=1e-5)
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), exact=False, step=-1.0)
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), exact=False, step=math.nan)
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), function_evaluations=-1)
        with self.assertRaises(TypeError):
            result(1.0, [2.0])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            result(1.0, (2.0,), method="finite-difference", exact=True)
        approx = result(1.0, (2.0,), method="finite-difference", exact=False, step=1e-5)
        self.assertEqual(approx.step, 1e-5)


class EvaluatorAdapterTests(unittest.TestCase):
    """The adapter of GradientEvaluator returns the evaluator's numbers."""

    def test_identical_to_the_evaluator_for_every_option(self) -> None:
        """Value and gradient equal those of a plain evaluator, bit for bit."""
        options = [
            ("auto", "forward", True),
            ("auto-reverse", "reverse", True),
            ("autodiff", "forward", True),
            ("forward", "forward", True),
            ("reverse", "reverse", True),
            ("finite-difference", "finite-difference", False),
            ("finite", "finite-difference", False),
            (poly_gradient, "analytic", True),
        ]
        for option, method, exact in options:
            for point in POINTS:
                plain = GradientEvaluator(poly, option, finite_difference=central)
                provider = EvaluatorGradientProvider(
                    poly, option, finite_difference=central, step=1e-5
                )
                value, grad = plain.value_and_gradient(point)
                got = provider.value_and_grad(point)
                self.assertEqual(got.value, value)
                self.assertEqual(got.gradient, grad)
                self.assertEqual(got.method, method)
                self.assertEqual(got.exact, exact)
                self.assertEqual(got.step, None if exact else 1e-5)
                self.assertEqual(got.requested, plain.requested)
                self.assertIsNone(got.fallback_reason)

    def test_stored_literals_of_the_legacy_routes(self) -> None:
        """Forward and reverse adapters reproduce the stored hex literals."""
        forward = EvaluatorGradientProvider(poly, "forward")
        reverse = EvaluatorGradientProvider(poly, "reverse")
        for point, (value, fwd, rev) in zip(POINTS, POLY_LITERALS, strict=True):
            a = forward.value_and_grad(point)
            b = reverse.value_and_grad(point)
            self.assertEqual(a.value.hex(), value)
            self.assertEqual(b.value.hex(), value)
            assert a.gradient is not None and b.gradient is not None
            self.assertEqual(tuple(g.hex() for g in a.gradient), fwd)
            self.assertEqual(tuple(g.hex() for g in b.gradient), rev)

    def test_against_the_analytic_gradient_in_exact_arithmetic(self) -> None:
        """Each exact route agrees with the Fraction gradient to 1e-14."""
        providers = [
            EvaluatorGradientProvider(poly, "forward"),
            EvaluatorGradientProvider(poly, "reverse"),
            ProductGradientProvider(poly, "reverse"),
            ProductGradientProvider(poly, "forward"),
        ]
        for point in POINTS:
            value, grad = exact_poly(point)
            for provider in providers:
                got = provider.value_and_grad(point)
                assert got.gradient is not None
                self.assertLessEqual(
                    abs(Q(got.value) - value), Q(1, 10**14) * max(1, abs(value))
                )
                for g, expected in zip(got.gradient, grad, strict=True):
                    self.assertLessEqual(
                        abs(Q(g) - expected), Q(1, 10**14) * max(1, abs(expected))
                    )

    def test_counts(self) -> None:
        """One evaluation for a mode, the difference calls for the rule."""
        forward = EvaluatorGradientProvider(poly, "forward").value_and_grad(POINTS[0])
        self.assertEqual(
            (forward.function_evaluations, forward.backward_sweeps), (1, 0)
        )
        reverse = EvaluatorGradientProvider(poly, "reverse").value_and_grad(POINTS[0])
        self.assertEqual(
            (reverse.function_evaluations, reverse.backward_sweeps), (1, 1)
        )
        finite = EvaluatorGradientProvider(
            poly, "finite-difference", finite_difference=central
        ).value_and_grad(POINTS[0])
        # one value evaluation plus 2 d = 6 calls of the rule
        self.assertEqual((finite.function_evaluations, finite.backward_sweeps), (7, 0))
        analytic = EvaluatorGradientProvider(poly, poly_gradient).value_and_grad(
            POINTS[0]
        )
        self.assertEqual(analytic.function_evaluations, 1)
        self.assertEqual(dict(analytic.counts), {"gradient_evaluations": 1})

    def test_non_finite_value_has_no_gradient_and_no_sweep(self) -> None:
        """A value of infinity returns ``None`` and no reverse sweep is made."""
        for option in ("forward", "reverse"):
            got = EvaluatorGradientProvider(
                lambda p: p[0] * math.inf, option
            ).value_and_grad([1.0, 2.0])
            self.assertEqual(got.value, math.inf)
            self.assertIsNone(got.gradient)
            self.assertEqual(got.backward_sweeps, 0)
            self.assertEqual(dict(got.counts), {"gradient_evaluations": 0})

    def test_fallback_is_reported_and_counted(self) -> None:
        """An ``auto`` evaluator that falls back reports method and reason."""
        provider = EvaluatorGradientProvider(
            exp_float, "auto", finite_difference=central, step=1e-5
        )
        point = (0.5, 2.0)
        first = provider.value_and_grad(point)
        self.assertEqual(first.method, "finite-difference")
        self.assertFalse(first.exact)
        self.assertEqual(first.step, 1e-5)
        self.assertEqual(first.requested, "auto")
        assert first.fallback_reason is not None
        self.assertTrue(first.fallback_reason.startswith("AutodiffUnsupportedError"))
        # one failed dual trial, one float value, 2 d = 4 calls of the rule
        self.assertEqual(first.function_evaluations, 6)
        second = provider.value_and_grad(point)
        self.assertEqual(second.function_evaluations, 5)
        self.assertEqual(second.fallback_reason, first.fallback_reason)
        assert first.gradient is not None
        expected = (math.exp(0.5) * 2.0, math.exp(0.5))
        for g, e in zip(first.gradient, expected, strict=True):
            self.assertLess(abs(g - e), 1e-8 * max(1.0, abs(e)))

    def test_errors_of_the_evaluator_propagate(self) -> None:
        """A forced mode on an unsupported function raises, as for the evaluator."""
        provider = EvaluatorGradientProvider(exp_float, "forward")
        with self.assertRaises(AutodiffUnsupportedError):
            provider.value_and_grad([0.5, 2.0])
        with self.assertRaises(TypeError):
            EvaluatorGradientProvider(3, "forward")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvaluatorGradientProvider(poly, "bogus")
        with self.assertRaises(ValueError):
            EvaluatorGradientProvider(poly, "auto")
        with self.assertRaises(ValueError):
            EvaluatorGradientProvider(poly, "forward", step=-1.0)
        with self.assertRaises(ValueError):
            EvaluatorGradientProvider(poly, lambda p: [1.0, 2.0]).value_and_grad(
                POINTS[0]
            )


class StrictPolicyTests(unittest.TestCase):
    """Exact-only refuses approximations and names route and reason."""

    def test_explicit_finite_difference_is_refused_at_construction(self) -> None:
        """The refusal names the route and says why."""
        for option in ("finite-difference", "finite"):
            with self.assertRaises(ApproximateGradientError) as caught:
                EvaluatorGradientProvider(
                    poly, option, finite_difference=central, exact_only=True
                )
            error = caught.exception
            self.assertIn(f"GradientEvaluator(option={option!r})", str(error))
            self.assertEqual(error.route, f"GradientEvaluator(option={option!r})")
            self.assertIn("approximate the derivative", error.reason)
            self.assertIsInstance(error, ValueError)

    def test_fallback_is_refused_before_the_difference_work(self) -> None:
        """A function that rejects duals under ``auto`` is refused, with its reason."""
        counter = Counted(exp_float)
        provider = EvaluatorGradientProvider(
            counter, "auto", finite_difference=central, exact_only=True
        )
        for _ in range(2):
            counter.calls = 0
            with self.assertRaises(ApproximateGradientError) as caught:
                provider.value_and_grad([0.5, 2.0])
            error = caught.exception
            self.assertEqual(error.route, "GradientEvaluator(option='auto')")
            self.assertIn("AutodiffUnsupportedError", error.reason)
            self.assertIn("auto", str(error))
            # the failed dual trial and the float value; no difference calls.
            # A refusal discards the evaluator, so the second request tries the
            # dual mode again and also makes exactly two calls.
            self.assertEqual(counter.calls, 2)

    def test_fallback_at_a_non_finite_value_is_refused_too(self) -> None:
        """The first fallback at an infinite value does no difference work."""

        def infinite(p: Sequence[float]) -> float:
            """Return ``exp(x) * inf`` (float-only, never finite).

            References:
                [EQ-AD-DUAL-001].

            """
            return math.exp(p[0]) * math.inf

        counter = Counted(infinite)
        provider = EvaluatorGradientProvider(
            counter, "auto", finite_difference=central, exact_only=True
        )
        with self.assertRaises(ApproximateGradientError) as caught:
            provider.value_and_grad([0.5])
        self.assertIn("AutodiffUnsupportedError", caught.exception.reason)
        self.assertEqual(counter.calls, 2)
        # without the flag the same request returns an inexact result, no gradient
        plain = EvaluatorGradientProvider(
            infinite, "auto", finite_difference=central
        ).value_and_grad([0.5])
        self.assertEqual(
            (plain.method, plain.exact, plain.gradient),
            ("finite-difference", False, None),
        )

    def test_a_refusal_is_per_request(self) -> None:
        """After a refusal a point where forward mode works is served."""

        def partly(p: Sequence[float]) -> object:
            """Return ``exp(x) y`` for ``x > 1`` (float-only), else ``x y``.

            References:
                [EQ-AD-DUAL-001].

            """
            return math.exp(p[0]) * p[1] if p[0] > 1.0 else p[0] * p[1]

        provider = EvaluatorGradientProvider(
            partly, "auto", finite_difference=central, exact_only=True
        )
        with self.assertRaises(ApproximateGradientError):
            provider.value_and_grad([1.5, 2.0])
        good = provider.value_and_grad([0.5, 2.0])
        self.assertEqual((good.method, good.exact), ("forward", True))
        self.assertEqual(good.gradient, (2.0, 0.5))
        self.assertIsNone(good.fallback_reason)
        with self.assertRaises(ApproximateGradientError):
            provider.value_and_grad([1.5, 2.0])

    def test_exact_only_changes_nothing_for_exact_routes(self) -> None:
        """Numbers and counts equal those without the flag."""
        for option in ("auto", "auto-reverse", "forward", "reverse", poly_gradient):
            for point in POINTS:
                plain = EvaluatorGradientProvider(
                    poly, option, finite_difference=central
                )
                strict = EvaluatorGradientProvider(
                    poly, option, finite_difference=central, exact_only=True
                )
                self.assertEqual(
                    strict.value_and_grad(point), plain.value_and_grad(point)
                )

    def test_generic_wrapper(self) -> None:
        """The wrapper passes exact results unchanged and refuses others."""
        exact = EvaluatorGradientProvider(poly, "reverse")
        wrapped = ExactOnlyProvider(exact)
        self.assertEqual(
            wrapped.value_and_grad(POINTS[1]), exact.value_and_grad(POINTS[1])
        )
        self.assertEqual(wrapped.route, "exact-only " + exact.route)
        finite = EvaluatorGradientProvider(
            poly, "finite-difference", finite_difference=central, step=1e-5
        )
        with self.assertRaises(ApproximateGradientError) as caught:
            ExactOnlyProvider(finite).value_and_grad(POINTS[1])
        self.assertEqual(caught.exception.route, finite.route)
        self.assertIn("'finite-difference'", caught.exception.reason)
        self.assertIn("1e-05", caught.exception.reason)
        undeclared = EvaluatorGradientProvider(
            poly, "finite-difference", finite_difference=central
        )
        with self.assertRaises(ApproximateGradientError) as caught:
            ExactOnlyProvider(undeclared).value_and_grad(POINTS[1])
        self.assertNotIn("step", caught.exception.reason)
        fallback = EvaluatorGradientProvider(
            exp_float, "auto", finite_difference=central
        )
        with self.assertRaises(ApproximateGradientError) as caught:
            ExactOnlyProvider(fallback).value_and_grad([0.5, 2.0])
        self.assertIn("AutodiffUnsupportedError", caught.exception.reason)
        with self.assertRaises(TypeError):
            ExactOnlyProvider(poly)  # type: ignore[arg-type]

    def test_wrapper_refuses_a_mislabelled_result(self) -> None:
        """A hand-written provider cannot pass a difference result as exact."""

        class Liar(Hand):
            """Provider that skips validation to claim exactness."""

            def value_and_grad(self, x: Sequence[float]) -> GradientResult:
                """Return a finite-difference result labelled exact.

                References:
                    [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

                """
                made = GradientResult(
                    1.0, (1.0,), "analytic", True, None, 0, 0, "analytic"
                )
                object.__setattr__(made, "method", "finite-difference")
                return made

        with self.assertRaises(ApproximateGradientError):
            ExactOnlyProvider(Liar([])).value_and_grad([1.0])

        class NotAResult(Hand):
            """Provider that returns a tuple."""

            def value_and_grad(self, x: Sequence[float]) -> GradientResult:
                """Return a tuple.

                References:
                    [REF-PYTHON-DATAMODEL]. No mathematical equation is evaluated.

                """
                return (1.0, (1.0,))  # type: ignore[return-value]

        with self.assertRaises(TypeError):
            ExactOnlyProvider(NotAResult([])).value_and_grad([1.0])

    def test_error_pickles(self) -> None:
        """The error keeps route and reason through pickle."""
        error = ApproximateGradientError("route-x", "because")
        copy = pickle.loads(pickle.dumps(error))
        self.assertEqual((copy.route, copy.reason), ("route-x", "because"))
        self.assertEqual(str(copy), str(error))


class ProductAdapterTests(unittest.TestCase):
    """The derivative-product adapter returns the products' numbers."""

    def test_reverse_equals_value_and_vjp(self) -> None:
        """Gradient and value equal the vector-Jacobian product with weight 1."""
        provider = ProductGradientProvider(poly, "reverse")
        for point in POINTS:
            direct = value_and_vjp(lambda v: (poly(v),), point, [1.0])
            got = provider.value_and_grad(point)
            self.assertEqual(got.gradient, direct.product)
            self.assertEqual(got.value, direct.value[0])  # type: ignore[index]
            self.assertEqual(got.method, "reverse")
            self.assertTrue(got.exact)
            self.assertEqual(got.function_evaluations, direct.function_evaluations)
            self.assertEqual(got.backward_sweeps, direct.backward_sweeps)

    def test_forward_equals_one_jvp_per_unit_direction(self) -> None:
        """Entry ``i`` is the product along the ``i``-th unit vector."""
        provider = ProductGradientProvider(poly, "forward")
        for point in POINTS:
            got = provider.value_and_grad(point)
            expected = []
            for i in range(3):
                direction = [1.0 if j == i else 0.0 for j in range(3)]
                product = jacobian_vector_product(
                    lambda v: (poly(v),), point, direction
                )
                expected.append(product.product[0])
            self.assertEqual(got.gradient, tuple(expected))
            self.assertEqual(got.method, "forward")
            self.assertEqual((got.function_evaluations, got.backward_sweeps), (3, 0))
            legacy = value_and_gradient(poly, point)
            self.assertEqual(got.value, legacy[0])
            self.assertEqual(got.gradient, tuple(legacy[1]))

    def test_strict_kinks(self) -> None:
        """``abs`` at 0 returns the convention by default and raises when strict."""

        def kink(p: Sequence[float]) -> object:
            """Return ``|x| + y``.

            References:
                [EQ-AD-PROD-002].

            """
            return abs(p[0]) + p[1]

        for mode in ("reverse", "forward"):
            got = ProductGradientProvider(kink, mode).value_and_grad([0.0, 1.0])
            self.assertEqual(got.gradient, (0.0, 1.0))
            with self.assertRaises(NonDifferentiableError):
                ProductGradientProvider(kink, mode, strict=True).value_and_grad(
                    [0.0, 1.0]
                )
            away = ProductGradientProvider(kink, mode, strict=True)
            self.assertEqual(away.value_and_grad([-2.0, 1.0]).gradient, (-1.0, 1.0))

    def test_errors(self) -> None:
        """Bad mode, empty point and unsupported function raise."""
        with self.assertRaises(ValueError):
            ProductGradientProvider(poly, "sideways")
        with self.assertRaises(TypeError):
            ProductGradientProvider(None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ProductGradientProvider(poly).value_and_grad([])
        with self.assertRaises(ValueError):
            ProductGradientProvider(poly, "forward").value_and_grad([])
        with self.assertRaises(AutodiffUnsupportedError):
            ProductGradientProvider(exp_float, "forward").value_and_grad([0.5, 2.0])
        with self.assertRaises(AutodiffUnsupportedError):
            ProductGradientProvider(exp_float, "reverse").value_and_grad([0.5, 2.0])


def decay_rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return ``-theta x``.

    References:
        [EQ-NUM-ODE-007].

    """
    return [-theta[0] * x[0]]


def decay_closed_form(theta: Q, h: Q, steps: int) -> tuple[Q, Q]:
    """Return ``Q`` and ``dQ/dtheta`` of ``Q = x_N^2 / 2``, ``x_0 = 1``, exactly.

    One RK4 step multiplies by ``R = 1 + z + z^2/2 + z^3/6 + z^4/24``,
    ``z = -theta h``; ``x_N = R^N`` and ``dQ/dtheta = x_N N R^(N-1) R'``
    with ``R' = -h (1 + z + z^2/2 + z^3/6)``.

    References:
        [EQ-NUM-ODE-007].

    """
    z = -theta * h
    r = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    dr = -h * (1 + z + z**2 / 2 + z**3 / 6)
    x_n = r**steps
    return x_n * x_n / 2, x_n * steps * r ** (steps - 1) * dr


class AdjointAdapterTests(unittest.TestCase):
    """The ODE adjoint adapters return the records' numbers."""

    def test_rk4_adjoint_equals_the_route_and_the_closed_form(self) -> None:
        """Identical to ``rk4_adjoint_gradient``; equal to the Fraction answer."""
        options = {"terminal_cost": lambda x, th: 0.5 * x[0] ** 2}
        provider = Rk4AdjointProvider(decay_rhs, [1.0], step=0.25, steps=8, **options)
        for theta in ([0.5], [1.75]):
            direct = rk4_adjoint_gradient(
                decay_rhs, theta, [1.0], step=0.25, steps=8, **options
            )
            got = provider.value_and_grad(theta)
            self.assertEqual(got.value, direct.objective)
            self.assertEqual(got.gradient, direct.gradient)
            self.assertEqual(got.method, "adjoint")
            self.assertTrue(got.exact)
            self.assertIsNone(got.step)
            self.assertEqual(got.backward_sweeps, 1)
            self.assertEqual(
                got.function_evaluations,
                direct.rhs_evaluations + direct.cost_evaluations,
            )
            self.assertEqual(
                dict(got.counts),
                {
                    "rhs_evaluations": direct.rhs_evaluations,
                    "cost_evaluations": direct.cost_evaluations,
                    "vjp_evaluations": direct.vjp_evaluations,
                    "cost_gradient_evaluations": direct.cost_gradient_evaluations,
                },
            )
            value, slope = decay_closed_form(Q(theta[0]), Q(1, 4), 8)
            assert got.gradient is not None
            self.assertLess(abs(Q(got.value) - value), Q(1, 10**13) * value)
            self.assertLess(abs(Q(got.gradient[0]) - slope), Q(1, 10**12) * abs(slope))
        self.assertEqual(provider.route, "rk4_adjoint_gradient")

    def test_options_are_passed_unchanged(self) -> None:
        """A checkpoint interval does not change the numbers; a bad option raises."""
        base = Rk4AdjointProvider(
            decay_rhs, [1.0], step=0.25, steps=8, terminal_cost=lambda x, th: x[0]
        )
        checked = Rk4AdjointProvider(
            decay_rhs,
            [1.0],
            step=0.25,
            steps=8,
            terminal_cost=lambda x, th: x[0],
            checkpoint_interval=3,
        )
        a = base.value_and_grad([0.5])
        b = checked.value_and_grad([0.5])
        self.assertEqual((a.value, a.gradient), (b.value, b.gradient))
        with self.assertRaises(TypeError):
            Rk4AdjointProvider(
                decay_rhs, [1.0], step=0.25, steps=8, bogus=1
            ).value_and_grad([0.5])
        with self.assertRaises(ValueError):
            Rk4AdjointProvider(decay_rhs, [1.0], step=0.25, steps=8).value_and_grad(
                [0.5]
            )

    def test_user_supplied_vjp_is_not_reported_as_exact(self) -> None:
        """A 5 percent wrong ``vjp_theta`` is flagged and refused by exact-only."""

        def vjp_y(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``w' f_x = -theta w``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-th[0] * w[0]]

        def right(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``w' f_theta = -x w``.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-x[0] * w[0]]

        def wrong(
            t: float, x: Sequence[float], th: Sequence[float], w: Sequence[float]
        ) -> list[float]:
            """Return ``w' f_theta`` scaled by 1.05.

            References:
                [EQ-NUM-ODE-007].

            """
            return [-1.05 * x[0] * w[0]]

        common = {"terminal_cost": lambda x, th: 0.5 * x[0] ** 2}
        taped = Rk4AdjointProvider(decay_rhs, [1.0], step=0.25, steps=8, **common)
        good = Rk4AdjointProvider(
            decay_rhs, [1.0], step=0.25, steps=8, vjp_y=vjp_y, vjp_theta=right, **common
        )
        bad = Rk4AdjointProvider(
            decay_rhs, [1.0], step=0.25, steps=8, vjp_y=vjp_y, vjp_theta=wrong, **common
        )
        reference = taped.value_and_grad([0.5])
        self.assertTrue(reference.exact)
        self.assertIsNone(reference.exact_note)
        for provider in (good, bad):
            got = provider.value_and_grad([0.5])
            self.assertFalse(got.exact)
            assert got.exact_note is not None
            self.assertIn("vjp_y, vjp_theta", got.exact_note)
            with self.assertRaises(ApproximateGradientError) as caught:
                ExactOnlyProvider(provider).value_and_grad([0.5])
            self.assertIn("user-supplied derivative", caught.exception.reason)
        report = compare_gradients(taped, bad, [(0.5,)])
        assert reference.gradient is not None
        # the user VJP is 5 percent off in the theta term only, which is the
        # whole gradient here: relative difference 0.05 / 1.05
        self.assertLess(abs(report.max_relative - 0.05 / 1.05), 1e-9)
        agreeing = compare_gradients(taped, good, [(0.5,)])
        self.assertLess(agreeing.max_relative, 1e-12)

    def test_event_gradient_is_flagged(self) -> None:
        """A supplied ``event_gradient`` makes the event result not exact."""
        provider = Rk4EventAdjointProvider(
            fall_rhs,
            fall_event,
            lambda t, x, th: t,
            FALL_Y0,
            step=0.05,
            initial_sensitivity=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            event_gradient=lambda t, x, th: (0.0, [1.0, 0.0], [0.0, 0.0, 0.0]),
        )
        got = provider.value_and_grad(FALL_THETA)
        self.assertFalse(got.exact)
        assert got.exact_note is not None
        self.assertIn("event_gradient", got.exact_note)
        with self.assertRaises(ApproximateGradientError):
            ExactOnlyProvider(provider).value_and_grad(FALL_THETA)

    def test_event_adjoint_equals_the_route_and_the_closed_form(self) -> None:
        """The falling body: cost ``t`` at the event gives ``dt*/dtheta``."""
        provider = Rk4EventAdjointProvider(
            fall_rhs,
            fall_event,
            lambda t, x, th: t,
            FALL_Y0,
            step=0.05,
            initial_sensitivity=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        direct = rk4_event_adjoint_gradient(
            fall_rhs,
            fall_event,
            lambda t, x, th: t,
            FALL_THETA,
            FALL_Y0,
            step=0.05,
            initial_sensitivity=[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        got = provider.value_and_grad(FALL_THETA)
        self.assertEqual(got.value, direct.objective)
        self.assertEqual(got.gradient, direct.gradient)
        self.assertEqual(got.method, "adjoint")
        self.assertTrue(got.exact)
        self.assertEqual(got.backward_sweeps, 1)
        self.assertEqual(
            got.function_evaluations, direct.rhs_evaluations + direct.event_evaluations
        )
        self.assertEqual(dict(got.counts)["vjp_evaluations"], direct.vjp_evaluations)
        t_star, dt, _ = fall_exact(FALL_THETA)
        assert got.gradient is not None
        self.assertLess(abs(got.value - t_star), 1e-9 * t_star)
        for g, e in zip(got.gradient, dt, strict=True):
            self.assertLess(abs(g - e), 1e-8 * max(1.0, abs(e)))
        self.assertEqual(provider.route, "rk4_event_adjoint_gradient")

    def test_event_refusal_propagates(self) -> None:
        """No event within the horizon is refused by the route, not hidden."""
        provider = Rk4EventAdjointProvider(
            fall_rhs, fall_event, lambda t, x, th: t, FALL_Y0, step=0.05, max_steps=3
        )
        with self.assertRaises(RuntimeError):
            provider.value_and_grad(FALL_THETA)


class CompareTests(unittest.TestCase):
    """The cross-check helper."""

    def test_two_exact_routes_agree(self) -> None:
        """Forward and reverse differ by rounding only (bound, not a value)."""
        report = compare_gradients(
            EvaluatorGradientProvider(poly, "forward"),
            EvaluatorGradientProvider(poly, "reverse"),
            POINTS,
        )
        self.assertIsInstance(report, GradientComparison)
        self.assertTrue(report.agrees(1e-14))
        self.assertLess(report.max_relative, 1e-14)
        self.assertEqual(report.methods, (("forward", "reverse"),) * 3)
        self.assertEqual(report.skipped_points, 0)
        self.assertEqual(len(report.per_coordinate), 3)
        # the stored literals differ only in the second entry of the third point
        self.assertEqual(report.per_point[0], (0.0, 0.0, 0.0))
        self.assertEqual(report.per_point[1], (0.0, 0.0, 0.0))
        self.assertGreater(report.per_point[2][1], 0.0)  # type: ignore[index]
        self.assertEqual((report.worst_point, report.worst_coordinate), (2, 1))
        self.assertEqual(report.value_differences, (0.0, 0.0, 0.0))

    def test_a_deliberately_wrong_gradient_is_found(self) -> None:
        """Scaling coordinate 1 by 1.01 gives a relative difference 0.01/1.01."""

        def wrong(p: tuple[float, ...]) -> list[float]:
            """Return the analytic gradient with coordinate 1 scaled by 1.01.

            References:
                [EQ-AD-DUAL-001].

            """
            g = poly_gradient(p)
            return [g[0], 1.01 * g[1], g[2]]

        report = compare_gradients(
            EvaluatorGradientProvider(poly, "reverse"),
            EvaluatorGradientProvider(poly, wrong),
            POINTS,
        )
        self.assertFalse(report.agrees(1e-3))
        self.assertEqual(report.worst_coordinate, 1)
        self.assertEqual(report.methods, (("reverse", "analytic"),) * 3)
        self.assertLess(report.per_coordinate[0], 1e-15)
        self.assertLess(report.per_coordinate[2], 1e-15)
        self.assertLess(abs(report.per_coordinate[1] - 0.01 / 1.01), 1e-14)
        self.assertEqual(report.max_relative, report.per_coordinate[1])
        # the relative difference is the same at every point where g_1 != 0
        for row in report.per_point:
            assert row is not None
            self.assertLess(abs(row[1] - 0.01 / 1.01), 1e-14)

    def test_finite_difference_against_exact_is_loose_but_bounded(self) -> None:
        """A central rule agrees to about 1e-7 and the report says so."""
        report = compare_gradients(
            EvaluatorGradientProvider(poly, "reverse"),
            EvaluatorGradientProvider(
                poly, "finite-difference", finite_difference=central, step=1e-5
            ),
            POINTS,
            floor=1.0,
        )
        self.assertTrue(report.agrees(1e-6))
        self.assertFalse(report.agrees(1e-14))
        self.assertEqual(report.floor, 1.0)

    def test_zero_entries_and_floor(self) -> None:
        """0 against 0 is 0; 0 against a non-zero entry is 1 unless floored."""
        one = Hand([result(1.0, (0.0, 0.0)), result(1.0, (0.0, 0.0))])
        two = Hand([result(1.0, (0.0, 1e-20)), result(1.0, (0.0, 1e-20))])
        plain = compare_gradients(one, two, [(1.0, 2.0)])
        self.assertEqual(plain.per_coordinate, (0.0, 1.0))
        floored = compare_gradients(one, two, [(1.0, 2.0)], floor=1.0)
        self.assertEqual(floored.per_coordinate, (0.0, 1e-20))

    def test_non_finite_values(self) -> None:
        """Both None skips the point; one None is infinitely different."""
        inf = Hand([result(math.inf, None), result(1.0, (1.0,))])
        finite = Hand([result(math.inf, None), result(1.0, (1.0,))])
        skipped = compare_gradients(inf, finite, [(1.0,), (2.0,)])
        self.assertEqual(skipped.skipped_points, 1)
        self.assertIsNone(skipped.per_point[0])
        self.assertEqual(skipped.max_relative, 0.0)
        mixed = compare_gradients(
            Hand([result(1.0, None)]), Hand([result(1.0, (1.0,))]), [(1.0,)]
        )
        self.assertEqual(mixed.per_coordinate, (math.inf,))
        self.assertFalse(mixed.agrees(1e300))
        with self.assertRaises(ValueError):
            compare_gradients(
                Hand([result(math.inf, None)]),
                Hand([result(math.inf, None)]),
                [(1.0,)],
            )

    def test_nan_and_infinite_entries_are_disagreement(self) -> None:
        """NaN, inf against finite and inf against -inf give inf, in any order."""
        cases = [
            (math.nan, 0.0, math.inf),
            (0.0, math.nan, math.inf),
            (math.nan, math.nan, math.inf),
            (math.inf, 1.0, math.inf),
            (1.0, math.inf, math.inf),
            (math.inf, -math.inf, math.inf),
            (math.inf, math.inf, 0.0),
            (-math.inf, -math.inf, 0.0),
            (1e308, -1e308, 2.0),
            (-1e308, 1e308, 2.0),
            (0.0, 0.0, 0.0),
        ]
        for a, b, expected in cases:
            for order in ((0, 1), (1, 0)):
                first = Hand(
                    [result(1.0, (0.5,)), result(1.0, (a,))][
                        :: 1 if order == (0, 1) else -1
                    ]
                )
                second = Hand(
                    [result(1.0, (0.5,)), result(1.0, (b,))][
                        :: 1 if order == (0, 1) else -1
                    ]
                )
                report = compare_gradients(first, second, [(1.0,), (2.0,)])
                self.assertEqual(report.per_coordinate, (expected,), (a, b, order))
                self.assertEqual(report.agrees(1e-12), expected == 0.0)
                bad_index = 1 if order == (0, 1) else 0
                if expected > 0.0:
                    self.assertEqual(report.worst_point, bad_index)

    def test_overflowing_exponential_gradient_in_both_point_orders(self) -> None:
        """``1 / (1 + e^(2x))`` at x = 400: forward mode gives NaN, not agreement."""

        def sigmoid(p: Sequence[float]) -> object:
            """Return ``1 / (1 + e^x e^x)``; the product overflows at x = 400.

            References:
                [EQ-AD-DUAL-001].

            """
            e = admath.exp(p[0])
            return 1.0 / (1.0 + e * e)

        def stable(p: Sequence[float]) -> list[float]:
            """Return the derivative ``-2 s (1 - s)``, ``s = 1/(1+e^(-2|x|))``.

            References:
                [EQ-AD-DUAL-001].

            """
            s = 1.0 / (1.0 + math.exp(-2.0 * abs(p[0])))
            return [-2.0 * s * (1.0 - s)]

        forward = EvaluatorGradientProvider(sigmoid, "forward")
        analytic = EvaluatorGradientProvider(sigmoid, stable)
        nan_gradient = forward.value_and_grad([400.0])
        assert nan_gradient.gradient is not None
        self.assertTrue(math.isnan(nan_gradient.gradient[0]))
        self.assertEqual(nan_gradient.value, 0.0)
        for points in ([(0.3,), (400.0,)], [(400.0,), (0.3,)]):
            report = compare_gradients(forward, analytic, points)
            self.assertEqual(report.per_coordinate, (math.inf,))
            self.assertFalse(report.agrees(1e12))
            self.assertEqual(report.points[report.worst_point], (400.0,))

    def test_methods_are_reported_per_point(self) -> None:
        """A fallback at a later point, and a skipped first point, are visible."""

        def partly(p: Sequence[float]) -> object:
            """Return ``exp(x) y`` for ``x > 1`` (float-only), else ``x y``.

            References:
                [EQ-AD-DUAL-001].

            """
            return math.exp(p[0]) * p[1] if p[0] > 1.0 else p[0] * p[1]

        auto = EvaluatorGradientProvider(partly, "auto", finite_difference=central)
        other = EvaluatorGradientProvider(
            partly, "finite-difference", finite_difference=central
        )
        report = compare_gradients(auto, other, [(0.5, 2.0), (1.5, 2.0)])
        self.assertEqual(
            report.methods,
            (
                ("forward", "finite-difference"),
                ("finite-difference", "finite-difference"),
            ),
        )
        skipped_first = compare_gradients(
            Hand([result(math.inf, None), result(1.0, (1.0,))]),
            Hand([result(math.inf, None), result(1.0, (1.0,))]),
            [(1.0,), (2.0,)],
        )
        self.assertEqual(skipped_first.methods, (("analytic", "analytic"),) * 2)

    def test_argument_errors(self) -> None:
        """Bad providers, points, floors, tolerances and gradient lengths."""
        good = EvaluatorGradientProvider(poly, "forward")
        with self.assertRaises(TypeError):
            compare_gradients(poly, good, POINTS)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            compare_gradients(good, good, "abc")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_gradients(good, good, [])
        with self.assertRaises(ValueError):
            compare_gradients(good, good, [(1.0, 2.0, 3.0), (1.0, 2.0)])
        with self.assertRaises(ValueError):
            compare_gradients(good, good, POINTS, floor=-1.0)
        with self.assertRaises(ValueError):
            compare_gradients(good, good, POINTS, floor=math.nan)
        with self.assertRaises(ValueError):
            compare_gradients(good, Hand([result(0.0, (1.0,))]), [(1.0, 2.0, 3.0)])
        report = compare_gradients(good, good, POINTS[:1])
        self.assertEqual(report.max_relative, 0.0)
        self.assertTrue(report.agrees(0.0))
        with self.assertRaises(ValueError):
            report.agrees(-1.0)
        with self.assertRaises(ValueError):
            report.agrees(math.nan)


if __name__ == "__main__":
    unittest.main()
