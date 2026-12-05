"""Tests for the product provider, capability checks and the dot test (ADR-0432).

Fixtures MI-01 to MI-03 supply the exact products; MI-05 supplies the wrong
transpose, the stale cache and the NaN callback.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.numerics import (
    CapabilityError,
    EvaluationContext,
    EvaluationKey,
    ProductProvider,
    StaleEvaluationError,
    admath,
    autodiff_provider,
    dot_test,
    finite_difference_provider,
    strict_kinks,
    symmetry_test,
)

# MI-01: A = [[1, 2, 0], [0, -1, 3]], x = (1, 2, 3), y = (2, -1).
A = ((1, 2, 0), (0, -1, 3))
X = (1.0, 2.0, 3.0)
Y = (2.0, -1.0)


def a_jvp(_x: tuple[float, ...], v: tuple[float, ...]) -> list[float]:
    """Return A v."""
    return [sum(a * b for a, b in zip(row, v, strict=False)) for row in A]


def a_vjp(_x: tuple[float, ...], w: tuple[float, ...]) -> list[float]:
    """Return A' w."""
    return [sum(A[k][i] * w[k] for k in range(2)) for i in range(3)]


def a_vjp_wrong(_x: tuple[float, ...], w: tuple[float, ...]) -> list[float]:
    """Return M w with M the flat storage of A misread as a 3 x 2 matrix."""
    flat = [c for row in A for c in row]
    m = [flat[0:2], flat[2:4], flat[4:6]]
    return [sum(m[i][k] * w[k] for k in range(2)) for i in range(3)]


def linear(**overrides: object) -> ProductProvider:
    """Build the MI-01 provider (value, JVP, VJP) with optional overrides."""
    arguments: dict[str, object] = {
        "value": lambda x: a_jvp(x, x),
        "jvp": a_jvp,
        "vjp": a_vjp,
    }
    arguments.update(overrides)
    return ProductProvider(3, 2, **arguments)  # type: ignore[arg-type]


class CapabilityTests(unittest.TestCase):
    """Declared capabilities and named refusals."""

    def test_declaration_and_check(self) -> None:
        """The MI-01 provider declares value, jvp, vjp and nothing else."""
        p = linear()
        self.assertEqual(p.capabilities, frozenset({"value", "jvp", "vjp"}))
        self.assertEqual(p.second_derivative, "unavailable")
        ok = p.check("jvp", "vjp")
        self.assertTrue(ok.ok)
        bad = p.check("gradient", "hvp", "jvp")
        self.assertFalse(bad.ok)
        self.assertEqual(
            bad.missing,
            (("gradient", "needs_scalar_function"), ("hvp", "needs_scalar_function")),
        )

    def test_refusals_carry_a_named_reason(self) -> None:
        """Scalar model without HVP: second-derivative reason; with: not declared."""
        scalar = ProductProvider(2, 1, value=lambda x: x[0])
        for capability, reason in (
            ("gradient", "not_declared"),
            ("jvp", "not_declared"),
            ("vjp", "not_declared"),
            ("hvp", "second_derivative_unavailable"),
        ):
            with self.assertRaises(CapabilityError) as caught:
                scalar.require(capability)
            self.assertEqual(caught.exception.reason, reason)
            self.assertEqual(caught.exception.capability, capability)
        with self.assertRaises(CapabilityError):
            scalar.hvp((1.0, 2.0), (1.0, 0.0))
        with self.assertRaises(CapabilityError) as caught:
            linear().gradient(X)
        self.assertEqual(caught.exception.reason, "needs_scalar_function")
        with self.assertRaises(CapabilityError):
            linear().require("nonsense")

    def test_second_derivative_label_is_declared_not_guessed(self) -> None:
        """An HVP needs an explicit label; no HVP forces 'unavailable'."""
        hv = lambda x, v: list(v)  # noqa: E731
        with self.assertRaises(ValueError):
            ProductProvider(2, hvp=hv)
        with self.assertRaises(ValueError):
            ProductProvider(2, hvp=hv, second_derivative="unavailable")
        with self.assertRaises(ValueError):
            ProductProvider(2, value=lambda x: 0.0, second_derivative="exact")
        with self.assertRaises(ValueError):
            ProductProvider(2, 2, hvp=hv, second_derivative="exact")
        p = ProductProvider(2, hvp=hv, second_derivative="approximated")
        self.assertEqual(p.second_derivative, "approximated")

    def test_inputs_are_validated(self) -> None:
        """A wrong-length or non-finite input is an input error (exception)."""
        p = linear()
        with self.assertRaises(ValueError):
            p.jvp((1.0, 2.0), X)
        with self.assertRaises(ValueError):
            p.jvp(X, (1.0, float("nan"), 0.0))
        with self.assertRaises(ValueError):
            p.vjp(X, (1.0, 2.0, 3.0))


class DotTestTests(unittest.TestCase):
    """MI-01 and MI-05: the dot test accepts a transpose and rejects a wrong one."""

    def test_mi01_exact_products_and_dot(self) -> None:
        """Ax = (5, 7), A'y = (2, 5, -3), both inner products equal 3."""
        p = linear()
        self.assertEqual(p.jvp(X, X).values, (5.0, 7.0))
        self.assertEqual(p.vjp(X, Y).values, (2.0, 5.0, -3.0))
        # independent exact value of the inner product
        exact = sum(
            Fraction(y)
            * sum(Fraction(a) * Fraction(b) for a, b in zip(row, X, strict=False))
            for y, row in zip(Y, A, strict=False)
        )
        self.assertEqual(exact, 3)
        check = dot_test(p, X, X, Y)
        self.assertEqual((check.kind, check.status), ("adjoint", "converged"))
        # the test normalises v and w: the inner products of the unit vectors
        unit = 3.0 / (math.sqrt(14.0) * math.sqrt(5.0))
        self.assertAlmostEqual(check.left, unit, places=15)
        self.assertAlmostEqual(check.right, unit, places=15)
        self.assertTrue(check.passed)
        self.assertLess(check.relative_error, 1e-15)

    def test_mi05_wrong_transpose_is_detected(self) -> None:
        """The misread storage gives A'y = (0, 0, -5): inner products 3 and -15."""
        wrong = linear(vjp=a_vjp_wrong)
        self.assertEqual(wrong.vjp(X, Y).values, (0.0, 0.0, -5.0))
        check = dot_test(wrong, X, X, Y)
        unit = math.sqrt(14.0) * math.sqrt(5.0)  # |x| |y|
        self.assertAlmostEqual(check.left, 3.0 / unit, places=15)
        self.assertAlmostEqual(check.right, -15.0 / unit, places=15)
        self.assertEqual(check.status, "breakdown")
        self.assertFalse(check.passed)
        # unit vectors: scale = ||A x||/|x| + ||A'y||/|y| from the exact norms
        scale = math.sqrt(74.0) / math.sqrt(14.0) + 5.0 / math.sqrt(5.0)
        self.assertAlmostEqual(check.relative_error, (18.0 / unit) / scale, places=14)
        # seeded random pairs also reject it, and accept the right one
        for seed in range(5):
            self.assertFalse(dot_test(wrong, X, seed=seed).passed)
            self.assertTrue(dot_test(linear(), X, seed=seed).passed)

    def test_hvp_symmetry_test(self) -> None:
        """A symmetric Hessian passes; a non-symmetric one is rejected."""
        q = ((4.0, 1.0), (1.0, 3.0))
        good = ProductProvider(
            2,
            hvp=lambda x, v: [sum(q[i][j] * v[j] for j in range(2)) for i in range(2)],
            second_derivative="exact",
        )
        self.assertTrue(symmetry_test(good, (0.0, 0.0), (1.0, 2.0), (3.0, -1.0)).passed)
        skew = ((4.0, 1.0), (-1.0, 3.0))
        bad = ProductProvider(
            2,
            hvp=lambda x, v: [
                sum(skew[i][j] * v[j] for j in range(2)) for i in range(2)
            ],
            second_derivative="exact",
        )
        result = symmetry_test(bad, (0.0, 0.0), (1.0, 2.0), (3.0, -1.0))
        self.assertEqual((result.kind, result.status), ("symmetry", "breakdown"))

    def test_dot_test_needs_both_products(self) -> None:
        """A provider without a VJP is refused by name, not tested halfway."""
        with self.assertRaises(CapabilityError):
            dot_test(linear(vjp=None), X)


class DegenerateVectorTests(unittest.TestCase):
    """The dot test and the symmetry test never pass vacuously."""

    def test_tiny_vectors_still_detect_the_wrong_transpose(self) -> None:
        """Scaled by 1e-170 the products underflow; normalisation keeps the test."""
        wrong = linear(vjp=a_vjp_wrong)
        tiny_x = tuple(1e-170 * c for c in X)
        tiny_y = tuple(1e-170 * c for c in Y)
        self.assertEqual(dot_test(wrong, X, tiny_x, tiny_y).status, "breakdown")
        self.assertEqual(dot_test(linear(), X, tiny_x, tiny_y).status, "converged")

    def test_zero_vectors_are_refused(self) -> None:
        """A zero direction or cotangent is an input error."""
        wrong = linear(vjp=a_vjp_wrong)
        with self.assertRaises(ValueError):
            dot_test(wrong, X, (0.0, 0.0, 0.0), Y)
        with self.assertRaises(ValueError):
            dot_test(wrong, X, X, (0.0, 0.0))
        hess = ProductProvider(2, hvp=lambda x, v: list(v), second_derivative="exact")
        with self.assertRaises(ValueError):
            symmetry_test(hess, (0.0, 0.0), (0.0, 0.0), (1.0, 0.0))

    def test_huge_but_finite_scale_still_discriminates(self) -> None:
        """J = diag(1e300, 1): a doubled first entry in the VJP is detected."""

        def provider(factor: float) -> ProductProvider:
            return ProductProvider(
                2,
                2,
                jvp=lambda x, v: [1e300 * v[0], v[1]],
                vjp=lambda x, w: [factor * 1e300 * w[0], w[1]],
            )

        args = ((0.0, 0.0), (1.0, 1.0), (1.0, 1.0))
        self.assertEqual(dot_test(provider(1.0), *args).status, "converged")
        self.assertEqual(dot_test(provider(2.0), *args).status, "breakdown")

    def test_nonfinite_scale_is_reported_as_nonfinite(self) -> None:
        """Finite products whose scale overflows give status nonfinite."""
        provider = ProductProvider(
            1,
            1,
            jvp=lambda x, v: [1.7e308 * v[0]],
            vjp=lambda x, w: [1.7e308 * w[0]],
        )
        result = dot_test(provider, (0.0,), (1.0,), (1.0,))
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.passed)
        self.assertIsNone(result.scale)

    def test_skew_hessian_is_caught_at_every_scale(self) -> None:
        """The skew matrix fails at unit scale and at 1e-170."""
        skew = ((4.0, 1.0), (-1.0, 3.0))
        bad = ProductProvider(
            2,
            hvp=lambda x, v: [
                sum(skew[i][j] * v[j] for j in range(2)) for i in range(2)
            ],
            second_derivative="exact",
        )
        for factor in (1.0, 1e-170, 1e170):
            u = (1.0 * factor, 2.0 * factor)
            v = (3.0 * factor, -1.0 * factor)
            self.assertEqual(symmetry_test(bad, (0.0, 0.0), u, v).status, "breakdown")


class SharedContextTests(unittest.TestCase):
    """Providers on one context never serve each other's products."""

    def test_wrong_transpose_is_not_masked_by_a_cached_right_one(self) -> None:
        """MI-01 provider then MI-05 provider on one context, default names."""
        ctx = EvaluationContext()
        good = linear(context=ctx)
        bad = linear(vjp=a_vjp_wrong, context=ctx)
        self.assertEqual(dot_test(good, X, X, Y).status, "converged")
        self.assertEqual(dot_test(bad, X, X, Y).status, "breakdown")
        self.assertEqual(bad.call_counts["vjp"], 1)

    def test_two_finite_difference_providers_with_different_steps(self) -> None:
        """Steps 1e-2 and 1e-6 give different JVPs, not the cached first one."""

        def model(x: tuple[float, ...]) -> list[float]:
            return [math.sin(3.0 * x[0]) + x[0] ** 4]

        ctx = EvaluationContext()
        coarse = finite_difference_provider(
            model, 1, 1, products=("jvp",), step=1e-2, context=ctx
        )
        fine = finite_difference_provider(
            model, 1, 1, products=("jvp",), step=1e-6, context=ctx
        )
        a = coarse.jvp((1.0,), (1.0,))
        b = fine.jvp((1.0,), (1.0,))
        self.assertFalse(b.from_cache)
        self.assertNotEqual(a.values, b.values)
        exact = 3.0 * math.cos(3.0) + 4.0
        assert a.values is not None and b.values is not None
        self.assertLess(abs(b.values[0] - exact), abs(a.values[0] - exact))


class LabelTests(unittest.TestCase):
    """Source and second-derivative labels are declared, not guessed."""

    def test_finite_difference_hvp_cannot_be_exact(self) -> None:
        """An HVP whose source is finite differences refuses the label exact."""
        hv = lambda x, v: list(v)  # noqa: E731
        with self.assertRaises(ValueError):
            ProductProvider(
                2,
                hvp=hv,
                sources={"hvp": "finite_difference"},
                second_derivative="exact",
            )
        ok = ProductProvider(
            2,
            hvp=hv,
            sources={"hvp": "finite_difference"},
            second_derivative="approximated",
        )
        self.assertEqual(ok.sources["hvp"], "finite_difference")

    def test_unlabelled_callbacks_are_declared_by_caller(self) -> None:
        """No entry in sources means declared_by_caller, never analytic."""
        p = ProductProvider(2, gradient=lambda x: [0.0, 0.0])
        self.assertEqual(p.sources, {"gradient": "declared_by_caller"})

    def test_sources_for_missing_callbacks_are_refused(self) -> None:
        """A source entry without a callback is an error."""
        with self.assertRaises(ValueError):
            ProductProvider(2, value=lambda x: 0.0, sources={"jvp": "analytic"})


class AutodiffFixtureTests(unittest.TestCase):
    """MI-02 and MI-03 through the autodiff provider, against exact values."""

    def test_mi02_quadratic(self) -> None:
        """F = x'Qx / 2 at (2, -1): g = (7, -1), f = 7.5, H v = Q v."""
        q = ((4.0, 1.0), (1.0, 3.0))

        def f(x):  # type: ignore[no-untyped-def]
            return 0.5 * (4.0 * x[0] * x[0] + 2.0 * x[0] * x[1] + 3.0 * x[1] * x[1])

        p = autodiff_provider(f, 2)
        self.assertEqual(
            p.capabilities, frozenset({"value", "gradient", "jvp", "vjp", "hvp"})
        )
        self.assertEqual(p.second_derivative, "exact")
        x = (2.0, -1.0)
        self.assertEqual(p.value(x).values, (7.5,))
        self.assertEqual(p.gradient(x).values, (7.0, -1.0))
        for v in ((1.0, 0.0), (0.0, 1.0), (0.3, -2.0)):
            expected = tuple(sum(q[i][j] * v[j] for j in range(2)) for i in range(2))
            got = p.hvp(x, v).values
            assert got is not None
            for a, b in zip(got, expected, strict=False):
                self.assertAlmostEqual(a, b, places=13)
        self.assertTrue(symmetry_test(p, x).passed)
        self.assertTrue(dot_test(p, x).passed)

    def test_mi03_vector_function(self) -> None:
        """F = (x1^2 + x2, x1 x2) at (2, 3): J = [[4, 1], [3, 2]]."""
        p = autodiff_provider(lambda x: (x[0] * x[0] + x[1], x[0] * x[1]), 2, 2)
        x = (2.0, 3.0)
        self.assertEqual(p.value(x).values, (7.0, 6.0))
        self.assertEqual(p.jvp(x, (1.0, 0.0)).values, (4.0, 3.0))
        self.assertEqual(p.jvp(x, (0.0, 1.0)).values, (1.0, 2.0))
        self.assertEqual(p.vjp(x, (1.0, 0.0)).values, (4.0, 1.0))
        self.assertEqual(p.vjp(x, (0.0, 1.0)).values, (3.0, 2.0))
        self.assertTrue(dot_test(p, x, (0.7, -0.2), (1.5, 2.5)).passed)
        self.assertEqual(p.second_derivative, "unavailable")
        with self.assertRaises(CapabilityError):
            p.hvp(x, (1.0, 0.0))

    def test_kink_is_a_status_not_a_value(self) -> None:
        """Under strict_kinks, abs at 0 gives status nondifferentiable."""
        p = autodiff_provider(lambda x: abs(x[0]), 1)
        with strict_kinks():
            result = p.gradient((0.0,))
        self.assertEqual(result.status, "nondifferentiable")
        self.assertFalse(result.ok)
        self.assertIsNone(result.values)


class FiniteDifferenceTests(unittest.TestCase):
    """Finite differences only when explicitly selected, and labelled."""

    @staticmethod
    def model(x: tuple[float, ...]) -> list[float]:
        """Return (exp(x0) x1, x0 + x1^2)."""
        return [math.exp(x[0]) * x[1], x[0] + x[1] ** 2]

    def test_no_silent_switch(self) -> None:
        """A value-only provider refuses derivatives; products has no default."""
        p = ProductProvider(2, 2, value=self.model)
        with self.assertRaises(CapabilityError):
            p.jvp((0.5, 2.0), (1.0, 0.0))
        with self.assertRaises(TypeError):
            finite_difference_provider(self.model, 2, 2)  # type: ignore[call-arg]
        with self.assertRaises(ValueError):
            finite_difference_provider(self.model, 2, 2, products=())
        with self.assertRaises(ValueError):
            finite_difference_provider(self.model, 2, 2, products=("hvp",))

    def test_selected_products_are_labelled_and_accurate(self) -> None:
        """JVP and VJP agree with the exact Jacobian to 1e-8 and pass the dot test."""
        p = finite_difference_provider(self.model, 2, 2, products=("jvp", "vjp"))
        self.assertEqual(p.sources["jvp"], "finite_difference")
        self.assertEqual(p.sources["vjp"], "finite_difference")
        self.assertEqual(p.sources["value"], "analytic")
        self.assertEqual(p.second_derivative, "unavailable")
        x = (0.5, 2.0)
        e = math.exp(0.5)
        jac = ((e * 2.0, e), (1.0, 4.0))
        jv = p.jvp(x, (0.3, -0.7)).values
        assert jv is not None
        for row, got in zip(jac, jv, strict=False):
            self.assertAlmostEqual(got, row[0] * 0.3 + row[1] * -0.7, places=8)
        jtw = p.vjp(x, (1.0, 2.0)).values
        assert jtw is not None
        for i, got in enumerate(jtw):
            self.assertAlmostEqual(got, jac[0][i] + 2.0 * jac[1][i], places=8)
        self.assertTrue(dot_test(p, x, tolerance=1e-6).passed)
        self.assertEqual(p.jvp(x, (0.0, 0.0)).values, (0.0, 0.0))

    def test_hvp_from_exact_gradient_is_approximated(self) -> None:
        """HVP by central differences of the gradient is labelled approximated."""
        p = finite_difference_provider(
            lambda x: x[0] ** 3 + x[0] * x[1],
            2,
            products=("hvp",),
            gradient=lambda x: [3 * x[0] ** 2 + x[1], x[0]],
        )
        self.assertEqual(p.second_derivative, "approximated")
        self.assertEqual(p.sources["hvp"], "finite_difference")
        self.assertEqual(p.sources["gradient"], "analytic")
        got = p.hvp((1.0, 2.0), (1.0, 1.0)).values  # H = [[6, 1], [1, 0]]
        assert got is not None
        self.assertAlmostEqual(got[0], 7.0, places=7)
        self.assertAlmostEqual(got[1], 1.0, places=7)


class FailureStatusTests(unittest.TestCase):
    """MI-05: a NaN callback never yields success."""

    def test_nan_callback_is_nonfinite(self) -> None:
        """NaN and infinity in a product give status nonfinite and no values."""
        for bad in (float("nan"), float("inf")):
            p = linear(jvp=lambda x, v, b=bad: [b, 0.0])
            result = p.jvp(X, X)
            self.assertEqual(
                (result.status, result.values, result.ok), ("nonfinite", None, False)
            )
            check = dot_test(p, X, X, Y)
            self.assertEqual(check.status, "nonfinite")
            self.assertFalse(check.passed)
        nan_value = ProductProvider(1, 1, value=lambda x: float("nan"))
        self.assertFalse(nan_value.value((1.0,)).ok)

    def test_wrong_length_output_is_invalid_structure(self) -> None:
        """A callback with the wrong number of entries is not a success."""
        p = linear(jvp=lambda x, v: [1.0])
        result = p.jvp(X, X)
        self.assertEqual((result.status, result.ok), ("invalid_structure", False))
        self.assertFalse(dot_test(p, X, X, Y).passed)


class CachedProviderTests(unittest.TestCase):
    """The provider with an evaluation context: hits, invalidation, stale refusal."""

    def test_second_call_is_a_hit_and_counts_stay_apart(self) -> None:
        """One callback call serves two identical requests."""
        ctx = EvaluationContext(EvaluationKey(model_version=1))
        p = linear(context=ctx)
        first = p.jvp(X, X)
        second = p.jvp(X, X)
        self.assertEqual((first.from_cache, second.from_cache), (False, True))
        self.assertEqual(p.call_counts["jvp"], 1)
        p.jvp(X, (0.0, 1.0, 0.0))
        self.assertEqual(p.call_counts["jvp"], 2)

    def test_mi05_stale_cache_after_model_version_change(self) -> None:
        """A model-version change forces recomputation; the old record is refused."""
        ctx = EvaluationContext(EvaluationKey(model_version=1))
        scale = [1.0]
        p = ProductProvider(
            3, 2, value=lambda x: [scale[0] * c for c in a_jvp(x, x)], context=ctx
        )
        old = p.value(X)
        self.assertEqual(old.values, (5.0, 7.0))
        scale[0] = 2.0  # the model changed behind the cache ...
        self.assertEqual(
            p.value(X).values, (5.0, 7.0)
        )  # ... and the cache cannot see it
        ctx.update_key(model_version=2)  # declared change: invalidates
        fresh = p.value(X)
        self.assertEqual((fresh.values, fresh.from_cache), ((10.0, 14.0), False))
        with self.assertRaises(StaleEvaluationError):
            ctx.evaluate(
                "provider:value",
                X,
                lambda: 0.0,
                expected_key=EvaluationKey(model_version=1),
            )

    def test_nonfinite_product_is_not_cached(self) -> None:
        """A NaN result is recomputed on every call."""
        ctx = EvaluationContext()
        p = linear(jvp=lambda x, v: [float("nan"), 0.0], context=ctx)
        p.jvp(X, X)
        p.jvp(X, X)
        self.assertEqual(p.call_counts["jvp"], 2)
        self.assertEqual(ctx.statistics().entries, 0)


class AutodiffContextTests(unittest.TestCase):
    """The admath import is used by the fixtures that need transcendental functions."""

    def test_admath_function_runs_through_the_provider(self) -> None:
        """exp(x0) x1: gradient (exp(x0) x1, exp(x0)) from reverse mode."""
        p = autodiff_provider(lambda x: admath.exp(x[0]) * x[1], 2)
        got = p.gradient((0.5, 2.0)).values
        assert got is not None
        self.assertAlmostEqual(got[0], 2.0 * math.exp(0.5), places=13)
        self.assertAlmostEqual(got[1], math.exp(0.5), places=13)


if __name__ == "__main__":
    unittest.main()
