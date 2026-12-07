"""Guard branches of the product provider, the pair tests and the FD provider.

Every refusal is driven through the public classes and asserts the exception
type and the reason named in the message. The status branches are driven with
callbacks whose answer is known by construction: a callback that returns the
wrong shape, a non-numeric entry or an infinity must come back as a status
other than ``converged`` and never as a value. The finite-difference gradient
is compared with the closed form of a quadratic, for which a central
difference is exact up to rounding.

References:
    [REF-PYTHON-DATAMODEL], [EQ-LINALG-OP-001]. The expected values are closed
    forms written in each test.

"""

from __future__ import annotations

import math
import unittest

from uncertis.core.solver_status import (
    BREAKDOWN,
    CONVERGED,
    INVALID_STRUCTURE,
    NONFINITE,
)
from uncertis.numerics import (
    ProductProvider,
    dot_test,
    finite_difference_provider,
    symmetry_test,
)


class ProviderDeclarationRefusals(unittest.TestCase):
    """A bad declaration of a provider is refused with its reason."""

    def test_dimension_must_be_a_positive_integer(self) -> None:
        """A dimension of zero is refused and the message names the field."""
        with self.assertRaisesRegex(ValueError, "dimension must be a positive"):
            ProductProvider(0, value=lambda x: 0.0)

    def test_outputs_must_be_a_positive_integer(self) -> None:
        """A non-integer output count is refused and the message names it."""
        with self.assertRaisesRegex(ValueError, "outputs must be a positive"):
            ProductProvider(2, 1.5, value=lambda x: 0.0)  # type: ignore[arg-type]

    def test_unknown_capability_in_sources_is_refused(self) -> None:
        """A source label for a capability that does not exist is refused."""
        with self.assertRaisesRegex(ValueError, "unknown capabilities in sources"):
            ProductProvider(1, value=lambda x: 0.0, sources={"curvature": "analytic"})

    def test_unknown_source_label_is_refused(self) -> None:
        """A source label outside the documented four is refused."""
        with self.assertRaisesRegex(ValueError, "unknown source 'guessed'"):
            ProductProvider(1, value=lambda x: 0.0, sources={"value": "guessed"})

    def test_context_must_be_an_evaluation_context(self) -> None:
        """A context of the wrong type is refused rather than ignored."""
        with self.assertRaisesRegex(TypeError, "EvaluationContext"):
            ProductProvider(
                1,
                value=lambda x: 0.0,
                context=object(),  # type: ignore[arg-type]
            )


class ProviderInputAndOutputValidation(unittest.TestCase):
    """The point and the callback output are validated before a value is used."""

    def setUp(self) -> None:
        """Build the scalar model ``f(x) = x0 + x1`` with two inputs."""
        self.provider = ProductProvider(
            2, value=lambda x: x[0] + x[1], gradient=lambda x: [1.0, 1.0]
        )

    def test_a_string_is_not_a_point(self) -> None:
        """A string has the length of a point but is not a sequence of reals."""
        with self.assertRaisesRegex(TypeError, "x must be a sequence"):
            self.provider.value("ab")  # type: ignore[arg-type]

    def test_a_non_numeric_entry_is_refused(self) -> None:
        """A point entry that is not a real number is named by its index."""
        with self.assertRaisesRegex(TypeError, r"x\[1\] must be a real number"):
            self.provider.value((1.0, "a"))  # type: ignore[arg-type]

    def test_callback_returning_none_is_invalid_structure(self) -> None:
        """A callback that returns no number comes back as invalid structure."""
        provider = ProductProvider(1, value=lambda x: None)
        result = provider.value((1.0,))
        self.assertEqual(result.status, INVALID_STRUCTURE)
        self.assertIsNone(result.values)
        self.assertIn("number or a sequence", result.reason)

    def test_callback_returning_a_string_is_invalid_structure(self) -> None:
        """A string is a sequence of characters, not a vector of numbers."""
        provider = ProductProvider(1, value=lambda x: "a")
        result = provider.value((1.0,))
        self.assertEqual(result.status, INVALID_STRUCTURE)
        self.assertIsNone(result.values)

    def test_callback_returning_a_non_numeric_entry(self) -> None:
        """A sequence of the right length with a non-numeric entry is refused."""
        for bad in (["a"], [None]):
            with self.subTest(bad=bad):
                provider = ProductProvider(1, value=lambda x, bad=bad: bad)
                result = provider.value((1.0,))
                self.assertEqual(result.status, INVALID_STRUCTURE)
                self.assertIsNone(result.values)
                self.assertIn("non-numeric", result.reason)


class PairTestBoundaries(unittest.TestCase):
    """The adjoint and symmetry tests keep their status for degenerate input."""

    def test_non_positive_tolerance_is_refused(self) -> None:
        """A zero tolerance is refused before any product is evaluated."""
        provider = ProductProvider(
            1,
            value=lambda x: x[0],
            hvp=lambda x, v: list(v),
            second_derivative="exact",
        )
        with self.assertRaisesRegex(ValueError, "tolerance must be a positive"):
            symmetry_test(provider, (1.0,), tolerance=0.0)

    def test_zero_operator_passes_with_zero_scale(self) -> None:
        """For J = 0 both inner products are 0 and the scale is 0, so it passes.

        With a zero Jacobian ``<w, J v> = 0 = <J' w, v>`` exactly, and the
        scale ``||J v|| ||w|| + ||v|| ||J' w||`` is 0; the relative error is
        then defined as 0 and the pair is accepted.
        """
        provider = ProductProvider(
            3,
            2,
            value=lambda x: [0.0, 0.0],
            jvp=lambda x, v: [0.0, 0.0],
            vjp=lambda x, w: [0.0, 0.0, 0.0],
        )
        check = dot_test(provider, (1.0, 2.0, 3.0))
        self.assertEqual(check.status, CONVERGED)
        self.assertTrue(check.passed)
        self.assertEqual((check.left, check.right), (0.0, 0.0))
        self.assertEqual(check.relative_error, 0.0)
        self.assertEqual(check.scale, 0.0)

    def test_symmetry_reports_the_status_of_a_failed_hvp(self) -> None:
        """An HVP that returns an infinity gives status nonfinite, not a number."""
        provider = ProductProvider(
            2,
            value=lambda x: x[0],
            hvp=lambda x, v: [math.inf, 0.0],
            second_derivative="exact",
        )
        check = symmetry_test(provider, (1.0, 2.0))
        self.assertEqual(check.status, NONFINITE)
        self.assertFalse(check.passed)
        self.assertIsNone(check.left)
        self.assertIsNone(check.relative_error)

    def test_wrong_transpose_breaks_the_adjoint_test(self) -> None:
        """A VJP that is not the transpose of the JVP is reported as breakdown.

        For ``J = [[1, 2]]`` the adjoint product is ``J' w = w (1, 2)``; the
        callback returns ``w (2, 1)``, so for ``v = (1, 0)/1`` and ``w = 1``
        the inner products are ``1`` and ``2``.
        """
        provider = ProductProvider(
            2,
            value=lambda x: x[0] + 2 * x[1],
            jvp=lambda x, v: [v[0] + 2 * v[1]],
            vjp=lambda x, w: [2 * w[0], w[0]],
        )
        check = dot_test(provider, (0.0, 0.0), (1.0, 0.0), (1.0,))
        self.assertEqual(check.status, BREAKDOWN)
        self.assertEqual((check.left, check.right), (1.0, 2.0))


class FiniteDifferenceProviderGuards(unittest.TestCase):
    """The finite-difference provider refuses what it cannot approximate."""

    def test_unknown_product_is_refused(self) -> None:
        """A product outside gradient, jvp, vjp and hvp is named in the error."""
        with self.assertRaisesRegex(ValueError, "unknown finite-difference products"):
            finite_difference_provider(lambda x: x[0], 1, 1, products=["hessian"])

    def test_bad_step_is_refused(self) -> None:
        """A non-positive step is refused."""
        for step in (0.0, -1e-3, math.inf, math.nan):
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, "step must be a positive"):
                    finite_difference_provider(
                        lambda x: x[0], 1, 1, products=["jvp"], step=step
                    )

    def test_gradient_of_a_vector_model_is_refused(self) -> None:
        """A gradient needs a scalar model; two outputs are refused."""
        with self.assertRaisesRegex(ValueError, "scalar model"):
            finite_difference_provider(
                lambda x: [x[0], x[1]], 2, 2, products=["gradient"]
            )

    def test_gradient_is_the_central_difference_of_the_value(self) -> None:
        """For f(x, y) = x^2 + 3 y the gradient is (2 x, 3).

        A central difference is exact for a quadratic up to rounding of order
        ``eps * |f| / t``; at ``t`` near ``6e-6`` and values near 10 that is
        below ``1e-8``, so the comparison uses ``1e-7``.
        """
        provider = finite_difference_provider(
            lambda p: p[0] ** 2 + 3.0 * p[1], 2, 1, products=["gradient"]
        )
        result = provider.gradient((1.5, -2.0))
        self.assertEqual(result.status, CONVERGED)
        self.assertEqual(result.source, "finite_difference")
        assert result.values is not None
        self.assertAlmostEqual(result.values[0], 3.0, delta=1e-7)
        self.assertAlmostEqual(result.values[1], 3.0, delta=1e-7)

    def test_scalar_value_callback_is_accepted(self) -> None:
        """A value callback returning a bare number is a one-entry vector.

        For ``f(x) = 5 x`` the JVP along ``v = 2`` is ``10``.
        """
        provider = finite_difference_provider(
            lambda p: 5.0 * p[0], 1, 1, products=["jvp"]
        )
        result = provider.jvp((0.5,), (2.0,))
        self.assertEqual(result.status, CONVERGED)
        assert result.values is not None
        self.assertAlmostEqual(result.values[0], 10.0, delta=1e-7)

    def test_value_callback_returning_nothing_is_invalid_structure(self) -> None:
        """A value callback that returns None gives invalid structure."""
        provider = finite_difference_provider(lambda p: None, 1, 1, products=["jvp"])
        result = provider.jvp((0.5,), (1.0,))
        self.assertEqual(result.status, INVALID_STRUCTURE)
        self.assertIsNone(result.values)
        self.assertIn("value callback must return", result.reason)

    def test_value_callback_of_the_wrong_length_is_invalid_structure(self) -> None:
        """Two numbers from a one-output model are refused, not truncated."""
        provider = finite_difference_provider(
            lambda p: [p[0], p[0]], 1, 1, products=["jvp"]
        )
        result = provider.jvp((0.5,), (1.0,))
        self.assertEqual(result.status, INVALID_STRUCTURE)
        self.assertIn("2 entries, expected 1", result.reason)


if __name__ == "__main__":
    unittest.main()
