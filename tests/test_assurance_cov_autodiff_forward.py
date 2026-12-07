"""Guard branches of forward-mode dual numbers and their derivative drivers.

Three groups are tested. The float-only conversions of a dual must refuse
with ``AutodiffUnsupportedError`` rather than drop the tangent. Operators with
an operand of another nesting order treat the lower-order dual as a constant
of the outer level; the expected values are written out from
``(a + a' e1)(c + c' e1) = a c + (a c' + a' c) e1`` and the chain rule in each
docstring. The drivers refuse a function that returns the wrong kind of
object.

References:
    [REF-GRIEWANK-WALTHER-2008, Chapter 3], [EQ-AD-DUAL-001]. Hand
    derivations are in the docstrings.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import (
    AutodiffUnsupportedError,
    Dual,
    admath,
    jacobian,
    value_and_gradient,
    value_gradient_and_hessian,
)
from uncertis.numerics.autodiff.forward import _TapeOperand


def inner() -> Dual:
    """Return ``a = 2 + 1 e1``, a first-order dual."""
    return Dual(2.0, (1.0,))


def outer() -> Dual:
    """Return ``b = (3 + 1 e1) + (1 + 0 e1) e2``, a second-order dual."""
    return Dual(Dual(3.0, (1.0,)), (Dual(1.0, (0.0,)),))


class FloatOnlyConversionsRefuse(unittest.TestCase):
    """Each conversion that would discard the tangent raises."""

    def test_conversions_and_integer_operations_refuse(self) -> None:
        """complex, trunc, ceil, reversed floor division and reversed modulo."""
        d = inner()
        cases = {
            "complex": lambda: complex(d),
            "trunc": lambda: math.trunc(d),
            "ceil": lambda: math.ceil(d),
            "rfloordiv": lambda: 7.0 // d,
            "rmod": lambda: 7.0 % d,
        }
        for name, call in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(AutodiffUnsupportedError):
                    call()

    def test_repr_shows_value_and_tangent(self) -> None:
        """The representation is ``Dual(value, tangent)`` of the stored parts."""
        self.assertEqual(repr(Dual(1.5, (2.0, 3.0))), "Dual(1.5, (2.0, 3.0))")

    def test_tangent_entry_of_the_wrong_order_is_refused(self) -> None:
        """A real value with a first-order tangent entry mixes two levels."""
        with self.assertRaisesRegex(TypeError, "value's order"):
            Dual(1.0, (Dual(1.0, (1.0,)),))

    def test_tape_operand_base_refuses_every_function(self) -> None:
        """A tape operand that does not override ``_admath`` is refused by name."""

        class Bare(_TapeOperand):
            """A tape operand without an evaluator."""

            __slots__ = ()

        with self.assertRaisesRegex(AutodiffUnsupportedError, r"admath\.exp"):
            admath.exp(Bare())


class ComparisonWithForeignObjects(unittest.TestCase):
    """Comparisons compare innermost values and defer for foreign operands."""

    def test_equality_defers_for_a_string(self) -> None:
        """``__eq__`` returns NotImplemented, so ``==`` falls back to identity."""
        d = Dual(1.0, (1.0,))
        self.assertIs(d.__eq__("a"), NotImplemented)
        self.assertFalse(d == "a")

    def test_inequality_defers_for_a_string(self) -> None:
        """``__ne__`` returns NotImplemented, so ``!=`` is true for a string."""
        d = Dual(1.0, (1.0,))
        self.assertIs(d.__ne__("a"), NotImplemented)
        self.assertTrue(d != "a")

    def test_inequality_compares_innermost_values(self) -> None:
        """The tangent is ignored: only the primal values are compared."""
        d = Dual(1.0, (5.0,))
        self.assertFalse(d != 1.0)
        self.assertTrue(d != 2.0)
        self.assertFalse(d != Dual(1.0, (-7.0,)))


class MixedOrderArithmetic(unittest.TestCase):
    """A lower-order dual is a constant at the outer level of a higher one.

    With ``a = 2 + e1`` and ``b = (3 + e1) + (1 + 0 e1) e2`` the sum, difference,
    product and quotient act on the value of ``b`` as first-order arithmetic
    and on its e2 tangent by the constant rule.
    """

    def test_sum_in_both_orders(self) -> None:
        """The sum a + b = (5 + 2 e1) + (1 + 0 e1) e2, and b + a is the same."""
        for result in (inner() + outer(), outer() + inner()):
            self.assertEqual(result.order, 2)
            self.assertEqual(result.value.value, 5.0)
            self.assertEqual(result.value.tangent, (2.0,))
            self.assertEqual(result.tangent[0].value, 1.0)
            self.assertEqual(result.tangent[0].tangent, (0.0,))

    def test_difference_in_both_orders(self) -> None:
        """The difference a - b = (-1 + 0 e1) - (1 + 0 e1) e2; b - a is the negative."""
        forward = inner() - outer()
        self.assertEqual(forward.value.value, -1.0)
        self.assertEqual(forward.value.tangent, (0.0,))
        self.assertEqual(forward.tangent[0].value, -1.0)
        backward = outer() - inner()
        self.assertEqual(backward.value.value, 1.0)
        self.assertEqual(backward.tangent[0].value, 1.0)

    def test_product_in_both_orders(self) -> None:
        """The product a b is 6 + 5 e1 with e2 tangent (2 + e1)(1 + 0 e1)."""
        for result in (inner() * outer(), outer() * inner()):
            self.assertEqual(result.value.value, 6.0)
            self.assertEqual(result.value.tangent, (5.0,))
            self.assertEqual(result.tangent[0].value, 2.0)
            self.assertEqual(result.tangent[0].tangent, (1.0,))

    def test_quotient_in_both_orders(self) -> None:
        """The quotient a / b has value (2 + e1)/(3 + e1) = 2/3 + e1 (3 - 2)/9.

        The reversed quotient b / a is the constant-divisor rule: value
        ``(3 + e1)/(2 + e1) = 3/2 + e1 (2 - 3)/4`` and e2 tangent
        ``(1 + 0 e1)/(2 + e1) = 1/2 - e1/4``.
        """
        forward = inner() / outer()
        self.assertAlmostEqual(forward.value.value, 2.0 / 3.0, delta=1e-15)
        self.assertAlmostEqual(forward.value.tangent[0], 1.0 / 9.0, delta=1e-15)
        backward = outer() / inner()
        self.assertAlmostEqual(backward.value.value, 1.5, delta=1e-15)
        self.assertAlmostEqual(backward.value.tangent[0], -0.25, delta=1e-15)
        self.assertAlmostEqual(backward.tangent[0].value, 0.5, delta=1e-15)
        self.assertAlmostEqual(backward.tangent[0].tangent[0], -0.25, delta=1e-15)

    def test_power_with_a_lower_order_base(self) -> None:
        """The power a ** b has value (2 + e1)^(3 + e1) = 8 + 8 (ln 2 + 3/2) e1.

        With ``a`` constant at the outer level the e2 tangent is
        ``a^b ln(a) (1 + 0 e1) = 8 ln 2 + (4 + 8 ln 2 (ln 2 + 3/2)) e1``.
        Two logarithms and a power are involved, so the comparison is relative
        to 1e-12 (a few ulps of each operation).
        """
        result = inner() ** outer()
        k = math.log(2.0) + 1.5
        self.assertAlmostEqual(result.value.value / 8.0, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.value.tangent[0] / (8.0 * k), 1.0, delta=1e-12)
        ln2 = math.log(2.0)
        self.assertAlmostEqual(result.tangent[0].value / (8.0 * ln2), 1.0, delta=1e-12)
        expected = 4.0 + 8.0 * ln2 * k
        self.assertAlmostEqual(
            result.tangent[0].tangent[0] / expected, 1.0, delta=1e-12
        )

    def test_power_with_a_lower_order_exponent(self) -> None:
        """The power b ** a is (3 + e1)^(2 + e1), with a constant at the outer level."""
        result = outer() ** inner()
        k = math.log(3.0) + 2.0 / 3.0
        self.assertAlmostEqual(result.value.value / 9.0, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.value.tangent[0] / (9.0 * k), 1.0, delta=1e-12)

    def test_tangent_length_mismatch_is_refused(self) -> None:
        """Two duals of one order with different tangent lengths do not combine."""
        left = Dual(1.0, (1.0,))
        right = Dual(1.0, (1.0, 2.0))
        operations = {
            "add": lambda: left + right,
            "sub": lambda: left - right,
            "mul": lambda: left * right,
            "truediv": lambda: left / right,
            "pow": lambda: left**right,
        }
        for name, call in operations.items():
            with self.subTest(operation=name):
                with self.assertRaisesRegex(ValueError, "different lengths"):
                    call()

    def test_fsum_with_different_tangent_lengths_is_refused(self) -> None:
        """``admath.fsum`` of duals with unequal tangent lengths is refused."""
        with self.assertRaisesRegex(ValueError, "different lengths"):
            admath.fsum([Dual(1.0, (1.0,)), Dual(2.0, (1.0, 2.0))])

    def test_foreign_operands_are_not_implemented(self) -> None:
        """A string is no constant: every forward and reflected operator defers."""
        d = inner()
        for name in (
            "__add__",
            "__radd__",
            "__sub__",
            "__rsub__",
            "__mul__",
            "__rmul__",
            "__truediv__",
            "__rtruediv__",
            "__pow__",
            "__rpow__",
        ):
            with self.subTest(operator=name):
                self.assertIs(getattr(d, name)("a"), NotImplemented)

    def test_foreign_operands_raise_type_error_in_expressions(self) -> None:
        """Operator syntax with a string ends as a TypeError, not a wrong value."""
        d = inner()
        for call in (
            lambda: d + "a",
            lambda: "a" + d,
            lambda: d - "a",
            lambda: "a" - d,
            lambda: d / "a",
            lambda: "a" / d,
            lambda: d ** "a",
            lambda: "a" ** d,
        ):
            with self.assertRaises(TypeError):
                call()


class ReflectedPowerAndDivisionOfConstants(unittest.TestCase):
    """Constants on the left of ``**`` and ``/`` follow their closed forms."""

    def test_reflected_power_of_zero_has_zero_derivative(self) -> None:
        """0 ** (a + e1) is 0 with derivative 0 for a > 0."""
        result = 0.0 ** Dual(2.0, (1.0,))
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.tangent, (0.0,))

    def test_power_zero_exponent_is_one_with_zero_derivative(self) -> None:
        """(2 + e1) ** 0 is 1 with derivative 0."""
        result = Dual(2.0, (1.0,)) ** 0.0
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.tangent, (0.0,))


class DriverGuards(unittest.TestCase):
    """The derivative drivers refuse a function that returns the wrong object."""

    def test_point_must_be_a_sequence(self) -> None:
        """A string is not a point."""
        with self.assertRaisesRegex(TypeError, "x must be a sequence"):
            value_and_gradient(lambda p: p[0], "ab")  # type: ignore[arg-type]

    def test_output_of_the_wrong_order_is_refused(self) -> None:
        """A second-order dual from a first-order driver is refused."""
        with self.assertRaisesRegex(TypeError, "unexpected order"):
            value_and_gradient(lambda p: outer(), (1.0,))

    def test_output_with_a_wrong_tangent_length_is_refused(self) -> None:
        """A tangent of two entries for a one-dimensional point is refused."""
        with self.assertRaisesRegex(ValueError, "wrong tangent length"):
            value_and_gradient(lambda p: Dual(1.0, (1.0, 2.0)), (1.0,))

    def test_jacobian_needs_a_sequence_output(self) -> None:
        """A scalar result is not a vector of outputs."""
        with self.assertRaisesRegex(TypeError, "must return a sequence"):
            jacobian(lambda p: p[0] * 2.0, (1.0,))  # type: ignore[arg-type,return-value]
        with self.assertRaisesRegex(TypeError, "must return a sequence"):
            jacobian(lambda p: "ab", (1.0,))  # type: ignore[arg-type,return-value]

    def test_hessian_of_a_constant_is_zero(self) -> None:
        """A function that ignores its input has zero gradient and Hessian."""
        value, grad, hess = value_gradient_and_hessian(lambda p: 3.0, (1.0, 2.0))
        self.assertEqual(value, 3.0)
        self.assertEqual(grad, (0.0, 0.0))
        self.assertEqual(hess, ((0.0, 0.0), (0.0, 0.0)))

    def test_hessian_output_of_the_wrong_order_is_refused(self) -> None:
        """A first-order dual from the second-order driver is refused."""
        with self.assertRaisesRegex(TypeError, "unexpected shape"):
            value_gradient_and_hessian(lambda p: Dual(1.0, (1.0,)), (1.0,))

    def test_real_outer_tangent_means_a_zero_hessian_column(self) -> None:
        """A linear function 3 x has outer tangent 3 (a real) and Hessian 0.

        ``Dual(Dual(2, (3,)), (3,))`` is the value 2 with derivative 3 at both
        levels, the image of a linear function; its second derivative is 0.
        """
        value, grad, hess = value_gradient_and_hessian(
            lambda p: Dual(Dual(2.0, (3.0,)), (3.0,)), (1.0,)
        )
        self.assertEqual((value, grad, hess), (2.0, (3.0,), ((0.0,),)))


if __name__ == "__main__":
    unittest.main()
