"""Guard branches of reverse-mode variables and their drivers.

Operators and ``admath`` functions are exercised inside the recording function
of a driver, the only place a variable exists. Operands that are neither real
nor a variable must be deferred (``NotImplemented``), a dual must be refused
by name, and variables of two tapes must not be combined. The one numerical
case, ``x ** Fraction(1, 2)`` at ``x = 4``, has the closed form value ``2`` and
derivative ``1 / (2 sqrt(4)) = 1/4``.

References:
    [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3]. Expected
    values are closed forms in each docstring.

"""

from __future__ import annotations

import unittest
from fractions import Fraction

from uncertis.numerics import (
    AutodiffUnsupportedError,
    Dual,
    admath,
    reverse_gradient,
    reverse_value_and_gradient,
    vector_jacobian_product,
)


def record(call, point=(1.0,)):
    """Run ``call(variables)`` on a tape and return what it produced.

    The result of ``call`` is stored by the recording function, which returns
    the first variable so that the driver accepts it.
    """
    box = []

    def function(variables):
        """Store ``call(variables)`` and return the first variable."""
        box.append(call(variables))
        return variables[0]

    reverse_gradient(function, point)
    return box[0]


class UnsupportedFunctionName(unittest.TestCase):
    """A function name without a reverse rule is refused by name."""

    def test_unknown_name_is_refused(self) -> None:
        """Asking a variable for an admath function it has no rule for raises."""
        with self.assertRaisesRegex(AutodiffUnsupportedError, "nosuch in reverse"):
            reverse_gradient(lambda p: p[0]._admath("nosuch", (p[0],)), (1.0,))


class ComparisonWithForeignObjects(unittest.TestCase):
    """Comparisons look at innermost values and defer for foreign operands."""

    def test_equality_and_inequality_defer_for_a_string(self) -> None:
        """``__eq__`` and ``__ne__`` return NotImplemented for a string."""
        eq = record(lambda p: p[0].__eq__("a"))
        ne = record(lambda p: p[0].__ne__("a"))
        self.assertIs(eq, NotImplemented)
        self.assertIs(ne, NotImplemented)

    def test_equality_ignores_the_derivative(self) -> None:
        """A variable equals a number with the same value."""
        self.assertTrue(record(lambda p: p[0] == 1.0))
        self.assertTrue(record(lambda p: p[0] != 2.0))


class ForeignOperands(unittest.TestCase):
    """A string defers and a dual is refused, for every operator."""

    NAMES = (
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
    )

    def test_a_string_is_not_implemented(self) -> None:
        """Every forward and reflected operator returns NotImplemented."""
        for name in self.NAMES:
            with self.subTest(operator=name):
                result = record(lambda p, name=name: getattr(p[0], name)("a"))
                self.assertIs(result, NotImplemented)

    def test_a_dual_is_refused_by_name(self) -> None:
        """Mixing reverse and forward mode raises with the advice to use hessian."""
        dual = Dual(1.0, (1.0,))
        for name in self.NAMES:
            with self.subTest(operator=name):
                with self.assertRaisesRegex(
                    AutodiffUnsupportedError, "cannot be combined with a Dual"
                ):
                    record(lambda p, name=name: getattr(p[0], name)(dual))


class ExponentTypes(unittest.TestCase):
    """The power rule accepts any real constant, not only float and int."""

    def test_fraction_exponent_follows_the_power_rule(self) -> None:
        """d/dx x^(1/2) at x = 4 is 1/4 and the value is 2.

        The exponent is a ``Fraction``, which is neither ``float`` nor ``int``
        and takes the general constant path; the partial is ``c a^(c-1) =
        0.5 * 4**(-0.5) = 0.25``. The ``math.pow`` calls are exact for these
        inputs (a square root of a perfect square), so equality is demanded.
        """
        value, grad = reverse_value_and_gradient(
            lambda p: p[0] ** Fraction(1, 2), (4.0,)
        )
        self.assertEqual(value, 2.0)
        self.assertEqual(grad, (0.25,))


class MixedTapes(unittest.TestCase):
    """Variables of different tapes, or an outsider, are refused."""

    def test_hypot_of_two_tapes_is_refused(self) -> None:
        """An inner recording must not capture a variable of the outer one."""

        def outer(p):
            """Differentiate an inner function that uses the outer variable."""
            return reverse_gradient(lambda q: admath.hypot(q[0], p[0]), (3.0,))[0]

        with self.assertRaisesRegex(AutodiffUnsupportedError, "different tapes"):
            reverse_gradient(outer, (4.0,))

    def test_hypot_with_a_dual_is_refused(self) -> None:
        """A dual among the coordinates is refused by name."""
        with self.assertRaisesRegex(AutodiffUnsupportedError, "Dual"):
            reverse_gradient(lambda p: admath.hypot(p[0], Dual(1.0, (1.0,))), (1.0,))

    def test_hypot_with_a_string_is_refused(self) -> None:
        """A non-numeric coordinate is a TypeError that names the type."""
        with self.assertRaisesRegex(TypeError, "must be numbers, got str"):
            reverse_gradient(lambda p: admath.hypot(p[0], "a"), (1.0,))

    def test_output_of_another_tape_is_refused(self) -> None:
        """A variable kept from an earlier recording is not an output."""
        kept = []

        def first(p):
            """Keep the variable of this tape and return it."""
            kept.append(p[0])
            return p[0]

        reverse_gradient(first, (1.0,))
        with self.assertRaisesRegex(TypeError, "another tape"):
            reverse_gradient(lambda p: kept[0], (1.0,))


class VectorJacobianProductGuards(unittest.TestCase):
    """The cotangent must be a finite sequence of one weight per output."""

    def test_cotangent_must_be_a_sequence(self) -> None:
        """A string, or a bare number, is not a cotangent."""
        for bad in ("ab", 1.0):
            with self.subTest(cotangent=bad):
                with self.assertRaisesRegex(TypeError, "cotangent must be a sequence"):
                    vector_jacobian_product(
                        lambda p: [p[0], p[0]],
                        (1.0,),
                        bad,  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
