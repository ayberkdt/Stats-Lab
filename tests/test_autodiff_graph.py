"""Tests of recorded programs and their Taylor recurrences (ADR-0619).

References are independent of the code under test: exact arithmetic with
``Fraction``, derivatives written out by hand, central differences with 60
digits and the Taylor coefficients that ``mpmath`` computes by differentiation.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import mpmath

from uncertis.numerics import Dual, admath
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    gradient,
    hessian,
)
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.autodiff.recurrences import (
    SolutionSeries,
    TaylorRecurrence,
    univariate_coefficients,
)


def _mixed(x):
    """Use every binary operation and several functions."""
    a, b, c = x
    return (
        admath.exp(a * b)
        - admath.sin(c) / (2 + a * a)
        + (a - b) ** 3
        + admath.sqrt(1 + c * c)
        - 3 * a
        + admath.hypot(a, b, c)
        + admath.atan2(b, 2 + a)
    )


class TracedPrograms(unittest.TestCase):
    """A program returns what the function returns, in every arithmetic."""

    def test_value_equals_a_direct_call(self) -> None:
        """Value equals a direct call."""
        rng = random.Random(1)
        program = trace_program(_mixed, 3)
        for _ in range(200):
            x = tuple(rng.uniform(-2.0, 2.0) for _ in range(3))
            self.assertAlmostEqual(program(x), _mixed(x), delta=4e-14)

    def test_fraction_arithmetic_is_exact(self) -> None:
        """Fraction arithmetic is exact."""
        program = trace_program(lambda x: (x[0] - x[1]) * x[0] / (1 + x[1] ** 2), 2)
        a, b = Fraction(3, 7), Fraction(-5, 11)
        self.assertEqual(program((a, b)), (a - b) * a / (1 + b**2))

    def test_gradient_and_hessian_against_hand_written_derivatives(self) -> None:
        """Gradient and hessian against hand written derivatives."""
        program = trace_program(lambda x: x[0] ** 3 * x[1] + admath.exp(x[1]), 2)
        x, y = 1.3, -0.4
        self.assertEqual(
            [float(v) for v in program.gradient().evaluate((x, y))],
            [3 * x**2 * y, x**3 + math.exp(y)],
        )
        second = [float(v) for v in program.hessian().evaluate((x, y))]
        for got, want in zip(
            second, [6 * x * y, 3 * x**2, 3 * x**2, math.exp(y)], strict=True
        ):
            self.assertAlmostEqual(got, want, delta=1e-14)

    def test_gradient_and_hessian_against_the_dual_numbers(self) -> None:
        """Gradient and hessian against the dual numbers."""
        rng = random.Random(2)
        program = trace_program(_mixed, 3)
        first, second = program.gradient(), program.hessian()
        for _ in range(50):
            x = [rng.uniform(-1.5, 1.5) for _ in range(3)]
            for got, want in zip(first.evaluate(x), gradient(_mixed, x), strict=True):
                self.assertAlmostEqual(got, want, delta=1e-12)
            flat = [v for row in hessian(_mixed, x) for v in row]
            for got, want in zip(second.evaluate(x), flat, strict=True):
                self.assertAlmostEqual(got, want, delta=1e-11)

    def test_jacobian_of_selected_inputs(self) -> None:
        """Jacobian of selected inputs."""
        program = trace_program(lambda x: (x[0] * x[2], x[1] - x[2] ** 2), 3)
        jacobian = program.jacobian(wrt=(2, 0))
        self.assertEqual(jacobian.evaluate((2, 3, 5)), (2, 5, -10, 0))

    def test_variational_program_is_the_matrix_product(self) -> None:
        """Variational program is the matrix product."""
        def field(z):
            return (z[1] * z[2], admath.sin(z[1]) - z[2] ** 2)

        rng = random.Random(3)
        program = trace_program(field, 3)
        full = program.variational((1, 2), 2)
        self.assertEqual(full.dimension, 7)
        for _ in range(20):
            z = [rng.uniform(-1, 1) for _ in range(3)]
            v = [[rng.uniform(-1, 1) for _ in range(2)] for _ in range(2)]
            out = full.evaluate([*z, *v[0], *v[1]])
            a = [[z[2], z[1]], [math.cos(z[1]), -2 * z[2]]]
            product = [
                sum(a[i][k] * v[k][j] for k in range(2))
                for i in range(2)
                for j in range(2)
            ]
            for got, want in zip(out, [*field(z), *product], strict=True):
                self.assertAlmostEqual(got, want, delta=1e-14)

    def test_common_operations_are_recorded_once(self) -> None:
        """Common operations are recorded once."""
        program = trace_program(lambda x: (x[0] * x[1], x[0] * x[1] + 1), 2)
        self.assertEqual(program.operation_count, 2)

    def test_constants_are_folded_only_when_exact(self) -> None:
        """Constants are folded only when exact."""
        # 1/3 is not a double, so the division stays an operation of the program.
        program = trace_program(lambda x: x[0] * (admath.exp(0 * x[0]) / 3), 1)
        self.assertEqual(program((Fraction(1),)) * 3, 1)

    def test_a_branch_on_a_variable_is_refused(self) -> None:
        """A branch on a variable is refused."""
        with self.assertRaises(AutodiffUnsupportedError):
            trace_program(lambda x: x[0] if x[0] > 0 else -x[0], 1)
        with self.assertRaises(AutodiffUnsupportedError):
            trace_program(lambda x: math.sin(float(x[0])), 1)

    def test_results_of_another_recording_are_refused(self) -> None:
        """Results of another recording are refused."""
        kept = []
        trace_program(lambda x: kept.append(x[0]) or x[0], 1)
        with self.assertRaises(ValueError):
            trace_program(lambda x: kept[0] + x[0], 1)

    def test_wrong_number_of_inputs(self) -> None:
        """Wrong number of inputs."""
        with self.assertRaises(ValueError):
            trace_program(_mixed, 3)((1.0, 2.0))
        with self.assertRaises(TypeError):
            trace_program(lambda x: "text", 1)

    def test_dual_numbers_run_through_a_program(self) -> None:
        """Dual numbers run through a program."""
        program = trace_program(lambda x: x[0] ** 2 * admath.log(x[0]), 1)
        value = program((Dual(2.0, (1.0,)),))
        self.assertAlmostEqual(value.tangent[0], 4 * math.log(2) + 2, delta=1e-14)


FUNCTIONS = {
    "exp": (lambda m, x: m.exp(x), 0.3),
    "expm1": (lambda m, x: m.expm1(x), 0.3),
    "log": (lambda m, x: m.log(x), 1.7),
    "log1p": (lambda m, x: m.log1p(x), 0.4),
    "sqrt": (lambda m, x: m.sqrt(x), 2.3),
    "sin": (lambda m, x: m.sin(x), 0.8),
    "cos": (lambda m, x: m.cos(x), 0.8),
    "tan": (lambda m, x: m.tan(x), 0.5),
    "asin": (lambda m, x: m.asin(x), 0.4),
    "acos": (lambda m, x: m.acos(x), 0.4),
    "atan": (lambda m, x: m.atan(x), 0.9),
    "sinh": (lambda m, x: m.sinh(x), 0.6),
    "cosh": (lambda m, x: m.cosh(x), 0.6),
    "tanh": (lambda m, x: m.tanh(x), 0.6),
    "erf": (lambda m, x: m.erf(x), 0.5),
    "erfc": (lambda m, x: m.erfc(x), 0.5),
    "power": (lambda m, x: x**2.5, 1.4),
    "inverse": (lambda m, x: x**-3, 1.4),
    "integer power at zero": (lambda m, x: x**5, 0.0),
    "nested": (lambda m, x: m.exp(m.sin(x)) / (1 + x * x), 0.7),
}


class TaylorCoefficients(unittest.TestCase):
    """The recurrences give ``f^(k)(x)/k!``."""

    def test_functions_against_mpmath(self) -> None:
        """Functions against mpmath."""
        order = 12
        with mpmath.workdps(60):
            for name, (function, point) in FUNCTIONS.items():
                with self.subTest(name=name):
                    program = trace_program(lambda x, f=function: f(admath, x[0]), 1)
                    got = univariate_coefficients(program, point, order)[0]
                    want = mpmath.taylor(
                        lambda x, f=function: f(mpmath, x), mpmath.mpf(point), order
                    )
                    for g, w in zip(got, want, strict=True):
                        self.assertLess(abs(g - w), 1e-14 * max(1, abs(w)))

    def test_exact_coefficients_of_a_rational_function(self) -> None:
        """Exact coefficients of a rational function."""
        program = trace_program(lambda x: 1 / (1 - x[0]), 1)
        got = univariate_coefficients(program, Fraction(1, 2), 6)[0]
        self.assertEqual(got, [Fraction(2) ** (k + 1) for k in range(7)])

    def test_product_and_quotient_of_series(self) -> None:
        """Product and quotient of series."""
        program = trace_program(lambda x: (x[0] * x[1], x[0] / x[1]), 2)
        recurrence = TaylorRecurrence(program)
        u = [Fraction(v) for v in (1, 2, 3, 4)]
        v = [Fraction(v) for v in (2, 1, 0, -1)]
        recurrence.start([u[0], v[0]])
        for k in range(1, 4):
            recurrence.inputs[0].append(u[k])
            recurrence.inputs[1].append(v[k])
            recurrence.advance(k)
        product, quotient = recurrence.outputs
        self.assertEqual(product, [2, 5, 8, 10])
        back = [sum(quotient[i] * v[k - i] for i in range(k + 1)) for k in range(4)]
        self.assertEqual(back, u)

    def test_absolute_value_needs_a_sign(self) -> None:
        """Absolute value needs a sign."""
        program = trace_program(lambda x: abs(x[0]), 1)
        self.assertEqual(univariate_coefficients(program, -2.0, 2)[0], [2.0, -1.0, 0.0])
        with self.assertRaises(ValueError):
            univariate_coefficients(program, 0.0, 2)

    def test_series_of_a_differential_equation(self) -> None:
        """Series of a differential equation."""
        # y' = t + y, y(0) = 1 has y = 2 e^t - t - 1.
        program = trace_program(lambda z: (z[0] + z[1],), 2)
        series = SolutionSeries(program, states=(1,), time=0)
        got = series.expand([Fraction(0), Fraction(1)], 8)[0]
        want = [
            Fraction(2, math.factorial(k)) - (k == 1) - (k == 0) for k in range(9)
        ]
        self.assertEqual(got, want)

    def test_constant_slopes(self) -> None:
        """Constant slopes."""
        program = trace_program(lambda z: (3, z[2]), 3)
        series = SolutionSeries(program, states=(1, 2), time=0)
        with self.assertRaises(ValueError):
            SolutionSeries(program, states=(1,))
        got = series.expand([0.0, 1.0, 2.0], 3)
        self.assertEqual([list(c) for c in got][0], [1.0, 3.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
