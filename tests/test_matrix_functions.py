"""Tests of the triangular form and of functions of matrices."""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any

from uncertis.numerics import AutodiffUnsupportedError, admath
from uncertis.numerics.differential_algebra import ComplexSeries, complex_expansion
from uncertis.numerics.linalg import singular_value_decomposition
from uncertis.numerics.spectral import (
    BranchCutError,
    function_condition,
    function_derivative,
    matrix_function,
    matrix_function_with_error,
    matrix_logarithm,
    matrix_power,
    matrix_sign,
    matrix_square_root,
    schur_form,
    spectral_projector,
)

UNIT = 2.0**-53
Rows = Sequence[Sequence[Any]]


def times(a: Rows, b: Rows) -> list[list[Any]]:
    """Return a product of matrices."""
    columns = list(zip(*b, strict=True))
    return [
        [sum(x * y for x, y in zip(row, c, strict=True)) for c in columns] for row in a
    ]


def minus(a: Rows, b: Rows) -> list[list[Any]]:
    """Return a difference of matrices."""
    return [
        [x - y for x, y in zip(r, s, strict=True)] for r, s in zip(a, b, strict=True)
    ]


def size(a: Rows) -> float:
    """Return the norm of Frobenius."""
    return math.sqrt(math.fsum(abs(v) ** 2 for row in a for v in row))


def turned(a: Rows) -> list[list[Any]]:
    """Return the transpose."""
    return [list(row) for row in zip(*a, strict=True)]


def unit(n: int) -> list[list[float]]:
    """Return the unit matrix."""
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def gaussian(rng: random.Random, n: int) -> list[list[float]]:
    """Return a matrix with normal entries."""
    return [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]


def whole_pair(rng: random.Random, n: int) -> tuple[list[list[int]], list[list[int]]]:
    """Return a matrix of whole numbers and its inverse, also of whole numbers."""
    a = [[int(i == j) for j in range(n)] for i in range(n)]
    b = [[int(i == j) for j in range(n)] for i in range(n)]
    for _ in range(2 * n):
        i, j = rng.sample(range(n), 2)
        c = rng.choice((-1, 1))
        a[i] = [x + c * y for x, y in zip(a[i], a[j], strict=True)]
        for row in b:
            row[j] -= c * row[i]
    return a, b


class SeriesTests(unittest.TestCase):
    """Power series with complex coefficients."""

    def test_against_integrals_of_cauchy(self) -> None:
        """Coefficients from values on a circle."""
        programs: dict[str, Callable[[Any], Any]] = {
            name: getattr(admath, name)
            for name in (
                "exp expm1 log log1p log2 log10 sqrt sin cos tan sinh cosh tanh "
                "asin acos atan"
            ).split()
        }
        programs |= {
            "power": lambda x: x**0.3,
            "whole": lambda x: x**-3 + x**4,
            "base": lambda x: 2.0**x,
            "both": lambda x: x**x,
            "quotient": lambda x: (1 + x) / (2 - x * x) - 3 / x,
        }
        center, radius, count = 0.4 + 0.7j, 0.15, 64
        turns = [cmath.exp(2j * math.pi * k / count) for k in range(count)]
        for name, program in programs.items():
            with self.subTest(function=name):
                found = complex_expansion(program, center, 5)
                values = [
                    complex_expansion(program, center + radius * z, 0)[0] for z in turns
                ]
                for k in range(6):
                    direct = sum(
                        v * z**-k for v, z in zip(values, turns, strict=True)
                    ) / (count * radius**k)
                    self.assertLess(abs(found[k] - direct), 1e-9)

    def test_operators_and_refusals(self) -> None:
        """Constants, orders and functions without a rule."""
        x = ComplexSeries((1.0, 1.0, 0.0))
        self.assertEqual((2 - x).coefficients, (1.0, -1.0, 0.0))
        self.assertEqual((+x - 1).coefficients, (0.0, 1.0, 0.0))
        self.assertEqual((Fraction(1, 2) * x).coefficients, (0.5, 0.5, 0.0))
        self.assertEqual(complex_expansion(lambda _: 3.0, 0.0, 2), (3.0, 0.0, 0.0))
        self.assertTrue(x)
        self.assertIn("ComplexSeries", repr(x))
        with self.assertRaises(ValueError):
            ComplexSeries(())
        with self.assertRaises(ValueError):
            x + ComplexSeries((1.0, 2.0))
        with self.assertRaises(ValueError):
            complex_expansion(admath.exp, 0.0, -1)
        with self.assertRaises(TypeError):
            float(x)
        with self.assertRaises(TypeError):
            x + "1"
        with self.assertRaises(ZeroDivisionError):
            1 / (x - 1)
        with self.assertRaises(ValueError):
            admath.log(x - 1)
        with self.assertRaises(ValueError):
            (x - 1) ** 0.5
        with self.assertRaises(AutodiffUnsupportedError):
            admath.lgamma(x)


class TriangularFormTests(unittest.TestCase):
    """``A = Q T Q*`` and projections."""

    def test_random_and_special_matrices(self) -> None:
        """Residual, unitary factor and triangle."""
        rng = random.Random(1)
        cases: list[Rows] = [gaussian(rng, n) for n in (1, 2, 3, 5, 8, 13, 25)]
        cases.append(
            [
                [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(9)]
                for _ in range(9)
            ]
        )
        n = 9
        cases.append([[float(j == (i + 1) % n) for j in range(n)] for i in range(n)])
        cases.append([[float(j == i - 1) for j in range(n)] for i in range(n)])
        cases.append([[0.0] * 4 for _ in range(4)])
        cases.append([[1e-200 * v for v in row] for row in gaussian(rng, 4)])
        cases.append(
            [
                [float(n - max(i, j)) if i <= j + 1 else 0.0 for j in range(n)]
                for i in range(n)
            ]
        )
        for a in cases:
            n = len(a)
            form = schur_form(a)
            q, t = form.unitary, form.triangular
            back = [[complex(v).conjugate() for v in c] for c in zip(*q, strict=True)]
            self.assertLessEqual(
                size(minus(times(times(q, t), back), a)), 10 * n * UNIT * size(a)
            )
            self.assertLess(
                size(minus(times(back, q), unit(n))), 10 * n * UNIT + 1e-300
            )
            self.assertFalse(any(t[i][j] for i in range(n) for j in range(i)))

    def test_order_of_eigenvalues(self) -> None:
        """Wanted eigenvalues come first, and the matrix stays the same."""
        rng = random.Random(2)
        a = gaussian(rng, 12)
        form = schur_form(a, first=lambda z: z.real < 0.0)
        signs = [z.real < 0.0 for z in form.eigenvalues]
        self.assertEqual(signs, sorted(signs, reverse=True))
        q, t = form.unitary, form.triangular
        back = [[v.conjugate() for v in c] for c in zip(*q, strict=True)]
        self.assertLess(size(minus(times(times(q, t), back), a)), 1e-13)
        self.assertAlmostEqual(
            sum(form.eigenvalues).real, sum(a[i][i] for i in range(12)), delta=1e-13
        )
        symmetric = [
            [x + y for x, y in zip(r, c, strict=True)]
            for r, c in zip(a, turned(a), strict=True)
        ]
        self.assertLess(schur_form(symmetric).departure, 1e-13)
        self.assertGreater(form.departure, 1.0)

    def test_projections(self) -> None:
        """A projection that commutes with the matrix and has the right rank."""
        rng = random.Random(3)
        for n in (2, 5, 10):
            a = gaussian(rng, n)
            p = spectral_projector(a, lambda z: z.real < 0.0)
            self.assertFalse(any(isinstance(v, complex) for row in p for v in row))
            self.assertLessEqual(size(minus(times(p, p), p)), 1e-12 * size(p) ** 2)
            self.assertLessEqual(size(minus(times(a, p), times(p, a))), 1e-12 * size(p))
            rank = sum(z.real < 0.0 for z in schur_form(a).eigenvalues)
            self.assertAlmostEqual(sum(p[i][i] for i in range(n)), rank, delta=1e-11)
        self.assertEqual(
            spectral_projector([[1.0, 2.0], [0.0, 3.0]], lambda _: True),
            ((1.0, 0.0), (0.0, 1.0)),
        )
        self.assertEqual(spectral_projector([[1.0]], lambda _: False), ((0.0,),))
        exact = spectral_projector([[1.0, 2.0], [0.0, 3.0]], lambda z: z.real < 2.0)
        self.assertLess(size(minus(exact, [[1.0, -1.0], [0.0, 0.0]])), 1e-15)
        with self.assertRaises(ArithmeticError):
            answers = iter((True, False))
            spectral_projector([[1.0, 1.0], [0.0, 1.0]], lambda _: next(answers))

    def test_wrong_input_is_refused(self) -> None:
        """Shapes and numbers."""
        for a in ([[1.0, 2.0]], [[math.nan]], []):
            with self.assertRaises(ValueError):
                schur_form(a)


class FunctionTests(unittest.TestCase):
    """Functions against closed forms."""

    def test_known_eigenvectors(self) -> None:
        """``V f(D) V^(-1)`` with whole numbers in ``V`` and its inverse."""
        rng = random.Random(4)
        programs = {
            "exp": (admath.exp, cmath.exp),
            "cos": (admath.cos, cmath.cos),
            "log": (admath.log, cmath.log),
            "root": (admath.sqrt, cmath.sqrt),
            "inverse": (lambda x: 1 / x, lambda x: 1 / x),
        }
        for number in range(40):
            n = rng.randint(2, 7)
            v, w = whole_pair(rng, n)
            values = [Fraction(rng.randint(1, 60), 16) for _ in range(n)]
            exact = times(
                [[x * d for x, d in zip(row, values, strict=True)] for row in v], w
            )
            a = [[float(x) for x in row] for row in exact]
            name = list(programs)[number % len(programs)]
            program, scalar = programs[name]
            wanted = times(
                [
                    [
                        x * scalar(float(d)).real
                        for x, d in zip(row, values, strict=True)
                    ]
                    for row in v
                ],
                w,
            )
            found = matrix_function(program, a)
            condition = function_condition(program, a).relative
            error = size(minus(found, wanted)) / size(wanted)
            self.assertLess(error, 50 * n * UNIT * max(condition, size(v) * size(w)))
            if name == "log":
                self.assertLess(
                    size(minus(matrix_logarithm(a), wanted)), 1e-11 * size(wanted)
                )
            if name == "root":
                self.assertLess(
                    size(minus(matrix_square_root(a), wanted)), 1e-11 * size(wanted)
                )

    def test_blocks_of_jordan(self) -> None:
        """Equal and nearly equal eigenvalues need derivatives."""
        for gap in (0.0, 1e-13, 1e-9, 1e-5, 1e-2):
            a = [[2.0, 1.0, 0.0], [0.0, 2.0 + gap, 1.0], [0.0, 0.0, 2.0 + 2.0 * gap]]
            found = matrix_function(admath.exp, a)
            top = math.exp(2.0)
            first = top * (math.expm1(gap) / gap if gap else 1.0)
            second = 0.5 * top * ((math.expm1(gap) / gap) ** 2 if gap else 1.0)
            self.assertAlmostEqual(found[0][1], first, delta=1e-13)
            self.assertAlmostEqual(found[0][2], second, delta=1e-13)
            self.assertEqual(found[2][0], 0.0)

    def test_matrices_far_from_normal(self) -> None:
        """An inverse against fractions, where one fixed grouping loses digits."""
        rng = random.Random(5)
        worst = 0.0
        for _ in range(40):
            n = 7
            a = [
                [
                    Fraction(rng.randint(-48, 48), 16)
                    if j > i
                    else Fraction(rng.randint(-24, 24), 16) * (i == j)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            shifted = [
                [v - 7 * (i == j) for j, v in enumerate(r)] for i, r in enumerate(a)
            ]
            exact = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
            for i in reversed(range(n)):
                for k in range(i + 1, n):
                    exact[i] = [
                        x - shifted[i][k] * y
                        for x, y in zip(exact[i], exact[k], strict=True)
                    ]
                exact[i] = [x / shifted[i][i] for x in exact[i]]
            found, error = matrix_function_with_error(lambda x: 1 / (x - 7), a)
            gap = size(
                [
                    [float(p - Fraction(q)) for p, q in zip(r, s, strict=True)]
                    for r, s in zip(exact, found, strict=True)
                ]
            )
            whole = size([[float(v) for v in row] for row in exact])
            self.assertLess(gap, 4.0 * error)
            worst = max(worst, gap / whole)
        self.assertLess(worst, 1e-13)

    def test_identities(self) -> None:
        """Logarithm, roots, powers, sine and cosine, and the sign."""
        rng = random.Random(6)
        for n in (2, 4, 9):
            g = gaussian(rng, n)
            a = minus(
                times(g, turned(g)),
                [[-0.3 * (i == j) for j in range(n)] for i in range(n)],
            )
            root = matrix_square_root(a)
            self.assertLess(size(minus(times(root, root), a)), 1e-13 * size(a))
            back = matrix_function(admath.exp, matrix_logarithm(a))
            self.assertLess(size(minus(back, a)), 1e-13 * size(a))
            third = matrix_power(a, 1.0 / 3.0)
            self.assertLess(
                size(minus(times(times(third, third), third), a)), 1e-12 * size(a)
            )
            inverse = matrix_power(a, -2)
            self.assertLess(
                size(minus(times(times(a, a), inverse), unit(n))),
                1e-11 * size(inverse) * size(a) ** 2,
            )
            s, c = matrix_function(admath.sin, g), matrix_function(admath.cos, g)
            total = minus(times(s, s), [[-v for v in row] for row in times(c, c)])
            self.assertLess(size(minus(total, unit(n))), 1e-13 * size(s) ** 2)
            sign = matrix_sign(g)
            self.assertLess(
                size(minus(times(sign, sign), unit(n))), 1e-11 * size(sign) ** 2
            )
            self.assertLess(
                size(minus(times(sign, g), times(g, sign))), 1e-11 * size(sign)
            )
        self.assertEqual(
            matrix_power([[2.0, 0.0], [0.0, 3.0]], 3), ((8.0, 0.0), (0.0, 27.0))
        )
        self.assertEqual(
            matrix_power([[0.0, 1.0], [0.0, 0.0]], 0), ((1.0, 0.0), (0.0, 1.0))
        )

    def test_rotations_and_complex_results(self) -> None:
        """A quarter turn has a real logarithm and a real root."""
        turn = ((0.0, -1.0), (1.0, 0.0))
        half = 0.5 * math.pi
        self.assertLess(
            size(minus(matrix_logarithm(turn), ((0.0, -half), (half, 0.0)))), 1e-14
        )
        root = matrix_square_root(turn)
        self.assertLess(
            size(
                minus(root, [[math.sqrt(0.5), -math.sqrt(0.5)], [math.sqrt(0.5)] * 2])
            ),
            1e-14,
        )
        found = matrix_function(lambda x: x**0.5, ((-4.0, 0.0), (0.0, 9.0)))
        self.assertAlmostEqual(abs(found[0][0] - 2j), 0.0, delta=1e-15)

    def test_branch_cuts_are_reported(self) -> None:
        """Logarithms and roots that do not exist, and signs on the axis."""
        for a in ([[-1.0, 0.0], [0.0, 2.0]], [[0.0, 1.0], [0.0, 0.0]], [[0.0]]):
            with self.assertRaises(BranchCutError):
                matrix_logarithm(a)
        with self.assertRaises(BranchCutError):
            matrix_square_root([[0.0, 1.0], [0.0, 0.0]])
        with self.assertRaises(BranchCutError):
            matrix_square_root([[-1.0]])
        with self.assertRaises(BranchCutError):
            matrix_power([[-1.0]], 0.5)
        with self.assertRaises(BranchCutError):
            matrix_sign([[0.0, -1.0], [1.0, 0.0]])
        with self.assertRaises(ZeroDivisionError):
            matrix_power([[1.0, 1.0], [1.0, 1.0]], -1)
        with self.assertRaises(ValueError):
            matrix_power([[1.0]], math.inf)
        root = matrix_square_root([[0.0, 1.0], [0.0, 4.0]])
        self.assertEqual(root, ((0.0, 0.5), (0.0, 2.0)))


class ChangeTests(unittest.TestCase):
    """Derivatives and condition numbers."""

    def test_derivatives_with_closed_forms(self) -> None:
        """Square, inverse and exponential."""
        rng = random.Random(7)
        for n in (1, 3, 6):
            a, e = gaussian(rng, n), gaussian(rng, n)
            found = function_derivative(lambda x: x * x, a, e)
            wanted = [
                [p + q for p, q in zip(r, s, strict=True)]
                for r, s in zip(times(a, e), times(e, a), strict=True)
            ]
            self.assertLess(size(minus(found, wanted)), 1e-13 * size(wanted))
            inverse = matrix_power(a, -1)
            found = function_derivative(lambda x: 1 / x, a, e)
            wanted = [[-v for v in row] for row in times(times(inverse, e), inverse)]
            self.assertLess(
                size(minus(found, wanted)), 1e-11 * size(inverse) ** 2 * size(e)
            )
            step = 1e-5
            up = matrix_function(
                admath.exp, minus(a, [[-step * v for v in row] for row in e])
            )
            down = matrix_function(
                admath.exp, minus(a, [[step * v for v in row] for row in e])
            )
            found = function_derivative(admath.exp, a, e)
            wanted = [[v / (2.0 * step) for v in row] for row in minus(up, down)]
            self.assertLess(size(minus(found, wanted)), 1e-8 * size(wanted))
        with self.assertRaises(ValueError):
            function_derivative(admath.exp, [[1.0]], unit(2))

    def test_condition(self) -> None:
        """Values that are known: a normal matrix and a small block."""
        # For normal matrices the largest divided difference of the eigenvalues.
        turn = ((0.6, -0.8), (0.8, 0.6))
        a = times(times(turn, [[1.0, 0.0], [0.0, 3.0]]), turned(turn))
        found = function_condition(admath.exp, a)
        self.assertAlmostEqual(found.absolute, math.exp(3.0), delta=1e-2)
        relative = (
            math.exp(3.0) * math.sqrt(10.0) / math.hypot(math.exp(1), math.exp(3))
        )
        self.assertAlmostEqual(found.relative, relative, delta=1e-2)
        self.assertAlmostEqual(size(found.direction), 1.0, delta=1e-12)
        # The identity function has the condition one.
        rng = random.Random(8)
        found = function_condition(lambda x: 1 * x, gaussian(rng, 5))
        self.assertAlmostEqual(found.relative, 1.0, delta=1e-12)
        # A change in the lower corner of a small block has the largest effect on x^2.
        found = function_condition(lambda x: x * x, [[0.0, 10.0], [0.0, 0.0]])
        self.assertAlmostEqual(found.absolute, 10.0 * math.sqrt(2.0), delta=0.05)
        with self.assertRaises(ValueError):
            function_condition(admath.exp, [[1.0]], steps=0)

    def test_condition_against_the_whole_map(self) -> None:
        """The largest singular value of the matrix of the derivative."""
        rng = random.Random(10)
        for program in (admath.sin, admath.exp, lambda x: 1 / (x - 5)):
            n = 4
            a = gaussian(rng, n)
            a[0][1], a[1][0] = 6.0, -3.0
            columns = []
            for i in range(n):
                for j in range(n):
                    e = [[float((p, q) == (i, j)) for q in range(n)] for p in range(n)]
                    image = function_derivative(program, a, e)
                    columns.append([v for row in image for v in row])
            exact = singular_value_decomposition(
                tuple(map(tuple, columns))
            ).singular_values[0]
            found = function_condition(program, a).absolute
            self.assertAlmostEqual(found / exact, 1.0, delta=2e-3)

    def test_the_condition_is_reached(self) -> None:
        """The direction in the result has the effect that is claimed."""
        rng = random.Random(9)
        a = gaussian(rng, 5)
        found = function_condition(admath.sin, a)
        effect = function_derivative(admath.sin, a, found.direction)
        self.assertAlmostEqual(size(effect) / found.absolute, 1.0, delta=1e-9)
        for _ in range(20):
            e = gaussian(rng, 5)
            self.assertLess(
                size(function_derivative(admath.sin, a, e)) / size(e),
                1.02 * found.absolute,
            )


if __name__ == "__main__":
    unittest.main()
