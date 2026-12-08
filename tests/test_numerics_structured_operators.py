"""Tests of the circulant and Toeplitz operators and the circulant covariance.

Products are compared with the dense matrix multiplied in rational
arithmetic (``tests/convolution_reference.py``), eigenvalues with the exact
discrete Fourier sum (``tests/fourier_reference.py``), solves with Gaussian
elimination in rational arithmetic and with the Levinson recursion of
``uncertis.measurement.inference``, which shares no code with the operators.
Neither reference module imports the library.

What an iterative solve costs is measured here, not assumed: the tests read
the iteration counts and the true residual that the solver reports for the
plain and the preconditioned systems.

References:
    [EQ-NUM-CIRC-001], [EQ-NUM-CIRC-002], [EQ-NUM-TOEP-001],
    [EQ-NUM-TOEP-002], [REF-STRANG-1986], [REF-CHAN-1988],
    [REF-CHAN-NG-1996].

"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import unittest
from fractions import Fraction

import convolution_reference as reference
import fourier_reference

from uncertis.measurement.inference.structured_covariance import SymmetricToeplitz
from uncertis.numerics.linalg import (
    CountingOperator,
    DenseCovariance,
    adjoint_test,
    conjugate_gradient,
    is_covariance_factor,
    require_operator,
    stochastic_lanczos_logdet,
)
from uncertis.numerics.transforms import (
    CirculantCovariance,
    CirculantOperator,
    ToeplitzOperator,
    chan_circulant,
    strang_circulant,
)

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"
U = reference.UNIT_ROUNDOFF
ORDERS = (1, 2, 3, 4, 5, 7, 8, 16, 31, 32, 63, 64, 100, 127, 128)
METHODS = ("direct", "fft")


def reals(n: int, seed: int) -> list[float]:
    """Return ``n`` reals in ``(-1, 1)`` from a seeded generator."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def small_integers(n: int, seed: int) -> list[float]:
    """Return ``n`` integers in ``-3 .. 3`` as floats."""
    rng = random.Random(seed)
    return [float(rng.randint(-3, 3)) for _ in range(n)]


def symmetric_column(n: int, seed: int) -> list[float]:
    """Return a first column with ``c_j == c_(n-j)``."""
    column = reals(n, seed)
    for j in range(1, n):
        column[n - j] = column[j]
    return column


def dominant_column(n: int, seed: int, symmetric: bool = False) -> list[float]:
    """Return an integer column whose first entry dominates the others."""
    column = small_integers(n, seed)
    if symmetric:
        for j in range(1, n):
            column[n - j] = column[j]
    column[0] = 4.0 * n
    return column


def wrapped_geometric(n: int, ratio: float) -> list[float]:
    """Return the covariance of a first-order autoregression on a ring.

    ``c_j = (r^j + r^(n-j)) / (1 - r^n)``: the geometric covariance summed
    over the windings of the ring. It is symmetric exactly, because the
    sum of two floats does not depend on their order, and positive definite.
    """
    return [(ratio**j + ratio ** (n - j)) / (1.0 - ratio**n) for j in range(n)]


def toeplitz_column(kind: str, n: int) -> list[float]:
    """Return the first column of a symmetric positive definite matrix."""
    if kind == "power":
        return [2.0] + [(1.0 + j) ** -1.5 for j in range(1, n)]
    if kind == "geometric":
        return [0.9**j for j in range(n)]
    if kind == "gaussian":
        return [
            math.exp(-((j / 4.0) ** 2)) + (0.05 if j == 0 else 0.0) for j in range(n)
        ]
    raise ValueError(kind)


def norm(values) -> float:
    """Return the Euclidean norm."""
    return math.sqrt(math.fsum(value * value for value in values))


class ProductTestCase(unittest.TestCase):
    """Assertions against a product formed in rational arithmetic."""

    def assert_product(self, got, matrix, vector, method, generator, size, label):
        """Compare a computed product with the exact one, entry by entry.

        The direct method is held to the bound of its own products; the
        transform method to the normwise threshold of the reference module.
        """
        exact = reference.matrix_vector(matrix, vector)
        self.assertEqual(len(got), len(exact), label)
        x = [Fraction(value) for value in vector]
        normwise = reference.transform_budget_squared(generator, vector, size)
        for i, (value, truth) in enumerate(zip(got, exact, strict=True)):
            self.assertIs(type(value), float, label)
            error = abs(Fraction(value) - truth)
            if method == "direct":
                weight = sum(abs(a) * abs(b) for a, b in zip(matrix[i], x, strict=True))
                limit = 2 * U * weight + (len(x) + 1) * reference.SMALLEST_SUBNORMAL
                self.assertLessEqual(error, limit, f"{label}: row {i}")
            else:
                self.assertLessEqual(error * error, normwise, f"{label}: row {i}")


class CirculantProductTests(ProductTestCase):
    """Products, transposes and the structure of a circulant operator."""

    def test_products_and_transposes_against_the_dense_matrix(self) -> None:
        """Both products, both methods, against the exact dense matrix."""
        for n in ORDERS:
            column = reals(n, n)
            matrix = reference.circulant_matrix(column)
            x = reals(n, 3 * n + 1)
            for method in METHODS:
                operator = CirculantOperator(column, method=method)
                self.assertEqual(operator.shape, (n, n))
                self.assertEqual(operator.method, method)
                label = f"{method} n={n}"
                self.assert_product(
                    operator.matvec(x), matrix, x, method, column, n, label
                )
                self.assert_product(
                    operator.rmatvec(x),
                    reference.transposed(matrix),
                    x,
                    method,
                    column,
                    n,
                    label + " transpose",
                )

    def test_the_transpose_is_not_the_matrix_for_an_asymmetric_column(self) -> None:
        """A shift matrix moves entries one way, its transpose the other."""
        # C_ij = c_((i-j) mod n) with c = e_1 sends x to (x_(n-1), x_0, ...).
        for method in METHODS:
            shift = CirculantOperator([0.0, 1.0, 0.0, 0.0], method=method)
            self.assertFalse(shift.is_symmetric)
            x = [1.0, 2.0, 3.0, 4.0]
            self.assertEqual(shift.matvec(x), (4.0, 1.0, 2.0, 3.0))
            self.assertEqual(shift.rmatvec(x), (2.0, 3.0, 4.0, 1.0))
            self.assertEqual(shift.transpose().matvec(x), shift.rmatvec(x))

    def test_the_adjoint_identity(self) -> None:
        """``<C x, y> = <x, C'y>`` to rounding, for both methods."""
        for n in (5, 32, 100):
            for method in METHODS:
                operator = CirculantOperator(reals(n, n), method=method)
                result = adjoint_test(operator, reals(n, 1), reals(n, 2))
                self.assertTrue(result.passed, f"{method} n={n}: {result}")

    def test_the_default_method_is_direct_for_small_and_fast_for_large(self) -> None:
        """The automatic choice follows the work model at both ends."""
        self.assertEqual(CirculantOperator(reals(8, 1)).method, "direct")
        self.assertEqual(CirculantOperator(reals(2048, 1)).method, "fft")

    def test_long_orders_at_chosen_rows(self) -> None:
        """Prime, smooth and power-of-two orders by the transform method."""
        orders = (997, 1000, 1024, 4096) + ((16384,) if SLOW else ())
        for n in orders:
            column, x = reals(n, n), reals(n, n + 1)
            operator = CirculantOperator(column)
            self.assertEqual(operator.method, "fft")
            got = operator.matvec(x)
            rows = sorted({0, 1, n // 2, n - 1, *random.Random(n).sample(range(n), 4)})
            budget = reference.transform_budget_squared(column, x, n)
            for i in rows:
                parts = reference.exact_convolution(
                    column, x, [i] + ([i + n] if i + n <= 2 * n - 2 else [])
                )
                truth = sum((part[0] for part in parts), Fraction(0))
                error = abs(Fraction(got[i]) - truth)
                self.assertLessEqual(error * error, budget, f"n={n} row {i}")

    def test_the_operator_is_accepted_where_an_operator_is_required(self) -> None:
        """The matrix-free architecture takes it and counts its products."""
        operator = CirculantOperator(reals(6, 1))
        self.assertIs(require_operator(operator), operator)
        counted = CountingOperator(operator)
        counted.matvec(reals(6, 2))
        counted.rmatvec(reals(6, 3))
        self.assertEqual((counted.counts.forward, counted.counts.transpose), (1, 1))

    def test_validation(self) -> None:
        """Columns that are not finite real sequences are refused."""
        for bad in ("abc", None, 3.0, [1.0, "a"], [1.0, 2j]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                CirculantOperator(bad)
        for bad in ([], [1.0, math.nan], [math.inf]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                CirculantOperator(bad)
        with self.assertRaises(ValueError):
            CirculantOperator([1.0, 2.0], method="overlap_add")
        with self.assertRaises(ValueError):
            CirculantOperator([1.0, 2.0], backend="fftw")
        operator = CirculantOperator([1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            operator.matvec([1.0, 2.0])
        with self.assertRaises(ValueError):
            operator.solve([1.0, 2.0, math.nan])


class CirculantSpectrumTests(unittest.TestCase):
    """Eigenvalues, solves and inverses of a circulant operator."""

    def test_eigenvalues_are_the_exact_fourier_sum(self) -> None:
        """Every eigenvalue against the sum in rational arithmetic."""
        for n in (1, 2, 3, 4, 5, 8, 16, 31, 64, 100, 127):
            column = reals(n, 2 * n)
            got = CirculantOperator(column).eigenvalues()
            self.assertEqual(len(got), n)
            exact = fourier_reference.exact_dft(column)
            budget = fourier_reference.fast_budget_squared(column)
            for k, (value, truth) in enumerate(zip(got, exact, strict=True)):
                deviation = fourier_reference.deviation(value, truth)
                self.assertLessEqual(deviation * deviation, budget, f"n={n} k={k}")

    def test_eigenvalues_by_hand(self) -> None:
        """The matrix with rows (4 1 0 1) has the eigenvalues 6, 4, 2, 4."""
        operator = CirculantOperator([4.0, 1.0, 0.0, 1.0])
        self.assertTrue(operator.is_symmetric)
        self.assertEqual(operator.eigenvalues(), (6.0, 4.0, 2.0, 4.0))
        # The shift matrix has the fourth roots of unity, conj(w)^k.
        shift = CirculantOperator([0.0, 1.0, 0.0, 0.0]).eigenvalues()
        for value, truth in zip(shift, (1.0, -1j, -1.0, 1j), strict=True):
            self.assertAlmostEqual(abs(value - truth), 0.0, places=15)

    def test_a_symmetric_matrix_has_real_eigenvalues_in_pairs(self) -> None:
        """Zero imaginary parts and ``lambda_k = lambda_(n-k)``, exactly."""
        for n in (2, 5, 16, 33):
            values = CirculantOperator(symmetric_column(n, n)).eigenvalues()
            self.assertTrue(all(value.imag == 0.0 for value in values))
            for k in range(1, n):
                self.assertEqual(values[k], values[n - k])

    def test_each_eigenvalue_has_its_fourier_vector(self) -> None:
        """``C v_k = lambda_k v_k`` with ``v_k[j] = exp(+2 pi i j k / n)``."""
        n = 12
        column = reals(n, 5)
        operator = CirculantOperator(column, method="direct")
        values = operator.eigenvalues()
        for k in range(n):
            cosines = [math.cos(2.0 * math.pi * j * k / n) for j in range(n)]
            sines = [math.sin(2.0 * math.pi * j * k / n) for j in range(n)]
            real, imag = operator.matvec(cosines), operator.matvec(sines)
            for j in range(n):
                got = complex(real[j], imag[j])
                want = values[k] * complex(cosines[j], sines[j])
                self.assertAlmostEqual(abs(got - want), 0.0, places=12)

    def test_solves_against_rational_elimination(self) -> None:
        """Well conditioned systems, to a relative error of 1e-13."""
        for n in (1, 2, 3, 8, 15, 16, 33):
            for symmetric in (False, True):
                column = dominant_column(n, n, symmetric)
                rhs = small_integers(n, n + 7)
                exact = reference.exact_solve(reference.circulant_matrix(column), rhs)
                got = CirculantOperator(column).solve(rhs)
                scale = max(abs(value) for value in exact)
                for value, truth in zip(got, exact, strict=True):
                    error = abs(Fraction(value) - truth)
                    self.assertLessEqual(error, Fraction(1, 10**13) * scale + U)

    def test_a_singular_matrix_is_refused(self) -> None:
        """No solve of a singular matrix, exact or to working precision."""
        singular = (
            [1.0, 1.0, 1.0, 1.0],  # eigenvalues 4, 0, 0, 0
            [1.0, -1.0, 0.0, 0.0],  # a difference: the constant vector
            [1.0, 1.0 - 2.0**-52],  # eigenvalues 2 and one unit roundoff
            [0.0, 0.0, 0.0],
        )
        for column in singular:
            operator = CirculantOperator(column)
            with self.assertRaisesRegex(ValueError, "singular"):
                operator.solve([1.0] * len(column))
            with self.assertRaisesRegex(ValueError, "singular"):
                operator.inverse()
        self.assertEqual(CirculantOperator([1.0, 0.5]).solve([3.0, 3.0]), (2.0, 2.0))

    def test_the_tikhonov_solve_against_the_normal_equations(self) -> None:
        """``(C'C + a^2 I) x = C'b`` solved in rational arithmetic."""
        alpha = 0.5
        for column in ([1.0, 1.0, 1.0, 1.0], [1.0, -1.0, 0.0, 0.0, 0.0], [3.0, 1.0]):
            n = len(column)
            matrix = reference.circulant_matrix(column)
            adjoint = reference.transposed(matrix)
            normal = [
                [
                    sum(adjoint[i][k] * matrix[k][j] for k in range(n))
                    + (Fraction(alpha) ** 2 if i == j else 0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            rhs = small_integers(n, n)
            exact = reference.exact_solve(normal, reference.matrix_vector(adjoint, rhs))
            got = CirculantOperator(column).solve(rhs, regularization=alpha)
            for value, truth in zip(got, exact, strict=True):
                self.assertAlmostEqual(value, float(truth), places=13)

    def test_regularization_is_validated(self) -> None:
        """Negative, non-finite, non-numeric and vanishing parameters."""
        operator = CirculantOperator([2.0, 1.0, 0.0])
        for bad in (-1.0, math.nan, math.inf, True, "1"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                operator.solve([1.0, 0.0, 0.0], regularization=bad)
        huge = CirculantOperator([1e300, 1e300])
        with self.assertRaisesRegex(ValueError, "too small"):
            huge.solve([1.0, 1.0], regularization=1e-300)

    def test_the_inverse_is_the_inverse(self) -> None:
        """``C^-1 C x = x``, and the inverse of a symmetric matrix is symmetric."""
        for n in (1, 2, 9, 32, 100):
            for symmetric in (False, True):
                operator = CirculantOperator(dominant_column(n, n, symmetric))
                inverse = operator.inverse()
                self.assertIsInstance(inverse, CirculantOperator)
                self.assertEqual(inverse.is_symmetric, operator.is_symmetric)
                x = reals(n, n + 2)
                back = inverse.matvec(operator.matvec(x))
                gap = max(abs(a - b) for a, b in zip(back, x, strict=True))
                self.assertLess(gap, 1e-13)
                solved = operator.solve(x)
                applied = inverse.matvec(x)
                gap = max(abs(a - b) for a, b in zip(solved, applied, strict=True))
                self.assertLess(gap, 1e-14)

    def test_scales_far_from_one(self) -> None:
        """Products and solves at the edges of the binary64 range."""
        column, x = dominant_column(8, 1), reals(8, 2)
        base = CirculantOperator(column, method="fft")
        want_product, want_solve = base.matvec(x), base.solve(x)
        tiny = [math.ldexp(value, -600) for value in column]
        small = [math.ldexp(value, -300) for value in x]
        for method in METHODS:
            scaled = CirculantOperator(tiny, method=method)
            for value, truth in zip(scaled.matvec(small), want_product, strict=True):
                self.assertAlmostEqual(math.ldexp(value, 900) / truth, 1.0, places=12)
            for value, truth in zip(scaled.solve(small), want_solve, strict=True):
                self.assertAlmostEqual(math.ldexp(value, -300) / truth, 1.0, places=12)
        for method in METHODS:
            with self.assertRaises(OverflowError):
                CirculantOperator([1e200, 0.0], method=method).matvec([1e200, 0.0])
        with self.assertRaises(OverflowError):
            CirculantOperator([1e-200, 0.0]).solve([1e200, 0.0])


class ToeplitzProductTests(ProductTestCase):
    """Products of a Toeplitz operator of any shape."""

    SHAPES = (
        (1, 1),
        (1, 5),
        (5, 1),
        (2, 2),
        (7, 7),
        (16, 16),
        (33, 20),
        (20, 33),
        (64, 64),
        (100, 100),
        (128, 128),
    )

    def test_products_and_transposes_against_the_dense_matrix(self) -> None:
        """Square, tall and wide matrices, both products, both methods."""
        for m, n in self.SHAPES:
            column = reals(m, m + n)
            row = [column[0]] + reals(n - 1, 5 * m + n)
            matrix = reference.toeplitz_matrix(column, row)
            generator = row[:0:-1] + column
            x, y = reals(n, 1), reals(m, 2)
            for method in METHODS:
                operator = ToeplitzOperator(column, row, method=method)
                self.assertEqual(operator.shape, (m, n))
                size = operator.transform_length or m + n
                label = f"{method} {m}x{n}"
                self.assert_product(
                    operator.matvec(x), matrix, x, method, generator, size, label
                )
                self.assert_product(
                    operator.rmatvec(y),
                    reference.transposed(matrix),
                    y,
                    method,
                    generator,
                    size,
                    label + " transpose",
                )

    def test_the_symmetric_matrix_from_one_sequence(self) -> None:
        """Without a first row the matrix is ``t_|i-j|``."""
        for n in (1, 2, 9, 40):
            column = reals(n, n)
            matrix = reference.toeplitz_matrix(column)
            x = reals(n, n + 1)
            for method in METHODS:
                operator = ToeplitzOperator(column, method=method)
                self.assertTrue(operator.is_symmetric)
                size = operator.transform_length or 2 * n
                generator = column[:0:-1] + column
                label = f"{method} n={n}"
                self.assert_product(
                    operator.matvec(x), matrix, x, method, generator, size, label
                )
                self.assert_product(
                    operator.rmatvec(x), matrix, x, method, generator, size, label
                )

    def test_a_lower_triangular_matrix_by_hand(self) -> None:
        """Column (1 2 3), row (1 0 0): the rows are (1), (2 1), (3 2 1)."""
        for method in METHODS:
            operator = ToeplitzOperator([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], method=method)
            self.assertFalse(operator.is_symmetric)
            got = operator.matvec([1.0, 10.0, 100.0])
            want = (1.0, 12.0, 123.0)
            for value, truth in zip(got, want, strict=True):
                self.assertAlmostEqual(value, truth, places=12)
            got = operator.rmatvec([1.0, 10.0, 100.0])
            want = (321.0, 210.0, 100.0)
            for value, truth in zip(got, want, strict=True):
                self.assertAlmostEqual(value, truth, places=12)

    def test_the_adjoint_identity(self) -> None:
        """``<T x, y> = <x, T'y>`` to rounding, for rectangular shapes too."""
        for m, n in ((6, 6), (40, 17), (17, 40), (128, 128)):
            column = reals(m, 1)
            row = [column[0]] + reals(n - 1, 2)
            for method in METHODS:
                operator = ToeplitzOperator(column, row, method=method)
                result = adjoint_test(operator, reals(n, 3), reals(m, 4))
                self.assertTrue(result.passed, f"{method} {m}x{n}: {result}")

    def test_repeated_products_do_not_change_the_operator(self) -> None:
        """The stored transform is read, never written."""
        operator = ToeplitzOperator(reals(50, 1), method="fft")
        x = reals(50, 2)
        first = operator.matvec(x)
        operator.rmatvec(reals(50, 3))
        operator.matvec(reals(50, 4))
        self.assertEqual(operator.matvec(x), first)

    def test_the_transform_length_holds_the_whole_overlap(self) -> None:
        """A circular length below ``m + n - 1`` would wrap rows together."""
        for m, n in ((5, 5), (33, 20), (100, 100), (1000, 3)):
            column = reals(m, 1)
            row = [column[0]] + reals(n - 1, 2)
            operator = ToeplitzOperator(column, row, method="fft")
            self.assertGreaterEqual(operator.transform_length, m + n - 1)
            self.assertIsNone(
                ToeplitzOperator(column, row, method="direct").transform_length
            )

    def test_the_default_method_is_direct_for_small_and_fast_for_large(self) -> None:
        """The automatic choice follows the work model at both ends."""
        self.assertEqual(ToeplitzOperator(reals(8, 1)).method, "direct")
        self.assertEqual(ToeplitzOperator(reals(2000, 1)).method, "fft")

    def test_long_orders_at_chosen_rows(self) -> None:
        """Orders near one and four thousand by the transform method."""
        orders = (997, 1000, 1024, 4096) + ((16384,) if SLOW else ())
        for n in orders:
            column = reals(n, n)
            row = [column[0]] + reals(n - 1, n + 1)
            x = reals(n, n + 2)
            operator = ToeplitzOperator(column, row)
            self.assertEqual(operator.method, "fft")
            generator = row[:0:-1] + column
            budget = reference.transform_budget_squared(
                generator, x, operator.transform_length
            )
            rows = sorted({0, 1, n // 2, n - 1, *random.Random(n).sample(range(n), 4)})
            got = operator.matvec(x)
            exact = reference.exact_convolution(generator, x, [i + n - 1 for i in rows])
            for i, truth in zip(rows, exact, strict=True):
                error = abs(Fraction(got[i]) - truth[0])
                self.assertLessEqual(error * error, budget, f"n={n} row {i}")
            got = operator.rmatvec(x)
            exact = reference.exact_convolution(
                generator[::-1], x, [j + n - 1 for j in rows]
            )
            for j, truth in zip(rows, exact, strict=True):
                error = abs(Fraction(got[j]) - truth[0])
                self.assertLessEqual(error * error, budget, f"n={n} column {j}")

    def test_scales_far_from_one(self) -> None:
        """Products of tiny and of huge entries."""
        column, x = reals(40, 1), reals(40, 2)
        want = ToeplitzOperator(column, method="direct").matvec(x)
        tiny = [math.ldexp(value, -600) for value in column]
        small = [math.ldexp(value, -300) for value in x]
        for method in METHODS:
            got = ToeplitzOperator(tiny, method=method).matvec(small)
            for value, truth in zip(got, want, strict=True):
                self.assertAlmostEqual(math.ldexp(value, 900), truth, places=11)
            with self.assertRaises(OverflowError):
                ToeplitzOperator([1e200, 0.0], method=method).matvec([1e200, 0.0])

    def test_validation(self) -> None:
        """Bad sequences, a diagonal given twice, unknown options."""
        with self.assertRaisesRegex(ValueError, "diagonal"):
            ToeplitzOperator([1.0, 2.0], [3.0, 2.0])
        for bad in ("abc", None, [1.0, "a"], [1j]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                ToeplitzOperator(bad)
            with self.assertRaises(TypeError, msg=repr(bad)):
                ToeplitzOperator([1.0], bad if bad is not None else "x")
        for bad in ([], [math.nan], [1.0, math.inf]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                ToeplitzOperator(bad)
        with self.assertRaises(ValueError):
            ToeplitzOperator([1.0, 2.0], method="overlap_save")
        with self.assertRaises(ValueError):
            ToeplitzOperator([1.0, 2.0], backend="fftw")
        with self.assertRaises(ValueError):
            ToeplitzOperator([1.0, 2.0]).matvec([1.0])

    def test_no_spectral_shortcut_is_offered(self) -> None:
        """A Toeplitz operator has products only: no eigenvalues, no solve."""
        for name in ("eigenvalues", "solve", "inverse", "log_det"):
            self.assertFalse(hasattr(ToeplitzOperator, name), name)


class CirculantApproximationTests(unittest.TestCase):
    """Strang's and T. Chan's circulant approximations."""

    def toeplitz(self, n: int, symmetric: bool) -> tuple[ToeplitzOperator, list]:
        """Return an operator and its dense matrix in rationals."""
        column = small_integers(n, n)
        row = None if symmetric else [column[0]] + small_integers(n - 1, n + 9)
        return ToeplitzOperator(column, row), reference.toeplitz_matrix(column, row)

    def test_strang_copies_the_central_diagonals(self) -> None:
        """``s_j = t_j`` up to ``n // 2`` and ``t_(j-n)`` above it."""
        for n in (1, 2, 3, 4, 5, 8, 9, 16):
            for symmetric in (False, True):
                operator, dense = self.toeplitz(n, symmetric)
                got = strang_circulant(operator).first_column
                for j in range(n):
                    want = dense[j][0] if j <= n // 2 else dense[0][n - j]
                    self.assertEqual(Fraction(got[j]), want, f"n={n} j={j}")

    def test_strang_differs_from_the_matrix_in_the_corners_only(self) -> None:
        """A band narrower than half the order is reproduced away from them."""
        n, band = 12, 3
        column = [5.0, 2.0, -1.0, 0.5] + [0.0] * (n - band - 1)
        row = [5.0, -3.0, 1.0, 0.25] + [0.0] * (n - band - 1)
        operator = ToeplitzOperator(column, row)
        dense = reference.toeplitz_matrix(column, row)
        circulant = reference.circulant_matrix(strang_circulant(operator).first_column)
        differing = 0
        for i in range(n):
            for j in range(n):
                if abs(i - j) <= band:
                    self.assertEqual(circulant[i][j], dense[i][j])
                elif circulant[i][j] != dense[i][j]:
                    differing += 1
                    self.assertGreaterEqual(abs(i - j), n - band)
        self.assertEqual(differing, band * (band + 1))

    def test_chan_is_the_mean_along_each_wrapped_diagonal(self) -> None:
        """``c_j`` is the mean of the ``n`` entries with ``(i - k) mod n = j``."""
        for n in (1, 2, 3, 4, 5, 8, 9, 16):
            for symmetric in (False, True):
                operator, dense = self.toeplitz(n, symmetric)
                circulant = chan_circulant(operator)
                if symmetric:
                    self.assertTrue(circulant.is_symmetric, n)
                for j in range(n):
                    entries = [dense[i][(i - j) % n] for i in range(n)]
                    mean = sum(entries, Fraction(0)) / n
                    error = abs(Fraction(circulant.first_column[j]) - mean)
                    bound = 4 * U * max(abs(value) for value in entries)
                    self.assertLessEqual(error, bound, f"n={n} j={j}")

    def test_chan_is_nearest_in_the_frobenius_norm(self) -> None:
        """No perturbed circulant, and not Strang's, is nearer."""
        for n, symmetric in ((6, False), (7, True), (10, False)):
            operator, dense = self.toeplitz(n, symmetric)
            column = list(chan_circulant(operator).first_column)
            best = reference.frobenius_squared(
                reference.circulant_matrix(column), dense
            )
            for j in range(n):
                for step in (-0.125, 0.125):
                    moved = list(column)
                    moved[j] += step
                    distance = reference.frobenius_squared(
                        reference.circulant_matrix(moved), dense
                    )
                    self.assertGreater(distance, best, f"n={n} j={j}")
            strang = reference.frobenius_squared(
                reference.circulant_matrix(strang_circulant(operator).first_column),
                dense,
            )
            self.assertGreaterEqual(strang, best)

    def test_the_two_approximations_differ_and_neither_is_the_matrix(self) -> None:
        """A circulant approximation is not the Toeplitz matrix."""
        column = [4.0, 3.0, 2.0, 1.0]
        operator = ToeplitzOperator(column)
        strang = strang_circulant(operator)
        chan = chan_circulant(operator)
        self.assertEqual(strang.first_column, (4.0, 3.0, 2.0, 3.0))
        self.assertEqual(chan.first_column, (4.0, 2.5, 2.0, 2.5))
        x = [1.0, 0.0, 0.0, 0.0]
        self.assertEqual(operator.matvec(x), (4.0, 3.0, 2.0, 1.0))
        self.assertNotEqual(strang.matvec(x), operator.matvec(x))
        self.assertNotEqual(chan.matvec(x), operator.matvec(x))

    def test_strang_of_a_definite_matrix_can_be_singular_and_chan_is_not(self) -> None:
        """The second difference matrix: computed here, order by order."""
        # T = tridiag(-1, 2, -1) is positive definite, with the eigenvalues
        # 2 - 2 cos(k pi / (n + 1)). Strang's circulant is the periodic second
        # difference, whose rows sum to zero; T. Chan's has the eigenvalues
        # 2 - 2 (1 - 1/n) cos(2 pi k / n) >= 2 / n.
        for n in (4, 9, 32):
            operator = ToeplitzOperator([2.0, -1.0] + [0.0] * (n - 2))
            self.assertGreater(SymmetricToeplitz(operator.first_column).log_det(), 0.0)
            strang = strang_circulant(operator)
            self.assertEqual(strang.eigenvalues()[0], 0.0)
            with self.assertRaisesRegex(ValueError, "singular"):
                strang.inverse()
            chan = chan_circulant(operator)
            smallest = min(value.real for value in chan.eigenvalues())
            self.assertAlmostEqual(smallest, 2.0 / n, places=12)
            self.assertIsInstance(chan.inverse(), CirculantOperator)

    def test_chan_of_a_definite_matrix_is_definite(self) -> None:
        """Its eigenvalues are Rayleigh quotients of the Toeplitz matrix."""
        for kind in ("power", "geometric", "gaussian"):
            for n in (5, 16, 64):
                operator = ToeplitzOperator(toeplitz_column(kind, n))
                values = [
                    value.real for value in chan_circulant(operator).eigenvalues()
                ]
                self.assertGreater(min(values), 0.0, f"{kind} n={n}")
                # A Rayleigh quotient lies between the extreme eigenvalues,
                # and Gershgorin's discs bound those by the absolute row sums.
                reach = 2.0 * math.fsum(map(abs, operator.first_column))
                self.assertLess(max(values), reach)

    def test_refusals(self) -> None:
        """Only a square Toeplitz operator has these approximations."""
        wide = ToeplitzOperator([1.0, 2.0], [1.0, 2.0, 3.0])
        for build in (strang_circulant, chan_circulant):
            with self.assertRaisesRegex(ValueError, "square"):
                build(wide)
            with self.assertRaises(TypeError):
                build(CirculantOperator([1.0, 2.0]))
            with self.assertRaises(TypeError):
                build([1.0, 2.0])


class PreconditionedSolveTests(unittest.TestCase):
    """What a fast product buys an iterative solve, as measured."""

    def solve(self, column, rhs, preconditioner=None, tolerance=1e-10):
        """Run conjugate gradients with the true residual checked."""
        operator = CountingOperator(ToeplitzOperator(column))
        result = conjugate_gradient(
            operator,
            rhs,
            tolerance=tolerance,
            preconditioner=preconditioner,
            verify_residual=True,
            max_iterations=4 * len(column),
        )
        return result, operator.counts.forward

    def test_both_preconditioners_reduce_the_iteration_count(self) -> None:
        """Fewer iterations than the plain solve, for three kinds of symbol."""
        orders = (64, 256) + ((1024,) if SLOW else ())
        for kind in ("power", "geometric", "gaussian"):
            for n in orders:
                column = toeplitz_column(kind, n)
                rhs = reals(n, n)
                operator = ToeplitzOperator(column)
                plain, plain_products = self.solve(column, rhs)
                self.assertTrue(plain.converged, f"{kind} n={n}")
                for build in (strang_circulant, chan_circulant):
                    label = f"{kind} n={n} {build.__name__}"
                    result, products = self.solve(
                        column, rhs, build(operator).inverse()
                    )
                    self.assertTrue(result.converged, label)
                    self.assertLess(result.iterations, plain.iterations, label)
                    self.assertLessEqual(result.iterations, 20, label)
                    self.assertLess(products, plain_products, label)
                    self.assertLessEqual(result.relative_residual_norm, 1e-10, label)

    def test_the_preconditioned_count_does_not_grow_with_the_order(self) -> None:
        """The plain count grows for a geometric sequence; the other does not."""
        counts = {}
        for n in (64, 256):
            column = toeplitz_column("geometric", n)
            operator = ToeplitzOperator(column)
            rhs = reals(n, n)
            counts[n] = (
                self.solve(column, rhs)[0].iterations,
                self.solve(column, rhs, chan_circulant(operator).inverse())[
                    0
                ].iterations,
            )
        self.assertGreater(counts[256][0], counts[64][0] + 20)
        self.assertLessEqual(counts[256][1], counts[64][1] + 2)

    def test_solutions_agree_with_the_levinson_recursion(self) -> None:
        """A direct method that shares nothing with the operators."""
        for kind in ("power", "geometric", "gaussian"):
            for n in (16, 64, 256):
                column = toeplitz_column(kind, n)
                rhs = reals(n, 3 * n)
                want = SymmetricToeplitz(column).solve(rhs)
                scale = max(abs(value) for value in want)
                operator = ToeplitzOperator(column)
                for build in (None, strang_circulant, chan_circulant):
                    inverse = None if build is None else build(operator).inverse()
                    result, _ = self.solve(column, rhs, inverse, tolerance=1e-13)
                    gap = max(
                        abs(a - b) for a, b in zip(result.solution, want, strict=True)
                    )
                    self.assertLess(gap, 1e-9 * scale, f"{kind} n={n} {build}")

    def test_the_reported_residual_is_the_true_one(self) -> None:
        """Convergence is not declared on a recurrence that drifted."""
        n = 48
        column = [0.5**j for j in range(n)]
        rhs = small_integers(n, 11)
        operator = ToeplitzOperator(column)
        dense = reference.toeplitz_matrix(column)
        exact = reference.exact_solve(dense, rhs)
        for build in (None, strang_circulant, chan_circulant):
            inverse = None if build is None else build(operator).inverse()
            result, _ = self.solve(column, rhs, inverse, tolerance=1e-12)
            self.assertTrue(result.converged)
            product = reference.matrix_vector(dense, result.solution)
            residual = math.sqrt(
                float(
                    sum(
                        (Fraction(b) - value) ** 2
                        for b, value in zip(rhs, product, strict=True)
                    )
                )
            )
            self.assertLessEqual(residual, 1e-11 * norm(rhs))
            self.assertAlmostEqual(
                residual, result.true_residual_norm, delta=1e-13 * norm(rhs)
            )
            gap = max(
                abs(Fraction(value) - truth)
                for value, truth in zip(result.solution, exact, strict=True)
            )
            self.assertLess(gap, Fraction(1, 10**10))

    def test_a_stochastic_log_determinant_with_its_own_error(self) -> None:
        """The estimator error is reported and covers the Levinson value."""
        column = toeplitz_column("power", 128)
        truth = SymmetricToeplitz(column).log_det()
        estimate = stochastic_lanczos_logdet(ToeplitzOperator(column), probes=30)
        self.assertGreater(estimate.standard_error, 0.0)
        self.assertLess(estimate.standard_error, 0.05 * abs(truth))
        self.assertLess(abs(estimate.estimate - truth), 4.0 * estimate.standard_error)
        # The quadrature of each probe has converged: halving the steps
        # moves the estimate far less than the probes scatter it.
        self.assertLess(
            abs(estimate.estimate - estimate.half_step_estimate),
            1e-6 * estimate.standard_error,
        )


class CirculantCovarianceTests(unittest.TestCase):
    """The covariance of a stationary process on a ring."""

    def assert_close(self, got, want, tolerance, label="") -> None:
        """Compare two vectors relative to the larger entry of the second."""
        scale = max(max(abs(value) for value in want), 1e-300)
        for a, b in zip(got, want, strict=True):
            self.assertLessEqual(abs(a - b), tolerance * scale, label)

    def test_against_the_dense_covariance(self) -> None:
        """Products, solves, quadratic forms and the log-determinant."""
        for n in (1, 2, 5, 16, 33):
            column = wrapped_geometric(n, 0.6)
            dense = [[column[(i - j) % n] for j in range(n)] for i in range(n)]
            want = DenseCovariance(dense)
            got = CirculantCovariance(column)
            self.assertEqual(got.dimension, n)
            v = reals(n, n)
            self.assert_close(got.apply(v), want.apply(v), 1e-13, f"apply {n}")
            self.assert_close(got.solve(v), want.solve(v), 1e-12, f"solve {n}")
            self.assertAlmostEqual(
                got.quadratic_form(v) / want.quadratic_form(v), 1.0, places=12
            )
            self.assertAlmostEqual(got.log_det(), want.log_det(), places=11)

    def test_products_against_the_exact_dense_matrix(self) -> None:
        """``Gamma v`` within the threshold of a transform route."""
        for n in (3, 8, 31, 64):
            column = wrapped_geometric(n, 0.5)
            v = reals(n, n)
            exact = reference.matrix_vector(reference.circulant_matrix(column), v)
            budget = reference.transform_budget_squared(column, v, n)
            for value, truth in zip(
                CirculantCovariance(column).apply(v), exact, strict=True
            ):
                error = abs(Fraction(value) - truth)
                self.assertLessEqual(error * error, budget)

    def test_the_log_determinant_by_hand(self) -> None:
        """Eigenvalues 6, 4, 2, 4: the determinant is 192."""
        covariance = CirculantCovariance([4.0, 1.0, 0.0, 1.0])
        self.assertEqual(covariance.eigenvalues(), (6.0, 4.0, 2.0, 4.0))
        self.assertAlmostEqual(covariance.log_det(), math.log(192.0), places=14)
        odd = CirculantCovariance([3.0, 1.0, 1.0])  # eigenvalues 5, 2, 2
        self.assertAlmostEqual(odd.log_det(), math.log(20.0), places=14)

    def test_the_factor_is_a_symmetric_square_root(self) -> None:
        """``C C = Gamma``, ``C^-1 C = I`` and ``|C^-1 r|^2 = r'Gamma^-1 r``."""
        for n in (1, 2, 7, 32):
            covariance = CirculantCovariance(wrapped_geometric(n, 0.7))
            z = reals(n, n)
            twice = covariance.unwhiten_transpose(covariance.unwhiten(z))
            self.assert_close(twice, covariance.apply(z), 1e-13)
            self.assert_close(covariance.whiten(covariance.unwhiten(z)), z, 1e-13)
            self.assertEqual(covariance.whiten_transpose(z), covariance.whiten(z))
            white = covariance.whiten(z)
            self.assertAlmostEqual(
                math.fsum(value * value for value in white)
                / covariance.quadratic_form(z),
                1.0,
                places=12,
            )

    def test_it_is_a_covariance_factor_of_the_library(self) -> None:
        """The operator views of the shared interface act as the methods do."""
        covariance = CirculantCovariance(wrapped_geometric(9, 0.4))
        self.assertTrue(is_covariance_factor(covariance))
        v = reals(9, 1)
        self.assert_close(
            covariance.covariance_operator().matvec(v), covariance.apply(v), 1e-13
        )
        self.assert_close(
            covariance.precision_operator().matvec(v), covariance.solve(v), 1e-13
        )
        self.assert_close(
            covariance.whitening_operator().matvec(v), covariance.whiten(v), 1e-13
        )

    def test_a_gaussian_log_density_from_its_two_parts(self) -> None:
        """Quadratic form and log-determinant give the dense log-density."""
        n = 24
        column = wrapped_geometric(n, 0.8)
        dense = DenseCovariance(
            [[column[(i - j) % n] for j in range(n)] for i in range(n)]
        )
        fast = CirculantCovariance(column)
        r = reals(n, 5)

        def log_density(covariance) -> float:
            return -0.5 * (
                covariance.quadratic_form(r)
                + covariance.log_det()
                + n * math.log(2.0 * math.pi)
            )

        self.assertAlmostEqual(log_density(fast), log_density(dense), places=10)

    def test_draws_have_the_covariance(self) -> None:
        """Sample second moments of ``C z`` within five standard errors."""
        n, draws = 12, 3000
        column = wrapped_geometric(n, 0.6)
        covariance = CirculantCovariance(column)
        rng = random.Random(20261208)
        sums = [0.0] * n
        for _ in range(draws):
            x = covariance.unwhiten([rng.gauss(0.0, 1.0) for _ in range(n)])
            for lag in range(n):
                sums[lag] += math.fsum(x[i] * x[(i + lag) % n] for i in range(n)) / n
        for lag in range(n):
            # One product x_i x_(i+lag) of a Gaussian pair has the variance
            # c_0^2 + c_lag^2; the mean over the ring cannot have more.
            error = math.sqrt((column[0] ** 2 + column[lag] ** 2) / draws)
            self.assertLess(abs(sums[lag] / draws - column[lag]), 5.0 * error, lag)

    def test_matrices_that_are_not_covariances_are_refused(self) -> None:
        """Asymmetric, indefinite and semidefinite columns; nothing is added."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            CirculantCovariance([2.0, 1.0, 0.0])
        for column in (
            [1.0, 1.0],  # eigenvalues 2, 0
            [1.0, 2.0, 2.0],  # eigenvalues 5, -1, -1
            [1.0, 1.0, 1.0, 1.0],  # rank one
            [0.0],
            [-1.0],
            [1.0, 1.0 - 2.0**-52],
        ):
            with self.assertRaisesRegex(ValueError, "not positive definite"):
                CirculantCovariance(column)
        kept = CirculantCovariance([1.0, 0.5])
        self.assertEqual(kept.first_column, (1.0, 0.5))
        self.assertEqual(kept.eigenvalues(), (1.5, 0.5))
        with self.assertRaises(ValueError):
            CirculantCovariance([1.0, 0.5], backend="fftw")
        with self.assertRaises(TypeError):
            CirculantCovariance("ab")
        with self.assertRaises(ValueError):
            kept.whiten([1.0])

    def test_scales_far_from_one(self) -> None:
        """Even and odd binary exponents of a tiny covariance."""
        n = 10
        column = wrapped_geometric(n, 0.5)
        base = CirculantCovariance(column)
        r = reals(n, 3)
        for power in (-700, -701, 600, 601):
            scaled = CirculantCovariance([math.ldexp(value, power) for value in column])
            self.assertAlmostEqual(
                scaled.log_det(),
                base.log_det() + n * power * math.log(2.0),
                delta=1e-9,
            )
            half = power // 2
            residual = [math.ldexp(value, half) for value in r]
            root = math.sqrt(2.0) if power % 2 else 1.0
            self.assert_close(
                [value * root for value in scaled.whiten(residual)],
                base.whiten(r),
                1e-12,
                f"whiten {power}",
            )
            back = scaled.unwhiten(scaled.whiten(residual))
            self.assert_close(back, residual, 1e-12, f"round trip {power}")
            self.assertAlmostEqual(
                scaled.quadratic_form(residual) * root * root / base.quadratic_form(r),
                1.0,
                places=11,
            )


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyTests(unittest.TestCase):
    """The NumPy backend and NumPy's own dense algebra."""

    def test_the_backend_gives_the_same_products_and_solves(self) -> None:
        """Both backends against a dense NumPy matrix."""
        import numpy

        n = 60
        column = dominant_column(n, 1)
        row = [column[0]] + reals(n - 1, 2)
        x = reals(n, 3)
        dense = numpy.array(
            [
                [float(v) for v in line]
                for line in reference.toeplitz_matrix(column, row)
            ]
        )
        ring = numpy.array(
            [[float(v) for v in line] for line in reference.circulant_matrix(column)]
        )
        for backend in ("python", "numpy"):
            toeplitz = ToeplitzOperator(column, row, method="fft", backend=backend)
            self.assertLess(numpy.abs(toeplitz.matvec(x) - dense @ x).max(), 1e-11)
            self.assertLess(numpy.abs(toeplitz.rmatvec(x) - dense.T @ x).max(), 1e-11)
            circulant = CirculantOperator(column, method="fft", backend=backend)
            self.assertEqual(chan_circulant(toeplitz).backend, backend)
            self.assertLess(numpy.abs(circulant.matvec(x) - ring @ x).max(), 1e-11)
            solved = numpy.linalg.solve(ring, x)
            self.assertLess(numpy.abs(circulant.solve(x) - solved).max(), 1e-13)
            values = numpy.fft.fft(column)
            self.assertLess(numpy.abs(circulant.eigenvalues() - values).max(), 1e-10)

    def test_the_covariance_backend(self) -> None:
        """Log-determinant and solves with NumPy transforms."""
        import numpy

        column = wrapped_geometric(40, 0.7)
        ring = numpy.array(
            [[column[(i - j) % 40] for j in range(40)] for i in range(40)]
        )
        covariance = CirculantCovariance(column, backend="numpy")
        sign, value = numpy.linalg.slogdet(ring)
        self.assertEqual(sign, 1.0)
        self.assertAlmostEqual(covariance.log_det(), value, places=10)
        x = reals(40, 1)
        solved = numpy.linalg.solve(ring, x)
        self.assertLess(numpy.abs(covariance.solve(x) - solved).max(), 1e-12)


if __name__ == "__main__":
    unittest.main()
