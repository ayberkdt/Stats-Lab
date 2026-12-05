"""Tests for factor reuse, residuals, the symmetry check and ``lu_solve`` (ADR-0348).

The subjects are ``solve_many`` and the scaled residual of the retained
factorizations, the opt-in symmetry check of the Cholesky routines and the
scale-free pivot threshold of ``lu_solve``.

Expected values never come from the code under test:

* AF-01 (``A = [[4, 1], [1, 3]]``, ``b = [1, 2]``): ``x = (1/11, 7/11)``,
  ``log det = ln 11``, ``L = [[2, 0], [1/2, sqrt(11)/2]]`` and the inverse
  ``[[3, -1], [-1, 4]] / 11`` are closed forms, checked on both backends;
* Hilbert systems are scaled by ``lcm(1, ..., 2n - 1)`` so every entry is an
  integer that binary64 holds exactly; the exact solution, the exact
  ``infinity``-norm condition number and the exact residual come from a
  Gauss-Jordan elimination on ``fractions.Fraction`` written in this file;
* the scaled residual is recomputed with ``Fraction`` arithmetic;
* scaled ``lu_solve`` systems are compared with the ``Fraction`` solution of
  the same binary64 entries.

Error allowances are first-order, fixed before the runs, and are allowances,
not estimates. With unit roundoff ``u = 2^-53`` and ``gamma_k = k u / (1 - k
u)``, a Cholesky solve satisfies ``(A + dA) x_hat = b`` with
``|dA| <= gamma_(3n+1) |L||L'|`` entrywise (the form of the Cholesky solve
analysis behind [EQ-LINALG-012]; stated, not re-derived here).

* Generic SPD matrix: ``(|L||L'|)_ij <= sqrt(a_ii a_jj)`` (Cauchy-Schwarz) bounds
  the row sums of ``|dA|`` by ``n gamma_(3n+1) ||A||_inf``, so the relative
  forward error in the ``infinity`` norm is at most ``n (3n + 1) kappa_inf u``
  to first order. This is used for the random matrix.
* Hilbert matrices are totally positive, so their Cholesky factor has no
  negative entry, ``|L||L'| = A``, and the allowance drops to
  ``(3n + 1) kappa_inf u``. The test asserts ``L >= 0`` in exact rational
  arithmetic for every ``n`` it uses, so the sharper allowance is conditional on
  a checked fact.
* Normwise backward error: at most ``n^2 (3n + 1) u`` in the ``infinity`` norm,
  which allows for the conversion from the entrywise bound.
"""

from __future__ import annotations

import importlib.util
import math
import random
import unittest
import warnings
from fractions import Fraction
from typing import cast

from uncertis.numerics import linalg
from uncertis.numerics.linalg import (
    CholeskyFactorization,
    DenseBackend,
    Matrix,
    PythonBackend,
    ReusableCholeskyFactorization,
    ScaledResidual,
    SymmetryGuardedBackend,
    Vector,
    check_symmetric,
    cholesky,
    lu_solve,
    scaled_residual,
    solve_spd,
    use_backend,
)

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
UNIT_ROUNDOFF = 2.0**-53

AF01_MATRIX: Matrix = ((4.0, 1.0), (1.0, 3.0))
AF01_RHS: Vector = (1.0, 2.0)
AF01_SOLUTION = (1.0 / 11.0, 7.0 / 11.0)
AF01_INVERSE_COLUMNS = ((3.0 / 11.0, -1.0 / 11.0), (-1.0 / 11.0, 4.0 / 11.0))


def _exact_solve(rows: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Gauss-Jordan elimination on Fractions (independent of the library)."""
    size = len(rows)
    work = [list(row) + [value] for row, value in zip(rows, rhs, strict=True)]
    for column in range(size):
        pivot = next(r for r in range(column, size) if work[r][column] != 0)
        work[column], work[pivot] = work[pivot], work[column]
        scale = work[column][column]
        work[column] = [value / scale for value in work[column]]
        for row in range(size):
            if row != column and work[row][column] != 0:
                factor = work[row][column]
                work[row] = [
                    a - factor * b for a, b in zip(work[row], work[column], strict=True)
                ]
    return [work[row][size] for row in range(size)]


def _exact_inverse(rows: list[list[Fraction]]) -> list[list[Fraction]]:
    """Exact inverse by solving against the unit columns."""
    size = len(rows)
    columns = [
        _exact_solve(rows, [Fraction(int(i == j)) for i in range(size)])
        for j in range(size)
    ]
    return [[columns[j][i] for j in range(size)] for i in range(size)]


def _inf_norm(rows: list[list[Fraction]]) -> Fraction:
    """Largest absolute row sum of a Fraction matrix."""
    return max(sum((abs(value) for value in row), Fraction(0)) for row in rows)


def _fractions(matrix: Matrix) -> list[list[Fraction]]:
    """Exact rational copy of a binary64 matrix."""
    return [[Fraction(value) for value in row] for row in matrix]


def _exact_eta(
    matrix: Matrix, solution: Vector, rhs: Vector, kind: str, shift: float = 0.0
) -> float:
    """Backward error of ``(A + shift I) x = b`` with exact arithmetic."""
    rows = _fractions(matrix)
    for index in range(len(rows)):
        rows[index][index] += Fraction(shift)
    x = [Fraction(v) for v in solution]
    b = [Fraction(v) for v in rhs]
    residual = [
        bi - sum(a * xj for a, xj in zip(row, x, strict=True))
        for bi, row in zip(b, rows, strict=True)
    ]
    if kind == "inf":
        r_norm = max(abs(v) for v in residual)
        a_norm = max(sum((abs(v) for v in row), Fraction(0)) for row in rows)
        x_norm = max(abs(v) for v in x)
        b_norm = max(abs(v) for v in b)
        return float(r_norm / (a_norm * x_norm + b_norm))
    if kind == "1":
        r_norm = sum((abs(v) for v in residual), Fraction(0))
        a_norm = max(
            sum((abs(row[j]) for row in rows), Fraction(0)) for j in range(len(rows))
        )
        x_norm = sum((abs(v) for v in x), Fraction(0))
        b_norm = sum((abs(v) for v in b), Fraction(0))
        return float(r_norm / (a_norm * x_norm + b_norm))
    r_norm_sq = sum(v * v for v in residual)
    a_norm_sq = sum(v * v for row in rows for v in row)
    x_norm_sq = sum(v * v for v in x)
    b_norm_sq = sum(v * v for v in b)
    numerator = math.sqrt(float(r_norm_sq))
    denominator = math.sqrt(float(a_norm_sq)) * math.sqrt(float(x_norm_sq)) + math.sqrt(
        float(b_norm_sq)
    )
    return numerator / denominator


def _exact_lower_is_nonnegative(rows: list[list[Fraction]]) -> bool:
    """Exact ``L D L'`` of an SPD matrix; true if no entry of ``L`` is negative."""
    size = len(rows)
    lower = [[Fraction(0)] * size for _ in range(size)]
    diagonal = [Fraction(0)] * size
    for j in range(size):
        diagonal[j] = rows[j][j] - sum(lower[j][k] ** 2 * diagonal[k] for k in range(j))
        for i in range(j, size):
            lower[i][j] = (
                rows[i][j]
                - sum(lower[i][k] * lower[j][k] * diagonal[k] for k in range(j))
            ) / diagonal[j]
    return all(value >= 0 for row in lower for value in row)


def _backends() -> list[tuple[str, SymmetryGuardedBackend]]:
    """Return the reference backend, plus NumPy when it is importable."""
    found: list[tuple[str, SymmetryGuardedBackend]] = [("python", PythonBackend())]
    if HAS_NUMPY:
        found.append(("numpy", linalg.NumPyBackend()))
    return found


def _random_spd(size: int, seed: int) -> Matrix:
    """Diagonally dominant symmetric matrix with entries on a coarse grid."""
    rng = random.Random(seed)
    rows = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i):
            value = rng.randint(-8, 8) / 16.0
            rows[i][j] = rows[j][i] = value
    for i in range(size):
        rows[i][i] = float(size) / 2.0 + 1.0 + rng.random()
    return tuple(tuple(row) for row in rows)


def _hilbert_scaled(size: int) -> tuple[Matrix, int]:
    """``lcm(1..2n-1) * H_n`` with integer entries, and the scale."""
    scale = math.lcm(*range(1, 2 * size))
    matrix = tuple(
        tuple(float(scale // (i + j + 1)) for j in range(size)) for i in range(size)
    )
    return matrix, scale


class Af01OnBothBackends(unittest.TestCase):
    """AF-01: factorization, solves, log-determinant and inverse."""

    def test_factor_solve_logdet_inverse(self) -> None:
        """AF-01 factor, solution, log-determinant and inverse in closed form."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(AF01_MATRIX)
                lower = factor.lower
                expected = ((2.0, 0.0), (0.5, math.sqrt(11.0) / 2.0))
                for row, expected_row in zip(lower, expected, strict=True):
                    for value, wanted in zip(row, expected_row, strict=True):
                        self.assertAlmostEqual(value, wanted, delta=1e-14)
                solution = factor.solve(AF01_RHS)
                for value, wanted in zip(solution, AF01_SOLUTION, strict=True):
                    self.assertLessEqual(abs(value - wanted), 1e-14 * abs(wanted))
                self.assertLessEqual(
                    abs(factor.log_det() - math.log(11.0)), 1e-12 * math.log(11.0)
                )
                columns = factor.solve_many(((1.0, 0.0), (0.0, 1.0)))  # type: ignore[attr-defined]
                for column, wanted_column in zip(
                    columns, AF01_INVERSE_COLUMNS, strict=True
                ):
                    for value, wanted in zip(column, wanted_column, strict=True):
                        self.assertLessEqual(abs(value - wanted), 1e-14)
                inverse = factor.inverse()
                for i in range(2):
                    for j in range(2):
                        self.assertLessEqual(
                            abs(inverse[i][j] - AF01_INVERSE_COLUMNS[j][i]), 1e-14
                        )

    def test_solve_many_equals_repeated_solve(self) -> None:
        """Many columns equal repeated solves, and match exact solutions."""
        columns = ((1.0, 2.0), (3.0, -1.0), (0.0, 5.0), (-2.0, 0.5))
        python_factor = PythonBackend().factorize(AF01_MATRIX)
        many = python_factor.solve_many(columns)  # type: ignore[attr-defined]
        for column, result in zip(columns, many, strict=True):
            # Same operations in the same order: bit-identical.
            self.assertEqual(result, python_factor.solve(column))
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(AF01_MATRIX)
                results = factor.solve_many(columns)  # type: ignore[attr-defined]
                self.assertEqual(len(results), len(columns))
                for column, result in zip(columns, results, strict=True):
                    exact = _exact_solve(
                        _fractions(AF01_MATRIX), [Fraction(v) for v in column]
                    )
                    for value, wanted in zip(result, exact, strict=True):
                        self.assertLessEqual(
                            abs(Fraction(value) - wanted), Fraction(1, 10**14)
                        )

    def test_refusals_without_implicit_jitter(self) -> None:
        """Indefinite and singular inputs are refused; asymmetry on request."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                with self.assertRaises(ValueError):
                    backend.factorize(((1.0, 2.0), (2.0, 1.0)))
                with self.assertRaises(ValueError):
                    backend.factorize(((1.0, 1.0), (1.0, 1.0)))
                with self.assertRaises(ValueError):
                    backend.cholesky(((1.0, 1.0), (1.0, 1.0)))
                # Asymmetry A12 = 1, A21 = 2 is refused when asked for.
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    backend.factorize(((4.0, 1.0), (2.0, 3.0)), symmetry_tolerance=0.0)

    def test_scaled_residual_of_af01(self) -> None:
        """The AF-01 solution has a backward error at unit roundoff."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(AF01_MATRIX)
                solution = factor.solve(AF01_RHS)
                for kind in ("inf", "1", "fro"):
                    report = factor.scaled_residual(  # type: ignore[attr-defined]
                        AF01_MATRIX, solution, AF01_RHS, norm=kind
                    )
                    self.assertIsInstance(report, ScaledResidual)
                    self.assertEqual(report.norm, kind)
                    self.assertLessEqual(report.backward_error, 4.0 * UNIT_ROUNDOFF)


class SolveManyShapes(unittest.TestCase):
    """Argument checks and agreement between the backends."""

    def test_invalid_columns(self) -> None:
        """No column or a wrong length is refused."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(AF01_MATRIX)
                with self.assertRaises(ValueError):
                    factor.solve_many(())  # type: ignore[attr-defined]
                with self.assertRaises(ValueError):
                    factor.solve_many(((1.0, 2.0, 3.0),))  # type: ignore[attr-defined]
                with self.assertRaises(ValueError):
                    factor.solve_many(((1.0, 2.0), (1.0,)))  # type: ignore[attr-defined]

    def test_returns_tuples(self) -> None:
        """The tuple boundary holds for solve_many."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                result = backend.factorize(AF01_MATRIX).solve_many(  # type: ignore[attr-defined]
                    [[1.0, 2.0], [3.0, 4.0]]
                )
                self.assertIsInstance(result, tuple)
                self.assertTrue(all(isinstance(column, tuple) for column in result))
                self.assertTrue(
                    all(isinstance(v, float) for column in result for v in column)
                )

    @unittest.skipUnless(HAS_NUMPY, "NumPy is not installed")
    def test_numpy_agrees_with_reference_on_random_spd(self) -> None:
        """Both backends are within the condition-aware allowance of the exact solve."""
        size = 24
        matrix = _random_spd(size, 5)
        rng = random.Random(6)
        columns = tuple(
            tuple(rng.randint(-8, 8) / 4.0 for _ in range(size)) for _ in range(9)
        )
        reference = PythonBackend().factorize(matrix).solve_many(columns)  # type: ignore[attr-defined]
        numpy_result = linalg.NumPyBackend().factorize(matrix).solve_many(columns)  # type: ignore[attr-defined]
        rows = _fractions(matrix)
        kappa = float(_inf_norm(rows) * _inf_norm(_exact_inverse(rows)))
        allowance = size * (3 * size + 1) * kappa * UNIT_ROUNDOFF
        for first, second, column in zip(reference, numpy_result, columns, strict=True):
            exact = _exact_solve(rows, [Fraction(v) for v in column])
            scale = max(abs(float(v)) for v in exact)
            for value_a, value_b, wanted in zip(first, second, exact, strict=True):
                self.assertLessEqual(abs(value_a - float(wanted)), allowance * scale)
                self.assertLessEqual(abs(value_b - float(wanted)), allowance * scale)


class SymmetryCheckIsOptIn(unittest.TestCase):
    """The default keeps the lower-triangle behaviour; the keyword refuses."""

    ASYMMETRIC: Matrix = ((4.0, 100.0), (1.0, 4.0))
    LOWER_FACTOR = ((2.0, 0.0), (0.5, math.sqrt(3.75)))

    def test_default_reads_lower_triangle_only(self) -> None:
        """Current behaviour, kept for compatibility: no symmetry check."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                lower = backend.cholesky(self.ASYMMETRIC)
                for row, wanted_row in zip(lower, self.LOWER_FACTOR, strict=True):
                    for value, wanted in zip(row, wanted_row, strict=True):
                        self.assertAlmostEqual(value, wanted, delta=1e-14)
                factor = backend.factorize(self.ASYMMETRIC)
                self.assertAlmostEqual(factor.lower[1][1], math.sqrt(3.75), delta=1e-14)
        lower = cholesky(self.ASYMMETRIC)
        self.assertAlmostEqual(lower[1][0], 0.5, delta=1e-15)
        solution = solve_spd(self.ASYMMETRIC, (1.0, 2.0))
        symmetric = solve_spd(((4.0, 1.0), (1.0, 4.0)), (1.0, 2.0))
        self.assertEqual(solution, symmetric)

    def test_requested_check_refuses(self) -> None:
        """An asymmetric matrix is refused by every entry point when asked."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    backend.cholesky(self.ASYMMETRIC, symmetry_tolerance=1e-8)
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    backend.factorize(self.ASYMMETRIC, symmetry_tolerance=1e-8)
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    backend.solve_spd(
                        self.ASYMMETRIC, (1.0, 2.0), symmetry_tolerance=1e-8
                    )
        with self.assertRaisesRegex(ValueError, "symmetric"):
            cholesky(self.ASYMMETRIC, symmetry_tolerance=1e-8)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            solve_spd(self.ASYMMETRIC, (1.0, 2.0), symmetry_tolerance=1e-8)

    def test_symmetric_input_passes_and_is_unchanged(self) -> None:
        """A symmetric matrix gives identical results with and without the check."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                plain = backend.cholesky(AF01_MATRIX)
                checked = backend.cholesky(AF01_MATRIX, symmetry_tolerance=0.0)
                self.assertEqual(plain, checked)
                self.assertEqual(
                    backend.solve_spd(AF01_MATRIX, AF01_RHS),
                    backend.solve_spd(AF01_MATRIX, AF01_RHS, symmetry_tolerance=0.0),
                )

    def test_tolerance_is_relative_to_the_largest_entry(self) -> None:
        """The allowance is tol times the largest entry, with an exact boundary."""
        # |a01 - a10| = 0.5 and max|a| = 2, so the ratio is exactly 0.25.
        matrix: Matrix = ((2.0, 1.0), (0.5, 2.0))
        check_symmetric(matrix, 0.25)
        for name, backend in _backends():
            with self.subTest(backend=name):
                backend.cholesky(matrix, symmetry_tolerance=0.25)
                with self.assertRaises(ValueError):
                    backend.cholesky(matrix, symmetry_tolerance=0.2499)
        with self.assertRaises(ValueError):
            check_symmetric(matrix, 0.2499)

    def test_scale_invariance_of_the_check(self) -> None:
        """Scaling the matrix does not change the verdict."""
        for factor in (1e-20, 1.0, 1e20):
            scaled = tuple(
                tuple(factor * v for v in row) for row in ((2.0, 1.0), (0.5, 2.0))
            )
            check_symmetric(scaled, 0.25)
            with self.assertRaises(ValueError):
                check_symmetric(scaled, 0.2499)

    def test_check_precedes_factorization(self) -> None:
        """The symmetry refusal is raised before the definiteness failure."""
        # Asymmetric and indefinite: the symmetry message must win.
        matrix: Matrix = ((1.0, 5.0), (-3.0, 1.0))
        for name, backend in _backends():
            with self.subTest(backend=name):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    backend.factorize(matrix, symmetry_tolerance=0.0)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            cholesky(matrix, symmetry_tolerance=0.0)

    def test_invalid_tolerances_and_entries(self) -> None:
        """Negative, NaN and infinite tolerances, ragged and NaN input are refused."""
        for bad in (-1e-9, math.nan, math.inf):
            with self.subTest(tolerance=bad):
                with self.assertRaises(ValueError):
                    check_symmetric(AF01_MATRIX, bad)
                with self.assertRaises(ValueError):
                    cholesky(AF01_MATRIX, symmetry_tolerance=bad)
        with self.assertRaises(TypeError):
            check_symmetric(AF01_MATRIX, "0.1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            check_symmetric(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 0.0)
        with self.assertRaises(ValueError):
            check_symmetric(((1.0, math.nan), (math.nan, 1.0)), 0.0)
        for name, backend in _backends():
            with self.subTest(backend=name):
                with self.assertRaises(ValueError):
                    backend.cholesky(AF01_MATRIX, symmetry_tolerance=-1.0)

    def test_zero_matrix_is_symmetric_but_not_definite(self) -> None:
        """The zero matrix passes the check and fails the factorization."""
        zero: Matrix = ((0.0, 0.0), (0.0, 0.0))
        check_symmetric(zero, 0.0)
        for name, backend in _backends():
            with self.subTest(backend=name):
                with self.assertRaisesRegex(ValueError, "positive definite"):
                    backend.cholesky(zero, symmetry_tolerance=0.0)

    def test_jitter_and_symmetry_together(self) -> None:
        """The recorded shift enters both the solution and the residual."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(
                    AF01_MATRIX, jitter=0.5, symmetry_tolerance=0.0
                )
                self.assertEqual(factor.jitter, 0.5)
                solution = factor.solve(AF01_RHS)
                shifted = ((4.5, 1.0), (1.0, 3.5))
                exact = _exact_solve(
                    _fractions(shifted), [Fraction(v) for v in AF01_RHS]
                )
                for value, wanted in zip(solution, exact, strict=True):
                    self.assertLessEqual(
                        abs(Fraction(value) - wanted), Fraction(1, 10**14)
                    )
                report = factor.scaled_residual(  # type: ignore[attr-defined]
                    AF01_MATRIX, solution, AF01_RHS
                )
                self.assertLessEqual(report.backward_error, 4.0 * UNIT_ROUNDOFF)
                # Without the recorded shift the same pair is a poor solution.
                plain = scaled_residual(AF01_MATRIX, solution, AF01_RHS)
                self.assertGreater(plain.backward_error, 1e-2)


class ScaledResidualHelper(unittest.TestCase):
    """The backward-error report against an exact rational evaluation."""

    def test_matches_exact_arithmetic_for_every_norm(self) -> None:
        """The report equals an exact rational evaluation in each norm."""
        rng = random.Random(11)
        matrix: Matrix = tuple(
            tuple(rng.randint(-9, 9) / 8.0 for _ in range(3)) for _ in range(3)
        )
        rhs: Vector = tuple(rng.randint(-9, 9) / 4.0 for _ in range(3))
        solution: Vector = (0.3, -1.1, 0.7)  # deliberately not a solution
        for kind in ("inf", "1", "fro"):
            with self.subTest(norm=kind):
                report = scaled_residual(matrix, solution, rhs, norm=kind)
                wanted = _exact_eta(matrix, solution, rhs, kind)
                self.assertLessEqual(
                    abs(report.backward_error - wanted), 1e-13 * wanted
                )
                self.assertGreater(wanted, 1e-3)
                recomputed = report.residual_norm / (
                    report.matrix_norm * report.solution_norm + report.rhs_norm
                )
                self.assertAlmostEqual(report.backward_error, recomputed, delta=1e-15)

    def test_shift_enters_the_matrix_and_its_norm(self) -> None:
        """A shift changes the matrix whose residual and norm are measured."""
        solution = (0.1, 0.5)
        for kind in ("inf", "1", "fro"):
            with self.subTest(norm=kind):
                report = scaled_residual(
                    AF01_MATRIX, solution, AF01_RHS, jitter=0.25, norm=kind
                )
                wanted = _exact_eta(AF01_MATRIX, solution, AF01_RHS, kind, shift=0.25)
                self.assertLessEqual(
                    abs(report.backward_error - wanted), 1e-13 * wanted
                )

    def test_exact_solution_gives_zero_and_zero_denominator_gives_zero(self) -> None:
        """Exact solutions and zero denominators give the stated values."""
        identity = ((1.0, 0.0), (0.0, 1.0))
        report = scaled_residual(identity, (2.0, -3.0), (2.0, -3.0))
        self.assertEqual(report.backward_error, 0.0)
        zero = ((0.0, 0.0), (0.0, 0.0))
        self.assertEqual(
            scaled_residual(zero, (0.0, 0.0), (0.0, 0.0)).backward_error, 0.0
        )
        # With A = 0 and x = 0 the residual is b, so eta = ||b|| / ||b|| = 1.
        self.assertEqual(
            scaled_residual(zero, (0.0, 0.0), (1.0, 2.0)).backward_error, 1.0
        )

    def test_invalid_arguments(self) -> None:
        """A bad norm, shape, shift or entry is refused."""
        with self.assertRaises(ValueError):
            scaled_residual(AF01_MATRIX, (1.0, 2.0), (1.0, 2.0), norm="2")
        with self.assertRaises(ValueError):
            scaled_residual(AF01_MATRIX, (1.0,), (1.0, 2.0))
        with self.assertRaises(ValueError):
            scaled_residual(AF01_MATRIX, (1.0, 2.0), (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            scaled_residual(AF01_MATRIX, (1.0, 2.0), (1.0, 2.0), jitter=-1.0)
        with self.assertRaises(ValueError):
            scaled_residual(((1.0, 2.0),), (1.0,), (1.0,))
        with self.assertRaises(ValueError):
            scaled_residual(AF01_MATRIX, (math.nan, 1.0), (1.0, 2.0))


class HilbertConditionAwareBounds(unittest.TestCase):
    """Scaled Hilbert matrices, ``n = 4..10``, against exact Fraction solves."""

    def test_forward_and_backward_error_within_allowances(self) -> None:
        """Errors stay within the condition-aware allowances for n = 4 to 10."""
        for size in range(4, 11):
            matrix, _scale = _hilbert_scaled(size)
            rows = _fractions(matrix)
            kappa = float(_inf_norm(rows) * _inf_norm(_exact_inverse(rows)))
            rhs_columns = [
                tuple(float(i + 1) for i in range(size)),
                tuple(float((-1) ** i * (i + 2)) for i in range(size)),
                tuple(1.0 if i == size - 1 else 0.0 for i in range(size)),
            ]
            self.assertTrue(_exact_lower_is_nonnegative(rows))
            forward_allowance = (3 * size + 1) * kappa * UNIT_ROUNDOFF
            backward_allowance = size**2 * (3 * size + 1) * UNIT_ROUNDOFF
            self.assertLess(forward_allowance, 1.0)
            for name, backend in _backends():
                factor = backend.factorize(matrix)
                solutions = factor.solve_many(rhs_columns)  # type: ignore[attr-defined]
                for rhs, solution in zip(rhs_columns, solutions, strict=True):
                    with self.subTest(n=size, backend=name, kappa=kappa):
                        exact = _exact_solve(rows, [Fraction(v) for v in rhs])
                        error = max(
                            abs(Fraction(v) - w)
                            for v, w in zip(solution, exact, strict=True)
                        )
                        relative = float(error / max(abs(w) for w in exact))
                        self.assertLessEqual(relative, forward_allowance)
                        report = factor.scaled_residual(matrix, solution, rhs)  # type: ignore[attr-defined]
                        eta_exact = _exact_eta(matrix, solution, rhs, "inf")
                        self.assertLessEqual(eta_exact, backward_allowance)
                        # The float evaluation is within its own noise floor.
                        self.assertLessEqual(
                            abs(report.backward_error - eta_exact), 3.0 * UNIT_ROUNDOFF
                        )

    def test_condition_grows_as_expected(self) -> None:
        """Guard on the oracle: the exact condition number is huge at n = 10."""
        matrix, _ = _hilbert_scaled(10)
        rows = _fractions(matrix)
        kappa = float(_inf_norm(rows) * _inf_norm(_exact_inverse(rows)))
        self.assertGreater(kappa, 1e13)
        self.assertLess(kappa, 1e14)


class LuSolveScaleFreeThreshold(unittest.TestCase):
    """The pivot threshold is relative to ``max|A|`` with no absolute floor."""

    def test_scalar_regression(self) -> None:
        """Failed before the fix: threshold ``1e-14 max(1, max|A|)`` refused it."""
        solution = lu_solve(((1e-20,),), (1.0,))
        self.assertEqual(len(solution), 1)
        self.assertLessEqual(abs(solution[0] - 1e20), 1e-15 * 1e20)

    def test_scaled_systems_are_solved(self) -> None:
        """Systems scaled by 1e-20 to 1e20 are solved to the exact solution."""
        base: Matrix = ((0.0, 2.0, 1.0), (4.0, 1.0, 0.0), (1.0, 0.0, 3.0))
        rhs: Vector = (1.0, 2.0, 3.0)
        exact_base = _exact_solve(_fractions(base), [Fraction(v) for v in rhs])
        for factor in (1e-20, 1e-10, 1.0, 1e10, 1e20):
            with self.subTest(scale=factor):
                scaled = tuple(tuple(factor * v for v in row) for row in base)
                exact = _exact_solve(_fractions(scaled), [Fraction(v) for v in rhs])
                solution = lu_solve(scaled, rhs)
                for value, wanted in zip(solution, exact, strict=True):
                    self.assertLessEqual(
                        abs(Fraction(value) - wanted), abs(wanted) * Fraction(1, 10**13)
                    )
                # The unscaled solution divided by the factor is the same vector.
                for value, wanted in zip(solution, exact_base, strict=True):
                    self.assertLessEqual(
                        abs(value * factor - float(wanted)), 1e-13 * abs(float(wanted))
                    )

    def test_power_of_two_scaling_is_bit_exact(self) -> None:
        """Scaling by 2^k changes no pivot choice and no rounding."""
        base: Matrix = ((0.0, 2.0, 1.0), (4.0, 1.0, 0.0), (1.0, 0.0, 3.0))
        rhs: Vector = (1.0, 2.0, 3.0)
        reference = lu_solve(base, rhs)
        for power in (-66, -30, 30, 66):
            factor = 2.0**power
            scaled = tuple(tuple(factor * v for v in row) for row in base)
            result = lu_solve(scaled, rhs)
            self.assertEqual(result, tuple(v / factor for v in reference))

    def test_singular_systems_are_still_refused_at_every_scale(self) -> None:
        """Singular and nearly singular systems stay refused at every scale."""
        for factor in (1e-20, 1.0, 1e20):
            with self.subTest(scale=factor):
                with self.assertRaisesRegex(ValueError, "singular"):
                    lu_solve(
                        ((factor, 2 * factor), (2 * factor, 4 * factor)), (1.0, 1.0)
                    )
                with self.assertRaisesRegex(ValueError, "singular"):
                    lu_solve(((0.0, 0.0), (0.0, 0.0)), (1.0, 1.0))
                nearly = ((factor, factor), (factor, factor * (1.0 + 1e-15)))
                with self.assertRaisesRegex(ValueError, "singular"):
                    lu_solve(nearly, (1.0, 1.0))

    def test_zero_matrix_is_singular(self) -> None:
        """The zero matrix is singular."""
        with self.assertRaisesRegex(ValueError, "singular"):
            lu_solve(((0.0,),), (1.0,))
        with self.assertRaisesRegex(ValueError, "singular"):
            lu_solve(((0.0, 0.0), (0.0, 0.0)), (0.0, 0.0))

    def test_well_scaled_behaviour_is_unchanged(self) -> None:
        """Ordinary systems behave as before the threshold change."""
        solution = lu_solve(((0.0, 2.0), (3.0, 1.0)), (4.0, 5.0))
        self.assertAlmostEqual(solution[0], 1.0, delta=1e-14)
        self.assertAlmostEqual(solution[1], 2.0, delta=1e-14)
        with self.assertRaises(ValueError):
            lu_solve(((1.0, 2.0), (2.0, 4.0)), (1.0, 1.0))


class CompatibilityOfTheProtocols(unittest.TestCase):
    """The extension does not break objects written for the old protocol."""

    def test_old_style_factorization_is_still_a_factorization(self) -> None:
        """An object with only the old methods still satisfies the old protocol."""

        class OldFactorization:
            """Implements only the pre-existing protocol."""

            lower: Matrix = ((1.0,),)
            jitter = 0.0

            def solve_lower(self, right_hand_side: Vector) -> Vector:
                return right_hand_side

            def solve(self, right_hand_side: Vector) -> Vector:
                return right_hand_side

            def multiply_lower(self, vector: Vector) -> Vector:
                return vector

            def log_det(self) -> float:
                return 0.0

            def inverse(self) -> Matrix:
                return ((1.0,),)

        old = OldFactorization()
        self.assertIsInstance(old, CholeskyFactorization)
        self.assertNotIsInstance(old, ReusableCholeskyFactorization)

    def test_both_backends_return_reusable_factorizations(self) -> None:
        """Both backends satisfy the extended protocol."""
        for name, backend in _backends():
            with self.subTest(backend=name):
                factor = backend.factorize(AF01_MATRIX)
                self.assertIsInstance(factor, CholeskyFactorization)
                self.assertIsInstance(factor, ReusableCholeskyFactorization)

    def test_public_names_are_exported(self) -> None:
        """The new names are exported from the package."""
        for name in (
            "ReusableCholeskyFactorization",
            "ScaledResidual",
            "check_symmetric",
            "scaled_residual",
        ):
            self.assertIn(name, linalg.__all__)
            self.assertTrue(hasattr(linalg, name))

    def test_active_backend_selection_still_works(self) -> None:
        """The new keyword works through the selected backend."""
        for name, _backend in _backends():
            with use_backend(name) as active:
                self.assertEqual(active.name, name)
                self.assertEqual(
                    len(
                        cast(SymmetryGuardedBackend, active).solve_spd(
                            AF01_MATRIX, AF01_RHS, symmetry_tolerance=0.0
                        )
                    ),
                    2,
                )


class _OldStyleBackend:
    """A custom backend with the signatures of the protocol before ADR-0348."""

    def __init__(self) -> None:
        """Wrap the reference backend."""
        self._inner = PythonBackend()

    @property
    def name(self) -> str:
        """Return the registry name."""
        return "old-style"

    def cholesky(self, matrix: Matrix, *, jitter: float = 0.0) -> Matrix:
        """Return the lower factor."""
        return self._inner.cholesky(matrix, jitter=jitter)

    def factorize(
        self, matrix: Matrix, *, jitter: float = 0.0
    ) -> CholeskyFactorization:
        """Return a retained factorization."""
        return self._inner.factorize(matrix, jitter=jitter)

    def solve_lower(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve a lower-triangular system."""
        return self._inner.solve_lower(lower, right_hand_side)

    def solve_upper(self, upper: Matrix, right_hand_side: Vector) -> Vector:
        """Solve an upper-triangular system."""
        return self._inner.solve_upper(upper, right_hand_side)

    def cholesky_solve(self, lower: Matrix, right_hand_side: Vector) -> Vector:
        """Solve from a lower factor."""
        return self._inner.cholesky_solve(lower, right_hand_side)

    def solve_spd(self, matrix: Matrix, right_hand_side: Vector) -> Vector:
        """Solve an SPD system."""
        return self._inner.solve_spd(matrix, right_hand_side)

    def log_det_spd(self, matrix: Matrix) -> float:
        """Return the log-determinant."""
        return self._inner.log_det_spd(matrix)

    def inverse_spd(self, matrix: Matrix) -> Matrix:
        """Return the inverse."""
        return self._inner.inverse_spd(matrix)

    def matmul(self, left: Matrix, right: Matrix) -> Matrix:
        """Return a matrix product."""
        return self._inner.matmul(left, right)

    def matvec(self, matrix: Matrix, vector: Vector) -> Vector:
        """Return a matrix-vector product."""
        return self._inner.matvec(matrix, vector)

    def symmetric_eigen(self, matrix: Matrix) -> tuple[Vector, Matrix]:
        """Return eigenvalues and eigenvectors."""
        return self._inner.symmetric_eigen(matrix)


# These annotated assignments are the static check: ``mypy --strict`` on this
# file fails if the protocols reject an old-style backend or the new ones.
OLD_STYLE: DenseBackend = _OldStyleBackend()
GUARDED_PYTHON: SymmetryGuardedBackend = PythonBackend()


class OldStyleBackendCompatibility(unittest.TestCase):
    """A backend written before the keyword still works and still type-checks."""

    def test_old_style_backend_is_selectable(self) -> None:
        """It is a DenseBackend at runtime and can be activated."""
        self.assertIsInstance(OLD_STYLE, DenseBackend)
        with use_backend(OLD_STYLE) as active:
            self.assertEqual(active.name, "old-style")
            solution = active.solve_spd(AF01_MATRIX, AF01_RHS)
        for value, wanted in zip(solution, AF01_SOLUTION, strict=True):
            self.assertLessEqual(abs(value - wanted), 1e-14)

    def test_concrete_backends_take_the_keyword(self) -> None:
        """The concrete backends, not the base protocol, carry the keyword."""
        guarded: list[SymmetryGuardedBackend] = [GUARDED_PYTHON]
        if HAS_NUMPY:
            guarded.append(linalg.NumPyBackend())
        for backend in guarded:
            with self.subTest(backend=backend.name):
                backend.cholesky(AF01_MATRIX, symmetry_tolerance=0.0)


class NonFiniteInputToTheSymmetryCheck(unittest.TestCase):
    """Both backends refuse non-finite entries first, with one message."""

    def _guarded_outcome(
        self, backend: SymmetryGuardedBackend, matrix: Matrix
    ) -> tuple[str, str]:
        """Return the exception type and message of a guarded factorization."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            try:
                backend.cholesky(matrix, symmetry_tolerance=0.1)
            except ValueError as error:
                return type(error).__name__, str(error)
        return "none", ""

    def test_non_finite_entries_are_refused_identically(self) -> None:
        """NaN or infinity anywhere gives the same error on every backend."""
        inf = math.inf
        nan = math.nan
        cases: list[Matrix] = [
            ((1.0, 0.5), (0.5, nan)),
            ((nan, 0.5), (0.5, 1.0)),
            ((inf, 1.0), (1.0, 2.0)),
            ((1.0, 1.0), (1.0, -inf)),
            ((1.0, nan), (nan, 1.0)),
        ]
        for matrix in cases:
            outcomes = {
                name: self._guarded_outcome(b, matrix) for name, b in _backends()
            }
            outcomes["dense"] = self._dense_outcome(matrix)
            with self.subTest(matrix=matrix):
                self.assertEqual(len(set(outcomes.values())), 1, outcomes)
                kind, message = outcomes["python"]
                self.assertEqual(kind, "ValueError")
                self.assertIn("finite", message)
                self.assertNotIn("symmetric:", message)

    def _dense_outcome(self, matrix: Matrix) -> tuple[str, str]:
        """Outcome of ``linalg.cholesky`` with the same tolerance."""
        try:
            cholesky(matrix, symmetry_tolerance=0.1)
        except ValueError as error:
            return type(error).__name__, str(error)
        return "none", ""

    def test_overflowing_difference_is_asymmetry_without_warning(self) -> None:
        """A difference that overflows is refused as asymmetric, silently."""
        matrix: Matrix = ((1e308, 1e308), (-1e308, 1e308))
        outcomes = {name: self._guarded_outcome(b, matrix) for name, b in _backends()}
        outcomes["dense"] = self._dense_outcome(matrix)
        self.assertEqual(len(set(outcomes.values())), 1, outcomes)
        self.assertIn("symmetric", outcomes["python"][1])

    def test_diagonal_counts_in_the_scale(self) -> None:
        """A large diagonal entry makes the allowance larger."""
        matrix: Matrix = ((100.0, 1.0), (0.5, 100.0))
        for name, backend in _backends():
            with self.subTest(backend=name):
                backend.cholesky(matrix, symmetry_tolerance=0.005)
                with self.assertRaises(ValueError):
                    backend.cholesky(matrix, symmetry_tolerance=0.004)


def _old_rule_refuses(matrix: Matrix) -> bool:
    """Copy of the pre-ADR-0348 pivot test: ``1e-14 * max(1, max|A|)``."""
    size = len(matrix)
    work = [list(row) for row in matrix]
    largest = max(max(abs(v) for v in row) for row in matrix)
    threshold = 1e-14 * max(1.0, largest)
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot_row][column]) <= threshold:
            return True
        work[column], work[pivot_row] = work[pivot_row], work[column]
        for row in range(column + 1, size):
            factor = work[row][column] / work[column][column]
            for inner in range(column, size):
                work[row][inner] -= factor * work[column][inner]
    return False


class LuSolveIntendedDifference(unittest.TestCase):
    """Pin the one intended difference from the old rule (ADR-0348)."""

    def test_small_scale_system_was_refused_and_is_solved(self) -> None:
        """``1e-3 [[1, 1], [1, 1 + 1e-12]]``: old rule refuses, new one solves."""
        matrix: Matrix = tuple(
            tuple(1e-3 * v for v in row) for row in ((1.0, 1.0), (1.0, 1.0 + 1e-12))
        )
        rhs: Vector = (1.0, 2.0)
        self.assertTrue(_old_rule_refuses(matrix))
        solution = lu_solve(matrix, rhs)
        rows = _fractions(matrix)
        exact = _exact_solve(rows, [Fraction(v) for v in rhs])
        kappa = float(_inf_norm(rows) * _inf_norm(_exact_inverse(rows)))
        allowance = 10.0 * kappa * UNIT_ROUNDOFF
        self.assertLess(allowance, 1.0)
        error = max(abs(Fraction(v) - w) for v, w in zip(solution, exact, strict=True))
        self.assertLessEqual(float(error / max(abs(w) for w in exact)), allowance)

    def test_unit_scale_system_is_decided_identically(self) -> None:
        """Where ``max|A| >= 1`` the two rules agree on acceptance."""
        for matrix in (
            ((1.0, 1.0), (1.0, 1.0 + 1e-12)),
            ((1.0, 1.0), (1.0, 1.0 + 1e-15)),
            ((2.0, 1.0), (4.0, 2.0)),
        ):
            with self.subTest(matrix=matrix):
                try:
                    lu_solve(matrix, (1.0, 2.0))
                    new_refuses = False
                except ValueError:
                    new_refuses = True
                self.assertEqual(new_refuses, _old_rule_refuses(matrix))


if __name__ == "__main__":
    unittest.main()
