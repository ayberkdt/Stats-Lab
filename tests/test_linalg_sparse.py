"""Tests for the immutable CSR and CSC matrices of ``uncertis.numerics.linalg.sparse``.

Every expected value comes from a route that does not use the module under
test: exact ``fractions.Fraction`` arithmetic on a dictionary of entries built
in this file, closed forms derived in ADR-0383 and recomputed here with
``math`` (the Poisson eigenpairs, the series displacement of a bar), a Thomas
solver in ``Fraction`` for the tridiagonal systems, and a dense matrix built
by index arithmetic. The fixture identifier ``MI-06`` is that of the
mathematical-infrastructure fixture of the sparse storage (six triplets of
``A = [[3, 0, -1], [0, 4, 0], [5, 0, 2]]``). [EQ-LINALG-SPARSE-001],
[EQ-LINALG-SPARSE-002], [EQ-LINALG-SPARSE-003], [EQ-LINALG-SPARSE-004].

Large cases (``n = 10^5`` construction, product, transpose and five CG steps
without ``tracemalloc``, and the ``256 x 256`` grid) take a few seconds and run
in the fast tier; the traced peak-memory gate of ten times the size, which is
slow under ``tracemalloc``, is in the slow tier (``UNCERTIS_SLOW=1``).
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import math
import os
import pickle
import random
import sys
import tracemalloc
import unittest
from collections.abc import Iterator, Sequence
from fractions import Fraction
from unittest import mock

from uncertis.numerics.linalg import (
    BlockDiagonalOperator,
    COOBuilder,
    CountingOperator,
    CSCMatrix,
    CSRMatrix,
    LinearOperator,
    VStackOperator,
    adjoint_test,
    assemble_bar_stiffness,
    cholesky,
    conjugate_gradient,
    from_dense,
    from_triplets,
    lanczos_eigenpairs,
    lsmr,
    lsqr,
    minres,
    sparse_add,
    sparse_diagonal,
    sparse_from_diagonal,
    sparse_identity,
    sparse_kron,
    sparse_poisson_1d,
    sparse_poisson_2d,
    sparse_symmetry_report,
    to_csc,
    to_csr,
)

Dense = list[list[Fraction]]

MI_06_TRIPLETS = [
    (0, 0, 2.0),
    (0, 0, 1.0),
    (0, 2, -1.0),
    (1, 1, 4.0),
    (2, 0, 5.0),
    (2, 2, 2.0),
]
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


def exact_dense(
    shape: tuple[int, int], triplets: Sequence[tuple[int, int, float]]
) -> Dense:
    """Return the exact dense matrix of triplets (duplicates added exactly).

    References:
        [EQ-LINALG-SPARSE-001]. Independent oracle: ``Fraction`` arithmetic.

    """
    rows, columns = shape
    dense = [[Fraction(0)] * columns for _ in range(rows)]
    for i, j, v in triplets:
        dense[i][j] += Fraction(v)
    return dense


def exact_matvec(dense: Dense, x: Sequence[float]) -> list[Fraction]:
    """Return ``A x`` exactly.

    References:
        [EQ-LINALG-SPARSE-002]. Independent oracle.

    """
    return [
        sum((a * Fraction(b) for a, b in zip(row, x, strict=True)), Fraction(0))
        for row in dense
    ]


def exact_rmatvec(dense: Dense, y: Sequence[float]) -> list[Fraction]:
    """Return ``A'y`` exactly.

    References:
        [EQ-LINALG-SPARSE-002]. Independent oracle.

    """
    columns = len(dense[0]) if dense else 0
    return [
        sum((dense[i][j] * Fraction(y[i]) for i in range(len(dense))), Fraction(0))
        for j in range(columns)
    ]


def as_fractions(values: Sequence[float]) -> list[Fraction]:
    """Return the exact rational values of floats.

    References:
        No mathematical equation is evaluated.

    """
    return [Fraction(v) for v in values]


def thomas_solve(
    lower: Sequence[Fraction],
    diag: Sequence[Fraction],
    upper: Sequence[Fraction],
    rhs: Sequence[Fraction],
) -> list[Fraction]:
    """Solve a tridiagonal system exactly (Thomas algorithm in ``Fraction``).

    References:
        [EQ-LINALG-SPARSE-002]. Independent oracle for the solver tests.

    """
    n = len(diag)
    c = [Fraction(0)] * n
    d = [Fraction(0)] * n
    c[0] = upper[0] / diag[0] if n > 1 else Fraction(0)
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denominator = diag[i] - lower[i - 1] * c[i - 1]
        if i < n - 1:
            c[i] = upper[i] / denominator
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denominator
    x = [Fraction(0)] * n
    x[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def random_triplets(
    rng: random.Random, shape: tuple[int, int], count: int
) -> list[tuple[int, int, float]]:
    """Return random integer-valued triplets (duplicates allowed).

    References:
        No mathematical equation is evaluated.

    """
    rows, columns = shape
    return [
        (rng.randrange(rows), rng.randrange(columns), float(rng.randint(-5, 5)))
        for _ in range(count)
    ]


def mode_sine(j: int, k: int, n: int) -> float:
    """Return ``sin(j k pi / (n + 1))`` with the integer product reduced first.

    The reduction ``j k mod 2 (n + 1)`` is exact, so the argument handed to
    ``math.sin`` is below ``2 pi`` and carries a relative error of one
    rounding only.

    References:
        [EQ-LINALG-SPARSE-004]. Independent closed form.

    """
    return math.sin(math.pi * ((j * k) % (2 * (n + 1))) / (n + 1))


def structural_bytes(matrix: CSRMatrix | CSCMatrix) -> int:
    """Return the size in bytes of the three tuples and their elements.

    Counts the tuple headers and every distinct element object once. Small
    integers that Python caches are counted too, which overstates storage.

    References:
        No mathematical equation is evaluated.

    """
    total = 0
    for part in (matrix.indptr, matrix.indices, matrix.data):
        total += sys.getsizeof(part)
        total += sum(sys.getsizeof(item) for item in {id(v): v for v in part}.values())
    return total


@contextlib.contextmanager
def forbid_dense() -> Iterator[None]:
    """Make every dense materialization raise inside the ``with`` block.

    Patches the operator ``materialize`` (both names) and the sparse
    ``to_dense`` so that a sparse path that falls back to a dense matrix fails
    loudly.

    References:
        [EQ-LINALG-OP-001]. No equation is evaluated.

    """

    def refuse(*args: object, **kwargs: object) -> None:
        """Raise: a dense matrix must not be built here."""
        raise AssertionError("dense materialization on a sparse path")

    with (
        mock.patch("uncertis.numerics.linalg.materialize", refuse),
        mock.patch("uncertis.numerics.linalg.operators.materialize", refuse),
        mock.patch(
            "uncertis.numerics.linalg.sparse._CompressedMatrix.to_dense", refuse
        ),
    ):
        yield


class Mi06FixtureTests(unittest.TestCase):
    """Fixture MI-06: the worked sparse-storage example and its edge cases."""

    def test_mi_06_triplets_to_csr(self) -> None:
        """MI-06: six triplets give indptr (0,2,3,5), indices (0,2,1,0,2)."""
        before = copy.deepcopy(MI_06_TRIPLETS)
        matrix = from_triplets((3, 3), MI_06_TRIPLETS)
        self.assertIsInstance(matrix, CSRMatrix)
        self.assertEqual(matrix.shape, (3, 3))
        self.assertEqual(matrix.indptr, (0, 2, 3, 5))
        self.assertEqual(matrix.indices, (0, 2, 1, 0, 2))
        self.assertEqual(matrix.data, (3.0, -1.0, 4.0, 5.0, 2.0))
        self.assertEqual(matrix.nnz, 5)
        self.assertEqual(MI_06_TRIPLETS, before, "the input triplets changed")

    def test_mi_06_products(self) -> None:
        """MI-06: A x = (0, 8, 11) and A' x = (18, 8, 5) for x = (1, 2, 3)."""
        matrix = from_triplets((3, 3), MI_06_TRIPLETS)
        x = (1.0, 2.0, 3.0)
        self.assertEqual(matrix.matvec(x), (0.0, 8.0, 11.0))
        self.assertEqual(matrix.rmatvec(x), (18.0, 8.0, 5.0))
        self.assertEqual(matrix.transpose().matvec(x), (18.0, 8.0, 5.0))
        # the dense oracle of this file
        dense = [[3, 0, -1], [0, 4, 0], [5, 0, 2]]
        self.assertEqual(
            [sum(a * b for a, b in zip(r, x, strict=True)) for r in dense],
            [0.0, 8.0, 11.0],
        )

    def test_mi_06_csc(self) -> None:
        """MI-06: the CSC arrays of the same matrix, listed by hand."""
        matrix = from_triplets((3, 3), MI_06_TRIPLETS, format="csc")
        self.assertIsInstance(matrix, CSCMatrix)
        # columns: 0 -> rows 0, 2 (3, 5); 1 -> row 1 (4); 2 -> rows 0, 2 (-1, 2)
        self.assertEqual(matrix.indptr, (0, 2, 3, 5))
        self.assertEqual(matrix.indices, (0, 2, 1, 0, 2))
        self.assertEqual(matrix.data, (3.0, 5.0, 4.0, -1.0, 2.0))
        x = (1.0, 2.0, 3.0)
        self.assertEqual(matrix.matvec(x), (0.0, 8.0, 11.0))
        self.assertEqual(matrix.rmatvec(x), (18.0, 8.0, 5.0))
        self.assertEqual(matrix, from_triplets((3, 3), MI_06_TRIPLETS).to_csc())

    def test_mi_06_solve_recovers_x(self) -> None:
        """MI-06: solving A x = b with b = A x recovers x = (1, 2, 3)."""
        matrix = from_triplets((3, 3), MI_06_TRIPLETS)
        x = (1.0, 2.0, 3.0)
        b = matrix.matvec(x)
        # exact: Gauss-Jordan in Fraction on the dense matrix of this file
        rows = [
            [Fraction(v) for v in r] + [Fraction(c)]
            for r, c in zip([[3, 0, -1], [0, 4, 0], [5, 0, 2]], b, strict=True)
        ]
        for k in range(3):
            pivot = next(i for i in range(k, 3) if rows[i][k] != 0)
            rows[k], rows[pivot] = rows[pivot], rows[k]
            rows[k] = [v / rows[k][k] for v in rows[k]]
            for i in range(3):
                if i != k:
                    factor = rows[i][k]
                    rows[i] = [
                        a - factor * c for a, c in zip(rows[i], rows[k], strict=True)
                    ]
        self.assertEqual([rows[i][3] for i in range(3)], [1, 2, 3])
        result = lsqr(matrix, b, atol=1e-14, btol=1e-14)
        self.assertTrue(result.converged)
        for got, want in zip(result.solution, x, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)

    def test_mi_06_rectangular_with_empty_row(self) -> None:
        """MI-06: a 2 x 5 matrix with an empty row, in both formats."""
        triplets = [(0, 4, -1.0), (0, 1, 2.0)]
        matrix = from_triplets((2, 5), triplets)
        self.assertEqual(matrix.indptr, (0, 2, 2))
        self.assertEqual(matrix.indices, (1, 4))
        x = (1.0, 2.0, 3.0, 4.0, 5.0)
        self.assertEqual(matrix.matvec(x), (-1.0, 0.0))  # 2*2 - 5, empty row
        self.assertEqual(matrix.rmatvec((3.0, 7.0)), (0.0, 6.0, 0.0, 0.0, -3.0))
        transposed = matrix.transpose()
        self.assertEqual(transposed.shape, (5, 2))
        self.assertEqual(transposed.indptr, (0, 0, 1, 1, 1, 2))
        self.assertEqual(transposed.indices, (0, 0))
        self.assertEqual(transposed.data, (2.0, -1.0))
        csc = matrix.to_csc()
        self.assertEqual(csc.indptr, (0, 0, 1, 1, 1, 2))
        self.assertEqual(csc.matvec(x), (-1.0, 0.0))
        self.assertEqual(matrix.diagonal(), (0.0, 0.0))

    def test_mi_06_zero_nnz_and_empty_shapes(self) -> None:
        """MI-06: no stored entry, and shapes with a zero dimension."""
        zero = from_triplets((3, 4), [])
        self.assertEqual((zero.nnz, zero.indptr), (0, (0, 0, 0, 0)))
        self.assertEqual(zero.matvec((1.0,) * 4), (0.0,) * 3)
        self.assertEqual(zero.rmatvec((1.0,) * 3), (0.0,) * 4)
        for shape in ((0, 0), (0, 5), (5, 0)):
            matrix = from_triplets(shape, [])
            rows, columns = shape
            self.assertEqual(matrix.matvec((1.0,) * columns), (0.0,) * rows)
            self.assertEqual(matrix.rmatvec((1.0,) * rows), (0.0,) * columns)
            self.assertEqual(matrix.transpose().shape, (columns, rows))
            self.assertEqual(matrix.to_csc().shape, shape)
            self.assertEqual(matrix.diagonal(), ())
        self.assertEqual(from_dense(()).shape, (0, 0))
        self.assertEqual(from_dense(((), ())).shape, (2, 0))

    def test_mi_06_duplicate_cancellation_and_zero_policy(self) -> None:
        """MI-06: cancelling duplicates leave an explicit zero unless dropped."""
        triplets = [(0, 0, 1.0), (0, 0, -1.0), (1, 1, 2.0)]
        kept = from_triplets((2, 2), triplets)
        self.assertEqual((kept.nnz, kept.data), (2, (0.0, 2.0)))
        self.assertEqual(kept.indices, (0, 1))
        dropped = from_triplets((2, 2), triplets, explicit_zeros="drop")
        self.assertEqual(
            (dropped.nnz, dropped.data, dropped.indices), (1, (2.0,), (1,))
        )
        self.assertEqual(kept.eliminate_zeros(), dropped)
        self.assertNotEqual(kept, dropped)  # an explicit zero is not a missing entry
        self.assertEqual(kept.matvec((3.0, 4.0)), dropped.matvec((3.0, 4.0)))
        csc = from_triplets((2, 2), triplets, format="csc", explicit_zeros="drop")
        self.assertEqual((csc.nnz, csc.indices), (1, (1,)))
        # a small coefficient is never dropped
        tiny = from_triplets((1, 1), [(0, 0, 1e-300)], explicit_zeros="drop")
        self.assertEqual(tiny.data, (1e-300,))

    def test_mi_06_duplicates_sum_in_input_order(self) -> None:
        """MI-06: duplicates are added left to right, as documented."""
        values = [1e16, 1.0, -1e16]
        forward = from_triplets((1, 1), [(0, 0, v) for v in values])
        reverse = from_triplets((1, 1), [(0, 0, v) for v in reversed(values)])
        # plain IEEE additions written out in this file
        self.assertEqual(forward.data, ((1e16 + 1.0) + -1e16,))
        self.assertEqual(reverse.data, ((-1e16 + 1.0) + 1e16,))
        self.assertEqual(forward.data, (0.0,))
        self.assertEqual(reverse.data, (0.0,))
        other = from_triplets((1, 1), [(0, 0, v) for v in (1e16, -1e16, 1.0)])
        self.assertEqual(other.data, (1.0,))  # (1e16 - 1e16) + 1

    def test_mi_06_unsorted_input_gives_one_canonical_matrix(self) -> None:
        """MI-06: every order of the triplets gives the same arrays."""
        reference = from_triplets((3, 3), MI_06_TRIPLETS)
        reference_csc = from_triplets((3, 3), MI_06_TRIPLETS, format="csc")
        for order in itertools.permutations(MI_06_TRIPLETS):
            self.assertEqual(from_triplets((3, 3), order), reference)
            self.assertEqual(from_triplets((3, 3), order, format="csc"), reference_csc)

    def test_mi_06_invalid_indices_and_values(self) -> None:
        """MI-06: negative or out-of-range indices and bad values are refused."""
        for bad in ((-1, 0, 1.0), (3, 0, 1.0), (0, -1, 1.0), (0, 3, 1.0)):
            with self.assertRaisesRegex(ValueError, "outside"):
                from_triplets((3, 3), [bad])
        for bad_index in ((0.0, 0, 1.0), (0, 1.5, 1.0), (True, 0, 1.0), ("0", 0, 1.0)):
            with self.assertRaises(TypeError):
                from_triplets((3, 3), [bad_index])
        for bad_value in (math.inf, -math.inf, math.nan, 10**400):
            with self.assertRaises(ValueError):
                from_triplets((3, 3), [(0, 0, bad_value)])
        for bad_value in ("1", None, True, 1j):
            with self.assertRaises(TypeError):
                from_triplets((3, 3), [(0, 0, bad_value)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            from_triplets((3, 3), [(0, 0)])  # type: ignore[list-item]
        for shape in ((-1, 2), (2, -1)):
            with self.assertRaises(ValueError):
                from_triplets(shape, [])
        with self.assertRaises(TypeError):
            from_triplets((2.0, 2), [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            from_triplets((2, 2), [], format="coo")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            from_triplets((2, 2), [], explicit_zeros="small")  # type: ignore[arg-type]

    def test_mi_06_failed_extend_leaves_builder_unchanged(self) -> None:
        """MI-06: a bad triplet in ``extend`` adds none of the others."""
        builder = COOBuilder((2, 2))
        builder.add(0, 0, 1.0)
        with self.assertRaises(ValueError):
            builder.extend([(1, 1, 2.0), (2, 0, 3.0)])
        self.assertEqual(builder.triplets(), ((0, 0, 1.0),))
        self.assertEqual(len(builder), 1)
        with self.assertRaises(ValueError):
            builder.add(0, 0, math.nan)
        self.assertEqual(len(builder), 1)

    def test_mi_06_duplicates_overflowing_are_refused(self) -> None:
        """MI-06: two finite duplicates whose sum overflows are an error."""
        for fmt in ("csr", "csc"):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                from_triplets(
                    (2, 2),
                    [(1, 0, 1e308), (1, 0, 1e308)],
                    format=fmt,  # type: ignore[arg-type]
                )

    def test_mi_06_malformed_arrays_are_refused(self) -> None:
        """MI-06: the constructor refuses every malformed compressed array."""
        good = ((2, 3), (0, 1, 2), (0, 2), (1.0, 2.0))
        CSRMatrix(*good)  # the reference is accepted
        cases = {
            "length": ((2, 3), (0, 1), (0, 2), (1.0, 2.0)),
            "start": ((2, 3), (1, 1, 2), (0, 2), (1.0, 2.0)),
            "decreasing": ((2, 3), (0, 2, 1), (0, 2), (1.0, 2.0)),
            "end": ((2, 3), (0, 1, 3), (0, 2), (1.0, 2.0)),
            "overshoot": ((2, 3), (0, 5, 3), (0, 1, 2), (1.0, 2.0, 3.0)),
            "short end": ((2, 3), (0, 1, 1), (0, 2), (1.0, 2.0)),
            "lengths": ((2, 3), (0, 1, 2), (0, 2), (1.0,)),
            "range": ((2, 3), (0, 1, 2), (0, 3), (1.0, 2.0)),
            "negative": ((2, 3), (0, 1, 2), (0, -1), (1.0, 2.0)),
            "unsorted": ((2, 3), (0, 2, 2), (2, 0), (1.0, 2.0)),
            "repeated": ((2, 3), (0, 2, 2), (1, 1), (1.0, 2.0)),
            "nan": ((2, 3), (0, 1, 2), (0, 2), (1.0, math.nan)),
            "inf": ((2, 3), (0, 1, 2), (0, 2), (math.inf, 2.0)),
        }
        for name, case in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                CSRMatrix(*case)  # type: ignore[arg-type]
            with self.subTest(name + " (csc)"), self.assertRaises(ValueError):
                CSCMatrix(case[0][::-1], *case[1:])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CSRMatrix((2, 3), (0, 1.0, 2), (0, 2), (1.0, 2.0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            CSRMatrix((2, 3), (0, 1, 2), (0, 2), ("a", 2.0))  # type: ignore[arg-type]

    def test_mi_06_infinities_in_vectors(self) -> None:
        """MI-06: a nonfinite input or an overflowing output is refused."""
        matrix = from_triplets((2, 2), [(0, 0, 1.0), (1, 1, 1e300)])
        for bad in (math.inf, math.nan):
            with self.assertRaises(ValueError):
                matrix.matvec((bad, 0.0))
            with self.assertRaises(ValueError):
                matrix.rmatvec((0.0, bad))
        with self.assertRaises(ValueError):
            matrix.matvec((1.0, 1e300))  # 1e300 * 1e300 overflows
        with self.assertRaises(ValueError):
            matrix.rmatvec((1.0, 1e300))
        with self.assertRaises(ValueError):
            matrix.matvec((1.0,))  # wrong length

    def test_mi_06_huge_and_small_scales(self) -> None:
        """MI-06: entries near the float limits are stored and multiplied."""
        matrix = from_triplets((2, 2), [(0, 0, 1e300), (1, 1, 1e-300)])
        self.assertEqual(matrix.matvec((1.0, 1.0)), (1e300, 1e-300))
        self.assertEqual(matrix.matvec((1e-300, 1e300)), (1.0, 1.0))
        self.assertEqual(matrix.matvec((1.0, 1e-300)), (1e300, 0.0))  # underflow
        # the 2-norm uses hypot: the naive sum of squares would overflow or underflow
        wide = from_triplets((1, 2), [(0, 0, 1e300), (0, 1, 1e300)])
        self.assertAlmostEqual(
            wide.row_norms()[0] / (1e300 * math.sqrt(2.0)), 1.0, delta=1e-15
        )
        narrow = from_triplets((1, 2), [(0, 0, 1e-200), (0, 1, 1e-200)])
        self.assertAlmostEqual(
            narrow.row_norms()[0] / (1e-200 * math.sqrt(2.0)), 1.0, delta=1e-15
        )

    def test_mi_06_transpose_twice_is_the_identity(self) -> None:
        """MI-06: ``A'' = A`` bit for bit, for both formats and random matrices."""
        rng = random.Random(606)
        for _ in range(60):
            shape = (rng.randrange(0, 8), rng.randrange(0, 8))
            if 0 in shape:
                triplets: list[tuple[int, int, float]] = []
            else:
                triplets = random_triplets(rng, shape, rng.randrange(0, 25))
            for fmt in ("csr", "csc"):
                matrix = from_triplets(shape, triplets, format=fmt)  # type: ignore[arg-type]
                self.assertEqual(matrix.transpose().transpose(), matrix)
                self.assertEqual(
                    matrix.to_csc().to_csr().to_csc().to_csr(), matrix.to_csr()
                )

    def test_mi_06_random_matrices_against_exact_dense(self) -> None:
        """MI-06: entries, products and transposes equal exact rational algebra."""
        rng = random.Random(61)
        for _ in range(120):
            shape = (rng.randrange(1, 8), rng.randrange(1, 8))
            triplets = random_triplets(rng, shape, rng.randrange(0, 30))
            exact = exact_dense(shape, triplets)
            x = [float(rng.randint(-4, 4)) for _ in range(shape[1])]
            y = [float(rng.randint(-4, 4)) for _ in range(shape[0])]
            for fmt in ("csr", "csc"):
                matrix = from_triplets(shape, triplets, format=fmt)  # type: ignore[arg-type]
                self.assertEqual(
                    [
                        [Fraction(v) for v in r]
                        for r in matrix.to_dense(max_entries=100)
                    ],
                    exact,
                )
                self.assertEqual(as_fractions(matrix.matvec(x)), exact_matvec(exact, x))
                self.assertEqual(
                    as_fractions(matrix.rmatvec(y)), exact_rmatvec(exact, y)
                )
                self.assertEqual(
                    as_fractions(matrix.transpose().matvec(y)), exact_rmatvec(exact, y)
                )
                for i, row in enumerate(exact):
                    for j, value in enumerate(row):
                        self.assertEqual(Fraction(matrix.entry(i, j)), value)
                self.assertEqual(
                    sparse_diagonal(matrix),
                    tuple(float(exact[k][k]) for k in range(min(shape))),
                )

    def test_mi_06_csr_and_csc_routes_agree(self) -> None:
        """MI-06: COO to CSR to CSC equals COO to CSC, with duplicates."""
        rng = random.Random(62)
        for _ in range(50):
            shape = (rng.randrange(1, 9), rng.randrange(1, 9))
            triplets = random_triplets(rng, shape, rng.randrange(0, 40))
            csr = from_triplets(shape, triplets)
            csc = from_triplets(shape, triplets, format="csc")
            self.assertEqual(csr.to_csc(), csc)
            self.assertEqual(csc.to_csr(), csr)
            self.assertEqual(to_csr(csc), csr)
            self.assertEqual(to_csc(csr), csc)
            builder = COOBuilder(shape)
            builder.extend(triplets)
            self.assertEqual(to_csr(builder), csr)
            self.assertEqual(to_csc(builder), csc)

    def test_mi_06_storage_order_of_triplets(self) -> None:
        """MI-06: ``to_triplets`` lists the stored entries of each format."""
        csr = from_triplets((3, 3), MI_06_TRIPLETS)
        self.assertEqual(
            csr.to_triplets(),
            ((0, 0, 3.0), (0, 2, -1.0), (1, 1, 4.0), (2, 0, 5.0), (2, 2, 2.0)),
        )
        self.assertEqual(
            csr.to_csc().to_triplets(),
            ((0, 0, 3.0), (2, 0, 5.0), (1, 1, 4.0), (0, 2, -1.0), (2, 2, 2.0)),
        )


class ImmutabilityAndConversionTests(unittest.TestCase):
    """The matrices are immutable values; dense conversion needs a limit."""

    def setUp(self) -> None:
        """Build the MI-06 matrix."""
        self.matrix = from_triplets((3, 3), MI_06_TRIPLETS)

    def test_no_attribute_can_be_assigned_or_deleted(self) -> None:
        """Assignment and deletion raise; the arrays are tuples."""
        for name in ("data", "_data", "shape", "extra"):
            with self.assertRaises(AttributeError):
                setattr(self.matrix, name, ())
        with self.assertRaises(AttributeError):
            del self.matrix._data
        self.assertIsInstance(self.matrix.data, tuple)
        self.assertIsInstance(self.matrix.indices, tuple)
        self.assertIsInstance(self.matrix.indptr, tuple)

    def test_operations_return_new_objects_and_keep_the_input(self) -> None:
        """Scaling, shifting, selection and transposition never mutate."""
        snapshot = (self.matrix.indptr, self.matrix.indices, self.matrix.data)
        self.matrix.scale(2.0)
        self.matrix.scale_rows((1.0, 2.0, 3.0))
        self.matrix.scale_columns((1.0, 2.0, 3.0))
        self.matrix.shift_diagonal(5.0)
        self.matrix.submatrix([0, 1], [1, 2])
        self.matrix.transpose()
        self.matrix.to_csc()
        self.matrix.eliminate_zeros()
        self.matrix.symmetry_report()
        sparse_add(self.matrix, self.matrix)
        sparse_kron(self.matrix, self.matrix)
        self.assertEqual(
            snapshot, (self.matrix.indptr, self.matrix.indices, self.matrix.data)
        )

    def test_matvec_does_not_modify_a_list_argument(self) -> None:
        """A list passed to ``matvec`` and ``rmatvec`` is left untouched."""
        x = [1.0, 2.0, 3.0]
        self.matrix.matvec(x)
        self.matrix.rmatvec(x)
        self.assertEqual(x, [1.0, 2.0, 3.0])

    def test_copy_pickle_equality_and_hash(self) -> None:
        """Copies and pickles compare equal and hash alike; formats differ."""
        for clone in (copy.copy(self.matrix), copy.deepcopy(self.matrix)):
            self.assertEqual(clone, self.matrix)
            self.assertEqual(hash(clone), hash(self.matrix))
        loaded = pickle.loads(pickle.dumps(self.matrix.to_csc()))
        self.assertEqual(loaded, self.matrix.to_csc())
        self.assertNotEqual(self.matrix, self.matrix.to_csc())
        self.assertNotEqual(self.matrix, "not a matrix")
        self.assertIn("nnz=5", repr(self.matrix))

    def test_to_dense_needs_an_explicit_limit(self) -> None:
        """``to_dense`` has no default limit and refuses a larger matrix."""
        with self.assertRaises(TypeError):
            self.matrix.to_dense()  # type: ignore[call-arg]
        self.assertEqual(
            self.matrix.to_dense(max_entries=9),
            ((3.0, 0.0, -1.0), (0.0, 4.0, 0.0), (5.0, 0.0, 2.0)),
        )
        with self.assertRaisesRegex(ValueError, "max_entries"):
            self.matrix.to_dense(max_entries=8)
        with self.assertRaises(ValueError):
            self.matrix.to_dense(max_entries=-1)
        with self.assertRaises(TypeError):
            self.matrix.to_dense(max_entries=9.0)  # type: ignore[arg-type]
        huge = sparse_poisson_1d(10**5)
        with self.assertRaises(ValueError):
            huge.to_dense(max_entries=10**6)

    def test_from_dense_and_conversion_errors(self) -> None:
        """``from_dense`` drops zeros by default; bad input is refused."""
        matrix = from_dense([[3, 0, -1], [0, 4, 0], [5, 0, 2]])
        self.assertEqual(matrix, self.matrix)
        self.assertEqual(from_dense([[0, 1]], explicit_zeros="keep").nnz, 2)
        self.assertEqual(to_csr([[3, 0, -1], [0, 4, 0], [5, 0, 2]]), self.matrix)
        with self.assertRaises(ValueError):
            from_dense([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            from_dense([[1.0, math.nan]])
        with self.assertRaises(TypeError):
            to_csr(3.0)
        with self.assertRaises(TypeError):
            to_csc("matrix")

    def test_entry_lookup(self) -> None:
        """``entry`` returns stored values, zero elsewhere, and checks bounds."""
        self.assertEqual(self.matrix.entry(0, 2), -1.0)
        self.assertEqual(self.matrix.entry(0, 1), 0.0)
        self.assertEqual(self.matrix.to_csc().entry(2, 0), 5.0)
        with self.assertRaises(IndexError):
            self.matrix.entry(3, 0)
        with self.assertRaises(TypeError):
            self.matrix.entry(0.0, 0)  # type: ignore[arg-type]


class OperatorProtocolTests(unittest.TestCase):
    """The matrices are ``LinearOperator`` objects accepted by the solvers."""

    def test_protocol_and_adjoint_identity(self) -> None:
        """Both formats satisfy the protocol and the dot-product test."""
        rng = random.Random(70)
        for fmt in ("csr", "csc"):
            matrix = from_triplets(
                (6, 9),
                random_triplets(rng, (6, 9), 20),
                format=fmt,  # type: ignore[arg-type]
            )
            self.assertIsInstance(matrix, LinearOperator)
            for _ in range(5):
                x = [rng.uniform(-1, 1) for _ in range(9)]
                y = [rng.uniform(-1, 1) for _ in range(6)]
                self.assertTrue(adjoint_test(matrix, x, y, tolerance=1e-13).passed)

    def test_wrong_transpose_is_detected(self) -> None:
        """Negative control: a swapped action fails the dot-product test."""

        class WrongTranspose:
            """Uses ``A x`` as the transpose action (wrong unless symmetric)."""

            def __init__(self, inner: CSRMatrix) -> None:
                """Wrap a square matrix."""
                self.inner = inner
                self.shape = inner.shape

            def matvec(self, vector: Sequence[float]) -> tuple[float, ...]:
                """Return ``A x``."""
                return self.inner.matvec(vector)

            def rmatvec(self, vector: Sequence[float]) -> tuple[float, ...]:
                """Return ``A y`` where ``A'y`` is required."""
                return self.inner.matvec(vector)

        matrix = from_triplets((3, 3), MI_06_TRIPLETS)
        x, y = (1.0, 2.0, 3.0), (3.0, -1.0, 2.0)
        self.assertTrue(adjoint_test(matrix, x, y).passed)
        self.assertFalse(adjoint_test(WrongTranspose(matrix), x, y).passed)

    def test_bitwise_agreement_of_scatter_and_transpose(self) -> None:
        """``A'y`` by scatter equals ``transpose(A) y`` bit for bit."""
        rng = random.Random(71)
        matrix = from_triplets((20, 15), random_triplets(rng, (20, 15), 60))
        y = [rng.uniform(-1, 1) for _ in range(20)]
        self.assertEqual(matrix.rmatvec(y), matrix.transpose().matvec(y))

    def test_counting_operator_and_operator_algebra(self) -> None:
        """The matrices work inside ``CountingOperator`` and the stack classes."""
        matrix = from_triplets((3, 3), MI_06_TRIPLETS)
        counted = CountingOperator(matrix)
        counted.matvec((1.0, 2.0, 3.0))
        counted.rmatvec((1.0, 2.0, 3.0))
        counted.rmatvec((1.0, 2.0, 3.0))
        self.assertEqual((counted.counts.forward, counted.counts.transpose), (1, 2))
        stacked = VStackOperator([matrix, sparse_identity(3)])
        y = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        self.assertEqual(
            stacked.rmatvec(y),
            tuple(a + b for a, b in zip(matrix.rmatvec(y[:3]), y[3:], strict=True)),
        )
        block = BlockDiagonalOperator([matrix, sparse_poisson_1d(2)])
        self.assertEqual(block.shape, (5, 5))
        self.assertTrue(
            adjoint_test(block, (1.0,) * 5, (1.0, -1.0, 2.0, 0.5, 3.0)).passed
        )

    def test_conjugate_gradient_on_poisson(self) -> None:
        """CG solves the Poisson system; the exact solution is built here."""
        n = 40
        x_true = [
            math.sin(3.0 * math.pi * (k + 1) / (n + 1)) + 0.25 * (k % 3)
            for k in range(n)
        ]
        b = [
            2.0 * x_true[k]
            - (x_true[k - 1] if k else 0.0)
            - (x_true[k + 1] if k < n - 1 else 0.0)
            for k in range(n)
        ]
        for matrix in (sparse_poisson_1d(n), sparse_poisson_1d(n).to_csc()):
            result = conjugate_gradient(matrix, b, tolerance=1e-12)
            self.assertTrue(result.converged, result.stop_reason)
            self.assertLess(
                max(abs(a - c) for a, c in zip(result.solution, x_true, strict=True)),
                1e-9,
            )

    def test_lsqr_and_lsmr_on_a_nonsymmetric_system(self) -> None:
        """LSQR and LSMR solve a convection-diffusion tridiagonal system."""
        n = 25
        lower, diag, upper = Fraction(-3, 2), Fraction(2), Fraction(-1, 2)
        triplets = [(i, i, 2.0) for i in range(n)]
        triplets += [(i, i - 1, -1.5) for i in range(1, n)]
        triplets += [(i, i + 1, -0.5) for i in range(n - 1)]
        rng = random.Random(72)
        rhs = [float(rng.randint(-5, 5)) for _ in range(n)]
        exact = thomas_solve(
            [lower] * (n - 1), [diag] * n, [upper] * (n - 1), as_fractions(rhs)
        )
        for fmt in ("csr", "csc"):
            matrix = from_triplets((n, n), triplets, format=fmt)  # type: ignore[arg-type]
            for solver in (lsqr, lsmr):
                result = solver(matrix, rhs, atol=1e-13, btol=1e-13)
                self.assertTrue(result.converged, result.stop_reason)
                error = max(
                    abs(Fraction(a) - e)
                    for a, e in zip(result.solution, exact, strict=True)
                )
                self.assertLess(float(error), 1e-8, solver.__name__)

    def test_minres_on_a_symmetric_indefinite_system(self) -> None:
        """MINRES solves ``T - 2 I`` (indefinite, nonsingular for n = 20)."""
        n = 20
        matrix = sparse_poisson_1d(n).shift_diagonal(-2.0)  # tridiag(-1, 0, -1)
        rng = random.Random(73)
        b = [float(rng.randint(-4, 4)) for _ in range(n)]
        result = minres(matrix, b, tolerance=1e-12)
        self.assertTrue(result.converged, result.stop_reason)
        # independent residual from the stencil written out here
        residual = [
            b[k]
            + (result.solution[k - 1] if k else 0.0)
            + (result.solution[k + 1] if k < n - 1 else 0.0)
            for k in range(n)
        ]
        self.assertLess(math.hypot(*residual), 1e-9 * math.hypot(*b))

    def test_solvers_never_materialize_a_sparse_matrix(self) -> None:
        """No dense fallback: the solvers run with materialization forbidden."""
        matrix = sparse_poisson_1d(50)
        b = [1.0] * 50
        with forbid_dense():
            self.assertTrue(conjugate_gradient(matrix, b).converged)
            self.assertTrue(minres(matrix, b).converged)
            self.assertTrue(lsqr(matrix, b).converged)
            matrix.transpose()
            matrix.symmetry_report()
            matrix.row_norms()
            sparse_poisson_2d(8)
        with forbid_dense(), self.assertRaises(AssertionError):
            matrix.to_dense(max_entries=10**6)


class OperationTests(unittest.TestCase):
    """Diagonal, norms, scaling, shift, selection, sums and products."""

    def setUp(self) -> None:
        """Build the MI-06 matrix in both formats."""
        self.matrices = (
            from_triplets((3, 3), MI_06_TRIPLETS),
            from_triplets((3, 3), MI_06_TRIPLETS, format="csc"),
        )

    def test_products_add_in_increasing_index_order(self) -> None:
        """Sums run left to right from 0.0 (a compensated sum would give 1.0)."""
        row = from_triplets((1, 3), [(0, 0, 1e16), (0, 1, 1.0), (0, 2, -1e16)])
        ones = (1.0, 1.0, 1.0)
        # plain IEEE additions written out here: ((0 + 1e16) + 1) - 1e16
        self.assertEqual(row.matvec(ones), (((0.0 + 1e16) + 1.0) + -1e16,))
        self.assertEqual(row.matvec(ones), (0.0,))
        for matrix in (row.transpose(), row.transpose().to_csc()):
            self.assertEqual(matrix.rmatvec(ones), (0.0,))  # scatter, row order
            self.assertEqual(matrix.to_csc().rmatvec(ones), (0.0,))
        self.assertEqual(row.to_csc().matvec(ones), (0.0,))

    def test_diagonal_and_rectangular_diagonal(self) -> None:
        """The diagonal has length ``min(m, n)`` with zeros for missing entries."""
        for matrix in self.matrices:
            self.assertEqual(sparse_diagonal(matrix), (3.0, 4.0, 2.0))
        wide = from_triplets((2, 4), [(0, 0, 1.0), (1, 3, 5.0)])
        self.assertEqual(wide.diagonal(), (1.0, 0.0))
        tall = from_triplets((4, 2), [(1, 1, 7.0), (3, 0, 5.0)])
        self.assertEqual(tall.to_csc().diagonal(), (0.0, 7.0))

    def test_row_and_column_norms(self) -> None:
        """Norms of the rows and columns of the MI-06 matrix, by hand."""
        for matrix in self.matrices:
            self.assertEqual(matrix.row_norms(1), (4.0, 4.0, 7.0))
            self.assertEqual(matrix.row_norms(math.inf), (3.0, 4.0, 5.0))
            self.assertEqual(matrix.column_norms(1), (8.0, 4.0, 3.0))
            self.assertEqual(matrix.column_norms(math.inf), (5.0, 4.0, 2.0))
            for got, want in zip(
                matrix.row_norms(), (math.sqrt(10), 4.0, math.sqrt(29)), strict=True
            ):
                self.assertAlmostEqual(got / want, 1.0, delta=2e-16)
            for got, want in zip(
                matrix.column_norms(), (math.sqrt(34), 4.0, math.sqrt(5)), strict=True
            ):
                self.assertAlmostEqual(got / want, 1.0, delta=2e-16)
            with self.assertRaises(ValueError):
                matrix.row_norms(3)

    def test_scaling(self) -> None:
        """``scale``, ``scale_rows`` and ``scale_columns`` against exact values."""
        exact = exact_dense((3, 3), MI_06_TRIPLETS)
        rows, columns = (2.0, -1.0, 0.5), (1.0, 0.25, -4.0)
        for matrix in self.matrices:
            self.assertEqual(
                [
                    [Fraction(v) for v in r]
                    for r in matrix.scale(-3.0).to_dense(max_entries=9)
                ],
                [[-3 * v for v in r] for r in exact],
            )
            self.assertEqual(
                [
                    [Fraction(v) for v in r]
                    for r in matrix.scale_rows(rows).to_dense(max_entries=9)
                ],
                [[Fraction(rows[i]) * exact[i][j] for j in range(3)] for i in range(3)],
            )
            self.assertEqual(
                [
                    [Fraction(v) for v in r]
                    for r in matrix.scale_columns(columns).to_dense(max_entries=9)
                ],
                [
                    [exact[i][j] * Fraction(columns[j]) for j in range(3)]
                    for i in range(3)
                ],
            )
            self.assertEqual(matrix.scale(0.0).nnz, matrix.nnz)  # structure is kept
            self.assertEqual(matrix.scale(0.0).eliminate_zeros().nnz, 0)
            with self.assertRaises(ValueError):
                matrix.scale_rows((1.0, 2.0))
            with self.assertRaises(ValueError):
                matrix.scale(1e308).scale(10.0)
            with self.assertRaises(ValueError):
                matrix.scale(math.inf)

    def test_diagonal_shift(self) -> None:
        """``A + sigma I`` keeps the structure and inserts missing diagonals."""
        for matrix in self.matrices:
            shifted = matrix.shift_diagonal(1.5)
            self.assertEqual(shifted.diagonal(), (4.5, 5.5, 3.5))
            self.assertEqual(shifted.nnz, matrix.nnz)
            self.assertEqual(matrix.shift_diagonal(0.0), matrix)
        swap = from_triplets((2, 2), [(0, 1, 1.0), (1, 0, 1.0)])
        for fmt_matrix in (swap, swap.to_csc()):
            shifted = fmt_matrix.shift_diagonal(2.0)
            self.assertEqual(shifted.to_dense(max_entries=4), ((2.0, 1.0), (1.0, 2.0)))
            self.assertEqual(fmt_matrix.shift_diagonal(0.0), fmt_matrix)  # no insertion
        cancel = from_triplets((1, 1), [(0, 0, 2.0)]).shift_diagonal(-2.0)
        self.assertEqual((cancel.nnz, cancel.data), (1, (0.0,)))
        with self.assertRaisesRegex(ValueError, "square"):
            from_triplets((2, 3), []).shift_diagonal(1.0)
        # exact check on a random matrix: A + 3 I against the dense oracle
        rng = random.Random(74)
        triplets = random_triplets(rng, (6, 6), 14)
        exact = exact_dense((6, 6), triplets)
        out = from_triplets((6, 6), triplets).shift_diagonal(3.0)
        for i in range(6):
            for j in range(6):
                self.assertEqual(
                    Fraction(out.entry(i, j)), exact[i][j] + (3 if i == j else 0)
                )

    def test_submatrix(self) -> None:
        """Row and column selection in the requested order."""
        for matrix in self.matrices:
            sub = matrix.submatrix([2, 0], [2, 0])
            self.assertEqual(sub.to_dense(max_entries=4), ((2.0, 5.0), (-1.0, 3.0)))
            self.assertEqual(type(sub), type(matrix))
            self.assertEqual(
                matrix.submatrix([1], [0, 1, 2]).to_dense(max_entries=3),
                ((0.0, 4.0, 0.0),),
            )
            self.assertEqual(matrix.submatrix([], [0, 1]).shape, (0, 2))
            self.assertEqual(matrix.submatrix([0, 1, 2], [0, 1, 2]), matrix)
            for rows, columns in (([0, 0], [0]), ([3], [0]), ([0], [-1])):
                with self.assertRaises(ValueError):
                    matrix.submatrix(rows, columns)

    def test_sparse_add_and_identity(self) -> None:
        """``alpha A + beta B`` against the exact dense sum."""
        rng = random.Random(75)
        for _ in range(30):
            ta = random_triplets(rng, (5, 6), 10)
            tb = random_triplets(rng, (5, 6), 10)
            a, b = from_triplets((5, 6), ta), from_triplets((5, 6), tb)
            out = sparse_add(a, b, alpha=2.0, beta=-3.0)
            ea, eb = exact_dense((5, 6), ta), exact_dense((5, 6), tb)
            for i in range(5):
                for j in range(6):
                    self.assertEqual(
                        Fraction(out.entry(i, j)), 2 * ea[i][j] - 3 * eb[i][j]
                    )
            csc = sparse_add(a.to_csc(), b.to_csc(), alpha=2.0, beta=-3.0)
            self.assertEqual(csc, out.to_csc())
        with self.assertRaises(TypeError):
            sparse_add(self.matrices[0], self.matrices[1])  # type: ignore[type-var]
        with self.assertRaises(ValueError):
            sparse_add(self.matrices[0], sparse_identity(2))
        self.assertEqual(sparse_identity(3).indptr, (0, 1, 2, 3))
        self.assertEqual(sparse_from_diagonal([2.0, 0.0]).nnz, 2)
        self.assertEqual(sparse_from_diagonal([2.0, 0.0], explicit_zeros="drop").nnz, 1)

    def test_kronecker_product(self) -> None:
        """``A (x) B`` entries ``A_ij B_pq`` at ``(i m_b + p, j n_b + q)``."""
        rng = random.Random(76)
        ta = random_triplets(rng, (2, 3), 4)
        tb = random_triplets(rng, (3, 2), 4)
        a, b = from_triplets((2, 3), ta), from_triplets((3, 2), tb)
        ea, eb = exact_dense((2, 3), ta), exact_dense((3, 2), tb)
        out = sparse_kron(a, b)
        self.assertEqual(out.shape, (6, 6))
        for i, j, p, q in itertools.product(range(2), range(3), range(3), range(2)):
            self.assertEqual(
                Fraction(out.entry(i * 3 + p, j * 2 + q)), ea[i][j] * eb[p][q]
            )
        self.assertEqual(sparse_kron(a.to_csc(), b), out)

    def test_symmetry_report(self) -> None:
        """Pattern and numerical symmetry are reported without a dense matrix."""
        for fmt in ("csr", "csc"):
            general = from_dense([[1, 2], [3, 4]], format=fmt)  # type: ignore[arg-type]
            report = sparse_symmetry_report(general)
            self.assertTrue(report.square)
            self.assertTrue(report.pattern_symmetric)
            self.assertFalse(report.symmetric)
            self.assertEqual((report.max_asymmetry, report.max_abs_entry), (1.0, 4.0))
            self.assertEqual(report.relative_asymmetry, 0.25)
            self.assertIn(report.worst_position, {(0, 1), (1, 0)})
            self.assertTrue(sparse_symmetry_report(general, tolerance=0.25).symmetric)
            self.assertFalse(sparse_symmetry_report(general, tolerance=0.2).symmetric)
            within = sparse_symmetry_report(general, tolerance=0.5)
            self.assertTrue(within.symmetric)  # within tolerance ...
            self.assertEqual(within.max_asymmetry, 1.0)
            self.assertIn(within.worst_position, {(0, 1), (1, 0)})  # ... still reported
            one_sided = from_triplets((2, 2), [(0, 1, 5.0), (0, 0, 1.0)], format=fmt)  # type: ignore[arg-type]
            report = one_sided.symmetry_report()
            self.assertFalse(report.pattern_symmetric)
            self.assertEqual(report.max_asymmetry, 5.0)
            self.assertFalse(report.symmetric)
            # an explicit zero breaks the pattern but not the values
            zero_side = from_triplets((2, 2), [(0, 1, 0.0), (0, 0, 1.0)], format=fmt)  # type: ignore[arg-type]
            report = zero_side.symmetry_report()
            self.assertFalse(report.pattern_symmetric)
            self.assertTrue(report.symmetric)
            self.assertIsNone(report.worst_position)
            self.assertTrue(
                sparse_poisson_1d(30, scale=0.1).symmetry_report().symmetric
            )
            self.assertTrue(sparse_poisson_2d(5, 4).symmetry_report().symmetric)
        rectangular = from_triplets((2, 3), [(0, 0, 1.0)]).symmetry_report()
        self.assertFalse(rectangular.square or rectangular.symmetric)
        self.assertIsNone(rectangular.max_asymmetry)
        zero = from_triplets((2, 2), []).symmetry_report()
        self.assertTrue(zero.symmetric)
        self.assertEqual(zero.relative_asymmetry, 0.0)
        for bad in (-1.0, math.nan):
            with self.assertRaises(ValueError):
                from_triplets((2, 2), []).symmetry_report(tolerance=bad)


class PoissonFixtureTests(unittest.TestCase):
    """Dirichlet Poisson matrices: nnz, spectrum, Kronecker sum, no dense."""

    @staticmethod
    def stencil(x: Sequence[float]) -> list[float]:
        """Apply ``tridiag(-1, 2, -1)`` as a matrix-free stencil (own oracle)."""
        n = len(x)
        return [
            2.0 * x[k] - (x[k - 1] if k > 0 else 0.0) - (x[k + 1] if k < n - 1 else 0.0)
            for k in range(n)
        ]

    def test_nnz_is_3n_minus_2(self) -> None:
        """The stencil matrix has ``3 n - 2`` stored entries."""
        for n in (1, 2, 3, 10, 1000, 100000):
            matrix = sparse_poisson_1d(n)
            self.assertEqual(matrix.shape, (n, n))
            self.assertEqual(matrix.nnz, 3 * n - 2)
            self.assertEqual(len(matrix.indptr), n + 1)
        with self.assertRaises(ValueError):
            sparse_poisson_1d(0)

    def test_matches_matrix_free_stencil(self) -> None:
        """CSR and the independent stencil agree (exactly on integer data)."""
        rng = random.Random(80)
        for n in (10, 1000):
            matrix = sparse_poisson_1d(n)
            integers = [float(rng.randint(-9, 9)) for _ in range(n)]
            self.assertEqual(list(matrix.matvec(integers)), self.stencil(integers))
            reals = [rng.uniform(-1, 1) for _ in range(n)]
            for got, want in zip(
                matrix.matvec(reals), self.stencil(reals), strict=True
            ):
                self.assertAlmostEqual(got, want, delta=4e-16 * 4)
        scaled = sparse_poisson_1d(5, scale=0.25)
        self.assertEqual(scaled.diagonal(), (0.5,) * 5)

    def test_closed_form_eigenpairs(self) -> None:
        """Eigenpairs ``2 - 2 cos(j pi / (n + 1))`` with sine vectors."""
        for n, modes in ((10, range(1, 11)), (1000, (1, 2, 17, 500, 999, 1000))):
            matrix = sparse_poisson_1d(n)
            for j in modes:
                theta = j * math.pi / (n + 1)
                lam = 2.0 - 2.0 * math.cos(theta)
                v = [mode_sine(j, k + 1, n) for k in range(n)]
                av = matrix.matvec(v)
                residual = max(abs(a - lam * c) for a, c in zip(av, v, strict=True))
                self.assertLess(residual, 1e-13)
                rayleigh = math.fsum(
                    a * c for a, c in zip(av, v, strict=True)
                ) / math.fsum(c * c for c in v)
                self.assertAlmostEqual(rayleigh, lam, delta=1e-12)

    def test_lanczos_ritz_values_equal_the_spectrum(self) -> None:
        """A full Lanczos run on ``n = 10`` returns all closed-form eigenvalues."""
        n = 10
        result = lanczos_eigenpairs(sparse_poisson_1d(n), n)
        want = sorted(
            (2.0 - 2.0 * math.cos(j * math.pi / (n + 1)) for j in range(1, n + 1)),
            reverse=True,
        )
        self.assertEqual(len(result.eigenvalues), n)
        for got, expected in zip(result.eigenvalues, want, strict=True):
            self.assertAlmostEqual(got, expected, delta=1e-8)

    def test_two_dimensional_kronecker_sum(self) -> None:
        """The 5-point Laplacian equals a grid stencil built by index arithmetic."""
        for nx, ny in ((4, 3), (1, 5), (5, 1), (2, 2)):
            matrix = sparse_poisson_2d(nx, ny)
            self.assertEqual(matrix.shape, (nx * ny, nx * ny))
            self.assertEqual(matrix.nnz, 5 * nx * ny - 2 * nx - 2 * ny)
            dense = [[0.0] * (nx * ny) for _ in range(nx * ny)]
            for iy, ix in itertools.product(range(ny), range(nx)):
                row = ix + nx * iy
                dense[row][row] = 4.0
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    jx, jy = ix + dx, iy + dy
                    if 0 <= jx < nx and 0 <= jy < ny:
                        dense[row][jx + nx * jy] = -1.0
            self.assertEqual(
                matrix.to_dense(max_entries=10**4), tuple(tuple(r) for r in dense)
            )
        self.assertEqual(sparse_poisson_2d(3), sparse_poisson_2d(3, 3))

    def test_two_dimensional_separable_modes(self) -> None:
        """Separable sine modes are eigenvectors with ``lambda_j + lambda_k``."""
        nx, ny = 32, 32
        matrix = sparse_poisson_2d(nx, ny)
        self.assertEqual(matrix.nnz, 5 * nx * ny - 2 * nx - 2 * ny)
        for j, k in ((1, 1), (2, 5), (32, 32), (7, 30)):
            lx = 2.0 - 2.0 * math.cos(j * math.pi / (nx + 1))
            ly = 2.0 - 2.0 * math.cos(k * math.pi / (ny + 1))
            v = [
                mode_sine(j, ix + 1, nx) * mode_sine(k, iy + 1, ny)
                for iy in range(ny)
                for ix in range(nx)
            ]
            av = matrix.matvec(v)
            self.assertLess(
                max(abs(a - (lx + ly) * c) for a, c in zip(av, v, strict=True)), 1e-13
            )

    def test_two_dimensional_sizes(self) -> None:
        """Construction and nnz at 128 x 128 and 256 x 256 grid points."""
        for k in (128, 256):
            matrix = sparse_poisson_2d(k)
            self.assertEqual(matrix.shape, (k * k, k * k))
            self.assertEqual(matrix.nnz, 5 * k * k - 4 * k)
        self.assertEqual(matrix.diagonal()[:3], (4.0, 4.0, 4.0))

    def test_no_dense_guard_at_ten_thousand(self) -> None:
        """At n = 1e4 nothing dense is built and storage is linear."""
        n = 10**4
        with forbid_dense():
            matrix = sparse_poisson_1d(n)
            result = conjugate_gradient(matrix, [1.0] * n, max_iterations=5)
            matrix.rmatvec([1.0] * n)
            matrix.transpose()
        self.assertEqual(matrix.nnz, 3 * n - 2)
        self.assertGreaterEqual(result.counts.forward, 5)
        # about 240 bytes per row here; a dense n x n float matrix needs 8 n^2
        self.assertLess(structural_bytes(matrix), 1000 * n)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_slow_no_dense_guard_at_a_hundred_thousand(self) -> None:
        """At n = 1e4 and 1e5 nothing dense is built; storage grows linearly."""
        sizes: dict[int, int] = {}
        for n in (10**4, 10**5):
            with forbid_dense():
                matrix = sparse_poisson_1d(n)
                result = conjugate_gradient(matrix, [1.0] * n, max_iterations=5)
                matrix.rmatvec([1.0] * n)
                matrix.transpose()
            self.assertEqual(matrix.nnz, 3 * n - 2)
            self.assertGreaterEqual(result.counts.forward, 5)
            sizes[n] = structural_bytes(matrix)
            # about 240 bytes per row here; a dense n x n float matrix needs 8 n^2
            self.assertLess(sizes[n], 1000 * n)
        self.assertLess(sizes[10**5], 15 * sizes[10**4])
        self.assertGreater(sizes[10**5], 5 * sizes[10**4])

    def test_traced_peak_memory_at_ten_thousand(self) -> None:
        """The traced peak of build, product and transpose is a few copies."""
        n = 10**4
        tracemalloc.start()
        try:
            matrix = sparse_poisson_1d(n)
            matrix.matvec([1.0] * n)
            matrix.transpose()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # the matrix, its transpose, and the lists the builders hold before they
        # become tuples: at most four copies of the stored arrays
        self.assertLess(peak, 4 * structural_bytes(matrix))
        self.assertLess(peak, 8 * n * n // 100)  # under 1 percent of one dense matrix

    @unittest.skipUnless(SLOW, "slow tier")
    def test_slow_tenfold_growth_of_peak_memory(self) -> None:
        """Ten times the size costs at most fifteen times the peak memory."""
        peaks = []
        for n in (10**4, 10**5):
            tracemalloc.start()
            try:
                with forbid_dense():
                    matrix = sparse_poisson_1d(n)
                    matrix.matvec([1.0] * n)
                    matrix.transpose()
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
            self.assertLess(peaks[-1], 4 * structural_bytes(matrix))
        self.assertLess(peaks[1], 15 * peaks[0])


class BarStiffnessTests(unittest.TestCase):
    """Bar assembly: elimination, permutation invariance, rigid modes."""

    @staticmethod
    def dense_oracle(
        n: int,
        elements: Sequence[tuple[int, int]],
        k: Sequence[float],
        free: Sequence[int],
    ) -> list[list[Fraction]]:
        """Assemble element matrices densely in ``Fraction`` (own oracle)."""
        full = [[Fraction(0)] * n for _ in range(n)]
        for (a, b), value in zip(elements, k, strict=True):
            kk = Fraction(value)
            full[a][a] += kk
            full[b][b] += kk
            full[a][b] -= kk
            full[b][a] -= kk
        return [[full[i][j] for j in free] for i in free]

    def test_first_node_eliminated(self) -> None:
        """A fixed first node gives the dense reduced matrix, positive definite."""
        k = [2.0, 0.5, 4.0, 1.25]
        elements = [(0, 1), (1, 2), (2, 3), (3, 4)]
        bar = assemble_bar_stiffness(5, elements, k, fixed=[0])
        self.assertEqual(bar.free_nodes, (1, 2, 3, 4))
        self.assertEqual(bar.fixed_nodes, (0,))
        self.assertFalse(bar.singular)
        self.assertEqual(bar.rigid_modes, ())
        oracle = self.dense_oracle(5, elements, k, bar.free_nodes)
        got = [[Fraction(v) for v in r] for r in bar.matrix.to_dense(max_entries=16)]
        self.assertEqual(got, oracle)
        cholesky(bar.matrix.to_dense(max_entries=16))  # positive definite
        # tip load 1 at the last node: u_i = sum of 1 / k_e up to i (series springs)
        result = conjugate_gradient(bar.matrix, [0.0, 0.0, 0.0, 1.0], tolerance=1e-14)
        series = [Fraction(0)]
        for value in k:
            series.append(series[-1] + 1 / Fraction(value))
        for u, want in zip(result.solution, series[1:], strict=True):
            self.assertAlmostEqual(u, float(want), delta=1e-10)

    def test_free_free_rigid_mode_is_reported_not_shifted(self) -> None:
        """Without a fixed node the singular matrix and its mode are returned."""
        k = [2.0, 0.5, 4.0]
        elements = [(0, 1), (1, 2), (2, 3)]
        bar = assemble_bar_stiffness(4, elements, k)
        self.assertTrue(bar.singular)
        self.assertEqual(bar.rigid_modes, ((1.0, 1.0, 1.0, 1.0),))
        self.assertEqual(
            bar.matrix.matvec(bar.rigid_modes[0]), (0.0,) * 4
        )  # exact: dyadic data
        self.assertEqual(
            [[Fraction(v) for v in r] for r in bar.matrix.to_dense(max_entries=16)],
            self.dense_oracle(4, elements, k, range(4)),
        )
        # the row sums vanish; no shift was added to the diagonal
        self.assertEqual(bar.matrix.diagonal(), (2.0, 2.5, 4.5, 4.0))
        with self.assertRaises(ValueError):
            cholesky(bar.matrix.to_dense(max_entries=16))

    def test_disconnected_groups_and_isolated_nodes(self) -> None:
        """One rigid mode per group without a fixed node, including a lone node."""
        elements = [(0, 1), (2, 3)]
        bar = assemble_bar_stiffness(5, elements, [1.0, 2.0])
        self.assertEqual(
            bar.rigid_modes,
            (
                (1.0, 1.0, 0.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 0.0, 1.0),
            ),
        )
        for mode in bar.rigid_modes:
            self.assertEqual(bar.matrix.matvec(mode), (0.0,) * 5)
        anchored = assemble_bar_stiffness(5, elements, [1.0, 2.0], fixed=[2])
        self.assertEqual(anchored.free_nodes, (0, 1, 3, 4))
        self.assertEqual(
            anchored.rigid_modes, ((1.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        )
        everything = assemble_bar_stiffness(2, [(0, 1)], [1.0], fixed=[0, 1])
        self.assertEqual(everything.matrix.shape, (0, 0))
        self.assertFalse(everything.singular)

    def test_element_order_and_node_numbering_do_not_matter(self) -> None:
        """Permuting the elements or renumbering the nodes permutes the matrix."""
        rng = random.Random(90)
        n = 12
        elements = [(i, i + 1) for i in range(n - 1)] + [(0, 5), (3, 9), (2, 7)]
        k = [
            float(rng.choice((0.5, 1.0, 1.5, 2.0, 4.0, 0.25))) for _ in elements
        ]  # dyadic: exact sums
        base = assemble_bar_stiffness(n, elements, k, fixed=[0])
        for _ in range(8):
            order = list(range(len(elements)))
            rng.shuffle(order)
            shuffled = assemble_bar_stiffness(
                n, [elements[i] for i in order], [k[i] for i in order], fixed=[0]
            )
            self.assertEqual(shuffled.matrix, base.matrix)
            flipped = assemble_bar_stiffness(
                n, [(b, a) for a, b in elements], k, fixed=[0]
            )
            self.assertEqual(flipped.matrix, base.matrix)
        perm = list(range(n))
        rng.shuffle(perm)
        renumbered = assemble_bar_stiffness(
            n, [(perm[a], perm[b]) for a, b in elements], k, fixed=[perm[0]]
        )
        for i, node_i in enumerate(base.free_nodes):
            for j, node_j in enumerate(base.free_nodes):
                new_i = renumbered.free_nodes.index(perm[node_i])
                new_j = renumbered.free_nodes.index(perm[node_j])
                self.assertEqual(
                    renumbered.matrix.entry(new_i, new_j), base.matrix.entry(i, j)
                )

    def test_refusals(self) -> None:
        """Bad nodes, stiffness values and lengths are refused."""
        cases = [
            dict(num_nodes=2, elements=[(0, 2)], stiffness=[1.0]),
            dict(num_nodes=2, elements=[(0, 0)], stiffness=[1.0]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[0.0]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[-1.0]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[math.inf]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[1.0, 2.0]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[1.0], fixed=[2]),
            dict(num_nodes=2, elements=[(0, 1)], stiffness=[1.0], fixed=[0, 0]),
            dict(num_nodes=0, elements=[], stiffness=[]),
        ]
        for case in cases:
            with self.subTest(case), self.assertRaises(ValueError):
                assemble_bar_stiffness(**case)  # type: ignore[arg-type]


class MutantSensitivityTests(unittest.TestCase):
    """Fixtures that must fail when a plausible mistake is made."""

    def test_asymmetric_matrix_is_not_called_symmetric(self) -> None:
        """A value perturbation of one off-diagonal entry breaks the report."""
        base = sparse_poisson_1d(6)
        entries = list(base.to_triplets())
        entries[1] = (entries[1][0], entries[1][1], entries[1][2] - 1e-3)
        perturbed = from_triplets((6, 6), entries)
        self.assertTrue(base.symmetry_report().symmetric)
        report = perturbed.symmetry_report()
        self.assertFalse(report.symmetric)
        self.assertAlmostEqual(report.max_asymmetry or 0.0, 1e-3, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
