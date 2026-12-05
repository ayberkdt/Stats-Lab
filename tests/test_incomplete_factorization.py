"""Tests for the ILU(0), IC(0) and SSOR preconditioners and the Krylov follow-ups.

Expected values come from routes that do not import the module under test:
exact ``fractions.Fraction`` factorizations and solves written in this file
(an LU without pivoting, a rational ILU(0), a square-root-free incomplete
``L D L'``, a dense ``M`` built from the SSOR definition), an integer
bidiagonal factor whose Cholesky product is exactly representable, and
residuals recomputed in rational arithmetic from the returned iterates. The
fixtures MI-11 (near-dependent Arnoldi vectors) is the identifier of the
mathematical-infrastructure fixture list. [EQ-LINALG-ILU-001],
[EQ-LINALG-ILU-002], [EQ-LINALG-ILU-003].
"""

from __future__ import annotations

import math
import os
import unittest
import warnings
from fractions import Fraction
from unittest import mock

from linalg_helpers import (
    RemainderTable,
    WindowSlope,
    adjoint_probe,
    no_dense_guard,
    taylor_scan,
)

from uncertis.numerics.linalg import (
    CSRMatrix,
    DenseOperator,
    IdentityOperator,
    adjoint_test,
    cgls,
    conjugate_gradient,
    from_triplets,
    gmres,
    ic0,
    ilu0,
    jacobi_preconditioner,
    lsmr,
    lsqr,
    minres,
    preconditioned_cg,
    preconditioned_gmres,
    preconditioned_minres,
    preconditioner_study,
    sparse_convection_diffusion_2d,
    sparse_poisson_1d,
    sparse_poisson_2d,
    ssor,
)
from uncertis.numerics.linalg.incomplete_factorization import (
    IncompleteFactorizationError,
    declared_property,
)
from uncertis.numerics.linalg.operators import CountingOperator

SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


# ---------------------------------------------------------------------------
# Independent exact tools (no uncertis code)
# ---------------------------------------------------------------------------


def csr(rows):
    """Build a CSR matrix whose stored positions are the nonzero entries."""
    n = len(rows)
    triplets = [
        (i, j, float(v)) for i, row in enumerate(rows) for j, v in enumerate(row) if v
    ]
    return from_triplets((n, n), triplets).to_csr()


def exact_dense(matrix):
    """Return the entries of a sparse matrix as a dense ``Fraction`` list."""
    n = matrix.shape[0]
    out = [[Fraction(0)] * n for _ in range(n)]
    for i, j, v in matrix.to_triplets():
        out[i][j] = Fraction(v)
    return out


def pattern_of(matrix):
    """Return the set of stored positions of a sparse matrix."""
    return {(i, j) for i, j, _ in matrix.to_triplets()}


def fmatmul(a, b):
    """Return the exact product of two dense ``Fraction`` matrices."""
    n, m, p = len(a), len(b), len(b[0])
    return [
        [sum((a[i][k] * b[k][j] for k in range(m)), Fraction(0)) for j in range(p)]
        for i in range(n)
    ]


def ftranspose(a):
    """Return the transpose of a dense list matrix."""
    return [list(col) for col in zip(*a, strict=True)]


def exact_solve(matrix, rhs):
    """Solve ``M x = r`` in exact arithmetic (Gauss-Jordan with pivoting)."""
    n = len(rhs)
    rows = [list(matrix[i]) + [Fraction(rhs[i])] for i in range(n)]
    for col in range(n):
        pivot = next(r for r in range(col, n) if rows[r][col] != 0)
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col] / rows[col][col]
                rows[r] = [
                    a - factor * c for a, c in zip(rows[r], rows[col], strict=True)
                ]
    return [rows[i][n] / rows[i][i] for i in range(n)]


def exact_lu(a):
    """Return exact ``(L, U)`` of ``A = L U`` without pivoting."""
    n = len(a)
    w = [row[:] for row in a]
    for k in range(n):
        for i in range(k + 1, n):
            if w[i][k] != 0:
                w[i][k] /= w[k][k]
                for j in range(k + 1, n):
                    w[i][j] -= w[i][k] * w[k][j]
    lower = [
        [(w[i][j] if j < i else Fraction(int(i == j))) for j in range(n)]
        for i in range(n)
    ]
    upper = [[(w[i][j] if j >= i else Fraction(0)) for j in range(n)] for i in range(n)]
    return lower, upper


def exact_ilu0(a, pattern):
    """Rational ILU(0) by the IKJ sweep; returns exact ``(L, U)``."""
    n = len(a)
    w = [row[:] for row in a]
    for i in range(1, n):
        for k in range(i):
            if (i, k) in pattern:
                w[i][k] /= w[k][k]
                for j in range(k + 1, n):
                    if (i, j) in pattern and (k, j) in pattern:
                        w[i][j] -= w[i][k] * w[k][j]
    lower = [
        [(w[i][j] if j < i else Fraction(int(i == j))) for j in range(n)]
        for i in range(n)
    ]
    upper = [[(w[i][j] if j >= i else Fraction(0)) for j in range(n)] for i in range(n)]
    return lower, upper


def exact_ic0_ldl(a, pattern, alpha=Fraction(0)):
    """Rational square-root-free IC(0): unit ``L`` and ``D`` of ``A + a diag(A)``."""
    n = len(a)
    lower = [[Fraction(0)] * n for _ in range(n)]
    d = [Fraction(0)] * n
    for i in range(n):
        for j in range(i):
            if (i, j) in pattern:
                s = a[i][j] - sum(
                    (lower[i][k] * lower[j][k] * d[k] for k in range(j)), Fraction(0)
                )
                lower[i][j] = s / d[j]
        d[i] = a[i][i] * (1 + alpha) - sum(
            (lower[i][k] ** 2 * d[k] for k in range(i)), Fraction(0)
        )
        lower[i][i] = Fraction(1)
    return lower, d


def factor_entries(factor):
    """Return a sparse factor as a dense ``Fraction`` list matrix."""
    return exact_dense(factor)


def max_gap(left, right):
    """Largest entrywise difference of two dense ``Fraction`` matrices (float)."""
    return float(
        max(
            abs(a - b)
            for lrow, rrow in zip(left, right, strict=True)
            for a, b in zip(lrow, rrow, strict=True)
        )
    )


def exact_residual_norm(matrix, x, rhs):
    """Return ``||b - A x||`` from the exact values of the floats."""
    dense = exact_dense(matrix)
    total = Fraction(0)
    for row, b in zip(dense, rhs, strict=True):
        gap = Fraction(b) - sum(
            (a * Fraction(v) for a, v in zip(row, x, strict=True)), Fraction(0)
        )
        total += gap * gap
    return math.sqrt(float(total))


def tridiagonal(n, sub, diag, sup):
    """Return a dense tridiagonal list matrix."""
    return [
        [
            diag if i == j else sub if j == i - 1 else sup if j == i + 1 else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]


KERSHAW = [
    [3.0, -2.0, 0.0, 2.0],
    [-2.0, 3.0, -2.0, 0.0],
    [0.0, -2.0, 3.0, -2.0],
    [2.0, 0.0, -2.0, 3.0],
]
"""A symmetric positive-definite matrix whose IC(0) pivot at row 3 is -5.

Its exact LDL' pivots are 3, 5/3, 3/5, 1/3 (positive definite); the incomplete
pivots are 3, 5/3, 3/5 and -5 (the dropped fill removes the (3, 1) entry).
"""


# ---------------------------------------------------------------------------
# ILU(0)
# ---------------------------------------------------------------------------


class Ilu0Tests(unittest.TestCase):
    """The defining property and the tridiagonal identity of ILU(0)."""

    def test_tridiagonal_equals_the_exact_lu(self) -> None:
        """No fill exists: ILU(0) of a tridiagonal matrix is its exact LU."""
        for name, rows in (
            ("poisson", tridiagonal(7, -1.0, 2.0, -1.0)),
            ("nonsymmetric", tridiagonal(6, -2.0, 5.0, -1.0)),
        ):
            with self.subTest(name):
                matrix = csr(rows)
                exact_l, exact_u = exact_lu(exact_dense(matrix))
                pre = ilu0(matrix)
                self.assertLess(
                    max_gap(factor_entries(pre.lower_factor), exact_l), 1e-14
                )
                self.assertLess(
                    max_gap(factor_entries(pre.upper_factor), exact_u), 1e-14
                )
                product = fmatmul(
                    factor_entries(pre.lower_factor), factor_entries(pre.upper_factor)
                )
                self.assertLess(max_gap(product, exact_dense(matrix)), 1e-14)

    def test_poisson_2d_reproduces_a_on_its_pattern(self) -> None:
        """``(L U)_ij = a_ij`` at every stored position; fill is dropped."""
        matrix = sparse_poisson_2d(4, 3)
        a = exact_dense(matrix)
        pattern = pattern_of(matrix)
        pre = ilu0(matrix)
        lower = factor_entries(pre.lower_factor)
        upper = factor_entries(pre.upper_factor)
        product = fmatmul(lower, upper)
        n = matrix.shape[0]
        on_pattern = max(abs(product[i][j] - a[i][j]) for (i, j) in pattern)
        self.assertLess(float(on_pattern), 1e-14)
        # The factors live on the pattern of A: no entry outside it.
        for i in range(n):
            for j in range(n):
                if (i, j) not in pattern:
                    self.assertEqual(lower[i][j] if j < i else upper[i][j], 0)
        # Outside the pattern the product is NOT A: the dropped fill is there.
        fill = [
            abs(product[i][j])
            for i in range(n)
            for j in range(n)
            if (i, j) not in pattern
        ]
        self.assertGreater(float(max(fill)), 0.1)

    def test_agrees_with_an_independent_rational_ilu0(self) -> None:
        """The factors equal those of a rational IKJ sweep, entry by entry."""
        for matrix in (
            sparse_poisson_2d(4, 3),
            sparse_convection_diffusion_2d(4, 3, convection=1.5),
        ):
            a = exact_dense(matrix)
            exact_l, exact_u = exact_ilu0(a, pattern_of(matrix))
            pre = ilu0(matrix)
            self.assertLess(max_gap(factor_entries(pre.lower_factor), exact_l), 1e-13)
            self.assertLess(max_gap(factor_entries(pre.upper_factor), exact_u), 1e-13)

    def test_action_and_transposed_action_solve_exactly(self) -> None:
        """``matvec`` solves ``M z = r`` and ``rmatvec`` solves ``M' z = r``."""
        matrix = sparse_convection_diffusion_2d(4, 3, convection=1.5)
        exact_l, exact_u = exact_ilu0(exact_dense(matrix), pattern_of(matrix))
        m = fmatmul(exact_l, exact_u)
        rhs = [1.0 + 0.5 * i for i in range(12)]
        pre = ilu0(matrix)
        for got, want in zip(pre.matvec(rhs), exact_solve(m, rhs), strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-12)
        for got, want in zip(
            pre.rmatvec(rhs), exact_solve(ftranspose(m), rhs), strict=True
        ):
            self.assertAlmostEqual(got, float(want), delta=1e-12)

    def test_declared_general_and_counted(self) -> None:
        """The property, the setup cost and the application counters."""
        matrix = sparse_poisson_2d(3)
        pre = ilu0(matrix)
        self.assertEqual(pre.declared_property, "general")
        self.assertEqual(declared_property(pre), "general")
        self.assertEqual(pre.setup_cost.stored_entries, matrix.nnz)
        self.assertEqual(pre.setup_cost.attempts, 1)
        self.assertEqual((pre.applications, pre.transpose_applications), (0, 0))
        pre.matvec([1.0] * 9)
        pre.matvec([1.0] * 9)
        pre.rmatvec([1.0] * 9)
        self.assertEqual((pre.applications, pre.transpose_applications), (2, 1))

    def test_csc_input_is_converted(self) -> None:
        """A CSC matrix gives the same factors as its CSR form."""
        matrix = sparse_convection_diffusion_2d(3, convection=1.0)
        a = ilu0(matrix)
        b = ilu0(matrix.to_csc())
        self.assertEqual(a.lower_factor, b.lower_factor)
        self.assertEqual(a.upper_factor, b.upper_factor)

    def test_stored_zero_at_a_fill_position_is_kept_in_the_pattern(self) -> None:
        """A stored zero off the diagonal is part of the pattern and gets filled."""
        base = [
            [4.0, 1.0, 0.0, 1.0],
            [1.0, 4.0, 1.0, 0.0],
            [0.0, 1.0, 4.0, 1.0],
            [1.0, 0.0, 1.0, 4.0],
        ]
        triplets = [
            (i, j, v) for i, row in enumerate(base) for j, v in enumerate(row) if v
        ]
        with_zero = from_triplets((4, 4), [*triplets, (3, 1, 0.0)]).to_csr()
        without = from_triplets((4, 4), triplets).to_csr()
        self.assertIn((3, 1), pattern_of(with_zero))
        self.assertNotIn((3, 1), pattern_of(without))
        results = []
        for matrix in (with_zero, without):
            a = exact_dense(matrix)
            lower, upper = exact_ilu0(a, pattern_of(matrix))
            pre = ilu0(matrix)
            self.assertLess(max_gap(exact_dense(pre.lower_factor), lower), 1e-14)
            self.assertLess(max_gap(exact_dense(pre.upper_factor), upper), 1e-14)
            results.append(lower)
        # The stored zero is filled (-1/16 * ... nonzero); without it, dropped.
        self.assertNotEqual(results[0][3][1], 0)
        self.assertEqual(results[1][3][1], 0)

    def test_setup_probes_are_quadratic_with_a_dense_row_and_column(self) -> None:
        """Counted multiply-adds stay linear; the scanned entries do not."""
        costs = {}
        for n in (20, 40):
            rows = [[0.0] * n for _ in range(n)]
            for i in range(n):
                rows[i][i] = float(n)
                rows[i][0] = rows[0][i] = 1.0
            rows[0][0] = float(n)
            costs[n] = ilu0(csr(rows)).setup_cost
        for n, cost in costs.items():
            self.assertLessEqual(cost.multiply_adds, 4 * n)
            self.assertGreaterEqual(cost.index_probes, (n - 1) ** 2)
        self.assertLessEqual(costs[40].multiply_adds, 2.5 * costs[20].multiply_adds)
        self.assertGreaterEqual(costs[40].index_probes, 3.5 * costs[20].index_probes)

    def test_refusals(self) -> None:
        """Structural problems and bad pivots are refused, never repaired."""
        with self.assertRaisesRegex(ValueError, "row 1 has no stored diagonal"):
            ilu0(from_triplets((2, 2), [(0, 0, 1.0), (1, 0, 1.0)]).to_csr())
        with self.assertRaisesRegex(ValueError, "pivot of row 1"):
            ilu0(csr([[1.0, 1.0], [1.0, 1.0]]))
        with self.assertRaisesRegex(ValueError, "pivot of row 0"):
            ilu0(from_triplets((2, 2), [(0, 0, 0.0), (1, 1, 1.0)]).to_csr())
        # A stored zero diagonal is accepted when elimination makes it nonzero.
        healed = from_triplets(
            (2, 2), [(0, 0, 2.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.0)]
        ).to_csr()
        self.assertEqual(exact_dense(ilu0(healed).upper_factor)[1][1], Fraction(-1, 2))
        with self.assertRaisesRegex(ValueError, "square"):
            ilu0(from_triplets((2, 3), [(0, 0, 1.0)]).to_csr())
        with self.assertRaises(TypeError):
            ilu0([[1.0]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ilu0(sparse_poisson_1d(3), pivot_tolerance=0.0)


# ---------------------------------------------------------------------------
# IC(0)
# ---------------------------------------------------------------------------


def integer_cholesky_fixture():
    """Return ``(A, L)`` with an integer bidiagonal ``L`` and ``A = L L'``.

    ``A_ii = d_i^2 + s_i^2`` and ``A_(i,i-1) = s_i d_(i-1)``: every quantity
    of the IC(0) recurrence is an integer and the square roots are perfect
    squares, so IEEE arithmetic reproduces ``L`` exactly.
    """
    d = [2, 3, 1, 4, 2, 5]
    s = [0, 1, 2, 3, 1, 2]
    n = len(d)
    rows = [[0.0] * n for _ in range(n)]
    factor = [[0.0] * n for _ in range(n)]
    for i in range(n):
        rows[i][i] = float(d[i] ** 2 + s[i] ** 2)
        factor[i][i] = float(d[i])
        if i > 0:
            rows[i][i - 1] = rows[i - 1][i] = float(s[i] * d[i - 1])
            factor[i][i - 1] = float(s[i])
    return csr(rows), factor


class Ic0Tests(unittest.TestCase):
    """Incomplete Cholesky: exact factor of a tridiagonal matrix, shifts."""

    def test_tridiagonal_integer_factor_is_exact(self) -> None:
        """The factor of ``L L'`` with an integer bidiagonal ``L`` is ``L``."""
        matrix, factor = integer_cholesky_fixture()
        pre = ic0(matrix)
        self.assertEqual(pre.shift, 0.0)
        self.assertFalse(pre.shifted)
        got = exact_dense(pre.factor)
        for i, row in enumerate(factor):
            for j, v in enumerate(row):
                self.assertEqual(got[i][j], Fraction(v), msg=(i, j))
        # And the product reproduces A exactly (all values are integers).
        self.assertEqual(fmatmul(got, ftranspose(got)), exact_dense(matrix))

    def test_tridiagonal_generic_matches_exact_cholesky(self) -> None:
        """Against the exact rational ``L D L'`` of the same tridiagonal matrix."""
        matrix = csr(tridiagonal(8, -1.0, 2.5, -1.0))
        a = exact_dense(matrix)
        unit, d = exact_ic0_ldl(a, pattern_of(matrix))
        pre = ic0(matrix)
        got = exact_dense(pre.factor)
        n = 8
        for i in range(n):
            for j in range(i + 1):
                want = float(unit[i][j]) * math.sqrt(float(d[j]))
                self.assertAlmostEqual(float(got[i][j]), want, delta=1e-14)
        # No fill exists, so L L' = A.
        self.assertLess(max_gap(fmatmul(got, ftranspose(got)), a), 1e-14)

    def test_poisson_2d_matches_the_incomplete_ldl_and_the_pattern(self) -> None:
        """``(L L')_ij = a_ij`` on the lower pattern; same factor as the rational."""
        matrix = sparse_poisson_2d(4, 3)
        a = exact_dense(matrix)
        pattern = pattern_of(matrix)
        unit, d = exact_ic0_ldl(a, pattern)
        pre = ic0(matrix)
        got = exact_dense(pre.factor)
        n = matrix.shape[0]
        for i in range(n):
            for j in range(i + 1):
                want = float(unit[i][j]) * math.sqrt(float(d[j]))
                self.assertAlmostEqual(float(got[i][j]), want, delta=1e-13)
        product = fmatmul(got, ftranspose(got))
        for i, j in pattern:
            if j <= i:
                self.assertAlmostEqual(
                    float(product[i][j]), float(a[i][j]), delta=1e-13
                )
        # ILU(0) of a symmetric matrix on the natural pattern is L D L' with
        # the same pivots, so the two preconditioners act alike here.
        rhs = [1.0 + i for i in range(n)]
        for u, v in zip(pre.matvec(rhs), ilu0(matrix).matvec(rhs), strict=True):
            self.assertAlmostEqual(u, v, delta=1e-12)

    def test_action_solves_l_lt_exactly(self) -> None:
        """``matvec`` and ``rmatvec`` both solve ``L L' z = r`` (symmetric)."""
        matrix = sparse_poisson_2d(3, 3)
        pre = ic0(matrix)
        got = exact_dense(pre.factor)
        m = fmatmul(got, ftranspose(got))
        rhs = [float(i) - 3.0 for i in range(9)]
        want = exact_solve(m, rhs)
        for a, b, w in zip(pre.matvec(rhs), pre.rmatvec(rhs), want, strict=True):
            self.assertAlmostEqual(a, float(w), delta=1e-11)
            self.assertAlmostEqual(b, float(w), delta=1e-11)
        self.assertEqual(pre.declared_property, "spd")

    def test_kershaw_breakdown_is_reported_and_shifted(self) -> None:
        """An SPD matrix whose IC(0) pivot is -5: refused or shifted, and said."""
        matrix = csr(KERSHAW)
        a = exact_dense(matrix)
        pattern = pattern_of(matrix)
        # Independent facts: the exact Cholesky exists, the incomplete one does not.
        _, d_plain = exact_ic0_ldl(a, pattern)
        self.assertEqual(d_plain[3], -5)
        self.assertEqual(exact_lu(a)[1][3][3], Fraction(1, 3))
        with self.assertRaisesRegex(ValueError, "pivot of row 3"):
            ic0(matrix, shift="none")
        with self.assertWarnsRegex(RuntimeWarning, "needed a diagonal shift"):
            pre = ic0(matrix)
        self.assertTrue(pre.shifted)
        self.assertGreater(pre.shift, 0.0)
        attempts = pre.shift_attempts
        self.assertEqual(len(attempts), pre.setup_cost.attempts)
        self.assertEqual(attempts[0].shift, 0.0)
        self.assertEqual(attempts[0].failed_row, 3)
        self.assertAlmostEqual(attempts[0].pivot, -5.0, delta=1e-9)
        self.assertIsNone(attempts[-1].failed_row)
        # Every recorded attempt is confirmed by the rational factorization.
        for attempt in attempts:
            _, d = exact_ic0_ldl(a, pattern, Fraction(attempt.shift))
            if attempt.failed_row is None:
                self.assertTrue(all(v > 0 for v in d), attempt)
            else:
                self.assertTrue(any(v <= 0 for v in d), attempt)
        # The accepted factor is that of A + alpha diag(A).
        got = exact_dense(pre.factor)
        product = fmatmul(got, ftranspose(got))
        for i in range(4):
            self.assertAlmostEqual(
                float(product[i][i]), 3.0 * (1.0 + pre.shift), delta=1e-12
            )
        # A shifted factor is a valid SPD preconditioner for CG.
        result = preconditioned_cg(csr(KERSHAW), [1.0, 2.0, 3.0, 4.0], pre)
        self.assertEqual(result.status, "converged")

    def test_shift_on_a_non_constant_diagonal(self) -> None:
        """The shift is relative to ``diag(A)``: check every stored lower entry."""
        scale = [1, 2, 3, 4]
        scaled = [
            [KERSHAW[i][j] * scale[i] * scale[j] for j in range(4)] for i in range(4)
        ]
        matrix = csr(scaled)
        a = exact_dense(matrix)
        self.assertEqual([a[i][i] for i in range(4)], [3, 12, 27, 48])
        with self.assertWarns(RuntimeWarning):
            pre = ic0(matrix)
        # Diagonal congruence leaves the attempts of the relative shift unchanged.
        with self.assertWarns(RuntimeWarning):
            plain = ic0(csr(KERSHAW))
        self.assertEqual(pre.shift, plain.shift)
        self.assertEqual(pre.shift, 0.256)
        self.assertEqual(len(pre.shift_attempts), 10)
        got = exact_dense(pre.factor)
        product = fmatmul(got, ftranspose(got))
        alpha = Fraction(pre.shift)
        for i, j in sorted(pattern_of(matrix)):
            if j > i:
                continue
            want = a[i][j] * (1 + alpha) if i == j else a[i][j]
            self.assertAlmostEqual(float(product[i][j]), float(want), delta=1e-11)
        # Not the unshifted matrix, and not a constant shift.
        self.assertGreater(abs(float(product[3][3] - a[3][3])), 1.0)
        self.assertNotAlmostEqual(
            float(product[0][0] - a[0][0]), float(product[3][3] - a[3][3]), delta=1.0
        )

    def test_refusals(self) -> None:
        """Nonsymmetric, non-positive diagonal and bad options are refused."""
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            ic0(csr([[2.0, 1.0], [0.0, 2.0]]))
        with self.assertRaisesRegex(ValueError, "positive diagonal"):
            ic0(csr([[1.0, 0.0], [0.0, -1.0]]))
        with self.assertRaisesRegex(ValueError, "no stored diagonal"):
            ic0(from_triplets((2, 2), [(0, 0, 1.0)]).to_csr())
        with self.assertRaises(ValueError):
            ic0(sparse_poisson_1d(3), shift="silent")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ic0(sparse_poisson_1d(3), growth=1.0)
        with self.assertRaises(TypeError):
            ic0(sparse_poisson_1d(3), max_attempts=2.5)  # type: ignore[arg-type]
        # An indefinite symmetric matrix with a positive diagonal: no shift of
        # the attempted sizes cures it within two attempts.
        with self.assertRaisesRegex(ValueError, "failed for all 2 shifts"):
            ic0(csr([[1.0, 5.0], [5.0, 1.0]]), max_attempts=2)

    def test_pivot_floor_is_exercised(self) -> None:
        """A pivot floor above the smallest pivot ratio forces a shift."""
        matrix = sparse_poisson_1d(3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertFalse(ic0(matrix).shifted)
        # Pivots 2, 3/2, 4/3 against the diagonal 2: ratios 1, 0.75, 0.667.
        with self.assertWarns(RuntimeWarning):
            pre = ic0(matrix, pivot_floor=0.8)
        self.assertTrue(pre.shifted)
        self.assertEqual(pre.shift_attempts[0].failed_row, 1)
        with self.assertRaises(ValueError):
            ic0(matrix, pivot_floor=-1.0)

    def test_exhaustion_names_only_the_shifts_tried(self) -> None:
        """The message and the exception carry the real attempt list."""
        matrix = csr([[1.0, 5.0], [5.0, 1.0]])
        with self.assertRaises(IncompleteFactorizationError) as caught:
            ic0(matrix, max_attempts=3)
        error = caught.exception
        self.assertIsInstance(error, ValueError)
        shifts = [attempt.shift for attempt in error.attempts]
        self.assertEqual(len(shifts), 3)
        self.assertEqual(shifts[0], 0.0)
        self.assertTrue(all(a.failed_row is not None for a in error.attempts))
        message = str(error)
        self.assertIn("all 3 shifts", message)
        self.assertIn(repr(shifts[-1]), message)
        self.assertNotIn(repr(shifts[-1] * 2.0), message)
        self.assertNotIn("positive definite", message)
        with self.assertRaises(IncompleteFactorizationError) as plain:
            ic0(csr(KERSHAW), shift="none")
        self.assertEqual(len(plain.exception.attempts), 1)

    def test_indefinite_matrix_gets_a_heavy_reported_shift(self) -> None:
        """An indefinite matrix ends in a heavy shift that is warned about."""
        matrix = csr([[1.0, 5.0], [5.0, 1.0]])
        with self.assertWarnsRegex(RuntimeWarning, "needed a diagonal shift"):
            pre = ic0(matrix)
        self.assertGreater(pre.shift, 1.0)
        self.assertGreater(len(pre.shift_attempts), 3)

    def test_no_warning_without_a_shift(self) -> None:
        """An unshifted factorization is silent."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ic0(sparse_poisson_2d(4))


# ---------------------------------------------------------------------------
# SSOR
# ---------------------------------------------------------------------------


def exact_ssor_matrix(a, omega):
    """Return the dense ``M = (D + w L) D^-1 (D + w U) / (w (2 - w))``."""
    n = len(a)
    w = Fraction(omega)
    d = [[a[i][j] if i == j else Fraction(0) for j in range(n)] for i in range(n)]
    low = [[a[i][j] if j < i else Fraction(0) for j in range(n)] for i in range(n)]
    up = [[a[i][j] if j > i else Fraction(0) for j in range(n)] for i in range(n)]
    dinv = [
        [(1 / d[i][i] if i == j else Fraction(0)) for j in range(n)] for i in range(n)
    ]
    left = [[d[i][j] + w * low[i][j] for j in range(n)] for i in range(n)]
    right = [[d[i][j] + w * up[i][j] for j in range(n)] for i in range(n)]
    m = fmatmul(fmatmul(left, dinv), right)
    scale = w * (2 - w)
    return [[v / scale for v in row] for row in m]


class SsorTests(unittest.TestCase):
    """SSOR against the dense matrix built from its definition."""

    def test_tolerant_symmetry_mirrors_the_lower_part(self) -> None:
        """Within ``symmetry_tolerance`` an almost symmetric matrix is SPD-declared.

        The action is then that of the matrix whose upper part is the transpose
        of the lower part.
        """
        base = sparse_poisson_2d(3)
        triplets = [
            (i, j, v * (1.0 + 1e-4) if (j > i and (i + j) % 2 == 1) else v)
            for i, j, v in base.to_triplets()
        ]
        matrix = from_triplets(base.shape, triplets).to_csr()
        self.assertEqual(ssor(matrix, omega=1.2).declared_property, "general")
        pre = ssor(matrix, omega=1.2, symmetry_tolerance=1e-3)
        self.assertEqual(pre.declared_property, "spd")
        a = exact_dense(matrix)
        n = len(a)
        mirrored = [
            [a[max(i, j)][min(i, j)] if i != j else a[i][i] for j in range(n)]
            for i in range(n)
        ]
        self.assertNotEqual(mirrored, a)
        m = exact_ssor_matrix(mirrored, 1.2)
        rhs = [1.0 + 0.25 * i for i in range(n)]
        for got, want in zip(pre.matvec(rhs), exact_solve(m, rhs), strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-12)

    def test_action_matches_the_exact_inverse_of_m(self) -> None:
        """Symmetric and nonsymmetric matrices, several omega, both actions."""
        cases = (
            ("poisson", sparse_poisson_2d(3), (0.5, 1.0, 1.5)),
            (
                "conv-diff",
                sparse_convection_diffusion_2d(3, convection=1.0),
                (1.0, 1.25),
            ),
        )
        for name, matrix, omegas in cases:
            a = exact_dense(matrix)
            rhs = [1.0 + 0.25 * i for i in range(9)]
            for omega in omegas:
                with self.subTest(name=name, omega=omega):
                    pre = ssor(matrix, omega=omega)
                    m = exact_ssor_matrix(a, omega)
                    for got, want in zip(
                        pre.matvec(rhs), exact_solve(m, rhs), strict=True
                    ):
                        self.assertAlmostEqual(got, float(want), delta=1e-12)
                    for got, want in zip(
                        pre.rmatvec(rhs), exact_solve(ftranspose(m), rhs), strict=True
                    ):
                        self.assertAlmostEqual(got, float(want), delta=1e-12)

    def test_declared_property(self) -> None:
        """SPD for a symmetric matrix with a positive diagonal, else general."""
        self.assertEqual(ssor(sparse_poisson_2d(3)).declared_property, "spd")
        nonsym = sparse_convection_diffusion_2d(3, convection=1.0)
        self.assertEqual(ssor(nonsym).declared_property, "general")
        negative = csr([[-2.0, 1.0], [1.0, -2.0]])
        self.assertEqual(ssor(negative).declared_property, "general")
        # A symmetric INDEFINITE matrix with a positive diagonal still gives an
        # SPD preconditioner (checked in exact arithmetic below).
        indefinite = csr([[2.0, 3.0], [3.0, 1.0]])
        pre = ssor(indefinite, omega=1.0)
        self.assertEqual(pre.declared_property, "spd")
        m = exact_ssor_matrix(exact_dense(indefinite), 1)
        self.assertEqual(m, ftranspose(m))
        self.assertGreater(m[0][0], 0)
        self.assertGreater(m[0][0] * m[1][1] - m[0][1] * m[1][0], 0)

    def test_spd_action_is_symmetric(self) -> None:
        """``u'M^-1 w = w'M^-1 u`` for the SPD declarations."""
        matrix = sparse_poisson_2d(4)
        u = [math.sin(i + 1.0) for i in range(16)]
        w = [math.cos(2.0 * i) for i in range(16)]
        for pre in (ssor(matrix, omega=1.3), ic0(matrix)):
            left = math.fsum(a * b for a, b in zip(u, pre.matvec(w), strict=True))
            right = math.fsum(a * b for a, b in zip(w, pre.matvec(u), strict=True))
            self.assertAlmostEqual(left, right, delta=1e-13)

    def test_refusals(self) -> None:
        """``omega`` outside ``(0, 2)`` and a zero diagonal are refused."""
        matrix = sparse_poisson_1d(3)
        for omega in (0.0, 2.0, -0.5, 2.5, math.nan, math.inf):
            with self.subTest(omega=omega), self.assertRaises(ValueError):
                ssor(matrix, omega=omega)
        with self.assertRaises(TypeError):
            ssor(matrix, omega="1")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "nonzero stored diagonal"):
            ssor(csr([[0.0, 1.0], [1.0, 2.0]]))


# ---------------------------------------------------------------------------
# Operator contract: transpose solves and the dot test
# ---------------------------------------------------------------------------


class TransposeContractTests(unittest.TestCase):
    """The dot-product test of the library on every preconditioner."""

    def operators(self):
        """Return labelled preconditioners of a symmetric and a nonsymmetric matrix."""
        sym = sparse_poisson_2d(4)
        non = sparse_convection_diffusion_2d(4, convection=1.2)
        return [
            ("ilu0 sym", ilu0(sym)),
            ("ilu0 nonsym", ilu0(non)),
            ("ic0", ic0(sym)),
            ("ssor sym", ssor(sym, omega=1.4)),
            ("ssor nonsym", ssor(non, omega=1.4)),
        ]

    def test_dot_test_passes(self) -> None:
        """``y'(M^-1 x) = (M^-T y)'x`` to rounding."""
        for name, pre in self.operators():
            with self.subTest(name):
                probe = adjoint_probe(pre, trials=4, seed=3, tolerance=1e-13)
                self.assertTrue(probe.passed, probe.worst_relative_error)

    def test_a_wrong_transpose_is_detected(self) -> None:
        """A forward solve passed off as the transpose fails the dot test."""
        pre = ilu0(sparse_convection_diffusion_2d(4, convection=1.2))

        class WrongTranspose:
            shape = pre.shape

            def matvec(self, v):
                return pre.matvec(v)

            def rmatvec(self, v):
                return pre.matvec(v)

        x = [1.0 + i for i in range(16)]
        y = [math.cos(i) for i in range(16)]
        self.assertTrue(adjoint_test(pre, x, y, tolerance=1e-13).passed)
        self.assertFalse(adjoint_test(WrongTranspose(), x, y, tolerance=1e-13).passed)


# ---------------------------------------------------------------------------
# Plugging into the solvers
# ---------------------------------------------------------------------------


class SolverIntegrationTests(unittest.TestCase):
    """CG, MINRES and GMRES with the preconditioners; refusals by property."""

    def test_cg_and_minres_refuse_a_general_preconditioner(self) -> None:
        """ILU(0) is declared general: ``preconditioned_cg`` and MINRES refuse it."""
        matrix = sparse_poisson_2d(4)
        general = ilu0(matrix)
        rhs = [1.0] * 16
        with self.assertRaisesRegex(ValueError, "declared SPD"):
            preconditioned_cg(matrix, rhs, general)
        with self.assertRaisesRegex(ValueError, "declared SPD"):
            preconditioned_minres(matrix, rhs, general)
        self.assertEqual(preconditioned_gmres(matrix, rhs, general).status, "converged")
        # The solvers' own probe still rejects a visibly nonsymmetric one.
        nonsym = ilu0(sparse_convection_diffusion_2d(4, convection=1.5))
        with self.assertRaises(ValueError):
            minres(matrix, rhs, preconditioner=nonsym)
        # An operator of unknown property is refused for CG.
        with self.assertRaisesRegex(ValueError, "None"):
            preconditioned_cg(matrix, rhs, DenseOperator([[1.0] * 16] * 16))

    def test_spd_preconditioners_solve_to_the_exact_solution(self) -> None:
        """The solution is checked against an exact rational solve."""
        matrix = sparse_poisson_2d(3)
        a = exact_dense(matrix)
        rhs = [1.0, -2.0, 0.5, 3.0, 1.0, -1.0, 2.0, 0.25, -0.5]
        want = [float(v) for v in exact_solve(a, rhs)]
        pres = (
            ic0(matrix),
            ssor(matrix, omega=1.2),
            jacobi_preconditioner(matrix.diagonal()),
            IdentityOperator(9),
        )
        for pre in pres:
            for solver in (preconditioned_cg, preconditioned_minres):
                with self.subTest(pre=type(pre).__name__, solver=solver.__name__):
                    result = solver(matrix, rhs, pre, tolerance=1e-12)
                    self.assertEqual(result.status, "converged")
                    for got, ref in zip(result.solution, want, strict=True):
                        self.assertAlmostEqual(got, ref, delta=1e-9)

    def test_gmres_with_every_preconditioner_has_the_true_residual(self) -> None:
        """The exact residual of the returned iterate meets the criterion."""
        matrix = sparse_convection_diffusion_2d(5, convection=1.0)
        rhs = [1.0 + 0.1 * i for i in range(25)]
        bnorm = math.sqrt(math.fsum(v * v for v in rhs))
        for name, pre in (
            ("ilu0", ilu0(matrix)),
            ("ssor", ssor(matrix, omega=1.2)),
            ("jacobi", jacobi_preconditioner(matrix.diagonal())),
        ):
            with self.subTest(name):
                result = preconditioned_gmres(matrix, rhs, pre, tolerance=1e-10)
                self.assertEqual(result.status, "converged")
                true = exact_residual_norm(matrix, result.solution, rhs)
                self.assertLessEqual(true, 1e-10 * bnorm * 1.001)

    def test_application_counts_are_exact(self) -> None:
        """GMRES applies ``M^-1`` once per inner step and once per cycle."""
        matrix = sparse_convection_diffusion_2d(4, convection=1.0)
        pre = ilu0(matrix)
        result = preconditioned_gmres(matrix, [1.0] * 16, pre, tolerance=1e-10)
        self.assertEqual(pre.applications, result.preconditioner_applications)
        self.assertEqual(pre.transpose_applications, 0)

    def test_ic0_cuts_cg_iterations_on_poisson(self) -> None:
        """Measured on 16 x 16: IC(0) needs clearly fewer CG steps than none."""
        matrix = sparse_poisson_2d(16)
        rhs = [1.0] * 256
        plain = conjugate_gradient(matrix, rhs, tolerance=1e-8)
        ic = preconditioned_cg(matrix, rhs, ic0(matrix), tolerance=1e-8)
        self.assertEqual(plain.status, "converged")
        self.assertEqual(ic.status, "converged")
        self.assertLess(ic.iterations, 0.8 * plain.iterations)


class StudyTests(unittest.TestCase):
    """The measured study: counts and true residuals, no ranking."""

    def test_poisson_and_convection_diffusion_tables(self) -> None:
        """Every run converges or is refused; residuals are recomputed here."""
        for label, matrix, methods in (
            ("poisson", sparse_poisson_2d(12), ("cg", "minres", "gmres")),
            (
                "conv-diff",
                sparse_convection_diffusion_2d(12, convection=1.0),
                ("gmres",),
            ),
        ):
            n = matrix.shape[0]
            rhs = [1.0] * n
            pcs = [
                ("identity", IdentityOperator(n)),
                ("jacobi", jacobi_preconditioner(matrix.diagonal())),
                ("ssor", ssor(matrix, omega=1.5)),
                ("ilu0", ilu0(matrix)),
            ]
            if label == "poisson":
                pcs.append(("ic0", ic0(matrix)))
            rows = preconditioner_study(
                matrix, rhs, pcs, methods=methods, tolerance=1e-8
            )
            self.assertEqual(len(rows), len(methods) * len(pcs))
            for row in rows:
                with self.subTest(
                    label=label, method=row.method, pre=row.preconditioner
                ):
                    if row.outcome == "refused":
                        self.assertIn(row.method, ("cg", "minres"))
                        self.assertEqual(row.preconditioner, "ilu0")
                        self.assertEqual(row.declared, "general")
                        self.assertFalse(row.converged)
                        continue
                    self.assertTrue(row.converged, row.outcome)
                    self.assertLessEqual(row.relative_residual, 2e-8)
                    self.assertGreater(row.preconditioner_applications, 0)
                    self.assertGreaterEqual(row.operator_products, row.iterations)
            ilu_rows = [
                r for r in rows if r.preconditioner == "ilu0" and r.method == "gmres"
            ]
            identity_rows = [
                r
                for r in rows
                if r.preconditioner == "identity" and r.method == "gmres"
            ]
            self.assertLess(ilu_rows[0].iterations, identity_rows[0].iterations)

    def test_reference_error_and_unknown_method(self) -> None:
        """The forward error is reported against a given solution."""
        matrix = sparse_poisson_2d(5)
        x_true = [float(i % 3) - 1.0 for i in range(25)]
        rhs = list(matrix.matvec(x_true))
        rows = preconditioner_study(
            matrix,
            rhs,
            [("ic0", ic0(matrix))],
            methods=("cg",),
            tolerance=1e-12,
            reference=x_true,
        )
        self.assertLess(rows[0].relative_error, 1e-9)
        self.assertEqual(rows[0].shift, 0.0)
        with self.assertRaises(ValueError):
            preconditioner_study(matrix, rhs, [], methods=("bicg",))


class DeclaredPropertyTests(unittest.TestCase):
    """The SPD check reads a declared property, also through wrappers."""

    class Plain:
        """A user operator without a declaration (symmetric by construction)."""

        def __init__(self, matrix):
            """Wrap ``matrix``."""
            self.matrix = matrix
            self.shape = matrix.shape

        def matvec(self, x):
            """Apply the wrapped operator."""
            return self.matrix.matvec(x)

        def rmatvec(self, x):
            """Apply the transpose of the wrapped operator."""
            return self.matrix.rmatvec(x)

    class Declared(Plain):
        """The same operator with a declaration."""

        def __init__(self, matrix, declared):
            """Wrap ``matrix`` and declare ``declared``."""
            super().__init__(matrix)
            self.declared_property = declared

    def test_counting_wrapper_keeps_the_declaration(self) -> None:
        """A wrapped SPD preconditioner is still accepted, a general one refused."""
        matrix = sparse_poisson_2d(4)
        rhs = [1.0] * 16
        self.assertEqual(declared_property(CountingOperator(ic0(matrix))), "spd")
        self.assertEqual(declared_property(CountingOperator(ilu0(matrix))), "general")
        ok = preconditioned_cg(matrix, rhs, CountingOperator(ic0(matrix)))
        self.assertEqual(ok.status, "converged")
        with self.assertRaisesRegex(ValueError, "general"):
            preconditioned_cg(matrix, rhs, CountingOperator(ilu0(matrix)))
        with self.assertRaisesRegex(ValueError, "general"):
            preconditioned_minres(matrix, rhs, CountingOperator(ilu0(matrix)))

    def test_user_operator_declaration_and_override(self) -> None:
        """A user attribute is read; ``assume_spd`` covers an undeclared one."""
        matrix = sparse_poisson_2d(4)
        rhs = [1.0] * 16
        inner = ic0(matrix)
        declared = self.Declared(inner, "spd")
        self.assertEqual(declared_property(declared), "spd")
        self.assertEqual(preconditioned_cg(matrix, rhs, declared).status, "converged")
        general = self.Declared(inner, "general")
        with self.assertRaisesRegex(ValueError, "general"):
            preconditioned_cg(matrix, rhs, general)
        # Not even assume_spd overrides an explicit "general".
        with self.assertRaisesRegex(ValueError, "general"):
            preconditioned_cg(matrix, rhs, general, assume_spd=True)
        undeclared = self.Plain(inner)
        self.assertIsNone(declared_property(undeclared))
        with self.assertRaisesRegex(ValueError, "assume_spd"):
            preconditioned_cg(matrix, rhs, undeclared)
        with self.assertRaisesRegex(ValueError, "assume_spd"):
            preconditioned_minres(matrix, rhs, undeclared)
        for solver in (preconditioned_cg, preconditioned_minres):
            result = solver(matrix, rhs, undeclared, assume_spd=True)
            self.assertEqual(result.status, "converged")


class StudyShiftTests(unittest.TestCase):
    """The study rows report the IC(0) shift."""

    def test_shift_column(self) -> None:
        """A shifted IC(0) row carries its shift; every other row carries 0."""
        matrix = csr(KERSHAW)
        with self.assertWarns(RuntimeWarning):
            shifted = ic0(matrix)
        rows = preconditioner_study(
            matrix,
            [1.0, 2.0, 3.0, 4.0],
            [
                ("ic", shifted),
                ("ilu0", ilu0(matrix)),
                ("jac", jacobi_preconditioner(matrix.diagonal())),
            ],
            methods=("cg", "gmres"),
            tolerance=1e-10,
        )
        for row in rows:
            want = shifted.shift if row.preconditioner == "ic" else 0.0
            self.assertEqual(row.shift, want, row)
        self.assertEqual(shifted.shift, 0.256)


class NoDenseTests(unittest.TestCase):
    """The setup and the actions never build an n x n object."""

    def forbid_dense(self):
        """Return a context manager under which ``to_dense`` raises."""
        return mock.patch.object(
            CSRMatrix,
            "to_dense",
            side_effect=AssertionError("dense matrix requested"),
        )

    def test_setup_and_actions_at_ten_thousand_unknowns(self) -> None:
        """At n = 10^4: setup and one action of each preconditioner, no dense data."""
        matrix = sparse_poisson_2d(100)
        n = matrix.shape[0]
        rhs = [1.0] * n
        with no_dense_guard() as record, self.forbid_dense():
            for build in (ilu0, ic0, ssor):
                pre = build(matrix)
                self.assertLessEqual(pre.setup_cost.stored_entries, 6 * n)
                z = pre.matvec(rhs)
                self.assertEqual(len(z), n)
                # M z = r through the operator of A: the preconditioned
                # residual of an exact solve of M is zero; here only that the
                # action is finite and positive for the SPD ones.
                if pre.declared_property == "spd":
                    self.assertGreater(
                        math.fsum(a * b for a, b in zip(z, rhs, strict=True)), 0.0
                    )
        self.assertEqual(record.calls, [])

    @unittest.skipUnless(SLOW, "n = 10^4 solves; set UNCERTIS_SLOW=1")
    def test_solves_at_ten_thousand_unknowns(self) -> None:
        """CG with IC(0) and GMRES with ILU(0) reach the tolerance at n = 10^4."""
        matrix = sparse_poisson_2d(100)
        n = matrix.shape[0]
        rhs = [1.0] * n
        with no_dense_guard() as record, self.forbid_dense():
            cg = preconditioned_cg(matrix, rhs, ic0(matrix), tolerance=1e-8)
            gm = preconditioned_gmres(
                matrix, rhs, ilu0(matrix), tolerance=1e-8, restart=60
            )
        self.assertEqual(cg.status, "converged")
        self.assertEqual(gm.status, "converged")
        self.assertEqual(record.calls, [])
        self.assertLessEqual(exact_residual_norm_sparse(matrix, cg.solution, rhs), 1e-6)

    def test_mid_size_solve_without_dense(self) -> None:
        """At n = 1600: IC(0)-CG converges within a few seconds, no dense object."""
        matrix = sparse_poisson_2d(40)
        n = matrix.shape[0]
        rhs = [1.0 + 0.001 * i for i in range(n)]
        with no_dense_guard() as record, self.forbid_dense():
            result = preconditioned_cg(matrix, rhs, ic0(matrix), tolerance=1e-8)
        self.assertEqual(result.status, "converged")
        self.assertEqual(record.calls, [])
        self.assertLessEqual(
            exact_residual_norm_sparse(matrix, result.solution, rhs),
            1e-6 * math.sqrt(n) * 2,
        )


def exact_residual_norm_sparse(matrix, x, rhs):
    """Return ``||b - A x||`` from the exact values, entry by entry (sparse)."""
    total = Fraction(0)
    gaps = [Fraction(b) for b in rhs]
    for i, j, v in matrix.to_triplets():
        gaps[i] -= Fraction(v) * Fraction(x[j])
    for g in gaps:
        total += g * g
    return math.sqrt(float(total))


# ---------------------------------------------------------------------------
# MI-11: near-dependent Arnoldi vectors on more than one matrix
# ---------------------------------------------------------------------------


class NearDependentArnoldiTests(unittest.TestCase):
    """MI-11: GMRES with and without a second pass on near-dependent bases.

    The ILU(0)-preconditioned part uses a matrix on which ILU(0) is not exact
    (on the bidiagonal and dense matrices above it is the exact LU).
    """

    def matrices(self):
        """Return labelled matrices whose Krylov vectors are nearly parallel."""
        n = 24
        cluster = [
            [
                (1.0 + 1e-6 * i) if i == j else (1e-3 if j == i + 1 else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        near_jordan = [
            [1.0 if i == j else (1e-4 if j == i + 1 else 0.0) for j in range(n)]
            for i in range(n)
        ]
        low_rank = [
            [
                (1.0 if i == j else 0.0) + 1e-2 * math.cos(i) * math.cos(j)
                for j in range(n)
            ]
            for i in range(n)
        ]
        rank_one = [
            [(1.0 if i == j else 0.0) + 0.125 for j in range(8)] for i in range(8)
        ]
        diagonal = [
            [(1.0 + 1e-9 * i) if i == j else 0.0 for j in range(8)] for i in range(8)
        ]
        return [
            ("cluster", cluster),
            ("near_jordan", near_jordan),
            ("low_rank", low_rank),
            ("rank_one", rank_one),
            ("diagonal_cluster", diagonal),
        ]

    def test_true_residual_and_status_on_each_matrix(self) -> None:
        """Every run reports the true residual; success is confirmed exactly."""
        for name, rows in self.matrices():
            matrix = csr(rows)
            n = len(rows)
            rhs = [1.0 + math.sin(i) for i in range(n)]
            bnorm = math.sqrt(math.fsum(v * v for v in rhs))
            for reorthogonalize in (False, True):
                with self.subTest(name=name, second_pass=reorthogonalize):
                    result = gmres(
                        matrix,
                        rhs,
                        restart=n,
                        tolerance=1e-10,
                        reorthogonalize=reorthogonalize,
                    )
                    self.assertTrue(all(map(math.isfinite, result.solution)))
                    true = exact_residual_norm(matrix, result.solution, rhs)
                    self.assertAlmostEqual(
                        result.residual_norm, true, delta=1e-13 * bnorm
                    )
                    self.assertEqual(result.status, "converged", result.stop_reason)
                    self.assertLessEqual(true, 1e-10 * bnorm * 1.001)
                    # A near-dependent basis must not cost many steps here.
                    self.assertLessEqual(result.inner_steps, 6)

    def test_ilu0_on_a_matrix_where_it_is_not_exact(self) -> None:
        """ILU(0) of a 2D convection-diffusion matrix differs from the exact LU."""
        matrix = sparse_convection_diffusion_2d(5, convection=1.0)
        n = matrix.shape[0]
        a = exact_dense(matrix)
        pre = ilu0(matrix)
        lower, upper = exact_ilu0(a, pattern_of(matrix))
        product = fmatmul(lower, upper)
        # Not exact: L U differs from A at a fill position outside the pattern.
        self.assertGreater(max_gap(product, a), 1e-3)
        self.assertLess(max_gap(exact_dense(pre.upper_factor), upper), 1e-12)
        rhs = [1.0 + math.sin(i) for i in range(n)]
        bnorm = math.sqrt(math.fsum(v * v for v in rhs))
        plain = gmres(matrix, rhs, restart=n, tolerance=1e-10)
        for reorthogonalize in (False, True):
            with self.subTest(second_pass=reorthogonalize):
                result = gmres(
                    matrix,
                    rhs,
                    restart=n,
                    tolerance=1e-10,
                    reorthogonalize=reorthogonalize,
                    preconditioner=ilu0(matrix),
                )
                true = exact_residual_norm(matrix, result.solution, rhs)
                self.assertEqual(result.status, "converged", result.stop_reason)
                self.assertAlmostEqual(result.residual_norm, true, delta=1e-12 * bnorm)
                self.assertLessEqual(true, 1e-10 * bnorm * 1.001)
                self.assertLess(result.iterations, plain.iterations)


# ---------------------------------------------------------------------------
# Repairs: MINRES callback stop and the NaN slopes of the Taylor helper
# ---------------------------------------------------------------------------


class CallbackConvergedTests(unittest.TestCase):
    """A callback stop is not a convergence certificate, for every solver."""

    def test_callback_stop_is_not_converged_in_every_solver(self) -> None:
        """cg, minres, cgls, lsqr and lsmr: ``converged`` False, status kept."""
        matrix = sparse_poisson_1d(30)
        rhs = [1.0] * 30
        for solver in (conjugate_gradient, minres, cgls, lsqr, lsmr):
            with self.subTest(solver=solver.__name__):
                result = solver(matrix, rhs, callback=lambda k, x, r: k >= 2)
                self.assertEqual(result.stop_reason, "callback")
                self.assertEqual(result.status, "cancelled")
                self.assertTrue(result.stopped_by_callback)
                self.assertFalse(result.converged)
                true = exact_residual_norm(matrix, result.solution, rhs)
                self.assertGreater(true, 0.5 * math.sqrt(30.0))

    def test_preconditioned_minres_callback_stop(self) -> None:
        """The preconditioned path agrees."""
        matrix = sparse_poisson_1d(30)
        result = minres(
            matrix,
            [1.0] * 30,
            preconditioner=jacobi_preconditioner([2.0] * 30),
            callback=lambda k, x, r: k >= 2,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "cancelled")

    def test_criterion_stops_stay_converged(self) -> None:
        """A tolerance stop is still converged; ``max_iterations`` is not."""
        matrix = sparse_poisson_1d(30)
        rhs = [1.0] * 30
        for solver in (conjugate_gradient, minres, cgls, lsqr, lsmr):
            with self.subTest(solver=solver.__name__):
                done = solver(matrix, rhs, max_iterations=400)
                self.assertTrue(done.converged)
                self.assertEqual(done.status, "converged")
                capped = solver(matrix, rhs, max_iterations=2)
                self.assertFalse(capped.converged)
        cancelled = gmres(matrix, rhs, restart=3, callback=lambda k, x, r: True)
        self.assertEqual(cancelled.stop_reason, "callback")
        self.assertFalse(cancelled.converged)


class WindowSlopeTests(unittest.TestCase):
    """NaN slopes of the Taylor helper are reported, not dropped silently."""

    def table(self, slopes):
        """Return a table with the given slopes."""
        return RemainderTable(
            order=1,
            steps=tuple(2.0**-k for k in range(len(slopes) + 1)),
            remainders=tuple(1.0 for _ in range(len(slopes) + 1)),
            slopes=tuple(slopes),
            scale=1.0,
            exact=False,
        )

    def test_finite_window_is_unchanged_and_silent(self) -> None:
        """No warning, same mean as the finite-slope average."""
        table = self.table([1.9, 2.0, 2.1, 2.0])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            value = table.window_slope(0, 4)
            strict = table.window_slope(0, 4, strict=True)
        self.assertAlmostEqual(value, 2.0, delta=1e-15)
        self.assertEqual(value, strict)
        report = table.window_report(1, 3)
        self.assertEqual(report, WindowSlope(report.slope, (1, 2), ()))

    def test_nan_slopes_are_reported(self) -> None:
        """A window with nan slopes warns, lists them and can be refused."""
        table = self.table([math.nan, 2.0, math.nan, 4.0])
        report = table.window_report(0, 4)
        self.assertEqual(report.used, (1, 3))
        self.assertEqual(report.dropped, (0, 2))
        self.assertEqual(report.slope, 3.0)
        with self.assertWarnsRegex(RuntimeWarning, r"\(0, 2\)"):
            self.assertEqual(table.window_slope(0, 4), 3.0)
        with self.assertRaisesRegex(ValueError, "nan"):
            table.window_slope(0, 4, strict=True)
        with self.assertRaisesRegex(ValueError, "no finite slope"):
            table.window_slope(0, 1)

    def test_exact_cancellation_in_a_real_scan_is_not_a_slope(self) -> None:
        """A quadratic has an exactly zero second-order remainder: no slope."""
        scan = taylor_scan(
            lambda v: v[0] ** 2, [1.0], [1.0], [2.0], second_derivative=2.0
        )
        table = scan[2]
        self.assertTrue(table.exact)
        with self.assertRaisesRegex(ValueError, "no finite slope"):
            table.window_slope(0, 4)


if __name__ == "__main__":
    unittest.main()
