"""Tests for the nonsymmetric sparse LU of ``sparse_lu`` and its SciPy interop.

Every expected value comes from a route that does not use the module under
test: exact ``fractions.Fraction`` Gaussian elimination and an exact
Doolittle factorization of the permuted matrix (``tests/math_infra_oracles``
and helpers in this file), hand counts, a brute-force maximum matching, a
matrix-free stencil for the residuals of the large case, and the closed form
``2^(n-1)`` of the classical growth example. [EQ-LINALG-SPLU-001],
[EQ-LINALG-SPLU-002], [EQ-LINALG-SPLU-003].

The fixture is the worked example of the sparse-storage specification
(``MI-06``): ``A = [[3, 0, -1], [0, 4, 0], [5, 0, 2]]``, ``x = (1, 2, 3)``,
``A x = (0, 8, 11)`` and ``A' x = (18, 8, 5)``, here factored and solved.

The comparison with SciPy (``splu``) is a comparator only: it is skipped with
a reason when SciPy is absent, and the optional-import path itself is tested
with the import mocked to fail.
"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import subprocess
import sys
import threading
import unittest
from collections.abc import Sequence
from fractions import Fraction
from unittest import mock

from linalg_helpers import no_dense_guard
from math_infra_oracles import mat, mat_mul, solve, transpose, vec

from uncertis.numerics.linalg import (
    CSCMatrix,
    CSRMatrix,
    from_dense,
    from_triplets,
)
from uncertis.numerics.linalg import sparse as sparse_module
from uncertis.numerics.linalg import sparse_lu as lu_module
from uncertis.numerics.linalg.sparse_factorization import (
    SparseFactorizationError,
    minimum_degree_ordering,
    reverse_cuthill_mckee,
)
from uncertis.numerics.linalg.sparse_lu import (
    SparseLUFactorization,
    from_scipy_sparse,
    scipy_available,
    scipy_splu_solve,
    sparse_lu_factor,
    structural_rank,
    to_scipy_csr,
)

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"
ORDERINGS = ("natural", "rcm", "min_degree")

Dense = list[list[float]]


# ---------------------------------------------------------------------------
# Independent oracles
# ---------------------------------------------------------------------------


def exact_doolittle(
    a: Sequence[Sequence[Fraction]],
) -> tuple[list[list[Fraction]], list[list[Fraction]]]:
    """Return ``(L, U)`` with ``L U = A`` and ``L`` unit lower (no pivoting)."""
    n = len(a)
    lower = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    upper = [list(row) for row in a]
    for k in range(n):
        for i in range(k + 1, n):
            if upper[i][k] != 0:
                factor = upper[i][k] / upper[k][k]
                lower[i][k] = factor
                upper[i] = [
                    u - factor * w for u, w in zip(upper[i], upper[k], strict=True)
                ]
    return lower, upper


def permuted(
    dense: Sequence[Sequence[float]], rows: Sequence[int], cols: Sequence[int]
) -> list[list[Fraction]]:
    """Return ``P A Q`` as exact fractions."""
    return [[Fraction(dense[r][c]) for c in cols] for r in rows]


def dense_of(factor: CSCMatrix) -> list[list[Fraction]]:
    """Return a CSC matrix as a dense list of fractions (test sizes only)."""
    n = factor.shape[0]
    result = [[Fraction(0)] * n for _ in range(n)]
    indptr, indices, data = factor.indptr, factor.indices, factor.data
    for j in range(n):
        for p in range(indptr[j], indptr[j + 1]):
            result[indices[p]][j] = Fraction(data[p])
    return result


def exact_solution(
    dense: Sequence[Sequence[float]], b: Sequence[float]
) -> list[Fraction]:
    """Return the exact solution of ``A x = b`` for the float data."""
    return list(solve(mat(dense), vec(b)))


def max_error(x: Sequence[float], exact: Sequence[Fraction]) -> float:
    """Return the largest relative-to-scale error of ``x`` against ``exact``."""
    scale = max([1.0, *(abs(float(v)) for v in exact)])
    return (
        max(float(abs(Fraction(a) - e)) for a, e in zip(x, exact, strict=True)) / scale
    )


def random_dense(seed: int, n: int, extra: int) -> Dense:
    """Return a random sparse matrix with a hidden permutation diagonal.

    ``n`` entries sit on a random permutation, ``extra`` more are random.
    """
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    dense = [[0.0] * n for _ in range(n)]
    for i in range(n):
        dense[i][perm[i]] = rng.choice((-1, 1)) * rng.uniform(1.0, 3.0)
    for _ in range(extra):
        dense[rng.randrange(n)][rng.randrange(n)] = rng.uniform(-2.0, 2.0)
    return dense


def pattern_dense(dense: Sequence[Sequence[float]], kind: str) -> list[list[float]]:
    """Return the 0/1 pattern of ``A + A'`` or ``A'A`` (full diagonal), by loops."""
    n = len(dense)
    nz = [[dense[i][j] != 0 for j in range(n)] for i in range(n)]
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        out[i][i] = 1.0
        for j in range(n):
            if kind == "aplusat":
                hit = nz[i][j] or nz[j][i]
            else:
                hit = any(nz[r][i] and nz[r][j] for r in range(n))
            if hit:
                out[i][j] = 1.0
    return out


def brute_structural_rank(rows: int, cols: int, nz: Sequence[Sequence[bool]]) -> int:
    """Largest matching by exhaustive recursion over the columns."""

    def best(col: int, used: frozenset[int]) -> int:
        if col == cols:
            return 0
        result = best(col + 1, used)
        for r in range(rows):
            if nz[r][col] and r not in used:
                result = max(result, 1 + best(col + 1, used | {r}))
        return result

    return best(0, frozenset())


def reference_pivot_rows(
    dense: Sequence[Sequence[float]], q: Sequence[int], u: Fraction
) -> list[int]:
    """Pivot rows of exact threshold partial pivoting, columns taken in order ``q``.

    A right-looking elimination in exact fractions, independent of the module:
    at step ``j`` the candidates are the rows not yet pivotal, the diagonal row
    is ``q[j]``, and the rule is the documented one.
    """
    n = len(dense)
    work = [[Fraction(v) for v in row] for row in dense]
    pivotal: list[int] = []
    for j in range(n):
        col = q[j]
        rows = [i for i in range(n) if i not in pivotal]
        top = max(abs(work[i][col]) for i in rows)
        assert top > 0
        if col in rows and abs(work[col][col]) >= u * top:
            pick = col
        else:
            pick = min(i for i in rows if abs(work[i][col]) == top)
        for i in rows:
            if i != pick and work[i][col] != 0:
                factor = work[i][col] / work[pick][col]
                work[i] = [
                    a - factor * b for a, b in zip(work[i], work[pick], strict=True)
                ]
        pivotal.append(pick)
    return pivotal


def convection_diffusion(n: int, lower: float, diag: float, upper: float) -> CSRMatrix:
    """``tridiag(lower, diag, upper)`` as a CSR matrix."""
    triplets = []
    for i in range(n):
        triplets.append((i, i, diag))
        if i > 0:
            triplets.append((i, i - 1, lower))
        if i < n - 1:
            triplets.append((i, i + 1, upper))
    matrix = from_triplets((n, n), triplets)
    assert isinstance(matrix, CSRMatrix)
    return matrix


def stencil_apply(
    x: Sequence[float],
    lower: float,
    diag: float,
    upper: float,
    *,
    transpose_: bool = False,
) -> list[float]:
    """Matrix-free product with ``tridiag(lower, diag, upper)`` or its transpose."""
    lo, up = (upper, lower) if transpose_ else (lower, upper)
    n = len(x)
    out = []
    for i in range(n):
        s = diag * x[i]
        if i > 0:
            s += lo * x[i - 1]
        if i < n - 1:
            s += up * x[i + 1]
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# The specification example and small exact cases
# ---------------------------------------------------------------------------


class SpecificationExampleTests(unittest.TestCase):
    """Fixture MI-06 of document 02, factored and solved."""

    A = [[3.0, 0.0, -1.0], [0.0, 4.0, 0.0], [5.0, 0.0, 2.0]]

    def test_mi_06_products(self) -> None:
        """The stored example reproduces ``A x`` and ``A' x`` of the document."""
        a = from_dense(self.A)
        self.assertEqual(list(a.matvec([1.0, 2.0, 3.0])), [0.0, 8.0, 11.0])
        self.assertEqual(list(a.rmatvec([1.0, 2.0, 3.0])), [18.0, 8.0, 5.0])

    def test_solve_and_transpose_solve_recover_x_in_every_configuration(self) -> None:
        """``A x = (0, 8, 11)`` and ``A' x = (18, 8, 5)`` give ``(1, 2, 3)``."""
        a = from_dense(self.A)
        exact = exact_solution(self.A, [0.0, 8.0, 11.0])
        self.assertEqual(exact, [1, 2, 3])
        exact_t = exact_solution(transpose(mat(self.A)), [18.0, 8.0, 5.0])
        self.assertEqual(exact_t, [1, 2, 3])
        for ordering in (*ORDERINGS, (2, 0, 1)):
            for pattern in ("ata", "aplusat"):
                for u in (1.0, 0.1):
                    f = sparse_lu_factor(
                        a, ordering, ordering_pattern=pattern, pivot_threshold=u
                    )
                    tag = (ordering, pattern, u)
                    self.assertEqual(f.status, "converged", tag)
                    self.assertTrue(f.converged)
                    self.assertLess(
                        max_error(f.solve([0.0, 8.0, 11.0]), exact), 1e-14, tag
                    )
                    self.assertLess(
                        max_error(f.solve_transpose([18.0, 8.0, 5.0]), exact_t),
                        1e-14,
                        tag,
                    )

    def test_natural_partial_pivoting_hand_values(self) -> None:
        """Natural order: pivot rows (2, 1, 0), ``U`` diagonal ``(5, 4, -11/5)``."""
        f = sparse_lu_factor(from_dense(self.A), "natural")
        self.assertEqual(f.row_permutation, (2, 1, 0))
        self.assertEqual(f.column_permutation, (0, 1, 2))
        self.assertEqual(f.diagonal_pivots, 1)
        self.assertEqual(f.off_diagonal_pivots, 2)
        self.assertAlmostEqual(f.u_diagonal[0], 5.0, places=15)
        self.assertAlmostEqual(f.u_diagonal[1], 4.0, places=15)
        self.assertAlmostEqual(f.u_diagonal[2], -1.0 - 6.0 / 5.0, places=15)
        # one entry of L (3/5) and four of U: 5, 2, 4, -11/5
        self.assertEqual((f.nnz_l, f.nnz_u, f.nnz_a), (1, 4, 5))
        self.assertEqual(f.fill_in, 0)
        # 2 flops for the update by the one-entry column of L, 1 division
        self.assertEqual(f.flops, 3)
        self.assertEqual(f.solve_flops, 2 * 1 + 2 * (4 - 3) + 3)

    def test_factors_reproduce_the_permuted_matrix_exactly_in_fractions(self) -> None:
        """``P A Q = L U`` with the reported permutations (exact product)."""
        for ordering in ORDERINGS:
            f = sparse_lu_factor(from_dense(self.A), ordering)
            lower, upper = dense_of(f.lower()), dense_of(f.upper())
            product = mat_mul(mat(lower), mat(upper))
            target = permuted(self.A, f.row_permutation, f.column_permutation)
            err = max(
                abs(product[i][j] - target[i][j]) for i in range(3) for j in range(3)
            )
            self.assertLess(float(err), 1e-15, ordering)
            for i in range(3):
                self.assertEqual(lower[i][i], 1)
                for j in range(i + 1, 3):
                    self.assertEqual(lower[i][j], 0)
                    self.assertEqual(upper[j][i], 0)


class PivotingTests(unittest.TestCase):
    """Matrices that need row exchanges, and the pivot rule."""

    def test_zero_leading_diagonal(self) -> None:
        """``[[0, 1], [1, 0]]`` and a 3 x 3 with a zero diagonal solve exactly."""
        for dense, b in (
            ([[0.0, 1.0], [1.0, 0.0]], [2.0, 3.0]),
            ([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [4.0, 5.0, 0.0]], [1.0, 2.0, 3.0]),
        ):
            n = len(dense)
            for ordering in ORDERINGS:
                f = sparse_lu_factor(from_dense(dense), ordering)
                self.assertEqual(f.status, "converged")
                self.assertGreater(f.off_diagonal_pivots, 0)
                exact = exact_solution(dense, b)
                self.assertLess(max_error(f.solve(b), exact), 1e-14)
                exact_t = exact_solution(transpose(mat(dense)), b)
                self.assertLess(max_error(f.solve_transpose(b), exact_t), 1e-14)
                self.assertEqual(sorted(f.row_permutation), list(range(n)))

    def test_largest_candidate_is_chosen_and_ties_go_to_the_smallest_row(self) -> None:
        """Column ``(1, 3, -3)``: rows 1 and 2 tie and the smaller index wins."""
        dense = [[1.0, 1.0, 0.0], [3.0, 1.0, 0.0], [-3.0, 0.0, 1.0]]
        f = sparse_lu_factor(from_dense(dense), "natural")
        self.assertEqual(f.row_permutation[0], 1)

    def test_diagonal_is_preferred_when_within_the_threshold(self) -> None:
        """``[[1e-3, 1], [1, 1]]``: ``u = 1`` swaps, ``u = 1e-3`` keeps the diagonal."""
        dense = [[1e-3, 1.0], [1.0, 1.0]]
        exact = exact_solution(dense, [1.0, 2.0])
        swap = sparse_lu_factor(from_dense(dense), "natural", pivot_threshold=1.0)
        keep = sparse_lu_factor(from_dense(dense), "natural", pivot_threshold=1e-3)
        self.assertEqual(swap.row_permutation, (1, 0))
        self.assertEqual(keep.row_permutation, (0, 1))
        self.assertLessEqual(swap.max_l, 1.0)
        self.assertAlmostEqual(keep.max_l, 1000.0, places=9)
        self.assertEqual((swap.diagonal_pivots, keep.diagonal_pivots), (0, 2))
        for f in (swap, keep):
            self.assertLess(max_error(f.solve([1.0, 2.0]), exact), 1e-12)

    def test_partial_pivoting_bounds_l_on_random_matrices(self) -> None:
        """``|L| <= 1`` for ``u = 1`` and ``|L| <= 1/u`` otherwise (exact factors)."""
        for seed in range(25):
            n = 4 + seed % 5
            dense = random_dense(seed, n, 2 * n)
            for u in (1.0, 0.25):
                f = sparse_lu_factor(from_dense(dense), "natural", pivot_threshold=u)
                self.assertEqual(f.status, "converged", (seed, u))
                lower, _ = exact_doolittle(
                    permuted(dense, f.row_permutation, f.column_permutation)
                )
                worst = max(
                    (abs(float(lower[i][j])) for i in range(n) for j in range(i)),
                    default=0.0,
                )
                self.assertLessEqual(worst, 1.0 / u + 1e-12, (seed, u))
                self.assertLess(abs(worst - f.max_l), 1e-10, (seed, u))

    def test_pivot_choice_against_an_independent_threshold_reference(self) -> None:
        """Pivot rows equal those of an exact threshold-pivoting elimination.

        The reference does not take the module's permutation: it eliminates the
        columns in the order ``q`` in exact fractions and applies the documented
        rule (the diagonal row if it is a candidate and ``|x_d| >= u max``,
        otherwise the smallest row among the largest magnitudes).
        """
        compared = 0
        for seed in range(40):
            n = 4 + seed % 6
            dense = random_dense(500 + seed, n, 2 * n)
            rng = random.Random(seed)
            q = list(range(n))
            if seed % 2:
                rng.shuffle(q)
            for u in (1.0, 0.3):
                expected = reference_pivot_rows(dense, q, Fraction(u))
                f = sparse_lu_factor(from_dense(dense), tuple(q), pivot_threshold=u)
                self.assertTrue(f.converged, (seed, u))
                self.assertEqual(list(f.row_permutation), expected, (seed, u))
                compared += 1
        self.assertEqual(compared, 80)

    def test_tie_between_the_diagonal_and_a_smaller_row_goes_to_the_diagonal(
        self,
    ) -> None:
        """Column 1 is ``(2, -2, 1)``: rows 0 and 1 tie and the diagonal row 1 wins."""
        dense = [[1.0, 2.0, 0.0], [0.0, -2.0, 1.0], [1.0, 1.0, 3.0]]
        f = sparse_lu_factor(from_dense(dense), (1, 0, 2), pivot_threshold=1.0)
        self.assertEqual(f.row_permutation[0], 1)
        self.assertGreaterEqual(f.diagonal_pivots, 1)
        self.assertEqual(
            list(f.row_permutation),
            reference_pivot_rows(dense, [1, 0, 2], Fraction(1)),
        )


class ExactFactorsTests(unittest.TestCase):
    """The factors, the counts and the solves against an exact factorization."""

    def test_random_matrices_against_exact_doolittle(self) -> None:
        """``L``, ``U``, fill and flops equal those of an exact LU of ``P A Q``."""
        checked = 0
        for seed in range(30):
            n = 3 + seed % 7
            dense = random_dense(100 + seed, n, 2 * n)
            ordering = ORDERINGS[seed % 3]
            pattern = ("ata", "aplusat")[seed % 2]
            f = sparse_lu_factor(from_dense(dense), ordering, ordering_pattern=pattern)
            tag = (seed, ordering, pattern)
            self.assertEqual(f.status, "converged", tag)
            lower, upper = exact_doolittle(
                permuted(dense, f.row_permutation, f.column_permutation)
            )
            mine_l, mine_u = dense_of(f.lower()), dense_of(f.upper())
            for i in range(n):
                for j in range(n):
                    self.assertLess(float(abs(mine_l[i][j] - lower[i][j])), 1e-11, tag)
                    self.assertLess(float(abs(mine_u[i][j] - upper[i][j])), 1e-11, tag)
            # An entry that is exactly zero but left a rounding residue in
            # floating point is a cancellation, not a pattern difference; the
            # counts are compared on the cancellation-free matrices.
            tiny = 1e-13
            nnz_l = sum(1 for i in range(n) for j in range(i) if lower[i][j] != 0)
            nnz_u = sum(1 for i in range(n) for j in range(i, n) if upper[i][j] != 0)
            clean = (
                sum(1 for i in range(n) for j in range(i) if abs(mine_l[i][j]) > tiny)
                == nnz_l
                and sum(
                    1 for i in range(n) for j in range(i, n) if abs(mine_u[i][j]) > tiny
                )
                == nnz_u
                and (f.nnz_l, f.nnz_u) == (nnz_l, nnz_u)
            )
            if clean:
                checked += 1
                nnz_a = sum(1 for row in dense for v in row if v != 0.0)
                self.assertEqual(f.nnz_a, nnz_a, tag)
                self.assertEqual(f.fill_in, nnz_l + nnz_u - nnz_a, tag)
                col_l = [
                    sum(1 for i in range(j + 1, n) if lower[i][j] != 0)
                    for j in range(n)
                ]
                flops = sum(col_l)
                for j in range(n):
                    for k in range(j):
                        if upper[k][j] != 0:
                            flops += 2 * col_l[k]
                self.assertEqual(f.flops, flops, tag)
                self.assertEqual(f.solve_flops, 2 * nnz_l + 2 * (nnz_u - n) + n, tag)
            b = [float(k + 1) for k in range(n)]
            self.assertLess(max_error(f.solve(b), exact_solution(dense, b)), 1e-8, tag)
            self.assertLess(
                max_error(
                    f.solve_transpose(b), exact_solution(transpose(mat(dense)), b)
                ),
                1e-8,
                tag,
            )

        self.assertGreaterEqual(checked, 20)

    def test_explicit_zeros_are_ignored(self) -> None:
        """A stored ``0.0`` is neither a pattern entry nor a candidate."""
        base = from_dense([[2.0, 0.0], [1.0, 3.0]])
        padded = from_triplets(
            (2, 2),
            [(0, 0, 2.0), (0, 1, 0.0), (1, 0, 1.0), (1, 1, 3.0)],
            explicit_zeros="keep",
        )
        self.assertEqual(padded.nnz, 4)
        a, b = sparse_lu_factor(base, "natural"), sparse_lu_factor(padded, "natural")
        self.assertEqual(repr(a), repr(b))
        self.assertEqual(b.nnz_a, 3)

    def test_csr_and_csc_inputs_agree(self) -> None:
        """The same matrix in both formats gives the same factorization."""
        dense = random_dense(7, 6, 10)
        csr = from_dense(dense)
        csc = from_dense(dense, format="csc")
        self.assertIsInstance(csc, CSCMatrix)
        self.assertEqual(
            repr(sparse_lu_factor(csr, "rcm")), repr(sparse_lu_factor(csc, "rcm"))
        )

    def test_degenerate_sizes(self) -> None:
        """``n = 0`` and ``n = 1``; a ``1 x 1`` zero is refused."""
        empty = sparse_lu_factor(from_triplets((0, 0), []))
        self.assertTrue(empty.converged)
        self.assertEqual(empty.solve([]), [])
        one = sparse_lu_factor(from_dense([[4.0]]))
        self.assertEqual(one.solve([2.0]), [0.5])
        self.assertEqual(one.solve_transpose([2.0]), [0.5])
        zero = sparse_lu_factor(from_dense([[0.0]]))
        self.assertEqual(
            (zero.status, zero.failed_kind, zero.failed_column),
            ("singular", "structural", 0),
        )

    def test_results_are_deterministic_and_the_input_is_untouched(self) -> None:
        """Two runs give the same record; the matrix arrays do not change."""
        a = from_dense(random_dense(3, 7, 12))
        before = (a.indptr, a.indices, a.data)
        first, second = sparse_lu_factor(a), sparse_lu_factor(a)
        self.assertEqual(repr(first), repr(second))
        self.assertEqual(before, (a.indptr, a.indices, a.data))

    def test_threads_share_one_factorization(self) -> None:
        """Concurrent solves on one factorization equal the serial results."""
        dense = random_dense(11, 8, 14)
        f = sparse_lu_factor(from_dense(dense))
        rhs = [[float((k * j) % 5 + 1) for j in range(8)] for k in range(1, 9)]
        serial = [f.solve(b) for b in rhs]
        results: dict[int, list[float]] = {}

        def work(k: int) -> None:
            for _ in range(20):
                results[k] = f.solve(rhs[k])

        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual([results[k] for k in range(8)], serial)


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


class OrderingTests(unittest.TestCase):
    """The column ordering is the library ordering of the stated pattern."""

    def test_named_orderings_are_the_library_orderings_of_the_pattern(self) -> None:
        """RCM and minimum degree of ``A + A'`` and ``A'A``, built by loops here."""
        for seed in range(8):
            n = 6 + seed
            dense = random_dense(200 + seed, n, 2 * n)
            a = from_dense(dense)
            for kind in ("aplusat", "ata"):
                pattern = from_dense(pattern_dense(dense, kind))
                for name, function in (
                    ("rcm", reverse_cuthill_mckee),
                    ("min_degree", minimum_degree_ordering),
                ):
                    f = sparse_lu_factor(a, name, ordering_pattern=kind)
                    self.assertEqual(
                        f.column_permutation, function(pattern), (seed, kind, name)
                    )
                    self.assertEqual((f.ordering, f.ordering_pattern), (name, kind))

    def test_given_permutation_and_natural(self) -> None:
        """A given permutation is used as is and labelled; natural is the identity."""
        dense = random_dense(5, 5, 9)
        a = from_dense(dense)
        q = (3, 1, 4, 0, 2)
        f = sparse_lu_factor(a, q)
        self.assertEqual((f.ordering, f.column_permutation), ("given", q))
        self.assertEqual(
            sparse_lu_factor(a, "natural").column_permutation, tuple(range(5))
        )

    def test_arrow_matrix_fill_depends_on_the_ordering(self) -> None:
        """Hub first fills ``(n-1)(n-2)`` entries, hub last none (pattern ``A + A'``).

        The pattern ``A'A`` of an arrow matrix is dense, so the ordering of that
        pattern cannot avoid the fill: the choice of pattern matters.
        """
        n = 7
        dense = [[0.0] * n for _ in range(n)]
        for i in range(n):
            dense[i][i] = 4.0
        for j in range(1, n):
            dense[0][j] = 1.0
            dense[j][0] = 1.0
        a = from_dense(dense)
        natural = sparse_lu_factor(a, "natural")
        self.assertEqual(natural.nnz_a, 3 * n - 2)
        self.assertEqual(natural.fill_in, (n - 1) * (n - 2))
        self.assertEqual(
            (natural.nnz_l, natural.nnz_u), (n * (n - 1) // 2, n * (n + 1) // 2)
        )
        good = sparse_lu_factor(a, "min_degree", ordering_pattern="aplusat")
        self.assertEqual(good.fill_in, 0)
        dense_pattern = sparse_lu_factor(a, "min_degree", ordering_pattern="ata")
        self.assertEqual(dense_pattern.fill_in, (n - 1) * (n - 2))
        b = [float(k + 1) for k in range(n)]
        exact = exact_solution(dense, b)
        for f in (natural, good, dense_pattern):
            self.assertLess(max_error(f.solve(b), exact), 1e-14)

    def test_invalid_requests(self) -> None:
        """Unknown names, non-permutations, wrong types and parameters are refused."""
        a = from_dense([[1.0, 2.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            sparse_lu_factor(a, "amd")
        with self.assertRaises(ValueError):
            sparse_lu_factor(a, "rcm", ordering_pattern="abat")
        with self.assertRaises(ValueError):
            sparse_lu_factor(a, (0, 0))
        with self.assertRaises(ValueError):
            sparse_lu_factor(a, (0, 1, 2))
        with self.assertRaises(TypeError):
            sparse_lu_factor(a, (0.0, 1.0))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sparse_lu_factor([[1.0]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sparse_lu_factor(from_dense([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
        for bad in (0.0, -1.0, 1.5, math.nan):
            with self.assertRaises(ValueError):
                sparse_lu_factor(a, pivot_threshold=bad)
        for bad in (-1e-3, 1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                sparse_lu_factor(a, pivot_tolerance=bad)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class RefusalTests(unittest.TestCase):
    """A singular matrix is refused with the failing column; nothing is regularized."""

    def assert_refused(self, f: SparseLUFactorization) -> None:
        """Check that the record holds no factor and every solve raises."""
        self.assertFalse(f.converged)
        self.assertEqual(
            (f.nnz_l, f.nnz_u, len(f.l_data), len(f.u_diagonal)), (0, 0, 0, 0)
        )
        for call in (f.solve, f.solve_transpose):
            with self.assertRaises(SparseFactorizationError):
                call([1.0] * f.size)
        with self.assertRaises(SparseFactorizationError):
            f.solve_many([[1.0] * f.size])
        with self.assertRaises(SparseFactorizationError):
            f.lower()
        with self.assertRaises(SparseFactorizationError):
            f.upper()

    def test_structurally_singular(self) -> None:
        """A zero column, and two rows supported on the same single column."""
        zero_column = [[1.0, 0.0, 2.0], [3.0, 0.0, 4.0], [5.0, 0.0, 6.0]]
        f = sparse_lu_factor(from_dense(zero_column), "natural")
        self.assert_refused(f)
        self.assertEqual((f.status, f.failed_kind), ("singular", "structural"))
        self.assertEqual((f.failed_column, f.failed_index, f.failed_pivot), (1, 1, 0.0))
        self.assertEqual(f.structural_rank, 2)
        # rows 1 and 2 only meet column 0, so the structural rank is 2; the
        # first column that cannot be matched in the natural order is column 2.
        dense = [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        g = sparse_lu_factor(from_dense(dense), "natural")
        self.assert_refused(g)
        self.assertEqual((g.failed_kind, g.structural_rank), ("structural", 2))
        self.assertEqual((g.failed_column, g.failed_index), (2, 2))
        self.assertEqual(structural_rank(from_dense(dense)), 2)

    def test_numerically_singular_exact(self) -> None:
        """``[[1, 2], [2, 4]]`` has a full pattern but a zero second pivot."""
        f = sparse_lu_factor(from_dense([[1.0, 2.0], [2.0, 4.0]]), "natural")
        self.assert_refused(f)
        self.assertEqual((f.status, f.failed_kind), ("singular", "numerical"))
        self.assertEqual(
            (f.failed_column, f.failed_index, f.structural_rank), (1, 1, 2)
        )
        self.assertEqual(f.failed_pivot, 0.0)

    def test_numerically_singular_to_rounding(self) -> None:
        """``[[1,2,3],[4,5,6],[7,8,9]]`` (rank 2) is refused at the last column.

        The exact third pivot is zero; in floating point it is a rounding residue
        far below the relative tolerance, and a smaller tolerance than the
        residue accepts the same matrix, which shows that the rule, not luck,
        decides.
        """
        dense = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        exact_det = (
            Fraction(1) * (Fraction(5 * 9 - 6 * 8))
            - 2 * Fraction(4 * 9 - 6 * 7)
            + 3 * Fraction(4 * 8 - 5 * 7)
        )
        self.assertEqual(exact_det, 0)
        f = sparse_lu_factor(from_dense(dense), "natural")
        self.assert_refused(f)
        self.assertEqual(
            (f.failed_kind, f.failed_column, f.structural_rank), ("numerical", 2, 3)
        )
        self.assertLess(f.failed_pivot, 1e-12 * 9.0)
        loose = sparse_lu_factor(from_dense(dense), "natural", pivot_tolerance=0.0)
        self.assertTrue(loose.converged)
        self.assertLess(loose.min_pivot_ratio, 1e-12)

    def test_nonfinite_pivot(self) -> None:
        """An overflow in the elimination is reported as ``nonfinite``."""
        big = 1e308
        f = sparse_lu_factor(from_dense([[big, big], [big, -big]]), "natural")
        self.assert_refused(f)
        self.assertEqual((f.status, f.failed_kind), ("nonfinite", "nonfinite"))
        self.assertTrue(math.isnan(f.failed_pivot))

    def test_refusal_is_not_a_shift(self) -> None:
        """A refused matrix is not rescued; ``A + eps I`` is another matrix."""
        dense = [[1.0, 2.0], [2.0, 4.0]]
        self.assertFalse(sparse_lu_factor(from_dense(dense)).converged)
        self.assertTrue(
            sparse_lu_factor(
                from_dense([[1.0 + 1e-3, 2.0], [2.0, 4.0 + 1e-3]])
            ).converged
        )

    def test_structural_rank_against_brute_force(self) -> None:
        """Maximum matching equals the exhaustive maximum on 60 random patterns."""
        rng = random.Random(2024)
        for _ in range(60):
            rows, cols = rng.randint(1, 5), rng.randint(1, 5)
            nz = [[rng.random() < 0.35 for _ in range(cols)] for _ in range(rows)]
            dense = [
                [1.0 if nz[i][j] else 0.0 for j in range(cols)] for i in range(rows)
            ]
            self.assertEqual(
                structural_rank(from_dense(dense)),
                brute_structural_rank(rows, cols, nz),
                dense,
            )
        with self.assertRaises(TypeError):
            structural_rank([[1.0]])  # type: ignore[arg-type]

    def test_structural_rank_needs_augmenting_paths(self) -> None:
        """Greedy matching is imperfect; the augmenting path has length ``n``.

        Column ``j < n - 1`` holds rows ``{j, j + 1}`` and the last column only
        row 0. Taking the first free row, column ``j`` takes row ``j`` and the
        last column finds row 0 used; the only perfect matching shifts every
        column by one row, an augmenting path through all ``n`` columns.
        """
        n = 2000
        columns = [[j, j + 1] for j in range(n - 1)] + [[0]]
        used: set[int] = set()
        greedy = 0
        for rows in columns:
            free = [r for r in rows if r not in used]
            if free:
                used.add(free[0])
                greedy += 1
        self.assertEqual(greedy, n - 1)
        triplets = [(r, j, 1.0) for j, rows in enumerate(columns) for r in rows]
        a = from_triplets((n, n), triplets)
        self.assertEqual(structural_rank(a), n)
        small = 300
        shifted = [(j, j, 1.0) for j in range(small - 1)]
        shifted += [(j + 1, j, 3.0) for j in range(small - 1)] + [(0, small - 1, 1.0)]
        s = from_triplets((small, small), shifted)
        self.assertEqual(structural_rank(s), small)
        f = sparse_lu_factor(s, "natural")
        self.assertTrue(f.converged)
        x_true = [float(1 + k % 4) for k in range(small)]
        x = f.solve(list(s.matvec(x_true)))
        self.assertLess(max(abs(u - v) for u, v in zip(x, x_true, strict=True)), 1e-9)

    def test_deficient_pattern_is_refused_for_every_tolerance(self) -> None:
        """``k`` columns on ``k - 1`` rows: structural refusal even with ``tau = 0``.

        With ``pivot_tolerance = 0`` a rounding residue could pass as a pivot
        (35 of 800 such factorizations did in a probe); the structural rank is
        computed first, so none does.
        """
        rng = random.Random(77)
        for trial in range(60):
            n = 6
            dense = [[0.0] * n for _ in range(n)]
            for j in range(5):
                for i in rng.sample(range(4), 2):
                    dense[i][j] = rng.randint(1, 13) / 7.0
            for i in range(n):
                dense[i][5] = rng.randint(1, 13) / 7.0
            a = from_dense(dense)
            rank = structural_rank(a)
            self.assertLess(rank, 6, trial)
            for u in (1.0, 0.1):
                for tau in (0.0, 1e-12):
                    f = sparse_lu_factor(
                        a, "natural", pivot_threshold=u, pivot_tolerance=tau
                    )
                    self.assertFalse(f.converged, (trial, u, tau))
                    self.assertEqual(f.failed_kind, "structural", (trial, u, tau))
                    self.assertEqual(f.structural_rank, rank)
                    self.assertEqual(f.failed_pivot, 0.0)
        # hand case: columns 0 and 1 both live on row 0 only
        g = sparse_lu_factor(
            from_dense([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            "natural",
            pivot_tolerance=0.0,
        )
        self.assertEqual((g.failed_kind, g.failed_column), ("structural", 1))

    def test_row_scaling_does_not_cause_a_false_singular_refusal(self) -> None:
        """Badly row-scaled nonsingular matrices factor; singular ones stay refused."""
        for dense, b in (
            ([[2e13, 1e13], [1.0, 2.0]], [3e13, 3.0]),
            ([[1e13, 1e13], [0.0, 1.0]], [2e13, 1.0]),
        ):
            for ordering in ("natural", "rcm", "min_degree"):
                f = sparse_lu_factor(from_dense(dense), ordering)
                self.assertTrue(f.converged, (dense, ordering))
                self.assertGreater(f.min_pivot_ratio, 0.1)
                self.assertLess(max_error(f.solve(b), [1, 1]), 1e-12)
                self.assertLess(
                    max_error(
                        f.solve_transpose(
                            [dense[0][0] + dense[1][0], dense[0][1] + dense[1][1]]
                        ),
                        [1, 1],
                    ),
                    1e-12,
                )
        # the unscaled singular examples are still refused
        for dense in (
            [[1.0, 2.0], [2.0, 4.0]],
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
        ):
            self.assertFalse(sparse_lu_factor(from_dense(dense), "natural").converged)
        # scaling the rows of a singular matrix keeps it singular
        scaled = [[1e13 * v for v in [1.0, 2.0]], [2.0, 4.0]]
        self.assertFalse(sparse_lu_factor(from_dense(scaled), "natural").converged)


# ---------------------------------------------------------------------------
# Growth, multiple right-hand sides, scale
# ---------------------------------------------------------------------------


class GrowthAndSolveTests(unittest.TestCase):
    """Pivot growth, ``solve_many`` and a deep reach."""

    def test_classical_growth_example(self) -> None:
        """Unit diagonal, ``-1`` below, last column ones: growth ``2^(n-1)`` exactly."""
        n = 10
        dense = [[0.0] * n for _ in range(n)]
        for i in range(n):
            dense[i][i] = 1.0
            for j in range(i):
                dense[i][j] = -1.0
            dense[i][n - 1] = 1.0
        f = sparse_lu_factor(from_dense(dense), "natural")
        self.assertEqual(f.row_permutation, tuple(range(n)))
        self.assertEqual(f.pivot_growth, 2.0 ** (n - 1))
        self.assertEqual(f.max_l, 1.0)
        self.assertEqual(f.u_diagonal[-1], 2.0 ** (n - 1))
        b = [float(k % 3 - 1) for k in range(n)]
        self.assertLess(max_error(f.solve(b), exact_solution(dense, b)), 1e-12)

    def test_many_right_sides_equal_single_solves_and_exact(self) -> None:
        """``solve_many`` keeps the order and matches single and exact solves."""
        dense = random_dense(41, 9, 20)
        f = sparse_lu_factor(from_dense(dense))
        rhs = [[float((3 * k + j) % 7 - 3) for j in range(9)] for k in range(6)]
        many = f.solve_many(rhs)
        many_t = f.solve_many(rhs, transpose=True)
        self.assertEqual(len(many), 6)
        for k, b in enumerate(rhs):
            self.assertEqual(many[k], f.solve(b))
            self.assertEqual(many_t[k], f.solve_transpose(b))
            self.assertLess(max_error(many[k], exact_solution(dense, b)), 1e-8)
            self.assertLess(
                max_error(many_t[k], exact_solution(transpose(mat(dense)), b)), 1e-8
            )
        self.assertNotEqual(many[0], many[1])
        self.assertEqual(f.solve_many([]), [])
        with self.assertRaises(ValueError):
            f.solve_many([[1.0] * 8])

    def test_one_factorization_serves_all_right_sides(self) -> None:
        """The numeric phase runs once for any number of solves."""
        a = from_dense(random_dense(2, 6, 9))
        with mock.patch.object(
            lu_module, "_numeric_lu", wraps=lu_module._numeric_lu
        ) as spy:
            f = sparse_lu_factor(a)
            f.solve_many([[1.0] * 6] * 5)
            f.solve_many([[1.0] * 6] * 5, transpose=True)
        self.assertEqual(spy.call_count, 1)

    def test_solve_argument_checks(self) -> None:
        """A wrong length or a nonfinite right side is refused."""
        f = sparse_lu_factor(from_dense([[2.0, 1.0], [1.0, 3.0]]))
        for bad in ([1.0], [1.0, 2.0, 3.0], [1.0, math.nan], [math.inf, 0.0]):
            with self.assertRaises(ValueError):
                f.solve(bad)
            with self.assertRaises(ValueError):
                f.solve_transpose(bad)

    def test_overflowing_solution_is_refused(self) -> None:
        """A solution that overflows raises instead of returning ``inf``."""
        f = sparse_lu_factor(from_dense([[1e-200, 0.0], [0.0, 1.0]]), "natural")
        with self.assertRaises(SparseFactorizationError):
            f.solve([1e200, 1.0])

    def test_deep_reach_is_iterative(self) -> None:
        """A chain of 5001 columns of ``L`` reached from one entry (no recursion).

        ``A`` is lower bidiagonal (diagonal 1, subdiagonal 1) with the entry
        ``A[0][n-1] = 1``: the last column reaches every row; with unit
        entries the chain values are ``(-1)^k`` and nothing underflows. By hand:
        ``nnz(L) = n - 1``, ``nnz(U) = n + (n - 1)``.
        """
        n = 5001
        triplets = [(i, i, 1.0) for i in range(n)] + [
            (i, i - 1, 1.0) for i in range(1, n)
        ]
        triplets.append((0, n - 1, 1.0))
        a = from_triplets((n, n), triplets)
        x_true = [float(1 + k % 5) for k in range(n)]
        b = list(a.matvec(x_true))
        f = sparse_lu_factor(a, "natural")
        self.assertEqual(f.status, "converged")
        self.assertEqual((f.nnz_l, f.nnz_u), (n - 1, 2 * n - 1))
        self.assertEqual(f.off_diagonal_pivots, 0)
        x = f.solve(b)
        self.assertLess(max(abs(u - v) for u, v in zip(x, x_true, strict=True)), 1e-9)


class ConvectionDiffusionTests(unittest.TestCase):
    """The one-dimensional convection-diffusion matrix at ``n = 10^4``."""

    LOWER, DIAG, UPPER = -1.6, 2.0, -0.4

    def test_ten_thousand_unknowns_without_dense_storage(self) -> None:
        """Residuals of ``A x = b`` and ``A' x = c`` are small; no dense object."""
        n = 10_000
        a = convection_diffusion(n, self.LOWER, self.DIAG, self.UPPER)
        self.assertEqual(a.nnz, 3 * n - 2)
        x_true = [Fraction((7 * k) % 101 - 50, 10) for k in range(n)]
        x_float = [float(v) for v in x_true]
        b = stencil_apply(x_float, self.LOWER, self.DIAG, self.UPPER)
        c = stencil_apply(x_float, self.LOWER, self.DIAG, self.UPPER, transpose_=True)
        with (
            no_dense_guard() as record,
            mock.patch.object(
                sparse_module._CompressedMatrix,
                "to_dense",
                side_effect=AssertionError("dense conversion"),
            ),
        ):
            f = sparse_lu_factor(a)
            x = f.solve(b)
            y = f.solve_transpose(c)
            many = f.solve_many([b, c])
        self.assertEqual(record.calls, [])
        self.assertEqual(f.status, "converged")
        self.assertEqual(sorted(f.column_permutation), list(range(n)))
        for solution, rhs, flag in ((x, b, False), (y, c, True)):
            residual = stencil_apply(
                solution, self.LOWER, self.DIAG, self.UPPER, transpose_=flag
            )
            worst = max(abs(r - s) for r, s in zip(residual, rhs, strict=True))
            self.assertLess(worst, 1e-13)
            self.assertLess(
                max(abs(u - v) for u, v in zip(solution, x_float, strict=True)), 1e-11
            )
        self.assertEqual(many[0], x)
        # tridiagonal: a bounded number of entries per row in the factors
        self.assertLess(f.nnz_l + f.nnz_u, 6 * n)
        self.assertLessEqual(f.max_l, 1.0)
        self.assertLess(f.pivot_growth, 10.0)
        self.assertEqual(f.solve_flops, 2 * f.nnz_l + 2 * (f.nnz_u - n) + n)

    def test_ten_thousand_unknowns_with_off_diagonal_pivots(self) -> None:
        """Rows swapped in pairs: pivoting off the diagonal at ``n = 10^4``.

        ``A = P T`` with ``T`` the matrix above and ``P`` the exchange of rows
        ``2i`` and ``2i + 1``. Observed (natural order): 26 off-diagonal pivots,
        growth 1, residuals about ``4e-15`` and errors ``3e-13`` and ``1e-12``;
        the bounds below are those levels with a margin of about 25 to 100.
        """
        n = 10_000
        triplets = []
        for i in range(n):
            triplets.append((i ^ 1, i, self.DIAG))
            if i > 0:
                triplets.append((i ^ 1, i - 1, self.LOWER))
            if i < n - 1:
                triplets.append((i ^ 1, i + 1, self.UPPER))
        a = from_triplets((n, n), triplets)
        x_true = [float((7 * k) % 101 - 50) / 10.0 for k in range(n)]

        def apply(x: Sequence[float]) -> list[float]:
            t = stencil_apply(x, self.LOWER, self.DIAG, self.UPPER)
            return [t[i ^ 1] for i in range(n)]

        def apply_t(y: Sequence[float]) -> list[float]:
            z = [0.0] * n
            for i in range(n):
                z[i ^ 1] = y[i]
            return stencil_apply(z, self.LOWER, self.DIAG, self.UPPER, transpose_=True)

        b, c = apply(x_true), apply_t(x_true)
        with no_dense_guard() as record:
            f = sparse_lu_factor(a, "natural")
            x, y = f.solve(b), f.solve_transpose(c)
        self.assertEqual(record.calls, [])
        self.assertTrue(f.converged)
        self.assertGreaterEqual(f.off_diagonal_pivots, 20)
        self.assertEqual(f.row_permutation[:6], (1, 0, 3, 2, 5, 4))
        self.assertLessEqual(f.max_l, 1.0)
        self.assertLess(f.pivot_growth, 1.5)
        self.assertLess(f.nnz_l + f.nnz_u, 4 * n)
        for solution, rhs, op in ((x, b, apply), (y, c, apply_t)):
            worst = max(abs(r - s) for r, s in zip(op(solution), rhs, strict=True))
            self.assertLess(worst, 2e-13)
        self.assertLess(max(abs(u - v) for u, v in zip(x, x_true, strict=True)), 1e-11)
        self.assertLess(max(abs(u - v) for u, v in zip(y, x_true, strict=True)), 1e-10)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_slow_hundred_thousand_unknowns(self) -> None:
        """``n = 10^5`` in the natural order (slow tier)."""
        n = 100_000
        a = convection_diffusion(n, self.LOWER, self.DIAG, self.UPPER)
        x_true = [float((7 * k) % 101 - 50) / 10.0 for k in range(n)]
        b = stencil_apply(x_true, self.LOWER, self.DIAG, self.UPPER)
        f = sparse_lu_factor(a, "natural")
        x = f.solve(b)
        self.assertLess(max(abs(u - v) for u, v in zip(x, x_true, strict=True)), 1e-8)


# ---------------------------------------------------------------------------
# Optional SciPy interoperability
# ---------------------------------------------------------------------------


class ImportPathTests(unittest.TestCase):
    """The optional import: lazy, absent-safe, and never required."""

    def test_module_import_does_not_import_scipy(self) -> None:
        """A fresh interpreter importing the module has no ``scipy`` or ``numpy``."""
        code = (
            "import sys; import uncertis.numerics.linalg.sparse_lu; "
            "assert 'scipy' not in sys.modules and 'numpy' not in sys.modules"
        )
        env = dict(os.environ)
        completed = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_missing_scipy_raises_import_error_with_advice(self) -> None:
        """With the import mocked to fail, SciPy functions raise ``ImportError``."""
        a = from_dense([[1.0]])
        with mock.patch.object(
            lu_module.importlib, "import_module", side_effect=ImportError("no scipy")
        ):
            with self.assertRaises(ImportError) as ctx:
                to_scipy_csr(a)
            self.assertIn("optional", str(ctx.exception))
            with self.assertRaises(ImportError):
                from_scipy_sparse(object())
            with self.assertRaises(ImportError):
                scipy_splu_solve(a, [1.0])
        # the pure-Python path is unaffected
        self.assertEqual(sparse_lu_factor(a).solve([2.0]), [2.0])

    def test_scipy_available_follows_find_spec(self) -> None:
        """The availability probe is ``find_spec`` and imports nothing."""
        with mock.patch.object(
            lu_module.importlib.util, "find_spec", return_value=None
        ):
            self.assertFalse(scipy_available())
        with mock.patch.object(
            lu_module.importlib.util, "find_spec", return_value=object()
        ):
            self.assertTrue(scipy_available())
        self.assertEqual(scipy_available(), HAS_SCIPY)

    def test_type_checks_before_import(self) -> None:
        """A wrong argument type is a ``TypeError`` of ours."""
        with self.assertRaises(TypeError):
            to_scipy_csr([[1.0]])  # type: ignore[arg-type]


@unittest.skipUnless(HAS_SCIPY, "SciPy is not installed (optional comparator)")
class ScipyInteroperabilityTests(unittest.TestCase):
    """Copy, dtype and duplicate policies, and SciPy ``splu`` as a comparator."""

    def test_to_scipy_is_a_copy_with_float64_and_sorted_indices(self) -> None:
        """Mutating the SciPy matrix does not reach the source; dtypes as documented."""
        import numpy as np

        dense = [[3.0, 0.0, -1.0], [0.0, 4.0, 0.0], [5.0, 0.0, 2.0]]
        a = from_dense(dense)
        for source in (a, a.to_csc()):
            s = to_scipy_csr(source)
            self.assertEqual(s.format, "csr")
            self.assertEqual(s.dtype, np.float64)
            self.assertEqual(s.indices.dtype, np.int32)
            self.assertEqual(s.indptr.tolist(), [0, 2, 3, 5])
            self.assertEqual(s.indices.tolist(), [0, 2, 1, 0, 2])
            self.assertEqual(s.data.tolist(), [3.0, -1.0, 4.0, 5.0, 2.0])
            self.assertTrue(s.has_sorted_indices)
            self.assertEqual(s.toarray().tolist(), dense)
            s.data[0] = 99.0
            self.assertEqual(a.data[0], 3.0)
            again = to_scipy_csr(source)
            self.assertFalse(np.shares_memory(s.data, again.data))
        arr = to_scipy_csr(a, array=True)
        self.assertEqual(type(arr).__name__, "csr_array")

    def test_explicit_zero_is_kept_by_to_scipy(self) -> None:
        """A stored zero stays stored (the source nnz is preserved)."""
        a = from_triplets((2, 2), [(0, 0, 1.0), (0, 1, 0.0), (1, 1, 2.0)])
        s = to_scipy_csr(a)
        self.assertEqual(s.nnz, 3)
        self.assertEqual(from_scipy_sparse(s).nnz, 3)
        self.assertEqual(from_scipy_sparse(s, explicit_zeros="drop").nnz, 2)

    def test_round_trip_through_scipy_for_all_formats(self) -> None:
        """CSR, CSC, COO, LIL and DIA inputs give the same CSR matrix."""
        dense = random_dense(5, 6, 10)
        a = from_dense(dense)
        base = to_scipy_csr(a)
        for converted in (base, base.tocsc(), base.tocoo(), base.tolil(), base.todia()):
            self.assertEqual(from_scipy_sparse(converted), a, converted.format)

    def test_duplicates_are_summed_in_order_and_the_input_is_untouched(self) -> None:
        """COO duplicates sum in storage order; the argument keeps its arrays."""
        import numpy as np
        import scipy.sparse as sp

        row = np.array([0, 0, 1, 0, 1])
        col = np.array([0, 0, 1, 1, 1])
        data = np.array([1.0, 2.0, 5.0, 4.0, -5.0])
        coo = sp.coo_matrix((data.copy(), (row.copy(), col.copy())), shape=(2, 2))
        out = from_scipy_sparse(coo)
        self.assertEqual(out.entry(0, 0), 3.0)
        self.assertEqual(out.entry(0, 1), 4.0)
        self.assertEqual(out.entry(1, 1), 0.0)
        self.assertEqual(out.nnz, 3)
        self.assertEqual(coo.data.tolist(), data.tolist())
        self.assertEqual(coo.row.tolist(), row.tolist())
        self.assertEqual(coo.nnz, 5)
        self.assertEqual(from_scipy_sparse(coo, explicit_zeros="drop").nnz, 2)

    def test_dtype_policy(self) -> None:
        """Boolean, integer and float32 widen exactly; others are refused."""
        import numpy as np
        import scipy.sparse as sp

        base = np.array([[1, 0], [0, 3]])
        self.assertEqual(
            from_scipy_sparse(sp.csr_matrix(base.astype(np.int64))).data, (1.0, 3.0)
        )
        self.assertEqual(
            from_scipy_sparse(sp.csr_matrix(base.astype(np.uint8))).data, (1.0, 3.0)
        )
        self.assertEqual(
            from_scipy_sparse(sp.csr_matrix(base.astype(bool))).data, (1.0, 1.0)
        )
        f32 = sp.csr_matrix(np.array([[0.1, 0.0], [0.0, 2.0]], dtype=np.float32))
        self.assertEqual(from_scipy_sparse(f32).data[0], float(np.float32(0.1)))
        huge = sp.csr_matrix(np.array([[2**53 + 1, 0], [0, 1]], dtype=np.int64))
        with self.assertRaises(ValueError):
            from_scipy_sparse(huge)
        ok = sp.csr_matrix(np.array([[2**53, 0], [0, 1]], dtype=np.int64))
        self.assertEqual(from_scipy_sparse(ok).data[0], 2.0**53)
        with self.assertRaises(TypeError):
            from_scipy_sparse(sp.csr_matrix(np.array([[1j, 0], [0, 1]])))
        if np.dtype(np.longdouble).itemsize > 8:
            wide = sp.csr_matrix(np.eye(2, dtype=np.longdouble))
            with self.assertRaises(TypeError):
                from_scipy_sparse(wide)

    def test_nonfinite_and_shape_checks(self) -> None:
        """NaN or infinity, a non-sparse object and a 1-D array are refused."""
        import numpy as np
        import scipy.sparse as sp

        with self.assertRaises(ValueError):
            from_scipy_sparse(sp.csr_matrix(np.array([[np.nan, 0.0], [0.0, 1.0]])))
        with self.assertRaises(ValueError):
            from_scipy_sparse(sp.csr_matrix(np.array([[np.inf, 0.0], [0.0, 1.0]])))
        with self.assertRaises(TypeError):
            from_scipy_sparse(np.eye(2))
        with self.assertRaises(ValueError):
            from_scipy_sparse(sp.coo_array(np.array([1.0, 0.0, 2.0])))

    def test_splu_agrees_on_the_example_and_random_matrices(self) -> None:
        """The comparator agrees with the module within rounding, both systems."""
        a = from_dense([[3.0, 0.0, -1.0], [0.0, 4.0, 0.0], [5.0, 0.0, 2.0]])
        ref = scipy_splu_solve(a, [0.0, 8.0, 11.0])
        self.assertLess(
            max(abs(u - v) for u, v in zip(ref.solution, (1.0, 2.0, 3.0), strict=True)),
            1e-14,
        )
        self.assertFalse(ref.transpose)
        self.assertTrue(ref.scipy_version and ref.numpy_version)
        reft = scipy_splu_solve(a, [18.0, 8.0, 5.0], transpose=True)
        self.assertLess(
            max(
                abs(u - v) for u, v in zip(reft.solution, (1.0, 2.0, 3.0), strict=True)
            ),
            1e-14,
        )
        for seed in range(10):
            dense = random_dense(300 + seed, 8, 14)
            m = from_dense(dense)
            b = [float((k + seed) % 5 - 2) for k in range(8)]
            mine = sparse_lu_factor(m).solve(b)
            theirs = scipy_splu_solve(m, b).solution
            self.assertLess(
                max(abs(u - v) for u, v in zip(mine, theirs, strict=True)), 1e-8
            )
            mine_t = sparse_lu_factor(m).solve_transpose(b)
            theirs_t = scipy_splu_solve(m, b, transpose=True).solution
            self.assertLess(
                max(abs(u - v) for u, v in zip(mine_t, theirs_t, strict=True)), 1e-8
            )

    def test_splu_refusal_is_ours(self) -> None:
        """SciPy's singular-matrix error is turned into the library refusal."""
        with self.assertRaises(SparseFactorizationError):
            scipy_splu_solve(from_dense([[1.0, 2.0], [2.0, 4.0]]), [1.0, 1.0])


if __name__ == "__main__":
    unittest.main()
