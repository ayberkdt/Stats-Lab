"""Tests for the smoothed-aggregation algebraic multigrid preconditioner.

Expected values come from routes that do not import the module under test: a
two-level hierarchy of the one-dimensional Laplacian worked out by hand and
recomputed in exact ``fractions.Fraction`` arithmetic (the prolongator, the
Galerkin matrix and the V-cycle, written here as dense formulas with the
triangular solves of the smoother), closed forms of the row sums of the
five-point Laplacian, an exact ``L D L'`` of the operator built column by
column, and residuals recomputed from the returned iterates. The fixtures
are the ones of the package task (symmetric positive-definite V-cycle,
iteration counts on the Poisson matrix, the constant vector, a two-level case
by hand). [EQ-LINALG-AMG-001], [EQ-LINALG-AMG-002], [EQ-LINALG-AMG-003].
"""

from __future__ import annotations

import math
import os
import random
import unittest
import warnings
from fractions import Fraction
from unittest import mock

from uncertis.numerics.linalg import (
    CSRMatrix,
    IdentityOperator,
    from_triplets,
    ic0,
    jacobi_preconditioner,
    preconditioned_cg,
    preconditioned_gmres,
    preconditioned_minres,
    preconditioner_study,
    sparse_convection_diffusion_2d,
    sparse_poisson_1d,
    sparse_poisson_2d,
    ssor,
)
from uncertis.numerics.linalg.amg import (
    MAX_COARSE_LIMIT,
    AMGPreconditioner,
    AMGSetupCost,
    amg_aggregate,
    amg_strength_of_connection,
    smoothed_aggregation_amg,
)
from uncertis.numerics.linalg.incomplete_factorization import declared_property

SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


# ---------------------------------------------------------------------------
# Independent exact tools (no uncertis code in the algorithms)
# ---------------------------------------------------------------------------


def frac_dense(matrix):
    """Return a sparse matrix as a dense list of lists of ``Fraction``."""
    rows, columns = matrix.shape
    out = [[Fraction(0)] * columns for _ in range(rows)]
    ptr, ind, val = matrix.indptr, matrix.indices, matrix.data
    for i in range(rows):
        for p in range(ptr[i], ptr[i + 1]):
            out[i][ind[p]] = Fraction(val[p])
    return out


def frac_matmul(a, b):
    """Return the product of two dense ``Fraction`` matrices."""
    inner = len(b)
    return [
        [
            sum((row[k] * b[k][j] for k in range(inner)), Fraction(0))
            for j in range(len(b[0]))
        ]
        for row in a
    ]


def frac_t(a):
    """Return the transpose of a dense matrix."""
    return [list(col) for col in zip(*a, strict=True)]


def frac_matvec(a, x):
    """Return ``A x`` for a dense ``Fraction`` matrix."""
    return [
        sum((v * xi for v, xi in zip(row, x, strict=True)), Fraction(0)) for row in a
    ]


def frac_solve(a, b):
    """Solve ``A x = b`` by Gauss-Jordan elimination without pivoting."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for k in range(n):
        pivot = m[k][k]
        m[k] = [v / pivot for v in m[k]]
        for i in range(n):
            if i != k and m[i][k] != 0:
                factor = m[i][k]
                m[i] = [vi - factor * vk for vi, vk in zip(m[i], m[k], strict=True)]
    return [m[i][n] for i in range(n)]


def poisson_1d_rows(n):
    """Return ``tridiag(-1, 2, -1)`` as exact rows."""
    return [
        [
            Fraction(2) if i == j else Fraction(-1) if abs(i - j) == 1 else Fraction(0)
            for j in range(n)
        ]
        for i in range(n)
    ]


def ldl_pivots(matrix):
    """Return the pivots of the exact ``L D L'`` of a symmetric matrix."""
    n = len(matrix)
    m = [list(r) for r in matrix]
    pivots = []
    for k in range(n):
        d = m[k][k]
        pivots.append(d)
        if d == 0:
            return pivots
        for i in range(k + 1, n):
            factor = m[i][k] / d
            for j in range(k + 1, n):
                m[i][j] -= factor * m[k][j]
    return pivots


def inner(u, v):
    """Return the Euclidean inner product with a compensated sum."""
    return math.fsum(a * b for a, b in zip(u, v, strict=True))


def rel_residual(matrix, x, b):
    """Return ``||b - A x|| / ||b||`` from the iterate."""
    ax = matrix.matvec(x)
    num = math.sqrt(math.fsum((bi - ai) ** 2 for bi, ai in zip(b, ax, strict=True)))
    return num / math.sqrt(math.fsum(bi * bi for bi in b))


def counted_cycle(amg, b):
    """Walk one V-cycle on the stored matrices and count multiplications.

    Written here from the definition of the cycle (forward sweeps, residual,
    restriction, coarse solve, prolongation, backward sweeps); the count is
    one per stored entry of a sweep, one per row for the reciprocal diagonal,
    one per stored entry of the residual, restriction and prolongation, and
    ``n_c (n_c + 1)`` for the dense coarse solves (or the same walk with one
    forward and one backward sweep when the coarsest level is smoothed).
    """
    count = 0

    def csr_rows(m):
        return [
            [(m.indices[q], m.data[q]) for q in range(m.indptr[i], m.indptr[i + 1])]
            for i in range(m.shape[0])
        ]

    def sweep(rows, x, rhs, order):
        nonlocal count
        for i in order:
            t = rhs[i]
            for j, v in rows[i]:
                t -= v * x[j]
                count += 1
            diag = next(v for j, v in rows[i] if j == i)
            x[i] += t / diag
            count += 1

    def solve(level, rhs):
        nonlocal count
        rows = csr_rows(amg.operator_at(level))
        n = len(rows)
        x = [0.0] * n
        if level == len(amg.levels) - 1:
            if amg.coarse_solver == "dense_cholesky":
                dense = frac_dense(amg.operator_at(level))
                count += n * (n + 1)
                return [float(v) for v in frac_solve(dense, [Fraction(v) for v in rhs])]
            sweep(rows, x, rhs, range(n))
            sweep(rows, x, rhs, range(n - 1, -1, -1))
            return x
        p_rows = csr_rows(amg.prolongator_at(level))
        for _ in range(amg.sweeps):
            sweep(rows, x, rhs, range(n))
        res = list(rhs)
        for i in range(n):
            for j, v in rows[i]:
                res[i] -= v * x[j]
                count += 1
        coarse = [0.0] * amg.operator_at(level + 1).shape[0]
        for i in range(n):
            for c, v in p_rows[i]:
                coarse[c] += v * res[i]
                count += 1
        e = solve(level + 1, coarse)
        for i in range(n):
            for c, v in p_rows[i]:
                x[i] += v * e[c]
                count += 1
        for _ in range(amg.sweeps):
            sweep(rows, x, rhs, range(n - 1, -1, -1))
        return x

    result = solve(0, list(b))
    return count, result


def graph_laplacian(seed, n, p, shift):
    """Return a weighted graph Laplacian plus a positive diagonal, as CSR.

    Edges are independent with probability ``p`` and weights uniform on
    ``(0.01, 2)``; the diagonal gets ``shift`` and ``0.3`` more at every
    ninth node. A symmetric positive-definite M-matrix with positive row sums.
    """
    rng = random.Random(seed)
    dense = {}
    diag = [shift + (0.3 if i % 9 == 0 else 0.0) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                w = rng.uniform(0.01, 2.0)
                dense[(i, j)] = dense[(j, i)] = -w
                diag[i] += w
                diag[j] += w
    triplets = [(i, i, diag[i]) for i in range(n)]
    triplets += [(i, j, v) for (i, j), v in dense.items()]
    return from_triplets((n, n), triplets).to_csr()


def random_vector(rng, n):
    """Return a vector of independent uniform entries in ``(-1, 1)``."""
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


# ---------------------------------------------------------------------------
# A two-level case worked out by hand
# ---------------------------------------------------------------------------


class TwoLevelByHandTests(unittest.TestCase):
    """The 1D Laplacian with six unknowns, coarsened once (fixture: two-level case).

    By hand: every neighbour is strong (``1 >= 0.08 * 2``); the greedy rule
    gives the aggregates ``{0, 1}`` (root 0) and ``{2, 3, 4, 5}`` (root 3
    takes 2 and 4, node 5 joins its strong neighbour 4). The rows of ``A``
    have absolute sum over diagonal at most 2, so ``omega = 4 / (3 * 2) =
    2/3`` and ``P = P0 - (1/3) A P0`` with the columns
    ``(2/3, 2/3, 1/3, 0, 0, 0)`` and ``(0, 1/3, 2/3, 1, 1, 2/3)``;
    ``P' A P = [[2/3, -2/9], [-2/9, 8/9]]``.
    """

    AGGREGATES = (0, 0, 1, 1, 1, 1)
    P_HAND = (
        (Fraction(2, 3), Fraction(0)),
        (Fraction(2, 3), Fraction(1, 3)),
        (Fraction(1, 3), Fraction(2, 3)),
        (Fraction(0), Fraction(1)),
        (Fraction(0), Fraction(1)),
        (Fraction(0), Fraction(2, 3)),
    )
    AC_HAND = ((Fraction(2, 3), Fraction(-2, 9)), (Fraction(-2, 9), Fraction(8, 9)))

    @classmethod
    def setUpClass(cls):
        """Build the hierarchy once."""
        cls.matrix = sparse_poisson_1d(6)
        cls.amg = smoothed_aggregation_amg(cls.matrix, max_coarse_size=2)

    def test_strength_and_aggregates_by_hand(self):
        """The strong neighbours and the aggregates are the hand-derived ones."""
        strong = amg_strength_of_connection(self.matrix)
        self.assertEqual(strong, ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (4,)))
        self.assertEqual(amg_aggregate(self.matrix, strong), self.AGGREGATES)
        self.assertEqual(amg_aggregate(self.matrix), self.AGGREGATES)

    def test_hierarchy_shape(self):
        """Two levels, a dense coarsest solve of order 2 and omega = 2/3."""
        amg = self.amg
        self.assertEqual([lv.size for lv in amg.levels], [6, 2])
        self.assertEqual(amg.coarse_solver, "dense_cholesky")
        self.assertEqual(amg.coarsest_size, 2)
        self.assertAlmostEqual(amg.levels[0].omega, 2.0 / 3.0, places=15)
        self.assertEqual(amg.levels[0].spectral_bound, 2.0)
        self.assertEqual(amg.levels[0].unsmoothed_rows, 0)

    def test_prolongator_and_galerkin_match_the_hand_values(self):
        """``P`` and ``P' A P`` equal the hand values, and a Fraction recomputation."""
        p = frac_dense(self.amg.prolongator_at(0))
        for i in range(6):
            for c in range(2):
                self.assertAlmostEqual(
                    float(p[i][c]), float(self.P_HAND[i][c]), places=15
                )
        ac = frac_dense(self.amg.operator_at(1))
        for c in range(2):
            for d in range(2):
                self.assertAlmostEqual(
                    float(ac[c][d]), float(self.AC_HAND[c][d]), places=15
                )
        # The same product from the exact formulas (independent of the module).
        a = poisson_1d_rows(6)
        p0 = [
            [Fraction(int(self.AGGREGATES[i] == c)) for c in range(2)] for i in range(6)
        ]
        ap0 = frac_matmul(a, p0)
        omega = Fraction(2, 3)
        exact_p = [
            [p0[i][c] - omega / a[i][i] * ap0[i][c] for c in range(2)] for i in range(6)
        ]
        self.assertEqual(exact_p, [list(r) for r in self.P_HAND])
        self.assertEqual(
            frac_matmul(frac_t(exact_p), frac_matmul(a, exact_p)),
            [list(r) for r in self.AC_HAND],
        )

    def test_v_cycle_equals_the_exact_two_level_formula(self):
        """One V-cycle equals ``x3`` of the dense Fraction two-level formula."""
        a = poisson_1d_rows(6)
        n = 6
        lower = [
            [a[i][j] if j <= i else Fraction(0) for j in range(n)] for i in range(n)
        ]
        upper = [
            [a[i][j] if j >= i else Fraction(0) for j in range(n)] for i in range(n)
        ]
        p = [list(r) for r in self.P_HAND]
        ac = [list(r) for r in self.AC_HAND]
        rng = random.Random(7)
        for _ in range(3):
            b = [Fraction(rng.randint(-9, 9), rng.randint(1, 5)) for _ in range(n)]
            x1 = frac_solve(lower, b)
            r1 = [bi - ai for bi, ai in zip(b, frac_matvec(a, x1), strict=True)]
            e = frac_solve(ac, frac_matvec(frac_t(p), r1))
            x2 = [xi + pi for xi, pi in zip(x1, frac_matvec(p, e), strict=True)]
            r2 = [bi - ai for bi, ai in zip(b, frac_matvec(a, x2), strict=True)]
            x3 = [xi + di for xi, di in zip(x2, frac_solve(upper, r2), strict=True)]
            got = self.amg.matvec([float(v) for v in b])
            for g, e3 in zip(got, x3, strict=True):
                self.assertAlmostEqual(
                    g, float(e3), delta=1e-13 * (1.0 + abs(float(e3)))
                )

    def test_application_cost_by_hand(self):
        """One cycle costs 82 multiplications, counted by hand.

        Sweeps: 2 * (16 stored entries + 6 reciprocal multiplications) = 44;
        residual: 16; restriction and prolongation: 8 + 8 = 16; dense coarse
        solves of order 2: 2 * (1 multiplication + 2 divisions) * ... = 6.
        """
        self.assertEqual(self.amg.setup_cost.apply_multiply_adds, 44 + 16 + 16 + 6)
        self.assertEqual(self.amg.operator_at(0).nnz, 16)
        self.assertEqual(self.amg.prolongator_at(0).nnz, 8)


# ---------------------------------------------------------------------------
# Symmetric and positive definite
# ---------------------------------------------------------------------------


class SymmetricPositiveDefiniteTests(unittest.TestCase):
    """The V-cycle is a symmetric positive-definite operator (fixture)."""

    def check_operator(self, amg, trials=40, seed=11):
        """Check ``<u, M v> = <M u, v>`` and ``<v, M v> > 0`` on random vectors."""
        n = amg.shape[0]
        rng = random.Random(seed)
        for _ in range(trials):
            u, v = random_vector(rng, n), random_vector(rng, n)
            left = inner(u, amg.matvec(v))
            right = inner(amg.matvec(u), v)
            scale = math.sqrt(inner(u, u) * inner(v, v))
            self.assertLess(abs(left - right), 1e-12 * scale)
            self.assertGreater(inner(v, amg.matvec(v)), 0.0)

    def test_multilevel_two_dimensional(self):
        """Three levels on the 16 x 16 grid."""
        amg = smoothed_aggregation_amg(sparse_poisson_2d(16), max_coarse_size=20)
        self.assertGreaterEqual(len(amg.levels), 3)
        self.check_operator(amg)

    def test_more_sweeps_and_unsmoothed_prolongator(self):
        """Two sweeps per side, and the tentative prolongator, stay SPD."""
        a = sparse_poisson_2d(12)
        self.check_operator(smoothed_aggregation_amg(a, sweeps=2, max_coarse_size=10))
        self.check_operator(
            smoothed_aggregation_amg(a, smooth_prolongator=False, max_coarse_size=10)
        )

    def test_gauss_seidel_coarsest_level(self):
        """With the hierarchy cut at two levels the coarsest solve is smoothed."""
        with self.assertWarns(RuntimeWarning):
            amg = smoothed_aggregation_amg(
                sparse_poisson_2d(20), max_levels=2, max_coarse_size=10
            )
        self.assertTrue(amg.stalled)
        self.assertEqual(amg.coarse_solver, "symmetric_gauss_seidel")
        self.assertGreater(amg.coarsest_size, 10)
        self.check_operator(amg)

    def test_exact_ldl_pivots_are_positive(self):
        """The dense operator of the 6 x 6 grid has positive exact LDL' pivots."""
        amg = smoothed_aggregation_amg(sparse_poisson_2d(6), max_coarse_size=6)
        self.assertGreaterEqual(len(amg.levels), 2)
        n = 36
        columns = []
        for k in range(n):
            e = [0.0] * n
            e[k] = 1.0
            columns.append(amg.matvec(e))
        dense = [[Fraction(columns[j][i]) for j in range(n)] for i in range(n)]
        worst = max(abs(dense[i][j] - dense[j][i]) for i in range(n) for j in range(n))
        self.assertLess(float(worst), 1e-14)
        sym = [[(dense[i][j] + dense[j][i]) / 2 for j in range(n)] for i in range(n)]
        pivots = ldl_pivots(sym)
        self.assertEqual(len(pivots), n)
        self.assertTrue(all(d > 0 for d in pivots))

    def test_operator_is_below_the_inverse_of_a(self):
        """``w' M^-1 w <= w' A^-1 w`` for ``w = A v`` (that is, ``B A <= I``).

        The V-cycle operator ``B`` satisfies ``B <= A^-1`` (derived in the
        ADR), so ``<A v, B A v> <= <v, A v>`` for every ``v``.
        """
        a = sparse_poisson_2d(16)
        amg = smoothed_aggregation_amg(a, max_coarse_size=20)
        rng = random.Random(3)
        n = a.shape[0]
        for _ in range(20):
            v = random_vector(rng, n)
            w = a.matvec(v)
            self.assertLessEqual(inner(w, amg.matvec(w)), inner(v, w) * (1.0 + 1e-10))


# ---------------------------------------------------------------------------
# Prolongator and aggregates
# ---------------------------------------------------------------------------


class ProlongatorTests(unittest.TestCase):
    """The prolongator reproduces the constant vector where the row sum is zero."""

    def test_constant_vector_on_the_interior(self):
        """``(P 1)_i = 1`` for the interior nodes of the five-point Laplacian."""
        m = 16
        a = sparse_poisson_2d(m)
        amg = smoothed_aggregation_amg(a, max_coarse_size=20)
        p = amg.prolongator_at(0)
        ones = p.matvec([1.0] * p.shape[1])
        omega = Fraction(2, 3)  # bound 2 (interior rows: (4 + 4) / 4)
        for iy in range(m):
            for ix in range(m):
                row = ix + m * iy
                edges = (ix in (0, m - 1)) + (iy in (0, m - 1))
                # Row sum of A is the number of missing neighbours, filtered
                # diagonal is 4: (P 1)_i = 1 - omega * rowsum / 4.
                expected = 1 - omega * edges / 4
                self.assertAlmostEqual(ones[row], float(expected), places=14)

    def test_unsmoothed_prolongator_is_the_partition(self):
        """With ``smooth_prolongator=False`` every row has the single entry 1."""
        a = sparse_poisson_2d(10)
        amg = smoothed_aggregation_amg(a, smooth_prolongator=False, max_coarse_size=10)
        p = amg.prolongator_at(0)
        self.assertEqual(p.nnz, a.shape[0])
        self.assertEqual(set(p.data), {1.0})
        self.assertIsNone(amg.levels[0].omega)
        agg = amg_aggregate(a)
        self.assertEqual(p.indices, agg)

    def test_aggregates_partition_connected_groups(self):
        """Every aggregate is non-empty and connected in the strong graph."""
        a = sparse_poisson_2d(14)
        strong = amg_strength_of_connection(a)
        agg = amg_aggregate(a, strong)
        count = max(agg) + 1
        self.assertEqual(set(agg), set(range(count)))
        for c in range(count):
            members = {i for i, g in enumerate(agg) if g == c}
            seen = {min(members)}
            frontier = [min(members)]
            while frontier:
                node = frontier.pop()
                for j in strong[node]:
                    if j in members and j not in seen:
                        seen.add(j)
                        frontier.append(j)
            self.assertEqual(seen, members)

    def test_isolated_node_is_a_singleton_and_unsmoothed(self):
        """A decoupled node forms its own aggregate with an unsmoothed row."""
        triplets = [(i, i, 2.0) for i in range(8)]
        triplets += [(i, i + 1, -1.0) for i in range(6)] + [
            (i + 1, i, -1.0) for i in range(6)
        ]
        a = from_triplets((8, 8), triplets).to_csr()  # node 7 has no neighbour
        strong = amg_strength_of_connection(a)
        self.assertEqual(strong[7], ())
        agg = amg_aggregate(a, strong)
        self.assertEqual(sum(1 for g in agg if g == agg[7]), 1)
        amg = smoothed_aggregation_amg(a, max_coarse_size=2)
        self.assertEqual(amg.levels[0].unsmoothed_rows, 1)
        p = amg.prolongator_at(0)
        row7 = [(p.indices[q], p.data[q]) for q in range(p.indptr[7], p.indptr[8])]
        self.assertEqual(row7, [(agg[7], 1.0)])

    def test_threshold_removes_weak_connections(self):
        """A weak coupling is not strong and is lumped onto the diagonal."""
        # Two strongly coupled pairs joined by a weak entry of 0.01.
        entries = {
            (0, 0): 2.0,
            (1, 1): 2.0,
            (2, 2): 2.0,
            (3, 3): 2.0,
            (0, 1): -1.0,
            (1, 0): -1.0,
            (2, 3): -1.0,
            (3, 2): -1.0,
            (1, 2): -0.01,
            (2, 1): -0.01,
        }
        a = from_triplets((4, 4), [(i, j, v) for (i, j), v in entries.items()]).to_csr()
        strong = amg_strength_of_connection(a, 0.08)
        self.assertEqual(strong, ((1,), (0,), (3,), (2,)))
        self.assertEqual(amg_aggregate(a, strong), (0, 0, 1, 1))
        everything = amg_strength_of_connection(a, 0.0)
        self.assertEqual(everything[1], (0, 2))
        amg = smoothed_aggregation_amg(a, max_coarse_size=2)
        # The filtered diagonal of row 1 is 2 - 0.01; rho = 1 + 1/(2-0.01) at most.
        d1 = 2.0 - 0.01
        bound = (1.0 + d1) / d1
        self.assertAlmostEqual(amg.levels[0].spectral_bound, bound, places=14)

    def test_galerkin_product_and_cost_counts(self):
        """``A_1 = P' A P`` against Fractions; the Galerkin multiply-add count."""
        a = sparse_poisson_2d(6)
        amg = smoothed_aggregation_amg(a, max_coarse_size=12)
        p = frac_dense(amg.prolongator_at(0))
        exact = frac_matmul(frac_t(p), frac_matmul(frac_dense(a), p))
        got = frac_dense(amg.operator_at(1))
        for i, row in enumerate(exact):
            for j, v in enumerate(row):
                self.assertAlmostEqual(float(got[i][j]), float(v), delta=1e-13)
        # Independent count: sum over stored (i, k) of A of nnz(P row k), then
        # sum over stored (i, c) of P of nnz(row i of A P).
        pm = amg.prolongator_at(0)
        pcount = [pm.indptr[k + 1] - pm.indptr[k] for k in range(pm.shape[0])]
        first = 0
        ap_nnz = []
        for i in range(a.shape[0]):
            cols = set()
            for q in range(a.indptr[i], a.indptr[i + 1]):
                k = a.indices[q]
                first += pcount[k]
                cols.update(pm.indices[pm.indptr[k] : pm.indptr[k + 1]])
            ap_nnz.append(len(cols))
        second = sum(ap_nnz[i] * pcount[i] for i in range(a.shape[0]))
        self.assertEqual(amg.levels[0].galerkin_multiply_adds, first + second)


# ---------------------------------------------------------------------------
# Krylov integration and iteration counts
# ---------------------------------------------------------------------------


def cg_iterations(matrix, preconditioner, tolerance=1e-8):
    """Run preconditioned CG on ``b = 1`` and return the result and residual."""
    b = [1.0] * matrix.shape[0]
    result = preconditioned_cg(matrix, b, preconditioner, tolerance=tolerance)
    return result, rel_residual(matrix, result.solution, b)


class IterationCountTests(unittest.TestCase):
    """CG iteration counts on the 2D Poisson matrix (fixture)."""

    def test_amg_counts_grow_far_less_than_jacobi(self):
        """AMG-CG at 32^2, 64^2, 128^2 against Jacobi-CG at 32^2 and 64^2."""
        amg_counts = {}
        for m in (32, 64, 128):
            a = sparse_poisson_2d(m)
            amg = smoothed_aggregation_amg(a)
            result, residual = cg_iterations(a, amg)
            self.assertTrue(result.converged)
            self.assertLess(residual, 1e-7)
            self.assertGreater(amg.applications, 0)
            amg_counts[m] = result.iterations
        jacobi_counts = {}
        for m in (32, 64):
            a = sparse_poisson_2d(m)
            result, residual = cg_iterations(a, jacobi_preconditioner(a.diagonal()))
            self.assertTrue(result.converged)
            self.assertLess(residual, 1e-7)
            jacobi_counts[m] = result.iterations
        # The AMG counts are nearly flat (reference run: 11, 12, 12) ...
        self.assertLessEqual(amg_counts[128], 1.5 * amg_counts[32])
        self.assertLessEqual(amg_counts[64], 1.5 * amg_counts[32])
        # ... Jacobi's grow with the mesh (reference run: 59, 119) ...
        self.assertGreaterEqual(jacobi_counts[64], 1.6 * jacobi_counts[32])
        # ... and AMG needs a small fraction of them (reference: 0.1).
        self.assertLessEqual(amg_counts[64], 0.25 * jacobi_counts[64])
        self.assertLessEqual(amg_counts[32], 0.35 * jacobi_counts[32])

    def test_smoothing_the_prolongator_helps(self):
        """Plain aggregation needs more CG iterations than smoothed aggregation."""
        a = sparse_poisson_2d(32)
        smooth, _ = cg_iterations(a, smoothed_aggregation_amg(a))
        plain, _ = cg_iterations(
            a, smoothed_aggregation_amg(a, smooth_prolongator=False)
        )
        self.assertTrue(plain.converged)
        self.assertGreater(plain.iterations, smooth.iterations)

    def test_minres_gmres_and_the_study_accept_it(self):
        """MINRES, GMRES and ``preconditioner_study`` use the declared SPD operator."""
        a = sparse_poisson_2d(16)
        amg = smoothed_aggregation_amg(a, max_coarse_size=20)
        b = [1.0] * a.shape[0]
        mr = preconditioned_minres(a, b, amg, tolerance=1e-8)
        self.assertTrue(mr.converged)
        self.assertLess(rel_residual(a, mr.solution, b), 1e-7)
        gm = preconditioned_gmres(a, b, amg, tolerance=1e-8)
        self.assertTrue(gm.converged)
        rows = preconditioner_study(
            a,
            b,
            [("jacobi", jacobi_preconditioner(a.diagonal())), ("amg", amg)],
            methods=("cg",),
        )
        by_label = {r.preconditioner: r for r in rows}
        self.assertEqual(by_label["amg"].declared, "spd")
        self.assertTrue(by_label["amg"].converged)
        self.assertLess(by_label["amg"].iterations, by_label["jacobi"].iterations)
        self.assertLess(by_label["amg"].relative_residual, 1e-7)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_table_with_incomplete_factorizations_at_128(self):
        """Slow tier: Jacobi, IC(0), SSOR, AMG at 128^2 (run: 239, 100, 118, 12)."""
        a = sparse_poisson_2d(128)
        counts = {}
        for name, make in (
            ("jacobi", lambda: jacobi_preconditioner(a.diagonal())),
            ("ic0", lambda: ic0(a)),
            ("ssor", lambda: ssor(a, omega=1.0)),
            ("amg", lambda: smoothed_aggregation_amg(a)),
        ):
            result, residual = cg_iterations(a, make())
            self.assertTrue(result.converged, name)
            self.assertLess(residual, 1e-7)
            counts[name] = result.iterations
        self.assertLessEqual(counts["amg"], 0.2 * counts["ic0"])
        self.assertLessEqual(counts["amg"], 0.2 * counts["ssor"])
        self.assertLessEqual(counts["amg"], 0.1 * counts["jacobi"])
        self.assertGreaterEqual(counts["jacobi"], 3.0 * 59)


# ---------------------------------------------------------------------------
# Declared property, counters, setup cost, dense matrices
# ---------------------------------------------------------------------------


class ConventionTests(unittest.TestCase):
    """The conventions of the incomplete factorizations."""

    @classmethod
    def setUpClass(cls):
        """Build one hierarchy."""
        cls.matrix = sparse_poisson_2d(12)
        cls.amg = smoothed_aggregation_amg(cls.matrix, max_coarse_size=12)

    def test_declared_property_and_counters(self):
        """The property is ``spd``; ``matvec`` and ``rmatvec`` are counted apart."""
        amg = smoothed_aggregation_amg(self.matrix, max_coarse_size=12)
        self.assertEqual(amg.declared_property, "spd")
        self.assertEqual(declared_property(amg), "spd")
        self.assertEqual((amg.applications, amg.transpose_applications), (0, 0))
        v = [float(i % 5) - 2.0 for i in range(144)]
        first = amg.matvec(v)
        self.assertEqual((amg.applications, amg.transpose_applications), (1, 0))
        second = amg.rmatvec(v)
        self.assertEqual((amg.applications, amg.transpose_applications), (1, 1))
        self.assertEqual(first, second)
        self.assertEqual(amg.shape, (144, 144))

    def test_setup_cost_record(self):
        """Stored entries, complexities and the application count are consistent."""
        amg = self.amg
        cost = amg.setup_cost
        self.assertIsInstance(cost, AMGSetupCost)
        sizes = [amg.operator_at(i).shape[0] for i in range(len(amg.levels))]
        nnzs = [amg.operator_at(i).nnz for i in range(len(amg.levels))]
        p_nnzs = [amg.prolongator_at(i).nnz for i in range(len(amg.levels) - 1)]
        self.assertEqual(cost.levels, len(amg.levels))
        self.assertEqual(cost.stored_entries, sum(nnzs) + sum(p_nnzs))
        self.assertAlmostEqual(cost.operator_complexity, sum(nnzs) / nnzs[0], places=14)
        self.assertAlmostEqual(cost.grid_complexity, sum(sizes) / sizes[0], places=14)
        # Independent count: walk one cycle on the stored matrices.
        counted, vector = counted_cycle(amg, [1.0] * sizes[0])
        self.assertEqual(cost.apply_multiply_adds, counted)
        reference = amg.matvec([1.0] * sizes[0])
        for g, e in zip(reference, vector, strict=True):
            self.assertAlmostEqual(g, e, places=12)
        self.assertEqual(cost.attempts, 1)
        self.assertGreater(cost.multiply_adds, 0)
        self.assertGreaterEqual(cost.square_roots, sizes[-1])
        self.assertEqual(
            cost.multiply_adds
            >= sum(lv.galerkin_multiply_adds for lv in amg.levels)
            + (sizes[-1] - 1) * sizes[-1] * (sizes[-1] + 1) // 6,
            True,
        )
        self.assertEqual(cost.divisions >= sizes[-1] * (sizes[-1] - 1) // 2, True)

    def test_sweeps_enter_the_application_cost(self):
        """Two sweeps cost ``2 (nnz(A) + n)`` more per level than one."""
        one = smoothed_aggregation_amg(self.matrix, max_coarse_size=12)
        two = smoothed_aggregation_amg(self.matrix, max_coarse_size=12, sweeps=2)
        extra = sum(
            2 * (one.operator_at(i).nnz + one.operator_at(i).shape[0])
            for i in range(len(one.levels) - 1)
        )
        self.assertEqual(
            two.setup_cost.apply_multiply_adds - one.setup_cost.apply_multiply_adds,
            extra,
        )

    def test_dense_only_on_the_coarsest_level(self):
        """The only dense factorization has the order of the coarsest matrix."""
        a = sparse_poisson_2d(64)
        recorded = []
        import uncertis.numerics.linalg.amg as module

        original = module.cholesky

        def spy(matrix, **kwargs):
            recorded.append(len(matrix))
            return original(matrix, **kwargs)

        with (
            mock.patch.object(module, "cholesky", spy),
            mock.patch.object(
                CSRMatrix, "to_dense", side_effect=AssertionError("dense")
            ),
        ):
            amg = smoothed_aggregation_amg(a, max_coarse_size=50)
            amg.matvec([1.0] * a.shape[0])
        self.assertEqual(recorded, [amg.coarsest_size])
        self.assertLessEqual(amg.coarsest_size, 50)
        self.assertLess(amg.coarsest_size, a.shape[0] // 10)

    def test_limits_and_stalled_coarsening(self):
        """A diagonal matrix does not coarsen: no dense matrix is formed."""
        n = 150
        d = [1.0 + (i % 7) for i in range(n)]
        a = from_triplets((n, n), [(i, i, d[i]) for i in range(n)]).to_csr()
        with (
            mock.patch(
                "uncertis.numerics.linalg.amg.cholesky", side_effect=AssertionError
            ),
            self.assertWarns(RuntimeWarning),
        ):
            amg = smoothed_aggregation_amg(a, max_coarse_size=100)
        self.assertEqual(len(amg.levels), 1)
        self.assertEqual(amg.coarse_solver, "symmetric_gauss_seidel")
        r = [float(i) - 70.0 for i in range(n)]
        got = amg.matvec(r)
        for g, ri, di in zip(got, r, d, strict=True):
            self.assertAlmostEqual(g, ri / di, places=13)
        with self.assertRaises(ValueError):
            smoothed_aggregation_amg(a, max_coarse_size=MAX_COARSE_LIMIT + 1)


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class RefusalTests(unittest.TestCase):
    """Invalid input is refused with a clear error."""

    def test_nonsymmetric_matrix(self):
        """A convection-diffusion matrix is refused."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            smoothed_aggregation_amg(sparse_convection_diffusion_2d(6, convection=1.0))

    def test_bad_diagonal_and_shape(self):
        """A non-positive diagonal, a non-square or non-sparse input is refused."""
        a = from_triplets((2, 2), [(0, 0, 1.0), (1, 1, -1.0)]).to_csr()
        with self.assertRaisesRegex(ValueError, "positive"):
            smoothed_aggregation_amg(a)
        with self.assertRaises(ValueError):
            smoothed_aggregation_amg(from_triplets((2, 3), [(0, 0, 1.0)]).to_csr())
        with self.assertRaises(TypeError):
            smoothed_aggregation_amg([[1.0]])

    def test_parameters(self):
        """Out-of-range parameters are refused."""
        a = sparse_poisson_1d(10)
        for options in (
            {"strength_threshold": 1.0},
            {"strength_threshold": -0.1},
            {"sweeps": 0},
            {"max_levels": 0},
            {"max_coarse_size": 0},
            {"omega": 0.0},
            {"drop_tolerance": -1.0},
        ):
            with self.assertRaises(ValueError, msg=str(options)):
                smoothed_aggregation_amg(a, **options)
        with self.assertRaises(TypeError):
            smoothed_aggregation_amg(a, sweeps=1.5)
        with self.assertRaises(TypeError):
            smoothed_aggregation_amg(a, smooth_prolongator=1)

    def test_indefinite_coarsest_matrix(self):
        """A symmetric indefinite matrix with a positive diagonal fails at Cholesky."""
        a = from_triplets(
            (2, 2), [(0, 0, 1.0), (1, 1, 1.0), (0, 1, 5.0), (1, 0, 5.0)]
        ).to_csr()
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            smoothed_aggregation_amg(a)

    def test_symmetry_tolerance_symmetrizes(self):
        """A matrix symmetric within the tolerance is replaced by its average."""
        n = 30
        triplets = [(i, i, 2.0) for i in range(n)]
        triplets += [(i, i + 1, -1.0) for i in range(n - 1)]
        triplets += [(i + 1, i, -1.0 - 1e-9) for i in range(n - 1)]
        a = from_triplets((n, n), triplets).to_csr()
        with self.assertRaises(ValueError):
            smoothed_aggregation_amg(a, max_coarse_size=5)
        amg = smoothed_aggregation_amg(a, max_coarse_size=5, symmetry_tolerance=1e-6)
        self.assertTrue(amg.symmetrized)
        fine = amg.operator_at(0)
        self.assertEqual(fine.symmetry_report().max_asymmetry, 0.0)
        rng = random.Random(5)
        u, v = random_vector(rng, n), random_vector(rng, n)
        self.assertAlmostEqual(
            inner(u, amg.matvec(v)), inner(amg.matvec(u), v), places=13
        )

    def test_csc_input_and_exact_symmetry_flag(self):
        """A CSC matrix is accepted; an exactly symmetric one is not 'symmetrized'."""
        a = sparse_poisson_2d(8)
        amg = smoothed_aggregation_amg(a.to_csc(), max_coarse_size=10)
        self.assertFalse(amg.symmetrized)
        self.assertIsInstance(amg, AMGPreconditioner)
        self.assertNotIsInstance(amg, IdentityOperator)

    def test_operator_and_prolongator_level_bounds(self):
        """A level that does not exist is refused."""
        amg = smoothed_aggregation_amg(sparse_poisson_2d(8), max_coarse_size=10)
        with self.assertRaises(ValueError):
            amg.operator_at(len(amg.levels))
        with self.assertRaises(ValueError):
            amg.prolongator_at(len(amg.levels) - 1)

    def test_input_vector_is_validated(self):
        """A wrongly sized or non-finite right-hand side is refused."""
        amg = smoothed_aggregation_amg(sparse_poisson_1d(6), max_coarse_size=2)
        with self.assertRaises(ValueError):
            amg.matvec([1.0] * 5)
        with self.assertRaises(ValueError):
            amg.matvec([math.nan] + [0.0] * 5)


class ReviewFixTests(unittest.TestCase):
    """Graph Laplacians, the compensated drop, stall visibility, cost counts."""

    def test_graph_laplacian_with_negative_lumped_diagonal(self):
        """Valid SPD M-matrices whose coarse filtered diagonal is negative build."""
        a = graph_laplacian(0, 300, 0.05, 0.05)
        amg = smoothed_aggregation_amg(a, max_coarse_size=20)
        self.assertGreater(sum(lv.fallback_rows for lv in amg.levels), 0)
        SymmetricPositiveDefiniteTests.check_operator(self, amg, trials=10)
        b = [1.0] * 300
        result = preconditioned_cg(a, b, amg, tolerance=1e-8)
        self.assertTrue(result.converged)
        self.assertLess(rel_residual(a, result.solution, b), 1e-7)
        total = 0
        for seed in range(30):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # stalled levels
                small = smoothed_aggregation_amg(
                    graph_laplacian(seed, 80, 0.4, 0.05), max_coarse_size=5
                )
            total += sum(lv.fallback_rows for lv in small.levels)
        self.assertGreater(total, 0)

    def lambda_max(self, a, amg, iterations=120):
        """Largest Rayleigh quotient of ``B A`` in the ``A`` inner product."""
        rng = random.Random(1)
        x = random_vector(rng, a.shape[0])
        value = 0.0
        for _ in range(iterations):
            ax = a.matvec(x)
            y = amg.matvec(ax)
            value = inner(y, ax) / inner(x, ax)
            norm = math.sqrt(inner(y, a.matvec(y)))
            x = [v / norm for v in y]
        return value

    def test_drop_keeps_the_inverse_bound(self):
        """With the compensated drop, eigenvalues of ``B A`` stay at most 1."""
        a = sparse_poisson_2d(16)
        base = smoothed_aggregation_amg(a, max_coarse_size=20, drop_tolerance=0.0)
        for tolerance in (0.02, 0.2):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # stalled at 0.2
                amg = smoothed_aggregation_amg(
                    a, max_coarse_size=20, drop_tolerance=tolerance
                )
            self.assertLess(amg.operator_at(1).nnz, base.operator_at(1).nnz)
            self.assertLessEqual(self.lambda_max(a, amg), 1.0 + 1e-9)
        self.assertLessEqual(self.lambda_max(a, base), 1.0 + 1e-9)

    def test_stalled_fallback_is_visible(self):
        """A high threshold stalls the hierarchy: attribute and warning."""
        a = sparse_poisson_2d(32)
        for theta, levels in ((0.35, 1), (0.25, 2)):
            with self.assertWarns(RuntimeWarning):
                amg = smoothed_aggregation_amg(
                    a, strength_threshold=theta, max_coarse_size=10
                )
            self.assertTrue(amg.stalled)
            self.assertEqual(len(amg.levels), levels)
            self.assertEqual(amg.coarse_solver, "symmetric_gauss_seidel")
            self.assertGreater(amg.coarsest_size, 10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fine = smoothed_aggregation_amg(a)
        self.assertFalse(fine.stalled)

    def test_cost_counts_by_independent_tally(self):
        """Square roots and divisions of the setup against a tally from the levels."""
        a = sparse_poisson_2d(16)
        amg = smoothed_aggregation_amg(a, max_coarse_size=20, drop_tolerance=0.0)
        last = len(amg.levels) - 1
        roots = amg.coarsest_size
        divisions = amg.coarsest_size * (amg.coarsest_size - 1) // 2
        for index, level in enumerate(amg.levels):
            divisions += level.size
            if index < last:
                m = amg.operator_at(index)
                roots += sum(
                    1
                    for i in range(m.shape[0])
                    for q in range(m.indptr[i], m.indptr[i + 1])
                    if m.indices[q] != i and m.data[q] != 0.0
                )
                divisions += 2 * (level.size - level.unsmoothed_rows)
                divisions += 1 if level.spectral_bound else 0
        self.assertEqual(amg.setup_cost.square_roots, roots)
        self.assertEqual(amg.setup_cost.divisions, divisions)
        self.assertGreater(
            amg.setup_cost.multiply_adds, 2 * (roots - amg.coarsest_size)
        )

    def test_amg_aggregate_validates_the_strong_list(self):
        """An invalid neighbour list is a ValueError; the keyword is consistent."""
        a = sparse_poisson_1d(6)
        good = ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (4,))
        self.assertEqual(len(amg_aggregate(a, good)), 6)
        for bad in (
            ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (9,)),
            ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (5,)),
            ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (0,)),
            ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (-1,)),
            ((1,), (0, 2), (1, 3), (2, 4), (3, 5), (1.5,)),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                amg_aggregate(a, bad)
        self.assertEqual(amg_aggregate(a, strength_threshold=0.9), (0, 1, 2, 3, 4, 5))
        with self.assertRaises(TypeError):
            amg_aggregate(a, threshold=0.5)
        self.assertEqual(
            amg_strength_of_connection(a, strength_threshold=0.9), ((),) * 6
        )


if __name__ == "__main__":
    unittest.main()
