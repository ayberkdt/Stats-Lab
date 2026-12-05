"""Tests for the sparse Cholesky and quasi-definite LDL' of ``sparse_factorization``.

Every expected value comes from a route that does not use the module under
test: an elimination game on the graph (fill pattern, elimination tree and
flop count), an exact ``fractions.Fraction`` LDL' of a dense copy, the skyline
(envelope) closed form of the natural ordering of the five-point grid, counts
made by hand for the arrow matrices, a dense Cholesky and a brute-force
minimum-degree rule written in this file, and manufactured solutions whose
right-hand side is built exactly. [EQ-LINALG-SPCHOL-001],
[EQ-LINALG-SPCHOL-002], [EQ-LINALG-SPCHOL-003], [EQ-LINALG-SPCHOL-004].

The fixture ``MI-22`` is the manufactured saddle system of the
mathematical-infrastructure fixtures (``H = tridiag(-1, 3, -1)``, rows
``e_(2j) - e_(2j+1)``, chosen ``x`` and ``lambda``), here with a dual block
``-D2``, ``D2 = I / 2`` so that the matrix is quasi-definite.

The two-dimensional Poisson matrix with ``10^4`` unknowns is factored
symbolically in every ordering and numerically in the minimum-degree ordering
in the fast tier; its numeric factorization in the natural and the reverse
Cuthill-McKee ordering (about a minute in pure Python) is in the slow tier
(``UNCERTIS_SLOW=1``).
"""

from __future__ import annotations

import math
import os
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from unittest import mock

from linalg_helpers import no_dense_guard
from math_infra_oracles import saddle_system

from uncertis.numerics.linalg import (
    CSCMatrix,
    CSRMatrix,
    from_dense,
    from_triplets,
    sparse_poisson_1d,
    sparse_poisson_2d,
)
from uncertis.numerics.linalg import sparse as sparse_module
from uncertis.numerics.linalg.sparse_factorization import (
    SparseFactorizationError,
    elimination_tree,
    matrix_bandwidth,
    minimum_degree_ordering,
    reverse_cuthill_mckee,
    sparse_cholesky,
    sparse_ldl_quasidefinite,
    symbolic_cholesky,
)

SLOW = os.environ.get("UNCERTIS_SLOW") == "1"
ORDERINGS = ("natural", "rcm", "min_degree")

Dense = list[list[Fraction]]


# ---------------------------------------------------------------------------
# Independent oracles
# ---------------------------------------------------------------------------


def sym_csr(
    size: int, entries: dict[tuple[int, int], float], format: str = "csr"
) -> CSRMatrix | CSCMatrix:
    """Return the symmetric matrix with the given upper entries mirrored.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    triplets = []
    for (i, j), v in entries.items():
        triplets.append((i, j, v))
        if i != j:
            triplets.append((j, i, v))
    return from_triplets((size, size), triplets, format=format)  # type: ignore[arg-type]


def exact_dense(size: int, entries: dict[tuple[int, int], float]) -> Dense:
    """Return the exact dense symmetric matrix of mirrored entries.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle.

    """
    dense = [[Fraction(0)] * size for _ in range(size)]
    for (i, j), v in entries.items():
        dense[i][j] = Fraction(v)
        dense[j][i] = Fraction(v)
    return dense


def permuted(dense: Dense, perm: Sequence[int]) -> Dense:
    """Return ``B_ij = A_(p_i p_j)``.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle.

    """
    return [[dense[p][q] for q in perm] for p in perm]


def fraction_ldl(dense: Dense) -> tuple[Dense, list[Fraction]]:
    """Return the exact unit lower ``L`` and ``D`` of ``A = L D L'`` (no pivoting).

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle (exact rational arithmetic).

    """
    n = len(dense)
    low = [[Fraction(0)] * n for _ in range(n)]
    diag = [Fraction(0)] * n
    for j in range(n):
        diag[j] = dense[j][j] - sum(
            (low[j][k] ** 2 * diag[k] for k in range(j)), Fraction(0)
        )
        low[j][j] = Fraction(1)
        for i in range(j + 1, n):
            low[i][j] = (
                dense[i][j]
                - sum((low[i][k] * low[j][k] * diag[k] for k in range(j)), Fraction(0))
            ) / diag[j]
    return low, diag


def fraction_solve(dense: Dense, rhs: Sequence[Fraction]) -> list[Fraction]:
    """Solve ``A x = rhs`` exactly through the exact LDL'.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle.

    """
    low, diag = fraction_ldl(dense)
    n = len(dense)
    y = list(rhs)
    for i in range(n):
        y[i] -= sum((low[i][k] * y[k] for k in range(i)), Fraction(0))
    y = [y[i] / diag[i] for i in range(n)]
    for i in range(n - 1, -1, -1):
        y[i] -= sum((low[k][i] * y[k] for k in range(i + 1, n)), Fraction(0))
    return y


def adjacency_of(size: int, entries: dict[tuple[int, int], float]) -> list[set[int]]:
    """Return the graph of the off-diagonal nonzero entries.

    References:
        [EQ-LINALG-SPCHOL-003]. No equation is evaluated.

    """
    graph: list[set[int]] = [set() for _ in range(size)]
    for (i, j), v in entries.items():
        if i != j and v != 0:
            graph[i].add(j)
            graph[j].add(i)
    return graph


def elimination_game(graph: list[set[int]], perm: Sequence[int]) -> list[list[int]]:
    """Return the strictly lower pattern of ``L`` by eliminating nodes in order.

    Column ``k`` holds the positions of the neighbours of the ``k``-th
    eliminated node that are still present; they are joined into a clique.

    References:
        [EQ-LINALG-SPCHOL-001]. Independent oracle (the graph elimination game).

    """
    n = len(graph)
    position = {v: k for k, v in enumerate(perm)}
    work = [set(s) for s in graph]
    columns: list[list[int]] = []
    for k, v in enumerate(perm):
        higher = {u for u in work[v] if position[u] > k}
        columns.append(sorted(position[u] for u in higher))
        for u in higher:
            work[u] |= higher
            work[u].discard(u)
            work[u].discard(v)
    assert len(columns) == n
    return columns


def parents_of(columns: list[list[int]]) -> tuple[int, ...]:
    """Return the elimination tree: the first row below the diagonal, or ``-1``.

    References:
        [EQ-LINALG-SPCHOL-001]. Independent oracle (definition of the tree).

    """
    return tuple(min(c) if c else -1 for c in columns)


def pattern_flops(columns: list[list[int]]) -> tuple[int, int]:
    """Return ``(cholesky_flops, ldl_flops)`` from column counts.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle (the operation count derived
        in the ADR from the up-looking loops).

    """
    ldl = sum(len(c) ** 2 + 2 * len(c) for c in columns)
    return ldl + len(columns), ldl


def dense_cholesky(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a small float matrix.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for j in range(n):
        s = a[j][j] - sum(low[j][k] ** 2 for k in range(j))
        low[j][j] = math.sqrt(s)
        for i in range(j + 1, n):
            low[i][j] = (a[i][j] - sum(low[i][k] * low[j][k] for k in range(j))) / low[
                j
            ][j]
    return low


def brute_min_degree(graph: list[set[int]]) -> tuple[int, ...]:
    """Return the minimum-degree order by recomputing every degree each step.

    Least degree first, least index among ties; the neighbours of the
    eliminated node become a clique.

    References:
        [EQ-LINALG-SPCHOL-003]. Independent oracle (no heap, no cached degree).

    """
    work = [set(s) for s in graph]
    alive = set(range(len(graph)))
    order = []
    while alive:
        v = min(alive, key=lambda u: (len(work[u] & alive), u))
        nbrs = work[v] & alive
        order.append(v)
        alive.discard(v)
        for u in nbrs:
            work[u] |= nbrs - {u}
    return tuple(order)


def random_spd(
    rng: random.Random, size: int, density: float
) -> tuple[dict[tuple[int, int], float], CSRMatrix]:
    """Return a random strictly diagonally dominant symmetric matrix.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    entries: dict[tuple[int, int], float] = {}
    row_sum = [0.0] * size
    for i in range(size):
        for j in range(i + 1, size):
            if rng.random() < density:
                v = float(rng.randint(-4, 4))
                if v:
                    entries[(i, j)] = v
                    row_sum[i] += abs(v)
                    row_sum[j] += abs(v)
    for i in range(size):
        entries[(i, i)] = row_sum[i] + 1.0 + rng.randint(0, 3)
    matrix = sym_csr(size, entries)
    assert isinstance(matrix, CSRMatrix)
    return entries, matrix


def residual_inf(
    matrix: CSRMatrix | CSCMatrix, x: Sequence[float], b: Sequence[float]
) -> float:
    """Return ``max |b - A x|`` with the matrix's own product.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    product = matrix.matvec(x)
    return max((abs(u - v) for u, v in zip(product, b, strict=True)), default=0.0)


def lower_entries(factor: CSCMatrix) -> dict[tuple[int, int], float]:
    """Return the stored entries of a lower factor by position.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    return {(i, j): v for i, j, v in factor.to_triplets()}


# ---------------------------------------------------------------------------
# Arrow matrices (counted by hand)
# ---------------------------------------------------------------------------


def arrow(size: int, hub: int) -> tuple[dict[tuple[int, int], float], CSRMatrix]:
    """Return the arrow matrix: diagonal ``size``, hub row/column of ones.

    References:
        [EQ-LINALG-SPCHOL-002]. No equation is evaluated.

    """
    entries: dict[tuple[int, int], float] = {}
    for i in range(size):
        entries[(i, i)] = float(size)
        if i != hub:
            entries[(min(i, hub), max(i, hub))] = 1.0
    matrix = sym_csr(size, entries)
    assert isinstance(matrix, CSRMatrix)
    return entries, matrix


class ArrowTests(unittest.TestCase):
    """Elimination tree and fill of the 5 x 5 arrow matrix in both layouts."""

    def test_arrow_first_natural_order_fills_the_triangle(self) -> None:
        """Hub at index 0: hand count, tree is a chain, full lower triangle.

        ``A`` has 5 + 4 lower entries. Eliminating the hub first joins the four
        leaves, so every column is full: counts ``(4, 3, 2, 1, 0)``,
        ``nnz(L) = 15`` (fill 6) and ``sum (c^2 + 2c) = (16 + 8) + (9 + 6) +
        (4 + 4) + (1 + 2) = 50``, so ``flops = 55`` with the 5 square roots.
        """
        entries, a = arrow(5, 0)
        sym = symbolic_cholesky(a, "natural")
        self.assertEqual(sym.parent, (1, 2, 3, 4, -1))
        self.assertEqual(sym.column_counts, (4, 3, 2, 1, 0))
        self.assertEqual(sym.nnz_lower_a, 9)
        self.assertEqual(sym.nnz_factor, 15)
        self.assertEqual(sym.fill_in, 6)
        self.assertEqual(sym.flops_ldl, 16 + 8 + 9 + 6 + 4 + 4 + 1 + 2)
        self.assertEqual(sym.flops_cholesky, 55)
        self.assertEqual(elimination_tree(a), (1, 2, 3, 4, -1))
        game = elimination_game(adjacency_of(5, entries), range(5))
        self.assertEqual(parents_of(game), sym.parent)

    def test_arrow_last_natural_order_has_no_fill(self) -> None:
        """Hub at index 4: a star tree, counts (1, 1, 1, 1, 0), no fill.

        ``nnz(L) = 9 = nnz`` of the lower triangle; ``flops = 4 (1 + 2) + 5 =
        17`` (the four columns of count one cost 3 each plus 5 roots, here
        written ``sum (c^2 + 2c) + n``).
        """
        _, a = arrow(5, 4)
        sym = symbolic_cholesky(a, "natural")
        self.assertEqual(sym.parent, (4, 4, 4, 4, -1))
        self.assertEqual(sym.column_counts, (1, 1, 1, 1, 0))
        self.assertEqual(sym.nnz_factor, 9)
        self.assertEqual(sym.fill_in, 0)
        self.assertEqual(sym.flops_ldl, 12)
        self.assertEqual(sym.flops_cholesky, 17)

    def test_numeric_phase_counts_the_same_flops_and_solves(self) -> None:
        """The counted flops equal the hand count; the solve matches exact."""
        for hub, flops in ((0, 55), (4, 17)):
            entries, a = arrow(5, hub)
            f = sparse_cholesky(a, "natural")
            self.assertEqual(f.status, "converged")
            self.assertEqual(f.flops, flops)
            self.assertEqual(f.nnz, 15 if hub == 0 else 9)
            rhs = [1.0, -2.0, 3.0, 0.5, 4.0]
            exact = fraction_solve(exact_dense(5, entries), [Fraction(v) for v in rhs])
            x = f.solve(rhs)
            for got, want in zip(x, exact, strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-14)

    def test_orderings_remove_the_arrow_first_fill(self) -> None:
        """Minimum degree and RCM move the hub late and avoid all fill."""
        entries, a = arrow(5, 0)
        graph = adjacency_of(5, entries)
        md = minimum_degree_ordering(a)
        # hand: leaves 1, 2, 3 have degree 1; then 0 and 4 tie at degree 1
        self.assertEqual(md, (1, 2, 3, 0, 4))
        # hand: pseudo-peripheral start 1, Cuthill-McKee order 1, 0, 2, 3, 4
        self.assertEqual(reverse_cuthill_mckee(a), (4, 3, 2, 0, 1))
        for name in ("rcm", "min_degree"):
            sym = symbolic_cholesky(a, name)
            self.assertEqual(sym.fill_in, 0, name)
            self.assertEqual(sym.nnz_factor, 9, name)
            game = elimination_game(graph, sym.permutation)
            self.assertEqual(sum(len(c) for c in game) + 5, sym.nnz_factor)


# ---------------------------------------------------------------------------
# Exact Cholesky of a 5 x 5 sparse SPD matrix
# ---------------------------------------------------------------------------

RING = {
    (0, 0): 4.0,
    (0, 1): 1.0,
    (0, 4): 1.0,
    (1, 1): 5.0,
    (1, 2): 2.0,
    (2, 2): 6.0,
    (2, 3): 1.0,
    (3, 3): 4.0,
    (3, 4): 1.0,
    (4, 4): 3.0,
}


class ExactCholeskyTests(unittest.TestCase):
    """Cholesky of a 5 x 5 ring-shaped SPD matrix against an exact LDL'."""

    def check_against_exact(self, perm: Sequence[int], ordering: object) -> None:
        """Compare pattern, factor entries and solution with ``Fraction``."""
        a = sym_csr(5, RING)
        f = sparse_cholesky(a, ordering)  # type: ignore[arg-type]
        self.assertEqual(f.status, "converged")
        self.assertEqual(f.symbolic.permutation, tuple(perm))
        b = permuted(exact_dense(5, RING), perm)
        low, diag = fraction_ldl(b)
        self.assertTrue(all(d > 0 for d in diag))
        stored = lower_entries(f.lower())
        exact_pattern = {
            (i, j) for i in range(5) for j in range(i + 1) if low[i][j] != 0
        }
        self.assertEqual(set(stored), exact_pattern)
        for (i, j), value in stored.items():
            want = float(low[i][j]) * math.sqrt(float(diag[j]))
            self.assertAlmostEqual(value, want, delta=1e-14 * (1 + abs(want)))
        # L L' = B exactly up to the rounding of the stored floats
        for i in range(5):
            for j in range(5):
                s = sum(
                    (
                        Fraction(stored.get((i, k), 0.0))
                        * Fraction(stored.get((j, k), 0.0))
                        for k in range(5)
                    ),
                    Fraction(0),
                )
                self.assertAlmostEqual(float(s - b[i][j]), 0.0, delta=1e-14)
        rhs = [Fraction(v) for v in (1, -2, 3, 0, 5)]
        want_x = fraction_solve(exact_dense(5, RING), rhs)
        got = f.solve([float(v) for v in rhs])
        for g, w in zip(got, want_x, strict=True):
            self.assertAlmostEqual(g, float(w), delta=1e-14)

    def test_natural_order(self) -> None:
        """Natural order: the ring creates fill in column 1 and 2."""
        self.check_against_exact(range(5), "natural")

    def test_given_permutation(self) -> None:
        """An explicit permutation is used as given."""
        self.check_against_exact((4, 2, 0, 3, 1), (4, 2, 0, 3, 1))

    def test_named_orderings_agree_with_the_exact_factor(self) -> None:
        """RCM and minimum degree give the exact factor of their permutation."""
        a = sym_csr(5, RING)
        for name in ("rcm", "min_degree"):
            perm = symbolic_cholesky(a, name).permutation
            self.check_against_exact(perm, name)

    def test_solve_many_keeps_the_column_order(self) -> None:
        """``solve_many`` returns the solutions in the order of the inputs."""
        a = sym_csr(5, RING)
        f = sparse_cholesky(a, "natural")
        columns = [[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 2.0]]
        many = f.solve_many(columns)
        for column, solution in zip(columns, many, strict=True):
            self.assertEqual(solution, f.solve(column))
            self.assertLess(residual_inf(a, solution, column), 1e-14)

    def test_csc_input_gives_the_same_factor(self) -> None:
        """A CSC matrix of the same entries gives an identical factor."""
        csr = sym_csr(5, RING)
        csc = sym_csr(5, RING, "csc")
        self.assertIsInstance(csc, CSCMatrix)
        for name in ORDERINGS:
            f1, f2 = sparse_cholesky(csr, name), sparse_cholesky(csc, name)
            self.assertEqual(f1.factor_data, f2.factor_data)
            self.assertEqual(f1.symbolic.permutation, f2.symbolic.permutation)


# ---------------------------------------------------------------------------
# Symbolic phase against the elimination game, random matrices
# ---------------------------------------------------------------------------


class SymbolicTests(unittest.TestCase):
    """Pattern, tree, counts and flops against the graph elimination game."""

    def test_random_patterns_in_every_ordering(self) -> None:
        """120 random matrices, 4 orderings: tree, pattern, nnz, flops."""
        rng = random.Random(20261204)
        checked = 0
        for _ in range(30):
            size = rng.randint(1, 14)
            entries, a = random_spd(rng, size, rng.choice((0.1, 0.25, 0.5)))
            graph = adjacency_of(size, entries)
            shuffled = list(range(size))
            rng.shuffle(shuffled)
            for ordering in (*ORDERINGS, tuple(shuffled)):
                sym = symbolic_cholesky(a, ordering)
                game = elimination_game(graph, sym.permutation)
                self.assertEqual(sym.parent, parents_of(game))
                self.assertEqual(sym.column_counts, tuple(len(c) for c in game))
                flat = [r for column in game for r in column]
                self.assertEqual(sym.pattern_indices, tuple(flat))
                self.assertEqual(sym.nnz_factor, size + len(flat))
                self.assertEqual(
                    (sym.flops_cholesky, sym.flops_ldl), pattern_flops(game)
                )
                self.assertEqual(
                    sym.nnz_lower_a, size + sum(len(s) for s in graph) // 2
                )
                self.assertEqual(sym.fill_in, sym.nnz_factor - sym.nnz_lower_a)
                self.assertEqual(elimination_tree(a, sym.permutation), sym.parent)
                checked += 1
        self.assertEqual(checked, 120)

    def test_numeric_factor_matches_dense_cholesky_and_counted_flops(self) -> None:
        """Entries equal a dense Cholesky of ``P A P'``; flops are as predicted."""
        rng = random.Random(7)
        for _ in range(25):
            size = rng.randint(1, 12)
            entries, a = random_spd(rng, size, 0.3)
            for ordering in ORDERINGS:
                f = sparse_cholesky(a, ordering)
                self.assertEqual(f.status, "converged")
                perm = f.symbolic.permutation
                dense = [
                    [float(v) for v in row]
                    for row in permuted(exact_dense(size, entries), perm)
                ]
                want = dense_cholesky(dense)
                stored = lower_entries(f.lower())
                for i in range(size):
                    for j in range(i + 1):
                        self.assertAlmostEqual(
                            stored.get((i, j), 0.0), want[i][j], delta=1e-12
                        )
                self.assertEqual(f.flops, f.symbolic.flops_cholesky)
                self.assertEqual(f.nnz, len(f.factor_data))
                b = [rng.uniform(-1, 1) for _ in range(size)]
                self.assertLess(residual_inf(a, f.solve(b), b), 1e-11)

    def test_symbolic_reuse_for_new_values_and_refusal_for_new_pattern(self) -> None:
        """The same pattern reuses a symbolic object; another pattern is refused."""
        a = sym_csr(5, RING)
        scaled = sym_csr(5, {k: 2.0 * v for k, v in RING.items()})
        sym = symbolic_cholesky(a, "min_degree")
        reused = sparse_cholesky(scaled, symbolic=sym)
        fresh = sparse_cholesky(scaled, "min_degree")
        self.assertIs(reused.symbolic, sym)
        self.assertEqual(reused.factor_data, fresh.factor_data)
        other = dict(RING)
        del other[(0, 4)]
        with self.assertRaises(ValueError):
            sparse_cholesky(sym_csr(5, other), symbolic=sym)

    def test_explicit_zero_is_not_part_of_the_pattern(self) -> None:
        """A stored zero off the diagonal does not create fill."""
        triplets = [(i, i, 2.0) for i in range(3)] + [(0, 2, 0.0), (2, 0, 0.0)]
        a = from_triplets((3, 3), triplets)
        self.assertEqual(a.nnz, 5)
        sym = symbolic_cholesky(a, "natural")
        self.assertEqual(sym.nnz_factor, 3)
        self.assertEqual(sym.parent, (-1, -1, -1))


# ---------------------------------------------------------------------------
# Orderings
# ---------------------------------------------------------------------------


def bfs_depth(graph: list[set[int]], root: int) -> dict[int, int]:
    """Return the breadth-first depths from ``root`` in its component.

    References:
        [EQ-LINALG-SPCHOL-003]. Independent oracle.

    """
    depth = {root: 0}
    queue = [root]
    for v in queue:
        for u in sorted(graph[v]):
            if u not in depth:
                depth[u] = depth[v] + 1
                queue.append(u)
    return depth


class OrderingTests(unittest.TestCase):
    """Reverse Cuthill-McKee and minimum degree."""

    def test_minimum_degree_equals_a_brute_force_rule(self) -> None:
        """Heap-based order equals the order from recomputed degrees (60 graphs)."""
        rng = random.Random(99)
        for _ in range(60):
            size = rng.randint(1, 16)
            entries, a = random_spd(rng, size, rng.choice((0.1, 0.3, 0.6)))
            graph = adjacency_of(size, entries)
            self.assertEqual(minimum_degree_ordering(a), brute_min_degree(graph))

    def test_rcm_recovers_the_bandwidth_of_a_scrambled_path(self) -> None:
        """A path graph with random labels has bandwidth 1 after RCM."""
        rng = random.Random(5)
        for size in (2, 3, 10, 57):
            labels = list(range(size))
            rng.shuffle(labels)
            entries: dict[tuple[int, int], float] = {}
            for k in range(size):
                entries[(labels[k], labels[k])] = 4.0
                if k + 1 < size:
                    i, j = sorted((labels[k], labels[k + 1]))
                    entries[(i, j)] = -1.0
            a = sym_csr(size, entries)
            perm = reverse_cuthill_mckee(a)
            self.assertEqual(sorted(perm), list(range(size)))
            self.assertEqual(matrix_bandwidth(a, perm), 1 if size > 1 else 0)

    def test_rcm_is_a_reversed_breadth_first_order_per_component(self) -> None:
        """Reversed back, RCM is a breadth-first order of each component."""
        rng = random.Random(31)
        for _ in range(40):
            size = rng.randint(1, 18)
            entries, a = random_spd(rng, size, rng.choice((0.05, 0.15, 0.3)))
            graph = adjacency_of(size, entries)
            perm = reverse_cuthill_mckee(a)
            self.assertEqual(sorted(perm), list(range(size)))
            order = list(reversed(perm))
            seen: set[int] = set()
            index = 0
            while index < size:
                root = order[index]
                depth = bfs_depth(graph, root)
                comp = len(depth)
                chunk = order[index : index + comp]
                self.assertEqual(set(chunk), set(depth))
                self.assertTrue(
                    all(depth[chunk[t]] <= depth[chunk[t + 1]] for t in range(comp - 1))
                )
                self.assertFalse(seen & set(chunk))
                seen |= set(chunk)
                index += comp

    def test_rcm_bandwidth_on_the_grid(self) -> None:
        """On the 12 x 12 grid RCM does not exceed the natural bandwidth 12."""
        a = sparse_poisson_2d(12)
        self.assertEqual(matrix_bandwidth(a), 12)
        perm = reverse_cuthill_mckee(a)
        self.assertLessEqual(matrix_bandwidth(a, perm), 12)

    def test_orderings_are_deterministic_and_validated(self) -> None:
        """Repeated calls agree; a bad ordering is refused."""
        a = sparse_poisson_2d(7)
        self.assertEqual(reverse_cuthill_mckee(a), reverse_cuthill_mckee(a))
        self.assertEqual(minimum_degree_ordering(a), minimum_degree_ordering(a))
        with self.assertRaises(ValueError):
            symbolic_cholesky(a, "amd")
        with self.assertRaises(ValueError):
            symbolic_cholesky(a, (0, 0, 1))
        with self.assertRaises(TypeError):
            symbolic_cholesky(a, (0.0, 1.0))  # type: ignore[arg-type]

    def test_disconnected_graph_and_empty_matrix(self) -> None:
        """Components are numbered separately; the empty matrix gives ()."""
        entries = {(0, 0): 2.0, (1, 1): 2.0, (2, 2): 2.0, (0, 2): -1.0}
        a = sym_csr(3, entries)
        self.assertEqual(sorted(reverse_cuthill_mckee(a)), [0, 1, 2])
        empty = from_dense([])
        self.assertEqual(reverse_cuthill_mckee(empty), ())
        f = sparse_cholesky(empty)
        self.assertEqual((f.status, f.nnz, f.solve([])), ("converged", 0, []))


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------


class RefusalTests(unittest.TestCase):
    """A matrix that is not positive definite is refused, never shifted."""

    def test_indefinite_matrix_is_refused_with_the_pivot(self) -> None:
        """``[[1, 2], [2, 1]]`` has pivots 1 and 1 - 4 = -3."""
        a = sym_csr(2, {(0, 0): 1.0, (0, 1): 2.0, (1, 1): 1.0})
        f = sparse_cholesky(a, "natural")
        self.assertEqual(f.status, "singular")
        self.assertFalse(f.converged)
        self.assertEqual((f.failed_column, f.failed_index), (1, 1))
        self.assertEqual(f.failed_pivot, -3.0)
        self.assertEqual(f.nnz, 0)
        self.assertEqual(f.factor_data, ())
        with self.assertRaises(SparseFactorizationError):
            f.solve([1.0, 1.0])
        with self.assertRaises(SparseFactorizationError):
            f.lower()

    def test_semidefinite_matrix_is_not_shifted(self) -> None:
        """``[[1, 1], [1, 1]]`` has a zero pivot: refused, not regularized."""
        a = sym_csr(2, {(0, 0): 1.0, (0, 1): 1.0, (1, 1): 1.0})
        f = sparse_cholesky(a, "natural")
        self.assertEqual((f.status, f.failed_pivot), ("singular", 0.0))

    def test_neumann_poisson_is_singular(self) -> None:
        """The free-free 1-D stencil (rows sum to zero) is singular."""
        n = 8
        entries: dict[tuple[int, int], float] = {}
        for i in range(n):
            entries[(i, i)] = 1.0 if i in (0, n - 1) else 2.0
            if i + 1 < n:
                entries[(i, i + 1)] = -1.0
        f = sparse_cholesky(sym_csr(n, entries), "natural")
        self.assertEqual(f.status, "singular")
        self.assertEqual(f.failed_index, n - 1)
        self.assertEqual(sparse_cholesky(sparse_poisson_1d(n)).status, "converged")

    def test_nonpositive_diagonal_and_missing_diagonal(self) -> None:
        """A negative or absent diagonal entry is a refused pivot."""
        neg = sym_csr(2, {(0, 0): -1.0, (1, 1): 1.0})
        self.assertEqual(sparse_cholesky(neg, "natural").failed_index, 0)
        missing = from_triplets((2, 2), [(0, 0, 1.0)])
        f = sparse_cholesky(missing, "natural")
        self.assertEqual((f.status, f.failed_index), ("singular", 1))

    def test_overflow_gives_nonfinite(self) -> None:
        """A pivot that overflows is reported as nonfinite, not as success."""
        a = sym_csr(2, {(0, 0): 1e-200, (0, 1): 1e200, (1, 1): 1.0})
        f = sparse_cholesky(a, "natural")
        self.assertEqual(f.status, "nonfinite")
        self.assertFalse(f.converged)

    def test_pivot_tolerance_is_relative(self) -> None:
        """A pivot ratio of 1e-8 passes the default and fails a tolerance 1e-6."""
        a = sym_csr(2, {(0, 0): 1.0, (0, 1): 1.0, (1, 1): 1.0 + 1e-8})
        ok = sparse_cholesky(a, "natural")
        self.assertEqual(ok.status, "converged")
        self.assertLess(ok.min_pivot_ratio, 1e-7)
        strict = sparse_cholesky(a, "natural", pivot_tolerance=1e-6)
        self.assertEqual(strict.status, "singular")

    def test_structural_input_errors(self) -> None:
        """Asymmetric, rectangular and non-sparse input raise."""
        asym = from_triplets((2, 2), [(0, 0, 2.0), (1, 1, 2.0), (0, 1, 1.0)])
        with self.assertRaises(ValueError):
            sparse_cholesky(asym)
        with self.assertRaises(ValueError):
            sparse_cholesky(from_triplets((2, 3), [(0, 0, 1.0)]))
        with self.assertRaises(TypeError):
            sparse_cholesky([[1.0]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sparse_cholesky(sparse_poisson_1d(3), pivot_tolerance=1.0)

    def test_rhs_is_validated(self) -> None:
        """A wrong length or a nonfinite right-hand side is refused."""
        f = sparse_cholesky(sparse_poisson_1d(3))
        with self.assertRaises(ValueError):
            f.solve([1.0, 2.0])
        with self.assertRaises(ValueError):
            f.solve([1.0, math.nan, 0.0])


# ---------------------------------------------------------------------------
# Two-dimensional Poisson
# ---------------------------------------------------------------------------


def natural_grid_counts(nx: int) -> tuple[int, tuple[int, ...]]:
    """Return ``(nnz(L), column counts)`` of the natural five-point grid.

    The envelope (skyline) theorem for the natural order: the factor fills
    every row from its first nonzero column to the diagonal. Row ``i`` of the
    grid matrix first meets a nonzero in column ``i - nx`` (``i >= nx``) or
    ``i - 1`` (``0 < i < nx``).

    References:
        [EQ-LINALG-SPCHOL-001]. Independent oracle (skyline closed form).

    """
    n = nx * nx
    first = [0] * n
    for i in range(n):
        first[i] = i if i == 0 else (i - nx if i >= nx else i - 1)
    counts = [0] * n
    for i in range(n):
        for j in range(first[i], i):
            counts[j] += 1
    return n + sum(counts), tuple(counts)


class PoissonTests(unittest.TestCase):
    """The five-point Dirichlet Laplacian on a square grid."""

    big: sparse_module.CSRMatrix
    big_symbolic: dict[str, object]

    @classmethod
    def setUpClass(cls) -> None:
        """Build the 100 x 100 grid and its three symbolic objects once."""
        cls.big = sparse_poisson_2d(100)  # type: ignore[assignment]
        cls.big_symbolic = {n: symbolic_cholesky(cls.big, n) for n in ORDERINGS}

    def test_natural_fill_equals_the_skyline_closed_form(self) -> None:
        """Symbolic counts of the natural order equal the envelope formula."""
        for nx in (3, 6, 15, 40):
            nnz, counts = natural_grid_counts(nx)
            sym = symbolic_cholesky(sparse_poisson_2d(nx), "natural")
            self.assertEqual(sym.column_counts, counts)
            self.assertEqual(sym.nnz_factor, nnz)
            self.assertEqual(nnz, (nx * nx - nx) * (nx + 1) + 2 * nx - 1)

    def test_numeric_residuals_and_fill_at_900_unknowns(self) -> None:
        """30 x 30 grid: natural vs RCM vs minimum degree, residual and fill."""
        a = sparse_poisson_2d(30)
        n = 900
        b = [math.sin(0.01 * (k + 1)) for k in range(n)]
        nnz_natural, _ = natural_grid_counts(30)
        results = {}
        for name in ORDERINGS:
            f = sparse_cholesky(a, name)
            self.assertEqual(f.status, "converged")
            self.assertEqual(f.flops, f.symbolic.flops_cholesky)
            x = f.solve(b)
            self.assertLess(residual_inf(a, x, b), 1e-11, name)
            results[name] = f
        self.assertEqual(results["natural"].nnz, nnz_natural)
        # the structure is checked against the elimination game below
        graph = adjacency_of(
            n,
            {(i, j): v for i, j, v in a.to_triplets() if i < j},
        )
        for name in ("rcm", "min_degree"):
            game = elimination_game(graph, results[name].symbolic.permutation)
            self.assertEqual(results[name].nnz, n + sum(len(c) for c in game))
        self.assertLess(results["min_degree"].nnz, results["natural"].nnz)

    def test_ten_thousand_unknowns_symbolic_in_every_ordering(self) -> None:
        """100 x 100 grid: fill and flops per ordering, natural in closed form."""
        nnz_natural, counts = natural_grid_counts(100)
        sym = self.big_symbolic
        self.assertEqual(sym["natural"].nnz_factor, nnz_natural)
        self.assertEqual(nnz_natural, 1_000_099)
        self.assertEqual(sym["natural"].nnz_lower_a, 29_800)
        self.assertEqual(sym["natural"].fill_in, 970_299)
        self.assertEqual(sym["natural"].flops_ldl, sum(c * c + 2 * c for c in counts))
        for name in ORDERINGS:
            s = sym[name]
            self.assertEqual(s.size, 10_000)
            self.assertEqual(sorted(s.permutation), list(range(10_000)))
            self.assertEqual(s.fill_in, s.nnz_factor - 29_800)
        # the counts quoted in ADR-0427 (nnz(L), fill-in, flops_cholesky)
        quoted = {
            "natural": (1_000_099, 970_299, 100_666_897),
            "rcm": (681_550, 651_750, 52_009_750),
            "min_degree": (221_032, 191_232, 15_328_720),
        }
        for name, want in quoted.items():
            s = sym[name]
            self.assertEqual((s.nnz_factor, s.fill_in, s.flops_cholesky), want, name)
        self.assertLess(sym["rcm"].nnz_factor, sym["natural"].nnz_factor)
        self.assertLess(sym["min_degree"].nnz_factor, sym["rcm"].nnz_factor)

    def test_ten_thousand_unknowns_numeric_without_dense_storage(self) -> None:
        """100 x 100 grid, minimum degree: residual, no dense object."""
        a = self.big
        n = 10_000
        x_true = [math.cos(0.001 * k) for k in range(n)]
        b = list(a.matvec(x_true))
        with (
            no_dense_guard() as record,
            mock.patch.object(
                sparse_module._CompressedMatrix,
                "to_dense",
                side_effect=AssertionError("dense conversion"),
            ),
        ):
            f = sparse_cholesky(a, symbolic=self.big_symbolic["min_degree"])  # type: ignore[arg-type]
            x = f.solve(b)
        self.assertEqual(record.calls, [])
        self.assertEqual(f.status, "converged")
        self.assertEqual(f.symbolic.ordering, "min_degree")
        self.assertLess(residual_inf(a, x, b), 1e-9)
        error = max(abs(u - v) for u, v in zip(x, x_true, strict=True))
        self.assertLess(error, 1e-8)
        self.assertEqual(len(f.factor_data), f.nnz)
        self.assertLess(f.nnz, 25 * n)
        self.assertEqual(f.flops, f.symbolic.flops_cholesky)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_slow_ten_thousand_unknowns_natural_vs_rcm(self) -> None:
        """100 x 100 grid: numeric natural and RCM factorizations, solve residual."""
        a = sparse_poisson_2d(100)
        n = 10_000
        b = [math.sin(0.01 * (k + 1)) for k in range(n)]
        counts = {}
        for name in ("natural", "rcm"):
            f = sparse_cholesky(a, name)
            self.assertEqual(f.status, "converged")
            self.assertLess(residual_inf(a, f.solve(b), b), 1e-9)
            counts[name] = (f.nnz, f.fill_in, f.flops)
        self.assertEqual(counts["natural"][0], 1_000_099)
        self.assertLess(counts["rcm"][0], counts["natural"][0])


# ---------------------------------------------------------------------------
# Quasi-definite LDL'
# ---------------------------------------------------------------------------


def kkt_entries(
    blocks: int, d2: Fraction
) -> tuple[dict[tuple[int, int], float], list[float], list[float]]:
    """Return the upper entries of ``K = [H A'; A -D2 I]`` and ``(x, lambda)``.

    ``H = tridiag(-1, 3, -1)`` of order ``2 blocks``, row ``j`` of ``A`` is
    ``e_(2j) - e_(2j+1)``, ``D2 = d2 I``; ``x_i = (i mod 5) - 2`` and
    ``lambda_j = (j mod 3) - 1`` are the chosen solution (the construction of
    the fixture MI-22 with a dual block).

    References:
        [EQ-LINALG-SPCHOL-004]. No equation is evaluated.

    """
    n = 2 * blocks
    entries: dict[tuple[int, int], float] = {}
    for i in range(n):
        entries[(i, i)] = 3.0
        if i + 1 < n:
            entries[(i, i + 1)] = -1.0
    for j in range(blocks):
        entries[(2 * j, n + j)] = 1.0
        entries[(2 * j + 1, n + j)] = -1.0
        entries[(n + j, n + j)] = -float(d2)
    x = [float((i % 5) - 2) for i in range(n)]
    lam = [float((j % 3) - 1) for j in range(blocks)]
    return entries, x, lam


def exact_rhs(
    size: int, entries: dict[tuple[int, int], float], z: Sequence[float]
) -> list[float]:
    """Return ``K z`` exactly (it is representable for the chosen data).

    References:
        [EQ-LINALG-SPCHOL-004]. Independent oracle.

    """
    total = [Fraction(0)] * size
    for (i, j), v in entries.items():
        total[i] += Fraction(v) * Fraction(z[j])
        if i != j:
            total[j] += Fraction(v) * Fraction(z[i])
    out = []
    for value in total:
        assert float(value) == value
        out.append(float(value))
    return out


def exact_inertia(dense: Dense) -> tuple[int, int, int]:
    """Return ``(positive, negative, zero)`` pivot counts of the exact LDL'.

    References:
        [EQ-LINALG-SPCHOL-004]. Independent oracle (Sylvester's law of inertia).

    """
    _, diag = fraction_ldl(dense)
    return (
        sum(1 for d in diag if d > 0),
        sum(1 for d in diag if d < 0),
        sum(1 for d in diag if d == 0),
    )


class QuasiDefiniteTests(unittest.TestCase):
    """LDL' of ``[H A'; A -D2]`` with static orderings."""

    def test_mi22_construction_with_a_dual_block(self) -> None:
        """MI-22: chosen (x, lambda) are recovered; inertia is (n, m, 0)."""
        blocks = 3
        entries, x, lam = kkt_entries(blocks, Fraction(1, 2))
        size = 3 * blocks
        n = 2 * blocks
        k = sym_csr(size, entries)
        z = x + lam
        rhs = exact_rhs(size, entries, z)
        dense = exact_dense(size, entries)
        self.assertEqual(exact_inertia(dense), (n, blocks, 0))
        want = fraction_solve(dense, [Fraction(v) for v in rhs])
        self.assertEqual([float(v) for v in want], z)
        for ordering in (*ORDERINGS, tuple(reversed(range(size)))):
            f = sparse_ldl_quasidefinite(k, n, ordering)
            self.assertEqual(f.status, "converged", ordering)
            self.assertTrue(f.blocks_certified)
            self.assertEqual(f.inertia, (n, blocks, 0))
            got = f.solve(rhs)
            for g, w in zip(got, z, strict=True):
                self.assertAlmostEqual(g, w, delta=1e-13)
            self.assertLess(residual_inf(k, got, rhs), 1e-13)
            # every pivot has the sign of its block, in the permuted order
            for pos, d in enumerate(f.diagonal):
                original = f.symbolic.permutation[pos]
                self.assertEqual(d > 0, original < n)
            self.assertEqual(f.flops, f.symbolic.flops_ldl)

    def test_factors_reconstruct_the_permuted_matrix(self) -> None:
        """``L D L'`` reproduces ``P K P'`` (exact products of the stored floats)."""
        entries, x, lam = kkt_entries(2, Fraction(1, 2))
        size = 6
        k = sym_csr(size, entries)
        for ordering in ORDERINGS:
            f = sparse_ldl_quasidefinite(k, 4, ordering)
            stored = lower_entries(f.lower())
            b = permuted(exact_dense(size, entries), f.symbolic.permutation)
            for i in range(size):
                self.assertEqual(stored[(i, i)], 1.0)
                for j in range(size):
                    s = sum(
                        (
                            Fraction(stored.get((i, c), 0.0))
                            * Fraction(f.diagonal[c])
                            * Fraction(stored.get((j, c), 0.0))
                            for c in range(size)
                        ),
                        Fraction(0),
                    )
                    self.assertAlmostEqual(float(s - b[i][j]), 0.0, delta=1e-14)

    def test_random_kkt_systems_against_the_exact_solution(self) -> None:
        """Random H, A, nondiagonal D2: the solve matches an exact LDL' solve."""
        rng = random.Random(404)
        for _ in range(25):
            n = rng.randint(1, 6)
            m = rng.randint(1, 4)
            size = n + m
            entries: dict[tuple[int, int], float] = {}
            hsum = [0.0] * n
            for i in range(n):
                for j in range(i + 1, n):
                    if rng.random() < 0.4:
                        v = float(rng.randint(-3, 3))
                        if v:
                            entries[(i, j)] = v
                            hsum[i] += abs(v)
                            hsum[j] += abs(v)
            for i in range(n):
                entries[(i, i)] = hsum[i] + 1.0
            dsum = [0.0] * m
            for i in range(m):
                for j in range(i + 1, m):
                    if rng.random() < 0.5:
                        v = float(rng.randint(-2, 2))
                        if v:
                            entries[(n + i, n + j)] = -v
                            dsum[i] += abs(v)
                            dsum[j] += abs(v)
            for i in range(m):
                entries[(n + i, n + i)] = -(dsum[i] + 1.0)
            for i in range(m):
                for j in range(n):
                    if rng.random() < 0.5:
                        v = float(rng.randint(-3, 3))
                        if v:
                            entries[(j, n + i)] = v
            k = sym_csr(size, entries)
            rhs = [float(rng.randint(-5, 5)) for _ in range(size)]
            want = fraction_solve(
                exact_dense(size, entries), [Fraction(v) for v in rhs]
            )
            for ordering in ORDERINGS:
                f = sparse_ldl_quasidefinite(k, n, ordering)
                self.assertEqual(f.status, "converged")
                self.assertEqual(f.inertia, (n, m, 0))
                for g, w in zip(f.solve(rhs), want, strict=True):
                    self.assertAlmostEqual(g, float(w), delta=1e-11)

    def test_not_quasidefinite_is_refused(self) -> None:
        """Zero dual block, indefinite H and a zero-inertia matrix are refused."""
        # D2 = 0: the saddle point system of MI-22 itself is not quasi-definite
        entries, _, _ = kkt_entries(2, Fraction(0))
        k = sym_csr(6, entries)
        f = sparse_ldl_quasidefinite(k, 4)
        self.assertEqual(f.status, "invalid_structure")
        self.assertIn("dual block", f.reason)
        with self.assertRaises(SparseFactorizationError):
            f.solve([0.0] * 6)
        # indefinite H
        bad_h = sym_csr(
            3, {(0, 0): 1.0, (0, 1): 2.0, (1, 1): 1.0, (0, 2): 1.0, (2, 2): -1.0}
        )
        g = sparse_ldl_quasidefinite(bad_h, 2)
        self.assertEqual(g.status, "invalid_structure")
        self.assertIn("primal block", g.reason)

    def test_pivot_signs_alone_do_not_prove_quasidefiniteness(self) -> None:
        """H = -1, A = 1, D2 = 0.1: right pivot signs, still not quasi-definite.

        ``K = [[-1, 1], [1, -0.1]]`` has inertia (1, 1, 0). Eliminating the
        dual variable first gives pivots ``-0.1`` and ``-1 + 1 / 0.1 = 9``,
        the signs a quasi-definite matrix would have; only the block check
        sees that ``H`` is negative.
        """
        k = sym_csr(2, {(0, 0): -1.0, (0, 1): 1.0, (1, 1): -0.1})
        unchecked = sparse_ldl_quasidefinite(k, 1, (1, 0), check_blocks=False)
        self.assertEqual(unchecked.status, "converged")
        self.assertFalse(unchecked.blocks_certified)
        self.assertEqual(unchecked.inertia, (1, 1, 0))
        checked = sparse_ldl_quasidefinite(k, 1, (1, 0))
        self.assertEqual(checked.status, "invalid_structure")
        # primal first, the wrong pivot sign is seen even unchecked
        natural = sparse_ldl_quasidefinite(k, 1, "natural", check_blocks=False)
        self.assertEqual(natural.status, "singular")

    def test_argument_errors(self) -> None:
        """A bad primal size or ordering raises."""
        k = sym_csr(2, {(0, 0): 1.0, (1, 1): -1.0})
        with self.assertRaises(ValueError):
            sparse_ldl_quasidefinite(k, 3)
        with self.assertRaises(TypeError):
            sparse_ldl_quasidefinite(k, 1.0)  # type: ignore[arg-type]
        self.assertEqual(sparse_ldl_quasidefinite(k, 1).inertia, (1, 1, 0))
        self.assertEqual(
            sparse_ldl_quasidefinite(k, 2, "natural").status, "invalid_structure"
        )

    def test_larger_kkt_system_without_dense_storage(self) -> None:
        """2000 blocks (6000 unknowns): residual and error, no dense object."""
        blocks = 2000
        n = 2 * blocks
        size = 3 * blocks
        entries, x, lam = kkt_entries(blocks, Fraction(1, 2))
        k = sym_csr(size, entries)
        z = x + lam
        rhs = exact_rhs(size, entries, z)
        with (
            no_dense_guard() as record,
            mock.patch.object(
                sparse_module._CompressedMatrix,
                "to_dense",
                side_effect=AssertionError("dense conversion"),
            ),
        ):
            f = sparse_ldl_quasidefinite(k, n, "min_degree")
            got = f.solve(rhs)
        self.assertEqual(record.calls, [])
        self.assertEqual(f.status, "converged")
        self.assertEqual(f.inertia, (n, blocks, 0))
        self.assertLess(residual_inf(k, got, rhs), 1e-12)
        self.assertLess(max(abs(g - w) for g, w in zip(got, z, strict=True)), 1e-12)
        self.assertLess(f.nnz, 6 * size)


def independent_rcm(adjacency: list[set[int]]) -> list[int]:
    """Return reverse Cuthill-McKee written from the stated rule, with no code shared.

    Components in order of their smallest index; the start node is refined by
    repeated breadth-first searches (least ``(degree, index)`` node of the last
    level while the number of levels grows); neighbours are queued by
    ``(degree, index)``; the final order is reversed.

    References:
        [EQ-LINALG-SPCHOL-003]. Independent oracle.

    """
    n = len(adjacency)
    degree = [len(a) for a in adjacency]

    def levels(root: int) -> dict[int, int]:
        """Return breadth-first depths from ``root``."""
        depth = {root: 0}
        queue = [root]
        for v in queue:
            for u in adjacency[v]:
                if u not in depth:
                    depth[u] = depth[v] + 1
                    queue.append(u)
        return depth

    done: set[int] = set()
    order: list[int] = []
    for first in range(n):
        if first in done:
            continue
        root = first
        while True:
            depth = levels(root)
            top = max(depth.values())
            cand = min(
                (u for u in depth if depth[u] == top), key=lambda u: (degree[u], u)
            )
            if max(levels(cand).values()) > top:
                root = cand
            else:
                break
        queue = [root]
        seen = {root}
        for v in queue:
            for u in sorted(adjacency[v], key=lambda u: (degree[u], u)):
                if u not in seen:
                    seen.add(u)
                    queue.append(u)
        done |= seen
        order.extend(queue)
    return order[::-1]


def rowwise_flops(columns: list[list[int]]) -> int:
    """Count the operations of a row-wise (Crout-like) Cholesky on a pattern.

    Entry ``l_ij`` (``j < i``) costs ``2`` per ``k < j`` with ``l_ik`` and
    ``l_jk`` both structurally nonzero (a multiplication and a subtraction),
    one division, and two for its square in the pivot; each pivot costs a square
    root. The orientation (by rows, gathering) is the opposite of the scatter
    loops of the module, so the total is a second oracle for the formula
    ``sum (c^2 + 2 c) + n``.

    References:
        [EQ-LINALG-SPCHOL-002]. Independent oracle.

    """
    n = len(columns)
    rows: list[set[int]] = [set() for _ in range(n)]
    for j, rs in enumerate(columns):
        for i in rs:
            rows[i].add(j)
    total = n
    for i in range(n):
        for j in rows[i]:
            common = sum(1 for k in rows[i] if k < j and k in rows[j])
            total += 3 + 2 * common
    return total


class ReviewFixTests(unittest.TestCase):
    """Pins and refusals added after an independent review."""

    def grid_plus(self) -> tuple[int, dict[tuple[int, int], float]]:
        """Return a 4 x 3 grid plus edges (0, 11), (5, 12) as a matrix pattern."""
        entries: dict[tuple[int, int], float] = {}
        edges = []
        for r in range(4):
            for c in range(3):
                i = r * 3 + c
                if c + 1 < 3:
                    edges.append((i, i + 1))
                if r + 1 < 4:
                    edges.append((i, i + 3))
        edges += [(0, 11), (5, 12)]
        for i in range(13):
            entries[(i, i)] = 8.0
        for i, j in edges:
            entries[(min(i, j), max(i, j))] = -1.0
        return 13, entries

    def test_rcm_degree_rule_is_pinned_on_a_graph_with_unequal_degrees(self) -> None:
        """The full RCM permutation of a 4 x 3 grid with two extra edges."""
        n, entries = self.grid_plus()
        a = sym_csr(n, entries)
        graph = adjacency_of(n, entries)
        want = [9, 6, 10, 0, 3, 7, 11, 1, 4, 8, 2, 5, 12]
        self.assertEqual(independent_rcm(graph), want)
        self.assertEqual(list(reverse_cuthill_mckee(a)), want)

    def test_rcm_equals_the_independent_rcm_on_random_graphs(self) -> None:
        """60 random graphs: the same permutation from two implementations."""
        rng = random.Random(8)
        for _ in range(60):
            size = rng.randint(1, 20)
            entries, a = random_spd(rng, size, rng.choice((0.08, 0.2, 0.4)))
            graph = adjacency_of(size, entries)
            self.assertEqual(list(reverse_cuthill_mckee(a)), independent_rcm(graph))

    def test_rowwise_flop_count_is_a_second_oracle(self) -> None:
        """Row-wise gathering count equals the module's prediction and count."""
        rng = random.Random(12)
        for _ in range(30):
            size = rng.randint(1, 14)
            entries, a = random_spd(rng, size, rng.choice((0.1, 0.3, 0.6)))
            graph = adjacency_of(size, entries)
            for ordering in ORDERINGS:
                f = sparse_cholesky(a, ordering)
                game = elimination_game(graph, f.symbolic.permutation)
                self.assertEqual(rowwise_flops(game), f.symbolic.flops_cholesky)
                self.assertEqual(rowwise_flops(game), f.flops)
        _, arrow_first = arrow(5, 0)
        game = elimination_game(
            adjacency_of(5, arrow(5, 0)[0]),
            range(5),  # type: ignore[arg-type]
        )
        self.assertEqual(rowwise_flops(game), 55)
        self.assertIsNotNone(arrow_first)

    def test_nonsymmetric_pattern_is_refused_by_the_orderings(self) -> None:
        """An ordering of a directed pattern is refused, not guessed."""
        a = from_triplets((3, 3), [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0), (0, 2, 1.0)])
        with self.assertRaises(ValueError):
            reverse_cuthill_mckee(a)
        with self.assertRaises(ValueError):
            minimum_degree_ordering(a)
        with self.assertRaises(TypeError):
            reverse_cuthill_mckee([[1.0]])  # type: ignore[arg-type]

    def test_symbolic_of_another_size_is_a_value_error(self) -> None:
        """A symbolic factorization of a larger matrix is refused before use."""
        big = symbolic_cholesky(sparse_poisson_2d(3), "natural")
        small = sparse_poisson_2d(2)
        with self.assertRaises(ValueError):
            sparse_cholesky(small, symbolic=big)
        with self.assertRaises(ValueError):
            sparse_cholesky(sparse_poisson_2d(4), symbolic=big)

    def test_exactly_spd_block_below_the_tolerance_is_singular_not_indefinite(
        self,
    ) -> None:
        """H = [[1, 1], [1, 1 + 1e-13]] is exactly SPD; the pivot ratio is 1e-13."""
        eps = 1e-13
        det = Fraction(1) * Fraction(1 + eps) - Fraction(1)
        self.assertGreater(det, 0)  # exact: H is positive definite
        entries = {(0, 0): 1.0, (0, 1): 1.0, (0, 2): 1.0, (1, 1): 1 + eps, (2, 2): -1.0}
        k = sym_csr(3, entries)
        for ordering in ("natural", "rcm", "min_degree"):
            f = sparse_ldl_quasidefinite(k, 2, ordering)
            self.assertEqual(f.status, "singular", ordering)
            self.assertIn("pivot_tolerance", f.reason)
            self.assertIn("primal block H", f.reason)
            self.assertIn("original index", f.reason)
            self.assertNotIn("not positive definite", f.reason)
        relaxed = sparse_ldl_quasidefinite(k, 2, "natural", pivot_tolerance=1e-15)
        self.assertEqual((relaxed.status, relaxed.inertia), ("converged", (2, 1, 0)))
        # a block with a negative pivot is still invalid_structure
        bad = sym_csr(3, {(0, 0): 1.0, (0, 1): 2.0, (1, 1): 1.0, (2, 2): -1.0})
        g = sparse_ldl_quasidefinite(bad, 2, "natural")
        self.assertEqual(g.status, "invalid_structure")
        self.assertIn("not positive definite", g.reason)

    def test_empty_blocks(self) -> None:
        """primal_size 0 (all dual) and primal_size = size (all primal)."""
        neg = sym_csr(2, {(0, 0): -2.0, (0, 1): 1.0, (1, 1): -2.0})
        f = sparse_ldl_quasidefinite(neg, 0, "natural")
        self.assertEqual((f.status, f.inertia), ("converged", (0, 2, 0)))
        self.assertTrue(f.blocks_certified)
        self.assertLess(residual_inf(neg, f.solve([1.0, 2.0]), [1.0, 2.0]), 1e-14)
        pos = sym_csr(2, {(0, 0): 2.0, (0, 1): -1.0, (1, 1): 2.0})
        g = sparse_ldl_quasidefinite(pos, 2, "rcm")
        self.assertEqual((g.status, g.inertia), ("converged", (2, 0, 0)))
        self.assertTrue(g.blocks_certified)
        self.assertLess(residual_inf(pos, g.solve([1.0, 2.0]), [1.0, 2.0]), 1e-14)
        # wrong way round: negative definite given as primal is invalid
        self.assertEqual(
            sparse_ldl_quasidefinite(neg, 2, "natural").status, "invalid_structure"
        )

    def test_mi22_construction_matches_the_oracle_helper(self) -> None:
        """``kkt_entries`` reproduces the ``saddle_system`` H, A, x and lambda."""
        blocks = 3
        helper = saddle_system(blocks)
        entries, x, lam = kkt_entries(blocks, Fraction(1, 2))
        n = 2 * blocks
        for i in range(n):
            for j in range(i, n):
                self.assertEqual(
                    Fraction(entries.get((i, j), 0.0)),
                    helper["H"][i][j],  # type: ignore[index]
                )
        for j in range(blocks):
            for i in range(n):
                self.assertEqual(
                    Fraction(entries.get((i, n + j), 0.0)),
                    helper["A"][j][i],  # type: ignore[index]
                )
        self.assertEqual([Fraction(v) for v in x], list(helper["x"]))  # type: ignore[call-overload]
        self.assertEqual([Fraction(v) for v in lam], list(helper["lambda"]))  # type: ignore[call-overload]

    def test_saddle_chain_counts_quoted_in_the_adr(self) -> None:
        """500 blocks (1500 unknowns): symbolic nnz(L) in three orderings."""
        entries, _, _ = kkt_entries(500, Fraction(1, 2))
        k = sym_csr(1500, entries)
        got = {name: symbolic_cholesky(k, name) for name in ORDERINGS}
        self.assertEqual(got["natural"].nnz_factor, 377_749)
        self.assertEqual(got["rcm"].nnz_factor, 3_499)
        self.assertEqual(got["min_degree"].nnz_factor, 3_499)
        self.assertEqual(got["rcm"].fill_in, 0)


class StructureTests(unittest.TestCase):
    """Result records and a reuse of one factorization for many solves."""

    def test_failed_results_never_claim_convergence(self) -> None:
        """A failed record has converged False, no factor and a refusing solve."""
        a = sym_csr(2, {(0, 0): 1.0, (0, 1): 2.0, (1, 1): 1.0})
        f = sparse_cholesky(a)
        self.assertEqual((f.converged, f.status, f.nnz), (False, "singular", 0))
        self.assertTrue(math.isnan(sparse_cholesky(sparse_poisson_1d(3)).failed_pivot))
        self.assertEqual(sparse_cholesky(sparse_poisson_1d(3)).failed_index, -1)

    def test_solve_reuses_the_factor_for_many_right_hand_sides(self) -> None:
        """Ten right-hand sides against one factorization of the 1-D stencil."""
        n = 30
        a = sparse_poisson_1d(n)
        f = sparse_cholesky(a, "rcm")
        rng = random.Random(3)
        for _ in range(10):
            b = [rng.uniform(-1, 1) for _ in range(n)]
            self.assertLess(residual_inf(a, f.solve(b), b), 1e-12)
        self.assertEqual(f.nnz, 2 * n - 1)
        self.assertEqual(f.fill_in, 0)
        self.assertEqual(f.solve_flops, 4 * (n - 1) + 2 * n)


if __name__ == "__main__":
    unittest.main()
