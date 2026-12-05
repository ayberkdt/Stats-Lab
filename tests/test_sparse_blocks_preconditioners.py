"""Sparse blocks, five-point Laplacian modes and preconditioner counters.

Three requirements of the mathematical-infrastructure ledger:

- MR-02-05: ``HStackOperator`` and ``ComposedOperator`` with CSR and CSC
  input. The expected products are exact ``Fraction`` products of dense
  integer matrices written in the test; the data are small integers, so every
  floating-point product and sum is exact and the comparison is equality.
- MR-02-12: the eigenvectors of ``sparse_poisson_2d`` at ``128^2`` and
  ``256^2``. The unknown ``(ix, iy)`` has number ``ix + nx iy`` and the matrix
  has no grid scale, so the sine mode ``sin(i k pi/(nx+1)) sin(j l pi/(ny+1))``
  (``i = ix + 1``, ``j = iy + 1``) has the eigenvalue
  ``4 - 2 cos(k pi/(nx+1)) - 2 cos(l pi/(ny+1))``; the check compares ``A v``
  with ``lambda v`` and derives nothing from the module under test.
- MR-03-21: the counters ``applications`` and ``transpose_applications`` and
  the ``setup_cost`` of the Jacobi, block-Jacobi and identity preconditioners,
  counted by every Krylov solver that takes a preconditioner, with the
  solution and iteration count unchanged.

[EQ-LINALG-OP-002], [EQ-LINALG-SPARSE-004], [EQ-LINALG-KRY-011].
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence
from fractions import Fraction

from uncertis.numerics.linalg import (
    BlockJacobiPreconditioner,
    ComposedOperator,
    DenseOperator,
    HStackOperator,
    IdentityPreconditioner,
    JacobiPreconditioner,
    PreconditionerSetupCost,
    VStackOperator,
    block_jacobi_preconditioner,
    conjugate_gradient,
    declared_property,
    from_triplets,
    gmres,
    identity_preconditioner,
    jacobi_preconditioner,
    minres,
    minres_qlp,
    preconditioned_cg,
    preconditioned_gmres,
    preconditioned_minres,
    sparse_poisson_1d,
    sparse_poisson_2d,
)
from uncertis.numerics.linalg.operators import OperatorBase

# Integer matrices (rows), written here.
A_ROWS = [[2, 0, -1, 0], [0, 3, 0, 1], [1, 0, 0, -2]]  # 3 x 4
B_ROWS = [[1, 0, 2], [0, -1, 0], [3, 0, 1], [0, 2, -1]]  # 4 x 3
C_ROWS = [[0, 5, 0, 1], [4, 0, 0, 0], [0, 0, -3, 0]]  # 3 x 4
E_ROWS = [[1, 2], [0, 0], [0, -1]]  # 3 x 2


def triplets(rows: Sequence[Sequence[int]]) -> list[tuple[int, int, float]]:
    """Return the nonzero ``(row, column, value)`` triplets of a dense list."""
    return [
        (i, j, float(v)) for i, row in enumerate(rows) for j, v in enumerate(row) if v
    ]


def sparse(rows: Sequence[Sequence[int]], fmt: str):
    """Build a CSR or CSC matrix of the integer rows."""
    return from_triplets((len(rows), len(rows[0])), triplets(rows), format=fmt)


def exact_matvec(rows: Sequence[Sequence[int]], x: Sequence[int]) -> list[Fraction]:
    """Return ``A x`` in exact arithmetic."""
    return [
        sum(Fraction(a) * Fraction(b) for a, b in zip(r, x, strict=True)) for r in rows
    ]


def exact_rmatvec(rows: Sequence[Sequence[int]], y: Sequence[int]) -> list[Fraction]:
    """Return ``A' y`` in exact arithmetic."""
    return [
        sum(Fraction(rows[i][j]) * Fraction(y[i]) for i in range(len(rows)))
        for j in range(len(rows[0]))
    ]


def exact_matmul(left, right):
    """Return the exact product of two integer matrices."""
    return [
        [
            sum(Fraction(a) * Fraction(b) for a, b in zip(r, col, strict=True))
            for col in zip(*right, strict=True)
        ]
        for r in left
    ]


def hstack_rows(*parts):
    """Concatenate matrices with equal row counts side by side."""
    return [sum((list(p[i]) for p in parts), []) for i in range(len(parts[0]))]


def as_fractions(values: Sequence[float]) -> list[Fraction]:
    """Return the exact value of every float."""
    return [Fraction(v) for v in values]


class SparseBlockOperatorTests(unittest.TestCase):
    """MR-02-05: stack and composition operators with sparse blocks."""

    X = [3, -1, 2, 0, 5, 1, -2, 4]  # long enough for the widest stack (8)

    def test_hstack_of_sparse_blocks(self):
        """``[A, C]`` and ``[A, E]`` act as the dense concatenation, both ways."""
        for fmt in ("csr", "csc"):
            for second in (C_ROWS, E_ROWS):
                with self.subTest(fmt=fmt, width=len(second[0])):
                    op = HStackOperator([sparse(A_ROWS, fmt), sparse(second, fmt)])
                    dense = hstack_rows(A_ROWS, second)
                    self.assertEqual(op.shape, (3, 4 + len(second[0])))
                    x = self.X[: op.shape[1]]
                    self.assertEqual(as_fractions(op.matvec(x)), exact_matvec(dense, x))
                    y = [2, -3, 7]
                    self.assertEqual(
                        as_fractions(op.rmatvec(y)), exact_rmatvec(dense, y)
                    )

    def test_hstack_mixed_formats(self):
        """A CSR block next to a CSC block and a dense block still agrees."""
        op = HStackOperator(
            [sparse(A_ROWS, "csr"), sparse(C_ROWS, "csc"), DenseOperator(E_ROWS)]
        )
        dense = hstack_rows(A_ROWS, C_ROWS, E_ROWS)
        x = [1, 2, 3, 4, -1, -2, -3, -4, 5, 6]
        self.assertEqual(op.shape, (3, 10))
        self.assertEqual(as_fractions(op.matvec(x)), exact_matvec(dense, x))
        y = [1, -1, 2]
        self.assertEqual(as_fractions(op.rmatvec(y)), exact_rmatvec(dense, y))

    def test_composed_sparse_factors(self):
        """``A B`` and ``A B A`` on CSR and CSC factors equal the exact products."""
        for fmt in ("csr", "csc"):
            with self.subTest(fmt=fmt):
                a, b = sparse(A_ROWS, fmt), sparse(B_ROWS, fmt)
                ab = ComposedOperator([a, b])
                self.assertEqual(ab.shape, (3, 3))
                exact = exact_matmul(A_ROWS, B_ROWS)
                x, y = [1, -2, 4], [3, 0, -5]
                self.assertEqual(as_fractions(ab.matvec(x)), exact_matvec(exact, x))
                self.assertEqual(as_fractions(ab.rmatvec(y)), exact_rmatvec(exact, y))
                # Three factors, the last one the first again.
                aba = ComposedOperator([a, b, sparse(A_ROWS, fmt)])
                self.assertEqual(aba.shape, (3, 4))
                exact3 = exact_matmul(exact, A_ROWS)
                x4 = [1, 2, -1, 3]
                self.assertEqual(as_fractions(aba.matvec(x4)), exact_matvec(exact3, x4))
                self.assertEqual(as_fractions(aba.rmatvec(y)), exact_rmatvec(exact3, y))

    def test_stack_inside_composition(self):
        """``[A, C] [B; B]`` combines both operators with sparse blocks."""
        h = HStackOperator([sparse(A_ROWS, "csr"), sparse(C_ROWS, "csc")])
        v = VStackOperator([sparse(B_ROWS, "csc"), sparse(B_ROWS, "csr")])
        op = ComposedOperator([h, v])
        exact = exact_matmul(
            hstack_rows(A_ROWS, C_ROWS), [list(r) for r in B_ROWS + B_ROWS]
        )
        x, y = [2, 1, -1], [1, 1, -2]
        self.assertEqual(op.shape, (3, 3))
        self.assertEqual(as_fractions(op.matvec(x)), exact_matvec(exact, x))
        self.assertEqual(as_fractions(op.rmatvec(y)), exact_rmatvec(exact, y))

    def test_mismatched_shapes_are_refused(self):
        """Wrong row counts, inner dimensions and vector lengths raise."""
        a, c = sparse(A_ROWS, "csr"), sparse(C_ROWS, "csc")
        b = sparse(B_ROWS, "csr")
        with self.assertRaises(ValueError):
            HStackOperator([a, b])  # 3 rows against 4 rows
        with self.assertRaises(ValueError):
            ComposedOperator([a, c])  # (3,4) times (3,4)
        with self.assertRaises(ValueError):
            ComposedOperator([])
        with self.assertRaises(ValueError):
            HStackOperator([])
        op = HStackOperator([a, c])
        with self.assertRaises(ValueError):
            op.matvec([1.0] * 7)
        with self.assertRaises(ValueError):
            op.rmatvec([1.0] * 4)


def sine_mode(nx: int, ny: int, k: int, ell: int) -> list[float]:
    """Return ``sin(i k pi/(nx+1)) sin(j l pi/(ny+1))`` in the library numbering."""
    # The integer product is reduced modulo the period 2 (n + 1) first, so the
    # sine argument stays below 2 pi and carries no avoidable rounding error.
    sx = [
        math.sin((i * k) % (2 * (nx + 1)) * math.pi / (nx + 1))
        for i in range(1, nx + 1)
    ]
    sy = [
        math.sin((j * ell) % (2 * (ny + 1)) * math.pi / (ny + 1))
        for j in range(1, ny + 1)
    ]
    return [b * a for b in sy for a in sx]


def mode_eigenvalue(nx: int, ny: int, k: int, ell: int) -> float:
    """Return ``4 - 2 cos(k pi/(nx+1)) - 2 cos(l pi/(ny+1))``."""
    return (
        4.0
        - 2.0 * math.cos(k * math.pi / (nx + 1))
        - 2.0 * math.cos(ell * math.pi / (ny + 1))
    )


def mode_residual(matrix, nx: int, ny: int, k: int, ell: int, lam=None) -> float:
    """Return ``max |A v - lambda v|`` for the sine mode ``(k, l)``."""
    v = sine_mode(nx, ny, k, ell)
    lam = mode_eigenvalue(nx, ny, k, ell) if lam is None else lam
    av = matrix.matvec(v)
    return max(abs(a - lam * b) for a, b in zip(av, v, strict=True))


class PoissonModeTests(unittest.TestCase):
    """MR-02-12: sine modes of the five-point Laplacian."""

    # eigenvalue scale is at most 8; a mode residual is a few rounding errors
    # of that scale (the sine values carry about 1e-16 relative error each).
    TOLERANCE = 8.0 * 64 * 2.0**-52

    def check_grid(self, n: int, pairs):
        """Check the listed modes on the ``n x n`` grid."""
        matrix = sparse_poisson_2d(n)
        self.assertEqual(matrix.shape, (n * n, n * n))
        for k, ell in pairs:
            with self.subTest(n=n, k=k, ell=ell):
                self.assertLessEqual(
                    mode_residual(matrix, n, n, k, ell), self.TOLERANCE
                )

    def test_modes_at_128(self):
        """Extreme, mixed and interior modes at ``128^2``."""
        n = 128
        self.check_grid(n, [(1, 1), (n, n), (1, n), (n, 1), (3, 7), (64, 65)])

    def test_modes_at_256(self):
        """Extreme, mixed and interior modes at ``256^2``."""
        n = 256
        self.check_grid(n, [(1, 1), (n, n), (1, n), (2, 255), (100, 37)])

    def test_rectangular_grid_numbering(self):
        """``nx != ny`` fixes the numbering ``ix + nx iy`` and the two angles."""
        nx, ny = 24, 40
        matrix = sparse_poisson_2d(nx, ny)
        for k, ell in [(1, 1), (nx, ny), (5, 33), (24, 1)]:
            with self.subTest(k=k, ell=ell):
                self.assertLessEqual(
                    mode_residual(matrix, nx, ny, k, ell), self.TOLERANCE
                )

    def test_extreme_eigenvalues(self):
        """The smallest and largest modes have the closed-form eigenvalues."""
        n = 128
        lam_min = mode_eigenvalue(n, n, 1, 1)
        lam_max = mode_eigenvalue(n, n, n, n)
        self.assertAlmostEqual(
            lam_min, 8.0 * math.sin(math.pi / (2 * (n + 1))) ** 2, 13
        )
        self.assertAlmostEqual(
            lam_max, 8.0 * math.cos(math.pi / (2 * (n + 1))) ** 2, 13
        )
        self.assertLess(lam_max, 8.0)

    def test_negative_controls(self):
        """A wrong eigenvalue, a swapped angle and a wrong numbering are detected."""
        n = 128
        matrix = sparse_poisson_2d(n)
        good = mode_eigenvalue(n, n, 3, 7)
        # a different eigenvalue (the mode (7, 3) has the same one: symmetric),
        # so use a visibly wrong one instead
        wrong = mode_eigenvalue(n, n, 3, 8)
        self.assertGreater(
            mode_residual(matrix, n, n, 3, 7, lam=wrong), 1e3 * self.TOLERANCE
        )
        # the Neumann-style factor 2 - 2cos (a missing 2) fails
        self.assertGreater(
            mode_residual(matrix, n, n, 3, 7, lam=good / 2.0), 1e3 * self.TOLERANCE
        )
        # a rectangular grid read with the roles of nx and ny swapped fails
        rect = sparse_poisson_2d(24, 40)
        v = sine_mode(40, 24, 5, 33)
        av = rect.matvec(v)
        lam = mode_eigenvalue(24, 40, 5, 33)
        self.assertGreater(
            max(abs(a - lam * b) for a, b in zip(av, v, strict=True)),
            1e3 * self.TOLERANCE,
        )

    def test_one_dimensional_grid_agrees(self):
        """``ny = 1`` reduces to the 1D stencil with ``l = 1`` angle ``pi/2``."""
        nx = 50
        t = sparse_poisson_1d(nx)
        k = 7
        v = [
            math.sin(i * k % (2 * (nx + 1)) * math.pi / (nx + 1))
            for i in range(1, nx + 1)
        ]
        lam = 2.0 - 2.0 * math.cos(k * math.pi / (nx + 1))
        av = t.matvec(v)
        self.assertLessEqual(
            max(abs(a - lam * b) for a, b in zip(av, v, strict=True)), self.TOLERANCE
        )
        # the 2D matrix with ny = 1 adds 2 on the diagonal (eigenvalue shift)
        two = sparse_poisson_2d(nx, 1)
        av2 = two.matvec(v)
        self.assertLessEqual(
            max(abs(a - (lam + 2.0) * b) for a, b in zip(av2, v, strict=True)),
            self.TOLERANCE,
        )


class PlainJacobi(OperatorBase):
    """Reference ``r / d`` without counters, written for the comparison."""

    __slots__ = ("d",)

    def __init__(self, d):
        """Store the diagonal."""
        super().__init__(len(d), len(d), name="plain jacobi")
        self.d = tuple(d)

    def _forward(self, vector):
        return tuple(r / x for r, x in zip(vector, self.d, strict=True))

    def _transpose(self, vector):
        return self._forward(vector)


class PlainIdentity(OperatorBase):
    """Reference ``r`` without counters, written for the comparison."""

    __slots__ = ()

    def __init__(self, n):
        """Store the size."""
        super().__init__(n, n, name="plain identity")

    def _forward(self, vector):
        return tuple(vector)

    def _transpose(self, vector):
        return tuple(vector)


class HiddenCounters(OperatorBase):
    """Apply another operator through ``matvec`` and expose no counters."""

    __slots__ = ("inner",)

    def __init__(self, inner):
        """Wrap the operator."""
        super().__init__(inner.shape[0], inner.shape[1], name="hidden counters")
        self.inner = inner

    def _forward(self, vector):
        return tuple(self.inner.matvec(vector))

    def _transpose(self, vector):
        return tuple(self.inner.rmatvec(vector))


def spd_system(n: int = 12):
    """Return a sparse SPD matrix with a varying diagonal, its diagonal and rhs."""
    entries = []
    diag = []
    for i in range(n):
        d = 4.0 + 3.0 * (i % 5)
        diag.append(d)
        entries.append((i, i, d))
        if i + 1 < n:
            entries.append((i, i + 1, -1.0))
            entries.append((i + 1, i, -1.0))
    matrix = from_triplets((n, n), entries)
    rhs = [1.0 + (i % 3) for i in range(n)]
    return matrix, diag, rhs


def block_data(matrix, sizes):
    """Return the contiguous diagonal blocks of a CSR matrix as dense lists."""
    blocks = []
    start = 0
    dense = {(i, j): v for i, j, v in matrix.to_triplets()}
    for s in sizes:
        blocks.append(
            [
                [dense.get((start + i, start + j), 0.0) for j in range(s)]
                for i in range(s)
            ]
        )
        start += s
    return blocks


class PreconditionerCounterTests(unittest.TestCase):
    """MR-03-21: counters, declared property and setup cost."""

    def make_all(self):
        """Return one preconditioner of each kind on the same 12-unknown system."""
        matrix, diag, rhs = spd_system(12)
        sizes = (3, 4, 5)
        return (
            {
                "jacobi": jacobi_preconditioner(diag),
                "block": block_jacobi_preconditioner(block_data(matrix, sizes)),
                "identity": identity_preconditioner(12),
            },
            matrix,
            diag,
            rhs,
        )

    def test_initial_state_and_property(self):
        """Counters start at zero and every kind is declared SPD."""
        pres, *_ = self.make_all()
        for name, pre in pres.items():
            with self.subTest(kind=name):
                self.assertEqual((pre.applications, pre.transpose_applications), (0, 0))
                self.assertEqual(pre.declared_property, "spd")
                self.assertEqual(declared_property(pre), "spd")
                self.assertIsInstance(pre.setup_cost, PreconditionerSetupCost)
        self.assertIsInstance(pres["jacobi"], JacobiPreconditioner)
        self.assertIsInstance(pres["block"], BlockJacobiPreconditioner)
        self.assertIsInstance(pres["identity"], IdentityPreconditioner)

    def test_matvec_and_rmatvec_are_counted_apart(self):
        """``matvec`` adds to ``applications``, ``rmatvec`` to the other count."""
        pres, *_ = self.make_all()
        v = [float(i % 4) - 1.5 for i in range(12)]
        for name, pre in pres.items():
            with self.subTest(kind=name):
                first = pre.matvec(v)
                self.assertEqual((pre.applications, pre.transpose_applications), (1, 0))
                second = pre.rmatvec(v)
                self.assertEqual((pre.applications, pre.transpose_applications), (1, 1))
                pre.matvec(v)
                pre.matvec(v)
                self.assertEqual((pre.applications, pre.transpose_applications), (3, 1))
                self.assertEqual(first, second)  # symmetric operators

    def test_failed_application_is_not_a_solve(self):
        """A wrong-length input is refused before any count is made."""
        pres, *_ = self.make_all()
        for name, pre in pres.items():
            with self.subTest(kind=name):
                with self.assertRaises(ValueError):
                    pre.matvec([1.0] * 5)
                with self.assertRaises(ValueError):
                    pre.rmatvec([1.0] * 5)
                self.assertEqual((pre.applications, pre.transpose_applications), (0, 0))

    def test_application_values(self):
        """The applications are ``r/d``, the block solves and ``r`` (exact data)."""
        # Jacobi with dyadic diagonal entries: r / d is exact.
        d = [2.0, 4.0, 8.0, 0.5]
        r = [1.0, 3.0, -5.0, 2.0]
        got = jacobi_preconditioner(d).matvec(r)
        self.assertEqual(
            [Fraction(x) for x in got],
            [Fraction(a) / Fraction(b) for a, b in zip(r, d, strict=True)],
        )
        # Block Jacobi: blocks [[4, 2], [2, 3]] and [[2]]; inverse by Cramer.
        pre = block_jacobi_preconditioner([[[4.0, 2.0], [2.0, 3.0]], [[2.0]]])
        r = [1.0, 2.0, 3.0]
        det = Fraction(4 * 3 - 2 * 2)
        expected = [
            (3 * Fraction(1) - 2 * Fraction(2)) / det,
            (-2 * Fraction(1) + 4 * Fraction(2)) / det,
            Fraction(3, 2),
        ]
        for g, e in zip(pre.matvec(r), expected, strict=True):
            self.assertAlmostEqual(g, float(e), places=15)
        # identity
        self.assertEqual(
            identity_preconditioner(3).matvec([1.0, -2.0, 4.0]), (1.0, -2.0, 4.0)
        )

    def test_setup_cost_records(self):
        """The setup counts follow their definitions."""
        pres, _, diag, _ = self.make_all()
        self.assertEqual(
            pres["jacobi"].setup_cost,
            PreconditionerSetupCost(
                entries_checked=12, blocks_factored=0, factor_terms=0, apply_terms=12
            ),
        )
        # sizes (3, 4, 5): (b-1) b (b+1) / 6 = 4, 10, 20 and b (b+1) = 12, 20, 30
        self.assertEqual(
            pres["block"].setup_cost,
            PreconditionerSetupCost(
                entries_checked=0, blocks_factored=3, factor_terms=34, apply_terms=62
            ),
        )
        self.assertEqual(
            pres["identity"].setup_cost,
            PreconditionerSetupCost(
                entries_checked=0, blocks_factored=0, factor_terms=0, apply_terms=0
            ),
        )
        self.assertEqual(pres["block"].block_sizes, (3, 4, 5))

    def test_identity_validation(self):
        """The identity preconditioner needs a positive integer size."""
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                identity_preconditioner(bad)
        for bad in (2.5, "3", True, None):
            with self.assertRaises(TypeError):
                identity_preconditioner(bad)  # type: ignore[arg-type]

    def test_solvers_count_every_application(self):
        """Each Krylov solver's own count equals the preconditioner's counter."""
        matrix, diag, rhs = spd_system(12)
        makers = {
            "jacobi": lambda: jacobi_preconditioner(diag),
            "block": lambda: block_jacobi_preconditioner(block_data(matrix, (3, 4, 5))),
            "identity": lambda: identity_preconditioner(12),
        }
        solvers = {
            "cg": lambda p: conjugate_gradient(matrix, rhs, preconditioner=p),
            "preconditioned_cg": lambda p: preconditioned_cg(matrix, rhs, p),
            "minres": lambda p: minres(matrix, rhs, preconditioner=p),
            "preconditioned_minres": lambda p: preconditioned_minres(matrix, rhs, p),
            "minres_qlp": lambda p: minres_qlp(matrix, rhs, preconditioner=p),
            "gmres": lambda p: gmres(matrix, rhs, preconditioner=p),
            "preconditioned_gmres": lambda p: preconditioned_gmres(matrix, rhs, p),
        }
        for kind, make in makers.items():
            for sname, solve in solvers.items():
                with self.subTest(kind=kind, solver=sname):
                    pre = make()
                    result = solve(pre)
                    self.assertTrue(result.converged)
                    self.assertGreater(pre.applications, 0)
                    self.assertEqual(pre.transpose_applications, 0)
                    # MINRES and MINRES-QLP probe the symmetry of the
                    # preconditioner with two direct applications that the
                    # solver does not put in its own count.
                    probe = (
                        2 if sname.endswith("minres") or sname == "minres_qlp" else 0
                    )
                    self.assertEqual(
                        pre.applications,
                        result.preconditioner_applications + probe,
                    )

    def test_symmetry_probe_is_the_only_difference(self):
        """Without the symmetry probe the counter equals the solver's count."""
        matrix, diag, rhs = spd_system(12)
        for solve in (minres, minres_qlp):
            pre = jacobi_preconditioner(diag)
            result = solve(matrix, rhs, preconditioner=pre, symmetry_tolerance=None)
            self.assertEqual(pre.applications, result.preconditioner_applications)
            self.assertEqual(pre.transpose_applications, 0)

    def test_counting_changes_nothing(self):
        """Solution, iteration count and stop reason equal an uncounted one."""
        matrix, diag, rhs = spd_system(12)
        pairs = {
            "jacobi": (
                lambda: PlainJacobi(diag),
                lambda: jacobi_preconditioner(diag),
            ),
            "block": (
                lambda: HiddenCounters(
                    block_jacobi_preconditioner(block_data(matrix, (3, 4, 5)))
                ),
                lambda: block_jacobi_preconditioner(block_data(matrix, (3, 4, 5))),
            ),
            "identity": (
                lambda: PlainIdentity(12),
                lambda: identity_preconditioner(12),
            ),
        }
        solvers = {
            "cg": lambda p: conjugate_gradient(matrix, rhs, preconditioner=p),
            "minres": lambda p: minres(matrix, rhs, preconditioner=p),
            "minres_qlp": lambda p: minres_qlp(matrix, rhs, preconditioner=p),
            "gmres": lambda p: gmres(matrix, rhs, preconditioner=p),
        }
        for kind, (make_plain, make_counted) in pairs.items():
            for name, solve in solvers.items():
                with self.subTest(preconditioner=kind, solver=name):
                    plain = make_plain()
                    self.assertFalse(hasattr(plain, "applications"))
                    ref = solve(plain)
                    got = solve(make_counted())
                    self.assertTrue(ref.converged)
                    self.assertEqual(tuple(got.solution), tuple(ref.solution))
                    self.assertEqual(got.iterations, ref.iterations)
                    self.assertEqual(got.stop_reason, ref.stop_reason)
                    self.assertEqual(
                        got.preconditioner_applications,
                        ref.preconditioner_applications,
                    )

    def test_identity_matches_unpreconditioned_solve(self):
        """The identity preconditioner reproduces plain CG (same iterates)."""
        matrix, _, rhs = spd_system(12)
        plain = conjugate_gradient(matrix, rhs)
        pre = identity_preconditioner(12)
        with_pre = conjugate_gradient(matrix, rhs, preconditioner=pre)
        self.assertEqual(with_pre.iterations, plain.iterations)
        for a, b in zip(with_pre.solution, plain.solution, strict=True):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(pre.applications, with_pre.preconditioner_applications)

    def test_counter_accumulates_across_runs(self):
        """The counter is cumulative; a second run adds to it."""
        matrix, diag, rhs = spd_system(12)
        pre = jacobi_preconditioner(diag)
        first = conjugate_gradient(matrix, rhs, preconditioner=pre)
        once = pre.applications
        second = conjugate_gradient(matrix, rhs, preconditioner=pre)
        self.assertEqual(once, first.preconditioner_applications)
        self.assertEqual(pre.applications, once + second.preconditioner_applications)

    def test_negative_control_uncounted_operator(self):
        """A plain operator has no counters (the test above would fail on it)."""
        plain = PlainJacobi([2.0, 4.0])
        self.assertFalse(hasattr(plain, "applications"))
        self.assertIsNone(declared_property(plain))


if __name__ == "__main__":
    unittest.main()
