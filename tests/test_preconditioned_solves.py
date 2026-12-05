"""Tests for preconditioned CG, MINRES and the matrix-free Fisher trace term.

References come from independent routes: exact ``fractions.Fraction``
elimination written in this file, closed forms, and a frozen copy of the
earlier ``conjugate_gradient`` (``krylov_cg_base_snapshot``) for bit identity.
The probe estimator is compared with the dense trace within a few standard
errors at a fixed seed. [EQ-LINALG-KRY-004], [EQ-LINALG-KRY-011],
[EQ-LINALG-KRY-012], [EQ-MEAS-DES-002], [EQ-MEAS-DES-140].
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import random
import unittest
from fractions import Fraction

import krylov_cg_base_snapshot as base

from uncertis.measurement.design import (
    gaussian_fisher_information,
    gaussian_fisher_trace_term,
    matrix_free_gaussian_fisher_information,
)
from uncertis.numerics.linalg import (
    CallbackOperator,
    DenseOperator,
    DiagonalOperator,
    IdentityOperator,
    ScaledOperator,
    block_jacobi_preconditioner,
    conjugate_gradient,
    jacobi_preconditioner,
    minres,
)


def exact_solve(matrix, rhs):
    """Solve ``A x = b`` exactly in ``Fraction`` arithmetic (pivoting)."""
    n = len(rhs)
    rows = [[Fraction(v) for v in matrix[i]] + [Fraction(rhs[i])] for i in range(n)]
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


def exact_inverse(matrix):
    """Return ``A^-1`` as ``Fraction`` rows by solving unit right-hand sides."""
    n = len(matrix)
    columns = [
        exact_solve(matrix, [1 if i == j else 0 for i in range(n)]) for j in range(n)
    ]
    return [[columns[j][i] for j in range(n)] for i in range(n)]


def exact_matmul(a, b):
    """Multiply two ``Fraction`` matrices."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def residual_norm(matrix, x, rhs):
    """Return ``||b - A x||`` from exact arithmetic on the float entries."""
    total = Fraction(0)
    for row, b in zip(matrix, rhs, strict=True):
        value = Fraction(b) - sum(
            Fraction(a) * Fraction(c) for a, c in zip(row, x, strict=True)
        )
        total += value * value
    return math.sqrt(float(total))


def spd(n, seed, spread=1.0):
    """Return a random SPD matrix ``Q'Q + I`` scaled to a diagonal spread."""
    rng = random.Random(seed)
    g = [[rng.uniform(-1, 1) for _ in range(n)] for _ in range(n)]
    a = [
        [
            sum(g[k][i] * g[k][j] for k in range(n)) + (1.0 if i == j else 0.0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    scale = [spread ** (i / max(n - 1, 1)) for i in range(n)]
    return [[a[i][j] * scale[i] * scale[j] for j in range(n)] for i in range(n)]


def diagonal_plus_laplacian(n, top):
    """Return ``diag(d) + tridiag(-1, 2, -1)`` with ``d`` from 1 to ``top``."""
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a[i][i] = 2.0 + top ** (i / (n - 1))
        if i + 1 < n:
            a[i][i + 1] = a[i + 1][i] = -1.0
    return a


class DefaultBitIdentityTests(unittest.TestCase):
    """The default call equals the frozen earlier module field by field."""

    def compare(self, matrix, rhs, **kwargs):
        """Compare the base and current default calls on one problem."""
        op = DenseOperator(matrix)
        old = base.conjugate_gradient(op, rhs, **kwargs)
        new = conjugate_gradient(op, rhs, **kwargs)
        for field in dataclasses.fields(old):
            self.assertEqual(
                repr(getattr(old, field.name)),
                repr(getattr(new, field.name)),
                field.name,
            )
        self.assertEqual(type(new).__name__, "KrylovResult")
        self.assertFalse(hasattr(new, "preconditioner_applications"))
        return new

    def test_default_call_on_69_cases(self):
        """Check the default call on 69 cases."""
        cases = 0
        for seed in range(12):
            n = 3 + seed % 7
            a = spd(n, seed, spread=10.0 ** (seed % 4))
            b = [random.Random(100 + seed).uniform(-1, 1) for _ in range(n)]
            for kwargs in (
                {},
                {"tolerance": 1e-14},
                {"tolerance": 1e-3, "max_iterations": 3},
                {"verify_residual": True, "tolerance": 1e-15},
                {"initial": [0.1] * n},
            ):
                self.compare(a, b, **kwargs)
                cases += 1
        for n in (2, 4, 6):
            indefinite = [
                [(-1.0) ** i if i == j else 0.0 for j in range(n)] for i in range(n)
            ]
            self.compare(indefinite, [1.0] * n)
            cases += 1
            self.compare(spd(n, n), [0.0] * n)
            cases += 1
            a = spd(n, 50 + n)
            x = [1.0] * n
            self.compare(a, [sum(r[j] * x[j] for j in range(n)) for r in a], initial=x)
            cases += 1
        self.assertEqual(cases, 69)

    def test_breakdown_error_is_unchanged(self):
        """Check breakdown error is unchanged."""
        op = DenseOperator([[1.0, 0.0], [0.0, -1.0]])
        with self.assertRaises(ValueError) as old:
            base.conjugate_gradient(op, [1.0, 1.0], raise_on_breakdown=True)
        with self.assertRaises(ValueError) as new:
            conjugate_gradient(op, [1.0, 1.0], raise_on_breakdown=True)
        self.assertEqual(str(old.exception), str(new.exception))


def recorder(trace):
    """Return a callback that records its arguments and stops at ``k = 3``."""

    def record(k, x, r):
        trace.append((k, x, r))
        return k >= 3

    return record


class CallbackOperatorIdentityTests(unittest.TestCase):
    """The default call equals the frozen module for non-dense operators."""

    def test_callback_and_diagonal_operators_and_every_stop_reason(self):
        """Check bit identity on callback operators, with a callback function."""
        reasons = set()
        for seed in range(24):
            n = 3 + seed % 6
            a = spd(n, 200 + seed, spread=10.0 ** (seed % 5))
            dense = DenseOperator(a)
            if seed % 4 == 3:
                a = [
                    [(-1.0) ** i if i == j else 0.0 for j in range(n)] for i in range(n)
                ]
                dense = DenseOperator(a)
            op = CallbackOperator((n, n), dense.matvec, dense.rmatvec)
            b = [0.0] * n if seed == 5 else [1.0 + i for i in range(n)]
            kwargs = [
                {},
                {"tolerance": 1e-15, "verify_residual": True},
                {"max_iterations": 2},
                {"initial": [1.0] * n},
            ][seed % 4]
            traces = ([], [])
            record_old = recorder(traces[0])
            record_new = recorder(traces[1])
            old = base.conjugate_gradient(
                op,
                b,
                callback=record_old,
                **kwargs,
            )
            new = conjugate_gradient(
                op,
                b,
                callback=record_new,
                **kwargs,
            )
            self.assertEqual(repr(traces[0]), repr(traces[1]))
            # A callback stop is the one deliberate difference: the frozen base
            # reported ``converged = True`` for it, the current code False.
            by_callback = new.stop_reason == "callback"
            for field in dataclasses.fields(old):
                if by_callback and field.name == "converged":
                    self.assertTrue(old.converged)
                    self.assertFalse(new.converged)
                    continue
                self.assertEqual(
                    repr(getattr(old, field.name)), repr(getattr(new, field.name))
                )
            self.assertEqual(type(new).__name__, "KrylovResult")
            reasons.add(new.stop_reason)
        diag = conjugate_gradient(DiagonalOperator([1.0, 2.0]), [1.0, 1.0])
        old_diag = base.conjugate_gradient(DiagonalOperator([1.0, 2.0]), [1.0, 1.0])
        self.assertEqual(repr(diag.solution), repr(old_diag.solution))
        self.assertGreaterEqual(len(reasons), 4)


class PreconditionedCGTests(unittest.TestCase):
    """Preconditioned CG against exact elimination and structure."""

    def test_jacobi_matches_exact_solution_and_cuts_iterations(self):
        """Check jacobi matches exact solution and cuts iterations."""
        n = 60
        a = diagonal_plus_laplacian(n, 1.0e6)
        b = [1.0] * n
        exact = [float(v) for v in exact_solve(a, b)]
        plain = conjugate_gradient(
            DenseOperator(a), b, tolerance=1e-10, max_iterations=2000
        )
        pre = jacobi_preconditioner([a[i][i] for i in range(n)])
        fast = conjugate_gradient(
            DenseOperator(a),
            b,
            tolerance=1e-10,
            max_iterations=2000,
            preconditioner=pre,
        )
        self.assertTrue(plain.converged and fast.converged)
        self.assertLess(fast.iterations * 2, plain.iterations)
        for x in (plain.solution, fast.solution):
            err = max(abs(u - v) for u, v in zip(x, exact, strict=True))
            self.assertLess(err, 1e-8 * max(abs(v) for v in exact))
        self.assertLessEqual(fast.true_residual_norm, 1e-8 * math.sqrt(n))
        self.assertEqual(fast.method, "cg")

    def test_stopping_test_is_the_recursive_unpreconditioned_residual(self):
        """Check stopping test is the recursive unpreconditioned residual."""
        n = 25
        a = diagonal_plus_laplacian(n, 1.0e3)
        b = [math.sin(i + 1.0) for i in range(n)]
        pre = jacobi_preconditioner([a[i][i] for i in range(n)])
        seen = []
        result = conjugate_gradient(
            DenseOperator(a),
            b,
            tolerance=1e-9,
            preconditioner=pre,
            callback=lambda k, x, r: seen.append((tuple(x), r)) is None and False,
        )
        self.assertTrue(result.converged)
        bnorm = math.sqrt(sum(v * v for v in b))
        self.assertLessEqual(result.residual_history[-1], 1e-9 * bnorm)
        for x, recursive in seen:
            self.assertAlmostEqual(
                residual_norm(a, x, b), recursive, delta=1e-9 * bnorm
            )

    def test_application_counts(self):
        """Check application counts."""
        n = 20
        a = diagonal_plus_laplacian(n, 1.0e2)
        pre = jacobi_preconditioner([a[i][i] for i in range(n)])
        done = conjugate_gradient(DenseOperator(a), [1.0] * n, preconditioner=pre)
        self.assertEqual(done.stop_reason, "residual_tolerance")
        # one application before the loop, one per iteration except the last
        self.assertEqual(done.preconditioner_applications, done.iterations)
        capped = conjugate_gradient(
            DenseOperator(a),
            [1.0] * n,
            preconditioner=pre,
            max_iterations=2,
            tolerance=1e-14,
        )
        self.assertEqual(capped.stop_reason, "max_iterations")
        self.assertEqual(capped.preconditioner_applications, 3)
        # operator products: initial residual, one per iteration, final check
        self.assertEqual(done.counts.forward, done.iterations + 2)

    def test_exact_structure_gives_one_iteration(self):
        """Check exact structure gives one iteration."""
        d = [1.0, 7.0, 0.25, 1e4]
        result = conjugate_gradient(
            DiagonalOperator(d),
            [1.0, 2.0, 3.0, 4.0],
            preconditioner=jacobi_preconditioner(operator=DiagonalOperator(d)),
        )
        self.assertEqual(result.iterations, 1)
        self.assertEqual(result.stop_reason, "residual_tolerance")
        blocks = [
            [[4.0, 1.0], [1.0, 3.0]],
            [[2.0, -0.5, 0.0], [-0.5, 2.0, 0.5], [0.0, 0.5, 5.0]],
        ]
        full = [[0.0] * 5 for _ in range(5)]
        for offset, block in ((0, blocks[0]), (2, blocks[1])):
            for i, row in enumerate(block):
                for j, v in enumerate(row):
                    full[offset + i][offset + j] = v
        b = [1.0, -2.0, 0.5, 3.0, 1.0]
        pre = block_jacobi_preconditioner(blocks)
        result = conjugate_gradient(DenseOperator(full), b, preconditioner=pre)
        self.assertEqual(result.iterations, 1)
        exact = [float(v) for v in exact_solve(full, b)]
        self.assertLess(
            max(abs(u - v) for u, v in zip(result.solution, exact, strict=True)), 1e-13
        )

    def test_block_jacobi_on_coupled_blocks(self):
        """Check block jacobi on coupled blocks."""
        n = 40
        a = spd(n, 7)
        for i in range(n):  # make it strongly block dominant
            for j in range(n):
                if i // 8 != j // 8:
                    a[i][j] *= 0.05
        for i in range(n):
            a[i][i] += 3.0
        a = [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]
        blocks = [
            [a[i][j] for j in range(s, s + 8)]
            for s in range(0, n, 8)
            for i in range(s, s + 8)
        ]
        blocks = [blocks[k * 8 : (k + 1) * 8] for k in range(5)]
        b = [1.0] * n
        plain = conjugate_gradient(DenseOperator(a), b, tolerance=1e-10)
        pre = conjugate_gradient(
            DenseOperator(a),
            b,
            tolerance=1e-10,
            preconditioner=block_jacobi_preconditioner(blocks),
        )
        self.assertTrue(pre.converged)
        self.assertLess(pre.iterations, plain.iterations)
        exact = [float(v) for v in exact_solve(a, b)]
        self.assertLess(
            max(abs(u - v) for u, v in zip(pre.solution, exact, strict=True)), 1e-8
        )

    def test_identity_preconditioner_agrees_with_plain(self):
        """Check identity preconditioner agrees with plain."""
        a = spd(8, 3, spread=10.0)
        b = [1.0] * 8
        plain = conjugate_gradient(DenseOperator(a), b)
        same = conjugate_gradient(
            DenseOperator(a), b, preconditioner=IdentityOperator(8)
        )
        self.assertEqual(plain.iterations, same.iterations)
        scale = max(abs(v) for v in plain.solution)
        self.assertLess(
            max(abs(u - v) for u, v in zip(plain.solution, same.solution, strict=True)),
            1e-9 * scale,
        )

    def test_verify_residual_with_preconditioner(self):
        """Check verify residual with preconditioner."""
        n = 30
        a = diagonal_plus_laplacian(n, 1.0e8)
        b = [1.0] * n
        pre = jacobi_preconditioner([a[i][i] for i in range(n)])
        result = conjugate_gradient(
            DenseOperator(a),
            b,
            tolerance=1e-12,
            verify_residual=True,
            preconditioner=pre,
            max_iterations=500,
        )
        self.assertTrue(result.converged)
        self.assertLessEqual(result.true_residual_norm, 1e-11 * math.sqrt(n))

    def test_restart_and_stagnation_with_a_preconditioner(self):
        """Check that a restart applies P to the true residual, and stagnation."""
        n = 30
        a = diagonal_plus_laplacian(n, 1.0e12)
        b = [1.0] * n
        pre = jacobi_preconditioner([a[i][i] for i in range(n)])
        op = DenseOperator(a)
        plain = conjugate_gradient(
            op, b, tolerance=1e-15, preconditioner=pre, max_iterations=500
        )
        checked = conjugate_gradient(
            op,
            b,
            tolerance=1e-15,
            preconditioner=pre,
            max_iterations=500,
            verify_residual=True,
        )
        self.assertTrue(checked.converged)
        # a restart applies P to the true residual in place of the usual
        # application, so the count stays the iterations; the extra products
        # with the operator are the confirmations
        self.assertEqual(plain.preconditioner_applications, plain.iterations)
        self.assertEqual(checked.preconditioner_applications, checked.iterations)
        self.assertGreater(checked.counts.forward, plain.counts.forward)
        self.assertLessEqual(checked.true_residual_norm, 1e-15 * math.sqrt(n) * 1.01)
        stalled = conjugate_gradient(
            op,
            b,
            tolerance=1e-17,
            preconditioner=pre,
            max_iterations=500,
            verify_residual=True,
        )
        self.assertEqual(stalled.stop_reason, "stagnation")
        self.assertFalse(stalled.converged)
        self.assertEqual(stalled.preconditioner_applications, stalled.iterations)
        # more confirmations than the one at the end: restarts happened
        self.assertGreater(stalled.counts.forward, stalled.iterations + 4)

    def test_application_count_at_a_preconditioner_breakdown(self):
        """Check that the breaking application is counted (k + 1)."""
        a = DenseOperator(spd(4, 1))
        calls = []

        def flip(vector):
            calls.append(1)
            sign = 1.0 if len(calls) == 1 else -1.0
            return [sign * v for v in vector]

        late = CallbackOperator((4, 4), flip, flip)
        mid = conjugate_gradient(a, [1.0, 2.0, 3.0, 4.0], preconditioner=late)
        self.assertEqual(mid.stop_reason, "preconditioner_breakdown")
        self.assertEqual(mid.iterations, 1)
        self.assertEqual(mid.preconditioner_applications, mid.iterations + 1)
        first = conjugate_gradient(
            a,
            [1.0, 2.0, 3.0, 4.0],
            preconditioner=ScaledOperator(IdentityOperator(4), -1.0),
        )
        self.assertEqual(first.preconditioner_applications, 1)

    def test_preconditioner_breakdown(self):
        """Check preconditioner breakdown."""
        a = DenseOperator(spd(4, 1))
        b = [1.0, 2.0, 3.0, 4.0]
        negative = ScaledOperator(IdentityOperator(4), -1.0)
        result = conjugate_gradient(a, b, preconditioner=negative)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 0)
        zero = ScaledOperator(IdentityOperator(4), 0.0)
        self.assertEqual(
            conjugate_gradient(a, b, preconditioner=zero).stop_reason,
            "preconditioner_breakdown",
        )
        with self.assertRaisesRegex(ValueError, "preconditioner is not positive"):
            conjugate_gradient(a, b, preconditioner=negative, raise_on_breakdown=True)
        # SPD on the first residual, indefinite afterwards
        calls = []

        def flip(vector):
            calls.append(1)
            sign = 1.0 if len(calls) == 1 else -1.0
            return [sign * v for v in vector]

        late = CallbackOperator((4, 4), flip, flip)
        mid = conjugate_gradient(a, b, preconditioner=late)
        self.assertEqual(mid.stop_reason, "preconditioner_breakdown")
        self.assertEqual(mid.iterations, 1)

    def test_refusals(self):
        """Check refusals."""
        a = DenseOperator(spd(4, 1))
        with self.assertRaises(ValueError):
            conjugate_gradient(a, [1.0] * 4, preconditioner=IdentityOperator(3))
        with self.assertRaises(TypeError):
            conjugate_gradient(a, [1.0] * 4, preconditioner="jacobi")


class PreconditionerBuildTests(unittest.TestCase):
    """Construction, refusals and setup cost."""

    def test_jacobi_apply_and_sources(self):
        """Check jacobi apply and sources."""
        pre = jacobi_preconditioner([2.0, 4.0, 8.0])
        self.assertEqual(pre.matvec([2.0, 2.0, 2.0]), (1.0, 0.5, 0.25))
        self.assertEqual(pre.rmatvec([2.0, 2.0, 2.0]), (1.0, 0.5, 0.25))
        from_op = jacobi_preconditioner(operator=DiagonalOperator([2.0, 4.0, 8.0]))
        self.assertEqual(from_op.diagonal, pre.diagonal)
        self.assertEqual(pre.setup_cost.entries_checked, 3)
        self.assertEqual(pre.setup_cost.blocks_factored, 0)
        self.assertEqual(pre.setup_cost.factor_terms, 0)

    def test_jacobi_refusals(self):
        """Check jacobi refusals."""
        for bad in ([1.0, 0.0], [1.0, -2.0], [1.0, math.nan], [math.inf], []):
            with self.assertRaises(ValueError):
                jacobi_preconditioner(bad)
        with self.assertRaises(ValueError):
            jacobi_preconditioner()
        with self.assertRaises(ValueError):
            jacobi_preconditioner([1.0], operator=DiagonalOperator([1.0]))
        with self.assertRaises(TypeError):
            jacobi_preconditioner(operator=DenseOperator([[1.0, 0.0], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            jacobi_preconditioner(operator=DiagonalOperator([1.0, -1.0]))

    def test_block_apply_matches_exact_inverse(self):
        """Check block apply matches exact inverse."""
        blocks = [
            [[4.0, 1.0], [1.0, 3.0]],
            [[2.0, -0.5, 0.0], [-0.5, 2.0, 0.5], [0.0, 0.5, 5.0]],
        ]
        pre = block_jacobi_preconditioner(blocks)
        r = [1.0, -2.0, 0.5, 3.0, 1.0]
        got = pre.matvec(r)
        expected = []
        offset = 0
        for block in blocks:
            inv = exact_inverse(block)
            size = len(block)
            expected += [
                sum(inv[i][j] * Fraction(r[offset + j]) for j in range(size))
                for i in range(size)
            ]
            offset += size
        for g, e in zip(got, expected, strict=True):
            self.assertAlmostEqual(g, float(e), delta=1e-14)
        self.assertEqual(pre.block_sizes, (2, 3))
        self.assertEqual(pre.shape, (5, 5))

    def test_block_setup_cost_is_the_enumerated_term_count(self):
        """Check block setup cost is the enumerated term count."""
        sizes = (1, 2, 5, 7)
        blocks = [
            [[float(i == j) * 3.0 + 0.1 for j in range(s)] for i in range(s)]
            for s in sizes
        ]
        pre = block_jacobi_preconditioner(blocks)
        terms = 0
        for s in sizes:
            for row in range(s):
                terms += sum(range(row)) + row  # column c < row costs c terms
        self.assertEqual(pre.setup_cost.factor_terms, terms)
        self.assertEqual(pre.setup_cost.blocks_factored, 4)
        self.assertEqual(pre.setup_cost.apply_terms, sum(s * (s + 1) for s in sizes))

    def test_block_refusals(self):
        """Check block refusals."""
        with self.assertRaisesRegex(ValueError, "block 1"):
            block_jacobi_preconditioner([[[2.0]], [[1.0, 2.0], [2.0, 1.0]]])
        with self.assertRaisesRegex(ValueError, "block 0"):
            block_jacobi_preconditioner([[[1.0, 0.5], [0.0, 1.0]]])
        with self.assertRaises(ValueError):
            block_jacobi_preconditioner([[[0.0]]])
        with self.assertRaises(ValueError):
            block_jacobi_preconditioner([])
        with self.assertRaises(ValueError):
            block_jacobi_preconditioner([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        with self.assertRaises(ValueError):
            block_jacobi_preconditioner([[[math.nan]]])


def rotation(n, seed):
    """Return an orthonormal basis (rows) by Gram-Schmidt on uniform draws."""
    rng = random.Random(seed)
    basis = []
    for _ in range(n):
        v = [rng.uniform(-1.0, 1.0) for _ in range(n)]
        for u in basis:
            c = math.fsum(x * y for x, y in zip(v, u, strict=True))
            v = [x - c * y for x, y in zip(v, u, strict=True)]
        norm = math.sqrt(math.fsum(x * x for x in v))
        basis.append([x / norm for x in v])
    return basis


def from_spectrum(eigenvalues, q):
    """Return the symmetric matrix ``Q' diag(eig) Q`` for orthonormal rows ``Q``."""
    n = len(eigenvalues)
    a = [
        [
            math.fsum(q[k][i] * eigenvalues[k] * q[k][j] for k in range(n))
            for j in range(n)
        ]
        for i in range(n)
    ]
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def exact_krylov_minres_residuals(matrix, rhs, steps):
    """Return the exact minimum residual norms over the Krylov spaces.

    The least-squares problem ``min ||r_0 - A K_k c||`` on the power basis is
    solved from the normal equations in ``Fraction`` arithmetic.
    """
    a = [[Fraction(v) for v in row] for row in matrix]
    r0 = [Fraction(v) for v in rhs]
    n = len(rhs)

    def mv(v):
        return [sum(a[i][j] * v[j] for j in range(n)) for i in range(n)]

    krylov = [r0]
    for _ in range(steps - 1):
        krylov.append(mv(krylov[-1]))
    images = [mv(v) for v in krylov]
    out = []
    for k in range(1, steps + 1):
        gram = [
            [sum(x * y for x, y in zip(ci, cj, strict=True)) for cj in images[:k]]
            for ci in images[:k]
        ]
        h = [sum(x * y for x, y in zip(ci, r0, strict=True)) for ci in images[:k]]
        c = exact_solve(gram, h)
        res = [r0[i] - sum(c[t] * images[t][i] for t in range(k)) for i in range(n)]
        out.append(math.sqrt(float(sum(v * v for v in res))))
    return out


def indefinite_tridiagonal(n):
    """Return a symmetric indefinite tridiagonal matrix with exact entries."""
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a[i][i] = float((-1) ** i * (i + 1)) / 2.0
        if i + 1 < n:
            a[i][i + 1] = a[i + 1][i] = 0.5
    return a


class MinresTests(unittest.TestCase):
    """MINRES against exact ``Fraction`` solutions and its refusals."""

    def test_indefinite_diagonal_exact(self):
        """Check indefinite diagonal exact."""
        d = [3.0, -2.0, 0.5, -0.25, 8.0]
        b = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = minres(DiagonalOperator(d), b, tolerance=1e-14)
        expected = [Fraction(bi) / Fraction(di) for bi, di in zip(b, d, strict=True)]
        for g, e in zip(result.solution, expected, strict=True):
            self.assertAlmostEqual(g, float(e), delta=1e-12)
        self.assertEqual(result.method, "minres")
        self.assertTrue(result.converged)
        # exact arithmetic needs at most 5 steps (5 distinct eigenvalues);
        # rounding costs a little orthogonality, so allow two more
        self.assertLessEqual(result.iterations, len(d) + 2)

    def test_indefinite_tridiagonal_exact(self):
        """Check indefinite tridiagonal exact."""
        for n in (4, 9, 16):
            a = indefinite_tridiagonal(n)
            b = [math.cos(i) for i in range(n)]
            result = minres(DenseOperator(a), b, tolerance=1e-13)
            exact = [float(v) for v in exact_solve(a, [Fraction(v) for v in b])]
            scale = max(abs(v) for v in exact)
            self.assertLess(
                max(abs(u - v) for u, v in zip(result.solution, exact, strict=True)),
                1e-9 * scale,
                n,
            )
            self.assertTrue(result.converged)
            self.assertLessEqual(result.iterations, n + 2)

    def test_residual_history_and_true_residual(self):
        """Check residual history and true residual."""
        n = 12
        a = indefinite_tridiagonal(n)
        b = [1.0] * n
        result = minres(DenseOperator(a), b, tolerance=1e-12)
        history = result.residual_history
        for earlier, later in itertools.pairwise(history):
            self.assertLessEqual(later, earlier * (1.0 + 1e-12))
        self.assertAlmostEqual(history[0], math.sqrt(n), places=12)
        self.assertAlmostEqual(
            result.true_residual_norm,
            residual_norm(a, result.solution, b),
            delta=1e-12,
        )
        self.assertAlmostEqual(
            result.true_residual_norm, result.residual_norm, delta=1e-9
        )
        # products: two for the probe, initial residual, one per iteration, the
        # true-residual check when the recursive test fires, final
        self.assertEqual(result.stop_reason, "residual_tolerance")
        self.assertEqual(result.counts.forward, result.iterations + 5)
        self.assertTrue(math.isnan(result.normal_residual_norm))
        self.assertGreaterEqual(result.condition_estimate, 1.0)

    def test_spd_agrees_with_cg(self):
        """Check spd agrees with cg."""
        a = spd(10, 5, spread=10.0)
        b = [1.0] * 10
        m = minres(DenseOperator(a), b, tolerance=1e-12)
        c = conjugate_gradient(DenseOperator(a), b, tolerance=1e-12)
        scale = max(abs(v) for v in c.solution)
        self.assertLess(
            max(abs(u - v) for u, v in zip(m.solution, c.solution, strict=True)),
            1e-8 * scale,
        )

    def test_start_vector_and_trivial_cases(self):
        """Check start vector and trivial cases."""
        a = indefinite_tridiagonal(6)
        b = [1.0, -1.0, 2.0, 0.0, 1.0, 3.0]
        exact = [float(v) for v in exact_solve(a, b)]
        start = minres(DenseOperator(a), b, initial=[0.5] * 6, tolerance=1e-13)
        self.assertLess(
            max(abs(u - v) for u, v in zip(start.solution, exact, strict=True)), 1e-9
        )
        solved = minres(DenseOperator(a), b, initial=exact)
        self.assertIn(solved.stop_reason, ("exact", "residual_tolerance"))
        zero = minres(DenseOperator(a), [0.0] * 6)
        self.assertEqual(zero.stop_reason, "zero_rhs")
        self.assertEqual(zero.solution, (0.0,) * 6)
        self.assertEqual(zero.iterations, 0)
        one = minres(DenseOperator([[-4.0]]), [2.0])
        self.assertAlmostEqual(one.solution[0], -0.5, places=14)
        self.assertEqual(
            one.counts.forward, 4
        )  # no probe for n = 1; residual, step, check, final

    def test_budget_callback_and_inconsistent_system(self):
        """Check budget callback and inconsistent system."""
        a = indefinite_tridiagonal(20)
        capped = minres(DenseOperator(a), [1.0] * 20, max_iterations=3, tolerance=1e-14)
        self.assertEqual(capped.stop_reason, "max_iterations")
        self.assertFalse(capped.converged)
        self.assertEqual(capped.iterations, 3)
        stopped = minres(DenseOperator(a), [1.0] * 20, callback=lambda k, x, r: k >= 2)
        self.assertEqual(stopped.stop_reason, "callback")
        self.assertEqual(stopped.iterations, 2)
        singular = DiagonalOperator([1.0, 0.0])
        broken = minres(singular, [1.0, 1.0])
        self.assertEqual(broken.stop_reason, "breakdown")
        self.assertFalse(broken.converged)
        self.assertAlmostEqual(broken.true_residual_norm, 1.0, places=12)
        with self.assertRaisesRegex(ValueError, "breakdown"):
            minres(singular, [1.0, 1.0], raise_on_breakdown=True)
        consistent = minres(singular, [2.0, 0.0])
        self.assertEqual(consistent.solution[0], 2.0)

    def test_refusals(self):
        """Check refusals."""
        skew = DenseOperator([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            minres(skew, [1.0, 1.0, 1.0])
        # the probe can be switched off
        result = minres(
            skew, [1.0, 1.0, 1.0], symmetry_tolerance=None, max_iterations=2
        )
        self.assertEqual(result.method, "minres")
        with self.assertRaises(ValueError):
            minres(DenseOperator([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), [1.0, 2.0])
        with self.assertRaises(ValueError):
            minres(DiagonalOperator([1.0, 2.0]), [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            minres(DiagonalOperator([1.0, 2.0]), [1.0, 2.0], tolerance=-1.0)
        with self.assertRaises(ValueError):
            minres(DiagonalOperator([1.0, 2.0]), [1.0, 2.0], max_iterations=0)
        with self.assertRaises(TypeError):
            minres(DiagonalOperator([1.0, 2.0]), [1.0, 2.0], raise_on_breakdown=1)
        with self.assertRaises(ValueError):
            minres(DiagonalOperator([1.0, 2.0]), [1.0, math.nan])


class MinresHardCaseTests(unittest.TestCase):
    """Ill-conditioned and singular cases: the stop reason must be honest."""

    def test_iterates_match_the_exact_krylov_minimum(self):
        """Check the recursive residual against exact minimum residuals."""
        d = [3.0, -2.0, 0.5, -0.25, 8.0, -1.0, 1.5]
        b = [1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 0.5]
        a = [[d[i] if i == j else 0.0 for j in range(7)] for i in range(7)]
        result = minres(DenseOperator(a), b, tolerance=1e-13)
        exact = exact_krylov_minres_residuals(a, b, 6)
        for k, value in enumerate(exact, start=1):
            self.assertAlmostEqual(
                result.residual_history[k],
                value,
                delta=1e-10 * result.residual_history[0],
            )

    def test_a_converged_run_has_a_small_true_residual(self):
        """Check that converged runs satisfy the true-residual bound."""
        checked = 0
        flagged = 0
        for seed in range(6):
            q = rotation(6, 50 + seed)
            for e in (1e-8, 1e-11, 1e-12, 1e-13):
                a = from_spectrum([2.0, -1.5, 1.0, -0.5, e, -e], q)
                b = [1.0, 0.3, -0.2, 0.8, -1.0, 0.5]
                bnorm = math.sqrt(math.fsum(v * v for v in b))
                result = minres(DenseOperator(a), b, tolerance=1e-2)
                if result.converged:
                    checked += 1
                    self.assertLessEqual(result.true_residual_norm, 10 * 1e-2 * bnorm)
                if result.stop_reason == "true_residual_check":
                    flagged += 1
                    self.assertFalse(result.converged)
                    self.assertLessEqual(result.residual_norm, 1e-2 * bnorm)
                    self.assertGreater(result.true_residual_norm, 10 * 1e-2 * bnorm)
        self.assertGreater(checked, 0)
        self.assertGreater(flagged, 0)

    def test_singular_consistent_is_solved(self):
        """Check a rotated singular operator with a consistent right-hand side."""
        q = rotation(5, 9)
        a = from_spectrum([2.0, -1.0, 0.0, 0.5, -3.0], q)
        coefficients = [1.0, 1.0, 0.0, 1.0, 1.0]
        b = [math.fsum(q[k][i] * coefficients[k] for k in range(5)) for i in range(5)]
        result = minres(DenseOperator(a), b, tolerance=1e-12)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.true_residual_norm, 1e-10)

    def test_singular_inconsistent_is_never_reported_converged(self):
        """Check rotated singular operators with an inconsistent right-hand side."""
        reasons = set()
        for n in (6, 12):
            for seed in range(4):
                rng = random.Random(seed)
                eig = [
                    rng.choice([-1, 1]) * rng.uniform(0.5, 10.0) for _ in range(n - 1)
                ]
                q = rotation(n, 100 + seed)
                a = from_spectrum(eig + [0.0], q)
                b = [math.fsum(q[k][i] for k in range(n)) for i in range(n)]
                result = minres(DenseOperator(a), b, tolerance=1e-12)
                reasons.add(result.stop_reason)
                self.assertFalse(result.converged, (n, seed))
                self.assertIn(
                    result.stop_reason,
                    ("breakdown", "max_iterations", "true_residual_check"),
                )
                if result.stop_reason == "breakdown":
                    # least-squares floor: the component of b along the null vector
                    self.assertAlmostEqual(result.true_residual_norm, 1.0, delta=1e-6)
        self.assertTrue(
            reasons <= {"breakdown", "max_iterations", "true_residual_check"}
        )

    def test_exactly_diagonal_singular_system_breaks_down(self):
        """Check the case the breakdown test is able to catch."""
        result = minres(DiagonalOperator([1.0, 0.0]), [1.0, 1.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertAlmostEqual(result.true_residual_norm, 1.0, places=12)


POINTS = [0.0, 0.3, 0.7, 1.1, 1.8, 2.0]


def kernel_parts(ell):
    """Return the exponential kernel and its derivative in the length scale."""
    n = len(POINTS)
    k = [
        [math.exp(-abs(POINTS[i] - POINTS[j]) / ell) for j in range(n)]
        for i in range(n)
    ]
    dk = [
        [abs(POINTS[i] - POINTS[j]) / ell**2 * k[i][j] for j in range(n)]
        for i in range(n)
    ]
    return k, dk


def covariance_case(ell=0.8, sigma2=2.0, nugget=0.3):
    """Return ``R``, ``dR/dsigma2`` and ``dR/dell`` as float matrices."""
    k, dk = kernel_parts(ell)
    n = len(POINTS)
    r = [
        [sigma2 * k[i][j] + (nugget if i == j else 0.0) for j in range(n)]
        for i in range(n)
    ]
    d_sigma = k
    d_ell = [[sigma2 * dk[i][j] for j in range(n)] for i in range(n)]
    return r, [d_sigma, d_ell]


def dense_trace_matrix(r, derivatives):
    """Return ``tr(R^-1 R_i R^-1 R_j)`` from exact rational arithmetic."""
    inverse = exact_inverse(r)
    products = [
        exact_matmul(inverse, [[Fraction(v) for v in row] for row in d])
        for d in derivatives
    ]
    size = len(r)
    return [
        [
            float(
                sum(
                    products[i][a][b] * products[j][b][a]
                    for a in range(size)
                    for b in range(size)
                )
            )
            for j in range(len(derivatives))
        ]
        for i in range(len(derivatives))
    ]


class FisherTraceTests(unittest.TestCase):
    """The probe estimator against the dense formula and its structure."""

    def test_close_to_dense_within_standard_errors(self):
        """Check close to dense within standard errors."""
        r, derivatives = covariance_case()
        exact = dense_trace_matrix(r, derivatives)
        est = gaussian_fisher_trace_term(
            DenseOperator(r),
            [DenseOperator(d) for d in derivatives],
            probes=400,
            seed=11,
            tolerance=1e-12,
        )
        for i in range(2):
            for j in range(2):
                gap = abs(est.trace_matrix[i][j] - exact[i][j])
                self.assertLessEqual(gap, 4.0 * est.standard_error[i][j], (i, j))
                self.assertGreater(est.standard_error[i][j], 0.0)
        self.assertEqual(est.trace_matrix[0][1], est.trace_matrix[1][0])
        self.assertLess(est.asymmetry_z, 4.0)
        self.assertEqual(est.unconverged_solves, 0)
        for i in range(2):
            for j in range(2):
                self.assertEqual(est.variance_term[i][j], 0.5 * est.trace_matrix[i][j])

    def test_solve_and_product_counts(self):
        """Check solve and product counts."""
        r, derivatives = covariance_case()
        probes = 7
        est = gaussian_fisher_trace_term(
            DenseOperator(r),
            [DenseOperator(d) for d in derivatives],
            probes=probes,
            seed=1,
        )
        self.assertEqual(est.solves, probes * 3)
        self.assertEqual(est.probes, probes)
        # two products per probe plus the two-product symmetry probe
        self.assertEqual(
            [c.forward for c in est.derivative_counts], [2 * probes + 2, 2 * probes + 2]
        )
        # every solve costs its iterations plus a start residual and a final
        # check; the symmetry probe of R adds two
        self.assertEqual(
            est.covariance_counts.forward, est.solver_iterations + 2 * est.solves + 2
        )
        self.assertEqual(est.preconditioner_applications, 0)

    def test_diagonal_covariance_is_exact(self):
        """Check diagonal covariance is exact."""
        # With R and every R_i diagonal, R^-1 R_i R^-1 R_j is diagonal, so
        # z' M z = sum_a M_aa z_a^2 = tr(M) for every probe: no probe noise.
        r = [2.0, 0.5, 4.0, 1.5]
        d1 = [1.0, 0.25, -2.0, 0.5]
        d2 = [0.3, 1.0, 0.0, -1.0]
        est = gaussian_fisher_trace_term(
            DiagonalOperator(r),
            [DiagonalOperator(d1), DiagonalOperator(d2)],
            probes=5,
            seed=3,
            tolerance=1e-13,
            preconditioner=jacobi_preconditioner(r),
        )
        derivs = [d1, d2]
        for i in range(2):
            for j in range(2):
                exact = sum(
                    Fraction(derivs[i][a])
                    * Fraction(derivs[j][a])
                    / Fraction(r[a]) ** 2
                    for a in range(4)
                )
                self.assertAlmostEqual(
                    est.trace_matrix[i][j],
                    float(exact),
                    delta=1e-12 * max(1.0, abs(float(exact))),
                )
                self.assertLess(est.standard_error[i][j], 1e-12)
        self.assertGreater(est.preconditioner_applications, 0)
        # preconditioned solves of a diagonal system take one iteration each
        self.assertEqual(est.solver_iterations, est.solves)

    def test_diagonal_covariance_is_exact_without_a_preconditioner(self):
        """Check the exactness claim on the plain CG path."""
        r = [2.0, 0.5, 4.0, 1.5]
        d1 = [1.0, 0.25, -2.0, 0.5]
        est = gaussian_fisher_trace_term(
            DiagonalOperator(r),
            [DiagonalOperator(d1)],
            probes=5,
            seed=3,
            tolerance=1e-12,
        )
        exact = sum(Fraction(d1[a]) ** 2 / Fraction(r[a]) ** 2 for a in range(4))
        self.assertAlmostEqual(est.trace_matrix[0][0], float(exact), delta=1e-10)
        self.assertLess(est.standard_error[0][0], 1e-10)
        self.assertEqual(est.preconditioner_applications, 0)

    def test_commuting_pair_has_no_asymmetry_signal(self):
        """Check that rounding noise in exactly symmetric pairs reads as zero."""
        pts = [0.1 * i**1.3 for i in range(8)]
        k = [[math.exp(-((x - y) ** 2) / (2 * 0.6**2)) for y in pts] for x in pts]
        r = [
            [2.0 * k[i][j] + (0.3 if i == j else 0.0) for j in range(8)]
            for i in range(8)
        ]
        eye = [[float(i == j) for j in range(8)] for i in range(8)]
        est = gaussian_fisher_trace_term(
            DenseOperator(r),
            [DenseOperator(k), DenseOperator(eye)],
            probes=400,
            seed=5,
            tolerance=1e-12,
        )
        self.assertEqual(est.unconverged_solves, 0)
        self.assertEqual(est.asymmetry_z, 0.0)
        dense = dense_trace_matrix(r, [k, eye])
        for i in range(2):
            for j in range(2):
                gap = abs(est.trace_matrix[i][j] - dense[i][j])
                self.assertLessEqual(gap, 4.0 * est.standard_error[i][j])

    def test_asymmetry_does_not_flag_unfinished_solves(self):
        """Check the documented limit: the asymmetry is not a convergence guard."""
        rng = random.Random(9)

        def sym():
            g = [[rng.uniform(-1, 1) for _ in range(7)] for _ in range(7)]
            return [[0.5 * (g[i][j] + g[j][i]) for j in range(7)] for i in range(7)]

        r = spd(7, 4)
        derivatives = [sym(), sym()]
        dense = dense_trace_matrix(r, derivatives)
        est = gaussian_fisher_trace_term(
            DenseOperator(r),
            [DenseOperator(d) for d in derivatives],
            probes=400,
            seed=5,
            tolerance=1e-12,
            max_iterations=1,
            require_converged=False,
        )
        self.assertEqual(est.unconverged_solves, est.solves)
        worst = max(
            abs(est.trace_matrix[i][j] - dense[i][j]) / est.standard_error[i][j]
            for i in range(2)
            for j in range(2)
        )
        self.assertGreater(worst, 10.0)
        self.assertLess(est.asymmetry_z, 5.0)

    def test_mean_derivative_length_is_checked_before_any_solve(self):
        """Check that a wrong number of mean vectors fails before the probes run."""
        from uncertis.numerics.linalg import CountingOperator

        r, derivatives = covariance_case()
        counted = CountingOperator(DenseOperator(r))
        with self.assertRaises(ValueError):
            matrix_free_gaussian_fisher_information(
                [[1.0] * 6], counted, [DenseOperator(d) for d in derivatives], probes=50
            )
        self.assertEqual(counted.counts.forward, 0)
        with self.assertRaises(ValueError):
            matrix_free_gaussian_fisher_information(
                [[1.0] * 5, [1.0] * 5],
                counted,
                [DenseOperator(d) for d in derivatives],
                probes=50,
            )
        self.assertEqual(counted.counts.forward, 0)

    def test_preconditioner_does_not_change_the_estimate(self):
        """Check preconditioner does not change the estimate."""
        r, derivatives = covariance_case()
        ops = [DenseOperator(d) for d in derivatives]
        plain = gaussian_fisher_trace_term(
            DenseOperator(r), ops, probes=20, seed=5, tolerance=1e-13
        )
        pre = gaussian_fisher_trace_term(
            DenseOperator(r),
            ops,
            probes=20,
            seed=5,
            tolerance=1e-13,
            preconditioner=jacobi_preconditioner([r[i][i] for i in range(6)]),
        )
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    plain.trace_matrix[i][j], pre.trace_matrix[i][j], delta=1e-8
                )

    def test_seed_reproducibility(self):
        """Check seed reproducibility."""
        r, derivatives = covariance_case()
        ops = [DenseOperator(d) for d in derivatives]
        one = gaussian_fisher_trace_term(DenseOperator(r), ops, probes=5, seed=2)
        two = gaussian_fisher_trace_term(DenseOperator(r), ops, probes=5, seed=2)
        other = gaussian_fisher_trace_term(DenseOperator(r), ops, probes=5, seed=3)
        self.assertEqual(one.trace_matrix, two.trace_matrix)
        self.assertNotEqual(one.trace_matrix, other.trace_matrix)

    def test_nonsymmetric_operators_are_refused(self):
        """Check nonsymmetric operators are refused."""
        r, derivatives = covariance_case()
        skew = [[1.0 if j > i else 0.0 for j in range(6)] for i in range(6)]
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            gaussian_fisher_trace_term(
                DenseOperator(r),
                [DenseOperator(derivatives[0]), DenseOperator(skew)],
                probes=3,
            )
        lopsided = [row[:] for row in r]
        lopsided[0][5] += 0.5
        with self.assertRaisesRegex(ValueError, "not symmetric"):
            gaussian_fisher_trace_term(
                DenseOperator(lopsided),
                [DenseOperator(derivatives[0])],
                probes=3,
            )
        # the probe can be switched off
        est = gaussian_fisher_trace_term(
            DenseOperator(r),
            [DenseOperator(derivatives[0]), DenseOperator(skew)],
            probes=3,
            symmetry_tolerance=None,
            require_converged=False,
        )
        self.assertEqual(est.derivative_counts[0].forward, 6)

    def test_matrix_free_information_matches_dense_routine(self):
        """Check matrix free information matches dense routine."""
        r, derivatives = covariance_case()
        mus = [[1.0, 0.5, -0.2, 0.3, 0.0, 1.0], [0.0, 1.0, 2.0, -1.0, 0.5, 0.1]]
        dense = gaussian_fisher_information(mus, r, derivatives)
        free = matrix_free_gaussian_fisher_information(
            mus,
            DenseOperator(r),
            [DenseOperator(d) for d in derivatives],
            probes=400,
            seed=11,
            tolerance=1e-12,
        )
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    free.information.mean_term[i][j], dense.mean_term[i][j], delta=1e-8
                )
                gap = abs(
                    free.information.variance_term[i][j] - dense.variance_term[i][j]
                )
                self.assertLessEqual(gap, 4.0 * 0.5 * free.trace.standard_error[i][j])
                self.assertAlmostEqual(
                    free.information.total[i][j],
                    free.information.mean_term[i][j]
                    + free.information.variance_term[i][j],
                    places=14,
                )
        self.assertEqual(free.mean_solves, 2)
        self.assertEqual(free.total_solves, free.trace.solves + 2)

    def test_refusals(self):
        """Check refusals."""
        r, derivatives = covariance_case()
        ops = [DenseOperator(d) for d in derivatives]
        with self.assertRaises(ValueError):
            gaussian_fisher_trace_term(DenseOperator(r), [])
        with self.assertRaises(ValueError):
            gaussian_fisher_trace_term(DenseOperator(r), [DiagonalOperator([1.0, 2.0])])
        with self.assertRaises(ValueError):
            gaussian_fisher_trace_term(DenseOperator(r), ops, probes=0)
        with self.assertRaises(ValueError):
            gaussian_fisher_trace_term(
                DenseOperator([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), ops
            )
        with self.assertRaises(TypeError):
            gaussian_fisher_trace_term(DenseOperator(r), ops, require_converged=1)
        with self.assertRaisesRegex(ValueError, "did not converge"):
            gaussian_fisher_trace_term(
                DenseOperator(r), ops, probes=2, max_iterations=1, tolerance=1e-14
            )
        soft = gaussian_fisher_trace_term(
            DenseOperator(r),
            ops,
            probes=2,
            max_iterations=1,
            tolerance=1e-14,
            require_converged=False,
        )
        self.assertGreater(soft.unconverged_solves, 0)
        with self.assertRaises(ValueError):
            matrix_free_gaussian_fisher_information([[1.0] * 6], DenseOperator(r), ops)


if __name__ == "__main__":
    unittest.main()
