"""Tests of the KKT linear algebra and the equality-constrained QP (ADR-0386).

Every expected value comes from an independent route: exact ``Fraction``
arithmetic written in this file (a Gaussian solve, an exact reconstruction of
``P A P'``, an inertia by Lagrange congruence diagonalization), closed forms
derived in the ADR, or manufactured solutions whose right-hand sides are
built by explicit loops. Nothing is taken from the modules under test.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from unittest import mock

from uncertis.numerics.linalg import (
    CallbackOperator,
    DenseOperator,
    DiagonalOperator,
    SaddlePointOperator,
    SchurComplementOperator,
    adjoint_test,
    analyze_equality_constraints,
    assemble_kkt_matrix,
    cholesky,
    cholesky_solve,
    conjugate_gradient,
    materialize,
    minres,
    solve_saddle_point_minres,
    solve_symmetric_indefinite,
    symmetric_indefinite_factorization,
)
from uncertis.numerics.optimize import kkt_residual, solve_equality_qp

F = Fraction


def exact_solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a square system exactly by Gaussian elimination with row swaps."""
    n = len(matrix)
    a = [[*row, rhs[i]] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = next(i for i in range(k, n) if a[i][k] != 0)
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            a[i] = [u - factor * v for u, v in zip(a[i], a[k], strict=True)]
    x = [F(0)] * n
    for k in range(n - 1, -1, -1):
        tail = sum((a[k][j] * x[j] for j in range(k + 1, n)), F(0))
        x[k] = (a[k][n] - tail) / a[k][k]
    return x


def exact_inertia(matrix: list[list[float]]) -> tuple[int, int, int]:
    """Return the inertia by exact Lagrange congruence diagonalization."""
    a = [[F(v) for v in row] for row in matrix]
    positive = negative = zero = 0
    while a:
        n = len(a)
        k = next((i for i in range(n) if a[i][i] != 0), None)
        if k is None:
            pair = next(
                ((i, j) for i in range(n) for j in range(i + 1, n) if a[i][j] != 0),
                None,
            )
            if pair is None:
                zero += n
                break
            i, j = pair
            for c in range(n):
                a[i][c] += a[j][c]
            for r in range(n):
                a[r][i] += a[r][j]
            k = i
        d = a[k][k]
        if d > 0:
            positive += 1
        else:
            negative += 1
        a = [
            [a[r][c] - a[r][k] * a[k][c] / d for c in range(n) if c != k]
            for r in range(n)
            if r != k
        ]
    return positive, negative, zero


def random_symmetric(rng: random.Random, n: int, sparse: bool) -> list[list[float]]:
    """Return a random symmetric matrix with small dyadic entries."""
    choices = [0, 0, 0, 1, -1, 2, -3, 0.5, 4] if sparse else [1, -1, 2, -2, 0.5, 3]
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            a[i][j] = a[j][i] = float(rng.choice(choices))
    return a


def kkt_exact(
    h: list[list[float]], a: list[list[float]], q: list[float], b: list[float]
) -> tuple[list[Fraction], list[Fraction]]:
    """Solve ``[H A'; A 0][x; lambda] = [-q; b]`` exactly."""
    n, m = len(h), len(a)
    matrix = [
        [F(v) for v in row] + [F(a[k][i]) for k in range(m)] for i, row in enumerate(h)
    ]
    matrix += [[F(v) for v in row] + [F(0)] * m for row in a]
    rhs = [F(-v) for v in q] + [F(v) for v in b]
    solution = exact_solve(matrix, rhs)
    return solution[:n], solution[n:]


class IndefiniteFactorizationTests(unittest.TestCase):
    """Pivoted symmetric factorization: reconstruction, inertia, solves."""

    def reconstruction_error(self, a: list[list[float]]) -> float:
        """Return the exact max error of ``L D L'`` against ``P (S A S) P'``."""
        f = symmetric_indefinite_factorization(a)
        n = len(a)
        d = [[F(0)] * n for _ in range(n)]
        position = 0
        for block in f.blocks:
            for i, row in enumerate(block):
                for j, value in enumerate(row):
                    d[position + i][position + j] = F(value)
            position += len(block)
        lower = [[F(v) for v in row] for row in f.lower]
        p = f.permutation
        self.assertEqual(sorted(p), list(range(n)))
        worst = F(0)
        for i in range(n):
            for j in range(n):
                entry = sum(
                    (
                        lower[i][k] * d[k][c] * lower[j][c]
                        for k in range(n)
                        for c in range(n)
                        if lower[i][k] != 0 and lower[j][c] != 0
                    ),
                    F(0),
                )
                scaled = F(f.scaling[p[i]]) * F(a[p[i]][p[j]]) * F(f.scaling[p[j]])
                worst = max(worst, abs(entry - scaled))
        return float(worst)

    def test_reconstruction_and_inertia_on_random_matrices(self) -> None:
        """P A P' = L D L' exactly (to the drop size) and the inertia agrees (MI-21)."""
        rng = random.Random(20261204)
        counted_two = 0
        for n in range(1, 8):
            for trial in range(60):
                a = random_symmetric(rng, n, sparse=trial % 2 == 0)
                f = symmetric_indefinite_factorization(a)
                self.assertLessEqual(self.reconstruction_error(a), 1e-12)
                self.assertEqual(f.inertia, exact_inertia(a), msg=repr(a))
                self.assertEqual(sum(f.inertia), n)
                counted_two += f.two_by_two
        self.assertGreater(counted_two, 0)

    def test_two_by_two_pivot_is_indefinite(self) -> None:
        """The matrix [[0,1],[1,0]] needs one 2x2 pivot of negative determinant."""
        f = symmetric_indefinite_factorization([[0.0, 1.0], [1.0, 0.0]])
        self.assertEqual(f.two_by_two, 1)
        self.assertEqual(f.inertia, (1, 1, 0))
        for block in f.blocks:
            if len(block) == 2:
                (p, q), (_, r) = block
                self.assertLess(p * r - q * q, 0.0)

    def test_solves_match_exact_solution(self) -> None:
        """Solutions of random indefinite systems agree with the exact ones."""
        rng = random.Random(7)
        checked = 0
        for n in range(2, 8):
            for _ in range(40):
                a = random_symmetric(rng, n, sparse=False)
                b = [float(rng.choice([1, -2, 3, 0.5])) for _ in range(n)]
                try:
                    exact = exact_solve(
                        [[F(v) for v in r] for r in a], [F(v) for v in b]
                    )
                except StopIteration:
                    continue
                if not all(abs(v) < 1e3 for v in exact):
                    continue
                solved = solve_symmetric_indefinite(a, b)
                for u, v in zip(solved.solution, exact, strict=True):
                    self.assertAlmostEqual(u, float(v), delta=1e-9 * (1 + abs(v)))
                self.assertLess(solved.backward_error, 1e-12)
                checked += 1
        self.assertGreater(checked, 100)

    def test_singular_matrix_is_reported_and_refused(self) -> None:
        """A zero eigenvalue is counted; a solve is refused, not shifted."""
        a = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, -2.0]]
        f = symmetric_indefinite_factorization(a)
        self.assertEqual(f.inertia, (1, 1, 1))
        self.assertEqual(f.zero_pivots, 1)
        with self.assertRaises(ValueError):
            f.solve([1.0, 0.0, 1.0])
        with self.assertRaises(ValueError):
            solve_symmetric_indefinite(a, [1.0, 0.0, 1.0])

    def test_invalid_input_is_refused(self) -> None:
        """Asymmetric, ragged and non-finite matrices raise."""
        with self.assertRaises(ValueError):
            symmetric_indefinite_factorization([[1.0, 2.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            symmetric_indefinite_factorization([[1.0, 2.0], [2.0]])
        with self.assertRaises(ValueError):
            symmetric_indefinite_factorization([[math.inf, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            solve_symmetric_indefinite([[1.0]], [1.0, 2.0])
        with self.assertRaises(TypeError):
            solve_symmetric_indefinite([[1.0]], [1.0], refinement_steps=1.5)  # type: ignore[arg-type]

    def test_inputs_are_not_mutated(self) -> None:
        """The matrix and the right-hand side are left as given."""
        a = [[2.0, 1.0], [1.0, -3.0]]
        b = [1.0, 2.0]
        solve_symmetric_indefinite(a, b)
        self.assertEqual(a, [[2.0, 1.0], [1.0, -3.0]])
        self.assertEqual(b, [1.0, 2.0])


class SaddleOperatorTests(unittest.TestCase):
    """The saddle-point and Schur complement operators."""

    def test_matvec_matches_dense_matrix_and_is_symmetric(self) -> None:
        """K x equals the dense matrix product; rmatvec equals matvec (MI-22)."""
        h = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        a = [[1.0, -1.0, 0.0], [0.0, 2.0, 1.0]]
        k = SaddlePointOperator(h, a, primal_shift=0.25, dual_shift=0.5)
        dense = assemble_kkt_matrix(h, a, primal_shift=0.25, dual_shift=0.5)
        z = [0.3, -1.0, 2.0, 0.7, -0.4]
        expected = [
            sum(F(r) * F(v) for r, v in zip(row, z, strict=True)) for row in dense
        ]
        for u, v in zip(k.matvec(z), expected, strict=True):
            self.assertAlmostEqual(u, float(v), places=14)
        self.assertEqual(k.rmatvec(z), k.matvec(z))
        self.assertTrue(adjoint_test(k, z, z[::-1]).passed)
        self.assertEqual((k.primal_dimension, k.constraint_count), (3, 2))
        self.assertEqual((k.primal_shift, k.dual_shift), (0.25, 0.5))
        self.assertEqual(dense[3][3], -0.5)
        self.assertEqual(dense[0][0], 4.25)
        self.assertEqual(materialize(k), dense)

    def test_schur_complement_against_exact_inverse(self) -> None:
        """S = A H^-1 A' from solves equals the exact Fraction value (MI-18)."""
        h = [[2.0, 0.0], [0.0, 4.0]]
        a = [[1.0, 1.0]]
        lower = cholesky(tuple(tuple(r) for r in h))
        op = SchurComplementOperator(lambda v: cholesky_solve(lower, tuple(v)), a)
        self.assertAlmostEqual(op.matvec([1.0])[0], 0.75, places=15)
        self.assertEqual(op.solve_count, 1)
        h3 = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        a3 = [[1.0, -1.0, 0.0], [0.0, 2.0, 1.0]]
        lower3 = cholesky(tuple(tuple(r) for r in h3))
        op3 = SchurComplementOperator(lambda v: cholesky_solve(lower3, tuple(v)), a3)
        inverse_columns = [
            exact_solve(
                [[F(v) for v in r] for r in h3], [F(int(i == j)) for i in range(3)]
            )
            for j in range(3)
        ]
        inverse = [[inverse_columns[j][i] for j in range(3)] for i in range(3)]
        s = [
            [
                sum(
                    F(a3[r][i]) * inverse[i][j] * F(a3[c][j])
                    for i in range(3)
                    for j in range(3)
                )
                for c in range(2)
            ]
            for r in range(2)
        ]
        dense = materialize(op3)
        for r in range(2):
            for c in range(2):
                self.assertAlmostEqual(dense[r][c], float(s[r][c]), places=14)
        self.assertEqual(op3.solve_count, 2)

    def test_invalid_blocks_are_refused(self) -> None:
        """Shape and shift errors raise."""
        with self.assertRaises(ValueError):
            SaddlePointOperator([[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0, 1.0]])
        with self.assertRaises(ValueError):
            SaddlePointOperator([[1.0, 0.0]], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            SaddlePointOperator([[1.0]], [[1.0]], dual_shift=-1.0)
        with self.assertRaises(TypeError):
            SchurComplementOperator("not callable", [[1.0]])  # type: ignore[arg-type]


class ConstraintAnalysisTests(unittest.TestCase):
    """Rank, redundancy, inconsistency and the checked certificate (MI-20)."""

    def test_inconsistent_equalities_have_a_certificate(self) -> None:
        """Constraints x = 1, x = 2: y ~ (1, -1), A'y = 0, b'y != 0 (MI-20)."""
        # Independent check that the specified certificate y = (1, -1) is valid.
        a, b, y = [[F(1)], [F(1)]], [F(1), F(2)], [F(1), F(-1)]
        self.assertEqual(sum(a[i][0] * y[i] for i in range(2)), 0)
        self.assertEqual(sum(b[i] * y[i] for i in range(2)), -1)
        analysis = analyze_equality_constraints([[1.0], [1.0]], [1.0, 2.0])
        self.assertEqual(analysis.status, "inconsistent")
        self.assertTrue(analysis.certificate_verified)
        self.assertFalse(analysis.consistent)
        cert = analysis.certificate
        assert cert is not None
        self.assertAlmostEqual(cert[0] + cert[1], 0.0, places=15)
        self.assertAlmostEqual(abs(cert[0]), abs(cert[1]), places=15)
        self.assertAlmostEqual(math.hypot(*cert), 1.0, places=15)
        self.assertAlmostEqual(
            analysis.certificate_gap, 1.0 / math.sqrt(2.0), places=14
        )
        self.assertLessEqual(analysis.certificate_stationarity, 1e-15)
        self.assertEqual(analysis.rank, 1)

    def test_redundant_consistent_rows(self) -> None:
        """Constraints x = 1, 2x = 2 are consistent but rank deficient (MI-20)."""
        analysis = analyze_equality_constraints([[1.0], [2.0]], [1.0, 2.0])
        self.assertEqual(analysis.status, "redundant_consistent")
        self.assertTrue(analysis.consistent)
        self.assertEqual(analysis.rank, 1)
        self.assertEqual(len(analysis.redundant_rows), 1)
        (y,) = analysis.left_null_space
        self.assertAlmostEqual(y[0] * 1.0 + y[1] * 2.0, 0.0, places=15)
        self.assertIsNone(analysis.certificate)

    def test_zero_row_with_nonzero_rhs_is_inconsistent(self) -> None:
        """0 = 5 is inconsistent with the unit vector as certificate."""
        analysis = analyze_equality_constraints([[1.0, 0.0], [0.0, 0.0]], [1.0, 5.0])
        self.assertEqual(analysis.status, "inconsistent")
        assert analysis.certificate is not None
        self.assertAlmostEqual(abs(analysis.certificate[1]), 1.0, places=15)

    def test_row_scaling_does_not_change_the_decision(self) -> None:
        """Rows scaled by 1e-6 and 1e6 give the same rank and status."""
        base = [[1.0, 2.0, 0.0], [0.0, 1.0, 1.0], [1.0, 3.0, 1.0]]
        rhs = [1.0, 2.0, 3.0]
        for scales in ((1.0, 1.0, 1.0), (1e-6, 1e6, 1.0), (1e6, 1e-6, 1e-6)):
            a = [[s * v for v in row] for s, row in zip(scales, base, strict=True)]
            b = [s * v for s, v in zip(scales, rhs, strict=True)]
            analysis = analyze_equality_constraints(a, b)
            self.assertEqual(analysis.rank, 2, msg=str(scales))
            self.assertEqual(analysis.status, "redundant_consistent", msg=str(scales))
            b_bad = [*b[:2], b[2] + 1.0 * scales[2]]
            bad = analyze_equality_constraints(a, b_bad)
            self.assertEqual(bad.status, "inconsistent", msg=str(scales))

    def test_full_rank_is_not_flagged(self) -> None:
        """A well conditioned full row rank system has no redundant row."""
        analysis = analyze_equality_constraints([[1.0, 1.0], [1.0, 1.001]], [1.0, 2.0])
        self.assertEqual(analysis.status, "full_row_rank")
        self.assertEqual(analysis.rank, 2)
        self.assertEqual(analysis.redundant_rows, ())

    def test_invalid_arguments(self) -> None:
        """Shape mismatches and bad tolerances raise."""
        with self.assertRaises(ValueError):
            analyze_equality_constraints([[1.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            analyze_equality_constraints([[1.0]], [1.0], rank_tolerance=2.0)
        with self.assertRaises(ValueError):
            analyze_equality_constraints([[1.0]], [1.0], consistency_tolerance=-1.0)


class EqualityQPTests(unittest.TestCase):
    """solve_equality_qp on the fixtures MI-18, MI-20 and MI-21."""

    H18 = [[2.0, 0.0], [0.0, 4.0]]

    def test_mi18_every_route(self) -> None:
        """H = diag(2,4), A = (1,1), b = 3: x = (2,1), lambda = -4, f = 6 (MI-18)."""
        exact_x, exact_lambda = kkt_exact(self.H18, [[1.0, 1.0]], [0.0, 0.0], [3.0])
        self.assertEqual((exact_x, exact_lambda), ([F(2), F(1)], [F(-4)]))
        for method in ("auto", "kkt", "schur", "nullspace"):
            with self.subTest(method=method):
                r = solve_equality_qp(
                    self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0], method=method
                )
                self.assertEqual(r.status, "converged")
                self.assertTrue(r.converged and r.is_minimizer)
                assert r.x is not None and r.multipliers is not None
                self.assertAlmostEqual(r.x[0], 2.0, places=13)
                self.assertAlmostEqual(r.x[1], 1.0, places=13)
                self.assertAlmostEqual(r.multipliers[0], -4.0, places=13)
                self.assertAlmostEqual(r.objective, 6.0, places=12)
                assert r.kkt is not None
                self.assertLessEqual(r.kkt.scaled_stationarity, 1e-14)
                self.assertLessEqual(r.kkt.scaled_equality, 1e-14)
                self.assertEqual(r.second_order, "positive_definite")
                self.assertTrue(r.multipliers_unique)
        kkt_route = solve_equality_qp(
            self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0], method="kkt"
        )
        self.assertEqual(kkt_route.inertia, (2, 1, 0))
        self.assertEqual(kkt_route.method, "kkt")
        auto = solve_equality_qp(self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0])
        self.assertEqual(auto.method, "schur")

    def test_mi18_wrong_sign_is_detected(self) -> None:
        """Negative control: the opposite multiplier sign leaves a large residual."""
        right = kkt_residual(
            self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0], [2.0, 1.0], [-4.0]
        )
        wrong = kkt_residual(
            self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0], [2.0, 1.0], [4.0]
        )
        self.assertEqual(right.stationarity, 0.0)
        self.assertEqual(right.equality_violation, 0.0)
        self.assertEqual(wrong.stationarity, 8.0)
        # scale = ||A||_inf |lambda| = 2 * 4 (row sum of [1, 1] times 4)
        self.assertAlmostEqual(wrong.scaled_stationarity, 8.0 / 8.0, places=15)
        self.assertEqual(right.objective, 6.0)
        self.assertEqual(right.lagrangian, 6.0)

    def test_multiplier_is_minus_the_sensitivity(self) -> None:
        """The sensitivity df*/db equals -lambda; f*(b) = 2 b^2 / 3 (ADR)."""
        values = []
        for b in (3.0, 3.0 + 2.0**-20):
            r = solve_equality_qp(self.H18, [0.0, 0.0], [[1.0, 1.0]], [b])
            values.append((b, r.objective))
            self.assertAlmostEqual(r.objective, 2.0 * b * b / 3.0, places=12)
        slope = (values[1][1] - values[0][1]) / (values[1][0] - values[0][0])
        self.assertAlmostEqual(slope, 4.0, places=4)

    def test_random_problems_against_exact_kkt(self) -> None:
        """All three routes agree with the exact Fraction KKT solution."""
        rng = random.Random(99)
        checked = 0
        for n in range(2, 6):
            for trial in range(15):
                m = rng.randint(1, n - 1)
                g = [
                    [float(rng.choice([-1, 0, 1, 2])) for _ in range(n)]
                    for _ in range(n)
                ]
                h = [
                    [
                        sum(g[k][i] * g[k][j] for k in range(n)) + (n if i == j else 0)
                        for j in range(n)
                    ]
                    for i in range(n)
                ]
                a = [
                    [float(rng.choice([-2, -1, 1, 2, 3])) for _ in range(n)]
                    for _ in range(m)
                ]
                q = [float(rng.choice([-1, 0, 2])) for _ in range(n)]
                b = [float(rng.choice([1, -1, 2])) for _ in range(m)]
                try:
                    ex, el = kkt_exact(h, a, q, b)
                except StopIteration:
                    continue
                for method in ("kkt", "schur", "nullspace"):
                    r = solve_equality_qp(h, q, a, b, method=method)
                    self.assertEqual(r.status, "converged", msg=f"{method} {trial}")
                    assert r.x is not None and r.multipliers is not None
                    for u, v in zip(r.x, ex, strict=True):
                        self.assertAlmostEqual(u, float(v), delta=1e-8 * (1 + abs(v)))
                    for u, v in zip(r.multipliers, el, strict=True):
                        self.assertAlmostEqual(u, float(v), delta=1e-8 * (1 + abs(v)))
                checked += 1
        self.assertGreater(checked, 20)

    def test_mi20_inconsistent_equalities(self) -> None:
        """Constraints x = 1, x = 2: certified infeasibility (MI-20)."""
        r = solve_equality_qp([[1.0]], [0.0], [[1.0], [1.0]], [1.0, 2.0])
        self.assertEqual(r.status, "infeasible_certified")
        self.assertFalse(r.converged)
        self.assertIsNone(r.x)
        assert r.analysis is not None and r.analysis.certificate is not None
        self.assertTrue(r.analysis.certificate_verified)
        y = r.analysis.certificate
        self.assertAlmostEqual(y[0] / y[1], -1.0, places=14)

    def test_mi20_redundant_consistent_nonunique_multipliers(self) -> None:
        """Constraints x = 1, 2x = 2: refused, or solved by row dropping (MI-20)."""
        h, q, a, b = [[1.0]], [0.0], [[1.0], [2.0]], [1.0, 2.0]
        refused = solve_equality_qp(h, q, a, b)
        self.assertEqual(refused.status, "singular")
        self.assertEqual(refused.stop_reason, "redundant_constraints")
        self.assertIsNone(refused.x)
        r = solve_equality_qp(h, q, a, b, redundant_constraints="drop")
        self.assertEqual(r.status, "converged")
        self.assertFalse(r.multipliers_unique)
        self.assertEqual(len(r.dropped_rows), 1)
        assert r.x is not None and r.multipliers is not None
        self.assertAlmostEqual(r.x[0], 1.0, places=14)
        # Stationarity: x + lambda_1 + 2 lambda_2 = 0, a whole line of multipliers.
        self.assertAlmostEqual(
            r.multipliers[0] + 2.0 * r.multipliers[1], -1.0, places=14
        )
        (null,) = r.multiplier_null_space
        for t in (-3.0, 0.5, 2.0):
            lam = [r.multipliers[i] + t * null[i] for i in range(2)]
            self.assertAlmostEqual(lam[0] + 2.0 * lam[1], -1.0, places=13)
        # Two different multipliers, equally valid: the multiplier is not unique.
        self.assertNotEqual(r.multipliers[1] + 1.0 * null[1], r.multipliers[1])

    def test_mi21_indefinite_hessian_positive_on_null_space(self) -> None:
        """H = diag(-1,2), x1 = 0, q = (1,-2): x = (0,1), lambda = -1 (MI-21)."""
        h, q, a, b = [[-1.0, 0.0], [0.0, 2.0]], [1.0, -2.0], [[1.0, 0.0]], [0.0]
        ex, el = kkt_exact(h, a, q, b)
        self.assertEqual((ex, el), ([F(0), F(1)], [F(-1)]))
        for method in ("auto", "kkt", "nullspace"):
            with self.subTest(method=method):
                r = solve_equality_qp(h, q, a, b, method=method)
                self.assertEqual(r.status, "converged")
                self.assertEqual(r.second_order, "positive_definite")
                assert r.x is not None and r.multipliers is not None
                self.assertAlmostEqual(r.x[0], 0.0, places=14)
                self.assertAlmostEqual(r.x[1], 1.0, places=14)
                self.assertAlmostEqual(r.multipliers[0], -1.0, places=14)
                self.assertAlmostEqual(r.objective, -1.0, places=14)
                self.assertAlmostEqual(r.reduced_hessian_min_eigenvalue, 2.0, places=12)
        self.assertEqual(solve_equality_qp(h, q, a, b).method, "kkt")
        self.assertEqual(solve_equality_qp(h, q, a, b).inertia, (2, 1, 0))
        schur = solve_equality_qp(h, q, a, b, method="schur")
        self.assertEqual(schur.status, "unsupported")
        self.assertEqual(schur.stop_reason, "hessian_not_positive_definite")
        self.assertIsNone(schur.x)

    def test_mi21_same_hessian_without_constraints_is_unbounded(self) -> None:
        """Without the constraint a checked descent direction exists (MI-21)."""
        h = [[-1.0, 0.0], [0.0, 2.0]]
        r = solve_equality_qp(h, [1.0, -2.0])
        self.assertEqual(r.status, "unbounded_certified")
        self.assertFalse(r.converged or r.is_minimizer)
        self.assertEqual(r.second_order, "negative_curvature")
        d = r.negative_curvature_direction
        assert d is not None
        self.assertAlmostEqual(math.hypot(*d), 1.0, places=15)
        curvature = sum(d[i] * h[i][j] * d[j] for i in range(2) for j in range(2))
        self.assertLess(curvature, 0.0)
        self.assertAlmostEqual(curvature, -1.0, places=14)
        self.assertAlmostEqual(abs(d[0]), 1.0, places=14)
        # The stationary point is returned for diagnosis but never as a solution.
        assert r.x is not None
        self.assertAlmostEqual(r.x[0], 1.0, places=14)

    def test_mi21_unbounded_along_a_constrained_direction(self) -> None:
        """A constraint that leaves the negative direction free stays unbounded."""
        h = [[-1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]
        r = solve_equality_qp(h, [0.0, 0.0, 0.0], [[0.0, 1.0, 0.0]], [1.0])
        self.assertEqual(r.status, "unbounded_certified")
        d = r.negative_curvature_direction
        assert d is not None
        self.assertAlmostEqual(d[1], 0.0, places=14)
        self.assertAlmostEqual(abs(d[0]), 1.0, places=14)

    def test_mi21_cg_is_not_applicable_to_the_whole_kkt_matrix(self) -> None:
        """The KKT matrix is not positive definite; CG does not converge (MI-21)."""
        h, a = [[-1.0, 0.0], [0.0, 2.0]], [[1.0, 0.0]]
        k = assemble_kkt_matrix(h, a)
        self.assertEqual(symmetric_indefinite_factorization(k).inertia, (2, 1, 0))
        # Any KKT matrix with a constraint has a negative eigenvalue (ADR):
        # for an SPD Hessian too.
        spd = assemble_kkt_matrix([[2.0, 0.0], [0.0, 4.0]], [[1.0, 1.0]])
        self.assertEqual(symmetric_indefinite_factorization(spd).inertia, (2, 1, 0))
        operator = DenseOperator(k)
        # A right-hand side with negative curvature on the first direction.
        result = conjugate_gradient(operator, [1.0, 0.0, 0.0])
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")
        with self.assertRaises(ValueError):
            conjugate_gradient(operator, [1.0, 0.0, 0.0], raise_on_breakdown=True)

    def test_row_scaling_stress_and_multiplier_mapping(self) -> None:
        """Rows scaled by 1e-6 and 1e6: x is unchanged, lambda = T lambda_hat."""
        h = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        q = [1.0, -1.0, 0.5]
        a = [[1.0, 1.0, 0.0], [0.0, 1.0, 2.0]]
        b = [1.0, 2.0]
        ex, el = kkt_exact(h, a, q, b)
        scales = (1e-6, 1e6)
        a_s = [[s * v for v in row] for s, row in zip(scales, a, strict=True)]
        b_s = [s * v for s, v in zip(scales, b, strict=True)]
        for method in ("kkt", "schur", "nullspace"):
            with self.subTest(method=method):
                r = solve_equality_qp(h, q, a_s, b_s, method=method)
                self.assertEqual(r.status, "converged")
                assert r.x is not None and r.multipliers is not None
                for u, v in zip(r.x, ex, strict=True):
                    self.assertAlmostEqual(u, float(v), delta=1e-9 * (1 + abs(v)))
                # The scaled rows carry lambda / scale; the scale maps it back.
                for lam_hat, s, v in zip(r.multipliers, scales, el, strict=True):
                    self.assertAlmostEqual(
                        lam_hat * s, float(v), delta=1e-9 * (1 + abs(v))
                    )
                # Negative control: the inverse mapping does not recover lambda.
                wrong = [
                    lam_hat / s
                    for lam_hat, s in zip(r.multipliers, scales, strict=True)
                ]
                self.assertGreater(abs(wrong[0] - float(el[0])), 1.0)
                # Equilibration inside the solver maps the multipliers back by itself.
                scaled = solve_equality_qp(
                    h, q, a_s, b_s, method=method, constraint_scaling=True
                )
                self.assertEqual(scaled.status, "converged")
                assert (
                    scaled.multipliers is not None
                    and scaled.constraint_scale is not None
                )
                self.assertIsNotNone(scaled.scaled_kkt)
                for lam_hat, s, v in zip(scaled.multipliers, scales, el, strict=True):
                    self.assertAlmostEqual(
                        lam_hat * s, float(v), delta=1e-9 * (1 + abs(v))
                    )
                assert scaled.kkt is not None
                self.assertLessEqual(scaled.kkt.scaled_equality, 1e-8)

    def test_regularization_is_explicit_and_reported(self) -> None:
        """A shift is returned, and the residual is that of the ORIGINAL problem."""
        for primal, dual, shift_name in (
            (1e-3, 0.0, "primal_regularization"),
            (0.0, 1e-3, "dual_regularization"),
        ):
            with self.subTest(shift=shift_name):
                r = solve_equality_qp(
                    self.H18,
                    [0.0, 0.0],
                    [[1.0, 1.0]],
                    [3.0],
                    method="kkt",
                    regularization=primal,
                    dual_regularization=dual,
                )
                self.assertEqual(getattr(r, shift_name), 1e-3)
                self.assertEqual(r.status, "stagnation")
                self.assertFalse(r.converged)
                self.assertEqual(r.stop_reason, "regularized_residual")
                assert r.kkt is not None
                self.assertGreater(
                    r.kkt.scaled_stationarity + r.kkt.scaled_equality, 1e-6
                )
        plain = solve_equality_qp(self.H18, [0.0, 0.0], [[1.0, 1.0]], [3.0])
        self.assertEqual(
            (plain.primal_regularization, plain.dual_regularization), (0.0, 0.0)
        )
        # Primal shift: (H + d I) x = -A' lambda gives H x + A' lambda = -d x exactly.
        shifted = solve_equality_qp(
            self.H18,
            [0.0, 0.0],
            [[1.0, 1.0]],
            [3.0],
            method="schur",
            regularization=1e-3,
        )
        assert shifted.x is not None and shifted.kkt is not None
        self.assertAlmostEqual(
            shifted.kkt.stationarity, 1e-3 * max(abs(v) for v in shifted.x), places=12
        )
        self.assertAlmostEqual(shifted.kkt.equality_violation, 0.0, places=12)

    def test_singular_reduced_hessian_is_not_called_a_solution(self) -> None:
        """A semidefinite reduced Hessian is reported singular, with no point."""
        r = solve_equality_qp([[1.0, 0.0], [0.0, 0.0]], [1.0, 0.0])
        self.assertEqual(r.status, "singular")
        self.assertEqual(r.second_order, "semidefinite")
        self.assertIsNone(r.x)

    def test_unconstrained_route_and_inputs_untouched(self) -> None:
        """Without constraints the solution is -H^-1 q; inputs are not mutated."""
        h = [[2.0, 1.0], [1.0, 3.0]]
        q = [1.0, 2.0]
        r = solve_equality_qp(h, q)
        ex = exact_solve([[F(2), F(1)], [F(1), F(3)]], [F(-1), F(-2)])
        assert r.x is not None
        for u, v in zip(r.x, ex, strict=True):
            self.assertAlmostEqual(u, float(v), places=14)
        self.assertEqual(r.multipliers, ())
        self.assertEqual(h, [[2.0, 1.0], [1.0, 3.0]])
        self.assertEqual(q, [1.0, 2.0])

    def test_invalid_arguments(self) -> None:
        """Bad shapes, options and asymmetric Hessians raise."""
        with self.assertRaises(ValueError):
            solve_equality_qp([[1.0, 2.0], [0.0, 1.0]], [0.0, 0.0])
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [0.0])
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [0.0, 0.0], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [0.0, 0.0], [[1.0, 1.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [0.0, 0.0], method="lu")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solve_equality_qp(
                self.H18,
                [0.0, 0.0],
                [[1.0, 1.0]],
                [1.0],
                method="nullspace",
                dual_regularization=0.1,
            )
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [0.0, 0.0], regularization=-1.0)
        with self.assertRaises(ValueError):
            solve_equality_qp(self.H18, [math.nan, 0.0])


class SaddleMinresTests(unittest.TestCase):
    """MI-22: a manufactured sparse saddle system through minres, no dense matrix."""

    N = 150
    M = 50

    def build(
        self,
    ) -> tuple[
        list[float],
        SaddlePointOperator,
        list[float],
        list[float],
        list[float],
        list[float],
    ]:
        """Return the diagonal of H, K, the manufactured x*, lambda* and the rhs."""
        n, m = self.N, self.M
        d = [2.0 + 1.0 + 40.0 * ((7 * i) % 5) for i in range(n)]

        def h_mul(x: tuple[float, ...]) -> list[float]:
            return [
                d[i] * x[i]
                - (x[i - 1] if i > 0 else 0.0)
                - (x[i + 1] if i < n - 1 else 0.0)
                for i in range(n)
            ]

        def a_mul(x: tuple[float, ...]) -> list[float]:
            return [x[i + 1] - x[i] for i in range(m)]

        def a_tmul(y: tuple[float, ...]) -> list[float]:
            out = [0.0] * n
            for i in range(m):
                out[i + 1] += y[i]
                out[i] -= y[i]
            return out

        h_op = CallbackOperator((n, n), h_mul, h_mul, name="sparse H")
        a_op = CallbackOperator((m, n), a_mul, a_tmul, name="sparse A")
        saddle = SaddlePointOperator(h_op, a_op)
        x_star = [math.sin(0.1 * i) + 0.01 * i for i in range(n)]
        l_star = [math.cos(0.3 * i) for i in range(m)]
        # Right-hand side by explicit loops, independent of the operators above.
        f = [
            d[i] * x_star[i]
            - (x_star[i - 1] if i > 0 else 0.0)
            - (x_star[i + 1] if i < n - 1 else 0.0)
            + (l_star[i - 1] if 0 < i <= m else 0.0)
            - (l_star[i] if i < m else 0.0)
            for i in range(n)
        ]
        g = [x_star[i + 1] - x_star[i] for i in range(m)]
        return d, saddle, x_star, l_star, f, g

    def test_block_diagonal_preconditioned_minres(self) -> None:
        """Preconditioned MINRES recovers (x*, lambda*), unscaled residual (MI-22)."""
        d, saddle, x_star, l_star, f, g = self.build()
        n, m = self.N, self.M
        diag_h = [1.0 / math.sqrt(v) for v in d]
        # Diagonal of the Schur complement A diag(H)^-1 A': 1/d_i + 1/d_(i+1).
        diag_s = [1.0 / math.sqrt(1.0 / d[i] + 1.0 / d[i + 1]) for i in range(m)]
        half = DiagonalOperator(diag_h + diag_s)
        guard = mock.Mock(side_effect=AssertionError("dense materialization"))
        with (
            mock.patch("uncertis.numerics.linalg.kkt.materialize", guard),
            mock.patch("uncertis.numerics.linalg.operators.materialize", guard),
        ):
            plain = solve_saddle_point_minres(
                saddle, f, g, tolerance=1e-12, max_iterations=2000
            )
            fast = solve_saddle_point_minres(
                saddle,
                f,
                g,
                half_preconditioner=half,
                tolerance=1e-12,
                max_iterations=2000,
            )
        guard.assert_not_called()
        self.assertEqual(fast.status, "converged")
        self.assertTrue(fast.converged and fast.preconditioned)
        self.assertLessEqual(fast.relative_residual, 1e-8)
        for u, v in zip(fast.solution, x_star, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-7)
        for u, v in zip(fast.multipliers, l_star, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-6)
        # The reported residual is the unscaled one of the original system.
        rhs = [*f, *g]
        residual = math.hypot(
            *(
                t - v
                for t, v in zip(
                    rhs, saddle.matvec([*fast.solution, *fast.multipliers]), strict=True
                )
            )
        )
        self.assertAlmostEqual(
            residual, fast.residual_norm, delta=1e-12 * (1 + residual)
        )
        self.assertGreater(fast.saddle_counts.forward, 0)
        self.assertEqual(saddle.shape, (n + m, n + m))
        # The preconditioner pays: fewer iterations than the unpreconditioned run.
        self.assertLess(fast.krylov.iterations, plain.krylov.iterations)

    def test_wrong_transpose_is_detected(self) -> None:
        """Negative control: a wrong rmatvec makes K nonsymmetric; minres refuses it."""
        n, m = 6, 2

        def h_mul(x: tuple[float, ...]) -> list[float]:
            return [(3.0 + i) * x[i] for i in range(n)]

        def a_mul(x: tuple[float, ...]) -> list[float]:
            return [x[0] + x[1], x[2] - x[3] + 2.0 * x[5]]

        def bad_tmul(y: tuple[float, ...]) -> list[float]:
            return [y[0], -y[0], y[1], y[1], 0.0, 2.0 * y[1]]  # wrong sign of x1, x3

        h_op = CallbackOperator((n, n), h_mul, h_mul)
        bad = CallbackOperator((m, n), a_mul, bad_tmul)
        self.assertFalse(adjoint_test(bad, [1.0] * n, [1.0, -1.0]).passed)
        saddle = SaddlePointOperator(h_op, bad)
        with self.assertRaises(ValueError):
            solve_saddle_point_minres(saddle, [1.0] * n, [0.0, 0.0])

    def test_unscaled_residual_decides_acceptance(self) -> None:
        """A converged transformed run needs the original residual to be small."""
        d, saddle, _, _, f, g = self.build()
        r = solve_saddle_point_minres(
            saddle,
            f,
            g,
            tolerance=1e-12,
            residual_tolerance=1e-300,
            max_iterations=2000,
        )
        self.assertFalse(r.converged)
        self.assertIn(r.status, ("stagnation", "max_iterations"))

    def test_iteration_cap_is_reported(self) -> None:
        """A cap below the needed iterations gives max_iterations, not convergence."""
        _, saddle, _, _, f, g = self.build()
        r = solve_saddle_point_minres(saddle, f, g, max_iterations=3)
        self.assertEqual(r.status, "max_iterations")
        self.assertFalse(r.converged)

    def test_invalid_arguments(self) -> None:
        """Wrong block lengths, a wrong type and a wrong preconditioner shape raise."""
        _, saddle, _, _, f, g = self.build()
        with self.assertRaises(ValueError):
            solve_saddle_point_minres(saddle, f[:-1], g)
        with self.assertRaises(TypeError):
            solve_saddle_point_minres(DenseOperator([[1.0]]), [1.0], [])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solve_saddle_point_minres(
                saddle, f, g, half_preconditioner=DiagonalOperator([1.0, 1.0])
            )

    def test_agrees_with_direct_minres_on_a_small_system(self) -> None:
        """On a small system the helper equals minres on the dense matrix (MI-18)."""
        k = assemble_kkt_matrix(self.H18, [[1.0, 1.0]])
        direct = minres(DenseOperator(k), [0.0, 0.0, 3.0], tolerance=1e-14)
        saddle = SaddlePointOperator(self.H18, [[1.0, 1.0]])
        helper = solve_saddle_point_minres(saddle, [0.0, 0.0], [3.0], tolerance=1e-14)
        self.assertEqual(helper.status, "converged")
        for u, v in zip(
            (*helper.solution, *helper.multipliers), direct.solution, strict=True
        ):
            self.assertAlmostEqual(u, v, places=12)
        self.assertAlmostEqual(helper.multipliers[0], -4.0, places=10)

    H18 = [[2.0, 0.0], [0.0, 4.0]]


class ReviewFixTests(unittest.TestCase):
    """Thresholds, certificates and refusals that depend on scale and rounding."""

    def test_rank_n_minus_one_matrices_are_not_called_nonsingular(self) -> None:
        """Integer and non-dyadic singular matrices: one zero pivot, then refusal."""
        rng = random.Random(7)
        cases: list[list[list[float]]] = [
            [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.1, 0.3], [0.3, 0.9]],
        ]
        for _ in range(40):
            # B D B' with B (3 x 3) of rank 2 and small integer entries: singular.
            b = [[float(rng.randint(-4, 4)) for _ in range(2)] for _ in range(3)]
            d = [float(rng.choice((-3, -1, 1, 2, 5))) for _ in range(2)]
            cases.append(
                [
                    [sum(b[i][k] * d[k] * b[j][k] for k in range(2)) for j in range(3)]
                    for i in range(3)
                ]
            )
        for a in cases:
            f = symmetric_indefinite_factorization(a)
            exact = exact_inertia(a)
            if exact[2] == 0:
                continue
            self.assertGreaterEqual(f.zero_pivots, 1, a)
            self.assertEqual(f.inertia[2], f.zero_pivots)
            with self.assertRaises(ValueError):
                f.solve([1.0] * len(a))

    def test_scalar_scaling_does_not_change_the_inertia(self) -> None:
        """Scaling by c from 1e-200 to 1e200 keeps the inertia of A (rounded copies)."""
        base = [[2.0, 1.0, 0.0], [1.0, -1.0, 3.0], [0.0, 3.0, 0.5]]
        singular = [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, -2.0]]
        for a in (base, singular):
            reference = symmetric_indefinite_factorization(a).inertia
            for c in (1e-200, 1e-100, 1e-7, 3.0, 1e60, 1e200):
                scaled = [[c * v for v in row] for row in a]
                f = symmetric_indefinite_factorization(scaled)
                self.assertEqual(f.inertia, reference, c)

    def test_explosive_solutions_are_refused(self) -> None:
        """A numerically singular matrix cannot return an astronomically large x."""
        a = [[0.1, 0.3], [0.3, 0.9]]
        with self.assertRaises(ValueError):
            solve_symmetric_indefinite(a, [1.0, 2.0])

    def test_small_asymmetry_is_accepted_and_large_is_refused(self) -> None:
        """H with relative asymmetry 1e-11 is symmetrised; 1e-3 is refused."""
        h = [[2.0, 1.0 + 1e-11], [1.0, 3.0]]
        for method in ("auto", "kkt", "schur", "nullspace"):
            r = solve_equality_qp(h, [0.0, 0.0], [[1.0, 1.0]], [3.0], method=method)
            self.assertEqual(r.status, "converged", method)
        r = solve_equality_qp(h, [1.0, 0.0])
        self.assertEqual(r.status, "converged")
        indefinite = [[-1.0, 1e-11], [0.0, 2.0]]
        r = solve_equality_qp(indefinite, [1.0, -2.0], [[1.0, 0.0]], [0.0])
        self.assertEqual(r.status, "converged")
        with self.assertRaises(ValueError):
            solve_equality_qp([[2.0, 1.0 + 1e-3], [1.0, 3.0]], [0.0, 0.0])

    def test_unbounded_direction_is_checked_before_it_is_certified(self) -> None:
        """H = diag(-1, 0): the direction (1, 0) has A d = 0 and d'Hd < 0."""
        h = [[-1.0, 0.0], [0.0, 0.0]]
        for method in ("auto", "kkt", "nullspace"):
            r = solve_equality_qp(h, [0.0, 1.0], method=method)
            self.assertEqual(r.status, "unbounded_certified", method)
            d = r.negative_curvature_direction
            assert d is not None
            self.assertLess(d[0] * h[0][0] * d[0] + d[1] * h[1][1] * d[1], 0.0)
        # Dense, constrained: curvature -1 along e1 inside the null space of A.
        h3 = [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        r = solve_equality_qp(h3, [0.0, 0.0, 0.0], [[0.0, 0.0, 1.0]], [1.0])
        self.assertEqual(r.status, "unbounded_certified")
        d3 = r.negative_curvature_direction
        assert d3 is not None
        self.assertLess(abs(d3[2]), 1e-12)
        self.assertLess(d3[0] * h3[0][0] * d3[0], 0.0)

    def test_ill_conditioned_nonsingular_constraints_are_not_infeasible(self) -> None:
        """A = [[1, 1], [1, 1 + 2^-52]], b = (0, 1) has a solution (exact det > 0)."""
        for delta, tol in ((2.0**-52, None), (1e-11, 1e-8)):
            a = [[1.0, 1.0], [1.0, 1.0 + delta]]
            det = F(a[0][0]) * F(a[1][1]) - F(a[0][1]) * F(a[1][0])
            self.assertGreater(det, 0)
            an = analyze_equality_constraints(a, [0.0, 1.0], rank_tolerance=tol)
            self.assertNotEqual(an.status, "inconsistent")
            self.assertFalse(an.certificate_verified)
            r = solve_equality_qp(
                [[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], a, [0.0, 1.0], rank_tolerance=tol
            )
            self.assertNotEqual(r.status, "infeasible_certified")

    def test_inconsistency_does_not_depend_on_the_size_of_b(self) -> None:
        """Rows x = s and x = 2 s are inconsistent for every s (no absolute floor)."""
        for s in (1.0, 1e-6, 1e-10, 1e-12, 1e8):
            an = analyze_equality_constraints([[1.0], [1.0]], [s, 2.0 * s])
            self.assertEqual(an.status, "inconsistent", s)
            self.assertTrue(an.certificate_verified, s)
            self.assertGreater(an.certificate_margin, 1.0)
            self.assertNotEqual(
                analyze_equality_constraints([[1.0], [2.0]], [s, 2.0 * s]).status,
                "inconsistent",
            )
            r = solve_equality_qp(
                [[1.0]],
                [0.0],
                [[1.0], [1.0]],
                [s, 2.0 * s],
                redundant_constraints="drop",
            )
            self.assertEqual(r.status, "infeasible_certified", s)
            self.assertFalse(r.converged)

    def test_null_space_route_reports_the_kkt_inertia(self) -> None:
        """MI-21 on the null-space route: inertia (m, m, 0) + inertia(Z'HZ)."""
        h = [[-1.0, 0.0], [0.0, 2.0]]
        kkt = solve_equality_qp(h, [1.0, -2.0], [[1.0, 0.0]], [0.0], method="kkt")
        null = solve_equality_qp(
            h, [1.0, -2.0], [[1.0, 0.0]], [0.0], method="nullspace"
        )
        exact = exact_inertia([list(r) for r in assemble_kkt_matrix(h, [[1.0, 0.0]])])
        self.assertEqual(exact, (2, 1, 0))
        self.assertEqual(kkt.inertia, exact)
        self.assertEqual(null.inertia, exact)

    def test_dyadic_scaling_uses_exact_powers_of_two(self) -> None:
        """The equilibration scales are powers of two (exact in binary)."""
        a = [[1e6, 2e-6, 0.0], [2e-6, 3e-6, 1.0], [0.0, 1.0, 5.0]]
        f = symmetric_indefinite_factorization(a, equilibrate=True)
        for v in f.scaling:
            mantissa, _ = math.frexp(v)
            self.assertEqual(mantissa, 0.5)

    def test_lower_triangular_half_preconditioner(self) -> None:
        """A non-symmetric T in the split form T K T' still gives K z = rhs."""
        hh = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        aa = [[1.0, -1.0, 0.0], [0.0, 2.0, 1.0]]
        f, g = [1.0, 2.0, -1.0], [0.5, 1.0]
        k = [
            [hh[i][j] for j in range(3)] + [aa[c][i] for c in range(2)]
            for i in range(3)
        ]
        k += [[*aa[c], 0.0, 0.0] for c in range(2)]
        exact = exact_solve([[F(v) for v in row] for row in k], [F(v) for v in f + g])
        t = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.3, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.2, 2.0, 0.0, 0.0],
            [0.1, 0.0, 0.0, 1.5, 0.0],
            [0.0, 0.0, 0.4, 0.0, 0.7],
        ]
        res = solve_saddle_point_minres(
            SaddlePointOperator(hh, aa), f, g, half_preconditioner=t, tolerance=1e-14
        )
        self.assertEqual(res.status, "converged")
        for u, v in zip((*res.solution, *res.multipliers), exact, strict=True):
            self.assertAlmostEqual(u, float(v), places=11)

    def test_transformed_convergence_with_a_bad_original_residual(self) -> None:
        """An ill-conditioned T converges in its own norm but not in the original."""
        hh = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
        aa = [[1.0, -1.0, 0.0], [0.0, 2.0, 1.0]]
        t = [[1.0 if i == j else 0.0 for j in range(5)] for i in range(5)]
        t[0][0] = 1e8
        res = solve_saddle_point_minres(
            SaddlePointOperator(hh, aa),
            [1.0, 2.0, -1.0],
            [0.5, 1.0],
            half_preconditioner=t,
            tolerance=1e-6,
            residual_tolerance=1e-12,
        )
        self.assertTrue(res.krylov.converged)
        self.assertFalse(res.converged)
        self.assertNotEqual(res.status, "converged")
        self.assertGreater(res.relative_residual, 1e-12)


if __name__ == "__main__":
    unittest.main()
