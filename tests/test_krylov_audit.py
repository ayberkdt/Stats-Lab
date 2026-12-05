"""Audit of ``linalg/krylov.py`` against the Krylov contracts (ADR-0440).

Rows MR-03-10 (full reorthogonalization), MR-03-11 (power iteration, Hutchinson
trace, randomized SVD), MR-03-14 (success only on a recomputed true residual),
MR-03-17 (a zero denominator never counts as success) and MR-01-11 (the dtype
rule). Every reference comes from an independent route: exact ``Fraction``
arithmetic, a closed form (the path-graph Laplacian spectrum), enumeration of
all sign vectors, or a matrix built from a known spectrum.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import struct
import unittest
from fractions import Fraction

from uncertis.core.stability import package_stability
from uncertis.numerics.linalg import (
    CallbackOperator,
    CountingOperator,
    DenseOperator,
    DiagonalOperator,
    cgls,
    conjugate_gradient,
    hutchinson_trace,
    krylov,
    lanczos_eigenpairs,
    lsmr,
    lsqr,
    normwise_backward_error,
    power_iteration,
    randomized_svd,
)
from uncertis.numerics.linalg.krylov import _lanczos_recurrence

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None


def _norm(values: list[float] | tuple[float, ...]) -> float:
    """Return the Euclidean norm.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 2.2]. No named equation is needed.

    """
    return math.hypot(*values)


def _matvec(
    matrix: list[list[float]], x: list[float] | tuple[float, ...]
) -> list[float]:
    """Return ``A x`` for a dense list matrix, with ``fsum``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in matrix]


def _true_residual(
    matrix: list[list[float]], x: tuple[float, ...], b: list[float]
) -> float:
    """Return ``||b - A x||`` recomputed here, not taken from a result.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return _norm([bi - ai for bi, ai in zip(b, _matvec(matrix, x), strict=True)])


def _transpose(matrix: list[list[float]]) -> list[list[float]]:
    """Return the transpose of a dense list matrix.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return [list(column) for column in zip(*matrix, strict=True)]


def _path_laplacian(n: int) -> list[list[float]]:
    """Return ``tridiag(-1, 2, -1)`` of order ``n``.

    References:
        Closed form of the tridiagonal Toeplitz eigenvalues; no registry key.

    """
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        matrix[i][i] = 2.0
        if i > 0:
            matrix[i][i - 1] = -1.0
        if i < n - 1:
            matrix[i][i + 1] = -1.0
    return matrix


def _float32(value: float) -> float:
    """Round ``value`` to the nearest IEEE single precision number.

    References:
        IEEE 754 binary32; no registry key.

    """
    return struct.unpack("f", struct.pack("f", value))[0]


def _single_precision(matrix: list[list[float]]) -> CallbackOperator:
    """Return the operator of ``matrix`` whose products are rounded to float32.

    The map is a deliberately inexact operator: the recursions of the Krylov
    methods assume exact linearity, the recomputed residual does not.

    References:
        IEEE 754 binary32; no registry key.

    """
    transposed = _transpose(matrix)
    shape = (len(matrix), len(matrix[0]))

    def forward(x: tuple[float, ...]) -> list[float]:
        """Apply the matrix and round each entry to float32.

        References:
            [EQ-LINALG-OP-001].

        """
        return [_float32(v) for v in _matvec(matrix, x)]

    def backward(y: tuple[float, ...]) -> list[float]:
        """Apply the transpose and round each entry to float32.

        References:
            [EQ-LINALG-OP-001].

        """
        return [_float32(v) for v in _matvec(transposed, y)]

    return CallbackOperator(shape, forward, backward)


def _gram_defect(vectors: list[list[float]]) -> float:
    """Return ``max |<v_i, v_j> - delta_ij|`` over a list of vectors.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 10.3]. No named equation is needed.

    """
    worst = 0.0
    for i, left in enumerate(vectors):
        for j, right in enumerate(vectors):
            inner = math.fsum(a * b for a, b in zip(left, right, strict=True))
            worst = max(worst, abs(inner - (1.0 if i == j else 0.0)))
    return worst


class SpdFixtureTests(unittest.TestCase):
    """MI-07 and MI-10 solved exactly in ``Fraction``; the solvers must agree."""

    def test_mi07_spd_system_against_fractions(self) -> None:
        """A = [[4,1],[1,3]], b = (1,2): x = (1/11, 7/11) for CG, CGLS, LSQR, LSMR."""
        a = [[4.0, 1.0], [1.0, 3.0]]
        b = [1.0, 2.0]
        exact = (Fraction(1, 11), Fraction(7, 11))
        for fraction, value in zip(
            (Fraction(4) * exact[0] + exact[1], exact[0] + 3 * exact[1]),
            (1, 2),
            strict=True,
        ):
            self.assertEqual(fraction, value)
        runs = {
            "cg": conjugate_gradient(a, b),
            "cgls": cgls(a, b),
            "lsqr": lsqr(a, b),
            "lsmr": lsmr(a, b),
        }
        for name, result in runs.items():
            with self.subTest(name):
                self.assertTrue(result.converged)
                self.assertEqual(result.status, "converged")
                for got, want in zip(result.solution, exact, strict=True):
                    self.assertAlmostEqual(got, float(want), delta=1e-9)
                self.assertLessEqual(_true_residual(a, result.solution, b), 1e-9)

    def test_mi10_rectangular_least_squares_against_fractions(self) -> None:
        """Normal equations in Fraction.

        X = (4/3, 7/3); residual nonzero, normal zero.

        """
        a = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        b = [1.0, 2.0, 4.0]
        ata = [[Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)]]
        atb = [Fraction(5), Fraction(6)]
        det = ata[0][0] * ata[1][1] - ata[0][1] * ata[1][0]
        exact = (
            (ata[1][1] * atb[0] - ata[0][1] * atb[1]) / det,
            (ata[0][0] * atb[1] - ata[1][0] * atb[0]) / det,
        )
        self.assertEqual(exact, (Fraction(4, 3), Fraction(7, 3)))
        for name, solver in (("cgls", cgls), ("lsqr", lsqr), ("lsmr", lsmr)):
            with self.subTest(name):
                result = solver(a, b, verify_normal_residual=True)
                self.assertEqual(result.stop_reason, "normal_tolerance")
                self.assertTrue(result.converged)
                for got, want in zip(result.solution, exact, strict=True):
                    self.assertAlmostEqual(got, float(want), delta=1e-8)
                # The data residual is not small (inconsistent system) ...
                self.assertGreater(result.true_residual_norm, 0.5)
                # ... and the recomputed normal residual is.
                self.assertLessEqual(result.normal_residual_norm, 1e-8)


class TrueResidualGateTests(unittest.TestCase):
    """MR-03-14: a residual success is kept only if the recomputed residual agrees."""

    def test_cg_recursive_residual_that_drifted_is_not_success(self) -> None:
        """diag(i^5), tol 1e-15: the recursion says converged.

        The true residual is about 88 times the threshold.

        """
        n = 40
        diagonal = [float((i + 1) ** 5) for i in range(n)]
        op = DiagonalOperator(diagonal)
        b = [1.0] * n
        tolerance = 1e-15
        result = conjugate_gradient(op, b, tolerance=tolerance, max_iterations=800)
        threshold = tolerance * _norm(b)
        # Independent recomputation of the returned iterate.
        true = _norm(
            [
                bi - d * xi
                for bi, d, xi in zip(b, diagonal, result.solution, strict=True)
            ]
        )
        self.assertGreater(result.residual_norm, 0.0)
        self.assertLessEqual(result.residual_norm, threshold)  # the recursion claims it
        self.assertGreater(true, 10.0 * threshold)  # the iterate does not meet it
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "true_residual_check")
        self.assertEqual(result.status, "breakdown")

    def test_every_converged_residual_stop_is_backed_by_the_recomputed_residual(
        self,
    ) -> None:
        """Property over solvers and problems.

        Converged residual stop => true <= 10 x threshold.

        """
        rng = random.Random(7)
        problems = []
        for n in (3, 8, 15):
            q = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
            spd = [
                [
                    math.fsum(q[k][i] * q[k][j] for k in range(n))
                    + (n if i == j else 0.0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            problems.append((spd, [rng.gauss(0.0, 1.0) for _ in range(n)]))
        hilbert = [[1.0 / (i + j + 1) for j in range(9)] for i in range(9)]
        problems.append((hilbert, [1.0] * 9))
        checked = 0
        for matrix, b in problems:
            bnorm = _norm(b)
            for tol in (1e-6, 1e-10, 1e-13):
                for name, result, threshold in (
                    (
                        "cg",
                        conjugate_gradient(
                            matrix, b, tolerance=tol, max_iterations=300
                        ),
                        tol * bnorm,
                    ),
                    (
                        "cgls",
                        cgls(
                            matrix,
                            b,
                            residual_tolerance=tol,
                            normal_tolerance=0.0,
                            max_iterations=300,
                        ),
                        tol * bnorm,
                    ),
                ):
                    if result.stop_reason == "residual_tolerance":
                        checked += 1
                        with self.subTest((name, len(b), tol)):
                            self.assertLessEqual(
                                _true_residual(matrix, result.solution, b),
                                10.0 * threshold,
                            )
                    self.assertFalse(
                        result.converged
                        and result.stop_reason == "residual_tolerance"
                        and _true_residual(matrix, result.solution, b)
                        > 10.0 * threshold
                    )
        self.assertGreater(checked, 10)

    def test_single_precision_operator_never_reports_a_false_success(self) -> None:
        """A float32 operator limits the attainable residual.

        No solver may claim 1e-12.

        """
        n = 12
        matrix = _path_laplacian(n)
        b = [1.0 + 0.1 * i for i in range(n)]
        bnorm = _norm(b)
        op = _single_precision(matrix)
        tol = 1e-12
        for name, result in (
            ("cg", conjugate_gradient(op, b, tolerance=tol, max_iterations=200)),
            (
                "cgls",
                cgls(
                    op,
                    b,
                    residual_tolerance=tol,
                    normal_tolerance=0.0,
                    max_iterations=200,
                ),
            ),
            (
                "lsqr",
                lsqr(
                    op, b, atol=tol, btol=tol, condition_limit=1e30, max_iterations=200
                ),
            ),
            (
                "lsmr",
                lsmr(
                    op, b, atol=tol, btol=tol, condition_limit=1e30, max_iterations=200
                ),
            ),
        ):
            with self.subTest(name):
                # Recompute with the very same float32 operator.
                image = op.matvec(result.solution)
                true = _norm([bi - ai for bi, ai in zip(b, image, strict=True)])
                # float32 cannot deliver 1e-12 relative: success must be refused.
                self.assertGreater(true, 10.0 * tol * bnorm)
                self.assertFalse(
                    result.converged and result.stop_reason == "residual_tolerance"
                )

    def test_verify_normal_residual_keeps_a_true_stop(self) -> None:
        """With the flag the least-squares stop is recomputed; counts grow by (1, 1)."""
        a = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        b = [1.0, 2.0, 4.0]
        for solver in (cgls, lsqr, lsmr):
            with self.subTest(solver.__name__):
                plain = solver(a, b)
                checked = solver(a, b, verify_normal_residual=True)
                self.assertEqual(plain.stop_reason, "normal_tolerance")
                self.assertEqual(checked.stop_reason, "normal_tolerance")
                self.assertEqual(plain.solution, checked.solution)
                self.assertEqual(
                    (
                        checked.counts.forward - plain.counts.forward,
                        checked.counts.transpose - plain.counts.transpose,
                    ),
                    (1, 1),
                )

    def test_damping_with_a_nonzero_start_is_caught_by_the_normal_check(self) -> None:
        """Pinned finding: LSQR and LSMR damp x - x0.

        CGLS damps x (documented problem).

        """
        a = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
        b = [1.0, 2.0, 4.0]
        x0 = [5.0, 5.0]
        # (A'A + I) x = A'b in Fraction.
        m = [[Fraction(3), Fraction(1)], [Fraction(1), Fraction(6)]]
        rhs = [Fraction(5), Fraction(8)]
        det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
        exact = (
            float((m[1][1] * rhs[0] - m[0][1] * rhs[1]) / det),
            float((m[0][0] * rhs[1] - m[1][0] * rhs[0]) / det),
        )
        good = cgls(a, b, damping=1.0, initial=x0, verify_normal_residual=True)
        self.assertTrue(good.converged)
        for got, want in zip(good.solution, exact, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-8)
        for solver in (lsqr, lsmr):
            with self.subTest(solver.__name__):
                plain = solver(a, b, damping=1.0, initial=x0)
                # It stops "converged" at the minimizer of the shifted problem ...
                self.assertTrue(plain.converged)
                self.assertGreater(abs(plain.solution[0] - exact[0]), 0.5)
                # ... and the recomputed check refuses it.
                checked = solver(
                    a, b, damping=1.0, initial=x0, verify_normal_residual=True
                )
                self.assertFalse(checked.converged)
                self.assertEqual(checked.stop_reason, "true_residual_check")
                self.assertGreater(checked.normal_residual_norm, 1.0)

    def test_condition_limit_status_is_singular_not_converged(self) -> None:
        """``converged`` stays True for condition_limit (compatibility).

        Status says singular.

        """
        n = 9
        hilbert = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
        result = lsqr(hilbert, [1.0] * n, condition_limit=10.0)
        self.assertEqual(result.stop_reason, "condition_limit")
        self.assertEqual(result.status, "singular")


class ZeroDenominatorTests(unittest.TestCase):
    """MR-03-17: zero or non-finite denominators and range extremes."""

    def test_zero_curvature_is_breakdown(self) -> None:
        """MI-08: diag(1, -1), b = (1, 1) has p'Ap = 0 on the first direction."""
        result = conjugate_gradient([[1.0, 0.0], [0.0, -1.0]], [1.0, 1.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        zero = conjugate_gradient([[0.0, 0.0], [0.0, 0.0]], [1.0, 1.0])
        self.assertEqual(zero.stop_reason, "breakdown")
        self.assertFalse(zero.converged)

    def test_zero_rhs_with_a_nonzero_start_is_never_a_false_success(self) -> None:
        """B = 0, x0 != 0: relative tolerance has a zero denominator.

        Success only if exact.

        """
        a = [[4.0, 1.0], [1.0, 3.0]]
        result = conjugate_gradient(a, [0.0, 0.0], initial=[1.0, 1.0])
        true = _true_residual(a, result.solution, [0.0, 0.0])
        self.assertTrue(not result.converged or true == 0.0)

    def test_backward_error_zero_denominator(self) -> None:
        """Zero residual over zero gives 0; a nonzero residual over zero gives inf."""
        a = [[1.0, 0.0], [0.0, 1.0]]
        self.assertEqual(
            normwise_backward_error(a, [0.0, 0.0], [0.0, 0.0], operator_norm=1.0).eta,
            0.0,
        )
        # A given norm of 0 with b = 0 and x != 0: residual ||A x|| = 1, denominator 0.
        eta = normwise_backward_error(a, [0.0, 0.0], [1.0, 0.0], operator_norm=0.0).eta
        self.assertEqual(eta, math.inf)

    def test_extreme_scales_end_without_exception_or_false_success(self) -> None:
        """Scaling b by 1e-300..1e300.

        Never an exception, success only if the answer is right.

        """
        a = [[4.0, 1.0], [1.0, 3.0]]
        exact = (1.0 / 11.0, 7.0 / 11.0)
        for scale in (1e-300, 1e-200, 1e-160, 1e160, 1e200, 1e300):
            b = [1.0 * scale, 2.0 * scale]
            runs = {
                "cg": lambda b=b: conjugate_gradient(a, b),
                "cgls": lambda b=b: cgls(a, b),
                "lsqr": lambda b=b: lsqr(a, b),
                "lsmr": lambda b=b: lsmr(a, b),
            }
            for name, run in runs.items():
                with self.subTest((name, scale)):
                    result = run()
                    if result.converged:
                        for got, want in zip(result.solution, exact, strict=True):
                            self.assertAlmostEqual(got / scale, want, delta=1e-6)
                    else:
                        self.assertIn(
                            result.stop_reason,
                            ("breakdown", "true_residual_check", "max_iterations"),
                        )

    def test_scales_inside_the_supported_range_still_converge(self) -> None:
        """Scales 1e-100 and 1e100 converge to the same solution."""
        a = [[4.0, 1.0], [1.0, 3.0]]
        for scale in (1e-100, 1e100):
            b = [1.0 * scale, 2.0 * scale]
            for solver in (conjugate_gradient, cgls, lsqr, lsmr):
                with self.subTest((solver.__name__, scale)):
                    result = solver(a, b)
                    self.assertTrue(result.converged)
                    self.assertAlmostEqual(
                        result.solution[0] / scale, 1 / 11, delta=1e-8
                    )
                    self.assertAlmostEqual(
                        result.solution[1] / scale, 7 / 11, delta=1e-8
                    )


class LanczosAuditTests(unittest.TestCase):
    """MR-03-10: Lanczos with full reorthogonalization against known spectra."""

    def test_path_laplacian_spectrum_and_reported_residuals(self) -> None:
        """Eigenvalues 2 - 2 cos(k pi/(n+1)).

        Reported residuals equal recomputed ones.

        """
        n = 40
        matrix = _path_laplacian(n)
        exact = sorted(
            (2.0 - 2.0 * math.cos(k * math.pi / (n + 1)) for k in range(1, n + 1)),
            reverse=True,
        )
        result = lanczos_eigenpairs(matrix, n, seed=1)
        self.assertEqual(result.steps, n)
        for got, want in zip(result.eigenvalues, exact, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)
        for theta, y, reported in zip(
            result.eigenvalues, result.eigenvectors, result.residual_norms, strict=True
        ):
            true = _norm(
                [a - theta * b for a, b in zip(_matvec(matrix, y), y, strict=True)]
            )
            self.assertAlmostEqual(true, reported, delta=1e-9)
        self.assertLessEqual(
            _gram_defect([list(v) for v in result.eigenvectors]), 1e-12
        )

    def test_partial_run_gives_extreme_ritz_value_with_a_valid_residual_bound(
        self,
    ) -> None:
        """15 of 40 steps: top Ritz value below lambda_max, residual bounds hold."""
        n = 40
        matrix = _path_laplacian(n)
        lam_max = 2.0 - 2.0 * math.cos(n * math.pi / (n + 1))
        result = lanczos_eigenpairs(matrix, 15, seed=2)
        self.assertLessEqual(result.eigenvalues[0], lam_max + 1e-12)
        # There is an eigenvalue within the residual norm of every Ritz value.
        spectrum = [
            2.0 - 2.0 * math.cos(k * math.pi / (n + 1)) for k in range(1, n + 1)
        ]
        for theta, residual in zip(
            result.eigenvalues, result.residual_norms, strict=True
        ):
            self.assertLessEqual(
                min(abs(theta - s) for s in spectrum), residual + 1e-12
            )

    @staticmethod
    def _strakos(n: int, rho: float) -> list[float]:
        """Return the Strakos diagonal ``l1 + (i/(n-1)) (ln - l1) rho^(n-1-i)``.

        Its eigenvalues are the entries, known exactly; the clustering at the
        top makes Lanczos without reorthogonalization lose orthogonality
        within ``n`` steps.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 10.3]. No named equation is needed.

        """
        low, high = 0.1, 100.0
        return [
            low + (i / (n - 1)) * (high - low) * rho ** (n - 1 - i) for i in range(n)
        ]

    def test_loss_of_orthogonality_with_and_without_reorthogonalization(self) -> None:
        """Strakos n = 30: basis defect ~1e-16 with, order 1 without."""
        n = 30
        op = DiagonalOperator(self._strakos(n, 0.8))
        rng = random.Random(0)
        start = [rng.gauss(0.0, 1.0) for _ in range(n)]
        norm = _norm(start)
        start = [v / norm for v in start]
        counted = CountingOperator(op)
        with_basis, _, _, _ = _lanczos_recurrence(counted, start, n, True, 1e-12)
        without_basis, _, _, _ = _lanczos_recurrence(counted, start, n, False, 1e-12)
        self.assertLessEqual(_gram_defect(with_basis), 1e-13)
        self.assertGreaterEqual(_gram_defect(without_basis), 1e-1)

    def test_ghost_ritz_values_without_reorthogonalization(self) -> None:
        """Without it the top Ritz value is duplicated.

        With it all 30 values are exact.

        """
        n = 30
        spectrum = sorted(self._strakos(n, 0.8), reverse=True)
        op = DiagonalOperator(spectrum)
        full = lanczos_eigenpairs(op, n, reorthogonalize=True, seed=0)
        loose = lanczos_eigenpairs(op, n, reorthogonalize=False, seed=0)
        for got, want in zip(full.eigenvalues, spectrum, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)
        self.assertGreater(full.eigenvalues[0] - full.eigenvalues[1], 10.0)
        self.assertLess(loose.eigenvalues[0] - loose.eigenvalues[1], 1e-6)

    def test_invariant_subspace_breakdown_without_division_by_zero(self) -> None:
        """diag(1,1,1,2,2,2,5,5): the Krylov space has dimension 3, steps stop there."""
        op = DiagonalOperator([1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 5.0, 5.0])
        result = lanczos_eigenpairs(op, 8, seed=0)
        self.assertTrue(result.breakdown)
        self.assertEqual(result.steps, 3)
        for got, want in zip(result.eigenvalues, (5.0, 2.0, 1.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        self.assertLessEqual(max(result.residual_norms), 1e-12)
        self.assertEqual(result.counts.forward, 3)

    def test_degenerate_operators(self) -> None:
        """The zero operator and the identity stop after one step with exact values."""
        zero = lanczos_eigenpairs(DiagonalOperator([0.0] * 4), 3)
        self.assertTrue(zero.breakdown)
        self.assertEqual((zero.steps, zero.eigenvalues), (1, (0.0,)))
        identity = lanczos_eigenpairs(DiagonalOperator([2.0] * 5), 5)
        self.assertTrue(identity.breakdown)
        self.assertEqual((identity.steps, identity.eigenvalues), (1, (2.0,)))

    def test_operator_scale_far_from_one(self) -> None:
        """Entries near 1e-300 and 1e300.

        Eigenvalues are right (rescaled eigensolve).

        """
        for scale in (1e-300, 1e-150, 1e150, 1e300):
            with self.subTest(scale):
                op = DiagonalOperator([scale * v for v in (1.0, 2.0, 3.0, 4.0)])
                result = lanczos_eigenpairs(op, 4, seed=0)
                for got, want in zip(
                    result.eigenvalues, (4.0, 3.0, 2.0, 1.0), strict=True
                ):
                    self.assertAlmostEqual(got / scale, want, delta=1e-9)


class HutchinsonAuditTests(unittest.TestCase):
    """MR-03-11: Rademacher probes are unbiased; checked by enumeration in Fraction."""

    @staticmethod
    def _rational_matrix(n: int) -> list[list[int]]:
        """Return a symmetric integer matrix of order ``n``.

        References:
            [EQ-LINALG-KRY-003]. No equation is evaluated.

        """
        return [
            [((i + 1) * (j + 2) + i * j) % 7 - 3 for j in range(n)] for i in range(n)
        ]

    def test_exact_expectation_by_enumeration(self) -> None:
        """Identity behind the estimator: enumeration of all 2^n sign vectors.

        This checks the mathematics (mean and variance of one probe) and does
        not call the library; the library is exercised by the next test.
        """
        for n in range(2, 11):
            m = self._rational_matrix(n)
            m = [[m[min(i, j)][max(i, j)] for j in range(n)] for i in range(n)]
            total = Fraction(0)
            second_moment = Fraction(0)
            for signs in itertools.product((-1, 1), repeat=n):
                q = sum(
                    signs[i] * m[i][j] * signs[j] for i in range(n) for j in range(n)
                )
                total += q
                second_moment += q * q
            count = 2**n
            trace = sum(m[i][i] for i in range(n))
            self.assertEqual(total / count, trace, msg=f"n={n}")
            frob = sum(m[i][j] ** 2 for i in range(n) for j in range(n))
            diag = sum(m[i][i] ** 2 for i in range(n))
            variance = second_moment / count - (total / count) ** 2
            # The documented variance of one probe: 2 (||M||_F^2 - sum M_ii^2).
            self.assertEqual(variance, 2 * (frob - diag), msg=f"n={n}")

    def test_probes_are_rademacher_and_estimate_matches_exact_mean(self) -> None:
        """Recorded probes are +-1 with fair marginals.

        The estimate is their exact mean.

        """
        n = 6
        m = self._rational_matrix(n)
        m = [[m[min(i, j)][max(i, j)] for j in range(n)] for i in range(n)]
        recorded: list[tuple[float, ...]] = []

        def apply(z: tuple[float, ...]) -> list[float]:
            """Record the probe and apply the integer matrix.

            References:
                [EQ-LINALG-KRY-003]. No equation is evaluated.

            """
            recorded.append(tuple(z))
            return [float(sum(m[i][j] * z[j] for j in range(n))) for i in range(n)]

        op = CallbackOperator((n, n), apply, apply)
        probes = 2000
        result = hutchinson_trace(op, probes=probes, seed=11)
        self.assertEqual(len(recorded), probes)
        self.assertTrue(all(abs(v) == 1.0 for z in recorded for v in z))
        band = 5.0 / math.sqrt(probes)  # five standard errors of a +-1 mean
        for i in range(n):
            self.assertLessEqual(abs(sum(z[i] for z in recorded) / probes), band)
        for i, j in itertools.combinations(range(n), 2):
            self.assertLessEqual(abs(sum(z[i] * z[j] for z in recorded) / probes), band)
        exact_samples = [
            sum(int(z[i]) * m[i][j] * int(z[j]) for i in range(n) for j in range(n))
            for z in recorded
        ]
        self.assertAlmostEqual(
            result.estimate, float(Fraction(sum(exact_samples), probes)), delta=1e-9
        )
        trace = sum(m[i][i] for i in range(n))
        self.assertLessEqual(abs(result.estimate - trace), 5.0 * result.standard_error)
        # The reported standard error matches the exact one-probe variance.
        frob = sum(m[i][j] ** 2 for i in range(n) for j in range(n))
        diag = sum(m[i][i] ** 2 for i in range(n))
        exact_se = math.sqrt(2 * (frob - diag) / probes)
        self.assertAlmostEqual(result.standard_error / exact_se, 1.0, delta=0.2)

    def test_diagonal_operator_is_exact_for_every_probe(self) -> None:
        """z_i^2 = 1, so every sample of a diagonal M equals the trace."""
        result = hutchinson_trace(DiagonalOperator([1.0, 2.0, 3.5, -4.0]), probes=7)
        self.assertEqual(result.samples, (2.5,) * 7)
        self.assertEqual(result.standard_error, 0.0)


class RandomizedSvdAuditTests(unittest.TestCase):
    """MR-03-11: randomized SVD against a spectrum known by construction."""

    @staticmethod
    def _matrix_with_known_singular_values(
        sigma: list[float], rows: int, cols: int
    ) -> list[list[float]]:
        """Return ``H1 diag(sigma) H2`` with Householder reflectors ``H1``, ``H2``.

        Reflectors are orthogonal, so the singular values are exactly ``sigma``.

        References:
            [REF-GOLUB-VANLOAN-2013, Section 5.1]. No named equation is needed.

        """

        def reflector(size: int, seed: int) -> list[list[float]]:
            """Return ``I - 2 u u' / u'u`` for a seeded vector.

            References:
                [REF-GOLUB-VANLOAN-2013, Section 5.1]. No named equation is needed.

            """
            gen = random.Random(seed)
            u = [gen.gauss(0.0, 1.0) for _ in range(size)]
            uu = math.fsum(v * v for v in u)
            return [
                [(1.0 if i == j else 0.0) - 2.0 * u[i] * u[j] / uu for j in range(size)]
                for i in range(size)
            ]

        h1, h2 = reflector(rows, 1), reflector(cols, 2)
        core = [[0.0] * cols for _ in range(rows)]
        for i, s in enumerate(sigma):
            core[i][i] = s
        left = [
            [math.fsum(h1[i][k] * core[k][j] for k in range(rows)) for j in range(cols)]
            for i in range(rows)
        ]
        return [
            [math.fsum(left[i][k] * h2[k][j] for k in range(cols)) for j in range(cols)]
            for i in range(rows)
        ]

    def test_known_gap(self) -> None:
        """Sigma = (10, 5, 2, 0.01, ...).

        Rank 3 recovers the top three to 1e-8 relative.

        """
        sigma = [10.0, 5.0, 2.0, 0.01, 0.005, 0.002, 0.001, 0.0005]
        a = self._matrix_with_known_singular_values(sigma, 12, 9)
        result = randomized_svd(a, 3, oversampling=5, power_iterations=2, seed=3)
        for got, want in zip(result.singular_values, sigma[:3], strict=True):
            self.assertLessEqual(abs(got - want) / want, 1e-8)
        self.assertLessEqual(max(result.right_residuals), 1e-7)
        self.assertLessEqual(max(result.left_residuals), 1e-7)
        # Left and right vectors have orthonormal columns.
        for factor in (result.u, result.v):
            columns = [list(col) for col in zip(*factor, strict=True)]
            self.assertLessEqual(_gram_defect(columns), 1e-10)

    def test_zero_and_low_rank_operators(self) -> None:
        """A zero matrix and a rank-1 matrix are handled; extra triplets are zero."""
        zero = randomized_svd([[0.0] * 3] * 4, 2, oversampling=0)
        self.assertEqual(zero.singular_values, (0.0, 0.0))
        rank_one = randomized_svd(
            [[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]], 2, oversampling=0
        )
        self.assertAlmostEqual(rank_one.singular_values[0], 3.0, delta=1e-12)
        self.assertAlmostEqual(rank_one.singular_values[1], 0.0, delta=1e-12)

    def test_scale_far_from_one(self) -> None:
        """Operator entries near 1e-300 and 1e300 give the right values."""
        for scale in (1e-300, 1e-200, 1e200, 1e300):
            with self.subTest(scale):
                op = DiagonalOperator([scale * v for v in (3.0, 2.0, 1.0)])
                result = randomized_svd(op, 2, oversampling=1, seed=1)
                self.assertAlmostEqual(
                    result.singular_values[0] / scale, 3.0, delta=1e-9
                )
                self.assertAlmostEqual(
                    result.singular_values[1] / scale, 2.0, delta=1e-9
                )


class PowerIterationAuditTests(unittest.TestCase):
    """MR-03-11: the estimate is a lower bound; ``converged`` is a change test."""

    def test_lower_bound_and_known_value(self) -> None:
        """diag(3, 1, 0.5): the estimate is at most 3 (up to rounding).

        Close to it.

        """
        result = power_iteration(DiagonalOperator([3.0, 1.0, 0.5]), seed=5)
        self.assertLessEqual(result.estimate, 3.0 * (1.0 + 1e-14))
        self.assertAlmostEqual(result.estimate, 3.0, delta=1e-6)
        self.assertTrue(result.converged)

    def test_converged_means_small_change_not_small_error(self) -> None:
        """Pinned finding: a gap near one stops.

        Converged=True at error >> tolerance.

        """
        result = power_iteration(
            DiagonalOperator([1.0, 0.99999] + [0.1] * 8),
            tolerance=1e-8,
            max_iterations=100000,
            seed=3,
        )
        self.assertTrue(result.converged)
        self.assertLessEqual(result.estimate, 1.0 + 1e-14)
        self.assertGreater(1.0 - result.estimate, 10.0 * 1e-8)

    def test_scale_underflow_is_not_reported_as_converged(self) -> None:
        """At 1e-200 the squares underflow.

        The result may be off but never converged.

        """
        result = power_iteration(DiagonalOperator([1e-200, 2e-200, 3e-200]), seed=1)
        self.assertFalse(result.converged)


class DtypeRuleTests(unittest.TestCase):
    """MR-01-11: the declared binary64 input rule."""

    A = [[4.0, 1.0], [1.0, 3.0]]

    def test_real_number_types_are_converted_to_float64(self) -> None:
        """int, bool and Fraction entries give the same run as their float values."""
        base = conjugate_gradient(self.A, [1.0, 2.0])
        for label, b in (
            ("int", [1, 2]),
            ("fraction", [Fraction(1), Fraction(2)]),
            ("tuple", (1, 2)),
        ):
            with self.subTest(label):
                result = conjugate_gradient(self.A, b)
                self.assertEqual(result.solution, base.solution)
                self.assertTrue(all(type(v) is float for v in result.solution))
        self.assertEqual(
            conjugate_gradient(self.A, [True, False]).solution,
            conjugate_gradient(self.A, [1.0, 0.0]).solution,
        )

    @unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
    def test_numpy_real_arrays_widen_exactly(self) -> None:
        """float32, float16 and integer arrays are widened.

        The result uses their exact values.

        """
        import numpy as np

        for dtype in (np.float32, np.float16, np.int64, np.float64):
            with self.subTest(dtype.__name__):
                b = np.array([1.0, 2.0], dtype=dtype)
                widened = [float(v) for v in b]
                self.assertEqual(
                    conjugate_gradient(self.A, b).solution,
                    conjugate_gradient(self.A, widened).solution,
                )
        value = np.float32(0.1)
        self.assertEqual(float(value), 0.10000000149011612)  # exact widening, no repair
        result = lsqr(self.A, np.array([0.1, 0.2], dtype=np.float32))
        self.assertTrue(all(type(v) is float for v in result.solution))

    def test_text_and_complex_are_refused(self) -> None:
        """Strings, bytes and complex entries raise TypeError (also as a start)."""
        for solver in (conjugate_gradient, cgls, lsqr, lsmr):
            for bad in (["1", "2"], "12", b"12", [1 + 0j, 2.0], [None, 1.0]):
                with self.subTest((solver.__name__, repr(bad))):
                    with self.assertRaises(TypeError):
                        solver(self.A, bad)
            with self.subTest((solver.__name__, "initial")):
                with self.assertRaises(TypeError):
                    solver(self.A, [1.0, 2.0], initial=["0", "0"])

    @unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
    def test_numpy_complex_array_is_refused_not_truncated(self) -> None:
        """float() of a complex NumPy scalar would drop the imaginary part silently."""
        import numpy as np

        for dtype in (np.complex64, np.complex128):
            with self.assertRaises(TypeError):
                conjugate_gradient(self.A, np.array([1.0, 2.0], dtype=dtype))

    def test_nonfinite_and_out_of_range_values(self) -> None:
        """NaN, inf raise ValueError; an int beyond binary64 raises OverflowError."""
        for bad in ([math.nan, 1.0], [math.inf, 1.0], [-math.inf, 1.0]):
            with self.assertRaises(ValueError):
                conjugate_gradient(self.A, bad)
        with self.assertRaises(OverflowError):
            conjugate_gradient(self.A, [10**400, 1])

    def test_nonfinite_operator_output_is_refused(self) -> None:
        """An operator that returns NaN raises ValueError at the first application."""
        op = CallbackOperator(
            (2, 2), lambda x: [math.nan, 0.0], lambda y: [math.nan, 0.0]
        )
        for solver in (conjugate_gradient, cgls, lsqr, lsmr):
            with self.subTest(solver.__name__), self.assertRaises(ValueError):
                solver(op, [1.0, 2.0])
        with self.assertRaises(ValueError):
            lanczos_eigenpairs(op, 2)
        with self.assertRaises(ValueError):
            hutchinson_trace(op, probes=2)

    def test_generator_input_is_not_consumed_by_the_scan(self) -> None:
        """A one-shot iterable still works (the text scan skips unsized inputs)."""
        result = conjugate_gradient(self.A, (v for v in [1.0, 2.0]))
        self.assertTrue(result.converged)

    def test_dense_matrix_forms(self) -> None:
        """A dense row-sequence matrix and an explicit operator give identical runs."""
        by_matrix = conjugate_gradient(self.A, [1.0, 2.0])
        by_operator = conjugate_gradient(DenseOperator(self.A), [1.0, 2.0])
        self.assertEqual(by_matrix.solution, by_operator.solution)


class ReviewFixTests(unittest.TestCase):
    """Fixes of the review of ADR-0440: user errors, rounding floor, ranges."""

    A = [[4.0, 1.0], [1.0, 3.0]]

    def _failing_operator(self) -> CallbackOperator:
        """Return A whose second forward product raises ZeroDivisionError.

        References:
            [EQ-LINALG-OP-001]. No equation is evaluated.

        """
        calls = [0]
        matrix = self.A

        def forward(x: tuple[float, ...]) -> list[float]:
            """Apply A, failing on the second call.

            References:
                [EQ-LINALG-OP-001]. No equation is evaluated.

            """
            calls[0] += 1
            if calls[0] == 2:
                raise ZeroDivisionError("operator")
            return _matvec(matrix, x)

        return CallbackOperator((2, 2), forward, lambda y: _matvec(matrix, y))

    def test_user_arithmetic_errors_propagate(self) -> None:
        """A callback, an operator or a preconditioner error is not a breakdown."""
        b = [1.0, 2.0]
        for solver in (conjugate_gradient, cgls, lsqr, lsmr):
            for error in (ZeroDivisionError, OverflowError):
                with self.subTest((solver.__name__, error.__name__, "callback")):

                    def callback(k: int, x: object, r: float, e: type = error) -> bool:
                        """Raise the arithmetic error of the user code.

                        References:
                            [EQ-LINALG-KRY-004]. No equation is evaluated.

                        """
                        raise e("user")

                    with self.assertRaises(error):
                        solver(self.A, b, callback=callback)
            with self.subTest((solver.__name__, "operator")):
                with self.assertRaises(ZeroDivisionError):
                    solver(self._failing_operator(), b)
        with self.subTest("preconditioner"):
            calls = [0]

            def overflow(v: tuple[float, ...]) -> list[float]:
                """Fail on the second application, inside the protected loop.

                References:
                    [EQ-LINALG-KRY-011]. No equation is evaluated.

                """
                calls[0] += 1
                if calls[0] >= 2:
                    raise OverflowError("preconditioner")
                return list(v)

            pre = CallbackOperator((2, 2), overflow, overflow)
            with self.assertRaises(OverflowError):
                conjugate_gradient(self.A, b, preconditioner=pre)
            self.assertGreaterEqual(calls[0], 2)

    def test_nested_own_code_inside_user_operator_propagates(self) -> None:
        """An overflow of krylov code run by a user operator is not a breakdown."""
        calls = [0]

        def matvec(v: tuple[float, ...]) -> list[float]:
            """Run an overflowing helper of the module on the second call only.

            References:
                [EQ-LINALG-KRY-004]. No equation is evaluated.

            """
            calls[0] += 1
            if calls[0] == 2:
                krylov._dot([1e308, 1e308], [1.0, 1.0])
            return [2.0 * v[0], 3.0 * v[1]]

        op = CallbackOperator((2, 2), matvec, matvec)
        with self.assertRaises(OverflowError):
            conjugate_gradient(op, [1.0, 2.0])
        self.assertGreaterEqual(calls[0], 2)

    def test_cgls_underflowed_normal_product_is_not_exact(self) -> None:
        """A'r underflows with a moderate residual: breakdown, never exact."""
        a = [[4e-300, 1e-300], [1e-300, 3e-300], [1e-300, 1e-300]]
        result = cgls(a, [1e-30, 2e-30, 1e-30])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertFalse(result.converged)
        genuine = cgls([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], [0.0, 0.0, 1e-120])
        self.assertEqual(genuine.stop_reason, "exact")
        self.assertTrue(genuine.converged)

    def test_own_arithmetic_breakdown_where_the_base_raised(self) -> None:
        """Squared residual underflows: base raised ZeroDivisionError, now breakdown."""
        big = [[1e150, 0.0], [0.0, 1e150]]
        result = conjugate_gradient(big, [1e-200, 1e-200])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertFalse(result.converged)

    def test_raise_on_breakdown_still_raises_on_arithmetic_breakdown(self) -> None:
        """The documented option covers the arithmetic breakdown too."""
        big = [[1e150, 0.0], [0.0, 1e150]]
        with self.assertRaises(ValueError):
            conjugate_gradient(big, [1e-200, 1e-200], raise_on_breakdown=True)

    def test_zero_threshold_does_not_demote_rounding_noise(self) -> None:
        """Cgls with residual_tolerance=0 on a 1x1 system keeps its success."""
        result = cgls([[0.1]], [1 / 3], residual_tolerance=0.0, normal_tolerance=1e-12)
        self.assertNotEqual(result.stop_reason, "true_residual_check")
        self.assertTrue(result.converged)
        self.assertLessEqual(result.true_residual_norm, 1e-15)

    def test_zero_tolerance_idiom_on_many_small_problems(self) -> None:
        """Tolerance 0 (the idiom of several callers): no demotion of noise."""
        rng = random.Random(5)
        checked = 0
        for _ in range(150):
            n = rng.randint(1, 4)
            a = [[float(rng.randint(-3, 3)) for _ in range(n)] for _ in range(n)]
            spd = [
                [math.fsum(a[k][i] * a[k][j] for k in range(n)) for j in range(n)]
                for i in range(n)
            ]
            for i in range(n):
                spd[i][i] += 1.0
            b = [float(rng.randint(-5, 5)) for _ in range(n)]
            if not any(b):
                continue
            for result in (
                conjugate_gradient(spd, b, tolerance=0.0),
                cgls(spd, b, residual_tolerance=0.0),
            ):
                if result.stop_reason == "true_residual_check":
                    checked += 1
                    floor = (
                        16 * 2.2e-16 * (_norm(b) + _norm(_matvec(spd, result.solution)))
                    )
                    self.assertGreater(result.true_residual_norm, floor)
        self.assertEqual(checked, 0)

    def test_top_binade_does_not_overflow_the_rescaling(self) -> None:
        """Entries at 1e308 and 8.9e307 (>= 2^1023) are rescaled without error."""
        lan = lanczos_eigenpairs(DiagonalOperator([1e308, 5e307]), 2, seed=0)
        self.assertAlmostEqual(lan.eigenvalues[0] / 1e308, 1.0, delta=1e-12)
        self.assertAlmostEqual(lan.eigenvalues[1] / 5e307, 1.0, delta=1e-12)
        svd = randomized_svd(DiagonalOperator([8.9e307, 4.45e307]), 2, seed=0)
        self.assertAlmostEqual(svd.singular_values[0] / 8.9e307, 1.0, delta=1e-12)
        self.assertAlmostEqual(svd.singular_values[1] / 4.45e307, 1.0, delta=1e-12)

    def test_cgls_underflowed_normal_residual_is_not_exact(self) -> None:
        """A'r underflows to 0: the start must not be reported as an exact solve."""
        a = [[4e-200, 1e-200], [1e-200, 3e-200], [1e-200, 1e-200]]
        b = [1e-200, 2e-200, 1e-200]
        result = cgls(a, b)
        self.assertFalse(result.converged)
        self.assertNotEqual(result.stop_reason, "exact")
        # A genuine exact start (x0 = least-squares solution) stays exact.
        exact = cgls(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], [1.0, 2.0, 5.0], initial=[1.0, 2.0]
        )
        self.assertEqual(exact.stop_reason, "exact")
        self.assertTrue(exact.converged)

    def test_operator_and_data_scaled_together_never_a_false_success(self) -> None:
        """Scaling A and b by 1e+-60: a residual or normal stop is a right answer.

        Not every solver converges at such a scale (cgls breaks down, lsmr may
        stop on condition_limit with status singular); none may report a
        residual_tolerance or normal_tolerance success with a wrong solution.
        """
        exact = (1.0 / 11.0, 7.0 / 11.0)
        for scale in (1e-60, 1e60):
            a = [[v * scale for v in row] for row in self.A]
            b = [1.0 * scale, 2.0 * scale]
            for solver in (conjugate_gradient, cgls, lsqr, lsmr):
                with self.subTest((solver.__name__, scale)):
                    result = solver(a, b)
                    if result.stop_reason in ("residual_tolerance", "normal_tolerance"):
                        for got, want in zip(result.solution, exact, strict=True):
                            self.assertAlmostEqual(got, want, delta=1e-8)
                    else:
                        self.assertFalse(
                            result.status == "converged",
                            msg=result.stop_reason,
                        )

    def test_maximum_likelihood_linear_converges_where_the_base_did(self) -> None:
        """Poisson reference fits: converged as at the base, same solution.

        Reference values were recorded from the base source (before the
        true-residual gate): log-likelihood, sum, first and last entry of the
        estimate, iteration count. The solve is accepted on its recomputed
        residual (1e-8 of the right-hand side), so the fits are unchanged.
        """
        from uncertis.inverse.benchmarks.count_functional import poisson_image_benchmark

        cases = (
            (
                dict(size=16, seed=2),
                -30.597638498165054,
                8.119818458566336,
                0.3098751607516322,
                0.05061300296003385,
                4,
            ),
            (
                dict(size=16, width=0.04, exposure=1.0),
                -7.9918452064477385,
                11.661920536544025,
                1.772077638151178,
                1.7672157724905366,
                2,
            ),
            (
                dict(size=24, seed=4, exposure=5.0),
                -29.81335141097217,
                12.888594602519705,
                1.8336680329464403,
                0.5951910721246934,
                6,
            ),
            (
                dict(size=32, seed=3),
                -63.23301605425798,
                16.91368155405052,
                2.0537654395555394,
                -3.8769251113829566,
                2,
            ),
        )
        for options, loglik, total, first, last, iterations in cases:
            with self.subTest(tuple(options.items())):
                ref = poisson_image_benchmark(**options).reference
                self.assertTrue(ref.converged)
                self.assertEqual(ref.stop_reason, "decrement_tolerance")
                self.assertEqual(ref.iterations, iterations)
                self.assertAlmostEqual(ref.log_likelihood, loglik, delta=1e-9)
                self.assertAlmostEqual(math.fsum(ref.estimate), total, delta=1e-8)
                self.assertAlmostEqual(ref.estimate[0], first, delta=1e-8)
                self.assertAlmostEqual(ref.estimate[-1], last, delta=1e-8)


class StabilityLabelTests(unittest.TestCase):
    """Decision of ADR-0440: ``linalg.krylov`` keeps the package label ``stable``."""

    def test_label_is_stable(self) -> None:
        """No module override exists; the package label applies."""
        self.assertEqual(package_stability("numerics.linalg.krylov"), "stable")
        self.assertEqual(package_stability("uncertis.numerics.linalg"), "stable")


if __name__ == "__main__":
    unittest.main()
