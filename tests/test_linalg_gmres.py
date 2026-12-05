"""Tests for restarted GMRES with right and flexible preconditioning.

Expected values come from routes that do not import the module under test:
exact ``fractions.Fraction`` elimination written in this file, the exact
least-squares minimizer over the Krylov space (normal equations in rational
arithmetic), closed forms, and residuals recomputed in rational arithmetic
from the returned iterate. Fixture identifiers MI-09 and MI-11 are those of
the mathematical-infrastructure fixture list. [EQ-LINALG-GMRES-001].
"""

from __future__ import annotations

import math
import os
import unittest
from fractions import Fraction
from unittest import mock

from uncertis.numerics.linalg import (
    CallbackOperator,
    CountingOperator,
    DenseOperator,
    DiagonalOperator,
    ZeroOperator,
    gmres,
)
from uncertis.numerics.linalg.krylov import KrylovResult

SLOW = os.environ.get("UNCERTIS_SLOW") == "1"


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


def exact_matvec(matrix, vector):
    """Return ``A v`` in exact arithmetic."""
    return [
        sum((Fraction(a) * Fraction(v) for a, v in zip(row, vector, strict=True)), 0)
        for row in matrix
    ]


def exact_residual_norm(matrix, x, rhs):
    """Return ``||b - A x||`` computed from the exact values of the floats."""
    ax = exact_matvec(matrix, x)
    total = sum(((Fraction(b) - a) ** 2 for b, a in zip(rhs, ax, strict=True)), 0)
    return math.sqrt(float(total))


def krylov_minimum_residual(matrix, rhs, steps):
    """Exact minimum of ``||b - A x||`` over ``K_steps(A, b)`` (x_0 = 0).

    The columns ``A^k b`` span the Krylov space; the minimizer solves the
    normal equations of ``min ||b - (A K) c||`` in rational arithmetic.
    """
    n = len(rhs)
    vector = [Fraction(v) for v in rhs]
    krylov = []
    for _ in range(steps):
        krylov.append(vector)
        vector = exact_matvec(matrix, vector)
    images = [exact_matvec(matrix, column) for column in krylov]
    gram = [
        [sum((a * c for a, c in zip(left, right, strict=True)), 0) for right in images]
        for left in images
    ]
    target = [
        sum((a * Fraction(c) for a, c in zip(left, rhs, strict=True)), 0)
        for left in images
    ]
    coefficients = exact_solve(gram, target)
    residual = [
        Fraction(rhs[i]) - sum(coefficients[k] * images[k][i] for k in range(steps))
        for i in range(n)
    ]
    return math.sqrt(float(sum((r * r for r in residual), 0)))


def convection_diffusion(n, peclet=1.0):
    """Dense rows of the central-difference ``-u'' + Pe u'`` matrix (scaled by h^2)."""
    lower, diagonal, upper = -(1.0 + peclet / 2.0), 2.0, -(1.0 - peclet / 2.0)
    rows = []
    for i in range(n):
        row = [0.0] * n
        row[i] = diagonal
        if i > 0:
            row[i - 1] = lower
        if i < n - 1:
            row[i + 1] = upper
        rows.append(row)
    return rows


def tridiagonal_operator(n, lower, diagonal, upper):
    """Matrix-free tridiagonal operator; the transpose must never be used."""

    def forward(x):
        y = [diagonal * v for v in x]
        for i in range(1, n):
            y[i] += lower * x[i - 1]
        for i in range(n - 1):
            y[i] += upper * x[i + 1]
        return y

    def forbidden(_y):
        raise AssertionError("GMRES must not apply the transpose")

    return CallbackOperator((n, n), forward, forbidden)


NONNORMAL = [[1.0, 10.0, 0.0], [0.0, 1.0, 10.0], [0.0, 0.0, 1.0]]
NONNORMAL_RHS = [21.0, 32.0, 3.0]


class Mi09NonNormalTests(unittest.TestCase):
    """MI-09: A = [[1,10,0],[0,1,10],[0,0,1]], b = A (1,2,3) = (21,32,3)."""

    def test_full_dimension_recovers_the_exact_solution(self):
        """MI-09: full GMRES ends in at most three steps at (1, 2, 3)."""
        exact = exact_solve(NONNORMAL, NONNORMAL_RHS)
        self.assertEqual(exact, [1, 2, 3])
        result = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=1e-12)
        self.assertTrue(result.converged)
        self.assertEqual(result.status, "converged")
        self.assertLessEqual(result.iterations, 3)
        self.assertEqual(result.restart_cycles, 1)
        for got, want in zip(result.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), places=11)
        self.assertLessEqual(
            exact_residual_norm(NONNORMAL, result.solution, NONNORMAL_RHS),
            1e-12 * 38.4,
        )

    def test_exact_breakdown_is_a_success_here(self):
        """MI-09: the Krylov space reaches R^3 and the breakdown is happy."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=1e-12)
        self.assertEqual(result.iterations, 3)
        self.assertTrue(result.happy_breakdown)
        self.assertEqual(result.stop_reason, "residual_tolerance")

    def test_iterates_minimize_the_residual_over_the_krylov_space(self):
        """MI-09: step k attains the exact minimum over K_k(A, b)."""
        for steps in (1, 2):
            result = gmres(
                NONNORMAL,
                NONNORMAL_RHS,
                restart=steps,
                max_iterations=steps,
                tolerance=1e-14,
            )
            self.assertEqual(result.iterations, steps)
            self.assertEqual(result.restart_cycles, 1)
            self.assertFalse(result.converged)
            expected = krylov_minimum_residual(NONNORMAL, NONNORMAL_RHS, steps)
            self.assertAlmostEqual(result.residual_norm / expected, 1.0, places=10)
            self.assertAlmostEqual(
                exact_residual_norm(NONNORMAL, result.solution, NONNORMAL_RHS)
                / expected,
                1.0,
                places=10,
            )

    def test_restart_one_under_a_budget_does_not_converge(self):
        """MI-09: GMRES(1) with three steps misses what full GMRES(3) reaches."""
        short = gmres(NONNORMAL, NONNORMAL_RHS, restart=1, max_iterations=3)
        full = gmres(NONNORMAL, NONNORMAL_RHS, restart=3, max_iterations=3)
        self.assertFalse(short.converged)
        self.assertEqual(short.stop_reason, "max_iterations")
        self.assertEqual(short.status, "max_iterations")
        self.assertEqual((short.restart_cycles, short.inner_steps), (3, 3))
        self.assertTrue(full.converged)
        self.assertGreater(short.residual_norm, 1.0)
        # Three one-dimensional cycles cannot beat the exact optimum of
        # the first step by more than the three cycles' own progress.
        first = krylov_minimum_residual(NONNORMAL, NONNORMAL_RHS, 1)
        self.assertLess(short.residual_norm, first)

    def test_restart_one_stagnates_exactly_on_a_plane_rotation(self):
        """MI-09: b'Ab = 0 gives y = 0, so GMRES(1) makes no progress at all."""
        rotation = [[0.0, 1.0], [-1.0, 0.0]]
        rhs = [1.0, 0.0]
        stuck = gmres(rotation, rhs, restart=1)
        self.assertEqual(stuck.stop_reason, "stagnation")
        self.assertEqual(stuck.status, "stagnation")
        self.assertFalse(stuck.converged)
        self.assertEqual(stuck.solution, (0.0, 0.0))
        self.assertEqual(stuck.residual_norm, 1.0)
        solved = gmres(rotation, rhs, restart=2)
        self.assertTrue(solved.converged)
        self.assertEqual(
            [float(v) for v in exact_solve(rotation, rhs)], list(solved.solution)
        )

    def test_unsuccessful_breakdown_is_not_a_success(self):
        """MI-09: A v = 0 (inconsistent) breaks down without converging."""
        result = gmres([[0.0, 1.0], [0.0, 0.0]], [1.0, 0.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertEqual(result.status, "singular")
        self.assertFalse(result.converged)
        self.assertFalse(result.happy_breakdown)
        self.assertEqual(result.residual_norm, 1.0)

    def test_consistent_singular_breakdown_is_a_success(self):
        """MI-09: an invariant subspace that contains the solution succeeds."""
        result = gmres([[2.0, 0.0], [0.0, 0.0]], [4.0, 0.0])
        self.assertTrue(result.converged)
        self.assertTrue(result.happy_breakdown)
        self.assertEqual(result.solution, (2.0, 0.0))
        self.assertEqual(result.iterations, 1)

    def test_breakdown_misses_by_rounding_then_restart_converges(self):
        """MI-09: at tolerance 1e-30 the restart after the breakdown solves it."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=1e-30)
        self.assertTrue(result.converged)
        self.assertGreaterEqual(result.restart_cycles, 2)
        # The solver's own recomputed residual is exactly zero; the rational
        # residual of the returned floats is at rounding level.
        self.assertEqual(result.residual_norm, 0.0)
        self.assertLess(
            exact_residual_norm(NONNORMAL, result.solution, NONNORMAL_RHS), 1e-13
        )

    def test_breakdown_that_misses_the_target_is_reported(self):
        """MI-09: a happy breakdown with a large true residual is not success."""
        # Krylov space of b under the 2x2 block is invariant after one step,
        # but the second coordinate of b is outside the range of A.
        matrix = [[1.0, 0.0], [0.0, 0.0]]
        result = gmres(matrix, [1.0, 1.0])
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertAlmostEqual(result.residual_norm, 1.0, places=14)
        # The rejected rank-deficient step leaves the iterate of step one: the
        # minimizer (1, 1) of the first Krylov direction (1, 1)/sqrt(2).
        for got, want in zip(result.solution, (1.0, 1.0), strict=True):
            self.assertAlmostEqual(got, want, places=14)

    def test_no_transpose_is_applied(self):
        """MI-09: the operator is used forward only (a wrong transpose is moot)."""
        operator = tridiagonal_operator(6, -1.5, 3.0, -0.5)
        result = gmres(operator, [1.0] * 6, tolerance=1e-12)
        self.assertTrue(result.converged)
        self.assertEqual(result.counts.transpose, 0)


class ExactAgreementTests(unittest.TestCase):
    """Agreement with an independent rational dense solve on small systems."""

    def test_integer_systems_against_fraction_elimination(self):
        """Integer systems against fraction elimination."""
        cases = [
            ([[4, 1], [1, 3]], [1, 2]),
            ([[2, -1, 0], [3, 4, 1], [0, -2, 5]], [1, 0, 2]),
            ([[1, 2, 3, 4], [0, 5, 6, 7], [2, 0, 8, 9], [1, 1, 0, 10]], [1, 2, 3, 4]),
            ([[0, 2, 1], [1, 0, 3], [4, 1, 0]], [3, 4, 5]),
        ]
        for matrix, rhs in cases:
            with self.subTest(matrix=matrix):
                result = gmres(matrix, rhs, tolerance=1e-13)
                self.assertTrue(result.converged)
                self.assertLessEqual(result.iterations, len(rhs))
                for got, want in zip(
                    result.solution, exact_solve(matrix, rhs), strict=True
                ):
                    self.assertAlmostEqual(got, float(want), places=10)

    def test_convection_diffusion_small_against_fractions(self):
        """MI-11: the nonsymmetric 1D convection-diffusion matrix, Pe = 1."""
        matrix = convection_diffusion(7)
        rhs = [1.0, 0.0, -1.0, 2.0, 0.5, 0.0, 1.0]
        result = gmres(matrix, rhs, restart=7, tolerance=1e-13)
        self.assertTrue(result.converged)
        for got, want in zip(result.solution, exact_solve(matrix, rhs), strict=True):
            self.assertAlmostEqual(got, float(want), places=10)

    def test_result_is_a_krylov_result_with_a_true_residual(self):
        """Result is a krylov result with a true residual."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=1e-10)
        self.assertIsInstance(result, KrylovResult)
        self.assertEqual(result.method, "gmres")
        self.assertEqual(result.residual_norm, result.true_residual_norm)
        self.assertEqual(result.iterations, result.inner_steps)
        self.assertTrue(math.isnan(result.normal_residual_norm))
        self.assertEqual(result.residual_history[0], result.restart_residuals[0])
        # The reported residual is the true one of the returned iterate.
        self.assertAlmostEqual(
            result.true_residual_norm,
            exact_residual_norm(NONNORMAL, result.solution, NONNORMAL_RHS),
            delta=1e-13,
        )


class CountingTests(unittest.TestCase):
    """Cycles, inner steps and operator products are counted exactly."""

    def test_products_equal_steps_plus_residual_checks(self):
        """Products equal steps plus residual checks."""
        matrix = convection_diffusion(12)
        rhs = [1.0] * 12
        result = gmres(matrix, rhs, restart=4, tolerance=1e-10)
        self.assertTrue(result.converged)
        self.assertGreater(result.restart_cycles, 1)
        self.assertEqual(result.restart_length, 4)
        self.assertEqual(len(result.restart_residuals), result.restart_cycles + 1)
        self.assertEqual(
            result.counts.forward, result.inner_steps + len(result.restart_residuals)
        )
        self.assertEqual(result.counts.transpose, 0)
        self.assertEqual(len(result.residual_history), 1 + result.inner_steps)
        self.assertLessEqual(result.inner_steps, 4 * result.restart_cycles)

    def test_restart_longer_than_dimension_is_reduced(self):
        """Restart longer than dimension is reduced."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, restart=50, tolerance=1e-12)
        self.assertEqual(result.restart_length, 3)

    def test_budget_shortens_the_last_cycle(self):
        """Budget shortens the last cycle."""
        matrix = convection_diffusion(12)
        result = gmres(matrix, [1.0] * 12, restart=5, max_iterations=7, tolerance=0.0)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertEqual(result.inner_steps, 7)
        self.assertEqual(result.restart_cycles, 2)

    def test_zero_rhs_and_exact_start_take_no_step(self):
        """Zero rhs and exact start take no step."""
        zero = gmres(NONNORMAL, [0.0, 0.0, 0.0])
        self.assertEqual((zero.stop_reason, zero.iterations), ("zero_rhs", 0))
        self.assertTrue(zero.converged)
        self.assertEqual(zero.counts.forward, 1)
        exact = gmres(NONNORMAL, NONNORMAL_RHS, initial=[1.0, 2.0, 3.0])
        self.assertEqual((exact.stop_reason, exact.iterations), ("exact", 0))
        self.assertTrue(exact.converged)
        self.assertEqual(exact.restart_cycles, 0)


class RestartTests(unittest.TestCase):
    """Restart reproducibility."""

    def test_identical_calls_give_identical_results(self):
        """Identical calls give identical results."""
        matrix = convection_diffusion(15)
        rhs = [math.sin(i) for i in range(15)]
        first = gmres(matrix, rhs, restart=4, tolerance=1e-10)
        second = gmres(matrix, rhs, restart=4, tolerance=1e-10)
        # NaN-valued diagnostics make dataclass equality fail on Python 3.13,
        # which compares field by field; the repr is exact for every float.
        self.assertEqual(repr(first), repr(second))

    def test_two_cycles_equal_a_restart_from_the_first(self):
        """A cycle is a function of the iterate and the true residual only."""
        matrix = convection_diffusion(15)
        rhs = [math.sin(i) for i in range(15)]
        kwargs = {"restart": 4, "tolerance": 1e-30}
        one = gmres(matrix, rhs, max_iterations=4, **kwargs)
        again = gmres(matrix, rhs, initial=one.solution, max_iterations=4, **kwargs)
        both = gmres(matrix, rhs, max_iterations=8, **kwargs)
        self.assertEqual(both.restart_cycles, 2)
        self.assertEqual(both.solution, again.solution)

    def test_restart_equal_to_n_matches_the_default_on_small_systems(self):
        """Restart equal to n matches the default on small systems."""
        matrix = convection_diffusion(6)
        rhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        self.assertEqual(
            repr(gmres(matrix, rhs, restart=6)), repr(gmres(matrix, rhs, restart=None))
        )

    def test_short_restart_converges_on_a_well_conditioned_problem(self):
        """Short restart converges on a well conditioned problem."""
        n = 40
        matrix = [
            [
                (4.0 if i == j else -1.5 if j == i - 1 else -0.5 if j == i + 1 else 0.0)
                for j in range(n)
            ]
            for i in range(n)
        ]
        x_true = [math.cos(0.3 * i) for i in range(n)]
        rhs = [float(v) for v in exact_matvec(matrix, x_true)]
        result = gmres(matrix, rhs, restart=5, tolerance=1e-12)
        self.assertTrue(result.converged)
        self.assertGreater(result.restart_cycles, 1)
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(result.solution, x_true, strict=True)), 1e-10
        )


class ScalingTests(unittest.TestCase):
    """MI-11: scaling of A and b by 1e+-100 (representable) changes nothing."""

    def test_scaling_of_the_system(self):
        """Scaling of the system."""
        matrix = convection_diffusion(10)
        rhs = [1.0 + 0.1 * i for i in range(10)]
        reference = gmres(matrix, rhs, restart=10, tolerance=1e-12)
        self.assertTrue(reference.converged)
        for scale in (1e100, 1e-100):
            with self.subTest(scale=scale):
                scaled_matrix = [[scale * v for v in row] for row in matrix]
                scaled_rhs = [scale * v for v in rhs]
                result = gmres(scaled_matrix, scaled_rhs, restart=10, tolerance=1e-12)
                self.assertTrue(result.converged)
                self.assertEqual(result.iterations, reference.iterations)
                for got, want in zip(result.solution, reference.solution, strict=True):
                    self.assertAlmostEqual(got / want, 1.0, places=9)

    def test_scaling_of_the_right_hand_side_alone(self):
        """Scaling of the right hand side alone."""
        matrix = convection_diffusion(8)
        rhs = [1.0] * 8
        reference = gmres(matrix, rhs, restart=8, tolerance=1e-12)
        for scale in (1e100, 1e-100):
            result = gmres(matrix, [scale * v for v in rhs], restart=8, tolerance=1e-12)
            self.assertTrue(result.converged)
            for got, want in zip(result.solution, reference.solution, strict=True):
                self.assertAlmostEqual(got / (scale * want), 1.0, places=9)

    def test_outputs_stay_finite(self):
        """Outputs stay finite."""
        scale = 1e100
        matrix = [[scale * v for v in row] for row in convection_diffusion(6)]
        result = gmres(matrix, [scale] * 6, restart=6, tolerance=1e-12)
        self.assertTrue(all(math.isfinite(v) for v in result.solution))
        self.assertTrue(math.isfinite(result.residual_norm))


class PreconditionerTests(unittest.TestCase):
    """Right preconditioning and its refusals (MI-11)."""

    def test_exact_inverse_preconditioner_takes_one_step(self):
        """Exact inverse preconditioner takes one step."""
        matrix = convection_diffusion(5)
        inverse_columns = [
            [
                float(v)
                for v in exact_solve(matrix, [1 if i == j else 0 for i in range(5)])
            ]
            for j in range(5)
        ]
        inverse = [[inverse_columns[j][i] for j in range(5)] for i in range(5)]
        rhs = [1.0, -2.0, 0.5, 3.0, 1.0]
        result = gmres(
            matrix, rhs, preconditioner=DenseOperator(inverse), tolerance=1e-10
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.inner_steps, 1)
        # One application per inner step and one to map the correction back.
        self.assertEqual(result.preconditioner_applications, 2)
        for got, want in zip(result.solution, exact_solve(matrix, rhs), strict=True):
            self.assertAlmostEqual(got, float(want), places=9)

    def test_nearby_inverse_helps_and_the_residual_is_unpreconditioned(self):
        """The inverse of the Pe = 0 matrix preconditions the Pe = 0.2 matrix."""
        n = 20
        matrix = convection_diffusion(n, 0.2)
        nearby = convection_diffusion(n, 0.0)
        columns = [
            [
                float(v)
                for v in exact_solve(nearby, [1 if i == j else 0 for i in range(n)])
            ]
            for j in range(n)
        ]
        inverse = [[columns[j][i] for j in range(n)] for i in range(n)]
        rhs = [1.0 + 0.1 * i for i in range(n)]
        kwargs = {"restart": n, "tolerance": 1e-10}
        plain = gmres(matrix, rhs, **kwargs)
        good = gmres(matrix, rhs, preconditioner=DenseOperator(inverse), **kwargs)
        self.assertTrue(plain.converged and good.converged)
        self.assertLess(good.inner_steps, plain.inner_steps)
        norm_b = math.sqrt(sum(v * v for v in rhs))
        true = exact_residual_norm(matrix, good.solution, rhs)
        self.assertLessEqual(true, 1e-10 * norm_b * 1.001)
        self.assertAlmostEqual(good.residual_norm, true, delta=1e-12 * norm_b)
        for got, want in zip(good.solution, exact_solve(matrix, rhs), strict=True):
            self.assertAlmostEqual(got, float(want), places=8)

    def test_zero_preconditioner_breaks_down_without_success(self):
        """Zero preconditioner breaks down without success."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, preconditioner=ZeroOperator(3, 3))
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertEqual(result.solution, (0.0, 0.0, 0.0))

    def test_invalid_preconditioners_are_refused(self):
        """Invalid preconditioners are refused."""
        with self.assertRaises(ValueError):
            gmres(
                NONNORMAL,
                NONNORMAL_RHS,
                preconditioner=DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            )
        bad = CallbackOperator(
            (3, 3), lambda v: [math.nan, 0.0, 0.0], lambda v: list(v)
        )
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, preconditioner=bad)
        with self.assertRaises(TypeError):
            gmres(NONNORMAL, NONNORMAL_RHS, preconditioner=3.0)


class FlexibleTests(unittest.TestCase):
    """FGMRES: a preconditioner that changes between applications."""

    @staticmethod
    def varying(matrix):
        """Three different approximate inverses, used in turn.

        ``D^-1``, ``D^-1 - D^-1 L D^-1`` and ``D^-1 - D^-1 U D^-1`` (one
        Neumann term of each triangle), so the search space really changes.
        """
        n = len(matrix)
        d = [matrix[i][i] for i in range(n)]
        calls = [0]

        def apply(v):
            calls[0] += 1
            kind = calls[0] % 3
            u = [vi / di for vi, di in zip(v, d, strict=True)]
            if kind == 0:
                return u
            out = list(u)
            for i in range(n):
                if kind == 1 and i > 0:
                    out[i] -= matrix[i][i - 1] * u[i - 1] / d[i]
                if kind == 2 and i < n - 1:
                    out[i] -= matrix[i][i + 1] * u[i + 1] / d[i]
            return out

        return CallbackOperator((n, n), apply, apply)

    def test_flexible_converges_with_a_varying_preconditioner(self):
        """Flexible converges with a varying preconditioner."""
        n = 24
        matrix = convection_diffusion(n, 1.0)
        rhs = [math.sin(0.4 * i) + 1.0 for i in range(n)]
        result = gmres(
            matrix,
            rhs,
            restart=n,
            tolerance=1e-10,
            preconditioner=self.varying(matrix),
            flexible=True,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.method, "fgmres")
        self.assertTrue(result.flexible)
        norm_b = math.sqrt(sum(v * v for v in rhs))
        self.assertLessEqual(
            exact_residual_norm(matrix, result.solution, rhs), 1e-10 * norm_b * 1.001
        )
        exact = exact_solve(matrix, rhs)
        for got, want in zip(result.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), places=8)
        # Without the correction back-mapping: one application per step.
        self.assertEqual(result.preconditioner_applications, result.inner_steps)

    def test_ordinary_form_is_wrong_for_a_varying_preconditioner(self):
        """Negative control: fixed-P algebra with a changing P is not valid."""
        n = 24
        matrix = convection_diffusion(n, 1.0)
        rhs = [math.sin(0.4 * i) + 1.0 for i in range(n)]
        ordinary = gmres(
            matrix,
            rhs,
            restart=n,
            max_iterations=n,
            tolerance=1e-10,
            preconditioner=self.varying(matrix),
        )
        # The run is honest: it reports the true residual of what it returns.
        self.assertAlmostEqual(
            ordinary.residual_norm,
            exact_residual_norm(matrix, ordinary.solution, rhs),
            delta=1e-12,
        )
        self.assertFalse(ordinary.converged)

    def test_flexible_equals_ordinary_for_a_fixed_preconditioner(self):
        """Flexible equals ordinary for a fixed preconditioner."""
        n = 18
        matrix = convection_diffusion(n, 1.5)
        rhs = [1.0 + 0.1 * i for i in range(n)]
        jacobi = DiagonalOperator([1.0 / matrix[i][i] for i in range(n)])
        kwargs = {"restart": n, "tolerance": 1e-12, "preconditioner": jacobi}
        ordinary = gmres(matrix, rhs, **kwargs)
        flexible = gmres(matrix, rhs, flexible=True, **kwargs)
        self.assertTrue(ordinary.converged and flexible.converged)
        self.assertEqual(ordinary.inner_steps, flexible.inner_steps)
        for a, b in zip(ordinary.solution, flexible.solution, strict=True):
            self.assertAlmostEqual(a, b, places=10)


class OrthogonalizationTests(unittest.TestCase):
    """Near-dependent Arnoldi vectors and the optional second pass (MI-11)."""

    def test_ill_conditioned_diagonal_reports_the_true_residual(self):
        """Ill conditioned diagonal reports the true residual."""
        n = 8
        diagonal = [10.0 ** (-12.0 * i / (n - 1)) for i in range(n)]
        matrix = [[diagonal[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
        rhs = [1.0] * n
        for reorthogonalize in (False, True):
            with self.subTest(reorthogonalize=reorthogonalize):
                result = gmres(
                    matrix,
                    rhs,
                    restart=n,
                    tolerance=1e-10,
                    reorthogonalize=reorthogonalize,
                )
                true = exact_residual_norm(matrix, result.solution, rhs)
                self.assertAlmostEqual(result.residual_norm, true, delta=1e-13)
                self.assertTrue(result.converged, result.stop_reason)
                self.assertLessEqual(true, 1e-10 * math.sqrt(n) * 1.001)
                self.assertTrue(all(math.isfinite(v) for v in result.solution))

    def test_second_pass_costs_no_extra_operator_products(self):
        """Second pass costs no extra operator products."""
        matrix = convection_diffusion(12)
        rhs = [1.0] * 12
        plain = gmres(matrix, rhs, restart=6, tolerance=1e-10)
        twice = gmres(matrix, rhs, restart=6, tolerance=1e-10, reorthogonalize=True)
        self.assertEqual(plain.counts, twice.counts)
        self.assertTrue(plain.converged and twice.converged)
        for a, b in zip(plain.solution, twice.solution, strict=True):
            self.assertAlmostEqual(a, b, places=8)


class RestartAfterBreakdownTests(unittest.TestCase):
    """A breakdown or a rejected pivot ends the cycle, not the run."""

    def test_rounding_level_breakdown_is_refined_by_a_restart(self):
        """Breakdown cycles that miss the target by rounding are restarted."""
        cases = [
            ("diag(1, 1e-12)", [[1.0, 0.0], [0.0, 1e-12]], [1.0, 1.0]),
            ("triangular 1e6", [[1.0, 1e6], [0.0, 1.0]], [1.0, 1.0]),
        ]
        for name, matrix, rhs in cases:
            with self.subTest(name):
                result = gmres(matrix, rhs, tolerance=1e-10)
                self.assertTrue(result.converged, result.stop_reason)
                norm_b = math.sqrt(sum(v * v for v in rhs))
                true = exact_residual_norm(matrix, result.solution, rhs)
                self.assertLessEqual(true, 1e-10 * norm_b * 1.001)

    def test_rejected_pivot_is_refined_by_a_restart(self):
        """diag(1, 1e-16) and A = I with a badly scaled P are solved."""
        result = gmres([[1.0, 0.0], [0.0, 1e-16]], [1.0, 1.0], tolerance=1e-10)
        self.assertTrue(result.converged, result.stop_reason)
        self.assertGreater(result.rejected_steps, 0)
        self.assertEqual(result.solution[0], 1.0)
        self.assertAlmostEqual(result.solution[1] / 1e16, 1.0, places=10)
        identity = [[1.0, 0.0], [0.0, 1.0]]
        scaled = DiagonalOperator([1.0, 1e-16])
        result = gmres(identity, [1.0, 1.0], preconditioner=scaled, tolerance=1e-10)
        self.assertTrue(result.converged, result.stop_reason)
        for got in result.solution:
            self.assertAlmostEqual(got, 1.0, places=10)

    def test_genuinely_singular_cases_keep_their_status_and_iterate(self):
        """Inconsistent singular systems still end as breakdown."""
        result = gmres([[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0])
        self.assertEqual((result.stop_reason, result.status), ("breakdown", "singular"))
        self.assertFalse(result.converged)
        for got, want in zip(result.solution, (1.0, 1.0), strict=True):
            self.assertAlmostEqual(got, want, places=14)
        self.assertAlmostEqual(result.residual_norm, 1.0, places=14)
        result = gmres([[0.0, 1.0], [0.0, 0.0]], [1.0, 0.0])
        self.assertEqual((result.stop_reason, result.status), ("breakdown", "singular"))
        self.assertEqual(result.solution, (0.0, 0.0))

    def test_counting_identities_with_rejected_steps(self):
        """Products: steps + rejected steps + residual evaluations."""
        for matrix, rhs in (
            ([[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0]),
            ([[0.0, 1.0], [0.0, 0.0]], [1.0, 0.0]),
            ([[1.0, 0.0], [0.0, 1e-16]], [1.0, 1.0]),
        ):
            with self.subTest(matrix=matrix):
                result = gmres(matrix, rhs)
                self.assertGreater(result.rejected_steps, 0)
                self.assertEqual(
                    result.counts.forward,
                    result.inner_steps
                    + result.rejected_steps
                    + len(result.restart_residuals),
                )
                self.assertEqual(len(result.residual_history), 1 + result.inner_steps)
        # Concrete counts for the first system: cycle 1 applies A twice (one
        # accepted, one rejected), cycle 2 once (rejected); three residuals.
        result = gmres([[1.0, 0.0], [0.0, 0.0]], [1.0, 1.0])
        self.assertEqual(
            (result.inner_steps, result.rejected_steps, result.counts.forward),
            (1, 2, 6),
        )

    def test_preconditioner_applications_with_rejected_steps(self):
        """One per applied product, plus one back-map per cycle with a step."""
        identity = [[1.0, 0.0], [0.0, 1.0]]
        result = gmres(
            identity, [1.0, 1.0], preconditioner=DiagonalOperator([1.0, 1e-16])
        )
        accepted_cycles = sum(1 for _ in range(result.restart_cycles))
        self.assertGreater(result.rejected_steps, 0)
        self.assertLessEqual(
            result.preconditioner_applications,
            result.inner_steps + result.rejected_steps + accepted_cycles,
        )
        self.assertGreaterEqual(
            result.preconditioner_applications,
            result.inner_steps + result.rejected_steps,
        )
        zero = gmres(NONNORMAL, NONNORMAL_RHS, preconditioner=ZeroOperator(3, 3))
        self.assertEqual(zero.inner_steps, 0)
        self.assertEqual(zero.preconditioner_applications, zero.rejected_steps)

    def test_zero_target_is_not_reported_as_breakdown(self):
        """A zero target at rounding level ends as no progress, not as breakdown."""
        zero_rhs = gmres([[2.0, 1.0], [0.0, 3.0]], [0.0, 0.0], initial=[1.0, 1.0])
        self.assertNotEqual(zero_rhs.stop_reason, "breakdown")
        self.assertLess(zero_rhs.residual_norm, 1e-14)
        self.assertIn(zero_rhs.stop_reason, ("stagnation", "max_iterations"))
        self.assertFalse(zero_rhs.converged)
        with_atol = gmres(
            [[2.0, 1.0], [0.0, 3.0]], [0.0, 0.0], initial=[1.0, 1.0], atol=1e-12
        )
        self.assertTrue(with_atol.converged)
        exact = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=0.0)
        self.assertNotEqual(exact.stop_reason, "breakdown")
        self.assertLess(exact.residual_norm, 1e-13)
        self.assertFalse(exact.converged and exact.residual_norm != 0.0)


class ExactRestartedIterateTests(unittest.TestCase):
    """Exact (Fraction) iterates of restarted and flexible variants."""

    @staticmethod
    def exact_cycle(matrix, p_matrix, x, rhs, steps):
        """One right-preconditioned cycle in exact arithmetic.

        ``x + P w`` with ``w`` minimizing ``||r - A P w||`` over
        ``span{r, (AP) r, ..., (AP)^(steps-1) r}``.
        """
        ap = [
            [
                sum(Fraction(matrix[i][k]) * Fraction(p_matrix[k][j]) for k in range(4))
                for j in range(4)
            ]
            for i in range(4)
        ]
        r = [Fraction(b) - a for b, a in zip(rhs, exact_matvec(matrix, x), strict=True)]
        space = []
        vector = r
        for _ in range(steps):
            space.append(vector)
            vector = exact_matvec(ap, vector)
        images = [exact_matvec(ap, w) for w in space]
        gram = [
            [sum((a * c for a, c in zip(u, v, strict=True)), 0) for v in images]
            for u in images
        ]
        target = [sum((a * c for a, c in zip(u, r, strict=True)), 0) for u in images]
        coeff = exact_solve(gram, target)
        combo = [sum(coeff[k] * space[k][i] for k in range(steps)) for i in range(4)]
        return [xi + c for xi, c in zip(x, exact_matvec(p_matrix, combo), strict=True)]

    def test_restarted_right_preconditioned_iterate(self):
        """Two cycles of GMRES(2) with a nonsymmetric P equal the exact ones."""
        matrix = [
            [2.0, 1.0, 0.0, 0.0],
            [-1.0, 3.0, 1.0, 0.0],
            [0.0, -2.0, 4.0, 1.0],
            [1.0, 0.0, -1.0, 5.0],
        ]
        rhs = [1.0, 2.0, -1.0, 3.0]
        p_matrix = [
            [0.5, 0.0, 0.0, 0.0],
            [0.1, 0.3, 0.0, 0.0],
            [0.0, 0.1, 0.25, 0.0],
            [0.05, 0.0, 0.1, 0.2],
        ]
        exact = [Fraction(0)] * 4
        for _ in range(2):
            exact = self.exact_cycle(matrix, p_matrix, exact, rhs, 2)
        result = gmres(
            matrix,
            rhs,
            restart=2,
            max_iterations=4,
            tolerance=1e-30,
            preconditioner=DenseOperator(p_matrix),
        )
        self.assertEqual((result.restart_cycles, result.inner_steps), (2, 4))
        for got, want in zip(result.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-13 * (1 + abs(want)))

    def test_flexible_iterate_with_three_different_preconditioners(self):
        """FGMRES equals the exact minimizer over span(Z) for changing P_j."""
        n = 6
        matrix = convection_diffusion(n, 1.0)
        rhs = [1.0, -1.0, 2.0, 0.5, 0.0, 1.0]
        steps = 4
        apply = FlexibleTests.varying(matrix)
        # Exact oracle: Z from unnormalized Gram-Schmidt, P applied in the
        # same order as the solver (the callback is deterministic by call).
        oracle_apply = FlexibleTests.varying(matrix)

        def dot(u, v):
            return sum((a * b for a, b in zip(u, v, strict=True)), 0)

        r = [Fraction(v) for v in rhs]
        us = [r]
        zs = []
        for j in range(steps):
            z = [Fraction(v) for v in oracle_apply.matvec([float(c) for c in us[j]])]
            zs.append(z)
            w = exact_matvec(matrix, z)
            for u in us:
                coeff = dot(w, u) / dot(u, u)
                w = [a - coeff * b for a, b in zip(w, u, strict=True)]
            us.append(w)
        images = [exact_matvec(matrix, z) for z in zs]
        gram = [[dot(a, c) for c in images] for a in images]
        target = [dot(a, r) for a in images]
        coeff = exact_solve(gram, target)
        residual = [
            r[i] - sum(coeff[k] * images[k][i] for k in range(steps)) for i in range(n)
        ]
        expected = math.sqrt(float(dot(residual, residual)))
        result = gmres(
            matrix,
            rhs,
            restart=steps,
            max_iterations=steps,
            tolerance=1e-30,
            preconditioner=apply,
            flexible=True,
        )
        self.assertEqual(result.inner_steps, steps)
        self.assertAlmostEqual(result.residual_norm / expected, 1.0, places=9)


class CallbackAndValidationTests(unittest.TestCase):
    """Callback semantics, input validation and non-mutation."""

    def test_callback_stop_is_cancelled_not_converged(self):
        """Callback stop is cancelled not converged."""
        matrix = convection_diffusion(12)
        seen = []

        def stop(k, x, norm):
            seen.append((k, norm))
            return True

        result = gmres(matrix, [1.0] * 12, restart=3, tolerance=1e-12, callback=stop)
        self.assertEqual(result.stop_reason, "callback")
        self.assertEqual(result.status, "cancelled")
        self.assertFalse(result.converged)
        self.assertEqual(seen[0][0], 3)
        self.assertEqual(seen[0][1], result.residual_norm)

    def test_inputs_are_not_mutated(self):
        """Inputs are not mutated."""
        matrix = [list(row) for row in NONNORMAL]
        rhs = list(NONNORMAL_RHS)
        start = [0.5, 0.5, 0.5]
        gmres(matrix, rhs, initial=start)
        self.assertEqual(matrix, NONNORMAL)
        self.assertEqual(rhs, NONNORMAL_RHS)
        self.assertEqual(start, [0.5, 0.5, 0.5])

    def test_invalid_arguments(self):
        """Invalid arguments."""
        with self.assertRaises(ValueError):
            gmres([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, [1.0, 2.0])
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, [1.0, math.nan, 0.0])
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, initial=[0.0, 0.0])
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, restart=0)
        with self.assertRaises(TypeError):
            gmres(NONNORMAL, NONNORMAL_RHS, restart=2.5)
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, tolerance=-1.0)
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, max_iterations=0)
        with self.assertRaises(ValueError):
            gmres(NONNORMAL, NONNORMAL_RHS, stagnation_tolerance=1.0)
        with self.assertRaises(TypeError):
            gmres(NONNORMAL, NONNORMAL_RHS, flexible=1)

    def test_operator_returning_nan_is_never_a_success(self):
        """Operator returning nan is never a success."""
        bad = CallbackOperator((3, 3), lambda v: [math.nan] * 3, lambda v: list(v))
        with self.assertRaises(ValueError):
            gmres(bad, NONNORMAL_RHS)

    def test_absolute_tolerance(self):
        """Absolute tolerance."""
        result = gmres(NONNORMAL, NONNORMAL_RHS, tolerance=0.0, atol=1e-9)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.residual_norm, 1e-9)


class MatrixFreeTests(unittest.TestCase):
    """A matrix-free solve without any dense allocation."""

    def _run(self, n, restart):
        operator = CountingOperator(tridiagonal_operator(n, -1.5, 4.0, -0.5))
        x_true = [math.sin(0.001 * i) for i in range(n)]
        rhs = list(operator.matvec(x_true))
        calls_before = operator.counts.forward
        with mock.patch(
            "uncertis.numerics.linalg.operators.materialize",
            side_effect=AssertionError("dense materialization"),
        ):
            result = gmres(operator, rhs, restart=restart, tolerance=1e-10)
        self.assertEqual(operator.counts.forward - calls_before, result.counts.forward)
        # Row and column sums of |A^-1| are at most 1 / (4 - 2) (the matrix is
        # strictly diagonally dominant by rows and columns with margins 2 and
        # 2.5), so ||A^-1||_2 <= 1/2 and ||x - x*||_2 <= ||r||_2 / 2.
        error = math.sqrt(
            math.fsum(
                (a - b) ** 2 for a, b in zip(result.solution, x_true, strict=True)
            )
        )
        self.assertLessEqual(error, 0.5 * result.residual_norm * 1.0001)
        self.assertEqual(operator.counts.transpose, 0)
        return result

    def test_ten_thousand_unknowns(self):
        """Ten thousand unknowns, no dense matrix, forward products only."""
        result = self._run(10_000, 12)
        self.assertTrue(result.converged)
        self.assertLessEqual(result.inner_steps, 60)

    @unittest.skipUnless(SLOW, "slow tier")
    def test_one_hundred_thousand_unknowns(self):
        """One hundred thousand unknowns (slow tier)."""
        result = self._run(100_000, 10)
        self.assertTrue(result.converged)


if __name__ == "__main__":
    unittest.main()
