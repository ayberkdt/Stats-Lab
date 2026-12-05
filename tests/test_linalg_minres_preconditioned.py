"""Tests for preconditioned MINRES, the CG curvature audit and backward error.

Fixtures MI-07, MI-08 and the indefinite and ill-conditioned parts of MI-11
of the mathematical-infrastructure plan. References come from independent
routes: exact ``fractions.Fraction`` elimination and an exact conjugate
gradient written in this file, the plain solver applied to an explicitly
transformed system, closed forms, and a frozen copy of the earlier ``minres``
(``minres_base_snapshot``) for bit identity of the unpreconditioned path.
[EQ-LINALG-KRY-004], [EQ-LINALG-KRY-011], [EQ-LINALG-KRY-012],
[EQ-LINALG-PMR-001], [EQ-LINALG-PMR-002].
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import minres_base_snapshot as base

from uncertis.numerics.linalg import (
    CallbackOperator,
    CountingOperator,
    DenseOperator,
    DiagonalOperator,
    KrylovResult,
    PreconditionedKrylovResult,
    ZeroOperator,
    conjugate_gradient,
    jacobi_preconditioner,
    minres,
    normwise_backward_error,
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


def frac_matvec(matrix, vector):
    """Return ``A v`` exactly."""
    return [
        sum((Fraction(a) * Fraction(v) for a, v in zip(row, vector, strict=True)), 0)
        for row in matrix
    ]


def frac_dot(left, right):
    """Return ``u'w`` exactly."""
    return sum((Fraction(a) * Fraction(b) for a, b in zip(left, right, strict=True)), 0)


def exact_cg_iterates(matrix, rhs, inverse_diag, steps):
    """Conjugate gradients in exact arithmetic, ``P = diag(inverse_diag)``.

    Returns the list of iterates ``x_1, ..., x_steps`` (stopping early when
    the residual vanishes) and the list of curvatures ``p'A p``.
    """
    n = len(rhs)
    x = [Fraction(0)] * n
    r = [Fraction(v) for v in rhs]
    z = [ri * Fraction(d) for ri, d in zip(r, inverse_diag, strict=True)]
    p = list(z)
    gamma = frac_dot(r, z)
    iterates = []
    curvatures = []
    for _ in range(steps):
        q = frac_matvec(matrix, p)
        curvature = frac_dot(p, q)
        curvatures.append(curvature)
        if curvature <= 0:
            break
        alpha = gamma / curvature
        x = [xi + alpha * pi for xi, pi in zip(x, p, strict=True)]
        r = [ri - alpha * qi for ri, qi in zip(r, q, strict=True)]
        iterates.append(list(x))
        if all(ri == 0 for ri in r):
            break
        z = [ri * Fraction(d) for ri, d in zip(r, inverse_diag, strict=True)]
        gamma_new = frac_dot(r, z)
        p = [zi + (gamma_new / gamma) * pi for zi, pi in zip(z, p, strict=True)]
        gamma = gamma_new
    return iterates, curvatures


def tridiagonal(n, diag, off=-1.0):
    """Return the dense tridiagonal matrix ``tri(off, diag, off)``."""
    return [
        [diag if i == j else (off if abs(i - j) == 1 else 0.0) for j in range(n)]
        for i in range(n)
    ]


def same(a, b):
    """Compare two results bit for bit through their repr."""
    return repr(a) == repr(b)


class UnpreconditionedBitIdentityTests(unittest.TestCase):
    """The default call reproduces the earlier ``minres`` bit for bit."""

    def cases(self):
        """Return ``(name, operator, rhs, keywords)`` for fixed cases."""
        indefinite = tridiagonal(8, 1.3)
        spectrum = [2.0, -1.5, 1.0, -0.5, 1e-13, -1e-13]
        return [
            ("spd2", DenseOperator([[4, 1], [1, 3]]), [1.0, 2.0], {}),
            ("swap", DenseOperator([[0, 1], [1, 0]]), [2.0, 3.0], {}),
            (
                "indefinite8",
                DenseOperator(indefinite),
                [float(i + 1) for i in range(8)],
                {},
            ),
            ("spectrum", DiagonalOperator(spectrum), [1.0] * 6, {}),
            (
                "initial",
                DenseOperator(tridiagonal(6, 2.5)),
                [1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
                {"initial": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]},
            ),
            ("zero_rhs", DenseOperator([[4, 1], [1, 3]]), [0.0, 0.0], {}),
            (
                "exact_start",
                DenseOperator([[4, 1], [1, 3]]),
                [6.0, 7.0],
                {"initial": [1.0, 2.0]},
            ),
            (
                "capped",
                DenseOperator(tridiagonal(10, 2.0)),
                [1.0] * 10,
                {"max_iterations": 3},
            ),
            (
                "no_probe",
                DenseOperator(tridiagonal(5, 2.2)),
                [1.0] * 5,
                {"symmetry_tolerance": None, "tolerance": 1e-14},
            ),
            (
                "callback",
                DenseOperator(tridiagonal(10, 2.2)),
                [1.0] * 10,
                {"callback": lambda k, x, r: k >= 2},
            ),
        ]

    def test_default_call_matches_frozen_base(self) -> None:
        """Every fixed case equals the frozen base result, repr for repr."""
        for name, operator, rhs, keywords in self.cases():
            with self.subTest(case=name):
                new = minres(operator, rhs, **keywords)
                old = base.minres(operator, rhs, **keywords)
                self.assertTrue(same(new, old), msg=f"{new!r}\n{old!r}")
                self.assertIs(type(new), KrylovResult)

    def test_stored_literals(self) -> None:
        """Stored values of the base run (relative 1e-12: libm may differ)."""
        result = minres(DenseOperator([[4, 1], [1, 3]]), [1.0, 2.0])
        self.assertEqual(result.iterations, 2)
        self.assertEqual(result.stop_reason, "residual_tolerance")
        self.assertEqual(result.counts.forward, 7)
        for got, want in zip(
            result.solution, (0.09090909090909088, 0.6363636363636362), strict=True
        ):
            self.assertAlmostEqual(got, want, delta=1e-12)
        swap = minres(DenseOperator([[0, 1], [1, 0]]), [2.0, 3.0])
        self.assertEqual(swap.iterations, 2)
        for got, want in zip(swap.solution, (3.0, 2.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_identity_preconditioner_is_plain_minres(self) -> None:
        """``P = I`` gives the plain iterates (ratio of recursions is 1)."""
        matrix = tridiagonal(8, 1.3)
        rhs = [float(i + 1) for i in range(8)]
        plain = []
        pre = []
        minres(
            DenseOperator(matrix), rhs, callback=lambda k, x, r: plain.append(x) or 0
        )
        identity = DiagonalOperator([1.0] * 8)
        minres(
            DenseOperator(matrix),
            rhs,
            preconditioner=identity,
            callback=lambda k, x, r: pre.append(x) or 0,
        )
        self.assertEqual(len(plain), len(pre))
        for a, b in zip(plain, pre, strict=True):
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-9 * (1 + abs(u)))


class ConjugateGradientAuditTests(unittest.TestCase):
    """MI-07 and MI-08: the CG hook and the curvature refusal."""

    A = [[4, 1], [1, 3]]

    def test_mi07_exact_fractions_plain_and_jacobi(self) -> None:
        """MI-07: ``x = (1/11, 7/11)``; iterates match exact CG, both cases."""
        exact = exact_solve(self.A, [1, 2])
        self.assertEqual(exact, [Fraction(1, 11), Fraction(7, 11)])
        for label, inverse_diag, kwargs in (
            ("plain", [1, 1], {}),
            (
                "jacobi",
                [Fraction(1, 4), Fraction(1, 3)],
                {"preconditioner": jacobi_preconditioner([4.0, 3.0])},
            ),
        ):
            with self.subTest(label=label):
                steps, _ = exact_cg_iterates(self.A, [1, 2], inverse_diag, 5)
                seen = []
                result = conjugate_gradient(
                    DenseOperator(self.A),
                    [1.0, 2.0],
                    callback=lambda k, x, r, seen=seen: seen.append(x) or False,
                    **kwargs,
                )
                self.assertTrue(result.converged)
                self.assertEqual(result.iterations, 2)
                self.assertEqual(len(seen), 2)
                for got, want in zip(seen, steps, strict=False):
                    for u, v in zip(got, want, strict=True):
                        self.assertAlmostEqual(u, float(v), delta=1e-13)
                for u, v in zip(result.solution, exact, strict=True):
                    self.assertAlmostEqual(u, float(v), delta=1e-14)

    def test_mi07_zero_rhs_and_exact_start_no_iterations(self) -> None:
        """MI-07: ``b = 0`` and an exact ``x_0`` stop with zero iterations."""
        for solver in (conjugate_gradient, minres):
            for kwargs in ({}, {"preconditioner": jacobi_preconditioner([4.0, 3.0])}):
                with self.subTest(solver=solver.__name__, kwargs=sorted(kwargs)):
                    zero = solver(DenseOperator(self.A), [0.0, 0.0], **kwargs)
                    self.assertEqual(zero.iterations, 0)
                    self.assertEqual(zero.stop_reason, "zero_rhs")
                    self.assertTrue(zero.converged)
                    self.assertEqual(tuple(zero.solution), (0.0, 0.0))
                    exact = solver(
                        DenseOperator(self.A), [6.0, 7.0], initial=[1.0, 2.0], **kwargs
                    )
                    self.assertEqual(exact.iterations, 0)
                    self.assertEqual(exact.stop_reason, "exact")
                    self.assertEqual(tuple(exact.solution), (1.0, 2.0))
                    if kwargs:
                        self.assertEqual(exact.preconditioner_applications, 0)

    def test_mi08_cg_refuses_indefinite_swap_matrix(self) -> None:
        """MI-08: CG on ``[[0,1],[1,0]]`` meets a negative curvature."""
        swap = [[0, 1], [1, 0]]
        _, curvatures = exact_cg_iterates(swap, [2, 3], [1, 1], 5)
        self.assertGreater(curvatures[0], 0)
        self.assertLess(curvatures[1], 0)
        result = conjugate_gradient(DenseOperator(swap), [2.0, 3.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.iterations, 1)
        with self.assertRaises(ValueError):
            conjugate_gradient(DenseOperator(swap), [2.0, 3.0], raise_on_breakdown=True)

    def test_mi08_negative_curvature_on_first_direction(self) -> None:
        """MI-08: ``b = (1, -1)`` has ``p'Ap = -2`` at the first step."""
        swap = [[0, 1], [1, 0]]
        _, curvatures = exact_cg_iterates(swap, [1, -1], [1, 1], 1)
        self.assertEqual(curvatures, [-2])
        result = conjugate_gradient(DenseOperator(swap), [1.0, -1.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertEqual(result.iterations, 0)
        self.assertFalse(result.converged)
        self.assertEqual(tuple(result.solution), (0.0, 0.0))

    def test_mi08_zero_curvature_diag_one_minus_one(self) -> None:
        """MI-08: ``diag(1, -1)``, ``b = (1, 1)`` has ``p'Ap = 0`` exactly."""
        matrix = [[1, 0], [0, -1]]
        _, curvatures = exact_cg_iterates(matrix, [1, 1], [1, 1], 1)
        self.assertEqual(curvatures, [0])
        result = conjugate_gradient(DenseOperator(matrix), [1.0, 1.0])
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        # The same system is solved by MINRES: x = (1, -1).
        solved = minres(DenseOperator(matrix), [1.0, 1.0])
        self.assertTrue(solved.converged)
        for got, want in zip(solved.solution, (1.0, -1.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_mi08_minres_solves_swap_matrix(self) -> None:
        """MI-08: MINRES gives ``x = (3, 2)`` for ``b = (2, 3)``."""
        result = minres(DenseOperator([[0, 1], [1, 0]]), [2.0, 3.0])
        self.assertTrue(result.converged)
        self.assertEqual(result.status, "converged")
        for got, want in zip(result.solution, (3.0, 2.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_cg_refuses_a_preconditioner_with_nonpositive_product(self) -> None:
        """``r'z <= 0`` is refused and never reported as convergence."""
        spd = DenseOperator(self.A)
        wrong = DiagonalOperator([1.0, -1.0])
        result = conjugate_gradient(spd, [0.0, 1.0], preconditioner=wrong)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        with self.assertRaises(ValueError):
            conjugate_gradient(
                spd, [0.0, 1.0], preconditioner=wrong, raise_on_breakdown=True
            )
        zero = conjugate_gradient(spd, [1.0, 1.0], preconditioner=ZeroOperator(2, 2))
        self.assertFalse(zero.converged)
        self.assertEqual(zero.stop_reason, "preconditioner_breakdown")


class CallbackStatusTests(unittest.TestCase):
    """A callback stop is distinguishable from a criterion-based success."""

    def test_callback_stop_is_not_converged_and_is_flagged(self) -> None:
        """A callback stop has ``converged`` False and ``status`` ``cancelled``."""
        operator = DenseOperator(tridiagonal(10, 2.2))
        for solver in (minres, conjugate_gradient):
            with self.subTest(solver=solver.__name__):
                result = solver(operator, [1.0] * 10, callback=lambda k, x, r: k >= 2)
                self.assertEqual(result.stop_reason, "callback")
                self.assertFalse(result.converged)
                self.assertTrue(result.stopped_by_callback)
                self.assertEqual(result.status, "cancelled")

    def test_criterion_stop_is_converged(self) -> None:
        """A tolerance stop has status ``converged``, no callback flag."""
        result = minres(DenseOperator([[4, 1], [1, 3]]), [1.0, 2.0])
        self.assertEqual(result.status, "converged")
        self.assertFalse(result.stopped_by_callback)

    def test_condition_limit_is_not_a_converged_status(self) -> None:
        """A conlim stop (LSQR/LSMR) keeps ``converged`` but has status singular."""
        import dataclasses

        base_run = minres(DenseOperator([[4, 1], [1, 3]]), [1.0, 2.0])
        limited = dataclasses.replace(base_run, stop_reason="condition_limit")
        self.assertEqual(limited.status, "singular")
        self.assertNotEqual(limited.status, "converged")
        for reason in ("zero_rhs", "exact", "residual_tolerance", "normal_tolerance"):
            replaced = dataclasses.replace(base_run, stop_reason=reason)
            self.assertEqual(replaced.status, "converged")

    def test_budget_and_unknown_reasons_never_map_to_success(self) -> None:
        """``max_iterations`` and an unknown reason are not ``converged``."""
        capped = minres(
            DenseOperator(tridiagonal(10, 2.0)), [1.0] * 10, max_iterations=3
        )
        self.assertFalse(capped.converged)
        self.assertEqual(capped.status, "max_iterations")
        import dataclasses

        unknown = dataclasses.replace(capped, stop_reason="something_new")
        self.assertEqual(unknown.status, "unsupported")
        drift = dataclasses.replace(capped, stop_reason="true_residual_check")
        self.assertEqual(drift.status, "breakdown")
        stalled = dataclasses.replace(capped, stop_reason="stagnation")
        self.assertEqual(stalled.status, "stagnation")


class PreconditionedMinresTests(unittest.TestCase):
    """Preconditioned MINRES against independent routes."""

    # A symmetric indefinite 5 x 5 integer matrix and a lower-triangular
    # factor L of the preconditioner M = L L' (so C = L is a valid factor).
    A = [
        [2, 1, 0, 0, 3],
        [1, -3, 1, 0, 0],
        [0, 1, 4, 2, 0],
        [0, 0, 2, -1, 1],
        [3, 0, 0, 1, 5],
    ]
    L = [
        [2, 0, 0, 0, 0],
        [1, 3, 0, 0, 0],
        [0, 1, 2, 0, 0],
        [1, 0, 1, 4, 0],
        [0, 0, 0, 1, 2],
    ]
    B = [3, -1, 2, 5, 1]

    def solve_lower(self, vector):
        """Return ``L^-1 v`` by forward substitution in fractions."""
        out = []
        for i, row in enumerate(self.L):
            value = Fraction(vector[i])
            for j in range(i):
                value -= Fraction(row[j]) * out[j]
            out.append(value / row[i])
        return out

    def solve_upper(self, vector):
        """Return ``L^-T v`` by back substitution in fractions."""
        n = len(vector)
        out = [Fraction(0)] * n
        for i in reversed(range(n)):
            value = Fraction(vector[i])
            for j in range(i + 1, n):
                value -= Fraction(self.L[j][i]) * out[j]
            out[i] = value / self.L[i][i]
        return out

    def preconditioner(self):
        """Return ``P = M^-1 = L^-T L^-1`` as an operator (float actions)."""

        def apply(vector):
            return [float(v) for v in self.solve_upper(self.solve_lower(vector))]

        return CallbackOperator((5, 5), apply, apply, name="exact M inverse")

    def transformed_system(self):
        """Return ``(A~, b~)`` with ``A~ = L^-1 A L^-T`` as float rows."""
        n = 5
        # Columns of L^-T are L^-T e_j; A~ = L^-1 (A (L^-T)).
        inv_t_columns = [
            self.solve_upper([1 if i == j else 0 for i in range(n)]) for j in range(n)
        ]
        a_times = [frac_matvec(self.A, column) for column in inv_t_columns]
        tilde_columns = [self.solve_lower(column) for column in a_times]
        tilde = [[float(tilde_columns[j][i]) for j in range(n)] for i in range(n)]
        rhs = [float(v) for v in self.solve_lower(self.B)]
        return tilde, rhs

    def test_equals_plain_minres_on_the_transformed_system(self) -> None:
        """Each iterate equals ``L^-T`` times the plain iterate of ``A~``."""
        tilde, rhs = self.transformed_system()
        # The transformed matrix is symmetric (exactly, in fractions).
        for i in range(5):
            for j in range(5):
                self.assertAlmostEqual(tilde[i][j], tilde[j][i], delta=1e-15)
        plain = []
        minres(
            DenseOperator(tilde),
            rhs,
            symmetry_tolerance=None,
            tolerance=1e-14,
            callback=lambda k, x, r: plain.append(tuple(x)) or False,
        )
        pre = []
        result = minres(
            DenseOperator([[float(v) for v in row] for row in self.A]),
            [float(v) for v in self.B],
            preconditioner=self.preconditioner(),
            symmetry_tolerance=None,
            tolerance=1e-14,
            callback=lambda k, x, r: pre.append(tuple(x)) or False,
        )
        self.assertIsInstance(result, PreconditionedKrylovResult)
        self.assertGreaterEqual(min(len(plain), len(pre)), 3)
        for k in range(min(len(plain), len(pre), 4)):
            mapped = self.solve_upper(plain[k])
            for got, want in zip(pre[k], mapped, strict=True):
                self.assertAlmostEqual(got, float(want), delta=1e-8 * (1 + abs(want)))

    def test_solves_the_system_and_true_residual_is_confirmed(self) -> None:
        """The solution matches exact elimination; success is a true stop."""
        exact = exact_solve(self.A, self.B)
        result = minres(
            DenseOperator([[float(v) for v in row] for row in self.A]),
            [float(v) for v in self.B],
            preconditioner=self.preconditioner(),
            tolerance=1e-12,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.method, "minres")
        self.assertLessEqual(
            result.true_residual_norm,
            1e-12 * math.hypot(*[float(v) for v in self.B]),
        )
        for got, want in zip(result.solution, exact, strict=True):
            self.assertAlmostEqual(got, float(want), delta=1e-9)
        self.assertGreater(result.preconditioner_applications, 0)

    def test_recursive_residual_is_the_exact_p_norm(self) -> None:
        """``|phibar_k| = sqrt(r_k' P r_k)`` of the iterate, computed exactly."""
        values = []
        iterates = []

        def record(k, x, rnorm):
            iterates.append(tuple(x))
            values.append(rnorm)
            return False

        minres(
            DenseOperator([[float(v) for v in row] for row in self.A]),
            [float(v) for v in self.B],
            preconditioner=self.preconditioner(),
            symmetry_tolerance=None,
            tolerance=1e-13,
            callback=record,
        )
        self.assertGreaterEqual(len(values), 3)
        for x, reported in zip(iterates[:4], values[:4], strict=False):
            r = [
                Fraction(b) - a
                for b, a in zip(self.B, frac_matvec(self.A, x), strict=True)
            ]
            pr = self.solve_upper(self.solve_lower(r))
            exact = math.sqrt(float(frac_dot(r, pr)))
            self.assertAlmostEqual(reported, exact, delta=1e-9 * (1 + exact))

    def test_minimizes_the_p_norm_over_the_krylov_space(self) -> None:
        """No perturbation inside ``x_0 + K_k`` lowers the P-norm residual.

        The increments ``x_j - x_(j-1)``, ``j <= k``, span the Krylov space of
        the k-th iterate; the exact P-norm of the residual is evaluated in
        fractions for perturbations along each increment and along pairs.
        """
        iterates = []
        minres(
            DenseOperator([[float(v) for v in row] for row in self.A]),
            [float(v) for v in self.B],
            preconditioner=self.preconditioner(),
            symmetry_tolerance=None,
            tolerance=1e-13,
            callback=lambda k, x, r: iterates.append(tuple(x)) or False,
        )

        def pnorm2(x):
            r = [
                Fraction(b) - a
                for b, a in zip(self.B, frac_matvec(self.A, x), strict=True)
            ]
            return frac_dot(r, self.solve_upper(self.solve_lower(r)))

        zero = [Fraction(0)] * 5
        increments = [
            [
                Fraction(a) - Fraction(b)
                for a, b in zip(
                    iterates[j], iterates[j - 1] if j else zero, strict=True
                )
            ]
            for j in range(len(iterates))
        ]
        delta = Fraction(1, 20)
        for k in range(1, 4):
            point = [Fraction(v) for v in iterates[k]]
            floor = pnorm2(point)
            for j in range(k + 1):
                for sign in (-1, 1):
                    moved = [
                        a + sign * delta * d
                        for a, d in zip(point, increments[j], strict=True)
                    ]
                    self.assertGreaterEqual(
                        pnorm2(moved), floor * (1 - Fraction(1, 10**9))
                    )
            for i in range(k + 1):
                for j in range(i + 1, k + 1):
                    moved = [
                        a + delta * (d - e)
                        for a, d, e in zip(
                            point, increments[i], increments[j], strict=True
                        )
                    ]
                    self.assertGreaterEqual(
                        pnorm2(moved), floor * (1 - Fraction(1, 10**9))
                    )

    def test_callback_receives_the_p_norm(self) -> None:
        """With ``P = 1e6 I`` the callback value is 1e3 times the Euclidean norm."""
        seen = []
        result = minres(
            DiagonalOperator([1.0, 2.0, 3.0]),
            [1.0, 1.0, 1.0],
            preconditioner=DiagonalOperator([1e6, 1e6, 1e6]),
            callback=lambda k, x, r: seen.append((tuple(x), r)) or False,
        )
        self.assertTrue(result.converged)
        x, reported = seen[0]
        euclidean = math.hypot(
            *[1.0 - d * xi for d, xi in zip((1.0, 2.0, 3.0), x, strict=True)]
        )
        self.assertAlmostEqual(reported / euclidean, 1e3, delta=1e-6)
        self.assertAlmostEqual(
            result.residual_history[0], 1e3 * math.sqrt(3.0), delta=1e-9
        )

    def test_nonzero_start_with_nonpositive_b_p_b_is_a_breakdown(self) -> None:
        """Reviewed case: ``x_0 != 0`` and ``b'Pb < 0`` is reported, not ignored."""
        a = DenseOperator([[2.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
        p = DiagonalOperator([1.0, 1.0, -1.0])
        rhs = [0.1, 0.3, 1.0]
        self.assertLess(0.1**2 + 0.3**2 - 1.0, 0.0)
        result = minres(a, rhs, initial=[0.0, 0.0, 1.0], preconditioner=p)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 0)
        with self.assertRaises(ValueError):
            minres(
                a,
                rhs,
                initial=[0.0, 0.0, 1.0],
                preconditioner=p,
                raise_on_breakdown=True,
            )
        # b = 0 with x_0 != 0 is not a breakdown of b'Pb.
        zero_rhs = minres(
            a,
            [0.0, 0.0, 0.0],
            initial=[1.0, 0.0, 0.0],
            preconditioner=DiagonalOperator([1.0, 1.0, 1.0]),
        )
        self.assertNotEqual(zero_rhs.stop_reason, "preconditioner_breakdown")

    def test_singular_inconsistent_preconditioned_run_is_a_breakdown(self) -> None:
        """A singular inconsistent system is never a success, status breakdown."""
        result = minres(
            DenseOperator([[0.0, 0.0], [0.0, 1.0]]),
            [1.0, -1.0],
            preconditioner=DiagonalOperator([1.0, 2.0]),
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "breakdown")
        self.assertEqual(result.status, "breakdown")
        self.assertGreater(result.true_residual_norm, 0.5)

    def test_diagonal_system_with_jacobi_takes_one_step(self) -> None:
        """``A = M`` diagonal SPD: ``P A = I`` and one iteration solves it."""
        diag = [4.0, 9.0, 16.0, 25.0]
        result = minres(
            DiagonalOperator(diag), [1.0, 2.0, 3.0, 4.0], preconditioner=None
        )
        self.assertGreater(result.iterations, 1)
        pre = minres(
            DiagonalOperator(diag),
            [1.0, 2.0, 3.0, 4.0],
            preconditioner=jacobi_preconditioner(diag),
        )
        self.assertEqual(pre.iterations, 1)
        self.assertTrue(pre.converged)
        for got, d, b in zip(pre.solution, diag, [1.0, 2.0, 3.0, 4.0], strict=True):
            self.assertAlmostEqual(got, b / d, delta=1e-14)

    def test_indefinite_shifted_tridiagonal_with_spd_scaling(self) -> None:
        """MI-11: an indefinite scaled tridiagonal with an |diag| Jacobi P."""
        n = 12
        scale = [1.0 + (i % 5) * 0.75 for i in range(n)]
        tri = tridiagonal(n, 1.3)
        matrix = [[scale[i] * tri[i][j] * scale[j] for j in range(n)] for i in range(n)]
        x_true = [float((i % 4) - 1.5) for i in range(n)]
        rhs = [float(v) for v in frac_matvec(matrix, x_true)]
        pivots = [abs(matrix[i][i]) for i in range(n)]
        # The matrix is indefinite: eigenvalues of tri change sign.
        eigen_sign_change = [
            1.3 - 2.0 * math.cos(j * math.pi / (n + 1)) for j in range(1, n + 1)
        ]
        self.assertTrue(min(eigen_sign_change) < 0 < max(eigen_sign_change))
        result = minres(
            DenseOperator(matrix),
            rhs,
            preconditioner=jacobi_preconditioner(pivots),
            tolerance=1e-12,
        )
        self.assertTrue(result.converged, msg=repr(result.stop_reason))
        self.assertLessEqual(result.true_residual_norm, 1e-12 * math.hypot(*rhs))
        for got, want in zip(result.solution, x_true, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-7)

    def test_ill_conditioned_diagonal_and_extreme_scaling(self) -> None:
        """MI-11: spectrum 1e-12..1 with Jacobi, and A, b scaled by 1e+-100."""
        spectrum = [1e-12, 1e-8, 1e-4, 1.0]
        for factor in (1.0, 1e100, 1e-100):
            with self.subTest(factor=factor):
                scaled = [factor * d for d in spectrum]
                result = minres(
                    DiagonalOperator(scaled),
                    [factor] * 4,
                    preconditioner=jacobi_preconditioner(scaled),
                )
                self.assertTrue(result.converged)
                for got, d in zip(result.solution, spectrum, strict=True):
                    self.assertAlmostEqual(got * d, 1.0, delta=1e-9)
                self.assertTrue(all(math.isfinite(v) for v in result.solution))
                self.assertLessEqual(
                    result.true_residual_norm, 1e-10 * math.sqrt(4.0) * factor
                )

    def test_converged_implies_true_euclidean_residual(self) -> None:
        """Where P-norm and 2-norm disagree, success still needs the 2-norm."""
        operator = DiagonalOperator([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        checked = 0
        for tiny in (1e-3, 1e-5, 1e-7):
            for size in (1e2, 1e4, 1e6):
                for tol in (1e-6, 1e-9, 1e-12):
                    rhs = [1.0] + [size] * 5
                    result = minres(
                        operator,
                        rhs,
                        preconditioner=DiagonalOperator([1.0] + [tiny] * 5),
                        tolerance=tol,
                        max_iterations=40,
                    )
                    bound = tol * math.hypot(*rhs)
                    if result.converged:
                        checked += 1
                        self.assertLessEqual(result.true_residual_norm, bound)
                    else:
                        self.assertIn(
                            result.stop_reason,
                            ("max_iterations", "true_residual_check"),
                        )
        self.assertGreater(checked, 10)

    def test_counts_of_preconditioner_applications(self) -> None:
        """One application before the loop and one per step (none for ``b'Pb``)."""
        wrapped = CountingOperator(jacobi_preconditioner([4.0, 3.0]))
        result = minres(
            DenseOperator([[4, 1], [1, 3]]),
            [1.0, 2.0],
            preconditioner=wrapped,
            symmetry_tolerance=None,
        )
        self.assertEqual(result.preconditioner_applications, 3)
        self.assertEqual(wrapped.counts.forward, 3)

    def test_preconditioner_contract_refusals(self) -> None:
        """Wrong shape, nonsymmetric, indefinite and zero preconditioners."""
        spd = DenseOperator([[4, 1], [1, 3]])
        with self.assertRaises(ValueError):
            minres(spd, [1.0, 2.0], preconditioner=DiagonalOperator([1.0, 1.0, 1.0]))
        nonsymmetric = DenseOperator([[1.0, 0.7], [0.0, 1.0]])
        with self.assertRaisesRegex(ValueError, "preconditioner is not symmetric"):
            minres(spd, [1.0, 2.0], preconditioner=nonsymmetric)
        indefinite = DiagonalOperator([1.0, -1.0])
        result = minres(spd, [0.0, 1.0], preconditioner=indefinite)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "breakdown")
        self.assertEqual(result.iterations, 0)
        with self.assertRaises(ValueError):
            minres(
                spd,
                [0.0, 1.0],
                preconditioner=indefinite,
                raise_on_breakdown=True,
            )
        zero = minres(spd, [1.0, 2.0], preconditioner=ZeroOperator(2, 2))
        self.assertEqual(zero.stop_reason, "preconditioner_breakdown")
        self.assertFalse(zero.converged)

    def test_indefinite_preconditioner_met_inside_the_loop(self) -> None:
        """A preconditioner positive on ``r_0`` but not on a later ``y``."""
        a = DiagonalOperator([1.0, 2.0, 3.0])
        p = DiagonalOperator([1.0, 1.0, -1.0])
        result = minres(a, [1.0, 1.0, 0.0], preconditioner=p)
        # r_0'P r_0 = 2 > 0, the Lanczos vector later has a component along
        # e_3 only through rounding, so the run may converge on span{e1,e2}:
        # in either case a converged claim must satisfy the true residual.
        if result.converged:
            self.assertLessEqual(result.true_residual_norm, 1e-10 * math.sqrt(2.0))
        else:
            self.assertEqual(result.stop_reason, "preconditioner_breakdown")
        result = minres(a, [1.0, 1.0, 1.0], preconditioner=p)
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "preconditioner_breakdown")

    def test_nonzero_start_uses_the_p_norm_of_b(self) -> None:
        """With ``x_0 != 0`` the gate is ``tol sqrt(b'P b)``; the result is right."""
        diag = [2.0, 3.0, 5.0]
        result = minres(
            DiagonalOperator(diag),
            [1.0, 1.0, 1.0],
            initial=[10.0, -10.0, 4.0],
            preconditioner=jacobi_preconditioner(diag),
            tolerance=1e-12,
        )
        self.assertTrue(result.converged)
        for got, d in zip(result.solution, diag, strict=True):
            self.assertAlmostEqual(got, 1.0 / d, delta=1e-12)

    def test_large_operator_without_dense_storage(self) -> None:
        """A system of size 10^4 runs matrix-free with few products, no dense form."""
        n = 10_000
        diag = [3.0 + float(i % 7) for i in range(n)]

        def apply(vector):
            out = [d * v for d, v in zip(diag, vector, strict=True)]
            for i in range(n - 1):
                out[i] -= vector[i + 1]
                out[i + 1] -= vector[i]
            return out

        operator = CountingOperator(CallbackOperator((n, n), apply, apply))
        rhs = [1.0 + (i % 3) for i in range(n)]
        result = minres(
            operator,
            rhs,
            preconditioner=jacobi_preconditioner(diag),
            tolerance=1e-10,
        )
        self.assertTrue(result.converged)
        self.assertLess(result.counts.forward, 100)
        self.assertEqual(operator.counts.transpose, 0)
        residual = [
            b - a for b, a in zip(rhs, apply(list(result.solution)), strict=True)
        ]
        self.assertLessEqual(math.hypot(*residual), 1e-10 * math.hypot(*rhs))


class BackwardErrorTests(unittest.TestCase):
    """Normwise backward error with a labelled norm estimate."""

    def test_closed_form_with_given_norm(self) -> None:
        """``eta = ||r|| / (||A|| ||x|| + ||b||)`` by exact arithmetic."""
        matrix = [[2, 0, 0], [0, 1, 0], [0, 0, 3]]
        rhs = [1, 1, 1]
        x = [Fraction(1, 2), Fraction(9, 10), Fraction(1, 4)]
        r = [Fraction(b) - a for b, a in zip(rhs, frac_matvec(matrix, x), strict=True)]
        denominator = 3 * math.sqrt(float(frac_dot(x, x))) + math.sqrt(3.0)
        expected = math.sqrt(float(frac_dot(r, r))) / denominator
        result = normwise_backward_error(
            DenseOperator(matrix), rhs, [float(v) for v in x], operator_norm=3.0
        )
        self.assertEqual(result.operator_norm_source, "given")
        self.assertAlmostEqual(result.eta, expected, delta=1e-15)
        self.assertEqual(result.counts.forward, 1)

    def test_estimated_norm_is_labelled_and_leans_high(self) -> None:
        """The power-iteration norm is a lower bound, so ``eta`` is >= exact."""
        matrix = [[2, 0, 0], [0, 1, 0], [0, 0, 3]]
        x = [0.5, 0.9, 0.25]
        exact = normwise_backward_error(
            DenseOperator(matrix), [1, 1, 1], x, operator_norm=3.0
        )
        estimate = normwise_backward_error(DenseOperator(matrix), [1, 1, 1], x)
        self.assertEqual(estimate.operator_norm_source, "estimate")
        self.assertLessEqual(estimate.operator_norm, 3.0 * (1 + 1e-12))
        self.assertGreaterEqual(estimate.eta, exact.eta * (1 - 1e-12))
        self.assertAlmostEqual(estimate.eta, exact.eta, delta=1e-6 * exact.eta)

    def test_exact_solution_and_degenerate_denominator(self) -> None:
        """A solved system has ``eta = 0``; ``b = 0, x = 0`` is zero, not nan."""
        solved = normwise_backward_error(
            DenseOperator([[4, 1], [1, 3]]), [6.0, 7.0], [1.0, 2.0], operator_norm=5.0
        )
        self.assertEqual(solved.eta, 0.0)
        empty = normwise_backward_error(
            DenseOperator([[4, 1], [1, 3]]), [0.0, 0.0], [0.0, 0.0], operator_norm=5.0
        )
        self.assertEqual(empty.eta, 0.0)
        self.assertFalse(math.isnan(empty.eta))

    def test_of_a_minres_solution_is_near_rounding(self) -> None:
        """A converged run has a backward error far below the tolerance."""
        matrix = tridiagonal(8, 1.3)
        rhs = [float(i + 1) for i in range(8)]
        run = minres(DenseOperator(matrix), rhs, tolerance=1e-12)
        self.assertTrue(run.converged)
        eta = normwise_backward_error(DenseOperator(matrix), rhs, run.solution)
        self.assertLess(eta.eta, 1e-12)

    def test_zero_denominator_with_nonzero_residual_is_not_zero(self) -> None:
        """A given norm of 0 with a wrong ``x`` gives ``inf``, never ``0``."""
        result = normwise_backward_error(
            DenseOperator([[1.0, 0.0], [0.0, 1.0]]),
            [0.0, 0.0],
            [1.0, 1.0],
            operator_norm=0.0,
        )
        self.assertEqual(result.eta, math.inf)
        self.assertAlmostEqual(result.residual_norm, math.sqrt(2.0), delta=1e-15)

    def test_invalid_inputs(self) -> None:
        """Wrong length and an invalid norm are refused."""
        operator = DenseOperator([[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            normwise_backward_error(operator, [1.0, 1.0], [1.0])
        with self.assertRaises(ValueError):
            normwise_backward_error(
                operator, [1.0, 1.0], [1.0, 1.0], operator_norm=-1.0
            )


if __name__ == "__main__":
    unittest.main()
