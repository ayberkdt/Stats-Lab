"""Krylov solve results and the dtype rule of the operators (ADR-0454).

Requirement rows MR-01-08 (scaled residuals and product counts in the solve
result), MR-01-11 (the binary64 input rule of ``operators._vector`` and the
operator constructors) and MR-03-14 (the default ``normal_tolerance`` stops and
the ``condition_limit`` stop). Every expected value comes from exact
``Fraction`` arithmetic, a closed form derived in the docstring of the test, or
an independent count made here, never from the module under test.

References:
    [REF-PAIGE-SAUNDERS-1982, Section 6], [REF-HESTENES-STIEFEL-1952].

"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import random
import struct
import unittest
from fractions import Fraction

from uncertis.numerics.linalg import (
    CallbackOperator,
    Convolution1DOperator,
    DenseOperator,
    DiagonalOperator,
    IdentityOperator,
    cgls,
    conjugate_gradient,
    gmres,
    lsmr,
    lsqr,
    minres_qlp,
)

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None

INT_MATRIX = [[1, 2], [3, 1], [2, 5]]
INT_DATA = [1, 2, 4]
SOLVERS = (cgls, lsqr, lsmr)


def _exact_residual(
    matrix: list[list[int]], x: tuple[float, ...], b: list[int]
) -> list[Fraction]:
    """Return ``b - A x`` in exact arithmetic for the float vector ``x``.

    References:
        Exact rational arithmetic; no registry key.

    """
    xs = [Fraction(v) for v in x]
    return [
        Fraction(bi) - sum(Fraction(a) * xj for a, xj in zip(row, xs, strict=True))
        for bi, row in zip(b, matrix, strict=True)
    ]


def _exact_normal(matrix: list[list[int]], residual: list[Fraction]) -> list[Fraction]:
    """Return ``A' r`` in exact arithmetic.

    References:
        Exact rational arithmetic; no registry key.

    """
    return [
        sum(Fraction(matrix[i][j]) * residual[i] for i in range(len(matrix)))
        for j in range(len(matrix[0]))
    ]


def _norm(values: list[Fraction] | list[int]) -> float:
    """Return the Euclidean norm of exact values, rounded once to float.

    References:
        Exact rational arithmetic; no registry key.

    """
    return math.sqrt(float(sum(Fraction(v) * Fraction(v) for v in values)))


def _fsum_matvec(
    matrix: list[list[float]], x: tuple[float, ...] | list[float]
) -> list[float]:
    """Return ``A x`` with ``fsum`` rows.

    References:
        Exact rational arithmetic; no registry key.

    """
    return [math.fsum(a * b for a, b in zip(row, x, strict=True)) for row in matrix]


def _float32(value: float) -> float:
    """Round ``value`` to IEEE single precision.

    References:
        IEEE 754 binary32; no registry key.

    """
    return struct.unpack("f", struct.pack("f", value))[0]


def _single_precision(matrix: list[list[float]]) -> CallbackOperator:
    """Return the operator of ``matrix`` whose products are rounded to float32.

    References:
        IEEE 754 binary32; no registry key.

    """
    transposed = [list(column) for column in zip(*matrix, strict=True)]

    def forward(x: tuple[float, ...]) -> list[float]:
        """Apply the matrix, rounding to float32.

        References:
            No mathematical equation is evaluated.

        """
        return [_float32(v) for v in _fsum_matvec(matrix, x)]

    def backward(y: tuple[float, ...]) -> list[float]:
        """Apply the transpose, rounding to float32.

        References:
            No mathematical equation is evaluated.

        """
        return [_float32(v) for v in _fsum_matvec(transposed, y)]

    return CallbackOperator((len(matrix), len(matrix[0])), forward, backward)


def _call_counted(
    matrix: list[list[float]],
) -> tuple[CallbackOperator, list[int]]:
    """Return an operator of ``matrix`` and a list of its call counts.

    The counts ``[forward, transpose]`` are kept here, independently of the
    ``CountingOperator`` the solvers use.

    References:
        No mathematical equation is evaluated.

    """
    calls = [0, 0]
    transposed = [list(column) for column in zip(*matrix, strict=True)]

    def forward(x: tuple[float, ...]) -> list[float]:
        """Count and apply ``A``.

        References:
            No mathematical equation is evaluated.

        """
        calls[0] += 1
        return _fsum_matvec(matrix, x)

    def backward(y: tuple[float, ...]) -> list[float]:
        """Count and apply ``A'``.

        References:
            No mathematical equation is evaluated.

        """
        calls[1] += 1
        return _fsum_matvec(transposed, y)

    return CallbackOperator((len(matrix), len(matrix[0])), forward, backward), calls


class ScaledResultTests(unittest.TestCase):
    """MR-01-08: scaled residuals and product counts."""

    def test_cg_one_step_closed_form(self) -> None:
        """``M = [[4, 1], [1, 3]]``, ``b = (1, 2)``, one CG step.

        ``p = r = b``, ``r'r = 5``, ``M b = (6, 7)``, ``b'M b = 20``, so
        ``alpha = 1/4``, ``x = (1/4, 1/2)`` and ``r = b - M x = (-1/2, 1/4)``
        with ``||r||^2 = 5/16``. With ``||b||^2 = 5`` the relative residual is
        ``sqrt((5/16) / 5) = 1/4``. The run applies ``M`` three times: the
        initial residual, the step and the final check; no transpose.

        """
        result = conjugate_gradient([[4, 1], [1, 3]], [1, 2], max_iterations=1)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertAlmostEqual(result.true_residual_norm, math.sqrt(5.0 / 16.0), 14)
        self.assertAlmostEqual(result.relative_residual_norm, 0.25, 14)
        self.assertEqual((result.counts.forward, result.counts.transpose), (3, 0))
        self.assertEqual(result.operator_products, 3)

    def test_every_solver_against_exact_fractions(self) -> None:
        """The scaled residuals equal the exact ones of the returned iterate.

        A one-step run of each least-squares solver on the integer system
        ``A = [[1, 2], [3, 1], [2, 5]]``, ``b = (1, 2, 4)``: the residual
        ``b - A x`` and the normal residual ``A'(b - A x)`` of the returned
        float vector are evaluated in ``Fraction`` and scaled by
        ``||b|| = sqrt(21)`` and ``||A'b||`` (exact integers).

        """
        s0 = _norm(_exact_normal(INT_MATRIX, [Fraction(v) for v in INT_DATA]))
        bnorm = _norm(INT_DATA)
        for solver in SOLVERS:
            with self.subTest(solver.__name__):
                result = solver(INT_MATRIX, INT_DATA, max_iterations=1)
                residual = _exact_residual(INT_MATRIX, result.solution, INT_DATA)
                exact = _norm(residual)
                self.assertAlmostEqual(result.true_residual_norm, exact, delta=1e-13)
                self.assertAlmostEqual(
                    result.relative_residual_norm, exact / bnorm, delta=1e-13
                )
                normal = _norm(_exact_normal(INT_MATRIX, residual))
                self.assertAlmostEqual(result.normal_residual_history[0], s0, 12)
                self.assertAlmostEqual(
                    result.relative_normal_residual_norm, normal / s0, delta=1e-12
                )

    def test_scale_is_the_initial_residual_for_a_nonzero_start(self) -> None:
        """With ``x_0 != 0`` the scale is ``||b - A x_0||``, not ``||b||``.

        ``M = [[4, 1], [1, 3]]``, ``b = (1, 2)``, ``x_0 = (1, 1)``: the
        initial residual is ``b - M x_0 = (-4, -2)`` of norm ``sqrt(20)``; one
        step has ``p = (-4, -2)``, ``M p = (-18, -10)``, ``p'M p = 92``,
        ``alpha = 20 / 92 = 5/23`` and ``x = (1 - 20/23, 1 - 10/23)``; the
        residual of that float vector is evaluated here in ``Fraction``.

        """
        matrix = [[4, 1], [1, 3]]
        result = conjugate_gradient(
            matrix, [1, 2], initial=[1.0, 1.0], max_iterations=1
        )
        residual = _exact_residual(matrix, result.solution, [1, 2])
        self.assertAlmostEqual(result.residual_history[0], math.sqrt(20.0), 13)
        self.assertAlmostEqual(
            result.relative_residual_norm, _norm(residual) / math.sqrt(20.0), 13
        )
        self.assertAlmostEqual(result.solution[0], 1 - 20 / 23, 14)
        self.assertAlmostEqual(result.solution[1], 1 - 10 / 23, 14)
        self.assertNotAlmostEqual(
            result.relative_residual_norm, result.true_residual_norm / math.sqrt(5.0)
        )

    def test_zero_initial_residual_has_no_scale(self) -> None:
        """A zero right-hand side gives ``nan``, never a division error."""
        for solver in (conjugate_gradient, *SOLVERS):
            with self.subTest(solver.__name__):
                result = solver([[2.0, 0.0], [0.0, 2.0]], [0.0, 0.0])
                self.assertEqual(result.stop_reason, "zero_rhs")
                self.assertTrue(math.isnan(result.relative_residual_norm))
                self.assertTrue(math.isnan(result.relative_normal_residual_norm))
                self.assertEqual(
                    result.operator_products,
                    result.counts.forward + result.counts.transpose,
                )

    def test_products_equal_an_independent_count(self) -> None:
        """``operator_products`` equals the calls seen by a counting callback.

        Includes the final residual check and the recomputation of
        ``verify_normal_residual``.

        """
        for solver in SOLVERS:
            for verify in (False, True):
                operator, calls = _call_counted([[1.0, 2.0], [3.0, 1.0], [2.0, 5.0]])
                with self.subTest((solver.__name__, verify)):
                    result = solver(
                        operator, [1.0, 2.0, 4.0], verify_normal_residual=verify
                    )
                    self.assertEqual(
                        (result.counts.forward, result.counts.transpose), tuple(calls)
                    )
                    self.assertEqual(result.operator_products, sum(calls))

    def test_the_stored_fields_are_unchanged(self) -> None:
        """The scaled values are derived: the result has its sixteen fields.

        A new dataclass field changes the frozen digests of the hot-path
        reference tests, so the values are properties (ADR-0454).

        """
        result = lsqr(INT_MATRIX, INT_DATA)
        names = [field.name for field in dataclasses.fields(result)]
        self.assertEqual(len(names), 16)
        self.assertNotIn("relative_residual_norm", names)


class InheritedResultTests(unittest.TestCase):
    """The derived scales on the results that inherit ``KrylovResult``."""

    def test_gmres_has_no_normal_residual_history(self) -> None:
        """``gmres`` records no normal residual: the scale is ``nan``, not an error.

        ``relative_residual_norm`` still equals the exact residual of the
        returned iterate over ``||b|| = sqrt(5)`` (``Fraction`` evaluation).
        """
        matrix = [[4, 1], [1, 3]]
        data = [1, 2]
        result = gmres(matrix, data)
        self.assertEqual(result.normal_residual_history, ())
        self.assertTrue(math.isnan(result.relative_normal_residual_norm))
        exact = _norm(_exact_residual(matrix, result.solution, data))
        self.assertAlmostEqual(
            result.relative_residual_norm, exact / _norm(data), delta=1e-13
        )

    def test_minres_qlp_scales_against_exact_fractions(self) -> None:
        """``minres_qlp`` after one step: the residual scale against exact fractions."""
        matrix = [[4, 1], [1, 3]]
        data = [1, 2]
        result = minres_qlp(matrix, data, max_iterations=1)
        residual = _exact_residual(matrix, result.solution, data)
        self.assertGreater(_norm(residual), 1e-3)
        self.assertAlmostEqual(
            result.relative_residual_norm,
            _norm(residual) / _norm(data),
            delta=1e-13,
        )
        # ``minres_qlp`` knows ``||A r_j||`` one iteration late and never
        # records the entry for the start, so the scale has no initial value.
        self.assertTrue(math.isnan(result.normal_residual_history[0]))
        self.assertTrue(math.isnan(result.relative_normal_residual_norm))

    def test_empty_histories_give_nan(self) -> None:
        """Both scales are ``nan`` when the history they divide by is empty."""
        result = dataclasses.replace(
            conjugate_gradient([[4, 1], [1, 3]], [1, 2]),
            residual_history=(),
            normal_residual_history=(),
        )
        self.assertTrue(math.isnan(result.relative_residual_norm))
        self.assertTrue(math.isnan(result.relative_normal_residual_norm))


class SucceededTests(unittest.TestCase):
    """MR-03-14: the ``condition_limit`` stop and the one honest success flag."""

    def test_condition_limit_is_converged_true_but_not_a_success(self) -> None:
        """The pinned ``converged=True`` of ``condition_limit`` is not success.

        ADR-0385 keeps ``converged`` ``True`` for the stop; the frozen golden
        digest of ``lsqr(dense, rhs, condition_limit=2.0)`` contains the field,
        so it cannot change. ``succeeded`` is the flag that never maps a
        non-converged status to success.

        """
        n = 9
        hilbert = [[1.0 / (i + j + 1) for j in range(n)] for i in range(n)]
        for solver in (lsqr, lsmr):
            with self.subTest(solver.__name__):
                result = solver(hilbert, [1.0] * n, condition_limit=10.0)
                self.assertEqual(result.stop_reason, "condition_limit")
                self.assertEqual(result.status, "singular")
                self.assertTrue(result.converged)
                self.assertFalse(result.succeeded)

    def test_succeeded_is_true_exactly_for_status_converged(self) -> None:
        """Every stop reason, real runs and an unknown reason."""
        spd = [[4.0, 1.0], [1.0, 3.0]]
        runs = {
            "converged": conjugate_gradient(spd, [1.0, 2.0]),
            "zero_rhs": conjugate_gradient(spd, [0.0, 0.0]),
            "max_iterations": conjugate_gradient(spd, [1.0, 2.0], max_iterations=1),
            "callback": conjugate_gradient(
                spd, [1.0, 2.0], callback=lambda k, x, r: True
            ),
            "breakdown": conjugate_gradient([[1.0, 0.0], [0.0, -1.0]], [1.0, 1.0]),
        }
        for label, result in runs.items():
            with self.subTest(label):
                self.assertEqual(result.succeeded, result.status == "converged")
        self.assertTrue(runs["converged"].succeeded)
        self.assertTrue(runs["zero_rhs"].succeeded)
        for label in ("max_iterations", "callback", "breakdown"):
            self.assertFalse(runs[label].succeeded)
        unknown = dataclasses.replace(runs["converged"], stop_reason="unheard_of")
        self.assertEqual(unknown.status, "unsupported")
        self.assertFalse(unknown.succeeded)


class NormalStopTests(unittest.TestCase):
    """MR-03-14: the default ``normal_tolerance`` stops."""

    def test_float32_operator_default_stop_is_not_a_true_stop(self) -> None:
        """A single-precision operator: the recursion outruns the true residual.

        ``A`` is the path Laplacian of order 12 with every product rounded to
        float32 (relative error up to ``2^-24``, about ``6e-8``). The CGLS
        recursion updates ``r`` by ``r -= alpha q`` and keeps shrinking the
        recursive normal residual, but ``b - A x`` recomputed with the same
        operator cannot fall below the rounding of one product, of the order
        ``6e-8 ||A|| ||x||``, far above the threshold ``1e-9 ||s_0||`` asked
        for. So the default run reports ``normal_tolerance`` while the
        recomputed normal residual is above ten times the threshold; the
        opt-in check refuses that stop and reports the recomputed value.

        """
        n = 12
        matrix = [[0.0] * n for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 2.0
            if i > 0:
                matrix[i][i - 1] = -1.0
            if i < n - 1:
                matrix[i][i + 1] = -1.0
        operator = _single_precision(matrix)
        b = [1.0 + 0.1 * i for i in range(n)]
        options = {
            "residual_tolerance": 0.0,
            "normal_tolerance": 1e-9,
            "max_iterations": 300,
        }
        plain = cgls(operator, b, **options)
        checked = cgls(operator, b, verify_normal_residual=True, **options)
        self.assertEqual(plain.stop_reason, "normal_tolerance")
        self.assertTrue(plain.converged)
        image = operator.matvec(plain.solution)
        true_normal = math.hypot(
            *operator.rmatvec([bi - ai for bi, ai in zip(b, image, strict=True)])
        )
        threshold = 1e-9 * plain.normal_residual_history[0]
        self.assertGreater(true_normal, 10.0 * threshold)
        self.assertLess(plain.normal_residual_norm, threshold)
        self.assertEqual(checked.stop_reason, "true_residual_check")
        self.assertFalse(checked.converged)
        self.assertEqual(checked.status, "breakdown")
        self.assertAlmostEqual(checked.normal_residual_norm, true_normal, delta=1e-12)

    def test_damped_start_true_normal_residual_closed_form(self) -> None:
        """LSQR and LSMR damp ``x - x_0``: the true ``s`` is ``-damp^2 x_0``.

        The recursion minimizes ``||b - A x||^2 + damp^2 ||x - x_0||^2``, so
        at its stop ``A'(b - A x) = damp^2 (x - x_0)`` and the normal residual
        of the problem with damping on ``x`` is
        ``s = A'(b - A x) - damp^2 x = -damp^2 x_0``, whatever ``A`` and
        ``b`` are. Here ``damp = 1`` and ``x_0 = (5, 5)``, so
        ``||s|| = 5 sqrt(2)``. The default run calls the stop converged; the
        opt-in check refuses it and reports that value.

        """
        a = [[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]]
        b = [1.0, 2.0, 4.0]
        for solver in (lsqr, lsmr):
            with self.subTest(solver.__name__):
                plain = solver(a, b, damping=1.0, initial=[5.0, 5.0])
                self.assertEqual(plain.stop_reason, "normal_tolerance")
                self.assertTrue(plain.converged)
                checked = solver(
                    a, b, damping=1.0, initial=[5.0, 5.0], verify_normal_residual=True
                )
                self.assertEqual(checked.stop_reason, "true_residual_check")
                self.assertFalse(checked.converged)
                self.assertAlmostEqual(
                    checked.normal_residual_norm, 5.0 * math.sqrt(2.0), delta=1e-6
                )

    def test_default_stops_are_true_stops_without_drift(self) -> None:
        """Where the arithmetic is sound the default stop is also a true one.

        A battery of seeded random systems; the normal residual of the
        returned iterate is recomputed with ``fsum`` here. The default counts
        are the ones of the frozen references: the opt-in adds one forward
        and one transpose application.

        """
        rng = random.Random(20261205)
        checked_runs = 0
        for _ in range(25):
            m, n = rng.choice([(3, 2), (4, 3), (6, 4), (8, 5)])
            matrix = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
            b = [rng.gauss(0.0, 1.0) for _ in range(m)]
            transposed = [list(column) for column in zip(*matrix, strict=True)]
            for solver in SOLVERS:
                result = solver(matrix, b)
                if result.stop_reason != "normal_tolerance":
                    continue
                checked_runs += 1
                residual = [
                    bi - ai
                    for bi, ai in zip(
                        b, _fsum_matvec(matrix, result.solution), strict=True
                    )
                ]
                true_normal = math.hypot(*_fsum_matvec(transposed, residual))
                self.assertLessEqual(
                    true_normal,
                    10.0 * 1e-10 * max(result.normal_residual_history) + 1e-13,
                )
                verified = solver(matrix, b, verify_normal_residual=True)
                self.assertEqual(verified.stop_reason, "normal_tolerance")
                self.assertEqual(verified.solution, result.solution)
                self.assertEqual(
                    verified.operator_products - result.operator_products, 2
                )
        self.assertGreater(checked_runs, 20)

    def test_rounding_floor_keeps_a_zero_threshold_stop(self) -> None:
        """``normal_tolerance = 0`` and a recursive ``s`` of exactly zero.

        A recorded 3 x 2 system (the first block of a seeded draw). CGLS
        reaches ``||s|| = 0`` in its recursion, so the stop is
        ``normal_tolerance``; the exact normal residual of the returned
        iterate (``Fraction``) is rounding noise of order ``1e-16``, which the
        zero threshold alone would refuse (the rounding floor does not). The
        check found the exact value below ``1e-14``, so the stop is true.

        """
        matrix = [
            [-0.4070936832412272, 0.9670183842015825],
            [-0.05585270220513965, -0.42019839832052874],
            [1.5828481762806426, 1.041764425337875],
        ]
        b = [-0.2436438685611156, 0.9070859295445883, -1.313382698997212]
        options = {"residual_tolerance": 0.0, "normal_tolerance": 0.0}
        plain = cgls(matrix, b, **options)
        self.assertEqual(plain.stop_reason, "normal_tolerance")
        self.assertEqual(plain.normal_residual_norm, 0.0)
        x = [Fraction(v) for v in plain.solution]
        residual = [
            Fraction(bi) - sum(Fraction(a) * xj for a, xj in zip(row, x, strict=True))
            for bi, row in zip(b, matrix, strict=True)
        ]
        exact = [
            sum(Fraction(matrix[i][j]) * residual[i] for i in range(3))
            for j in range(2)
        ]
        self.assertLess(math.hypot(*(float(v) for v in exact)), 1e-14)
        checked = cgls(matrix, b, verify_normal_residual=True, **options)
        self.assertEqual(checked.stop_reason, "normal_tolerance")
        self.assertTrue(checked.converged)


class OperatorDtypeRuleTests(unittest.TestCase):
    """MR-01-11: the binary64 rule of ``operators._vector`` and the constructors."""

    # Only "1.5" and b"2" test the new rule: complex, None and a nested list were
    # already refused before the change.
    BAD_ENTRIES = (
        "1.5",
        b"2",
        1 + 2j,
        None,
        [1.0],
    )

    def test_constructors_refuse_text_and_complex(self) -> None:
        """Dense, diagonal and convolution constructors raise TypeError."""
        for bad in self.BAD_ENTRIES:
            with self.subTest(repr(bad)):
                with self.assertRaises(TypeError):
                    DenseOperator([[1.0, bad], [3.0, 4.0]])
                with self.assertRaises(TypeError):
                    DiagonalOperator([1.0, bad])
                with self.assertRaises(TypeError):
                    Convolution1DOperator([1.0, bad], 4)
        for whole in ("12", b"12"):
            with self.subTest(repr(whole)):
                with self.assertRaises(TypeError):
                    DenseOperator([whole, whole])
                with self.assertRaises(TypeError):
                    DiagonalOperator(whole)
                with self.assertRaises(TypeError):
                    Convolution1DOperator(whole, 4)

    def test_dense_operator_accepts_a_generator_of_rows(self) -> None:
        """A one-pass iterable of rows builds the same operator as a list."""
        rows = [[1.0, 2.0], [3.0, 4.0]]
        built = DenseOperator(iter(rows))  # type: ignore[arg-type]
        self.assertEqual(built.matrix, DenseOperator(rows).matrix)
        generated = DenseOperator(  # type: ignore[arg-type]
            (v for v in row) for row in rows
        )
        self.assertEqual(generated.matrix, DenseOperator(rows).matrix)
        with self.assertRaises(TypeError):
            DenseOperator(iter(["12", "34"]))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DenseOperator(iter([]))  # type: ignore[arg-type]

    def test_constructors_convert_real_types_exactly(self) -> None:
        """``int``, ``bool`` and ``Fraction`` give the float operator's results."""
        reference = DenseOperator([[1.0, 0.5], [0.0, 1.0]])
        converted = DenseOperator([[1, Fraction(1, 2)], [False, True]])
        self.assertEqual(converted.matrix, reference.matrix)
        self.assertTrue(all(type(v) is float for row in converted.matrix for v in row))
        self.assertEqual(
            DiagonalOperator([1, Fraction(1, 4), True]).diagonal, (1.0, 0.25, 1.0)
        )
        self.assertEqual(
            Convolution1DOperator([Fraction(1, 2), 1], 3).kernel, (0.5, 1.0)
        )
        self.assertEqual(
            DiagonalOperator([2, 3]).matvec([Fraction(1, 2), 2]), (1.0, 6.0)
        )

    def test_constructors_refuse_non_finite_entries(self) -> None:
        """NaN and infinity are ``ValueError``."""
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    DenseOperator([[1.0, bad]])
                with self.assertRaises(ValueError):
                    DiagonalOperator([1.0, bad])
                with self.assertRaises(ValueError):
                    Convolution1DOperator([1.0, bad], 4)

    def test_applications_refuse_complex_input_and_output(self) -> None:
        """A built-in complex number is refused by ``matvec`` and by an output."""
        operator = DiagonalOperator([2.0, 3.0])
        with self.assertRaises(TypeError):
            operator.matvec([1.0, 1 + 1j])
        with self.assertRaises(TypeError):
            operator.rmatvec([1j, 1.0])
        callback = CallbackOperator(
            (2, 2), lambda x: [1.0, 1 + 0j], lambda y: [1.0, 1.0]
        )
        with self.assertRaises(TypeError):
            callback.matvec([1.0, 1.0])
        self.assertEqual(IdentityOperator(2).matvec([True, 2]), (1.0, 2.0))

    def test_application_text_conversion_is_pinned(self) -> None:
        """Numeric text in an application is converted: the frozen behaviour.

        The hot-path reference tests (``test_hot_path_equivalence_wave5``) pin
        ``float("1.0")`` for an entry of an application, so the application
        rule stays as it was and the constructors and the solvers carry the
        text refusal. This test records the decision; it is the place to
        change if the references are ever regenerated.

        """
        self.assertEqual(DiagonalOperator([2.0, 3.0]).matvec([1.0, "2"]), (2.0, 6.0))

    @unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
    def test_numpy_arrays(self) -> None:
        """Real arrays widen exactly; complex arrays are refused, not truncated."""
        import numpy as np

        for dtype in (np.float32, np.float16, np.int64, np.float64):
            with self.subTest(dtype.__name__):
                values = np.array([1.0, 2.0], dtype=dtype)
                widened = [float(v) for v in values]
                self.assertEqual(DiagonalOperator(values).diagonal, tuple(widened))
                self.assertEqual(
                    DenseOperator(np.array([[1.0, 2.0]], dtype=dtype)).matrix,
                    (tuple(widened),),
                )
                self.assertEqual(
                    DiagonalOperator([1.0, 1.0]).matvec(values), tuple(widened)
                )
        for dtype in (np.complex64, np.complex128):
            with self.subTest(dtype.__name__):
                values = np.array([1.0, 2.0], dtype=dtype)
                with self.assertRaises(TypeError):
                    DiagonalOperator(values)
                with self.assertRaises(TypeError):
                    DenseOperator(np.array([[1.0, 2.0]], dtype=dtype))
                with self.assertRaises(TypeError):
                    Convolution1DOperator(values, 4)
                with self.assertRaises(TypeError):
                    DiagonalOperator([1.0, 1.0]).matvec(values)
                with self.assertRaises(TypeError):
                    IdentityOperator(2).matvec(values)


if __name__ == "__main__":
    unittest.main()
