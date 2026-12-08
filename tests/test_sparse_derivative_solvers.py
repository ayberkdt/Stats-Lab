"""Tests of the sparse derivative providers of the solvers.

Every expected matrix comes from a source that does not import the code under
test: Jacobians, Hessians and constraint derivatives derived by hand, the
dense reverse-mode Jacobian of the library, the matrix-free product callbacks
``derivative_product_callbacks`` and the dense ``least_squares``. The
interior-point method is compared with the same problem declared by
hand-written derivatives. Economy is stated as counts of derivative sweeps and
of detections, never as time.
"""

from __future__ import annotations

import math
import random
import unittest
from typing import Any
from unittest import mock

from uncertis.numerics import admath
from uncertis.numerics import optimize as opt
from uncertis.numerics.autodiff.reverse import reverse_jacobian
from uncertis.numerics.autodiff.sparse import SparsityPattern
from uncertis.numerics.linalg.sparse import CSRMatrix, from_triplets
from uncertis.numerics.optimize import (
    SparseConstraintBlock,
    SparseNonlinearProblem,
    derivative_product_callbacks,
    least_squares,
    minimize_interior_point_sparse,
    operator_least_squares,
)
from uncertis.numerics.optimize import sparse_derivatives as sd
from uncertis.numerics.optimize.sparse_derivatives import (
    SparseHessianProvider,
    SparseJacobianProvider,
    SparseWeightedHessianProvider,
    sparse_derivative_problem,
    sparse_least_squares,
)

Rows = Any

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dense(matrix: Any) -> tuple[tuple[float, ...], ...]:
    """Return the dense form of a small sparse matrix."""
    rows, columns = matrix.shape
    return matrix.to_dense(max_entries=rows * columns)


def _gap(actual: Rows, expected: Rows) -> float:
    """Return the largest entry difference relative to ``max(1, |expected|)``."""
    flat_a = [v for row in actual for v in row]
    flat_e = [v for row in expected for v in row]
    assert len(flat_a) == len(flat_e)
    scale = max(1.0, max(abs(v) for v in flat_e))
    return max(abs(a - e) for a, e in zip(flat_a, flat_e, strict=True)) / scale


def _vgap(actual: Any, expected: Any) -> float:
    """Return the largest difference of two vectors relative to ``max(1, |.|)``."""
    scale = max(1.0, max(abs(v) for v in expected))
    return max(abs(a - e) for a, e in zip(actual, expected, strict=True)) / scale


def _zeros(m: int, n: int) -> list[list[float]]:
    """Return an ``m x n`` list of zero rows."""
    return [[0.0] * n for _ in range(m)]


# Entries of a Jacobian are computed by one or two chained operations of the
# forward mode and then copied by the compressed recovery, so they agree with
# the closed form to a few units in the last place; 1e-14 is about 45 of them.
JACOBIAN_TOL = 1e-14


# ---------------------------------------------------------------------------
# Vector problems with hand-derived Jacobians
# ---------------------------------------------------------------------------


def banded_residual(x: Any) -> list[Any]:
    """Return a tridiagonal residual with a nonlinear diagonal."""
    n = len(x)
    out = []
    for i in range(n):
        left = x[i - 1] if i > 0 else 0.0
        right = x[i + 1] if i < n - 1 else 0.0
        out.append(2.0 * x[i] - left - right + 0.3 * admath.sin(x[i]) * x[i] - 0.1 * i)
    return out


def banded_jacobian(x: Any) -> list[list[float]]:
    """Return the hand-derived Jacobian of ``banded_residual``."""
    n = len(x)
    jac = _zeros(n, n)
    for i in range(n):
        jac[i][i] = 2.0 + 0.3 * (math.sin(x[i]) + x[i] * math.cos(x[i]))
        if i > 0:
            jac[i][i - 1] = -1.0
        if i < n - 1:
            jac[i][i + 1] = -1.0
    return jac


def arrow_residual(x: Any) -> list[Any]:
    """Return a residual with one dense row and one dense column."""
    n = len(x)
    out = [sum((j + 1.0) * x[j] * x[j] for j in range(n))]
    for i in range(1, n):
        out.append(x[i] * x[0] + admath.exp(x[i]))
    return out


def arrow_jacobian(x: Any) -> list[list[float]]:
    """Return the hand-derived Jacobian of ``arrow_residual``."""
    n = len(x)
    jac = _zeros(n, n)
    for j in range(n):
        jac[0][j] = 2.0 * (j + 1.0) * x[j]
    for i in range(1, n):
        jac[i][0] = x[i]
        jac[i][i] = x[0] + math.exp(x[i])
    return jac


def tall_residual(x: Any) -> list[Any]:
    """Return seven residuals of three variables; one output is an operand."""
    return [
        x[0] * x[1],
        x[1] ** 2 + x[2],
        admath.sin(x[0]),
        x[2] * x[0],
        x[1],
        admath.exp(x[2]),
        x[0] + x[1] + x[2],
    ]


def tall_jacobian(x: Any) -> list[list[float]]:
    """Return the hand-derived Jacobian of ``tall_residual``."""
    a, b, c = x
    return [
        [b, a, 0.0],
        [0.0, 2.0 * b, 1.0],
        [math.cos(a), 0.0, 0.0],
        [c, 0.0, a],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, math.exp(c)],
        [1.0, 1.0, 1.0],
    ]


def scalar_residual(x: Any) -> list[Any]:
    """Return a residual of one variable."""
    return [x[0] ** 3 + admath.sin(x[0])]


def scalar_jacobian(x: Any) -> list[list[float]]:
    """Return the hand-derived Jacobian of ``scalar_residual``."""
    return [[3.0 * x[0] ** 2 + math.cos(x[0])]]


def branching_residual(x: Any) -> list[Any]:
    """Return residuals whose first row depends on a comparison."""
    first = x[0] * x[1] if x[0] > 0.5 else x[0] * x[3]
    return [first, x[1] + x[2]]


def branching_jacobian(x: Any) -> list[list[float]]:
    """Return the hand-derived Jacobian of ``branching_residual``."""
    if x[0] > 0.5:
        first = [x[1], x[0], 0.0, 0.0]
    else:
        first = [x[3], 0.0, 0.0, x[0]]
    return [first, [0.0, 1.0, 1.0, 0.0]]


def _points(size: int, count: int, seed: int) -> list[list[float]]:
    """Return ``count`` seeded points of ``size`` coordinates in ``(-1, 1)``."""
    rng = random.Random(seed)
    return [[rng.uniform(-1.0, 1.0) for _ in range(size)] for _ in range(count)]


class CountingFunction:
    """Wrap a function and count its calls."""

    def __init__(self, function: Any) -> None:
        """Store the function."""
        self.function = function
        self.calls = 0

    def __call__(self, x: Any) -> Any:
        """Call the function and count."""
        self.calls += 1
        return self.function(x)


# ---------------------------------------------------------------------------
# Jacobian provider
# ---------------------------------------------------------------------------


class JacobianProviderTests(unittest.TestCase):
    """The Jacobian provider against hand-derived and reverse-mode references."""

    def test_matches_hand_jacobians_and_reverse_mode(self) -> None:
        """The matrix equals the hand Jacobian and the reverse Jacobian."""
        problems = [
            ("banded", banded_residual, banded_jacobian, 60),
            ("arrow", arrow_residual, arrow_jacobian, 9),
            ("tall", tall_residual, tall_jacobian, 3),
            ("scalar", scalar_residual, scalar_jacobian, 1),
        ]
        for name, function, jacobian, size in problems:
            provider = SparseJacobianProvider(function)
            for point in _points(size, 3, seed=size):
                with self.subTest(problem=name, point=point[0]):
                    hand = jacobian(point)
                    reverse = reverse_jacobian(function, point)
                    got = _dense(provider.matrix(point))
                    self.assertEqual(len(got), len(hand))
                    self.assertLess(_gap(got, hand), JACOBIAN_TOL)
                    self.assertLess(_gap(got, reverse), JACOBIAN_TOL)

    def test_shapes_of_the_rectangular_and_scalar_problems(self) -> None:
        """A 7 x 3 and a 1 x 1 problem give matrices of those shapes."""
        self.assertEqual(
            SparseJacobianProvider(tall_residual).matrix([0.3, 0.4, 0.5]).shape,
            (7, 3),
        )
        self.assertEqual(
            SparseJacobianProvider(scalar_residual).matrix([0.3]).shape, (1, 1)
        )

    def test_detected_pattern_of_the_banded_problem_is_the_band(self) -> None:
        """The detected pattern of the tridiagonal residual is the tridiagonal band."""
        provider = SparseJacobianProvider(banded_residual)
        provider.evaluate([0.1 * i for i in range(12)])
        self.assertEqual(
            provider.pattern.entries(), SparsityPattern.banded(12, 1, 1).entries()
        )

    def test_pattern_is_detected_once_for_a_branch_free_function(self) -> None:
        """Four points cost one detection and as many sweeps as colors each."""
        n = 60
        provider = SparseJacobianProvider(banded_residual)
        for point in _points(n, 4, seed=1):
            provider.evaluate(point)
        record = provider.last
        colors = record.forward_directions + record.reverse_sweeps
        self.assertEqual(provider.detection_evaluations, 1)
        self.assertIs(provider.value_dependent, False)
        self.assertEqual(provider.jacobian_evaluations, 4)
        # A row of a tridiagonal Jacobian has three entries, whose columns need
        # three different colors; three is also enough.
        self.assertEqual(colors, 3)
        self.assertEqual(provider.derivative_sweeps, 4 * colors)
        self.assertLess(colors, n // 10)

    def test_value_dependent_function_is_detected_again_at_each_point(self) -> None:
        """A branch with another pattern is followed on both sides and back."""
        provider = SparseJacobianProvider(branching_residual)
        sequence = [
            [0.2, 0.3, 0.4, 0.5],
            [0.9, 0.3, 0.4, 0.5],
            [0.1, 0.7, 0.2, 0.6],
            [0.8, 0.1, 0.9, 0.4],
        ]
        for count, point in enumerate(sequence, start=1):
            matrix = provider.matrix(point)
            self.assertIs(provider.value_dependent, True)
            self.assertEqual(provider.detection_evaluations, count)
            self.assertEqual(provider.jacobian_evaluations, count)
            self.assertLess(
                _gap(_dense(matrix), branching_jacobian(point)), JACOBIAN_TOL
            )

    def test_flags_before_and_after_the_first_point(
        self,
    ) -> None:
        """Pattern, flag and record are ``None`` before the first point."""
        provider = SparseJacobianProvider(tall_residual)
        self.assertIsNone(provider.value_dependent)
        self.assertIsNone(provider.pattern)
        self.assertIsNone(provider.last)
        provider.evaluate([0.3, 0.4, 0.5])
        self.assertIs(provider.value_dependent, False)

    def test_second_call_at_the_same_point_costs_nothing(self) -> None:
        """Repeated calls, products and ``dense`` at one point reuse the record."""
        function = CountingFunction(banded_residual)
        provider = SparseJacobianProvider(function)
        point = _points(20, 1, seed=2)[0]
        first = provider.evaluate(point)
        counters = (
            provider.jacobian_evaluations,
            provider.function_evaluations,
            provider.derivative_sweeps,
            provider.detection_evaluations,
            function.calls,
        )
        self.assertEqual(counters[0], 1)
        vector = [math.cos(k) for k in range(20)]
        self.assertIs(provider.evaluate(point), first)
        provider.matrix(point)
        provider.dense(point)
        provider.jvp(point, vector)
        provider.vjp(point, vector)
        after = (
            provider.jacobian_evaluations,
            provider.function_evaluations,
            provider.derivative_sweeps,
            provider.detection_evaluations,
            function.calls,
        )
        self.assertEqual(after, counters)
        self.assertEqual(provider.products, 2)

    def test_a_different_point_costs_one_more_jacobian(self) -> None:
        """A new point returns its own matrix and increments the counters."""
        function = CountingFunction(banded_residual)
        provider = SparseJacobianProvider(function)
        a, b = _points(20, 2, seed=3)
        provider.evaluate(a)
        calls, records = function.calls, provider.function_evaluations
        matrix_b = provider.matrix(b)
        self.assertEqual(provider.jacobian_evaluations, 2)
        self.assertGreater(function.calls, calls)
        self.assertGreater(provider.function_evaluations, records)
        self.assertLess(_gap(_dense(matrix_b), banded_jacobian(b)), JACOBIAN_TOL)
        # Going back to the first point is again a new evaluation.
        matrix_a = provider.matrix(a)
        self.assertEqual(provider.jacobian_evaluations, 3)
        self.assertLess(_gap(_dense(matrix_a), banded_jacobian(a)), JACOBIAN_TOL)

    def test_products_equal_the_matrix_free_callbacks(self) -> None:
        """``jvp`` and ``vjp`` equal the forward and reverse products of the library."""
        # Both sides add at most three products of order one in a different
        # order, so they agree to a few units in the last place.
        for function, size in [
            (banded_residual, 25),
            (arrow_residual, 7),
            (tall_residual, 3),
        ]:
            provider = SparseJacobianProvider(function)
            _, jvp, vjp = derivative_product_callbacks(function)
            point = _points(size, 1, seed=size)[0]
            rows = len(function(point))
            rng = random.Random(size)
            v = [rng.uniform(-1.0, 1.0) for _ in range(size)]
            w = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
            with self.subTest(size=size):
                self.assertLess(_vgap(provider.jvp(point, v), jvp(point, v)), 1e-14)
                self.assertLess(_vgap(provider.vjp(point, w), vjp(point, w)), 1e-14)

    def test_vjp_is_the_transpose_product_on_a_rectangular_problem(self) -> None:
        """``vjp`` has the length of the variables and is not the forward product."""
        provider = SparseJacobianProvider(tall_residual)
        point = [0.3, -0.4, 0.5]
        weights = [1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.0]
        got = provider.vjp(point, weights)
        self.assertEqual(len(got), 3)
        hand = tall_jacobian(point)
        expected = [sum(weights[i] * hand[i][j] for i in range(7)) for j in range(3)]
        self.assertLess(_vgap(got, expected), JACOBIAN_TOL)

    def test_dense_equals_the_dense_form_of_the_matrix(self) -> None:
        """``dense(x)`` is the full dense form of ``matrix(x)``."""
        provider = SparseJacobianProvider(arrow_residual)
        point = _points(6, 1, seed=6)[0]
        dense = provider.dense(point)
        self.assertEqual(dense, _dense(provider.matrix(point)))
        self.assertEqual(len(dense), 6)
        self.assertTrue(all(len(row) == 6 for row in dense))
        self.assertTrue(all(isinstance(v, float) for row in dense for v in row))

    def test_value_is_a_plain_evaluation_and_counts(self) -> None:
        """``value`` equals the function on floats and counts only itself."""
        provider = SparseJacobianProvider(banded_residual)
        point = _points(10, 1, seed=7)[0]
        self.assertEqual(provider.value(point), tuple(banded_residual(point)))
        self.assertEqual(provider.value_evaluations, 1)
        provider.value(point)
        self.assertEqual(provider.value_evaluations, 2)
        self.assertEqual(provider.jacobian_evaluations, 0)
        self.assertEqual(provider.function_evaluations, 0)
        self.assertEqual(provider.detection_evaluations, 0)

    def test_superset_pattern_is_accepted_and_gives_the_same_matrix(self) -> None:
        """A wider band is used as given and gives the same Jacobian."""
        wide = SparsityPattern.banded(20, 2, 3)
        supplied = SparseJacobianProvider(banded_residual, pattern=wide)
        plain = SparseJacobianProvider(banded_residual)
        for point in _points(20, 2, seed=8):
            got = _dense(supplied.matrix(point))
            self.assertLess(_gap(got, banded_jacobian(point)), JACOBIAN_TOL)
            self.assertLess(_gap(got, _dense(plain.matrix(point))), JACOBIAN_TOL)
        self.assertIs(supplied.pattern, wide)

    def test_pattern_lacking_a_detected_entry_is_refused_at_the_first_point(
        self,
    ) -> None:
        """An upper band cannot hold the lower entries: ``ValueError`` at once."""
        short = SparsityPattern.banded(20, 0, 1)
        provider = SparseJacobianProvider(banded_residual, pattern=short)
        with self.assertRaisesRegex(ValueError, "lacks"):
            provider.evaluate(_points(20, 1, seed=9)[0])
        self.assertEqual(provider.jacobian_evaluations, 0)

    def test_pattern_of_another_shape_is_refused(self) -> None:
        """A pattern of the wrong shape raises ``ValueError``."""
        provider = SparseJacobianProvider(
            banded_residual, pattern=SparsityPattern.banded(19, 1, 1)
        )
        with self.assertRaisesRegex(ValueError, "shape"):
            provider.evaluate(_points(20, 1, seed=10)[0])

    def test_substitution_and_order_options_reach_the_matrix(self) -> None:
        """Every compression method and vertex order recovers the same matrix."""
        point = _points(15, 1, seed=11)[0]
        for method in ("auto", "forward", "reverse"):
            for order in ("largest_first", "natural"):
                with self.subTest(method=method, order=order):
                    provider = SparseJacobianProvider(
                        banded_residual, method=method, order=order
                    )
                    got = _dense(provider.matrix(point))
                    self.assertLess(_gap(got, banded_jacobian(point)), JACOBIAN_TOL)


# ---------------------------------------------------------------------------
# Scalar and weighted Hessians with hand-derived derivatives
# ---------------------------------------------------------------------------


def chain_objective(x: Any) -> Any:
    """Return a scalar function with a tridiagonal Hessian."""
    n = len(x)
    total = 0.0
    for i in range(n):
        total = total + x[i] ** 4
    for i in range(n - 1):
        total = total + x[i] ** 2 * x[i + 1] + admath.exp(x[i] * x[i + 1])
    return total


def chain_gradient(x: Any) -> list[float]:
    """Return the hand-derived gradient of ``chain_objective``."""
    n = len(x)
    grad = [4.0 * x[i] ** 3 for i in range(n)]
    for i in range(n - 1):
        e = math.exp(x[i] * x[i + 1])
        grad[i] += 2.0 * x[i] * x[i + 1] + x[i + 1] * e
        grad[i + 1] += x[i] ** 2 + x[i] * e
    return grad


def chain_hessian(x: Any) -> list[list[float]]:
    """Return the hand-derived Hessian of ``chain_objective``."""
    n = len(x)
    hess = _zeros(n, n)
    for i in range(n):
        hess[i][i] += 12.0 * x[i] ** 2
    for i in range(n - 1):
        a, b = x[i], x[i + 1]
        e = math.exp(a * b)
        hess[i][i] += 2.0 * b + b * b * e
        hess[i + 1][i + 1] += a * a * e
        cross = 2.0 * a + e * (1.0 + a * b)
        hess[i][i + 1] += cross
        hess[i + 1][i] += cross
    return hess


def branching_objective(x: Any) -> Any:
    """Return a scalar function whose Hessian pattern depends on a comparison."""
    if x[0] > 0.5:
        return x[0] ** 2 * x[1]
    return x[0] ** 2 * x[2] + x[3] ** 2


def branching_objective_hessian(x: Any) -> list[list[float]]:
    """Return the hand-derived Hessian of ``branching_objective``."""
    hess = _zeros(4, 4)
    if x[0] > 0.5:
        hess[0][0] = 2.0 * x[1]
        hess[0][1] = hess[1][0] = 2.0 * x[0]
    else:
        hess[0][0] = 2.0 * x[2]
        hess[0][2] = hess[2][0] = 2.0 * x[0]
        hess[3][3] = 2.0
    return hess


def rows_function(x: Any) -> list[Any]:
    """Return four rows whose Hessians overlap on a sparse pattern of six variables."""
    return [
        x[0] * x[1],
        admath.exp(x[1] * x[2]),
        x[3] ** 3 + x[2] * x[3],
        x[4] * x[5] ** 2,
    ]


def rows_hessians(x: Any) -> list[list[list[float]]]:
    """Return the hand-derived Hessians of the four rows of ``rows_function``."""
    out = [_zeros(6, 6) for _ in range(4)]
    out[0][0][1] = out[0][1][0] = 1.0
    e = math.exp(x[1] * x[2])
    out[1][1][1] = x[2] ** 2 * e
    out[1][2][2] = x[1] ** 2 * e
    out[1][1][2] = out[1][2][1] = e * (1.0 + x[1] * x[2])
    out[2][3][3] = 6.0 * x[3]
    out[2][2][3] = out[2][3][2] = 1.0
    out[3][4][5] = out[3][5][4] = 2.0 * x[5]
    out[3][5][5] = 2.0 * x[4]
    return out


def weighted_sum(hessians: Any, weights: Any) -> list[list[float]]:
    """Return ``sum_i w_i H_i`` of dense matrices."""
    size = len(hessians[0])
    total = _zeros(size, size)
    for weight, hess in zip(weights, hessians, strict=True):
        for i in range(size):
            for j in range(size):
                total[i][j] += weight * hess[i][j]
    return total


def branching_rows(x: Any) -> list[Any]:
    """Return rows of which the first depends on a comparison."""
    first = x[0] * x[1] if x[0] > 0.5 else x[0] * x[2]
    return [first, x[3] ** 2]


def branching_rows_hessian(x: Any, weights: Any) -> list[list[float]]:
    """Return the hand-derived weighted Hessian of ``branching_rows``."""
    hess = _zeros(4, 4)
    partner = 1 if x[0] > 0.5 else 2
    hess[0][partner] = hess[partner][0] = weights[0]
    hess[3][3] = 2.0 * weights[1]
    return hess


# Hessian entries combine at most three products per entry, so 1e-14 of the
# largest entry covers the rounding of the one recovered value.
HESSIAN_TOL = 1e-14


class HessianProviderTests(unittest.TestCase):
    """The scalar Hessian provider against the hand-derived derivatives."""

    def test_matrix_and_gradient_equal_the_hand_derivatives(self) -> None:
        """Hessian and gradient equal the closed forms at three points."""
        provider = SparseHessianProvider(chain_objective)
        for point in _points(30, 3, seed=20):
            record = provider.evaluate(point)
            self.assertLess(_gap(_dense(record.matrix), chain_hessian(point)), 1e-13)
            self.assertLess(
                _vgap(provider.gradient(point), chain_gradient(point)), 1e-13
            )
            self.assertIs(provider.matrix(point), record.matrix)

    def test_pattern_is_detected_once_and_directions_equal_the_colors(self) -> None:
        """A tridiagonal Hessian costs three tangents with the direct method."""
        provider = SparseHessianProvider(chain_objective)
        for point in _points(40, 3, seed=21):
            provider.evaluate(point)
        record = provider.last
        self.assertEqual(provider.detection_evaluations, 1)
        self.assertIs(provider.value_dependent, False)
        # A star coloring of a path needs three colors: two colors leave a
        # bicolored path of four vertices, which is not a star.
        self.assertEqual(record.directions, 3)
        self.assertEqual(max(record.coloring.colors) + 1, 3)
        self.assertEqual(provider.directions, 9)
        self.assertEqual(provider.hessian_evaluations, 3)

    def test_substitution_needs_fewer_directions_and_agrees(self) -> None:
        """The acyclic coloring of the path uses two tangents and the same matrix."""
        direct = SparseHessianProvider(chain_objective)
        substitution = SparseHessianProvider(chain_objective, method="substitution")
        point = _points(40, 1, seed=22)[0]
        reference = _dense(direct.matrix(point))
        got = _dense(substitution.matrix(point))
        self.assertEqual(substitution.last.directions, 2)
        self.assertLess(direct.last.directions, 4)
        self.assertLess(substitution.last.directions, direct.last.directions)
        # Substitution recovers an entry as a compressed value minus the
        # entries of one neighbour: an absolute error of a few ulp of the
        # largest compressed value, which here is below 20.
        self.assertLess(_gap(got, reference), 1e-13)
        self.assertLess(_gap(got, chain_hessian(point)), 1e-13)

    def test_value_dependent_function_is_detected_again(self) -> None:
        """A branch with another Hessian pattern is followed on both sides."""
        provider = SparseHessianProvider(branching_objective)
        sequence = [
            [0.2, 0.3, 0.4, 0.5],
            [0.9, 0.3, 0.4, 0.5],
            [0.1, 0.7, 0.2, 0.6],
            [0.8, 0.1, 0.9, 0.4],
        ]
        for count, point in enumerate(sequence, start=1):
            matrix = provider.matrix(point)
            self.assertIs(provider.value_dependent, True)
            self.assertEqual(provider.detection_evaluations, count)
            self.assertLess(
                _gap(_dense(matrix), branching_objective_hessian(point)), HESSIAN_TOL
            )

    def test_caching_by_point(self) -> None:
        """The same point reuses the record; a new point assembles a new one."""
        function = CountingFunction(chain_objective)
        provider = SparseHessianProvider(function)
        a, b = _points(12, 2, seed=23)
        provider.evaluate(a)
        counters = (
            provider.hessian_evaluations,
            provider.function_evaluations,
            provider.directions,
            function.calls,
        )
        provider.matrix(a)
        provider.gradient(a)
        provider.evaluate(a)
        self.assertEqual(
            (
                provider.hessian_evaluations,
                provider.function_evaluations,
                provider.directions,
                function.calls,
            ),
            counters,
        )
        matrix_b = provider.matrix(b)
        self.assertEqual(provider.hessian_evaluations, 2)
        self.assertGreater(function.calls, counters[3])
        self.assertLess(_gap(_dense(matrix_b), chain_hessian(b)), 1e-13)

    def test_superset_pattern_is_accepted(self) -> None:
        """A symmetric wider band is used as given and gives the same Hessian."""
        wide = SparsityPattern.banded(12, 2, 2)
        provider = SparseHessianProvider(chain_objective, pattern=wide)
        point = _points(12, 1, seed=24)[0]
        self.assertLess(
            _gap(_dense(provider.matrix(point)), chain_hessian(point)), 1e-13
        )
        self.assertIs(provider.pattern, wide)

    def test_pattern_lacking_a_detected_entry_is_refused(self) -> None:
        """A diagonal pattern lacks the off-diagonal entries: ``ValueError``."""
        diagonal = SparsityPattern.banded(12, 0, 0)
        provider = SparseHessianProvider(chain_objective, pattern=diagonal)
        with self.assertRaisesRegex(ValueError, "lacks"):
            provider.evaluate(_points(12, 1, seed=25)[0])
        self.assertEqual(provider.hessian_evaluations, 0)


class WeightedHessianProviderTests(unittest.TestCase):
    """The weighted Hessian provider against sums of hand-derived Hessians."""

    def test_equals_the_weighted_sum_of_row_hessians(self) -> None:
        """Seeded weights, with zeros and negative values, give the hand sum."""
        provider = SparseWeightedHessianProvider(rows_function)
        rng = random.Random(30)
        for point in _points(6, 4, seed=31):
            weights = [rng.uniform(-2.0, 2.0) for _ in range(4)]
            weights[rng.randrange(4)] = 0.0
            weights[rng.randrange(4)] = -abs(weights[0]) - 0.5
            got = _dense(provider.matrix(point, weights))
            expected = weighted_sum(rows_hessians(point), weights)
            self.assertLess(_gap(got, expected), HESSIAN_TOL)

    def test_pattern_is_the_union_even_if_the_first_weights_vanish(self) -> None:
        """Weights with zeros first, all nonzero later: no row's entries are lost."""
        provider = SparseWeightedHessianProvider(rows_function)
        point = [0.3, -0.4, 0.5, 0.7, -0.2, 0.6]
        first = [0.0, 2.0, 0.0, -1.0]
        later = [1.5, -0.5, 2.0, 3.0]
        got_first = _dense(provider.matrix(point, first))
        self.assertLess(
            _gap(got_first, weighted_sum(rows_hessians(point), first)), 1e-14
        )
        point2 = [-0.1, 0.8, 0.3, -0.5, 0.9, 0.4]
        got_later = _dense(provider.matrix(point2, later))
        self.assertLess(
            _gap(got_later, weighted_sum(rows_hessians(point2), later)), HESSIAN_TOL
        )
        self.assertEqual(provider.detection_evaluations, 1)
        self.assertIs(provider.value_dependent, False)
        # The union of the four rows, written out by hand.
        union = {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 2)}
        union |= {(3, 3), (4, 5), (5, 4), (5, 5)}
        self.assertTrue(union <= set(provider.pattern.entries()))

    def test_all_weights_zero_first_then_nonzero(self) -> None:
        """Even all-zero weights first leave the later weighted sum correct."""
        provider = SparseWeightedHessianProvider(rows_function)
        point = [0.3, -0.4, 0.5, 0.7, -0.2, 0.6]
        zero = _dense(provider.matrix(point, [0.0] * 4))
        self.assertEqual(max(abs(v) for row in zero for v in row), 0.0)
        weights = [1.0, 2.0, -3.0, 0.5]
        got = _dense(provider.matrix(point, weights))
        self.assertLess(
            _gap(got, weighted_sum(rows_hessians(point), weights)), HESSIAN_TOL
        )

    def test_value_dependent_rows_are_detected_again(self) -> None:
        """A branch inside a row moves the pattern; each point sees its own."""
        provider = SparseWeightedHessianProvider(branching_rows)
        weights = [1.5, -0.5]
        sequence = [
            [0.2, 0.3, 0.4, 0.5],
            [0.9, 0.3, 0.4, 0.5],
            [0.1, 0.7, 0.2, 0.6],
            [0.8, 0.1, 0.9, 0.4],
        ]
        for count, point in enumerate(sequence, start=1):
            matrix = provider.matrix(point, weights)
            self.assertIs(provider.value_dependent, True)
            self.assertEqual(provider.detection_evaluations, count)
            self.assertLess(
                _gap(_dense(matrix), branching_rows_hessian(point, weights)),
                HESSIAN_TOL,
            )

    def test_counters(self) -> None:
        """Every call assembles; detection and directions are counted."""
        provider = SparseWeightedHessianProvider(rows_function)
        point = [0.3, -0.4, 0.5, 0.7, -0.2, 0.6]
        records = [
            provider.evaluate(point, [1.0, 1.0, 1.0, float(k)]) for k in range(3)
        ]
        self.assertEqual(provider.hessian_evaluations, 3)
        self.assertEqual(provider.detection_evaluations, 1)
        self.assertEqual(provider.directions, sum(r.directions for r in records))
        self.assertEqual(
            provider.function_evaluations, sum(r.function_evaluations for r in records)
        )
        self.assertGreater(provider.directions, 0)

    def test_wrong_number_of_weights_raises_value_error(self) -> None:
        """Three weights for four rows: ``ValueError``, also after a good call."""
        point = [0.3, -0.4, 0.5, 0.7, -0.2, 0.6]
        fresh = SparseWeightedHessianProvider(rows_function)
        with self.assertRaisesRegex(ValueError, "rows"):
            fresh.matrix(point, [1.0, 2.0, 3.0])
        used = SparseWeightedHessianProvider(rows_function)
        used.matrix(point, [1.0, 2.0, 3.0, 4.0])
        with self.assertRaisesRegex(ValueError, "rows"):
            used.matrix(point, [1.0, 2.0, 3.0, 4.0, 5.0])


# ---------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------

BAND_SIZE = 30


def banded_system(x: Any) -> list[Any]:
    """Return the tridiagonal nonlinear system ``F(x) - F(x*)``."""
    return [a - b for a, b in zip(banded_residual(x), BAND_TARGET, strict=True)]


BAND_SOLUTION = [0.4 * math.sin(0.7 * i) for i in range(BAND_SIZE)]
BAND_TARGET = banded_residual(BAND_SOLUTION)
BAND_START = [v + 0.3 * math.cos(1.3 * i) for i, v in enumerate(BAND_SOLUTION)]

FIT_TIMES = [0.25 * k for k in range(12)]


def _fit_data(noise: float, seed: int) -> list[float]:
    """Return decay data ``2 exp(-0.7 t) + 0.5`` plus seeded uniform noise."""
    rng = random.Random(seed)
    return [
        2.0 * math.exp(-0.7 * t) + 0.5 + noise * rng.uniform(-1.0, 1.0)
        for t in FIT_TIMES
    ]


def _fit_residual(data: list[float]) -> Any:
    """Return the residual of the three-parameter decay model for the data."""

    def residual(p: Any) -> list[Any]:
        """Return model minus data."""
        return [
            p[0] * admath.exp(-p[1] * t) + p[2] - y
            for t, y in zip(FIT_TIMES, data, strict=True)
        ]

    return residual


FIT_START = [1.0, 1.0, 0.0]


class LeastSquaresTests(unittest.TestCase):
    """``sparse_least_squares`` against the matrix-free and dense solvers."""

    def _same_iterates(self, residual: Any, start: list[float]) -> Any:
        """Run both solvers and compare status, iterations and solution."""
        sparse = sparse_least_squares(residual, start)
        free = operator_least_squares(*derivative_product_callbacks(residual), start)
        self.assertEqual(sparse.solver.status, free.status)
        self.assertEqual(sparse.solver.iterations, free.iterations)
        self.assertEqual(sparse.solver.stop_reason, free.stop_reason)
        scale = max(1.0, max(abs(v) for v in free.x))
        # The products agree to rounding, so the iterates of a well-posed
        # problem agree to the conditioning of the damped step times eps.
        self.assertLess(_vgap(sparse.x, free.x) / scale, 1e-12)
        return sparse, free

    def test_banded_system_gives_the_matrix_free_iterates(self) -> None:
        """A unique-solution banded system: same status, iterations and ``x``."""
        sparse, _ = self._same_iterates(banded_system, BAND_START)
        self.assertTrue(sparse.converged)
        self.assertLess(_vgap(sparse.x, BAND_SOLUTION), 1e-6)

    def test_fit_with_zero_residual_gives_the_matrix_free_iterates(self) -> None:
        """Exact decay data: same iterates as the matrix-free run."""
        sparse, _ = self._same_iterates(_fit_residual(_fit_data(0.0, 1)), FIT_START)
        self.assertTrue(sparse.converged)
        self.assertLess(_vgap(sparse.x, [2.0, 0.7, 0.5]), 1e-6)

    def test_fit_with_nonzero_residual_gives_the_matrix_free_iterates(self) -> None:
        """Noisy decay data: same iterates as the matrix-free run."""
        sparse, _ = self._same_iterates(_fit_residual(_fit_data(0.05, 2)), FIT_START)
        self.assertTrue(sparse.converged)
        self.assertGreater(sparse.solver.residual_norm, 1e-3)

    def test_solution_agrees_with_dense_least_squares(self) -> None:
        """The minimizer of the noisy fit equals that of the dense solver."""
        residual = _fit_residual(_fit_data(0.05, 3))
        sparse = sparse_least_squares(residual, FIT_START)
        provider = SparseJacobianProvider(residual)
        dense = least_squares(provider.value, FIT_START, jacobian=provider.dense)
        self.assertTrue(dense.converged)
        self.assertTrue(sparse.converged)
        # Both stop on a gradient tolerance of the order 1e-8; the minimizer
        # moves by that gradient over the smallest eigenvalue of J'J, which is
        # of order one here, so 1e-6 bounds the distance of the two answers.
        self.assertLess(_vgap(sparse.x, dense.x), 1e-6)

    def test_options_are_passed_through(self) -> None:
        """``max_iterations=1`` stops unconverged and says why; unknown options fail."""
        result = sparse_least_squares(banded_system, BAND_START, max_iterations=1)
        self.assertFalse(result.converged)
        self.assertEqual(result.solver.status, "max_iterations")
        self.assertEqual(result.solver.stop_reason, "max_iterations")
        self.assertLessEqual(result.solver.attempts, 1)
        with self.assertRaisesRegex(TypeError, "no_such_option"):
            sparse_least_squares(banded_system, BAND_START, no_such_option=1)

    def test_economy_counts_on_the_banded_problem(self) -> None:
        """Sweeps are the colors of each assembled Jacobian and beat matrix-free."""
        records = []
        real = sd.sparse_jacobian

        def recording(*args: Any, **kwargs: Any) -> Any:
            """Call the library function and keep what it returned."""
            record = real(*args, **kwargs)
            records.append(record)
            return record

        with mock.patch.object(sd, "sparse_jacobian", recording):
            sparse = sparse_least_squares(banded_system, BAND_START)
        free = operator_least_squares(
            *derivative_product_callbacks(banded_system), BAND_START
        )
        colors = [r.forward_directions + r.reverse_sweeps for r in records]
        self.assertEqual(sparse.jacobian_evaluations, len(records))
        self.assertGreater(len(records), 1)
        self.assertEqual(sparse.derivative_sweeps, sum(colors))
        self.assertEqual(sparse.colors, colors[-1])
        self.assertEqual(set(colors), {3})
        self.assertEqual(sparse.detection_evaluations, 1)
        self.assertIs(sparse.value_dependent, False)
        free_sweeps = free.jvp_products + free.vjp_products
        self.assertLess(sparse.derivative_sweeps, free_sweeps)
        # Every product the solver asked for was made with the stored matrix.
        self.assertEqual(
            sparse.products, sparse.solver.jvp_products + sparse.solver.vjp_products
        )
        self.assertEqual(sparse.jacobian.shape, (BAND_SIZE, BAND_SIZE))
        self.assertLess(
            _gap(_dense(sparse.jacobian), banded_jacobian(sparse.x)), JACOBIAN_TOL
        )

    def test_pattern_is_passed_to_the_provider(self) -> None:
        """A supplied pattern with a missing entry makes the solver raise."""
        short = SparsityPattern.banded(BAND_SIZE, 0, 1)
        with self.assertRaisesRegex(ValueError, "lacks"):
            sparse_least_squares(banded_system, BAND_START, pattern=short)
        wide = SparsityPattern.banded(BAND_SIZE, 2, 2)
        result = sparse_least_squares(banded_system, BAND_START, pattern=wide)
        self.assertTrue(result.converged)

    def test_no_dense_matrix_is_formed(self) -> None:
        """The solve succeeds while ``CSRMatrix.to_dense`` raises."""
        forbidden = mock.patch.object(
            CSRMatrix, "to_dense", side_effect=AssertionError("dense matrix formed")
        )
        with forbidden as patched:
            with self.assertRaises(AssertionError):
                _dense(_one_by_one())  # the patch is effective
            patched.reset_mock()
            result = sparse_least_squares(banded_system, BAND_START)
            self.assertTrue(result.converged)
            patched.assert_not_called()


def _one_by_one() -> CSRMatrix:
    """Return a 1 x 1 sparse matrix."""
    return from_triplets((1, 1), [(0, 0, 1.0)])


# ---------------------------------------------------------------------------
# Interior-point problems declared by functions and by hand
# ---------------------------------------------------------------------------

NIP = 12
EQ_AT = (0, 4, 8)
NL_AT = (0, 3, 6, 9)
START = [0.5 + 0.01 * i for i in range(NIP)]


def nonconvex_objective(x: Any) -> Any:
    """Return a quartic-quadratic objective with exponential chain coupling."""
    total = 0.0
    for i in range(NIP):
        total = total + (x[i] - 1.0) ** 4 + 0.5 * (x[i] - 0.2 * i / NIP) ** 2
    for i in range(NIP - 1):
        total = total + admath.exp(0.1 * x[i] * x[i + 1])
    return total


def nonconvex_gradient(x: Any) -> list[float]:
    """Return the hand-derived gradient of ``nonconvex_objective``."""
    g = [4.0 * (x[i] - 1.0) ** 3 + (x[i] - 0.2 * i / NIP) for i in range(NIP)]
    for i in range(NIP - 1):
        e = math.exp(0.1 * x[i] * x[i + 1])
        g[i] += 0.1 * x[i + 1] * e
        g[i + 1] += 0.1 * x[i] * e
    return g


def nonconvex_hessian(x: Any) -> CSRMatrix:
    """Return the hand-derived Hessian of ``nonconvex_objective``."""
    entries: dict[tuple[int, int], float] = {}
    for i in range(NIP):
        entries[(i, i)] = 12.0 * (x[i] - 1.0) ** 2 + 1.0
    for i in range(NIP - 1):
        e = math.exp(0.1 * x[i] * x[i + 1])
        entries[(i, i)] += 0.01 * x[i + 1] ** 2 * e
        entries[(i + 1, i + 1)] += 0.01 * x[i] ** 2 * e
        cross = 0.1 * e + 0.01 * x[i] * x[i + 1] * e
        entries[(i, i + 1)] = cross
        entries[(i + 1, i)] = cross
    return from_triplets(
        (NIP, NIP), [(r, c, v) for (r, c), v in sorted(entries.items())]
    )


def convex_objective(x: Any) -> Any:
    """Return a convex objective: quartic, quadratic and exponentials of differences."""
    total = 0.0
    for i in range(NIP):
        total = total + (x[i] - 1.0) ** 4 + 0.5 * (x[i] - 0.2 * i / NIP) ** 2
    for i in range(NIP - 1):
        total = total + admath.exp(0.1 * (x[i] - x[i + 1]))
    return total


def convex_gradient(x: Any) -> list[float]:
    """Return the hand-derived gradient of ``convex_objective``."""
    g = [4.0 * (x[i] - 1.0) ** 3 + (x[i] - 0.2 * i / NIP) for i in range(NIP)]
    for i in range(NIP - 1):
        e = math.exp(0.1 * (x[i] - x[i + 1]))
        g[i] += 0.1 * e
        g[i + 1] -= 0.1 * e
    return g


def convex_hessian(x: Any) -> CSRMatrix:
    """Return the hand-derived Hessian of ``convex_objective``."""
    entries: dict[tuple[int, int], float] = {}
    for i in range(NIP):
        entries[(i, i)] = 12.0 * (x[i] - 1.0) ** 2 + 1.0
    for i in range(NIP - 1):
        e = math.exp(0.1 * (x[i] - x[i + 1]))
        entries[(i, i)] += 0.01 * e
        entries[(i + 1, i + 1)] += 0.01 * e
        entries[(i, i + 1)] = -0.01 * e
        entries[(i + 1, i)] = -0.01 * e
    return from_triplets(
        (NIP, NIP), [(r, c, v) for (r, c), v in sorted(entries.items())]
    )


def nl_equality(x: Any) -> list[Any]:
    """Return ``x_i^2 + x_{i+1} - 1.2`` at the rows of ``EQ_AT``."""
    return [x[i] ** 2 + x[i + 1] - 1.2 for i in EQ_AT]


def nl_equality_jacobian(x: Any) -> CSRMatrix:
    """Return the hand-derived Jacobian of ``nl_equality``."""
    entries = []
    for k, i in enumerate(EQ_AT):
        entries += [(k, i, 2.0 * x[i]), (k, i + 1, 1.0)]
    return from_triplets((len(EQ_AT), NIP), entries)


def nl_equality_hessian(x: Any, w: Any) -> CSRMatrix:
    """Return the hand-derived weighted Hessian of ``nl_equality``."""
    return from_triplets((NIP, NIP), [(i, i, 2.0 * w[k]) for k, i in enumerate(EQ_AT)])


def lin_equality(x: Any) -> list[Any]:
    """Return the affine rows ``x_i + x_{i+1} - 1`` at the rows of ``EQ_AT``."""
    return [x[i] + x[i + 1] - 1.0 for i in EQ_AT]


def lin_equality_jacobian(x: Any) -> CSRMatrix:
    """Return the Jacobian of ``lin_equality``."""
    entries = []
    for k, i in enumerate(EQ_AT):
        entries += [(k, i, 1.0), (k, i + 1, 1.0)]
    return from_triplets((len(EQ_AT), NIP), entries)


def nl_inequality(x: Any) -> list[Any]:
    """Return ``x_i^2 + x_{i+1}^2 - 2`` at the rows of ``NL_AT``."""
    return [x[i] ** 2 + x[i + 1] ** 2 - 2.0 for i in NL_AT]


def nl_inequality_jacobian(x: Any) -> CSRMatrix:
    """Return the hand-derived Jacobian of ``nl_inequality``."""
    entries = []
    for k, i in enumerate(NL_AT):
        entries += [(k, i, 2.0 * x[i]), (k, i + 1, 2.0 * x[i + 1])]
    return from_triplets((len(NL_AT), NIP), entries)


def nl_inequality_hessian(x: Any, w: Any) -> CSRMatrix:
    """Return the hand-derived weighted Hessian of ``nl_inequality``."""
    entries = []
    for k, i in enumerate(NL_AT):
        entries += [(i, i, 2.0 * w[k]), (i + 1, i + 1, 2.0 * w[k])]
    return from_triplets((NIP, NIP), entries)


def lin_inequality(x: Any) -> list[Any]:
    """Return the affine rows ``x_i - x_{i+1} - 1/2``."""
    return [x[i] - x[i + 1] - 0.5 for i in range(NIP - 1)]


def lin_inequality_jacobian(x: Any) -> CSRMatrix:
    """Return the Jacobian of ``lin_inequality``."""
    entries = []
    for i in range(NIP - 1):
        entries += [(i, i, 1.0), (i, i + 1, -1.0)]
    return from_triplets((NIP - 1, NIP), entries)


def _block(
    kind: str,
    function: Any,
    jacobian: Any,
    hessian: Any,
    rows: int,
    linear: bool = False,
) -> SparseConstraintBlock:
    """Return a hand-written constraint block."""
    return SparseConstraintBlock(
        kind=kind,
        size=rows,
        value=function,
        jacobian=jacobian,
        hessian=hessian,
        linear=linear,
    )


def _by_hand(
    objective: Any,
    gradient: Any,
    hessian: Any,
    equality: SparseConstraintBlock | None,
    inequality: SparseConstraintBlock | None,
    bounds: bool,
    convex: bool = False,
) -> SparseNonlinearProblem:
    """Return a problem declared with hand-written derivatives."""
    return SparseNonlinearProblem(
        dimension=NIP,
        objective=lambda x: float(objective(x)),
        gradient=gradient,
        hessian=hessian,
        equality=equality,
        inequality=inequality,
        lower=[-2.0] * NIP if bounds else None,
        upper=[3.0] * NIP if bounds else None,
        convex=convex,
    )


class InteriorPointProblemTests(unittest.TestCase):
    """Problems declared by functions against the same ones declared by hand."""

    def _compare(
        self,
        declared: Any,
        manual: SparseNonlinearProblem,
        route: str = "sparse_ldl",
    ) -> tuple[Any, Any]:
        """Solve both and compare status, iterations, point, multipliers, value."""
        result = minimize_interior_point_sparse(declared.problem, START, route=route)
        reference = minimize_interior_point_sparse(manual, START, route=route)
        self.assertEqual(reference.status, "converged")
        self.assertEqual(result.status, reference.status)
        self.assertEqual(result.iterations, reference.iterations)
        # Both routes see the same derivatives up to rounding of a few ulp; the
        # iteration is a smooth function of them away from the active set
        # changes, so the final values agree to far below 1e-10.
        self.assertLess(_vgap(result.x, reference.x), 1e-10)
        self.assertLess(abs(result.value - reference.value), 1e-10)
        self.assertEqual(
            len(result.equality_multipliers), len(reference.equality_multipliers)
        )
        for name in ("equality_multipliers", "inequality_multipliers"):
            mine, theirs = getattr(result, name), getattr(reference, name)
            self.assertEqual(len(mine), len(theirs))
            if mine:
                self.assertLess(_vgap(mine, theirs), 1e-10, name)
        return result, reference

    def test_equality_only(self) -> None:
        """A nonlinear equality block alone matches the hand-written problem."""
        declared = sparse_derivative_problem(
            nonconvex_objective, START, equality=nl_equality
        )
        manual = _by_hand(
            nonconvex_objective,
            nonconvex_gradient,
            nonconvex_hessian,
            _block(
                "equality",
                nl_equality,
                nl_equality_jacobian,
                nl_equality_hessian,
                len(EQ_AT),
            ),
            None,
            bounds=False,
        )
        self._compare(declared, manual)
        self.assertEqual(declared.problem.equality.size, len(EQ_AT))
        self.assertIsNone(declared.problem.inequality)
        self.assertIsNone(declared.inequality_jacobian)
        self.assertIsNone(declared.inequality_hessian)
        self.assertEqual(declared.problem.dimension, NIP)

    def test_inequality_only(self) -> None:
        """A nonlinear inequality block alone matches the hand-written problem."""
        declared = sparse_derivative_problem(
            nonconvex_objective, START, inequality=nl_inequality
        )
        manual = _by_hand(
            nonconvex_objective,
            nonconvex_gradient,
            nonconvex_hessian,
            None,
            _block(
                "inequality",
                nl_inequality,
                nl_inequality_jacobian,
                nl_inequality_hessian,
                len(NL_AT),
            ),
            bounds=False,
        )
        self._compare(declared, manual)
        self.assertEqual(declared.problem.inequality.size, len(NL_AT))
        self.assertIsNone(declared.problem.equality)
        self.assertIsNone(declared.equality_jacobian)

    def test_both_blocks_with_bounds(self) -> None:
        """Equality, inequality and bounds together match the hand-written problem."""
        declared = sparse_derivative_problem(
            nonconvex_objective,
            START,
            equality=nl_equality,
            inequality=nl_inequality,
            lower=[-2.0] * NIP,
            upper=[3.0] * NIP,
        )
        manual = _by_hand(
            nonconvex_objective,
            nonconvex_gradient,
            nonconvex_hessian,
            _block(
                "equality",
                nl_equality,
                nl_equality_jacobian,
                nl_equality_hessian,
                len(EQ_AT),
            ),
            _block(
                "inequality",
                nl_inequality,
                nl_inequality_jacobian,
                nl_inequality_hessian,
                len(NL_AT),
            ),
            bounds=True,
        )
        result, _ = self._compare(declared, manual)
        # The two blocks are different functions: swapping them would change
        # the number of multipliers of each kind.
        self.assertEqual(len(result.equality_multipliers), len(EQ_AT))
        self.assertEqual(len(result.inequality_multipliers), len(NL_AT))
        self.assertEqual(declared.problem.equality.kind, "equality")
        self.assertEqual(declared.problem.inequality.kind, "inequality")
        for row, value in zip(
            declared.problem.equality.value(result.x),
            nl_equality(result.x),
            strict=True,
        ):
            self.assertEqual(row, value)
        for row, value in zip(
            declared.problem.inequality.value(result.x),
            nl_inequality(result.x),
            strict=True,
        ):
            self.assertEqual(row, value)

    def test_linear_equality_has_no_hessian_block(self) -> None:
        """``linear_equality=True`` gives a linear block without a weighted Hessian."""
        declared = sparse_derivative_problem(
            nonconvex_objective,
            START,
            equality=lin_equality,
            linear_equality=True,
            inequality=lin_inequality,
            linear_inequality=True,
        )
        self.assertIsNone(declared.problem.equality.hessian)
        self.assertTrue(declared.problem.equality.linear)
        self.assertIsNone(declared.equality_hessian)
        self.assertIsNone(declared.problem.inequality.hessian)
        self.assertTrue(declared.problem.inequality.linear)
        self.assertIsNone(declared.inequality_hessian)
        manual = _by_hand(
            nonconvex_objective,
            nonconvex_gradient,
            nonconvex_hessian,
            _block(
                "equality",
                lin_equality,
                lin_equality_jacobian,
                None,
                len(EQ_AT),
                linear=True,
            ),
            _block(
                "inequality",
                lin_inequality,
                lin_inequality_jacobian,
                None,
                NIP - 1,
                linear=True,
            ),
            bounds=False,
        )
        self._compare(declared, manual)
        # Nonlinear declarations do build the provider and the callback.
        nonlinear = sparse_derivative_problem(
            nonconvex_objective, START, equality=nl_equality
        )
        self.assertIsNotNone(nonlinear.equality_hessian)
        self.assertIsNotNone(nonlinear.problem.equality.hessian)
        self.assertFalse(nonlinear.problem.equality.linear)

    def test_matrix_free_route_with_a_convex_declaration(self) -> None:
        """``route="matrix_free"`` accepts ``convex=True`` and matches the hand run."""
        declared = sparse_derivative_problem(
            convex_objective,
            START,
            inequality=lin_inequality,
            linear_inequality=True,
            convex=True,
        )
        manual = _by_hand(
            convex_objective,
            convex_gradient,
            convex_hessian,
            None,
            _block(
                "inequality",
                lin_inequality,
                lin_inequality_jacobian,
                None,
                NIP - 1,
                linear=True,
            ),
            bounds=False,
            convex=True,
        )
        self.assertTrue(declared.problem.convex)
        result, _ = self._compare(declared, manual, route="matrix_free")
        self.assertEqual(result.route, "matrix_free")

    def test_counters_of_the_problem_are_those_of_the_providers(self) -> None:
        """Sweeps and detections add up over the providers and are small."""
        declared = sparse_derivative_problem(
            nonconvex_objective,
            START,
            equality=nl_equality,
            inequality=nl_inequality,
        )
        before = (declared.derivative_sweeps(), declared.detection_evaluations())
        self.assertEqual(before, (0, 0))
        result = minimize_interior_point_sparse(declared.problem, START)
        self.assertEqual(result.status, "converged")
        hess = declared.hessian
        ej, ij = declared.equality_jacobian, declared.inequality_jacobian
        ew, iw = declared.equality_hessian, declared.inequality_hessian
        self.assertEqual(
            declared.derivative_sweeps(),
            hess.directions
            + ej.derivative_sweeps
            + ij.derivative_sweeps
            + ew.directions
            + iw.directions,
        )
        self.assertEqual(
            declared.detection_evaluations(),
            sum(p.detection_evaluations for p in (hess, ej, ij, ew, iw)),
        )
        # Every function is branch free: one detection each.
        self.assertEqual(declared.detection_evaluations(), 5)
        for provider in (hess, ej, ij, ew, iw):
            self.assertEqual(provider.detection_evaluations, 1)
        # Each provider assembled at least once, and a Hessian of this chain
        # needs far fewer tangents than there are variables.
        self.assertGreater(hess.hessian_evaluations, 1)
        self.assertLess(hess.directions / hess.hessian_evaluations, NIP / 2)
        self.assertGreater(ej.jacobian_evaluations, 0)
        self.assertGreater(ij.jacobian_evaluations, 0)

    def test_no_dense_matrix_is_formed_by_the_interior_point_run(self) -> None:
        """The run succeeds while ``CSRMatrix.to_dense`` raises."""
        declared = sparse_derivative_problem(
            nonconvex_objective,
            START,
            equality=nl_equality,
            inequality=nl_inequality,
        )
        with mock.patch.object(
            CSRMatrix, "to_dense", side_effect=AssertionError("dense matrix formed")
        ) as patched:
            result = minimize_interior_point_sparse(declared.problem, START)
            self.assertEqual(result.status, "converged")
            patched.assert_not_called()

    def test_options_reach_the_problem(self) -> None:
        """Bounds, ``name`` and ``max_evaluations`` are stored in the problem."""
        declared = sparse_derivative_problem(
            nonconvex_objective,
            START,
            lower=[-2.0] * NIP,
            upper=[3.0] * NIP,
            max_evaluations=77,
            name="chain",
        )
        problem = declared.problem
        self.assertEqual(problem.name, "chain")
        self.assertEqual(problem.max_evaluations, 77)
        self.assertEqual(tuple(problem.lower), (-2.0,) * NIP)
        self.assertEqual(tuple(problem.upper), (3.0,) * NIP)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class ValidationTests(unittest.TestCase):
    """Bad arguments raise the right exception and name the argument."""

    def test_non_callable_functions(self) -> None:
        """A non-callable function raises ``TypeError`` naming it."""
        with self.assertRaisesRegex(TypeError, "function"):
            SparseJacobianProvider(3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "function"):
            SparseHessianProvider("f")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "function"):
            SparseWeightedHessianProvider(None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "objective"):
            sparse_derivative_problem(3, START)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "equality"):
            sparse_derivative_problem(
                nonconvex_objective,
                START,
                equality=3,  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(TypeError, "inequality"):
            sparse_derivative_problem(
                nonconvex_objective,
                START,
                inequality=3,  # type: ignore[arg-type]
            )

    def test_non_callable_residual_names_the_residual(self) -> None:
        """``sparse_least_squares(3, ...)`` raises ``TypeError`` naming ``residual``."""
        with self.assertRaisesRegex(TypeError, "residual"):
            sparse_least_squares(3, [0.0])  # type: ignore[arg-type]

    def test_pattern_must_be_a_sparsity_pattern(self) -> None:
        """A pattern of another type raises ``TypeError`` naming ``pattern``."""
        with self.assertRaisesRegex(TypeError, "pattern"):
            SparseJacobianProvider(tall_residual, pattern=[[1]])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "pattern"):
            SparseHessianProvider(chain_objective, pattern="band")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "pattern"):
            sparse_least_squares(
                banded_system,
                BAND_START,
                pattern=[[1]],  # type: ignore[arg-type]
            )

    def _bad_points(self) -> list[tuple[Any, type, str]]:
        """Return ``(x, exception, text of the message)`` for bad points."""
        return [
            (3.0, TypeError, "x must be a sequence"),
            ("abc", TypeError, "x must be a sequence"),
            (b"ab", TypeError, "x must be a sequence"),
            ((1.0 for _ in range(2)), TypeError, "x must be a sequence"),
            ([], ValueError, "x must not be empty"),
            ([0.1, True], TypeError, r"x\[1\] must be a real number"),
            ([0.1, "1"], TypeError, r"x\[1\] must be a real number"),
            ([0.1, math.nan], ValueError, r"x\[1\] must be finite"),
            ([math.inf, 0.1], ValueError, r"x\[0\] must be finite"),
            ([0.1, -math.inf], ValueError, r"x\[1\] must be finite"),
        ]

    def test_bad_points_are_refused_by_every_provider(self) -> None:
        """Each bad point raises the documented exception naming ``x``."""
        calls = {
            "jacobian.evaluate": SparseJacobianProvider(tall_residual).evaluate,
            "jacobian.jvp": lambda x: SparseJacobianProvider(tall_residual).jvp(
                x, [1.0, 1.0, 1.0]
            ),
            "jacobian.value": SparseJacobianProvider(tall_residual).value,
            "hessian.evaluate": SparseHessianProvider(chain_objective).evaluate,
            "weighted.evaluate": lambda x: SparseWeightedHessianProvider(
                rows_function
            ).evaluate(x, [1.0] * 4),
        }
        for label, call in calls.items():
            for point, error, text in self._bad_points():
                with self.subTest(call=label, point=repr(point)):
                    with self.assertRaisesRegex(error, text):
                        call(point)

    def test_bad_weights_are_refused(self) -> None:
        """Bad weights raise the documented exception naming ``weights``."""
        provider = SparseWeightedHessianProvider(rows_function)
        point = [0.3, -0.4, 0.5, 0.7, -0.2, 0.6]
        with self.assertRaisesRegex(TypeError, "weights must be a sequence"):
            provider.evaluate(point, 2.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "weights must not be empty"):
            provider.evaluate(point, [])
        with self.assertRaisesRegex(TypeError, r"weights\[1\] must be a real"):
            provider.evaluate(point, [1.0, True, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, r"weights\[2\] must be finite"):
            provider.evaluate(point, [1.0, 1.0, math.nan, 1.0])

    def test_bad_start_of_the_problem_is_refused(self) -> None:
        """Each bad start raises the documented exception naming ``start``."""
        for point, error, text in self._bad_points():
            with self.subTest(point=repr(point)):
                with self.assertRaisesRegex(error, text.replace("x", "start", 1)):
                    sparse_derivative_problem(nonconvex_objective, point)

    def test_bad_initial_point_of_least_squares_is_refused(self) -> None:
        """Bad starting points of ``sparse_least_squares`` raise and name ``x0``."""
        for point, error, _ in self._bad_points():
            with self.subTest(point=repr(point)):
                with self.assertRaisesRegex(error, "x0"):
                    sparse_least_squares(tall_residual, point)

    def test_constraint_function_without_rows_is_refused(self) -> None:
        """A constraint function returning an empty list raises ``ValueError``."""
        with self.assertRaisesRegex(ValueError, "equality must return at least one"):
            sparse_derivative_problem(nonconvex_objective, START, equality=lambda x: [])
        with self.assertRaisesRegex(ValueError, "inequality must return at least one"):
            sparse_derivative_problem(
                nonconvex_objective, START, inequality=lambda x: []
            )

    def test_constraint_function_returning_a_non_sequence_is_refused(self) -> None:
        """A constraint returning a number or a string raises ``TypeError``."""
        for bad in (1.0, "ab"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(TypeError, "equality must return a seq"):
                    sparse_derivative_problem(
                        nonconvex_objective, START, equality=lambda x, b=bad: b
                    )

    def test_value_of_a_non_sequence_function_is_refused(self) -> None:
        """``value`` of a function returning a number raises ``TypeError``."""
        provider = SparseJacobianProvider(lambda x: 1.0)  # type: ignore[arg-type,return-value]
        with self.assertRaisesRegex(TypeError, "function must return a sequence"):
            provider.value([0.5])
        string_provider = SparseJacobianProvider(lambda x: "ab")  # type: ignore[arg-type,return-value]
        with self.assertRaisesRegex(TypeError, "function must return a sequence"):
            string_provider.value([0.5])


# ---------------------------------------------------------------------------
# Exports
# ---------------------------------------------------------------------------


class ExportTests(unittest.TestCase):
    """The public names are exported by the package."""

    def test_names_are_exported_from_the_optimize_package(self) -> None:
        """All seven names are in ``__all__`` and are the module's objects."""
        names = [
            "SparseDerivativeProblem",
            "SparseHessianProvider",
            "SparseJacobianProvider",
            "SparseLeastSquaresResult",
            "SparseWeightedHessianProvider",
            "sparse_derivative_problem",
            "sparse_least_squares",
        ]
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, opt.__all__)
                self.assertIs(getattr(opt, name), getattr(sd, name))
                self.assertIn(name, sd.__all__)


if __name__ == "__main__":
    unittest.main()
