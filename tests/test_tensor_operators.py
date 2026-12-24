"""Matrices and truncations in train form against complete matrices and tables."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest
import warnings

from uncertis.numerics.linalg import adjoint_test, conjugate_gradient, use_backend
from uncertis.numerics.tensor import (
    TensorMatrix,
    TensorRankWarning,
    TensorTrain,
    train_decomposition,
)
from uncertis.numerics.tensor._kernels import Dense, PythonKernels

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def random_train(rng, shape, rank, scale=1.0) -> TensorTrain:
    """Return a train with normal entries in its cores."""
    ranks = [1, *(rng.randint(1, rank) for _ in shape[1:]), 1]
    return TensorTrain(
        [
            [
                [
                    [
                        rng.gauss(0, 1) * (scale if k == 0 else 1.0)
                        for _ in range(ranks[k + 1])
                    ]
                    for _ in range(ranks[k])
                ]
                for _ in range(n)
            ]
            for k, n in enumerate(shape)
        ]
    )


def random_matrix(rng, rows, columns, rank, scale=1.0) -> TensorMatrix:
    """Return a matrix in train form in which many entries of the cores are zero."""
    ranks = [1, *(rng.randint(1, rank) for _ in rows[1:]), 1]
    return TensorMatrix(
        [
            [
                [
                    [
                        [
                            (rng.gauss(0, 1) if rng.random() < 0.6 else 0.0)
                            * (scale if k == 0 else 1.0)
                            for _ in range(ranks[k + 1])
                        ]
                        for _ in range(ranks[k])
                    ]
                    for _ in range(columns[k])
                ]
                for _ in range(rows[k])
            ]
            for k in range(len(rows))
        ]
    )


def entries(train) -> list[float]:
    """Return all entries by multiplying the cores out, without library code."""
    found = []
    for index in itertools.product(*map(range, train.shape)):
        row = [1.0]
        for core, i in zip(train.cores, index, strict=True):
            row = [
                math.fsum(p * m[a] for a, p in zip(range(len(row)), row, strict=True))
                for m in zip(*core[i], strict=True)
            ]
        found.append(row[0])
    return found


def dense(matrix) -> list[list[float]]:
    """Return the complete matrix by multiplying the cores out."""
    found = []
    for rows in itertools.product(*map(range, matrix.row_shape)):
        line = []
        for columns in itertools.product(*map(range, matrix.column_shape)):
            state = [1.0]
            for core, i, j in zip(matrix.cores, rows, columns, strict=True):
                state = [
                    math.fsum(p * v for p, v in zip(state, m, strict=True))
                    for m in zip(*core[i][j], strict=True)
                ]
            line.append(state[0])
        found.append(line)
    return found


def times(a, b) -> list[list[float]]:
    """Return the product of two complete matrices."""
    return [
        [
            math.fsum(p * q for p, q in zip(row, c, strict=True))
            for c in zip(*b, strict=True)
        ]
        for row in a
    ]


def kron(a, b) -> list[list[float]]:
    """Return the Kronecker product of two complete matrices."""
    return [[x * y for x in row for y in line] for row in a for line in b]


def distance(a, b) -> float:
    """Return the distance of two lists or matrices relative to the second one."""
    flat = [
        [v for row in m for v in row] if isinstance(m[0], (list, tuple)) else list(m)
        for m in (a, b)
    ]
    size = math.hypot(*flat[1])
    gap = math.hypot(*(p - q for p, q in zip(*flat, strict=True)))
    return gap / size if size else gap


class TruncationTests(unittest.TestCase):
    """What a truncation costs, and that it is said."""

    def test_the_reported_error_is_the_true_one(self) -> None:
        """The error from the dropped values equals the distance to the table."""
        rng = random.Random(1)
        for backend, scale in itertools.product(BACKENDS, (1e-290, 1e-170, 1, 1e200)):
            with use_backend(backend):
                for _ in range(12):
                    shape = [rng.randint(1, 4) for _ in range(rng.randint(1, 4))]
                    train = random_train(rng, shape, 5, scale)
                    full = entries(train)
                    size = math.hypot(*full)
                    self.assertAlmostEqual(train.norm / size, 1.0, delta=1e-13)
                    for tolerance, limit in ((0.3, None), (1e-3, None), (0.0, 2)):
                        report = train.truncated(tolerance, limit)
                        gap = distance(entries(report.train), full)
                        self.assertAlmostEqual(report.relative_error, gap, delta=1e-13)
                        self.assertAlmostEqual(report.norm / size, 1.0, delta=1e-13)
                        if limit is None:
                            self.assertTrue(report.met)
                            self.assertLessEqual(gap, tolerance + 1e-13)

    def test_tables_of_every_scale_are_decomposed(self) -> None:
        """Squares of the entries neither vanish nor overflow."""
        for scale in (1e-300, 1e-200, 1.0, 1e160, 1e300):
            table = [
                [[scale / (1 + i + j * k) for k in range(4)] for j in range(3)]
                for i in range(3)
            ]
            train = TensorTrain.from_array(table)
            flat = [v for part in table for row in part for v in row]
            self.assertLess(distance(entries(train), flat), 1e-14)
            self.assertLess(distance(entries((train + train).round()), flat), 1.1)
            self.assertAlmostEqual(train.norm / math.hypot(*flat), 1.0, delta=1e-14)

    def test_a_rank_limit_that_breaks_the_tolerance_is_reported(self) -> None:
        """The report, the bonds and the warning; no warning without a tolerance."""
        rng = random.Random(3)
        train = random_train(rng, (4, 4, 4, 4), 4) + random_train(rng, (4, 4, 4, 4), 4)
        report = train.truncated(1e-8, 1)
        self.assertFalse(report.met)
        self.assertEqual(report.limited, (0, 1, 2))
        self.assertGreater(report.relative_error, 1e-3)
        with self.assertWarns(TensorRankWarning):
            train.round(1e-8, 1)
        with self.assertWarns(TensorRankWarning):
            TensorTrain.from_array(train.to_array(), max_rank=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fixed = train.round(None, 2)
            self.assertLessEqual(max(fixed.ranks), 2)
            train.round(1e-8, 64)
        self.assertTrue(train.truncated(None, 1).met)

    def test_the_whole_budget_is_available(self) -> None:
        """What one bond does not need goes to the others.

        The table has a dropped part at the last bond only. An equal share for every
        bond would have to keep it.
        """
        one = [1.0, 0.0]
        big = TensorTrain.from_vectors([one] * 4)
        small = TensorTrain.from_vectors([one, one, [0.0, 0.9e-3], [0.0, 1.0]])
        report = (big + small).truncated(1e-3)
        self.assertEqual(report.train.ranks, (1, 1, 1))
        self.assertAlmostEqual(report.relative_error, 0.9e-3, delta=1e-8)

    def test_gaps_show_where_a_truncation_is_not_unique(self) -> None:
        """Two equal singular values, of which one is dropped, have no gap."""
        table = [[1.0, 0.0], [0.0, 1.0]]
        report = train_decomposition(table, tolerance=None, max_rank=1)
        self.assertAlmostEqual(report.gaps[0], 0.0, delta=1e-12)
        self.assertAlmostEqual(report.relative_error, math.sqrt(0.5), delta=1e-14)
        self.assertEqual(train_decomposition(table).gaps, (1.0,))

    def test_other_orders_of_the_indices(self) -> None:
        """The permuted train equals the transposed table; the error is a bound."""
        rng = random.Random(4)
        for backend in BACKENDS:
            with use_backend(backend):
                for _ in range(25):
                    shape = [rng.randint(1, 4) for _ in range(rng.randint(1, 5))]
                    train = random_train(rng, shape, 3)
                    order = list(range(len(shape)))
                    rng.shuffle(order)
                    report = train.permuted(order, rng.choice((1e-13, 0.1)))
                    exact = [
                        train[[index[order.index(k)] for k in range(len(shape))]]
                        for index in itertools.product(
                            *(range(shape[k]) for k in order)
                        )
                    ]
                    self.assertEqual(report.train.shape, tuple(shape[k] for k in order))
                    gap = distance(entries(report.train), exact)
                    self.assertLessEqual(gap, report.relative_error + 1e-13)
        with self.assertRaises(ValueError):
            train.permuted([0] * len(shape) + [1])

    def test_an_order_can_make_the_ranks_small(self) -> None:
        """Two pairs of equal indices: far apart the rank is their length."""
        n = 4
        table = [
            [
                [[float(i == k and j == m) for m in range(n)] for k in range(n)]
                for j in range(n)
            ]
            for i in range(n)
        ]
        train = TensorTrain.from_array(table)
        self.assertEqual(train.ranks, (4, 16, 4))
        self.assertEqual(train.permuted([0, 2, 1, 3]).train.ranks, (4, 1, 4))

    def test_partial_sums_and_outer_products(self) -> None:
        """Summing some indices against vectors, and joining two tables."""
        rng = random.Random(5)
        train = random_train(rng, (3, 2, 4, 2), 3)
        first, last = [0.5, -1.0, 2.0], [1.0, 3.0]
        short = train.summed({0: first, 3: last})
        for j, k in itertools.product(range(2), range(4)):
            exact = math.fsum(
                first[i] * last[m] * train[(i, j, k, m)]
                for i in range(3)
                for m in range(2)
            )
            self.assertAlmostEqual(short[(j, k)], exact, delta=1e-13)
        both = train.outer(short)
        self.assertAlmostEqual(
            both[(1, 0, 2, 1, 1, 3)], train[(1, 0, 2, 1)] * short[(1, 3)], delta=1e-13
        )
        for bad in ({4: [1.0]}, {0: [1.0]}, dict.fromkeys(range(4), [1.0, 1.0])):
            with self.assertRaises(ValueError):
                train.summed(bad)

    def test_wrong_options_are_refused(self) -> None:
        """Negative tolerances and ranks below one."""
        train = TensorTrain.from_vectors([[1.0, 2.0]] * 2)
        for options in ((-1.0, None), (math.nan, None), (0.1, 0)):
            with self.assertRaises(ValueError):
                train.truncated(*options)


class TruncatedProductTests(unittest.TestCase):
    """Products entry by entry whose ranks would be larger than the table."""

    def test_both_ways_to_the_product(self) -> None:
        """Ranks 1 to 9 against the products of all entries, at three scales."""
        rng = random.Random(91)
        shape = (3, 4, 3, 2)
        for backend in BACKENDS:
            for rank, scale in ((1, 1.0), (3, 1e-140), (9, 1e140), (9, 1.0)):
                first, second = (
                    random_train(rng, shape, rank).scaled(scale) for _ in range(2)
                )
                exact = [
                    a * b for a, b in zip(entries(first), entries(second), strict=True)
                ]
                size = math.hypot(*exact)
                with (
                    use_backend(backend),
                    self.subTest(backend, rank=rank, scale=scale),
                ):
                    for tolerance in (1e-13, 0.1):
                        found = first.product(second, tolerance=tolerance)
                        gap = math.dist(entries(found), exact) / size
                        self.assertLessEqual(gap, tolerance + 2e-14)
                        largest = [min(3, 24), min(12, 6), min(36, 2)]
                        for own, limit in zip(found.ranks, largest, strict=True):
                            self.assertLessEqual(own, limit)
        with self.assertRaises(ValueError):
            first.product(second, tolerance=-1.0)


class KernelTests(unittest.TestCase):
    """The decomposition below all truncations."""

    def test_matrices_with_a_small_numerical_rank(self) -> None:
        """Rounding errors are left out, everything else is exact.

        The matrices have 48 columns and between one and thirty singular values above
        the rounding errors.
        """
        kernels = PythonKernels()
        n = 48
        rng = random.Random(8)
        tables = {
            "logarithm": lambda i, j: math.log(1e-3 + (i + 1) * (j + 1) / n**2),
            "exponential": lambda i, j: math.exp(-i * j / n),
            "one": lambda i, j: (i + 1.0) * (j - 7.5),
            "random": lambda i, j: rng.gauss(0.0, 1.0),
            "small": lambda i, j: 1e-290 * rng.gauss(0.0, 1.0),
            "large": lambda i, j: 1e290 / (1 + i + j),
            "zero": lambda i, j: 0.0,
        }
        for name, entry in tables.items():
            for rows in (n, 9):
                a = Dense([entry(i, j) for i in range(rows) for j in range(n)], rows)
                size = max(map(abs, a.data)) or 1.0
                u, values, v = kernels.svd(a)
                with self.subTest(name=name, rows=rows):
                    self.assertEqual(list(values), sorted(values, reverse=True))
                    back = kernels.product(kernels.times_columns(u, values), v)
                    gap = max(
                        abs(x - y) for x, y in zip(a.data, back.data, strict=True)
                    )
                    self.assertLess(gap / size, 2e-14)
                    for basis in (u, kernels.turned(v)):
                        square = kernels.product(kernels.turned(basis), basis)
                        for i in range(square.rows):
                            for j in range(square.columns):
                                self.assertAlmostEqual(
                                    square.data[i * square.columns + j],
                                    float(i == j),
                                    12,
                                )
                    if name == "one":
                        self.assertEqual(len(values), 1)
                    if name in ("random", "small"):
                        self.assertEqual(len(values), rows)


class MatrixTests(unittest.TestCase):
    """The algebra of matrices in train form."""

    def test_the_algebra_agrees_with_complete_matrices(self) -> None:
        """Products, sums, transposition, traces and norms at several scales."""
        rng = random.Random(11)
        for backend, scale in itertools.product(BACKENDS, (1.0, 1e-120, 1e120)):
            with use_backend(backend):
                for _ in range(8):
                    d = rng.randint(1, 3)
                    m, n, p = ([rng.randint(1, 3) for _ in range(d)] for _ in range(3))
                    a, b = (
                        random_matrix(rng, m, n, 3, scale),
                        random_matrix(rng, n, p, 3),
                    )
                    c = random_matrix(rng, m, n, 2, scale)
                    x, y = random_train(rng, n, 3), random_train(rng, m, 3)
                    big, other = dense(a), dense(b)
                    column = [[v] for v in entries(x)]
                    image = [row[0] for row in times(big, column)]
                    size = math.hypot(*(v for row in big for v in row))
                    unit = size * x.norm or 1.0
                    for v, w in zip(entries(a @ x), image, strict=True):
                        self.assertAlmostEqual(v / unit, w / unit, delta=1e-14)
                    for v, w in zip(
                        (v for row in dense(a @ b) for v in row),
                        (v for row in times(big, other) for v in row),
                        strict=True,
                    ):
                        unit = size * b.frobenius_norm or 1.0
                        self.assertAlmostEqual(v / unit, w / unit, delta=1e-14)
                    self.assertEqual(
                        dense(a.transposed()), [list(r) for r in zip(*big, strict=True)]
                    )
                    total = [
                        [u + v for u, v in zip(r, s, strict=True)]
                        for r, s in zip(big, dense(c), strict=True)
                    ]
                    self.assertLess(distance(dense(a + c), total), 1e-12)
                    self.assertAlmostEqual(a.frobenius_norm, size, delta=1e-13 * size)
                    form = math.fsum(
                        u * v for u, v in zip(entries(y), image, strict=True)
                    )
                    unit = size * x.norm * y.norm or 1.0
                    self.assertAlmostEqual(
                        a.bilinear(y, x) / unit, form / unit, delta=1e-13
                    )
                    self.assertLess(distance(a.to_matrix(), big), 1e-14)

    def test_square_matrices(self) -> None:
        """Trace, diagonal, scalar product, identity and Kronecker product."""
        rng = random.Random(12)
        for _ in range(10):
            n = [rng.randint(1, 3) for _ in range(rng.randint(1, 2))]
            a, b = random_matrix(rng, n, n, 3), random_matrix(rng, n, n, 2)
            big, other = dense(a), dense(b)
            size = len(big)
            self.assertAlmostEqual(
                a.trace(), math.fsum(big[i][i] for i in range(size)), delta=1e-12
            )
            for v, w in zip(
                entries(a.diagonal_entries()),
                (big[i][i] for i in range(size)),
                strict=True,
            ):
                self.assertAlmostEqual(v, w, delta=1e-13)
            exact = math.fsum(
                p * q
                for r, s in zip(big, other, strict=True)
                for p, q in zip(r, s, strict=True)
            )
            self.assertAlmostEqual(a.inner(b), exact, delta=1e-12)
            self.assertLess(distance(dense(a.kronecker(b)), kron(big, other)), 1e-12)
            unit = dense(TensorMatrix.identity(n))
            self.assertEqual(
                unit, [[float(i == j) for j in range(size)] for i in range(size)]
            )
            x = random_train(rng, n, 2)
            product = entries(TensorMatrix.diagonal(x) @ x)
            for v, w in zip(product, entries(x), strict=True):
                self.assertAlmostEqual(v, w * w, delta=1e-12)

    def test_a_kronecker_sum_is_the_sum_of_its_parts(self) -> None:
        """With and without mass matrices, against the definition."""
        parts = [
            [[2.0, -1.0], [-1.0, 2.0]],
            [[3.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 3.0]],
            [[5.0]],
        ]
        masses = [
            [[2.0, 0.5], [0.5, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]],
            [[4.0]],
        ]
        for others in (None, masses):
            units = others or [
                [[float(i == j) for j in range(len(a))] for i in range(len(a))]
                for a in parts
            ]
            total = [[0.0] * 6 for _ in range(6)]
            for k in range(3):
                own = [parts[m] if m == k else units[m] for m in range(3)]
                term = kron(kron(own[0], own[1]), own[2])
                total = [
                    [u + v for u, v in zip(r, s, strict=True)]
                    for r, s in zip(total, term, strict=True)
                ]
            found = TensorMatrix.kronecker_sum(parts, others)
            self.assertEqual(dense(found), total)
            self.assertEqual(found.ranks, (2, 2))
            self.assertTrue(found.is_symmetric())
        one = TensorMatrix.kronecker_sum(parts[:1])
        self.assertEqual(dense(one), parts[0])

    def test_sums_of_products_and_complete_matrices(self) -> None:
        """Terms with identities, rounding, and the way back from a matrix."""
        a, b = [[1.0, 2.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]]
        both = TensorMatrix.sum_of_products([[a, None], [None, b], [a, None]], (2, 2))
        self.assertEqual(both.ranks, (3,))
        unit = [[1.0, 0.0], [0.0, 1.0]]
        exact = [
            [2.0 * u + v for u, v in zip(r, s, strict=True)]
            for r, s in zip(kron(a, unit), kron(unit, b), strict=True)
        ]
        self.assertEqual(dense(both), exact)
        short = both.round()
        self.assertEqual(short.ranks, (2,))
        self.assertLess(distance(dense(short), exact), 1e-14)
        again = TensorMatrix.from_matrix(exact, (2, 2), (2, 2))
        self.assertEqual(again.ranks, (2,))
        self.assertLess(distance(dense(again), exact), 1e-14)
        moved, report = both.permuted([1, 0])
        self.assertLess(report.relative_error, 1e-12)
        swapped = [
            [2.0 * u + v for u, v in zip(r, s, strict=True)]
            for r, s in zip(kron(unit, a), kron(b, unit), strict=True)
        ]
        self.assertLess(distance(dense(moved), swapped), 1e-13)

    def test_bounds_of_the_spectral_norm(self) -> None:
        """Exact for products and Laplace operators, bounds for random matrices."""
        n = 9
        laplace = [
            [2.0 if i == j else -1.0 if abs(i - j) == 1 else 0.0 for j in range(n)]
            for i in range(n)
        ]
        top = 2.0 + 2.0 * math.cos(math.pi / (n + 1))
        low, high = TensorMatrix.kronecker_sum([laplace] * 7).norm_bounds()
        self.assertAlmostEqual(low / (7 * top), 1.0, delta=1e-10)
        self.assertAlmostEqual(high / (7 * top), 1.0, delta=1e-12)
        low, high = TensorMatrix.kronecker_product([laplace] * 7).norm_bounds()
        self.assertAlmostEqual(low / top**7, 1.0, delta=1e-10)
        self.assertAlmostEqual(high / top**7, 1.0, delta=1e-12)
        rng = random.Random(13)
        for _ in range(20):
            m, k = (
                [rng.randint(1, 3) for _ in range(2)],
                [rng.randint(1, 3) for _ in range(2)],
            )
            a = random_matrix(rng, m, k, 3)
            low, high = a.norm_bounds()
            true = largest_singular_value(dense(a))
            self.assertLessEqual(low, true * (1 + 1e-9))
            self.assertGreaterEqual(high, true * (1 - 1e-9))

    def test_the_map_of_complete_vectors(self) -> None:
        """The operator fits the Krylov methods of the linear algebra package."""
        rng = random.Random(14)
        a = random_matrix(rng, (3, 2, 2), (2, 2, 3), 3)
        operator = a.as_operator()
        self.assertEqual(operator.shape, (12, 12))
        x, y = (tuple(rng.gauss(0, 1) for _ in range(12)) for _ in range(2))
        self.assertTrue(adjoint_test(operator, x, y).passed)
        exact = [row[0] for row in times(dense(a), [[v] for v in x])]
        self.assertLess(distance(operator.matvec(x), exact), 1e-13)
        parts = [[[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 4.0]]] * 3
        laplace = TensorMatrix.kronecker_sum(parts).as_operator()
        solution = conjugate_gradient(laplace, (1.0,) * 27, tolerance=1e-12)
        back = laplace.matvec(solution.solution)
        self.assertLess(max(abs(v - 1.0) for v in back), 1e-9)

    def test_shapes_that_do_not_fit_are_refused(self) -> None:
        """Constructors and products."""
        a = TensorMatrix.kronecker_product([[[1.0, 2.0]], [[1.0], [1.0]]])
        with self.assertRaises(ValueError):
            a @ TensorTrain.from_vectors([[1.0], [1.0]])
        with self.assertRaises(ValueError):
            a @ a
        for call in (a.trace, a.diagonal_entries):
            with self.assertRaises(ValueError):
                call()
        with self.assertRaises(ValueError):
            a + a.transposed()
        self.assertFalse(a.is_symmetric())
        for cores in ([], [[[[[1.0, 1.0]]]]], [[[[[1.0]]], [[[1.0]], [[1.0]]]]]):
            with self.assertRaises(ValueError):
                TensorMatrix(cores)
        with self.assertRaises(ValueError):
            TensorMatrix.identity([0])
        with self.assertRaises(ValueError):
            TensorMatrix.from_matrix([[1.0]], (1, 2), (1, 1))
        with self.assertRaises(ValueError):
            TensorMatrix.sum_of_products([], (2,))


def largest_singular_value(a) -> float:
    """Return the spectral norm by many steps of the power method."""
    square = times([list(c) for c in zip(*a, strict=True)], a)
    x = [[1.0 + 0.1 * k] for k in range(len(square))]
    value = 0.0
    for _ in range(3000):
        y = times(square, x)
        size = math.hypot(*(v[0] for v in y))
        if not size:
            return 0.0
        value, x = size / math.hypot(*(v[0] for v in x)), [[v[0] / size] for v in y]
    return math.sqrt(value)


if __name__ == "__main__":
    unittest.main()
