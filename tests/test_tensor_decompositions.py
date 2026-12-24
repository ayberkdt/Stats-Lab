"""Decompositions, binary grids and scattered data against complete tables."""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import unittest

from test_tensor_operators import dense, distance, entries, random_train

from uncertis.numerics.linalg import use_backend
from uncertis.numerics.tensor import (
    QuanticsGrid,
    TensorTrain,
    canonical_decomposition,
    complete_train,
    hierarchical_decomposition,
    interpolate_on_grid,
    interpolate_tensor,
    join_indices,
    quantics_laplacian,
    quantics_shift,
    split_indices,
    train_decomposition,
    tucker_decomposition,
)

BACKENDS = ("python", "numpy") if importlib.util.find_spec("numpy") else ("python",)


def nested(shape, function):
    """Return a nested table of a function of the indices."""
    if not shape:
        return function(())
    return [
        nested(shape[1:], lambda rest, i=i: function((i, *rest)))
        for i in range(shape[0])
    ]


def flat(table) -> list[float]:
    """Return the entries of nested sequences."""
    if isinstance(table, (list, tuple)):
        return [v for part in table for v in flat(part)]
    return [table]


class CompleteTableTests(unittest.TestCase):
    """Trains, Tucker forms and trees of complete tables."""

    def test_random_vectors_find_the_same_error(self) -> None:
        """The error is measured, whatever the random vectors were."""
        rng = random.Random(51)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(30):
                    shape = [rng.randint(1, 5) for _ in range(rng.randint(1, 4))]
                    train = random_train(rng, shape, 3, (1.0, 1e-250, 1e200)[trial % 3])
                    noise = random_train(rng, shape, 5).scaled(1e-4 * train.norm)
                    table = (train + noise).to_array()
                    tolerance, limit = ((1e-3, None), (0.3, None), (1e-9, 2))[trial % 3]
                    report = train_decomposition(
                        table,
                        tolerance=tolerance,
                        max_rank=limit,
                        method="randomized",
                        seed=trial,
                    )
                    gap = distance(entries(report.train), flat(table))
                    self.assertAlmostEqual(report.relative_error, gap, delta=1e-13)
                    if limit is None:
                        self.assertTrue(report.met)
        # Singular values that fall slowly: eight random vectors miss a part.
        size = 40
        columns = [
            [math.cos((2 * i + 1) * k * math.pi / (2 * size)) for i in range(size)]
            for k in range(size)
        ]
        table = [
            [
                math.fsum(
                    0.6**k * c[i] * c[size - 1 - j] for k, c in enumerate(columns)
                )
                for j in range(size)
            ]
            for i in range(size)
        ]
        for backend in BACKENDS:
            with use_backend(backend):
                for tolerance in (0.05, 1e-3, 1.5):
                    report = train_decomposition(
                        table, tolerance=tolerance, method="randomized", seed=1
                    )
                    gap = distance(entries(report.train), flat(table))
                    self.assertAlmostEqual(report.relative_error, gap, delta=1e-13)
                    self.assertTrue(report.met)
        with self.assertRaises(ValueError):
            train_decomposition(table, method="magic")
        with self.assertRaises(ValueError):
            train_decomposition(table, tolerance=None, method="randomized")

    def test_further_passes_improve_a_tucker_form(self) -> None:
        """The error falls, stays above the best bound, and is the true one."""
        rng = random.Random(52)
        gains = 0
        for backend in BACKENDS:
            with use_backend(backend):
                for _ in range(8):
                    shape = (4, 5, 4)
                    table = nested(shape, lambda _: rng.gauss(0, 1) * 1e-170)
                    first = tucker_decomposition(table, max_ranks=(2, 2, 2))
                    better = tucker_decomposition(table, max_ranks=(2, 2, 2), sweeps=30)
                    self.assertLessEqual(better.error, first.error + 1e-14)
                    gains += better.error < first.error - 1e-6
                    self.assertEqual(better.limited, (0, 1, 2))
                    self.assertFalse(better.met)
                    self.assertGreater(better.iterations, 0)
                    gap = distance(flat(better.to_array()), flat(table))
                    self.assertAlmostEqual(gap, better.error, delta=1e-13)
                    # No form of these lengths beats the values dropped at one index.
                    bound = max(math.hypot(*values[2:]) for values in better.spectra)
                    whole = math.hypot(*better.spectra[0])
                    self.assertGreaterEqual(better.error, bound / whole - 1e-13)
        self.assertGreater(gains, 8)
        exact = tucker_decomposition(table)
        self.assertTrue(exact.met)
        self.assertEqual(exact.stored_numbers, 80 + 16 + 25 + 16)

    def test_the_tree_reports_its_error(self) -> None:
        """All entries, the error, limits and the number of stored numbers."""
        rng = random.Random(53)
        for backend in BACKENDS:
            with use_backend(backend):
                for trial in range(20):
                    shape = [rng.randint(1, 4) for _ in range(rng.randint(1, 5))]
                    scale = (1.0, 1e-200, 1e150)[trial % 3]
                    table = nested(shape, lambda _, s=scale: rng.gauss(0, 1) * s)
                    options = ((1e-12, None), (0.4, None), (1e-9, 1))
                    tolerance, limit = options[trial % 3]
                    form = hierarchical_decomposition(
                        table, tolerance=tolerance, max_rank=limit
                    )
                    full = [
                        form[index] for index in itertools.product(*map(range, shape))
                    ]
                    gap = distance(full, flat(table))
                    self.assertAlmostEqual(form.relative_error, gap, delta=1e-13)
                    self.assertLess(distance(flat(form.to_array()), full), 1e-13)
                    if limit is None:
                        self.assertTrue(form.met)
                    elif not form.met:
                        self.assertTrue(form.limited)
        pairs = nested(
            (3, 3, 3, 3), lambda i: 1.0 / (1 + i[0] + i[1]) / (1 + i[2] * i[3])
        )
        form = hierarchical_decomposition(pairs, tolerance=1e-10)
        self.assertEqual(form.ranks[(0, 2)], 1)
        self.assertEqual(form.ranks[(2, 4)], 1)
        self.assertEqual(form.stored_numbers, 4 * 9 + 2 * 9 + 1)
        with self.assertRaises(IndexError):
            form[(0, 0)]


class CanonicalTests(unittest.TestCase):
    """Sums of products of vectors."""

    def test_the_error_keeps_its_digits(self) -> None:
        """An exact form of rank two is found with an error near the rounding."""
        factors = [
            [[1.0, 0.2], [0.5, 1.0], [0.1, 0.7]],
            [[0.3, 1.0], [1.0, 0.1]],
            [[1.0, 1.0], [0.0, 2.0], [0.4, 0.3], [2.0, 0.2]],
        ]
        for scale in (1.0, 1e-180, 1e180):
            table = nested(
                (3, 2, 4),
                lambda i, s=scale: (
                    s
                    * math.fsum(
                        factors[0][i[0]][c] * factors[1][i[1]][c] * factors[2][i[2]][c]
                        for c in range(2)
                    )
                ),
            )
            found = canonical_decomposition(table, 2, tolerance=1e-15)
            self.assertTrue(found.converged)
            self.assertLess(found.error, 1e-9)
            gap = distance(entries(found.to_train()), flat(table))
            self.assertAlmostEqual(gap, found.error, delta=1e-14)

    def test_nonnegative_parts(self) -> None:
        """Nonnegative factors are recovered, and the conditions of the optimum hold."""
        rng = random.Random(54)
        true = [
            [
                [rng.random() if rng.random() < 0.7 else 0.0 for _ in range(2)]
                for _ in range(n)
            ]
            for n in (5, 4, 6)
        ]
        table = nested(
            (5, 4, 6),
            lambda i: math.fsum(
                true[0][i[0]][c] * true[1][i[1]][c] * true[2][i[2]][c] for c in range(2)
            ),
        )
        found = canonical_decomposition(table, 2, nonnegative=True, tolerance=1e-13)
        self.assertLess(found.error, 1e-5)
        self.assertGreaterEqual(
            min(v for f in found.factors for r in f for v in r), 0.0
        )
        self.assertLess(found.condition, 2.0)
        mixed = nested((4, 3, 3), lambda i: 1.0 + rng.gauss(0, 1.0))
        found = canonical_decomposition(mixed, 2, nonnegative=True, tolerance=1e-13)
        free = canonical_decomposition(mixed, 2, starts=8)
        self.assertGreaterEqual(found.error, free.error - 1e-9)
        # At the optimum the slope of the squared error is zero for a positive entry
        # and not negative for a zero entry.
        first, second, last = found.factors
        for i in range(4):
            for c in range(2):
                slope = math.fsum(
                    -(
                        mixed[i][j][k]
                        - math.fsum(
                            found.weights[e] * first[i][e] * second[j][e] * last[k][e]
                            for e in range(2)
                        )
                    )
                    * second[j][c]
                    * last[k][c]
                    for j in range(3)
                    for k in range(3)
                )
                if first[i][c] > 1e-6:
                    self.assertAlmostEqual(slope, 0.0, delta=1e-4)
                else:
                    self.assertGreaterEqual(slope, -1e-4)

    def test_a_run_that_is_cut_off_has_not_converged(self) -> None:
        """One sweep is not enough, and the result says so."""
        rng = random.Random(55)
        table = nested((4, 4, 4), lambda _: rng.gauss(0, 1))
        found = canonical_decomposition(table, 3, starts=1, max_iterations=2)
        self.assertFalse(found.converged)


class QuanticsTests(unittest.TestCase):
    """Functions and operators in binary digits."""

    def test_closed_forms(self) -> None:
        """Exponential, wave and polynomial at every point, with their ranks."""
        grid = QuanticsGrid(6, -0.7, 0.05)
        points = [grid.point(grid.digits(i)) for i in range(64)]
        for i, x in enumerate(points):
            self.assertAlmostEqual(x, -0.7 + 0.05 * i, delta=1e-14)
        cases = (
            (grid.exponential(1.3, 2.0), lambda x: 2 * math.exp(1.3 * x), 1),
            (grid.wave(7.0, 0.4), lambda x: math.cos(7 * x + 0.4), 2),
            (grid.polynomial([1, -2, 0, 3]), lambda x: 1 - 2 * x + 3 * x**3, 4),
            (grid.polynomial([5.0]), lambda x: 5.0, 1),
        )
        for train, function, rank in cases:
            self.assertLessEqual(max(train.ranks), rank)
            self.assertLess(
                distance(entries(train), list(map(function, points))), 1e-13
            )
        with self.assertRaises(IndexError):
            grid.digits(64)
        for bad in ((0, 0.0, 1.0), (3, math.nan, 1.0), (3, 0.0, 0.0)):
            with self.assertRaises(ValueError):
                QuanticsGrid(*bad)
        with self.assertRaises(ValueError):
            grid.polynomial([])

    def test_shifts_and_second_differences(self) -> None:
        """The matrices entry by entry for one to four digits."""
        for levels in range(1, 5):
            n = 2**levels
            shift = [[float(j == i + 1) for j in range(n)] for i in range(n)]
            ring = [[float(j == (i + 1) % n) for j in range(n)] for i in range(n)]
            self.assertEqual(dense(quantics_shift(levels)), shift)
            self.assertEqual(dense(quantics_shift(levels, periodic=True)), ring)
            line = [
                [2.0 * (i == j) - (abs(i - j) == 1) for j in range(n)] for i in range(n)
            ]
            closed = [row[:] for row in line]
            closed[0][0] -= 1.0
            closed[-1][-1] -= 1.0
            circle = [
                [2.0 * (i == j) - ring[i][j] - ring[j][i] for j in range(n)]
                for i in range(n)
            ]
            for name, exact in (
                ("dirichlet", line),
                ("neumann", closed),
                ("periodic", circle),
            ):
                found = quantics_laplacian(levels, 0.5, name)
                scaled = [[4.0 * v for v in row] for row in exact]
                gap = max(
                    abs(p - q)
                    for r, s in zip(dense(found), scaled, strict=True)
                    for p, q in zip(r, s, strict=True)
                )
                self.assertLess(gap, 1e-12)
        self.assertEqual(max(quantics_laplacian(12).ranks), 3)
        self.assertEqual(max(quantics_shift(12).ranks), 2)
        with self.assertRaises(ValueError):
            quantics_laplacian(3, boundary="open")

    def test_an_integral_with_a_billion_points(self) -> None:
        """The midpoint rule with 2^30 cells from a few thousand values."""
        grid = QuanticsGrid.midpoints(30, 0.0, 1.0)
        found = interpolate_on_grid(lambda x: math.exp(-x) * math.sin(20 * x), grid)
        self.assertTrue(found.converged)
        self.assertLess(found.evaluations, 5000)
        exact = (20 - math.exp(-1) * (math.sin(20) + 20 * math.cos(20))) / 401
        self.assertAlmostEqual(grid.integral(found.train), exact, delta=1e-11)
        both = interpolate_on_grid(
            lambda x, y: 1.0 / (1.0 + x + y),
            [QuanticsGrid.midpoints(12, 0.0, 1.0)] * 2,
            tolerance=1e-9,
        )
        total = both.train.contracted([(1.0, 1.0)] * 24) / 4.0**12
        self.assertAlmostEqual(total, 3 * math.log(3) - 4 * math.log(2), delta=1e-7)

    def test_indices_are_split_and_joined(self) -> None:
        """Both ways, against the entries."""
        rng = random.Random(56)
        train = random_train(rng, (12, 8, 5), 3)
        fine = split_indices(train, ((3, 2, 2), (2, 4), (5,)))
        self.assertEqual(fine.train.shape, (3, 2, 2, 2, 4, 5))
        self.assertLess(distance(entries(fine.train), entries(train)), 1e-12)
        again = join_indices(fine.train, (3, 2, 1))
        self.assertEqual(again.shape, train.shape)
        self.assertLess(distance(entries(again), entries(train)), 1e-12)
        with self.assertRaises(ValueError):
            split_indices(train, ((3, 2), (2, 4), (5,)))
        with self.assertRaises(ValueError):
            join_indices(train, (2, 2))

    def test_interpolation_with_very_many_indices(self) -> None:
        """The errors of thirty bonds add up; the pivots are tightened."""
        found = interpolate_tensor(
            lambda i: math.cos(math.fsum(v * 0.5**k for k, v in enumerate(i))),
            (2,) * 30,
            tolerance=1e-6,
        )
        self.assertTrue(found.converged)
        self.assertLessEqual(max(found.train.ranks), 3)


class CompletionTests(unittest.TestCase):
    """Trains from scattered entries."""

    SHAPE = (6, 5, 6, 4)

    def data(self, seed, count, rank=2):
        """Return a table of known rank and some of its entries."""
        rng = random.Random(seed)
        cores = []
        for k, n in enumerate(self.SHAPE):
            left, right = min(k, 1) * (rank - 1) + 1, (k < 3) * (rank - 1) + 1
            cores.append(
                [
                    [[rng.uniform(0.3, 1.5) for _ in range(right)] for _ in range(left)]
                    for _ in range(n)
                ]
            )
        train = TensorTrain(cores)
        places = [tuple(rng.randrange(n) for n in self.SHAPE) for _ in range(count)]
        return train, places, [train[p] for p in places]

    def test_a_table_is_found_from_some_of_its_entries(self) -> None:
        """Five times as many entries as unknowns are enough, with both backends."""
        for backend in BACKENDS:
            with use_backend(backend):
                train, places, values = self.data(61, 270)
                found = complete_train(places, values, self.SHAPE, seed=1)
                self.assertTrue(found.converged)
                self.assertLess(found.holdout_error, 1e-6)
                gap = distance(entries(found.train), entries(train))
                self.assertLess(gap, 1e-5)
                self.assertEqual(found.unknowns, 6 * 2 + 20 + 24 + 8 - 12)
                self.assertEqual(found.undetermined, ())
                self.assertEqual(found.outliers, ())

    def test_success_is_not_claimed_without_enough_entries(self) -> None:
        """Fewer entries than unknowns, or none for a value of an index."""
        for seed in range(12):
            _, places, values = self.data(70 + seed, 40)
            found = complete_train(
                places, values, self.SHAPE, starts=1, max_sweeps=15, seed=seed
            )
            self.assertFalse(found.converged)
        train, places, values = self.data(62, 300)
        chosen = [k for k, p in enumerate(places) if p[1] != 3]
        found = complete_train(
            [places[k] for k in chosen], [values[k] for k in chosen], self.SHAPE
        )
        self.assertIn((1, 3), found.undetermined)
        self.assertFalse(found.converged)

    def test_a_part_that_no_entry_shows(self) -> None:
        """A block of a matrix is free; every known entry fits and the check sees it."""
        rng = random.Random(67)
        n, rows, columns = 12, 3, 3
        u, v, a, w = ([rng.uniform(0.5, 1.5) for _ in range(n)] for _ in range(4))
        # Rows 0 to 2 are multiples of w, the others of v: rank two. Nothing is known
        # where rows 0 to 2 meet columns 0 to 2.
        full = [
            [a[i] * w[j] if i < rows else u[i] * v[j] for j in range(n)]
            for i in range(n)
        ]
        places = [
            (i, j) for i in range(n) for j in range(n) if i >= rows or j >= columns
        ]
        values = [full[i][j] for i, j in places]
        with use_backend("numpy" if "numpy" in BACKENDS else "python"):
            found = complete_train(places, values, (n, n), starts=2, max_rank=3)
            self.assertLess(found.holdout_error, 1e-6)
            self.assertGreater(found.repeated_change, 1e-3)
            self.assertFalse(found.converged)
            # Two rows of three more entries fix the block.
            more = [*places, *((i, j) for i in (0, 1) for j in range(columns))]
            fixed = complete_train(
                more, [full[i][j] for i, j in more], (n, n), max_rank=3
            )
            self.assertTrue(fixed.converged)
            self.assertLess(fixed.repeated_change, 1e-5)
            self.assertAlmostEqual(fixed.train[(2, 1)], full[2][1], places=5)
        # With h places kept back a share p of wrong entries escapes with (1 - p)^h.
        share = fixed.wrong_share(0.95)
        self.assertAlmostEqual((1.0 - share) ** fixed.kept_back, 0.05, places=12)
        with self.assertRaises(ValueError):
            fixed.wrong_share(1.0)

    def test_too_few_entries_for_a_claim(self) -> None:
        """A good fit from fewer than two entries per unknown is not called found."""
        rng, n = random.Random(0), 8
        u, v, a, w = ([rng.uniform(0.5, 1.5) for _ in range(n)] for _ in range(4))
        full = [
            [u[i] * v[j] + a[i] * w[j] * (-1) ** i for j in range(n)] for i in range(n)
        ]
        places = rng.sample([(i, j) for i in range(n) for j in range(n)], 52)
        found = complete_train(places, [full[i][j] for i, j in places], (n, n))
        self.assertLess(found.holdout_error, 1e-6)
        self.assertLess(found.repeated_change, 1e-5)
        self.assertEqual(found.unknowns, 28)
        self.assertLess(len(places) - found.kept_back, 2 * found.unknowns)
        self.assertFalse(found.converged)

    def test_places_that_occur_twice(self) -> None:
        """An entry is no test for a copy of itself."""
        train, places, values = self.data(68, 60)
        found = complete_train(
            places * 6, values * 6, self.SHAPE, starts=1, max_sweeps=10, max_rank=2
        )
        self.assertFalse(found.converged)
        self.assertEqual(found.kept_back, round(0.1 * len(set(places))))

    def test_wrong_entries_are_found(self) -> None:
        """Every tenth entry is wrong; the robust fit ignores and names them."""
        train, places, values = self.data(63, 420)
        rng = random.Random(64)
        wrong = set(rng.sample(range(420), 42))
        spoiled = [
            v + 10.0 * (-1) ** k if k in wrong else v for k, v in enumerate(values)
        ]
        robust = complete_train(places, spoiled, self.SHAPE, loss="huber", max_rank=3)
        self.assertTrue(robust.converged)
        self.assertEqual(set(robust.outliers), wrong)
        self.assertLess(distance(entries(robust.train), entries(train)), 1e-6)
        plain = complete_train(places, spoiled, self.SHAPE, max_rank=2, starts=1)
        self.assertFalse(plain.converged)

    def test_weights_make_use_of_the_accurate_entries(self) -> None:
        """Errors between 0.01 % and 10 % of the size: weights gain a factor of five."""
        train, places, values = self.data(65, 400)
        rng = random.Random(66)
        sizes = [10 ** rng.uniform(-4, -1) for _ in values]
        noisy = [v + rng.gauss(0, s) for v, s in zip(values, sizes, strict=True)]
        options = {"max_rank": 2, "tolerance": 1e-3, "starts": 2}
        plain = complete_train(places, noisy, self.SHAPE, **options)
        better = complete_train(
            places, noisy, self.SHAPE, weights=[s**-2 for s in sizes], **options
        )
        gaps = [
            distance(entries(found.train), entries(train)) for found in (plain, better)
        ]
        self.assertLess(5.0 * gaps[1], gaps[0])

    def test_wrong_data_are_refused(self) -> None:
        """Indices, weights and options without a meaning."""
        places, values = [(0, 0), (0, 1), (1, 0), (1, 1)], [1.0, 2.0, 3.0, 4.0]
        for change in (
            {"indices": [(0, 0), (0, 1), (1, 0), (1, 2)]},
            {"values": [1.0, 2.0, 3.0]},
            {"values": [1.0, 2.0, 3.0, math.inf]},
            {"weights": [1.0, 1.0, 1.0, 0.0]},
            {"holdout": 0.0},
            {"loss": "best"},
            {"tolerance": -1.0},
        ):
            options = {"indices": places, "values": values, "shape": (2, 2), **change}
            with self.assertRaises(ValueError):
                complete_train(**options)


if __name__ == "__main__":
    unittest.main()
