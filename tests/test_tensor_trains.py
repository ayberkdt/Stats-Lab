"""Tensor trains against full tables, closed forms and published identities."""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.numerics import normal_gauss_rule, uniform_gauss_rule
from uncertis.numerics.tensor import (
    TensorTrain,
    canonical_decomposition,
    fit_function_train,
    interpolate_tensor,
    tucker_decomposition,
)
from uncertis.stats.distributions import LogNormal, Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.surrogates import fit_tensor_train


def table(function, shape):
    """Return a nested table of a function of the indices."""
    if len(shape) == 1:
        return [function((i,)) for i in range(shape[0])]
    return [
        table(lambda rest, i=i: function((i, *rest)), shape[1:])
        for i in range(shape[0])
    ]


def smooth(index) -> float:
    """Return an entry of a table with quickly falling singular values."""
    return 1.0 / (1.0 + sum((k + 1) * i for k, i in enumerate(index)))


class GaussRuleTests(unittest.TestCase):
    """Nodes and weights for mean values."""

    def test_moments_are_exact_up_to_the_degree(self) -> None:
        """Even moments of both laws up to twice the number of nodes."""
        for n in (1, 2, 5, 12):
            nodes, weights = uniform_gauss_rule(n)
            normal, parts = normal_gauss_rule(n)
            self.assertAlmostEqual(math.fsum(weights), 1.0, delta=1e-15)
            for k in range(n):
                mean = math.fsum(
                    w * x ** (2 * k) for x, w in zip(nodes, weights, strict=True)
                )
                self.assertAlmostEqual(mean, 1 / (2 * k + 1), delta=1e-14)
                exact = math.prod(range(1, 2 * k, 2))
                mean = math.fsum(
                    w * x ** (2 * k) for x, w in zip(normal, parts, strict=True)
                )
                self.assertAlmostEqual(mean / exact, 1.0, delta=1e-11)

    def test_an_interval_is_mapped(self) -> None:
        """The mean of ``x^3`` on [1, 3] is 10."""
        nodes, weights = uniform_gauss_rule(2, 1.0, 3.0)
        self.assertAlmostEqual(
            math.fsum(w * x**3 for x, w in zip(nodes, weights, strict=True)),
            10.0,
            delta=1e-13,
        )
        for bad in ((0, 0.0, 1.0), (3, 1.0, 1.0), (101, 0.0, 1.0)):
            with self.assertRaises(ValueError):
                uniform_gauss_rule(*bad)


class TrainTests(unittest.TestCase):
    """Algebra and truncation."""

    SHAPE = (4, 3, 5, 2)

    def test_decomposition_of_a_table(self) -> None:
        """Every entry is reproduced, and the error obeys the tolerance."""
        full = table(smooth, self.SHAPE)
        exact = TensorTrain.from_array(full)
        for index in itertools.product(*map(range, self.SHAPE)):
            self.assertAlmostEqual(exact[index], smooth(index), delta=1e-13)
        self.assertEqual(exact.shape, self.SHAPE)
        rough = TensorTrain.from_array(full, tolerance=1e-3)
        self.assertLess(rough.stored_numbers, exact.stored_numbers)
        gap = math.sqrt(
            math.fsum(
                (rough[i] - smooth(i)) ** 2
                for i in itertools.product(*map(range, self.SHAPE))
            )
        )
        self.assertLess(gap, 1e-3 * exact.norm)
        self.assertEqual(TensorTrain.from_array(rough.to_array()).shape, self.SHAPE)

    def test_operations_against_the_full_table(self) -> None:
        """Sum, difference, product, scalar product and contraction."""
        a = TensorTrain.from_array(table(smooth, self.SHAPE))
        b = TensorTrain.from_vectors([[1.0 + i for i in range(n)] for n in self.SHAPE])
        indices = list(itertools.product(*map(range, self.SHAPE)))
        both = (a + b, a - b.scaled(2.0), a.product(b))
        for index in indices[::7]:
            x, y = smooth(index), math.prod(1.0 + i for i in index)
            self.assertAlmostEqual(both[0][index], x + y, delta=1e-11)
            self.assertAlmostEqual(both[1][index], x - 2 * y, delta=1e-11)
            self.assertAlmostEqual(both[2][index], x * y, delta=1e-11)
        inner = math.fsum(smooth(i) * math.prod(1.0 + k for k in i) for i in indices)
        self.assertAlmostEqual(a.inner(b), inner, delta=1e-10)
        weights = [[1.0 / (1 + i) for i in range(n)] for n in self.SHAPE]
        total = math.fsum(
            smooth(i) * math.prod(1.0 / (1 + k) for k in i) for i in indices
        )
        self.assertAlmostEqual(a.contracted(weights), total, delta=1e-12)
        self.assertAlmostEqual(
            a.inner(a, weights),
            math.fsum(
                smooth(i) ** 2 * math.prod(1.0 / (1 + k) for k in i) for i in indices
            ),
            delta=1e-12,
        )

    def test_rounding_removes_redundant_ranks(self) -> None:
        """A table minus itself has rank one, a sum with itself the old ranks."""
        a = TensorTrain.from_array(table(smooth, self.SHAPE))
        double = (a + a).round(1e-12)
        self.assertEqual(double.ranks, a.round(1e-12).ranks)
        self.assertLess((double - a.scaled(2.0)).norm, 1e-11 * a.norm)
        short = a.round(1e-12, max_rank=2)
        self.assertLessEqual(max(short.ranks), 2)

    def test_rounding_keeps_its_tolerance(self) -> None:
        """The error is at most the tolerance times the norm, for every tolerance."""
        a = TensorTrain.from_array(table(smooth, self.SHAPE))
        for tolerance in (0.3, 0.1, 1e-2, 1e-3, 1e-5):
            short = a.round(tolerance)
            self.assertLessEqual((short - a).norm, tolerance * a.norm * (1 + 1e-12))
            self.assertLessEqual(max(short.ranks), max(a.ranks))

    def test_wrong_input_is_refused(self) -> None:
        """Irregular nesting and sizes that do not fit."""
        with self.assertRaises(ValueError):
            TensorTrain.from_array([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            TensorTrain([[[[1.0, 2.0]]], [[[1.0]]]])
        a = TensorTrain.from_vectors([[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            a + TensorTrain.from_vectors([[1.0], [3.0]])
        with self.assertRaises(IndexError):
            a[(0,)]


class CrossTests(unittest.TestCase):
    """Interpolation from single entries."""

    def test_large_tables_from_few_entries(self) -> None:
        """The error is checked at entries that the method has not seen."""
        rng = random.Random(3)
        cases = (
            (lambda i: 1 / (1 + sum(i)), (10,) * 6, 12_000),
            (lambda i: math.sin(sum(i) / 5), (8,) * 8, 3_000),
            (lambda i: 1 / math.sqrt(1 + sum(x * x for x in i)), (12,) * 5, 20_000),
        )
        for function, shape, limit in cases:
            found = interpolate_tensor(function, shape, tolerance=1e-8)
            self.assertTrue(found.converged)
            self.assertLess(found.evaluations, limit)
            for _ in range(200):
                index = tuple(rng.randrange(n) for n in shape)
                self.assertAlmostEqual(
                    found.train[index], function(index), delta=2e-8 * found.scale
                )

    def test_ranks_of_known_functions(self) -> None:
        """A product has rank one, the sine of a sum has rank two."""
        product = interpolate_tensor(lambda i: math.exp(-sum(i) / 7), (9,) * 10)
        self.assertEqual(set(product.train.ranks), {1})
        self.assertLess(product.evaluations, 1500)
        sine = interpolate_tensor(lambda i: math.sin(sum(i) / 5), (8,) * 6)
        self.assertEqual(set(sine.train.ranks), {2})

    def test_tables_with_many_zeros(self) -> None:
        """A table of zeros is a train; one nonzero slice is found."""
        nothing = interpolate_tensor(lambda i: 0.0, (4, 5, 6))
        self.assertTrue(nothing.converged)
        self.assertEqual(nothing.train.norm, 0.0)
        self.assertEqual(nothing.train[(1, 2, 3)], 0.0)
        slice_only = interpolate_tensor(
            lambda i: (1.0 + i[1]) * (i[2] + 2.0) if i[0] == 7 else 0.0, (40, 5, 6)
        )
        self.assertTrue(slice_only.converged)
        self.assertAlmostEqual(slice_only.train[(7, 2, 3)], 15.0, delta=1e-10)
        self.assertAlmostEqual(slice_only.train[(6, 2, 3)], 0.0, delta=1e-10)

    def test_a_failure_is_reported(self) -> None:
        """Random numbers have full rank."""
        rng = random.Random(5)
        values = {}

        def noise(index) -> float:
            return values.setdefault(index, rng.random())

        found = interpolate_tensor(noise, (8,) * 4, max_rank=5, max_sweeps=4)
        self.assertFalse(found.converged)
        self.assertGreater(found.sampled_error, 0.1)
        with self.assertRaisesRegex(ValueError, "not finite"):
            interpolate_tensor(lambda i: math.nan, (3, 3))

    def test_one_and_two_indices(self) -> None:
        """The smallest cases."""
        line = interpolate_tensor(lambda i: i[0] ** 2, (5,))
        self.assertEqual(line.train[(3,)], 9.0)
        plane = interpolate_tensor(lambda i: i[0] * i[1] + 1, (6, 7))
        self.assertEqual(plane.train.ranks, (2,))
        self.assertAlmostEqual(plane.train[(5, 6)], 31.0, delta=1e-12)


class FunctionTests(unittest.TestCase):
    """Functions of many variables."""

    def test_ishigami_indices_are_exact(self) -> None:
        """All Sobol indices of the function of Ishigami and Homma."""
        rule = uniform_gauss_rule(16, -math.pi, math.pi)
        found = fit_function_train(
            lambda x: (
                math.sin(x[0])
                + 7 * math.sin(x[1]) ** 2
                + 0.1 * x[2] ** 4 * math.sin(x[0])
            ),
            [rule] * 3,
            tolerance=1e-10,
        )
        first = 0.5 * (1 + 0.1 * math.pi**4 / 5) ** 2
        second = 49 / 8
        mixed = 0.01 * math.pi**8 * (1 / 18 - 1 / 50)
        whole = first + second + mixed
        self.assertLess(found.evaluations, 1500)
        self.assertAlmostEqual(found.mean, 3.5, delta=1e-12)
        self.assertAlmostEqual(found.variance, whole, delta=1e-8)
        self.assertAlmostEqual(found.closed_index([0]), first / whole, delta=1e-9)
        self.assertAlmostEqual(found.closed_index([1]), second / whole, delta=1e-9)
        self.assertAlmostEqual(found.closed_index([2]), 0.0, delta=1e-12)
        self.assertAlmostEqual(found.total_index([2]), mixed / whole, delta=1e-9)
        self.assertAlmostEqual(
            found.interaction_index([0, 2]), mixed / whole, delta=1e-9
        )
        self.assertAlmostEqual(found.interaction_index([0, 1]), 0.0, delta=1e-12)
        self.assertAlmostEqual(found.closed_index([0, 1, 2]), 1.0, delta=1e-12)

    def test_twenty_variables(self) -> None:
        """A product of functions: mean and index in closed form."""
        size = 20
        found = fit_function_train(
            lambda x: math.exp(math.fsum(v / (i + 1) for i, v in enumerate(x))),
            [uniform_gauss_rule(8, 0.0, 1.0)] * size,
        )
        rates = [1 / (i + 1) for i in range(size)]
        means = [math.expm1(a) / a for a in rates]
        squares = [math.expm1(2 * a) / (2 * a) for a in rates]
        mean = math.prod(means)
        variance = math.prod(squares) - mean**2
        self.assertLess(found.evaluations, 3000)
        self.assertAlmostEqual(found.mean / mean, 1.0, delta=1e-10)
        self.assertAlmostEqual(found.variance / variance, 1.0, delta=1e-9)
        own = mean**2 * (squares[0] / means[0] ** 2 - 1)
        self.assertAlmostEqual(found.closed_index([0]), own / variance, delta=1e-9)
        point = [0.05 * i for i in range(size)]
        exact = math.exp(math.fsum(v * a for v, a in zip(point, rates, strict=True)))
        self.assertAlmostEqual(found(point) / exact, 1.0, delta=1e-8)

    def test_wrong_rules_are_refused(self) -> None:
        """Weights must add to one and nodes must differ."""
        with self.assertRaises(ValueError):
            fit_function_train(lambda x: x[0], [((0.0, 1.0), (1.0, 1.0))])
        with self.assertRaises(ValueError):
            fit_function_train(lambda x: x[0], [((0.0, 0.0), (0.5, 0.5))])
        flat = fit_function_train(lambda x: 2.0, [uniform_gauss_rule(3)] * 2)
        with self.assertRaisesRegex(ValueError, "constant"):
            flat.closed_index([0])


class SurrogateTests(unittest.TestCase):
    """The surrogate of a probabilistic model."""

    @staticmethod
    def model(inputs, function) -> ProbabilisticModel:
        """Return a model with one quantity."""
        return ProbabilisticModel(
            JointInput.independent(*inputs),
            lambda x: {"y": function(x)},
            (QuantityOfInterest("y", "one"),),
        )

    def test_a_product_of_lognormal_inputs(self) -> None:
        """Mean, variance and indices of ``a b / c`` are known."""
        spreads = {"a": 0.2, "b": 0.1, "c": 0.3}
        model = self.model(
            [RandomInput(name, LogNormal(0.0, s)) for name, s in spreads.items()],
            lambda x: x["a"] * x["b"] / x["c"],
        )
        found = fit_tensor_train(model, nodes=9, tolerance=1e-9)
        total = math.fsum(s * s for s in spreads.values())
        self.assertAlmostEqual(found.mean, math.exp(total / 2), delta=1e-9)
        variance = math.exp(total) * math.expm1(total)
        self.assertAlmostEqual(found.variance, variance, delta=1e-8)
        indices = found.sobol_indices()
        for name, s in spreads.items():
            self.assertAlmostEqual(
                indices.first_order[name],
                math.expm1(s * s) / math.expm1(total),
                delta=1e-8,
            )
            self.assertGreater(indices.total_order[name], indices.first_order[name])
        self.assertAlmostEqual(found.predict([1.1, 0.9, 1.2]), 0.825, delta=1e-7)
        self.assertEqual(model.evaluations, found.function.evaluations)
        with self.assertRaisesRegex(ValueError, "unknown"):
            found.closed_index(["z"])

    def test_uniform_and_mixed_inputs(self) -> None:
        """The Legendre basis for uniform inputs, the Hermite basis for others."""
        model = self.model(
            [RandomInput("u", Uniform(1.0, 3.0)), RandomInput("v", Uniform(0.0, 1.0))],
            lambda x: x["u"] ** 2 + x["v"],
        )
        found = fit_tensor_train(model, basis="legendre", nodes=4)
        self.assertAlmostEqual(found.mean, 13 / 3 + 0.5, delta=1e-12)
        mixed = self.model(
            [RandomInput("u", Uniform(1.0, 3.0)), RandomInput("n", Normal(0.0, 1.0))],
            lambda x: x["u"] + x["n"],
        )
        with self.assertRaises(ValueError):
            fit_tensor_train(mixed, basis="legendre")
        self.assertAlmostEqual(fit_tensor_train(mixed, nodes=12).mean, 2.0, delta=1e-10)


class DecompositionTests(unittest.TestCase):
    """Tucker and canonical forms."""

    @staticmethod
    def sum_of_products(seed: int, shape, rank: int):
        """Return a table with known factors."""
        rng = random.Random(seed)
        factors = [
            [[rng.gauss(0, 1) for _ in range(rank)] for _ in range(n)] for n in shape
        ]
        full = table(
            lambda i: math.fsum(
                math.prod(f[k][c] for f, k in zip(factors, i, strict=True))
                for c in range(rank)
            ),
            shape,
        )
        return factors, full

    def test_tucker_form_is_exact_at_full_rank(self) -> None:
        """Three terms give the ranks (3, 3, 3)."""
        _, full = self.sum_of_products(2, (6, 5, 7), 3)
        found = tucker_decomposition(full)
        self.assertEqual(found.ranks, (3, 3, 3))
        self.assertLess(found.error, 1e-10)
        back = found.to_array()
        for i, j, k in itertools.product(range(6), range(5), range(7)):
            self.assertAlmostEqual(back[i][j][k], full[i][j][k], delta=1e-11)
        for factor in found.factors:
            for a, b in itertools.product(range(3), repeat=2):
                self.assertAlmostEqual(
                    math.fsum(row[a] * row[b] for row in factor),
                    float(a == b),
                    delta=1e-12,
                )

    def test_the_error_of_a_truncation_is_reported(self) -> None:
        """The difference is orthogonal to the approximation."""
        _, full = self.sum_of_products(3, (5, 4, 6), 4)
        found = tucker_decomposition(full, max_ranks=(2, 2, 2))
        back = found.to_array()
        cells = list(itertools.product(range(5), range(4), range(6)))
        size = math.sqrt(math.fsum(full[i][j][k] ** 2 for i, j, k in cells))
        gap = math.sqrt(
            math.fsum((back[i][j][k] - full[i][j][k]) ** 2 for i, j, k in cells)
        )
        self.assertAlmostEqual(found.error, gap / size, delta=1e-12)
        self.assertEqual(found.ranks, (2, 2, 2))

    def test_canonical_form_recovers_the_factors(self) -> None:
        """The decomposition is unique up to order and sign."""
        factors, full = self.sum_of_products(4, (6, 5, 7), 3)
        found = canonical_decomposition(full, 3)
        self.assertLess(found.error, 1e-6)
        for c in range(3):
            column = [row[c] for row in factors[0]]
            size = math.sqrt(math.fsum(v * v for v in column))
            best = max(
                abs(
                    math.fsum(
                        a * row[q]
                        for a, row in zip(column, found.factors[0], strict=True)
                    )
                )
                for q in range(3)
            )
            self.assertAlmostEqual(best / size, 1.0, delta=1e-5)
        train = found.to_train()
        self.assertAlmostEqual(train[(1, 2, 3)], full[1][2][3], delta=1e-4)


if __name__ == "__main__":
    unittest.main()
