"""Tests of sparse automatic differentiation against independent references.

The references do not import the code under test: the patterns, analytic
Jacobians and Hessians, brute-force coloring validators and exact matrix
products of ``structure_oracles``, and the dense derivatives of the existing
forward mode.
"""

from __future__ import annotations

import itertools
import math
import unittest
from typing import Any

import structure_oracles as so

from uncertis.numerics import admath
from uncertis.numerics.autodiff import sparse as sp
from uncertis.numerics.autodiff.forward import (
    AutodiffUnsupportedError,
    hessian,
    jacobian,
)
from uncertis.numerics.linalg.sparse import from_triplets


def _point(size: int, seed: int) -> list[float]:
    """Return a point whose coordinates are multiples of 1/8."""
    return [float(value) for value in so.seeded_rational_point(size, seed)]


def _smooth_point(size: int, shift: float) -> list[float]:
    """Return a point whose coordinates are not binary fractions."""
    return [0.3 * math.sin(shift + 1.7 * k) + 0.05 for k in range(size)]


def _dense(matrix: Any) -> tuple[tuple[float, ...], ...]:
    """Return the dense form of a small sparse matrix."""
    return matrix.to_dense(max_entries=10**6)


def _graph(sets: list[set[int]]) -> sp.Graph:
    """Return oracle adjacency sets in the form the library takes."""
    return tuple(frozenset(members) for members in sets)


def _jacobian_problems() -> list[tuple[str, Any, Any]]:
    """Return the Jacobian problems as ``(name, problem, function)``."""
    plain = [
        ("diagonal", so.DiagonalProblem(9)),
        ("tridiagonal", so.TridiagonalProblem(12)),
        ("banded", so.BandedProblem(11, 2, 1)),
        ("block diagonal", so.BlockDiagonalProblem(4, 3)),
        ("reaction diffusion", so.ReactionDiffusionProblem(6, 0.125, 0.0625, 1.0, 3.0)),
        ("multiple shooting", so.MultipleShootingProblem(5, 0.125)),
        (
            "sensor network",
            so.SensorNetworkProblem(5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)]),
        ),
        ("arrowhead", so.ArrowheadProblem(10)),
    ]
    problems: list[tuple[str, Any, Any]] = [
        (name, problem, problem.function) for name, problem in plain
    ]
    bratu = so.Bratu2DProblem(4, 3, 0.5)
    problems.append(("bratu", bratu, lambda x: bratu.function(x, lib=admath)))
    return problems


def _hessian_problems() -> list[tuple[str, Any]]:
    """Return the scalar problems with analytic Hessians."""
    return [
        ("chained rosenbrock", so.ChainedRosenbrock(9)),
        ("arrow", so.ArrowFunction(8)),
        (
            "graph cubic",
            so.GraphCubic(
                6,
                [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (1, 4)],
                [1, 2, 3, 4, 5, 6, 7],
            ),
        ),
        ("banded quartic", so.BandedQuartic(10, 2)),
    ]


def _pattern(problem: Any) -> sp.SparsityPattern:
    """Return the hand-derived pattern of a problem."""
    rows = problem.rows()
    columns = problem.n
    return sp.SparsityPattern((len(rows), columns), rows)


class PatternTests(unittest.TestCase):
    """The pattern type and the graphs derived from it."""

    def test_constructors_agree(self) -> None:
        """The same pattern is obtained from rows, entries, masks and bands."""
        rows = [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3]]
        pattern = sp.SparsityPattern((4, 4), rows)
        entries = [(i, j) for i, row in enumerate(rows) for j in row]
        mask = [[j in row for j in range(4)] for row in rows]
        self.assertEqual(pattern, sp.SparsityPattern.from_entries((4, 4), entries))
        self.assertEqual(pattern, sp.SparsityPattern.from_dense(mask))
        self.assertEqual(pattern, sp.SparsityPattern.banded(4, 1, 1))
        self.assertEqual(hash(pattern), hash(sp.SparsityPattern.banded(4, 1, 1)))
        self.assertEqual(pattern.entries(), tuple(entries))
        self.assertEqual(pattern.nnz, 10)
        self.assertEqual(pattern.density, 10 / 16)
        self.assertEqual(pattern.to_dense(), tuple(tuple(line) for line in mask))
        self.assertIn((1, 2), pattern)
        self.assertNotIn((0, 3), pattern)

    def test_rows_are_merged_and_sorted(self) -> None:
        """Repeated and unordered column indices give one sorted row."""
        pattern = sp.SparsityPattern((2, 5), [[4, 1, 4, 0], []])
        self.assertEqual(pattern.rows, ((0, 1, 4), ()))
        self.assertEqual(pattern.columns, ((0,), (0,), (), (), (0,)))

    def test_rectangular_band_and_blocks(self) -> None:
        """Bands of rectangular matrices and block patterns are expanded."""
        band = sp.SparsityPattern.banded(3, 0, 2, columns=5)
        self.assertEqual(band.rows, ((0, 1, 2), (1, 2, 3), (2, 3, 4)))
        blocks = sp.SparsityPattern.from_blocks([2, 1], [1, 2], [(0, 0), (1, 1)])
        self.assertEqual(blocks.shape, (3, 3))
        self.assertEqual(blocks.rows, ((0,), (0,), (1, 2)))
        self.assertEqual(sp.SparsityPattern.dense((2, 3)).nnz, 6)

    def test_compressed_arrays_and_transpose(self) -> None:
        """Row and column storage describe the same entries."""
        for seed in range(6):
            with self.subTest(seed=seed):
                rows = so.seeded_sparse_rows(6, 7, 3, seed)
                pattern = sp.SparsityPattern((6, 7), rows)
                pointers, indices = pattern.csr_arrays()
                rebuilt = [
                    list(indices[pointers[i] : pointers[i + 1]]) for i in range(6)
                ]
                self.assertEqual(rebuilt, rows)
                column_pointers, row_indices = pattern.csc_arrays()
                by_column = [
                    list(row_indices[column_pointers[j] : column_pointers[j + 1]])
                    for j in range(7)
                ]
                expected = [[i for i in range(6) if j in rows[i]] for j in range(7)]
                self.assertEqual(by_column, expected)
                transposed = pattern.transpose()
                self.assertEqual(transposed.shape, (7, 6))
                self.assertEqual([list(row) for row in transposed.rows], expected)
                self.assertEqual(transposed.transpose(), pattern)

    def test_stored_zeros_of_a_matrix_are_structural(self) -> None:
        """A stored entry with the value zero stays in the pattern."""
        triplets = [(0, 0, 1.0), (0, 2, 0.0), (1, 1, -2.0)]
        for storage in ("csr", "csc"):
            with self.subTest(storage=storage):
                matrix = from_triplets((2, 3), triplets, format=storage)
                pattern = sp.SparsityPattern.from_matrix(matrix)
                self.assertEqual(pattern.rows, ((0, 2), (1,)))
        with self.assertRaises(TypeError):
            sp.SparsityPattern.from_matrix([[1.0]])  # type: ignore[arg-type]

    def test_set_operations(self) -> None:
        """Union, difference and symmetry are those of the entry sets."""
        first = sp.SparsityPattern((3, 3), [[0, 1], [], [2]])
        second = sp.SparsityPattern((3, 3), [[1], [0], [0]])
        self.assertEqual(first.union(second).rows, ((0, 1), (0,), (0, 2)))
        self.assertEqual(first.missing_from(second), ((0, 0), (2, 2)))
        self.assertEqual(second.missing_from(first), ((1, 0), (2, 0)))
        self.assertEqual(first.missing_from(first), ())
        self.assertFalse(second.is_symmetric())
        symmetric = second.symmetrized()
        self.assertTrue(symmetric.is_symmetric())
        self.assertEqual(symmetric.rows, ((1, 2), (0,), (0,)))
        with self.assertRaises(ValueError):
            first.union(sp.SparsityPattern((3, 4), [[], [], []]))

    def test_graphs_match_brute_force(self) -> None:
        """The three graphs equal the ones built pair by pair."""
        for seed in range(8):
            with self.subTest(seed=seed):
                rows = so.seeded_sparse_rows(7, 9, 3, seed)
                pattern = sp.SparsityPattern((7, 9), rows)
                self.assertEqual(
                    [set(s) for s in pattern.column_intersection_graph()],
                    so.column_intersection_graph(rows, 9),
                )
                self.assertEqual(
                    [set(s) for s in pattern.row_intersection_graph()],
                    so.row_intersection_graph(rows, 9),
                )
                sets = so.seeded_graph(8, 11, seed)
                square = [sorted(members | {k}) for k, members in enumerate(sets)]
                symmetric = sp.SparsityPattern((8, 8), square)
                self.assertEqual(
                    [set(s) for s in symmetric.adjacency_graph()],
                    so.adjacency_graph(square),
                )

    def test_adjacency_needs_a_symmetric_pattern(self) -> None:
        """The adjacency graph of an unsymmetric pattern is refused."""
        with self.assertRaises(ValueError):
            sp.SparsityPattern((2, 2), [[1], []]).adjacency_graph()
        with self.assertRaises(ValueError):
            sp.SparsityPattern((2, 3), [[1], []]).adjacency_graph()

    def test_invalid_input_is_refused(self) -> None:
        """Wrong shapes, indices and types raise."""
        with self.assertRaises(ValueError):
            sp.SparsityPattern((2, 2), [[0]])
        with self.assertRaises(ValueError):
            sp.SparsityPattern((1, 2), [[2]])
        with self.assertRaises(ValueError):
            sp.SparsityPattern((1, 2), [[-1]])
        with self.assertRaises(TypeError):
            sp.SparsityPattern((1, 2), [[0.0]])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            sp.SparsityPattern((1, 2), [[True]])
        with self.assertRaises(TypeError):
            sp.SparsityPattern([1, 2], [[0]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sp.SparsityPattern((-1, 2), [])


class DetectionTests(unittest.TestCase):
    """Sparsity detection by dependency propagation."""

    def test_jacobian_patterns_equal_the_hand_patterns(self) -> None:
        """Forward and reverse propagation both return the derived pattern."""
        for name, problem, function in _jacobian_problems():
            hand = _pattern(problem)
            for mode in ("forward", "reverse"):
                with self.subTest(problem=name, mode=mode):
                    found = sp.jacobian_sparsity(
                        function, _point(problem.n, 7), mode=mode
                    )
                    self.assertEqual(found.pattern, hand)
                    self.assertEqual(found.kind, "jacobian")
                    self.assertEqual(found.mode, mode)
                    self.assertFalse(found.value_dependent)
                    self.assertGreater(found.operations, problem.n)

    def test_pattern_does_not_depend_on_the_point(self) -> None:
        """A program without branches has one pattern at every point."""
        for name, problem, function in _jacobian_problems():
            with self.subTest(problem=name):
                first = sp.jacobian_sparsity(function, _point(problem.n, 1))
                second = sp.jacobian_sparsity(function, _smooth_point(problem.n, 0.4))
                zero = sp.jacobian_sparsity(function, [0.0] * problem.n)
                self.assertEqual(first.pattern, second.pattern)
                self.assertEqual(first.pattern, zero.pattern)

    def test_every_nonzero_derivative_is_in_the_pattern(self) -> None:
        """No entry that the dense derivative finds nonzero is missing."""
        for name, problem, function in _jacobian_problems():
            with self.subTest(problem=name):
                x = _smooth_point(problem.n, 2.1)
                dense = jacobian(function, x)
                found = sp.jacobian_sparsity(function, x).pattern
                for i, row in enumerate(dense):
                    for j, value in enumerate(row):
                        if value != 0.0:
                            self.assertIn((i, j), found)

    def test_vanishing_derivatives_stay_structural(self) -> None:
        """An entry whose derivative is zero at the point is kept."""

        def function(x: Any) -> list[Any]:
            """Products and squares that vanish at the origin."""
            return [x[0] * x[1], x[0] ** 2, x[0] - x[0], admath.sin(x[1]) * 0.0]

        for mode in ("forward", "reverse"):
            with self.subTest(mode=mode):
                found = sp.jacobian_sparsity(function, [0.0, 0.0], mode=mode)
                self.assertEqual(found.pattern.rows, ((0, 1), (0,), (0,), (1,)))

    def test_constants_and_unused_inputs(self) -> None:
        """A constant output has an empty row; an unused input an empty column."""

        def function(x: Any) -> list[Any]:
            """Mix plain numbers with operands."""
            return [1.0, 2.0 * x[0], 3, x[2] / 4.0 + 1]

        for mode in ("forward", "reverse"):
            with self.subTest(mode=mode):
                found = sp.jacobian_sparsity(function, [0.5, 0.25, 2.0], mode=mode)
                self.assertEqual(found.pattern.rows, ((), (0,), (), (2,)))
                self.assertEqual(found.pattern.columns[1], ())

    def test_elementary_functions_propagate_dependencies(self) -> None:
        """Every supported function passes on the inputs of its arguments."""

        def function(x: Any) -> list[Any]:
            """One output per group of functions."""
            return [
                admath.exp(x[0]) + admath.log(x[1]),
                admath.sqrt(x[1]) * admath.tanh(x[2]),
                admath.atan2(x[0], x[2]),
                admath.hypot(x[0], x[1], x[2]),
                admath.fsum([x[0], 1.0, x[2]]),
                abs(x[1]) ** 1.5 + 2.0 ** x[0],
                x[2] ** x[1],
                -x[0] + (+x[2]),
                1.0 / x[1] - 3.0,
            ]

        expected = (
            (0, 1),
            (1, 2),
            (0, 2),
            (0, 1, 2),
            (0, 2),
            (0, 1),
            (1, 2),
            (0, 2),
            (1,),
        )
        for mode in ("forward", "reverse"):
            with self.subTest(mode=mode):
                found = sp.jacobian_sparsity(function, [0.5, 1.5, 0.75], mode=mode)
                self.assertEqual(found.pattern.rows, expected)
                self.assertFalse(found.value_dependent)

    def test_branches_mark_the_pattern_value_dependent(self) -> None:
        """A comparison is counted and the pattern follows the branch taken."""

        def function(x: Any) -> list[Any]:
            """Choose the formula from the sign of the first input."""
            if x[0] > 0:
                return [x[0] * x[1], x[1]]
            return [x[0], x[1] * x[2]]

        positive = sp.jacobian_sparsity(function, [1.0, 2.0, 3.0])
        negative = sp.jacobian_sparsity(function, [-1.0, 2.0, 3.0])
        self.assertEqual(positive.pattern.rows, ((0, 1), (1,)))
        self.assertEqual(negative.pattern.rows, ((0,), (1, 2)))
        for found in (positive, negative):
            self.assertTrue(found.value_dependent)
            self.assertEqual(found.comparisons, 1)
            self.assertEqual(found.value_reads, 0)
        result = sp.sparse_jacobian(function, [1.0, 2.0, 3.0])
        self.assertTrue(result.value_dependent)

    def test_reading_a_value_marks_the_pattern_value_dependent(self) -> None:
        """A read of the ordinary value is counted."""

        def function(x: Any) -> list[Any]:
            """Scale by a value taken out of the operand."""
            scale = x[0].value if hasattr(x[0], "value") else x[0]
            return [x[1] * scale]

        found = sp.jacobian_sparsity(function, [2.0, 3.0])
        self.assertTrue(found.value_dependent)
        self.assertGreaterEqual(found.value_reads, 1)
        self.assertEqual(found.pattern.rows, ((1,),))

    def test_conversion_to_a_plain_number_is_refused(self) -> None:
        """``float`` and ``int`` of an operand raise instead of losing an entry."""
        with self.assertRaises(AutodiffUnsupportedError):
            sp.jacobian_sparsity(lambda x: [math.exp(x[0])], [1.0])
        with self.assertRaises(AutodiffUnsupportedError):
            sp.jacobian_sparsity(lambda x: [int(x[0])], [1.0])
        with self.assertRaises(AutodiffUnsupportedError):
            sp.hessian_sparsity(lambda x: math.sin(x[0]), [1.0])
        with self.assertRaises(AutodiffUnsupportedError):
            sp.jacobian_sparsity(lambda x: [float(x[0])], [1.0], mode="reverse")

    def test_invalid_calls_are_refused(self) -> None:
        """Unknown modes and non-sequence outputs raise."""
        with self.assertRaises(ValueError):
            sp.jacobian_sparsity(lambda x: [x[0]], [1.0], mode="both")
        with self.assertRaises(TypeError):
            sp.jacobian_sparsity(lambda x: x[0], [1.0])
        with self.assertRaises(TypeError):
            sp.jacobian_sparsity(lambda x: ["a"], [1.0])

    def test_hessian_patterns_equal_the_hand_patterns(self) -> None:
        """The second-order propagation returns the derived pattern."""
        for name, problem in _hessian_problems():
            with self.subTest(problem=name):
                found = sp.hessian_sparsity(problem.function, _point(problem.n, 11))
                self.assertEqual(found.pattern, _pattern(problem))
                self.assertTrue(found.pattern.is_symmetric())
                self.assertEqual(found.kind, "hessian")
                self.assertEqual(found.mode, "second_order")
                self.assertFalse(found.value_dependent)

    def test_hessian_coupling_rules(self) -> None:
        """Sums couple nothing; products, quotients and functions couple."""
        cases = [
            ("linear", lambda x: 2 * x[0] + 3 * x[1] - x[2] / 4.0, ((), (), ())),
            ("product", lambda x: x[0] * x[1], ((1,), (0,), ())),
            ("square", lambda x: x[0] * x[0] + x[2], ((0,), (), ())),
            ("quotient", lambda x: x[0] / x[1], ((1,), (0, 1), ())),
            ("reciprocal", lambda x: 1.0 / x[2], ((), (), (2,))),
            ("function", lambda x: admath.sin(x[0] + x[2]), ((0, 2), (), (0, 2))),
            ("power", lambda x: x[0] ** x[1], ((0, 1), (0, 1), ())),
            ("integer power", lambda x: x[1] ** 3, ((), (1,), ())),
            ("scaled", lambda x: 5.0 * x[0] * x[2], ((2,), (), (0,))),
            ("fsum", lambda x: admath.fsum([x[0], x[1], x[2]]), ((), (), ())),
            ("constant", lambda x: 4.0, ((), (), ())),
        ]
        for name, function, expected in cases:
            with self.subTest(case=name):
                found = sp.hessian_sparsity(function, [0.5, 1.5, 0.75])
                self.assertEqual(found.pattern.rows, expected)

    def test_hessian_pattern_contains_every_nonzero_second_derivative(self) -> None:
        """No nonzero entry of the dense Hessian is missing."""
        for name, problem in _hessian_problems():
            with self.subTest(problem=name):
                x = _smooth_point(problem.n, 0.9)
                dense = hessian(problem.function, x)
                found = sp.hessian_sparsity(problem.function, x).pattern
                for i, row in enumerate(dense):
                    for j, value in enumerate(row):
                        if value != 0.0:
                            self.assertIn((i, j), found)

    def test_hessian_pattern_of_several_outputs_covers_each(self) -> None:
        """The pattern of a vector function contains that of every output."""

        def both(x: Any) -> list[Any]:
            """Two outputs with different couplings."""
            return [x[0] * x[1], x[2] ** 2]

        union = sp.hessian_sparsity(both, [1.0, 2.0, 0.5]).pattern
        first = sp.hessian_sparsity(lambda x: x[0] * x[1], [1.0, 2.0, 0.5]).pattern
        second = sp.hessian_sparsity(lambda x: x[2] ** 2, [1.0, 2.0, 0.5]).pattern
        self.assertEqual(union, first.union(second))


class ColoringTests(unittest.TestCase):
    """Greedy colorings checked by validators that share no code with them."""

    def test_colorings_are_valid_for_every_order(self) -> None:
        """Proper, star and acyclic colorings satisfy their definitions."""
        for seed in range(10):
            sets = so.seeded_graph(9, 14, seed)
            graph = _graph(sets)
            chromatic = so.chromatic_number(sets)
            degree = max(len(members) for members in sets)
            for order in sp.ORDERINGS:
                with self.subTest(seed=seed, order=order):
                    proper = sp.greedy_coloring(graph, order=order)
                    self.assertTrue(so.is_proper_coloring(sets, proper.colors))
                    self.assertGreaterEqual(proper.count, chromatic)
                    self.assertLessEqual(proper.count, degree + 1)
                    self.assertEqual(proper.kind, "proper")
                    self.assertEqual(proper.order, order)
                    star = sp.star_coloring(graph, order=order)
                    self.assertTrue(so.is_star_coloring(sets, star.colors))
                    self.assertEqual(star.kind, "star")
                    acyclic = sp.acyclic_coloring(graph, order=order)
                    self.assertTrue(so.is_acyclic_coloring(sets, acyclic.colors))
                    self.assertEqual(acyclic.kind, "acyclic")
                    self.assertGreaterEqual(acyclic.count, chromatic)
                    self.assertGreaterEqual(star.count, chromatic)
                    for coloring in (proper, star, acyclic):
                        self.assertEqual(
                            sorted(set(coloring.colors)), list(range(coloring.count))
                        )
                        groups = coloring.groups()
                        self.assertEqual(len(groups), coloring.count)
                        self.assertEqual(
                            sorted(v for group in groups for v in group),
                            list(range(9)),
                        )
                        for color, group in enumerate(groups):
                            for vertex in group:
                                self.assertEqual(coloring.colors[vertex], color)

    def test_a_star_coloring_is_acyclic_and_an_acyclic_one_proper(self) -> None:
        """The three kinds are nested, as the definitions require."""
        for seed in range(10):
            with self.subTest(seed=seed):
                sets = so.seeded_graph(8, 12, seed)
                graph = _graph(sets)
                star = sp.star_coloring(graph)
                self.assertTrue(so.is_acyclic_coloring(sets, star.colors))
                acyclic = sp.acyclic_coloring(graph)
                self.assertTrue(so.is_proper_coloring(sets, acyclic.colors))

    def test_validators_agree_with_brute_force_on_every_coloring(self) -> None:
        """The library validators and the oracle agree on all colorings."""
        for seed in range(6):
            sets = so.seeded_graph(5, 6, seed)
            graph = _graph(sets)
            accepted = {"proper": 0, "star": 0, "acyclic": 0}
            for colors in itertools.product(range(3), repeat=5):
                pairs = (
                    ("proper", sp.is_proper_coloring, so.is_proper_coloring),
                    ("star", sp.is_star_coloring, so.is_star_coloring),
                    ("acyclic", sp.is_acyclic_coloring, so.is_acyclic_coloring),
                )
                for kind, own, reference in pairs:
                    expected = reference(sets, colors)
                    accepted[kind] += expected
                    if own(graph, colors) != expected:
                        self.fail(f"{kind} validators differ: seed {seed}, {colors}")
            with self.subTest(seed=seed):
                self.assertGreaterEqual(accepted["proper"], accepted["acyclic"])
                self.assertGreaterEqual(accepted["acyclic"], accepted["star"])

    def test_validators_refuse_malformed_colorings(self) -> None:
        """A wrong length or a negative color is not a coloring."""
        graph = _graph([{1}, {0}])
        for validator in (
            sp.is_proper_coloring,
            sp.is_star_coloring,
            sp.is_acyclic_coloring,
        ):
            with self.subTest(validator=validator.__name__):
                self.assertTrue(validator(graph, (0, 1)))
                self.assertFalse(validator(graph, (0, 0)))
                self.assertFalse(validator(graph, (0,)))
                self.assertFalse(validator(graph, (0, -1)))

    def test_known_graphs(self) -> None:
        """Paths, cycles, complete graphs and stars get the known counts."""
        path = _graph([{1}, {0, 2}, {1, 3}, {2, 4}, {3, 5}, {4}])
        self.assertEqual(sp.greedy_coloring(path, order="natural").count, 2)
        self.assertEqual(sp.acyclic_coloring(path, order="natural").count, 2)
        self.assertEqual(sp.star_coloring(path, order="natural").count, 3)
        self.assertFalse(so.is_star_coloring([set(s) for s in path], (0, 1) * 3))
        cycle = _graph([{1, 4}, {0, 2}, {1, 3}, {2, 4}, {3, 0}])
        self.assertEqual(sp.greedy_coloring(cycle, order="natural").count, 3)
        self.assertEqual(sp.acyclic_coloring(cycle, order="natural").count, 3)
        square = _graph([{1, 3}, {0, 2}, {1, 3}, {2, 0}])
        self.assertEqual(sp.greedy_coloring(square, order="natural").count, 2)
        self.assertEqual(sp.acyclic_coloring(square, order="natural").count, 3)
        complete = _graph([set(range(5)) - {k} for k in range(5)])
        hub = _graph([set(range(1, 7))] + [{0}] * 6)
        for order in sp.ORDERINGS:
            with self.subTest(order=order):
                for routine in (
                    sp.greedy_coloring,
                    sp.star_coloring,
                    sp.acyclic_coloring,
                ):
                    self.assertEqual(routine(complete, order=order).count, 5)
                    self.assertEqual(routine(hub, order=order).count, 2)

    def test_degenerate_graphs(self) -> None:
        """No vertex gives no color; isolated vertices share one color."""
        for routine in (sp.greedy_coloring, sp.star_coloring, sp.acyclic_coloring):
            with self.subTest(routine=routine.__name__):
                empty = routine(())
                self.assertEqual((empty.colors, empty.count), ((), 0))
                isolated = routine(_graph([set(), set(), set()]))
                self.assertEqual((isolated.colors, isolated.count), ((0, 0, 0), 1))

    def test_static_orders(self) -> None:
        """Largest-first sorts by degree; smallest-last peels minimum degrees."""
        for seed in range(8):
            with self.subTest(seed=seed):
                sets = so.seeded_graph(9, 13, seed)
                graph = _graph(sets)
                self.assertEqual(sp.static_order(graph, "natural"), tuple(range(9)))
                largest = sp.static_order(graph, "largest_first")
                self.assertEqual(sorted(largest), list(range(9)))
                degrees = [len(sets[v]) for v in largest]
                self.assertEqual(degrees, sorted(degrees, reverse=True))
                smallest = sp.static_order(graph, "smallest_last")
                self.assertEqual(sorted(smallest), list(range(9)))
                for position in range(9):
                    kept = set(smallest[: position + 1])
                    inner = {v: len(sets[v] & kept) for v in kept}
                    self.assertEqual(inner[smallest[position]], min(inner.values()))

    def test_smallest_last_colors_a_tree_with_two_colors(self) -> None:
        """A tree has degeneracy one, so smallest-last needs two colors."""
        sets: list[set[int]] = [set() for _ in range(12)]
        for child in range(1, 12):
            parent = (child * 7 + 3) % child
            sets[child].add(parent)
            sets[parent].add(child)
        coloring = sp.greedy_coloring(_graph(sets), order="smallest_last")
        self.assertEqual(coloring.count, 2)
        self.assertTrue(so.is_proper_coloring(sets, coloring.colors))

    def test_column_and_row_partitions(self) -> None:
        """No row holds two columns of one color, for every order."""
        for seed in range(10):
            rows = so.seeded_sparse_rows(8, 10, 3, seed)
            pattern = sp.SparsityPattern((8, 10), rows)
            transposed = [list(row) for row in pattern.transpose().rows]
            for order in sp.ORDERINGS:
                with self.subTest(seed=seed, order=order):
                    columns = sp.column_coloring(pattern, order=order)
                    self.assertTrue(
                        so.is_structurally_orthogonal_partition(
                            rows, 10, columns.colors
                        )
                    )
                    self.assertTrue(sp.is_column_partition(pattern, columns.colors))
                    self.assertGreaterEqual(columns.count, 3)
                    self.assertTrue(
                        so.is_proper_coloring(
                            so.column_intersection_graph(rows, 10), columns.colors
                        )
                    )
                    by_rows = sp.row_coloring(pattern, order=order)
                    self.assertTrue(
                        so.is_structurally_orthogonal_partition(
                            transposed, 8, by_rows.colors
                        )
                    )

    def test_column_partition_validator_agrees_with_brute_force(self) -> None:
        """The partition validator and the oracle agree on all colorings."""
        for seed in range(6):
            rows = so.seeded_sparse_rows(4, 5, 2, seed)
            pattern = sp.SparsityPattern((4, 5), rows)
            for colors in itertools.product(range(3), repeat=5):
                expected = so.is_structurally_orthogonal_partition(rows, 5, colors)
                if sp.is_column_partition(pattern, colors) != expected:
                    self.fail(f"validators differ: seed {seed}, colors {colors}")
            self.assertFalse(sp.is_column_partition(pattern, (0, 1, 2)))

    def test_structured_patterns_need_the_known_number_of_groups(self) -> None:
        """Bands, blocks and arrowheads give the counts fixed by their rows."""
        for size in (5, 17, 60):
            with self.subTest(size=size):
                for lower, upper in ((1, 1), (2, 1), (0, 3)):
                    band = sp.SparsityPattern.banded(size, lower, upper)
                    self.assertEqual(
                        sp.column_coloring(band, order="natural").count,
                        lower + upper + 1,
                    )
                    self.assertEqual(
                        sp.row_coloring(band, order="natural").count,
                        lower + upper + 1,
                    )
                arrow = _pattern(so.ArrowheadProblem(size))
                self.assertEqual(sp.column_coloring(arrow).count, size)
                self.assertEqual(sp.row_coloring(arrow).count, size)
        blocks = _pattern(so.BlockDiagonalProblem(6, 4))
        self.assertEqual(sp.column_coloring(blocks).count, 4)
        diagonal = _pattern(so.DiagonalProblem(30))
        self.assertEqual(sp.column_coloring(diagonal).count, 1)

    def test_invalid_input_is_refused(self) -> None:
        """Unknown orders and malformed graphs raise."""
        graph = _graph([{1}, {0}])
        for routine in (sp.greedy_coloring, sp.star_coloring, sp.acyclic_coloring):
            with self.subTest(routine=routine.__name__):
                with self.assertRaises(ValueError):
                    routine(graph, order="random")
                with self.assertRaises(ValueError):
                    routine(_graph([{1}, set()]))
                with self.assertRaises(ValueError):
                    routine(_graph([{0}]))
                with self.assertRaises(ValueError):
                    routine(_graph([{3}, set()]))
        with self.assertRaises(ValueError):
            sp.column_coloring(sp.SparsityPattern.banded(3, 1, 1), order="random")
        with self.assertRaises(ValueError):
            sp.static_order(graph, "saturation")


def _integer_matrix(rows: list[list[int]], columns: int, seed: int) -> list[list[int]]:
    """Return a dense integer matrix with nonzero entries on the pattern."""
    matrix = [[0] * columns for _ in rows]
    for i, row in enumerate(rows):
        for j in row:
            matrix[i][j] = ((i * 31 + j * 17 + seed * 7) % 19) - 9 or 11
    return matrix


def _transpose(matrix: list[list[Any]]) -> list[list[Any]]:
    """Return the transpose of a list-of-lists matrix."""
    return [list(column) for column in zip(*matrix, strict=True)]


class RecoveryTests(unittest.TestCase):
    """Seed matrices and recovery from exactly computed compressed products."""

    def test_seed_matrix_matches_the_definition(self) -> None:
        """Entry ``(j, c)`` is one exactly when vertex ``j`` has color ``c``."""
        for colors in ((0, 1, 0, 2), (2, 2, 0), (0,), (1, -1, 0, -1)):
            with self.subTest(colors=colors):
                seeds = sp.seed_matrix(colors)
                self.assertEqual(
                    [list(row) for row in seeds],
                    [[float(v) for v in row] for row in so.seed_matrix(colors)],
                )
                for row, color in zip(seeds, colors, strict=True):
                    self.assertEqual(sum(row), 1.0 if color >= 0 else 0.0)
        self.assertEqual(sp.seed_matrix((0, 1), 4)[1], (0.0, 1.0, 0.0, 0.0))
        self.assertEqual(sp.seed_matrix(()), ())
        with self.assertRaises(ValueError):
            sp.seed_matrix((0, 3), 3)

    def test_jacobian_recovery_from_exact_products(self) -> None:
        """Every method returns the matrix whose products it was given."""
        patterns = [
            ("random", so.seeded_sparse_rows(8, 10, 3, seed), 10) for seed in range(6)
        ]
        patterns.append(("arrowhead", so.ArrowheadProblem(9).rows(), 9))
        patterns.append(("tridiagonal", so.TridiagonalProblem(9).rows(), 9))
        for case, (name, rows, columns) in enumerate(patterns):
            matrix = _integer_matrix(rows, columns, case)
            pattern = sp.SparsityPattern((len(rows), columns), rows)
            for method in sp.JACOBIAN_METHODS:
                with self.subTest(pattern=name, case=case, method=method):
                    plan = sp.plan_jacobian(pattern, method=method)
                    seeds = so.seed_matrix(plan.column_colors, plan.forward_directions)
                    weights = so.seed_matrix(plan.row_colors, plan.reverse_sweeps)
                    forward = so.matmul(matrix, seeds) if seeds[0] else []
                    reverse = (
                        so.matmul(_transpose(weights), matrix) if weights[0] else []
                    )
                    recovered = sp.recover_jacobian(plan, forward, reverse)
                    self.assertEqual(recovered.nnz, pattern.nnz)
                    self.assertEqual(
                        [list(row) for row in _dense(recovered)],
                        [[float(v) for v in row] for row in matrix],
                    )

    def test_plan_counts_and_choice(self) -> None:
        """The plan reports its sweeps and ``auto`` takes the fewest."""
        for seed in range(8):
            with self.subTest(seed=seed):
                rows = so.seeded_sparse_rows(8, 10, 3, seed)
                pattern = sp.SparsityPattern((8, 10), rows)
                auto = sp.plan_jacobian(pattern)
                counts = dict(auto.candidates)
                self.assertEqual(set(counts), {"forward", "reverse", "split"})
                self.assertEqual(auto.sweeps, min(counts.values()))
                self.assertEqual(counts[auto.method], auto.sweeps)
                self.assertEqual(
                    auto.sweeps, auto.forward_directions + auto.reverse_sweeps
                )
                for method in ("forward", "reverse", "split"):
                    plan = sp.plan_jacobian(pattern, method=method)
                    self.assertEqual(plan.method, method)
                    self.assertEqual(plan.sweeps, counts[method])
                    self.assertEqual(
                        max(plan.column_colors, default=-1) + 1,
                        plan.forward_directions,
                    )
                    self.assertEqual(
                        max(plan.row_colors, default=-1) + 1, plan.reverse_sweeps
                    )
                forward = sp.plan_jacobian(pattern, method="forward")
                unused = [j for j in range(10) if not pattern.columns[j]]
                self.assertEqual(
                    [j for j, c in enumerate(forward.column_colors) if c < 0],
                    unused,
                )
                filled = [
                    c if c >= 0 else forward.forward_directions + j
                    for j, c in enumerate(forward.column_colors)
                ]
                self.assertTrue(
                    so.is_structurally_orthogonal_partition(rows, 10, filled)
                )
                self.assertFalse(forward.by_reverse(0, rows[0][0]))
                reverse = sp.plan_jacobian(pattern, method="reverse")
                self.assertTrue(reverse.by_reverse(0, rows[0][0]))

    def test_split_takes_the_long_rows_out(self) -> None:
        """An arrowhead needs three sweeps whatever its size."""
        for size in (4, 9, 40, 150):
            with self.subTest(size=size):
                pattern = _pattern(so.ArrowheadProblem(size))
                plan = sp.plan_jacobian(pattern)
                self.assertEqual(plan.method, "split")
                self.assertEqual(plan.sweeps, 3)
                self.assertEqual(
                    dict(plan.candidates),
                    {"forward": size, "reverse": size, "split": 3},
                )
                self.assertEqual(len(plan.reverse_rows) + len(plan.forward_columns), 1)
                self.assertIn(
                    "no gain", sp.plan_jacobian(pattern, method="forward").reason
                )
                self.assertNotIn("no gain", plan.reason)

    def test_plan_options_are_validated(self) -> None:
        """Unknown methods and a split without rows are refused."""
        pattern = sp.SparsityPattern.banded(4, 1, 1)
        with self.assertRaises(ValueError):
            sp.plan_jacobian(pattern, method="best")
        with self.assertRaises(ValueError):
            sp.plan_jacobian(pattern, max_split=-1)
        with self.assertRaises(ValueError):
            sp.plan_jacobian(pattern, method="split", max_split=0)
        without = sp.plan_jacobian(pattern, max_split=0)
        self.assertEqual(
            {name for name, _ in without.candidates}, {"forward", "reverse"}
        )

    def _symmetric(self, sets: list[set[int]], seed: int) -> list[list[int]]:
        """Return a symmetric integer matrix on a graph plus its diagonal."""
        size = len(sets)
        matrix = [[0] * size for _ in range(size)]
        for i in range(size):
            matrix[i][i] = 3 + ((i * 5 + seed) % 7)
            for j in sets[i]:
                low, high = min(i, j), max(i, j)
                matrix[i][j] = ((low * 13 + high * 29 + seed * 3) % 17) - 8 or 9
        return matrix

    def test_hessian_recovery_from_exact_products(self) -> None:
        """Direct and substitution recovery return both triangles exactly."""
        for seed in range(10):
            sets = so.seeded_graph(9, 13, seed)
            graph = _graph(sets)
            matrix = self._symmetric(sets, seed)
            rows = [sorted(members | {k}) for k, members in enumerate(sets)]
            pattern = sp.SparsityPattern((9, 9), rows)
            cases = (
                ("direct", sp.star_coloring, sp.recover_hessian_direct),
                ("substitution", sp.acyclic_coloring, sp.recover_hessian_substitution),
            )
            for name, color, recover in cases:
                for order in sp.ORDERINGS:
                    with self.subTest(seed=seed, method=name, order=order):
                        coloring = color(graph, order=order)
                        product = so.matmul(matrix, so.seed_matrix(coloring.colors))
                        recovered = _dense(recover(pattern, coloring.colors, product))
                        self.assertEqual(
                            [list(row) for row in recovered],
                            [[float(v) for v in row] for row in matrix],
                        )

    def test_recovery_refuses_a_coloring_of_the_wrong_kind(self) -> None:
        """A coloring that does not determine the entries raises."""
        path = sp.SparsityPattern.banded(4, 1, 1)
        two_colors = (0, 1, 0, 1)
        matrix = [[2, 5, 0, 0], [5, 3, 7, 0], [0, 7, 4, 11], [0, 0, 11, 6]]
        product = so.matmul(matrix, so.seed_matrix(two_colors))
        with self.assertRaises(ValueError):
            sp.recover_hessian_direct(path, two_colors, product)
        recovered = sp.recover_hessian_substitution(path, two_colors, product)
        self.assertEqual(
            [list(row) for row in _dense(recovered)],
            [[float(v) for v in row] for row in matrix],
        )
        cycle = sp.SparsityPattern((4, 4), [[0, 1, 3], [0, 1, 2], [1, 2, 3], [0, 2, 3]])
        product = [[1.0, 2.0]] * 4
        with self.assertRaises(ValueError):
            sp.recover_hessian_substitution(cycle, two_colors, product)
        for recover in (sp.recover_hessian_direct, sp.recover_hessian_substitution):
            with self.subTest(recover=recover.__name__):
                with self.assertRaises(ValueError):
                    recover(path, (0, 0, 1, 2), [[0.0] * 3] * 4)
                with self.assertRaises(ValueError):
                    recover(
                        sp.SparsityPattern((2, 2), [[1], []]), (0, 1), [[0.0] * 2] * 2
                    )


class SparseJacobianTests(unittest.TestCase):
    """The Jacobian driver against analytic Jacobians."""

    def _assert_matches(self, result: Any, problem: Any, x: list[float]) -> None:
        """Compare every entry with the analytic Jacobian."""
        exact = problem.jacobian(x)
        dense = _dense(result.matrix)
        scale = max((abs(float(v)) for v in exact.values()), default=1.0)
        for i in range(problem.m):
            for j in range(problem.n):
                expected = float(exact.get((i, j), 0.0))
                self.assertAlmostEqual(
                    dense[i][j], expected, delta=1e-13 * max(scale, 1.0)
                )

    def test_every_method_reproduces_the_analytic_jacobian(self) -> None:
        """All methods and orders agree with the derived entries."""
        for name, problem, function in _jacobian_problems():
            x = _point(problem.n, 7)
            for method in sp.JACOBIAN_METHODS:
                with self.subTest(problem=name, method=method):
                    result = sp.sparse_jacobian(function, x, method=method)
                    self._assert_matches(result, problem, x)
                    self.assertEqual(result.matrix.nnz, _pattern(problem).nnz)
                    self.assertEqual(result.pattern_source, "detected")
                    self.assertFalse(result.value_dependent)
                    self.assertEqual(result.detection_evaluations, 1)
                    plan = result.plan
                    self.assertEqual(result.forward_directions, plan.forward_directions)
                    self.assertEqual(result.reverse_sweeps, plan.reverse_sweeps)
                    self.assertEqual(
                        result.function_evaluations,
                        max(
                            1,
                            (plan.forward_directions > 0) + (plan.reverse_sweeps > 0),
                        ),
                    )
                    values = [float(v) for v in function(x)]
                    for got, expected in zip(result.value, values, strict=True):
                        self.assertAlmostEqual(got, expected, delta=1e-12)
            for order in sp.ORDERINGS:
                with self.subTest(problem=name, order=order):
                    result = sp.sparse_jacobian(function, x, order=order)
                    self._assert_matches(result, problem, x)

    def test_agreement_with_the_dense_forward_mode(self) -> None:
        """At a general point the entries equal the dense derivative."""
        for name, problem, function in _jacobian_problems():
            x = _smooth_point(problem.n, 1.3)
            dense = jacobian(function, x)
            scale = max(abs(v) for row in dense for v in row)
            for method in ("forward", "reverse", "split"):
                with self.subTest(problem=name, method=method):
                    result = sp.sparse_jacobian(function, x, method=method)
                    self._assert_matches(result, problem, x)
                    sparse = _dense(result.matrix)
                    for i, row in enumerate(dense):
                        for j, value in enumerate(row):
                            self.assertAlmostEqual(
                                sparse[i][j], value, delta=1e-13 * max(scale, 1.0)
                            )

    def test_number_of_sweeps_is_independent_of_the_size(self) -> None:
        """A tridiagonal Jacobian needs three directions at every size."""
        for size in (3, 5, 50, 400):
            with self.subTest(pattern="tridiagonal", size=size):
                problem = so.TridiagonalProblem(size)
                result = sp.sparse_jacobian(problem.function, _point(size, 3))
                self.assertEqual(result.plan.method, "forward")
                self.assertEqual(result.forward_directions, 3)
                self.assertEqual(result.reverse_sweeps, 0)
                self.assertEqual(result.function_evaluations, 1)
                self._assert_matches(result, problem, _point(size, 3))
        for size in (4, 40, 200):
            with self.subTest(pattern="arrowhead", size=size):
                problem = so.ArrowheadProblem(size)
                result = sp.sparse_jacobian(problem.function, _point(size, 3))
                self.assertEqual(result.plan.method, "split")
                self.assertEqual(result.plan.sweeps, 3)
                self.assertEqual(result.function_evaluations, 2)
                self._assert_matches(result, problem, _point(size, 3))
        for size in (2, 30, 300):
            with self.subTest(pattern="diagonal", size=size):
                problem = so.DiagonalProblem(size)
                result = sp.sparse_jacobian(problem.function, _point(size, 3))
                self.assertEqual(result.plan.sweeps, 1)
        for blocks in (2, 9, 40):
            with self.subTest(pattern="block diagonal", blocks=blocks):
                problem = so.BlockDiagonalProblem(blocks, 3)
                result = sp.sparse_jacobian(problem.function, _point(problem.n, 3))
                self.assertEqual(result.plan.sweeps, 3)

    def test_structural_zeros_are_stored(self) -> None:
        """An entry that vanishes at the point is stored with the value zero."""
        problem = so.ArrowheadProblem(6)
        x = [1.0, 0.0, 2.0, 0.0, -1.0, 0.5]
        result = sp.sparse_jacobian(problem.function, x)
        self.assertEqual(result.matrix.nnz, _pattern(problem).nnz)
        self.assertIn(0.0, result.matrix.data)
        self._assert_matches(result, problem, x)

    def test_constant_outputs_and_empty_jacobians(self) -> None:
        """Plain numbers among the outputs give empty rows."""
        result = sp.sparse_jacobian(lambda x: [1.0, x[0] * 2.0, 3], [0.5, 0.25])
        self.assertEqual(result.value, (1.0, 1.0, 3.0))
        self.assertEqual(_dense(result.matrix), ((0.0, 0.0), (2.0, 0.0), (0.0, 0.0)))
        for method in sp.JACOBIAN_METHODS:
            with self.subTest(method=method):
                empty = sp.sparse_jacobian(
                    lambda x: [2.0, 5.0], [0.5, 0.25], method=method
                )
                self.assertEqual(empty.value, (2.0, 5.0))
                self.assertEqual(empty.matrix.nnz, 0)
                self.assertEqual(empty.matrix.shape, (2, 2))
                self.assertEqual(empty.plan.sweeps, 0)
                self.assertEqual(empty.function_evaluations, 1)
        single = sp.sparse_jacobian(lambda x: [x[0] ** 3], [2.0])
        self.assertEqual((single.value, _dense(single.matrix)), ((8.0,), ((12.0,),)))

    def test_supplied_pattern_is_checked(self) -> None:
        """A pattern that lacks an entry is refused; a larger one is used."""
        problem = so.TridiagonalProblem(8)
        x = _point(8, 5)
        rows = problem.rows()
        full = sp.SparsityPattern((8, 8), rows)
        short_rows = [list(row) for row in rows]
        short_rows[3].remove(4)
        short = sp.SparsityPattern((8, 8), short_rows)
        checked = sp.sparse_jacobian(problem.function, x, pattern=full)
        self.assertEqual(checked.pattern_source, "supplied, checked by detection")
        self.assertEqual(checked.detection_evaluations, 1)
        self.assertFalse(checked.value_dependent)
        self._assert_matches(checked, problem, x)
        with self.assertRaisesRegex(ValueError, r"\(3, 4\)"):
            sp.sparse_jacobian(problem.function, x, pattern=short)
        with self.assertRaisesRegex(ValueError, "row 3"):
            sp.sparse_jacobian(problem.function, x, pattern=short, check="probe")
        probed = sp.sparse_jacobian(problem.function, x, pattern=full, check="probe")
        self.assertEqual(probed.pattern_source, "supplied, checked by a product")
        self.assertEqual(probed.detection_evaluations, 1)
        self.assertIsNone(probed.value_dependent)
        self._assert_matches(probed, problem, x)
        trusted = sp.sparse_jacobian(problem.function, x, pattern=full, check="none")
        self.assertEqual(trusted.pattern_source, "supplied, unchecked")
        self.assertEqual(trusted.detection_evaluations, 0)
        self._assert_matches(trusted, problem, x)
        wide = sp.SparsityPattern.banded(8, 2, 2)
        larger = sp.sparse_jacobian(problem.function, x, pattern=wide)
        self.assertEqual(larger.matrix.nnz, wide.nnz)
        self.assertEqual(larger.plan.sweeps, 5)
        self._assert_matches(larger, problem, x)

    def test_an_unchecked_wrong_pattern_gives_a_wrong_matrix(self) -> None:
        """Without a check a missing entry is folded into another one."""
        problem = so.TridiagonalProblem(8)
        x = _point(8, 5)
        short_rows = [list(row) for row in problem.rows()]
        short_rows[3].remove(4)
        short = sp.SparsityPattern((8, 8), short_rows)
        result = sp.sparse_jacobian(problem.function, x, pattern=short, check="none")
        exact = problem.jacobian(x)
        row = _dense(result.matrix)[3]
        wrong = [j for j in range(8) if row[j] != float(exact.get((3, j), 0.0))]
        self.assertTrue(wrong)

    def test_invalid_calls_are_refused(self) -> None:
        """Unknown options, wrong shapes and wrong outputs raise."""
        problem = so.TridiagonalProblem(8)
        x = _point(8, 5)
        with self.assertRaises(ValueError):
            sp.sparse_jacobian(problem.function, x, method="best")
        with self.assertRaises(ValueError):
            sp.sparse_jacobian(problem.function, x, order="random")
        with self.assertRaises(ValueError):
            sp.sparse_jacobian(problem.function, x, check="maybe")
        with self.assertRaises(ValueError):
            sp.sparse_jacobian(
                problem.function, x, pattern=sp.SparsityPattern.banded(7, 1, 1)
            )
        with self.assertRaises(TypeError):
            sp.sparse_jacobian(problem.function, x, pattern=problem.rows())  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sp.sparse_jacobian(lambda v: v[0], [1.0])
        for check in ("probe", "none"):
            with self.subTest(check=check):
                with self.assertRaises(ValueError):
                    sp.sparse_jacobian(
                        problem.function,
                        x,
                        pattern=sp.SparsityPattern.banded(7, 1, 1, columns=8),
                        check=check,
                    )
                with self.assertRaises(ValueError):
                    sp.sparse_jacobian(
                        problem.function,
                        x,
                        pattern=sp.SparsityPattern.banded(8, 1, 1, columns=7),
                        check=check,
                    )
        with self.assertRaises(AutodiffUnsupportedError):
            sp.sparse_jacobian(lambda v: [math.exp(v[0])], [1.0])


def _chain_weights(size: int) -> list[float]:
    """Return edge weights that are large at both ends and small in the middle."""
    half = (size - 1) // 2
    weights = []
    for edge in range(size - 1):
        distance = min(edge, size - 2 - edge)
        exponent = max(8.0 - 16.0 * distance / max(half - 1, 1), -8.0)
        weights.append((1.0 + 0.1 * ((edge * 7) % 9)) * 10.0**exponent)
    return weights


class SparseHessianTests(unittest.TestCase):
    """The Hessian driver against analytic gradients and Hessians."""

    def _assert_matches(self, result: Any, problem: Any, x: list[float]) -> None:
        """Compare the Hessian, the gradient and the value with the analytic ones."""
        exact = problem.hessian(x)
        gradient = problem.gradient(x)
        dense = _dense(result.matrix)
        scale = max((abs(float(v)) for v in exact.values()), default=1.0)
        scale = max(scale, 1.0)
        for i in range(problem.n):
            self.assertAlmostEqual(
                result.gradient[i], float(gradient.get(i, 0.0)), delta=1e-12 * scale
            )
            for j in range(problem.n):
                self.assertAlmostEqual(
                    dense[i][j], float(exact.get((i, j), 0.0)), delta=1e-12 * scale
                )
                self.assertEqual(dense[i][j], dense[j][i])
        self.assertAlmostEqual(
            result.value, float(problem.function(x)), delta=1e-12 * scale
        )

    def test_both_methods_reproduce_the_analytic_hessian(self) -> None:
        """Direct and substitution recovery agree with the derived entries."""
        for name, problem in _hessian_problems():
            for method in sp.HESSIAN_METHODS:
                for order in sp.ORDERINGS:
                    for x in (_point(problem.n, 11), _smooth_point(problem.n, 0.2)):
                        with self.subTest(problem=name, method=method, order=order):
                            result = sp.sparse_hessian(
                                problem.function, x, method=method, order=order
                            )
                            self._assert_matches(result, problem, x)
                            self.assertEqual(result.method, method)
                            self.assertEqual(result.matrix.nnz, _pattern(problem).nnz)
                            self.assertEqual(result.directions, result.coloring.count)
                            self.assertEqual(result.function_evaluations, 1)
                            self.assertEqual(result.detection_evaluations, 1)
                            self.assertEqual(result.pattern_source, "detected")
                            sets = so.adjacency_graph(problem.rows())
                            validator = (
                                so.is_star_coloring
                                if method == "direct"
                                else so.is_acyclic_coloring
                            )
                            self.assertTrue(validator(sets, result.coloring.colors))

    def test_agreement_with_the_dense_forward_mode(self) -> None:
        """At a general point the entries equal the dense second derivative."""
        for name, problem in _hessian_problems():
            x = _smooth_point(problem.n, 2.6)
            dense = hessian(problem.function, x)
            scale = max(1.0, max(abs(v) for row in dense for v in row))
            for method in sp.HESSIAN_METHODS:
                with self.subTest(problem=name, method=method):
                    sparse = _dense(
                        sp.sparse_hessian(problem.function, x, method=method).matrix
                    )
                    for i, row in enumerate(dense):
                        for j, value in enumerate(row):
                            self.assertAlmostEqual(
                                sparse[i][j], value, delta=1e-12 * scale
                            )

    def test_number_of_directions_is_independent_of_the_size(self) -> None:
        """A chain needs three directions directly and two by substitution."""
        for size in (4, 30, 200):
            with self.subTest(function="chained rosenbrock", size=size):
                problem = so.ChainedRosenbrock(size)
                x = _point(size, 3)
                direct = sp.sparse_hessian(problem.function, x)
                substitution = sp.sparse_hessian(
                    problem.function, x, method="substitution"
                )
                self.assertEqual(direct.directions, 3)
                self.assertEqual(substitution.directions, 2)
                self._assert_matches(direct, problem, x)
                self._assert_matches(substitution, problem, x)
        for size in (3, 25, 120):
            with self.subTest(function="arrow", size=size):
                problem = so.ArrowFunction(size)
                x = _point(size, 3)
                for method in sp.HESSIAN_METHODS:
                    result = sp.sparse_hessian(problem.function, x, method=method)
                    self.assertEqual(result.directions, 2)
                    self._assert_matches(result, problem, x)

    def test_substitution_never_needs_more_colors_here(self) -> None:
        """On the verification problems substitution uses at most as many colors."""
        for name, problem in _hessian_problems():
            with self.subTest(problem=name):
                x = _point(problem.n, 11)
                direct = sp.sparse_hessian(problem.function, x)
                substitution = sp.sparse_hessian(
                    problem.function, x, method="substitution"
                )
                self.assertLessEqual(substitution.directions, direct.directions)

    def test_functions_without_curvature(self) -> None:
        """A linear function has an empty Hessian and the right gradient."""
        for method in sp.HESSIAN_METHODS:
            with self.subTest(method=method):
                linear = sp.sparse_hessian(
                    lambda v: 2 * v[0] + 3 * v[1], [1.0, 2.0], method=method
                )
                self.assertEqual(linear.matrix.nnz, 0)
                self.assertEqual(linear.matrix.shape, (2, 2))
                self.assertEqual((linear.value, linear.gradient), (8.0, (2.0, 3.0)))
                constant = sp.sparse_hessian(lambda v: 4.0, [1.0, 2.0], method=method)
                self.assertEqual(constant.matrix.nnz, 0)
                self.assertEqual((constant.value, constant.gradient), (4.0, (0.0, 0.0)))
                separable = sp.sparse_hessian(
                    lambda v: v[0] ** 3 + 2.0 * v[1] ** 2, [1.5, 2.0], method=method
                )
                self.assertEqual(separable.directions, 1)
                self.assertEqual(_dense(separable.matrix), ((9.0, 0.0), (0.0, 4.0)))

    def test_supplied_pattern_is_checked(self) -> None:
        """A pattern that lacks a coupling or is unsymmetric is refused."""

        def function(v: Any) -> Any:
            """Couple the two inputs."""
            return v[0] * v[1] + v[0] ** 2

        point = [1.0, 2.0]
        full = sp.SparsityPattern.dense((2, 2))
        checked = sp.sparse_hessian(function, point, pattern=full)
        self.assertEqual(checked.pattern_source, "supplied, checked by detection")
        self.assertEqual(_dense(checked.matrix), ((2.0, 1.0), (1.0, 0.0)))
        self.assertEqual(checked.matrix.nnz, 4)
        trusted = sp.sparse_hessian(function, point, pattern=full, check="none")
        self.assertEqual(trusted.pattern_source, "supplied, unchecked")
        self.assertEqual(trusted.detection_evaluations, 0)
        self.assertIsNone(trusted.value_dependent)
        self.assertEqual(_dense(trusted.matrix), ((2.0, 1.0), (1.0, 0.0)))
        with self.assertRaisesRegex(ValueError, r"\(0, 1\)"):
            sp.sparse_hessian(
                function, point, pattern=sp.SparsityPattern((2, 2), [[0], [1]])
            )
        with self.assertRaises(ValueError):
            sp.sparse_hessian(
                function,
                point,
                pattern=sp.SparsityPattern((2, 2), [[0, 1], []]),
                check="none",
            )
        with self.assertRaises(ValueError):
            sp.sparse_hessian(
                function,
                point,
                pattern=sp.SparsityPattern.dense((3, 3)),
                check="none",
            )
        with self.assertRaises(ValueError):
            sp.sparse_hessian(function, point, check="probe")
        with self.assertRaises(ValueError):
            sp.sparse_hessian(function, point, method="indirect")
        with self.assertRaises(ValueError):
            sp.sparse_hessian(function, point, order="random")

    def test_substitution_loses_small_entries_next_to_large_ones(self) -> None:
        """Substitution subtracts recovered entries; direct recovery does not.

        The chain couples neighbours with weights from ``1e8`` at both ends
        down to ``1e-8`` in the middle. Direct recovery copies each weight.
        Substitution reaches the middle through differences of large numbers:
        its absolute error stays near the rounding of the largest entry, so
        the small entries lose all their digits. This is the documented
        limit of the method, not a defect of the implementation.
        """
        for size in (8, 32, 128):
            with self.subTest(size=size):
                weights = _chain_weights(size)

                def function(x: Any, weights: list[float] = weights) -> Any:
                    """Sum of weighted products of neighbours."""
                    total = x[0] * 0.0
                    for edge, weight in enumerate(weights):
                        total = total + weight * x[edge] * x[edge + 1]
                    return total

                point = [0.3 + 0.01 * k for k in range(size)]
                errors = {}
                for method in sp.HESSIAN_METHODS:
                    dense = _dense(
                        sp.sparse_hessian(function, point, method=method).matrix
                    )
                    absolute = max(
                        abs(dense[k][k + 1] - weights[k]) for k in range(size - 1)
                    )
                    relative = max(
                        abs(dense[k][k + 1] - weights[k]) / weights[k]
                        for k in range(size - 1)
                    )
                    errors[method] = (absolute, relative)
                self.assertEqual(errors["direct"], (0.0, 0.0))
                largest = max(weights)
                self.assertLessEqual(
                    errors["substitution"][0], 4.0 * size * 2.0**-53 * largest
                )
                self.assertGreater(errors["substitution"][1], 1e-3)


if __name__ == "__main__":
    unittest.main()
