"""Lie algebras against tables from the literature, and series of brackets."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.numerics import admath
from uncertis.numerics.lie import (
    LieAlgebra,
    baker_campbell_hausdorff,
    bracket_bound,
    cartan_subalgebra,
    classify,
    familiar_name,
    generated_algebra,
    group_law,
    logarithm_of_product,
    named_algebra,
    product_series,
    root_system,
    splitting_error,
    zassenhaus,
)
from uncertis.numerics.lie import series as series_module
from uncertis.numerics.linalg import _subspaces as exact
from uncertis.numerics.linalg import matrix_exponential
from uncertis.numerics.verified import Interval, verified_integral

HALF = Fraction(1, 2)


def small(*entries):
    """Return an algebra ``e1, e2, ...`` from pairs of numbers and brackets."""
    size, *brackets = entries
    names = [f"e{i + 1}" for i in range(size)]
    table = {
        (f"e{i}", f"e{j}"): {f"e{k}": v for k, v in row.items()}
        for (i, j), row in brackets
    }
    return LieAlgebra.from_brackets(names, table)


# The real algebras with 3 and 4 dimensions that do not split (Mubarakzyanov 1963, in
# the numbering of Patera, Sharp, Winternitz and Zassenhaus 1976). Behind each:
# dimensions of the derived algebra, the center and the nilradical, and the number of
# invariants.
LOW_DIMENSIONS = {
    "3.1": (small(3, ((2, 3), {1: 1})), (1, 1, 3, 1)),
    "3.2": (small(3, ((1, 3), {1: 1}), ((2, 3), {1: 1, 2: 1})), (2, 0, 2, 1)),
    "3.3": (small(3, ((1, 3), {1: 1}), ((2, 3), {2: 1})), (2, 0, 2, 1)),
    "3.4": (small(3, ((1, 3), {1: 1}), ((2, 3), {2: -1})), (2, 0, 2, 1)),
    "3.5": (small(3, ((1, 3), {1: 1}), ((2, 3), {2: HALF})), (2, 0, 2, 1)),
    "3.6": (small(3, ((1, 3), {2: -1}), ((2, 3), {1: 1})), (2, 0, 2, 1)),
    "3.7": (small(3, ((1, 3), {1: 2, 2: -1}), ((2, 3), {1: 1, 2: 2})), (2, 0, 2, 1)),
    "3.8": (
        small(3, ((1, 3), {2: -2}), ((1, 2), {1: 1}), ((2, 3), {3: 1})),
        (3, 0, 0, 1),
    ),
    "3.9": (
        small(3, ((1, 2), {3: 1}), ((2, 3), {1: 1}), ((3, 1), {2: 1})),
        (3, 0, 0, 1),
    ),
    "4.1": (small(4, ((2, 4), {1: 1}), ((3, 4), {2: 1})), (2, 1, 4, 2)),
    "4.2": (
        small(4, ((1, 4), {1: 3}), ((2, 4), {2: 1}), ((3, 4), {2: 1, 3: 1})),
        (3, 0, 3, 2),
    ),
    "4.3": (small(4, ((1, 4), {1: 1}), ((3, 4), {2: 1})), (2, 1, 3, 2)),
    "4.4": (
        small(4, ((1, 4), {1: 1}), ((2, 4), {1: 1, 2: 1}), ((3, 4), {2: 1, 3: 1})),
        (3, 0, 3, 2),
    ),
    "4.5": (
        small(4, ((1, 4), {1: 1}), ((2, 4), {2: HALF}), ((3, 4), {3: -HALF})),
        (3, 0, 3, 2),
    ),
    "4.6": (
        small(4, ((1, 4), {1: 2}), ((2, 4), {2: 1, 3: -1}), ((3, 4), {2: 1, 3: 1})),
        (3, 0, 3, 2),
    ),
    "4.7": (
        small(
            4,
            ((2, 3), {1: 1}),
            ((1, 4), {1: 2}),
            ((2, 4), {2: 1}),
            ((3, 4), {2: 1, 3: 1}),
        ),
        (3, 0, 3, 0),
    ),
    "4.8": (
        small(4, ((2, 3), {1: 1}), ((2, 4), {2: 1}), ((3, 4), {3: -1})),
        (3, 1, 3, 2),
    ),
    "4.9": (
        small(
            4,
            ((2, 3), {1: 1}),
            ((1, 4), {1: Fraction(3, 2)}),
            ((2, 4), {2: 1}),
            ((3, 4), {3: HALF}),
        ),
        (3, 0, 3, 0),
    ),
    "4.10": (
        small(4, ((2, 3), {1: 1}), ((2, 4), {3: -1}), ((3, 4), {2: 1})),
        (3, 1, 3, 2),
    ),
    "4.11": (
        small(
            4,
            ((2, 3), {1: 1}),
            ((1, 4), {1: 4}),
            ((2, 4), {2: 2, 3: -1}),
            ((3, 4), {2: 1, 3: 2}),
        ),
        (3, 0, 3, 0),
    ),
    "4.12": (
        small(
            4,
            ((1, 3), {1: 1}),
            ((2, 3), {2: 1}),
            ((1, 4), {2: -1}),
            ((2, 4), {1: 1}),
        ),
        (2, 0, 2, 0),
    ),
}

# Name, dimension, type of the Levi factor, dimensions of radical and nilradical,
# signature of the Killing form.
NAMED = (
    ("so(3)", 3, ("A1",), 0, 0, (0, 3, 0)),
    ("so(4)", 6, ("A1", "A1"), 0, 0, (0, 6, 0)),
    ("so(5)", 10, ("B2",), 0, 0, (0, 10, 0)),
    ("so(6)", 15, ("A3",), 0, 0, (0, 15, 0)),
    ("so(7)", 21, ("B3",), 0, 0, (0, 21, 0)),
    ("so(8)", 28, ("D4",), 0, 0, (0, 28, 0)),
    ("so(2,1)", 3, ("A1",), 0, 0, (2, 1, 0)),
    ("so(3,1)", 6, ("A1", "A1"), 0, 0, (3, 3, 0)),
    ("so(3,2)", 10, ("B2",), 0, 0, (6, 4, 0)),
    ("so(4,2)", 15, ("A3",), 0, 0, (8, 7, 0)),
    ("sl(2)", 3, ("A1",), 0, 0, (2, 1, 0)),
    ("sl(3)", 8, ("A2",), 0, 0, (5, 3, 0)),
    ("sl(4)", 15, ("A3",), 0, 0, (9, 6, 0)),
    ("sl(5)", 24, ("A4",), 0, 0, (14, 10, 0)),
    ("su(2)", 3, ("A1",), 0, 0, (0, 3, 0)),
    ("su(3)", 8, ("A2",), 0, 0, (0, 8, 0)),
    ("su(4)", 15, ("A3",), 0, 0, (0, 15, 0)),
    ("sp(2)", 3, ("A1",), 0, 0, (2, 1, 0)),
    ("sp(4)", 10, ("B2",), 0, 0, (6, 4, 0)),
    ("sp(6)", 21, ("C3",), 0, 0, (12, 9, 0)),
    ("gl(3)", 9, ("A2",), 1, 1, (5, 3, 1)),
    ("se(2)", 3, (), 3, 2, (0, 1, 2)),
    ("se(3)", 6, ("A1",), 3, 3, (0, 3, 3)),
    ("se(4)", 10, ("A1", "A1"), 4, 4, (0, 6, 4)),
    ("se_2(3)", 9, ("A1",), 6, 6, (0, 3, 6)),
    ("gal(3)", 10, ("A1",), 7, 7, (0, 3, 7)),
    ("aff(1)", 2, (), 2, 1, (1, 0, 1)),
    ("aff(2)", 6, ("A1",), 3, 2, (3, 1, 2)),
    ("t(3)", 6, (), 6, 4, (2, 0, 4)),
    ("n(4)", 6, (), 6, 6, (0, 0, 6)),
    ("heis(1)", 3, (), 3, 3, (0, 0, 3)),
    ("heis(3)", 7, (), 7, 7, (0, 0, 7)),
    ("r(3)", 3, (), 3, 3, (0, 0, 3)),
)


def random_basis(algebra, rng):
    """Return the algebra in a random basis with small integers."""
    n = algebra.dimension
    while True:
        rows = [[rng.randint(-2, 2) for _ in range(n)] for _ in range(n)]
        if exact.Echelon(n, rows).dimension == n:
            return algebra.changed_basis(rows, [f"b{i}" for i in range(n)])


def octonion_derivations():
    """Return matrices of the maps that keep the cross product of seven dimensions."""
    lines = (
        (0, 1, 2),
        (0, 3, 4),
        (0, 6, 5),
        (1, 3, 5),
        (1, 4, 6),
        (2, 3, 6),
        (2, 5, 4),
    )
    product = {}
    for a, b, c in lines:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            product[i, j] = (k, 1)
            product[j, i] = (k, -1)
    rows = []
    for i, j in itertools.combinations(range(7), 2):
        k, sign = product[i, j]
        for r in range(7):
            # (D (e_i x e_j) - D e_i x e_j - e_i x D e_j)_r = 0
            row = {}
            row[7 * r + k] = row.get(7 * r + k, 0) + Fraction(sign)
            for m in range(7):
                if m != j and product[m, j][0] == r:
                    row[7 * m + i] = row.get(7 * m + i, 0) - Fraction(product[m, j][1])
                if m != i and product[i, m][0] == r:
                    row[7 * m + j] = row.get(7 * m + j, 0) - Fraction(product[i, m][1])
            rows.append({c: v for c, v in row.items() if v})
    return [
        [list(v[7 * r : 7 * r + 7]) for r in range(7)]
        for v in exact.null_space(rows, 49)
    ]


class StructureTests(unittest.TestCase):
    """The parts of an algebra against tables."""

    def test_low_dimensions(self) -> None:
        """Low dimensions."""
        for name, (algebra, wanted) in LOW_DIMENSIONS.items():
            with self.subTest(name):
                series = algebra.derived_series()
                found = (
                    len(series[1]) if len(series) > 1 else algebra.dimension,
                    len(algebra.center()),
                    len(algebra.nilradical()),
                    algebra.index(),
                )
                self.assertEqual(found, wanted)
                self.assertEqual(algebra.is_solvable, name not in ("3.8", "3.9"))
                self.assertEqual(algebra.is_nilpotent, name in ("3.1", "4.1"))

    def test_named_algebras(self) -> None:
        """Named algebras."""
        for name, dimension, kind, radical, nilradical, signature in NAMED:
            with self.subTest(name):
                found = classify(named_algebra(name))
                self.assertEqual(found.dimension, dimension)
                self.assertEqual(found.type, kind)
                self.assertEqual(found.radical, radical)
                self.assertEqual(found.nilradical, nilradical)
                self.assertEqual(found.signature, signature)
                compact = signature == (0, dimension, 0) or name == "r(3)"
                self.assertEqual(found.invariant_metric, compact)

    def test_results_do_not_depend_on_the_basis(self) -> None:
        """Results do not depend on the basis."""
        rng = random.Random(11)
        chosen = [a for a, _ in LOW_DIMENSIONS.values()]
        chosen += [named_algebra(n) for n in ("so(4)", "se(3)", "aff(2)", "sl(3)")]
        for number, algebra in enumerate(chosen * 2):
            with self.subTest(number):
                self.assertEqual(
                    classify(random_basis(algebra, rng)), classify(algebra)
                )

    def test_the_exceptional_algebra_with_14_dimensions(self) -> None:
        """The exceptional algebra with 14 dimensions."""
        algebra = LieAlgebra.from_matrices(octonion_derivations())
        self.assertEqual(algebra.dimension, 14)
        roots = root_system(algebra)
        self.assertEqual(roots.type, ("G2",))
        self.assertEqual(algebra.signature(), (0, 14, 0))
        order = (1, 0) if roots.representation_dimension((1, 0)) == 7 else (0, 1)
        self.assertEqual(roots.representation_dimension(order), 7)
        self.assertEqual(roots.representation_dimension(order[::-1]), 14)

    def test_levi_factor_with_a_radical_that_does_not_commute(self) -> None:
        """Levi factor with a radical that does not commute."""
        algebra = LieAlgebra.from_brackets(
            "hefqpz",
            {
                ("h", "e"): {"e": 2},
                ("h", "f"): {"f": -2},
                ("e", "f"): {"h": 1},
                ("h", "q"): {"q": 1},
                ("h", "p"): {"p": -1},
                ("e", "p"): {"q": 1},
                ("f", "q"): {"p": 1},
                ("q", "p"): {"z": 1},
            },
        )
        rng = random.Random(3)
        for _ in range(10):
            changed = random_basis(algebra, rng)
            factor, radical = changed.levi_decomposition()
            closed = changed.subalgebra(factor)
            self.assertEqual((closed.dimension, len(radical)), (3, 3))
            self.assertTrue(closed.is_semisimple)
            self.assertEqual(changed.subalgebra(radical).nilpotency_class, 2)
            # The factor and the radical span everything.
            both = exact.Echelon(6, (*factor, *radical))
            self.assertEqual(both.dimension, 6)

    def test_cartan_subalgebra(self) -> None:
        """Cartan subalgebra."""
        for name, rank in (("so(7)", 3), ("sl(4)", 3), ("se(3)", 2), ("heis(2)", 5)):
            algebra = named_algebra(name)
            found = cartan_subalgebra(algebra)
            self.assertEqual(len(found), rank)
            self.assertEqual(algebra.normalizer(found), found)

    def test_dimensions_of_representations(self) -> None:
        """Dimensions of representations."""
        roots = root_system(named_algebra("sl(3)"))
        for weight, size in (((0, 0), 1), ((1, 0), 3), ((1, 1), 8), ((3, 0), 10)):
            self.assertEqual(roots.representation_dimension(weight), size)
        spin = root_system(named_algebra("so(8)"))
        sizes = sorted(
            spin.representation_dimension([int(i == j) for j in range(4)])
            for i in range(4)
        )
        self.assertEqual(sizes, [8, 8, 8, 28])
        with self.assertRaises(ValueError):
            roots.representation_dimension((1, -1))

    def test_invariants_are_conserved(self) -> None:
        """Invariants are conserved."""
        algebra = named_algebra("se(3)")
        self.assertEqual(algebra.index(), 2)
        first, second = algebra.invariants(2)
        rng = random.Random(4)
        m = [Fraction(rng.randint(-9, 9), 7) for _ in range(6)]
        for polynomial in (first, second):
            slope = []
            for j in range(6):
                value = Fraction(0)
                for power, factor in polynomial.items():
                    if power[j]:
                        term = factor * power[j]
                        for i, p in enumerate(power):
                            term *= m[i] ** (p - (i == j))
                        value += term
                slope.append(value)
            for i in range(6):
                change = sum(
                    algebra.constant(i, j, k) * m[k] * slope[j]
                    for j in range(6)
                    for k in range(6)
                )
                self.assertEqual(change, 0)
        self.assertEqual(algebra.invariants(1), ())

    def test_forms_and_derivations(self) -> None:
        """Forms and derivations."""
        self.assertEqual(len(named_algebra("se(3)").invariant_forms()), 2)
        self.assertEqual(len(named_algebra("so(3)").invariant_forms()), 1)
        # All derivations of a semisimple algebra are brackets.
        self.assertEqual(len(named_algebra("sl(3)").derivations()), 8)
        self.assertEqual(len(named_algebra("heis(1)").derivations()), 6)
        # Rotations, translations and one scaling of the translations.
        self.assertEqual(len(named_algebra("se(3)").derivations()), 7)

    def test_parts_and_sums(self) -> None:
        """Parts and sums."""
        motions = named_algebra("se(3)")
        shifts = [motions.vector(**{f"p{i}": 1}) for i in (1, 2, 3)]
        self.assertEqual(classify(motions.quotient(shifts)).type, ("A1",))
        with self.assertRaises(ValueError):
            motions.quotient([motions.vector(r1=1)])
        both = named_algebra("so(3)").direct_sum(named_algebra("so(3)"))
        self.assertEqual(both.names[3], "r1'")
        self.assertEqual(classify(both).type, ("A1", "A1"))
        plane = motions.subalgebra(
            [motions.vector(r3=1), motions.vector(p1=1)], ("turn", "x", "y")
        )
        self.assertEqual(classify(plane), classify(named_algebra("se(2)")))
        self.assertIsNotNone(plane.matrices)

    def test_generated_algebra(self) -> None:
        """Generated algebra."""
        grid = named_algebra("sl(3)").matrices
        assert grid is not None
        found = generated_algebra([grid[2], grid[5], grid[6]])
        self.assertEqual(found.dimension, 8)
        self.assertEqual(classify(found).type, ("A2",))
        with self.assertRaises(ValueError):
            generated_algebra([grid[2], grid[5], grid[6]], largest=5)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        with self.assertRaisesRegex(ValueError, "Jacobi"):
            small(3, ((1, 2), {3: 1}), ((2, 3), {1: 1}), ((1, 3), {1: 1}))
        with self.assertRaisesRegex(ValueError, "leaves the span"):
            LieAlgebra.from_matrices([[[0, 1], [0, 0]], [[0, 0], [1, 0]]])
        with self.assertRaisesRegex(ValueError, "depend"):
            LieAlgebra.from_matrices([[[0, 1], [0, 0]], [[0, 2], [0, 0]]])
        with self.assertRaisesRegex(ValueError, "itself"):
            LieAlgebra.from_brackets("xy", {("x", "x"): {"y": 1}})
        with self.assertRaisesRegex(ValueError, "unknown"):
            LieAlgebra.from_brackets("xy", {("x", "u"): {"y": 1}})
        with self.assertRaisesRegex(ValueError, "another bracket"):
            LieAlgebra(
                ("a", "b"),
                {(0, 1): {0: Fraction(1)}},
                (((0, 1), (0, 0)), ((0, 0), (0, 0))),
            )
        for name in ("so(x)", "e(8)", "sp(3)", "sl(1)", "su(2,1)", "gl_2(3)"):
            with self.assertRaises(ValueError):
                named_algebra(name)
        with self.assertRaisesRegex(ValueError, "semisimple"):
            root_system(named_algebra("se(3)"))
        with self.assertRaises(ValueError):
            named_algebra("so(3)").bracket((1, 2), (1, 2, 3))

    def test_floats_count_with_their_binary_value(self) -> None:
        """Floats count with their binary value."""
        algebra = LieAlgebra.from_brackets("xy", {("x", "y"): {"y": 0.1}})
        self.assertEqual(algebra.constant(0, 1, 1), Fraction(0.1))
        self.assertNotEqual(algebra.constant(0, 1, 1), Fraction(1, 10))
        self.assertEqual(algebra.bracket((1.0, 0.0), (0.0, 2.0)), (0.0, 0.2))

    def test_familiar_names(self) -> None:
        """Names follow from invariants, also in another basis."""
        same = "so(3) so(4) so(3,1) so(2,2) so(5) so(4,1) so(3,2) so(5,1) so(4,2) "
        same += "so(3,3) sl(2) sl(3) su(3) se(2) se(3) se_2(3) heis(1) heis(2)"
        for name in same.split():
            self.assertEqual(familiar_name(named_algebra(name)), name)
        others = {
            "su(2)": "so(3)",
            "sl(4)": "so(3,3)",
            "su(4)": "so(6)",
            "sp(4)": "so(3,2)",
            "gl(3)": "sl(3) + R",
            "r(1)": "R",
            "r(4)": "R^4",
            "gal(3)": "so(3) with a nilpotent radical of dimension 7",
            "aff(2)": "sl(2) with a solvable radical of dimension 3",
            "t(3)": "solvable, dimension 6",
        }
        for name, wanted in others.items():
            self.assertEqual(familiar_name(named_algebra(name)), wanted)
        product = named_algebra("so(3)").direct_sum(named_algebra("r(3)"))
        self.assertEqual(familiar_name(product), "so(3) + R^3")
        # Two radicals of dimension six: only one of them has no center.
        product = named_algebra("se(3)").direct_sum(named_algebra("r(3)"))
        self.assertEqual(
            familiar_name(product), "so(3) with an abelian radical of dimension 6"
        )
        moving = LieAlgebra.from_brackets(
            "abc", {("a", "b"): {"c": 1}, ("a", "c"): {"b": 1}}
        )
        self.assertEqual(familiar_name(moving), "e(1,1)")
        spiral = LieAlgebra.from_brackets(
            "abc", {("a", "b"): {"c": 1, "b": 1}, ("a", "c"): {"b": -1, "c": 1}}
        )
        self.assertEqual(familiar_name(spiral), "solvable, dimension 3")
        random_ = random.Random(5)
        for name in ("so(3,1)", "se(3)", "se(2)", "su(3)"):
            algebra = random_basis(named_algebra(name), random_)
            self.assertEqual(familiar_name(algebra), name)


def triangular(size, rng):
    """Return a random strictly upper triangular matrix of small fractions."""
    return [
        [
            Fraction(rng.randint(-3, 3), rng.randint(1, 3)) if j > i else Fraction(0)
            for j in range(size)
        ]
        for i in range(size)
    ]


def times(a, b):
    """Return the product of two matrices."""
    return [
        [
            sum(x * y for x, y in zip(row, column, strict=True))
            for column in zip(*b, strict=True)
        ]
        for row in a
    ]


def nilpotent_series(matrix, coefficient):
    """Return ``sum_k coefficient(k) matrix^k`` for a nilpotent matrix."""
    size = len(matrix)
    power = [[Fraction(i == j) for j in range(size)] for i in range(size)]
    total = [[coefficient(0) * v for v in row] for row in power]
    for k in range(1, size):
        power = times(power, matrix)
        total = [
            [t + coefficient(k) * v for t, v in zip(r, s, strict=True)]
            for r, s in zip(total, power, strict=True)
        ]
    return total


def exponential(matrix):
    """Return the exponential of a nilpotent matrix, exactly."""
    return nilpotent_series(matrix, lambda k: Fraction(1, math.factorial(k)))


def logarithm(matrix):
    """Return the logarithm of a unipotent matrix, exactly."""
    size = len(matrix)
    rest = [[v - (i == j) for j, v in enumerate(row)] for i, row in enumerate(matrix)]
    del size
    return nilpotent_series(rest, lambda k: Fraction((-1) ** (k - 1), k) if k else 0)


def flat(matrix):
    """Return the entries of a matrix in one row."""
    return tuple(v for row in matrix for v in row)


def matrix_bracket(size):
    """Return the commutator of matrices that are stored in one row."""

    def bracket(x, y):
        a = [list(x[i * size : (i + 1) * size]) for i in range(size)]
        b = [list(y[i * size : (i + 1) * size]) for i in range(size)]
        first, second = times(a, b), times(b, a)
        return tuple(p - q for p, q in zip(flat(first), flat(second), strict=True))

    return bracket


class SeriesTests(unittest.TestCase):
    """Products of exponentials."""

    def test_known_terms(self) -> None:
        """Known terms."""
        found = baker_campbell_hausdorff(4).coefficients
        self.assertEqual(
            found,
            {
                "X": 1,
                "Y": 1,
                "XY": HALF,
                "XXY": Fraction(1, 12),
                "XYY": Fraction(1, 12),
                "XXYY": Fraction(1, 24),
            },
        )
        self.assertIn("1/24 [X, [[X, Y], Y]]", str(baker_campbell_hausdorff(4)))
        counts = [
            len([w for w in series_module._lyndon_words("XY", 10) if len(w) == k])
            for k in range(1, 11)
        ]
        self.assertEqual(counts, [2, 1, 2, 3, 6, 9, 18, 30, 56, 99])

    def test_all_coefficients_up_to_ten_letters(self) -> None:
        """All coefficients up to ten letters."""
        # For triangular matrices of size 11 all brackets of 11 letters are zero.
        rng = random.Random(5)
        size = 11
        x, y = triangular(size, rng), triangular(size, rng)
        wanted = logarithm(times(exponential(x), exponential(y)))
        found = baker_campbell_hausdorff(10).evaluate(
            {"X": flat(x), "Y": flat(y)}, matrix_bracket(size)
        )
        self.assertEqual(found, flat(wanted))

    def test_product_of_five_factors_with_three_letters(self) -> None:
        """Product of five factors with three letters."""
        rng = random.Random(6)
        size = 6
        parts = {letter: triangular(size, rng) for letter in "ABC"}
        factors = [("A", HALF), ("B", Fraction(1, 3)), ("C", -2), ("B", 1), ("A", 3)]
        product = [[Fraction(i == j) for j in range(size)] for i in range(size)]
        for letter, number in factors:
            scaled = [[number * v for v in row] for row in parts[letter]]
            product = times(product, exponential(scaled))
        found = product_series(factors, 5).evaluate(
            {k: flat(m) for k, m in parts.items()}, matrix_bracket(size)
        )
        self.assertEqual(found, flat(logarithm(product)))

    def test_zassenhaus(self) -> None:
        """Zassenhaus."""
        rng = random.Random(7)
        size = 8
        x, y = triangular(size, rng), triangular(size, rng)
        both = [
            [a + b for a, b in zip(r, s, strict=True)]
            for r, s in zip(x, y, strict=True)
        ]
        product = times(exponential(x), exponential(y))
        for part in zassenhaus(7):
            value = part.evaluate({"X": flat(x), "Y": flat(y)}, matrix_bracket(size))
            factor = [list(value[i * size : (i + 1) * size]) for i in range(size)]
            product = times(product, exponential(factor))
        self.assertEqual(product, exponential(both))

    def test_group_law_of_a_nilpotent_algebra(self) -> None:
        """Group law of a nilpotent algebra."""
        algebra = named_algebra("n(5)")
        self.assertEqual(algebra.nilpotency_class, 4)
        rng = random.Random(8)
        a, b, c = (
            [Fraction(rng.randint(-5, 5), 3) for _ in range(10)] for _ in range(3)
        )
        left = group_law(algebra, group_law(algebra, a, b), c)
        self.assertEqual(left, group_law(algebra, a, group_law(algebra, b, c)))
        with self.assertRaisesRegex(ValueError, "nilpotent"):
            group_law(named_algebra("so(3)"), (1, 0, 0), (0, 1, 0))

    def test_constants_of_the_majorant(self) -> None:
        """Constants of the majorant."""

        # r <= integral_0^value du / (2 + u/2 - (u/2) cot(u/2)), so y(r) <= value.
        def integrand(u):
            """Return the integrand, which falls from one to zero."""
            half = u / 2
            return 1 / (2 + half - half * admath.cos(half) / admath.sin(half))

        for radius, value in series_module._MAJORANT_VALUES:
            # Near zero the quotient is not defined; the integrand falls there.
            start = Interval(1e-3) * integrand(Interval(1e-3))
            rest = verified_integral(integrand, 1e-3, value).value
            self.assertGreaterEqual((start + rest).lo, radius)

    def test_the_rest_is_bounded(self) -> None:
        """The rest is bounded."""
        rng = random.Random(9)
        for name in ("so(3)", "sl(2)", "se(3)", "so(3,1)", "heis(2)"):
            algebra = named_algebra(name)
            limit = bracket_bound(algebra)
            for _ in range(12):
                size = rng.uniform(0.02, 1.0) / limit
                x, y = (
                    [size * v / math.hypot(*w) for v in w]
                    for w in (
                        [rng.gauss(0, 1) for _ in range(algebra.dimension)]
                        for _ in range(2)
                    )
                )
                order = rng.randint(1, 6)
                rough = logarithm_of_product(x, y, algebra, order=order)
                fine = logarithm_of_product(x, y, algebra, order=12)
                gap = math.dist(rough.value, fine.value)
                self.assertLessEqual(gap, rough.remainder + fine.remainder)
                self.assertEqual(rough.kind, "bounded")

    def test_exact_vectors_have_a_proved_bound(self) -> None:
        """Exact vectors have a proved bound."""
        algebra = named_algebra("so(3)")
        self.assertEqual(bracket_bound(algebra), 1.0)
        x, y = (Fraction(1, 4), 0, 0), (0, Fraction(1, 5), 0)
        found = logarithm_of_product(x, y, algebra, order=9)
        self.assertEqual(found.kind, "proved")
        # The rotation by 1/4 about x after 1/5 about y, with quaternions.
        a, b = 0.125, 0.1
        q = (
            math.cos(a) * math.cos(b),
            math.sin(a) * math.cos(b),
            math.cos(a) * math.sin(b),
            math.sin(a) * math.sin(b),
        )
        length = math.hypot(*q[1:])
        wanted = [2 * math.atan2(length, q[0]) / length * v for v in q[1:]]
        gap = math.dist(wanted, [float(v) for v in found.value])
        self.assertLessEqual(gap, found.remainder + 1e-15)
        self.assertLess(found.remainder, 1e-6)
        with self.assertRaisesRegex(ValueError, "too long"):
            logarithm_of_product((1.2, 0, 0), (0, 1.2, 0), algebra)

    def test_splitting_methods(self) -> None:
        """Splitting methods."""
        strang = splitting_error([("A", HALF), ("B", 1), ("A", HALF)])
        self.assertEqual(strang.order, 2)
        self.assertEqual(
            strang.leading.coefficients,
            {"AAB": Fraction(-1, 24), "ABB": Fraction(1, 12)},
        )
        self.assertEqual(splitting_error([("A", 1), ("B", 1)]).order, 1)
        outer = 1 / (2 - 2 ** (1 / 3))
        inner = 1 - 2 * outer
        steps = [
            ("A", outer / 2),
            ("B", outer),
            ("A", (outer + inner) / 2),
            ("B", inner),
            ("A", (outer + inner) / 2),
            ("B", outer),
            ("A", outer / 2),
        ]
        self.assertEqual(splitting_error(steps).order, 4)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            splitting_error([("A", 1), ("B", HALF)])

    def test_leading_error_predicts_the_error_of_a_step(self) -> None:
        """Leading error predicts the error of a step."""
        a = ((0.0, 1.0, 0.3), (0.0, 0.2, -0.4), (0.5, 0.0, 0.1))
        b = ((0.1, 0.0, -1.0), (0.6, 0.0, 0.0), (0.0, 0.9, -0.3))
        strang = splitting_error([("A", HALF), ("B", 1), ("A", HALF)])
        lead = strang.leading.evaluate({"A": flat(a), "B": flat(b)}, matrix_bracket(3))

        def step(h):
            """Return the error of one step divided by the cube of its length."""
            half = matrix_exponential([[0.5 * h * v for v in row] for row in a])
            whole = matrix_exponential([[h * v for v in row] for row in b])
            both = matrix_exponential(
                [
                    [h * (u + v) for u, v in zip(r, s, strict=True)]
                    for r, s in zip(a, b, strict=True)
                ]
            )
            product = times(times(half, whole), half)
            return [
                (u - v) / h**3 for u, v in zip(flat(product), flat(both), strict=True)
            ]

        for h, allowed in ((0.02, 0.05), (0.01, 0.025)):
            self.assertLess(math.dist(step(h), lead), allowed * math.hypot(*lead))


if __name__ == "__main__":
    unittest.main()
