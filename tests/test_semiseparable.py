"""Tests of the semiseparable matrices and of the linear stochastic systems.

Every expected value comes from a source that does not import the code under
test. The semiseparable matrix is rebuilt entry by entry from its definition
``A_ii = a_i`` and ``A_ij = u_i' T_(i-1) ... T_j v_j`` in exact
``fractions.Fraction`` arithmetic, and the dense references (products,
Gaussian elimination, determinants, leading principal minors) are written in
this file. With ``exact=True`` the library must reproduce them with ``==``;
in floating point the results are compared with a tolerance that is derived
from the conditioning of the case and stated at the assertion.

The matrix exponential is compared with ``mpmath.expm``, the discretized noise
covariance with ``mpmath.quad`` of the defining integral, and the Lyapunov
solutions with a dense Kronecker-product solve in rational arithmetic and with
closed forms derived by hand (scalar Ornstein-Uhlenbeck process, the
constant-velocity model, the Matern 3/2 state).
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from uncertis.numerics.linalg import (
    SemiseparableLDL,
    SymmetricSemiseparable,
    discretize_linear_sde,
    lyapunov_residual,
    matrix_exponential,
    solve_continuous_lyapunov,
    stationary_covariance,
)

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

F = Fraction
EPS = 2.0**-52
REFERENCE_DIGITS = 40
mpmath.mp.dps = REFERENCE_DIGITS


def setUpModule() -> None:
    """Set the reference precision again when the tests of this module start.

    The precision is one setting of the process, and a module that ran
    earlier may have changed it since this one was imported.
    """
    mpmath.mp.dps = REFERENCE_DIGITS


Matrix = list[list[Fraction]]


# ---------------------------------------------------------------------------
# Exact dense references
# ---------------------------------------------------------------------------


def identity(size: int) -> Matrix:
    """Return the identity matrix of the given order."""
    return [[F(int(i == j)) for j in range(size)] for i in range(size)]


def mat_mul(left: Sequence[Sequence[Any]], right: Sequence[Sequence[Any]]) -> Matrix:
    """Return the exact product of two matrices."""
    inner = len(right)
    return [
        [
            sum((F(row[k]) * F(right[k][j]) for k in range(inner)), F(0))
            for j in range(len(right[0]))
        ]
        for row in left
    ]


def mat_vec(matrix: Sequence[Sequence[Any]], vector: Sequence[Any]) -> list[Fraction]:
    """Return the exact product of a matrix and a vector."""
    return [
        sum((F(a) * F(b) for a, b in zip(row, vector, strict=True)), F(0))
        for row in matrix
    ]


def transpose(matrix: Sequence[Sequence[Any]]) -> Matrix:
    """Return the transpose."""
    return [
        [F(matrix[i][j]) for i in range(len(matrix))] for j in range(len(matrix[0]))
    ]


def definition_matrix(
    diagonal: Sequence[Any],
    left: Sequence[Sequence[Any]],
    right: Sequence[Sequence[Any]],
    transitions: Sequence[Sequence[Sequence[Any]]] | None,
) -> Matrix:
    """Build the matrix from the definition, one entry at a time.

    ``A_ij = u_i' T_(i-1) T_(i-2) ... T_j v_j`` for ``i > j``: the product of
    the transitions is formed explicitly, then sandwiched.
    """
    size = len(diagonal)
    rank = len(left[0])
    matrix = [[F(0)] * size for _ in range(size)]
    for i in range(size):
        matrix[i][i] = F(diagonal[i])
        for j in range(i):
            product = identity(rank)
            if transitions is not None:
                for k in range(i - 1, j - 1, -1):
                    product = mat_mul(product, transitions[k])
            value = sum(
                (
                    F(left[i][p]) * product[p][q] * F(right[j][q])
                    for p in range(rank)
                    for q in range(rank)
                ),
                F(0),
            )
            matrix[i][j] = value
            matrix[j][i] = value
    return matrix


def solve_exact(matrix: Sequence[Sequence[Any]], rhs: Sequence[Any]) -> list[Fraction]:
    """Solve ``A x = b`` by Gaussian elimination in rational arithmetic."""
    size = len(matrix)
    work = [[F(v) for v in row] + [F(rhs[i])] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = next(r for r in range(column, size) if work[r][column] != 0)
        work[column], work[pivot] = work[pivot], work[column]
        for r in range(column + 1, size):
            ratio = work[r][column] / work[column][column]
            if ratio:
                work[r] = [
                    a - ratio * b for a, b in zip(work[r], work[column], strict=True)
                ]
    solution = [F(0)] * size
    for i in range(size - 1, -1, -1):
        tail = sum((work[i][k] * solution[k] for k in range(i + 1, size)), F(0))
        solution[i] = (work[i][size] - tail) / work[i][i]
    return solution


def det_exact(matrix: Sequence[Sequence[Any]]) -> Fraction:
    """Return the determinant by elimination with row exchanges."""
    size = len(matrix)
    work = [[F(v) for v in row] for row in matrix]
    sign = 1
    result = F(1)
    for column in range(size):
        pivot = next((r for r in range(column, size) if work[r][column] != 0), None)
        if pivot is None:
            return F(0)
        if pivot != column:
            work[column], work[pivot] = work[pivot], work[column]
            sign = -sign
        result *= work[column][column]
        for r in range(column + 1, size):
            ratio = work[r][column] / work[column][column]
            if ratio:
                work[r] = [
                    a - ratio * b for a, b in zip(work[r], work[column], strict=True)
                ]
    return sign * result


def leading_minors(matrix: Sequence[Sequence[Any]]) -> list[Fraction]:
    """Return the leading principal minors ``m_1, ..., m_n``."""
    return [
        det_exact([row[:k] for row in matrix[:k]]) for k in range(1, len(matrix) + 1)
    ]


def negative_count(minors: Sequence[Fraction]) -> int:
    """Return the number of sign changes in ``1, m_1, ..., m_n`` (Sylvester)."""
    chain = [F(1), *minors]
    return sum(1 for a, b in zip(chain, chain[1:], strict=False) if a * b < 0)


def lower_factor(
    weights: Sequence[Sequence[Any]],
    left: Sequence[Sequence[Any]],
    transitions: Sequence[Sequence[Sequence[Any]]] | None,
) -> Matrix:
    """Build ``L`` from its generator definition ``L_ij = u_i' T_(i-1)..T_j w_j``."""
    size = len(left)
    rank = len(left[0])
    lower = identity(size)
    for i in range(size):
        for j in range(i):
            product = identity(rank)
            if transitions is not None:
                for k in range(i - 1, j - 1, -1):
                    product = mat_mul(product, transitions[k])
            lower[i][j] = sum(
                (
                    F(left[i][p]) * product[p][q] * F(weights[j][q])
                    for p in range(rank)
                    for q in range(rank)
                ),
                F(0),
            )
    return lower


def to_mp(matrix: Sequence[Sequence[Any]]) -> Any:
    """Return an mpmath matrix holding the exact entries."""
    return mpmath.matrix(
        [[mpmath.mpf(F(v).numerator) / F(v).denominator for v in row] for row in matrix]
    )


# ---------------------------------------------------------------------------
# Seeded generators
# ---------------------------------------------------------------------------


def small(rng: random.Random) -> Fraction:
    """Return a rational number in ``[-9, 9]`` with denominator up to 6."""
    return F(rng.randint(-9, 9), rng.randint(1, 6))


def contraction_entry(rng: random.Random) -> Fraction:
    """Return a rational number in ``[-1/2, 1/2]``, for the transitions."""
    return F(rng.randint(-3, 3), rng.randint(3, 6))


def draw_generators(
    rng: random.Random, size: int, rank: int, with_transitions: bool
) -> dict[str, Any]:
    """Draw the generators of a matrix with a free diagonal."""
    return {
        "diagonal": [small(rng) for _ in range(size)],
        "left": [[small(rng) for _ in range(rank)] for _ in range(size)],
        "right": [[small(rng) for _ in range(rank)] for _ in range(size)],
        "transitions": (
            [
                [[contraction_entry(rng) for _ in range(rank)] for _ in range(rank)]
                for _ in range(size - 1)
            ]
            if with_transitions
            else None
        ),
    }


def general_case(
    seed: int, size: int, rank: int, with_transitions: bool
) -> dict[str, Any]:
    """Return generators whose leading principal minors are all nonzero.

    Seeds are advanced until the exact minors, computed by the references of
    this file, are nonzero; the result is deterministic.
    """
    attempt = 0
    while True:
        rng = random.Random(seed * 1000 + attempt)
        case = draw_generators(rng, size, rank, with_transitions)
        dense = definition_matrix(
            case["diagonal"], case["left"], case["right"], case["transitions"]
        )
        if all(m != 0 for m in leading_minors(dense)):
            return case
        attempt += 1


def spd_case(seed: int, size: int, rank: int, with_transitions: bool) -> dict[str, Any]:
    """Return generators of a strictly diagonally dominant, hence SPD, matrix."""
    rng = random.Random(seed)
    case = draw_generators(rng, size, rank, with_transitions)
    flat = definition_matrix(
        [0] * size, case["left"], case["right"], case["transitions"]
    )
    case["diagonal"] = [
        sum((abs(v) for v in row), F(0)) + 1 + F(rng.randint(0, 3)) for row in flat
    ]
    return case


def as_float_case(case: dict[str, Any]) -> dict[str, Any]:
    """Round every generator of a case to the nearest float."""

    def convert(value: Any) -> Any:
        """Convert nested lists of rationals to floats."""
        if isinstance(value, list):
            return [convert(v) for v in value]
        return float(value)

    return {
        key: (None if value is None else convert(value)) for key, value in case.items()
    }


def build(case: dict[str, Any], *, exact: bool) -> SymmetricSemiseparable:
    """Construct the matrix from a case."""
    return SymmetricSemiseparable(
        case["diagonal"],
        case["left"],
        case["right"],
        case["transitions"],
        exact=exact,
    )


def reference(case: dict[str, Any]) -> Matrix:
    """Return the dense matrix of a case by the definition."""
    return definition_matrix(
        case["diagonal"], case["left"], case["right"], case["transitions"]
    )


SHAPES = [
    (size, rank, with_transitions)
    for size in range(1, 9)
    for rank in (1, 2, 3)
    for with_transitions in (False, True)
]


def vector(rng: random.Random, size: int) -> list[Fraction]:
    """Draw a rational vector."""
    return [small(rng) for _ in range(size)]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestSemiseparableConstruction(unittest.TestCase):
    """Validation and description of ``SymmetricSemiseparable``."""

    def test_description_properties_and_repr(self) -> None:
        """Size, shape, rank, exact flag, diagonal and repr of a 4 x 4 rank-2 matrix.

        The expected values are read off the arguments by hand.
        """
        case = {
            "diagonal": [1.0, 2.0, 3.0, 4.0],
            "left": [[1.0, 0.0]] * 4,
            "right": [[0.0, 1.0]] * 4,
            "transitions": [[[1.0, 0.0], [0.0, 1.0]]] * 3,
        }
        matrix = build(case, exact=False)
        self.assertEqual(matrix.size, 4)
        self.assertEqual(matrix.shape, (4, 4))
        self.assertEqual(matrix.rank, 2)
        self.assertFalse(matrix.exact)
        self.assertEqual(matrix.diagonal, (1.0, 2.0, 3.0, 4.0))
        self.assertEqual(repr(matrix), "SymmetricSemiseparable(size=4, rank=2, float)")
        exact = build(case, exact=True)
        self.assertTrue(exact.exact)
        self.assertEqual(exact.diagonal, (F(1), F(2), F(3), F(4)))
        self.assertEqual(repr(exact), "SymmetricSemiseparable(size=4, rank=2, exact)")

    def test_exact_flag_is_keyword_only(self) -> None:
        """``exact`` cannot be passed positionally after the transitions."""
        with self.assertRaises(TypeError):
            SymmetricSemiseparable([1.0], [[1.0]], [[1.0]], None, True)  # type: ignore[misc]

    def test_floats_are_taken_as_the_rationals_they_store(self) -> None:
        """With ``exact=True`` the float 0.1 becomes ``Fraction(0.1)`` exactly."""
        matrix = SymmetricSemiseparable(
            [0.1, 0.2], [[0.3], [0.5]], [[0.7], [0.9]], [[[0.25]]], exact=True
        )
        self.assertEqual(matrix.diagonal, (F(0.1), F(0.2)))
        self.assertEqual(matrix.entry(1, 0), F(0.5) * F(0.25) * F(0.7))
        self.assertIsInstance(matrix.entry(1, 0), Fraction)

    def test_integers_and_fractions_are_accepted_in_float_mode(self) -> None:
        """Integers and Fractions are converted to floats when ``exact=False``."""
        matrix = SymmetricSemiseparable([1, F(1, 2)], [[2], [F(1, 4)]], [[3], [1]])
        self.assertEqual(matrix.diagonal, (1.0, 0.5))
        value = matrix.entry(1, 0)
        self.assertIsInstance(value, float)
        self.assertEqual(value, 0.25 * 3.0)

    def test_wrong_shapes_are_refused(self) -> None:
        """Mismatched lengths of the generators raise ``ValueError``."""
        good_left = [[1.0], [1.0], [1.0]]
        cases = {
            "left too short": ([1.0, 1.0, 1.0], [[1.0], [1.0]], good_left, None),
            "right too long": ([1.0, 1.0, 1.0], good_left, [[1.0]] * 4, None),
            "ragged left": ([1.0, 1.0], [[1.0], [1.0, 2.0]], [[1.0], [1.0]], None),
            "ragged right": ([1.0, 1.0], [[1.0], [1.0]], [[1.0], [1.0, 2.0]], None),
            "right rank differs": ([1.0, 1.0], [[1.0], [1.0]], [[1.0, 1.0]] * 2, None),
        }
        for label, (diagonal, left, right, transitions) in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                SymmetricSemiseparable(diagonal, left, right, transitions)

    def test_wrong_transition_count_and_shape_are_refused(self) -> None:
        """``n - 1`` transitions of order ``r`` are required."""
        diagonal = [1.0, 1.0, 1.0]
        left = right = [[1.0, 0.0]] * 3
        identity2 = [[1.0, 0.0], [0.0, 1.0]]
        cases = {
            "too few": [identity2],
            "too many": [identity2] * 3,
            "wrong row count": [identity2, [[1.0, 0.0]]],
            "wrong column count": [identity2, [[1.0], [1.0]]],
            "order three": [identity2, [[1.0] * 3] * 3],
        }
        for label, transitions in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                SymmetricSemiseparable(diagonal, left, right, transitions)
        with self.assertRaises(ValueError):
            SymmetricSemiseparable([1.0], [[1.0]], [[1.0]], [[[1.0]]])

    def test_empty_diagonal_is_refused(self) -> None:
        """An empty diagonal raises ``ValueError`` naming the diagonal."""
        with self.assertRaisesRegex(ValueError, "diagonal"):
            SymmetricSemiseparable([], [], [])

    def test_non_sequences_and_strings_are_refused(self) -> None:
        """Non-sequences, strings and bytes where sequences are required raise."""
        ok = ([1.0, 1.0], [[1.0], [1.0]], [[1.0], [1.0]])
        bad = {
            "diagonal int": (5, ok[1], ok[2], None),
            "diagonal string": ("ab", ok[1], ok[2], None),
            "diagonal bytes": (b"ab", ok[1], ok[2], None),
            "left int": (ok[0], 3, ok[2], None),
            "left string": (ok[0], "ab", ok[2], None),
            "left row float": (ok[0], [1.0, 2.0], ok[2], None),
            "left row string": (ok[0], ["a", "b"], ok[2], None),
            "right int": (ok[0], ok[1], 3, None),
            "right bytes": (ok[0], ok[1], b"ab", None),
            "transitions int": (ok[0], ok[1], ok[2], 3),
            "transitions string": (ok[0], ok[1], ok[2], "a"),
            "transition row": (ok[0], ok[1], ok[2], [[1.0]]),
        }
        for label, (diagonal, left, right, transitions) in bad.items():
            with self.subTest(label), self.assertRaises(TypeError):
                SymmetricSemiseparable(diagonal, left, right, transitions)

    def test_booleans_and_non_real_entries_are_refused(self) -> None:
        """A bool, a string, ``None`` or a complex number as an entry raises."""
        for label, value in (
            ("bool", True),
            ("string", "1"),
            ("none", None),
            ("complex", 1 + 0j),
        ):
            with self.subTest(label):
                for position in ("diagonal", "left", "right", "transition"):
                    arguments: dict[str, Any] = {
                        "diagonal": [1.0, 1.0],
                        "left": [[1.0], [1.0]],
                        "right": [[1.0], [1.0]],
                        "transitions": [[[1.0]]],
                    }
                    if position == "transition":
                        arguments["transitions"] = [[[value]]]
                    elif position == "diagonal":
                        arguments["diagonal"] = [value, 1.0]
                    else:
                        arguments[position] = [[value], [1.0]]
                    with self.subTest(position), self.assertRaises(TypeError):
                        SymmetricSemiseparable(**arguments)

    def test_nonfinite_entries_are_refused(self) -> None:
        """NaN and infinities in any generator raise ``ValueError``."""
        for value in (math.nan, math.inf, -math.inf):
            for position in ("diagonal", "left", "right", "transition"):
                arguments: dict[str, Any] = {
                    "diagonal": [1.0, 1.0],
                    "left": [[1.0], [1.0]],
                    "right": [[1.0], [1.0]],
                    "transitions": [[[1.0]]],
                }
                if position == "transition":
                    arguments["transitions"] = [[[value]]]
                elif position == "diagonal":
                    arguments["diagonal"] = [1.0, value]
                else:
                    arguments[position] = [[1.0], [value]]
                for exact in (False, True):
                    with (
                        self.subTest(value=value, position=position, exact=exact),
                        self.assertRaises(ValueError),
                    ):
                        SymmetricSemiseparable(**arguments, exact=exact)


# ---------------------------------------------------------------------------
# Entries and products
# ---------------------------------------------------------------------------


class TestSemiseparableEntries(unittest.TestCase):
    """``entry``, ``to_dense``, ``matvec`` and ``rmatvec`` against the definition."""

    def test_entry_and_to_dense_exact_equal_the_definition(self) -> None:
        """Every entry equals the triple-loop definition, with ``==``, in exact mode.

        Sizes 1 to 8, ranks 1 to 3, with and without transitions, general
        (indefinite) generators; the reference is :func:`definition_matrix`.
        """
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(index, size, rank, with_t)
            expected = reference(case)
            matrix = build(case, exact=True)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                dense = matrix.to_dense()
                for i in range(size):
                    for j in range(size):
                        self.assertEqual(dense[i][j], expected[i][j])
                        self.assertEqual(matrix.entry(i, j), expected[i][j])
                        self.assertIsInstance(dense[i][j], Fraction)
                        self.assertEqual(dense[i][j], dense[j][i])

    def test_entry_and_to_dense_float_match_the_exact_matrix_of_the_floats(
        self,
    ) -> None:
        """Float entries agree with the exact matrix of the stored floats to 1e-14.

        The generators are rounded to floats; the reference is the exact
        definition applied to those very floats, so only the rounding of the
        sweeps is measured. Transitions are contractions and the dot products
        have at most three terms, so a relative error of a few units of
        roundoff times the number of products is expected; 1e-14 of the sum
        of the absolute terms is allowed.
        """
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = as_float_case(general_case(100 + index, size, rank, with_t))
            expected = reference(case)
            matrix = build(case, exact=False)
            dense = matrix.to_dense()
            with self.subTest(size=size, rank=rank, transitions=with_t):
                for i in range(size):
                    for j in range(size):
                        scale = max(abs(float(expected[i][j])), 1e-300)
                        bound = 1e-14 * max(scale, 1.0) * max(1, abs(i - j))
                        self.assertIsInstance(dense[i][j], float)
                        self.assertLessEqual(abs(dense[i][j] - expected[i][j]), bound)
                        self.assertLessEqual(
                            abs(matrix.entry(i, j) - expected[i][j]), bound
                        )

    def test_to_dense_is_symmetric_in_floating_point(self) -> None:
        """The dense float matrix equals its transpose bit for bit."""
        case = as_float_case(general_case(7, 6, 3, True))
        dense = build(case, exact=False).to_dense()
        for i in range(6):
            for j in range(6):
                self.assertEqual(dense[i][j], dense[j][i])

    def test_rank_one_all_ones_closed_form(self) -> None:
        """With ``u = v = 1`` and no transitions every off-diagonal entry is 1.

        The matrix is ``(a - 1) I + 1 1'``; its product with ``x`` is
        ``(a - 1) x + (sum x) 1`` (hand derivation).
        """
        size = 6
        diagonal = [F(3, 2)] * size
        matrix = SymmetricSemiseparable(
            diagonal, [[1]] * size, [[1]] * size, exact=True
        )
        x = [F(k * k - 3) for k in range(size)]
        expected = [(F(3, 2) - 1) * v + sum(x) for v in x]
        self.assertEqual(list(matrix.matvec(x)), expected)
        for i in range(size):
            for j in range(size):
                self.assertEqual(matrix.entry(i, j), 1 if i != j else F(3, 2))

    def test_geometric_transitions_closed_form(self) -> None:
        """With ``u = v = 1`` and ``T = rho`` the entry is ``rho^|i - j|``.

        This is the covariance of an autoregressive process of order one;
        ``rho = 1/2`` and the diagonal 1.
        """
        size = 7
        rho = F(1, 2)
        matrix = SymmetricSemiseparable(
            [1] * size,
            [[1]] * size,
            [[1]] * size,
            [[[rho]]] * (size - 1),
            exact=True,
        )
        for i in range(size):
            for j in range(size):
                self.assertEqual(matrix.entry(i, j), rho ** abs(i - j))

    def test_matvec_and_rmatvec_exact_equal_the_dense_product(self) -> None:
        """``A x`` equals the exact dense product ``==`` for every shape.

        ``rmatvec`` is compared with the product of the transposed reference.
        """
        rng = random.Random(11)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(200 + index, size, rank, with_t)
            dense = reference(case)
            x = vector(rng, size)
            matrix = build(case, exact=True)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(list(matrix.matvec(x)), mat_vec(dense, x))
                self.assertEqual(list(matrix.rmatvec(x)), mat_vec(transpose(dense), x))

    def test_matvec_float_agrees_with_the_exact_product_of_the_floats(self) -> None:
        """Float ``A x`` is within 1e-13 of the exact product, componentwise.

        The bound is relative to ``sum_j |A_ij x_j|`` of the exact matrix of
        the stored floats; cancellation inside the sweeps is limited because
        the transitions are contractions.
        """
        rng = random.Random(12)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = as_float_case(general_case(300 + index, size, rank, with_t))
            dense = reference(case)
            x = [float(v) for v in vector(rng, size)]
            matrix = build(case, exact=False)
            product = matrix.matvec(x)
            expected = mat_vec(dense, x)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                for i in range(size):
                    scale = sum(abs(dense[i][j] * F(x[j])) for j in range(size))
                    self.assertLessEqual(
                        abs(F(product[i]) - expected[i]), F(1e-13) * (scale + 1)
                    )

    def test_matvec_size_one(self) -> None:
        """A 1 x 1 matrix multiplies by its diagonal; no transitions exist."""
        matrix = SymmetricSemiseparable([F(7, 3)], [[2]], [[5]], [], exact=True)
        self.assertEqual(matrix.matvec([F(3)]), (F(7),))
        self.assertEqual(matrix.to_dense(), ((F(7, 3),),))
        self.assertEqual(matrix.entry(0, 0), F(7, 3))

    def test_matvec_input_validation(self) -> None:
        """A wrong length, a non-sequence, a string, a bool or NaN is refused."""
        matrix = SymmetricSemiseparable([1.0, 2.0], [[1.0]] * 2, [[1.0]] * 2)
        for label, argument, error in (
            ("short", [1.0], ValueError),
            ("long", [1.0, 2.0, 3.0], ValueError),
            ("scalar", 1.0, TypeError),
            ("string", "ab", TypeError),
            ("bool entry", [True, 1.0], TypeError),
            ("nan", [1.0, math.nan], ValueError),
            ("inf", [math.inf, 1.0], ValueError),
        ):
            with self.subTest(label):
                with self.assertRaises(error):
                    matrix.matvec(argument)
                with self.assertRaises(error):
                    matrix.rmatvec(argument)

    def test_entry_index_errors_and_type_errors(self) -> None:
        """Out-of-range indices raise ``IndexError``; non-integers ``TypeError``."""
        matrix = SymmetricSemiseparable([1.0, 2.0, 3.0], [[1.0]] * 3, [[1.0]] * 3)
        for row, column in ((3, 0), (0, 3), (-1, 0), (0, -1), (5, 5)):
            with self.subTest(row=row, column=column):
                with self.assertRaises(IndexError):
                    matrix.entry(row, column)
        for row, column in ((1.0, 0), (0, 1.5), ("0", 0), (True, 0), (0, False)):
            with self.subTest(row=row, column=column):
                with self.assertRaises(TypeError):
                    matrix.entry(row, column)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Factorization
# ---------------------------------------------------------------------------


class TestSemiseparableFactorization(unittest.TestCase):
    """``factor`` and the methods of ``SemiseparableLDL`` against exact references."""

    def test_exact_ldl_reconstructs_the_matrix(self) -> None:
        """``L D L'`` equals the dense matrix with ``==``, for every shape.

        ``L`` is rebuilt from ``weights``, ``left`` and the transitions by its
        definition ``L_ij = u_i' T_(i-1) ... T_j w_j`` (unit diagonal), not
        taken from the library. Indefinite generators are included
        (``require_positive_definite=False``); the corpus is checked to
        contain both definite and indefinite matrices.
        """
        indefinite = 0
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(400 + index, size, rank, with_t)
            dense = reference(case)
            factor = build(case, exact=True).factor(require_positive_definite=False)
            lower = lower_factor(factor.weights, factor.left, factor.transitions)
            scaled = [
                [lower[i][j] * factor.pivots[j] for j in range(size)]
                for i in range(size)
            ]
            product = mat_mul(scaled, transpose(lower))
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(product, dense)
                self.assertEqual(factor.size, size)
                self.assertEqual(len(factor.weights), size)
            indefinite += negative_count(leading_minors(dense)) > 0
        self.assertGreater(indefinite, 10)

    def test_exact_pivots_are_ratios_of_leading_minors(self) -> None:
        """``D_0 = m_1`` and ``D_k = m_(k+1) / m_k`` with exact minors.

        The minors are determinants of the leading submatrices of the
        definition matrix, computed here by Gaussian elimination.
        """
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(500 + index, size, rank, with_t)
            minors = leading_minors(reference(case))
            expected = [minors[0]] + [
                b / a for a, b in zip(minors, minors[1:], strict=False)
            ]
            factor = build(case, exact=True).factor(require_positive_definite=False)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(list(factor.pivots), expected)

    def test_exact_inertia_matches_sylvester_sign_changes(self) -> None:
        """``inertia()`` equals the count of sign changes of the exact minors.

        Positive and negative eigenvalue counts follow from ``1, m_1, ...,
        m_n``; ``positive_definite`` holds exactly when all minors are
        positive.
        """
        seen = set()
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(600 + index, size, rank, with_t)
            minors = leading_minors(reference(case))
            negatives = negative_count(minors)
            factor = build(case, exact=True).factor(require_positive_definite=False)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(factor.inertia(), (size - negatives, negatives))
                self.assertEqual(factor.positive_definite, negatives == 0)
            seen.add(negatives > 0)
        self.assertEqual(seen, {False, True})

    def test_exact_inertia_of_diagonal_matrix_closed_form(self) -> None:
        """A diagonal matrix (zero generators) has the signs of its diagonal."""
        diagonal = [F(3), F(-1, 2), F(5, 7), F(-2), F(1)]
        matrix = SymmetricSemiseparable(
            diagonal, [[0]] * 5, [[0]] * 5, [[[1]]] * 4, exact=True
        )
        factor = matrix.factor(require_positive_definite=False)
        self.assertEqual(list(factor.pivots), diagonal)
        self.assertEqual(factor.inertia(), (3, 2))
        self.assertFalse(factor.positive_definite)
        self.assertEqual(factor.determinant(), F(3) * F(-1, 2) * F(5, 7) * -2)

    def test_exact_solve_equals_gaussian_elimination(self) -> None:
        """``solve`` equals the elimination solution with ``==`` for every shape."""
        rng = random.Random(21)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(700 + index, size, rank, with_t)
            dense = reference(case)
            rhs = vector(rng, size)
            factor = build(case, exact=True).factor(require_positive_definite=False)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(list(factor.solve(rhs)), solve_exact(dense, rhs))

    def test_exact_solve_lower_equals_forward_substitution(self) -> None:
        """``solve_lower`` equals the solution of ``L z = b`` with ``L`` rebuilt."""
        rng = random.Random(22)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(800 + index, size, rank, with_t)
            rhs = vector(rng, size)
            factor = build(case, exact=True).factor(require_positive_definite=False)
            lower = lower_factor(factor.weights, factor.left, factor.transitions)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(list(factor.solve_lower(rhs)), solve_exact(lower, rhs))

    def test_exact_determinant_equals_elimination(self) -> None:
        """``determinant`` equals the elimination determinant with ``==``."""
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = general_case(900 + index, size, rank, with_t)
            expected = det_exact(reference(case))
            factor = build(case, exact=True).factor(require_positive_definite=False)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(factor.determinant(), expected)

    def test_exact_positive_definite_cases_factor_by_default(self) -> None:
        """Strictly dominant generators factor without the flag; all pivots > 0.

        Solve, determinant and ``log_determinant`` (against ``mpmath.log`` of
        the exact determinant, 1e-14 relative) are checked as well.
        """
        rng = random.Random(23)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = spd_case(1000 + index, size, rank, with_t)
            dense = reference(case)
            rhs = vector(rng, size)
            factor = build(case, exact=True).factor()
            determinant = det_exact(dense)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertTrue(factor.positive_definite)
                self.assertEqual(factor.inertia(), (size, 0))
                self.assertEqual(list(factor.solve(rhs)), solve_exact(dense, rhs))
                self.assertEqual(factor.determinant(), determinant)
                expected = mpmath.log(
                    mpmath.mpf(determinant.numerator) / determinant.denominator
                )
                self.assertLessEqual(
                    abs(factor.log_determinant() - expected),
                    1e-14 * max(1.0, abs(float(expected))),
                )

    def test_float_spd_solution_and_logdet_against_exact_references(self) -> None:
        """Float ``solve`` and ``log_determinant`` of well-conditioned SPD cases.

        The matrix is strictly diagonally dominant with margin at least one
        and entries of size up to a few tens, so ``cond <= 1e3`` and errors
        of a few units of roundoff times cond are expected; 1e-11 relative
        for the solution and 1e-12 absolute for the log determinant are
        allowed. References: exact elimination on the matrix of the stored
        floats, and ``mpmath.log`` of the exact determinant.
        """
        rng = random.Random(24)
        for index, (size, rank, with_t) in enumerate(SHAPES):
            case = as_float_case(spd_case(1100 + index, size, rank, with_t))
            dense = reference(case)
            rhs = [float(v) for v in vector(rng, size)]
            factor = build(case, exact=False).factor()
            expected = solve_exact(dense, rhs)
            determinant = det_exact(dense)
            with self.subTest(size=size, rank=rank, transitions=with_t):
                solution = factor.solve(rhs)
                worst = max(
                    abs(F(s) - e) for s, e in zip(solution, expected, strict=True)
                )
                top = max(abs(e) for e in expected)
                self.assertLessEqual(worst, F(1e-11) * top)
                reference_log = mpmath.log(
                    mpmath.mpf(determinant.numerator) / determinant.denominator
                )
                self.assertLessEqual(
                    abs(factor.log_determinant() - reference_log), 1e-12
                )
                self.assertIsInstance(factor.determinant(), float)
                self.assertLessEqual(
                    abs(factor.determinant() / float(determinant) - 1.0), 1e-11
                )

    def test_size_one_factorization(self) -> None:
        """For 1 x 1 the pivot is ``a``, ``solve`` divides, ``det = a``."""
        for exact in (True, False):
            factor = SymmetricSemiseparable(
                [4.0], [[3.0]], [[2.0]], exact=exact
            ).factor()
            with self.subTest(exact=exact):
                self.assertEqual(factor.pivots, (4.0,))
                self.assertEqual(factor.solve([6.0]), (1.5,))
                self.assertEqual(factor.solve_lower([6.0]), (6.0,))
                self.assertEqual(factor.determinant(), 4.0)
                self.assertEqual(factor.log_determinant(), math.log(4.0))
                self.assertEqual(factor.condition_lower_bound(), 1.0)
                self.assertEqual(factor.inertia(), (1, 0))

    def test_rank_one_edge_case_closed_form_pivots(self) -> None:
        """Geometric matrix ``rho^|i-j|`` (AR(1)) has pivots ``1, 1-rho^2, ...``.

        By hand: the leading minor of order ``k`` is ``(1 - rho^2)^(k-1)``,
        so ``D_0 = 1`` and ``D_k = 1 - rho^2`` for ``k >= 1``, and the
        determinant is ``(1 - rho^2)^(n-1)``.
        """
        rho = F(3, 5)
        size = 6
        matrix = SymmetricSemiseparable(
            [1] * size, [[1]] * size, [[1]] * size, [[[rho]]] * (size - 1), exact=True
        )
        factor = matrix.factor()
        self.assertEqual(list(factor.pivots), [F(1)] + [1 - rho * rho] * (size - 1))
        self.assertEqual(factor.determinant(), (1 - rho * rho) ** (size - 1))

    def test_zero_pivot_is_refused_with_its_index(self) -> None:
        """A vanishing leading 2 x 2 minor raises, naming pivot 1, in every mode.

        ``[[1, 1], [1, 1]]`` has minors 1 and 0. The matrix is not changed
        by the failure: the diagonal and the dense matrix are the same before
        and after, and a second call fails identically.
        """
        for exact in (True, False):
            for require in (True, False):
                matrix = SymmetricSemiseparable(
                    [1.0, 1.0, 5.0], [[1.0]] * 3, [[1.0]] * 3, exact=exact
                )
                before = (matrix.diagonal, matrix.to_dense())
                with (
                    self.subTest(exact=exact, require=require),
                    self.assertRaisesRegex(ValueError, r"pivot 1\b") as first,
                ):
                    matrix.factor(require_positive_definite=require)
                self.assertEqual(before, (matrix.diagonal, matrix.to_dense()))
                with self.assertRaises(ValueError) as second:
                    matrix.factor(require_positive_definite=require)
                self.assertEqual(str(first.exception), str(second.exception))

    def test_zero_pivot_at_the_first_index(self) -> None:
        """A zero diagonal entry at index 0 is refused as pivot 0."""
        matrix = SymmetricSemiseparable([0.0, 1.0], [[1.0]] * 2, [[1.0]] * 2)
        with self.assertRaisesRegex(ValueError, r"pivot 0\b"):
            matrix.factor(require_positive_definite=False)

    def test_zero_pivot_after_a_transition_chain(self) -> None:
        """A singular leading minor of order 3 is refused as pivot 2.

        With ``u = v = 1`` and ``T = 1/2`` the matrix is
        ``[[1, .5, .25], [.5, 1, .5], [.25, .5, a]]``; its determinant
        vanishes for ``a = 1/4 + ...``: the Schur complement of the first two
        rows is ``a - (0.25, 0.5) M^-1 (0.25, 0.5)'`` with ``M^-1 =
        (4/3) [[1, -.5], [-.5, 1]]``, which equals ``a - 1/4``. So ``a = 1/4``.
        """
        diagonal = [F(1), F(1), F(1, 4)]
        generators = [[1]] * 3
        transitions = [[[F(1, 2)]]] * 2
        matrix = SymmetricSemiseparable(
            diagonal, generators, generators, transitions, exact=True
        )
        with self.assertRaisesRegex(ValueError, r"pivot 2\b"):
            matrix.factor(require_positive_definite=False)
        dense = definition_matrix(diagonal, generators, generators, transitions)
        self.assertEqual(det_exact(dense), 0)
        self.assertNotEqual(det_exact([row[:2] for row in dense[:2]]), 0)

    def test_nonpositive_pivot_refused_when_positive_definiteness_required(
        self,
    ) -> None:
        """``[[1, 1], [1, .5]]`` has pivots ``1, -.5``: refused as pivot 1 by default.

        With ``require_positive_definite=False`` it factors: pivots ``(1,
        -1/2)``, inertia ``(1, 1)``, determinant ``-1/2``. The matrix is left
        unchanged by the refusal.
        """
        for exact in (True, False):
            matrix = SymmetricSemiseparable(
                [1.0, 0.5], [[1.0]] * 2, [[1.0]] * 2, exact=exact
            )
            before = matrix.to_dense()
            with self.subTest(exact=exact):
                with self.assertRaisesRegex(ValueError, r"pivot 1\b"):
                    matrix.factor()
                self.assertEqual(matrix.to_dense(), before)
                factor = matrix.factor(require_positive_definite=False)
                self.assertEqual(list(factor.pivots), [1, -0.5])
                self.assertEqual(factor.inertia(), (1, 1))
                self.assertFalse(factor.positive_definite)
                self.assertEqual(factor.determinant(), -0.5)

    def test_negative_first_pivot_is_refused_by_default(self) -> None:
        """A negative diagonal entry at index 0 is refused as pivot 0."""
        matrix = SymmetricSemiseparable([-1.0, 4.0], [[0.0]] * 2, [[0.0]] * 2)
        with self.assertRaisesRegex(ValueError, r"pivot 0\b"):
            matrix.factor()
        self.assertEqual(
            matrix.factor(require_positive_definite=False).inertia(), (1, 1)
        )

    def test_overflowing_pivot_is_refused(self) -> None:
        """A pivot that overflows to a nonfinite value is refused, not returned."""
        matrix = SymmetricSemiseparable([1.0, 1.0, 1.0], [[1e200]] * 3, [[1e200]] * 3)
        with self.assertRaises(ValueError):
            matrix.factor(require_positive_definite=False)

    def test_log_determinant_and_condition_refuse_indefinite_factors(self) -> None:
        """Both methods raise ``ValueError`` when a pivot is not positive."""
        for exact in (True, False):
            matrix = SymmetricSemiseparable(
                [1.0, 0.5], [[1.0]] * 2, [[1.0]] * 2, exact=exact
            )
            factor = matrix.factor(require_positive_definite=False)
            with self.subTest(exact=exact):
                with self.assertRaises(ValueError):
                    factor.log_determinant()
                with self.assertRaises(ValueError):
                    factor.condition_lower_bound()
        negative = SymmetricSemiseparable([-3.0], [[0.0]], [[0.0]]).factor(
            require_positive_definite=False
        )
        with self.assertRaises(ValueError):
            negative.log_determinant()

    def test_condition_lower_bound_is_max_over_min_pivot_and_a_lower_bound(
        self,
    ) -> None:
        """The bound equals ``max D / min D`` and is below ``lambda_max / lambda_min``.

        The true 2-norm condition number comes from ``mpmath.eigsy`` of the
        exact matrix of the stored floats (40 digits). A 1e-9 relative slack
        covers the rounding of the computed pivots only.
        """
        for index, (size, rank, with_t) in enumerate(SHAPES):
            if size < 2:
                continue
            case = as_float_case(spd_case(1200 + index, size, rank, with_t))
            factor = build(case, exact=False).factor()
            eigenvalues = mpmath.eigsy(to_mp(reference(case)), eigvals_only=True)
            true_condition = float(max(eigenvalues) / min(eigenvalues))
            bound = factor.condition_lower_bound()
            with self.subTest(size=size, rank=rank, transitions=with_t):
                self.assertEqual(bound, max(factor.pivots) / min(factor.pivots))
                self.assertLessEqual(bound, true_condition * (1 + 1e-9))
                self.assertGreaterEqual(bound, 1.0)

    def test_condition_lower_bound_of_a_diagonal_matrix_is_tight(self) -> None:
        """For a diagonal matrix the bound equals the exact condition number."""
        matrix = SymmetricSemiseparable([2.0, 8.0, 0.5, 4.0], [[0.0]] * 4, [[0.0]] * 4)
        self.assertEqual(matrix.factor().condition_lower_bound(), 16.0)

    def test_solve_input_validation(self) -> None:
        """``solve`` and ``solve_lower`` refuse wrong lengths, types and NaN."""
        factor = SymmetricSemiseparable([2.0, 3.0], [[1.0]] * 2, [[1.0]] * 2).factor()
        for method in (factor.solve, factor.solve_lower):
            for label, argument, error in (
                ("short", [1.0], ValueError),
                ("long", [1.0] * 3, ValueError),
                ("scalar", 1.0, TypeError),
                ("string", "ab", TypeError),
                ("bool", [True, 0.0], TypeError),
                ("nan", [0.0, math.nan], ValueError),
                ("inf", [math.inf, 0.0], ValueError),
            ):
                with self.subTest(method=method.__name__, case=label):
                    with self.assertRaises(error):
                        method(argument)

    def test_exact_factor_accepts_floats_as_rationals(self) -> None:
        """An exact factorization converts a float right-hand side exactly."""
        factor = SymmetricSemiseparable(
            [F(2), F(3)], [[1], [1]], [[1], [1]], exact=True
        ).factor()
        solution = factor.solve([0.5, 0.25])
        expected = solve_exact([[2, 1], [1, 3]], [F(1, 2), F(1, 4)])
        self.assertEqual(list(solution), expected)
        self.assertIsInstance(solution[0], Fraction)

    def test_result_type_and_immutability(self) -> None:
        """``factor`` returns a frozen ``SemiseparableLDL`` of tuples."""
        factor = SymmetricSemiseparable([2.0, 3.0], [[1.0]] * 2, [[1.0]] * 2).factor()
        self.assertIsInstance(factor, SemiseparableLDL)
        self.assertIsInstance(factor.pivots, tuple)
        with self.assertRaises(AttributeError):
            factor.pivots = ()  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Structure at scale and conditioning
# ---------------------------------------------------------------------------

SQRT3 = math.sqrt(3.0)


def matern32_case(
    times: Sequence[float], variance: float, length: float, noise: float
) -> dict[str, Any]:
    """Return the generators of the Matern 3/2 covariance matrix.

    The generators are ``u = (1, 0)``, ``v = (variance, 0)`` and the
    transition ``exp(F h) = e^(-lam h) [[1 + lam h, h], [-lam^2 h, 1 - lam h]]``
    with ``lam = sqrt(3) / length``, derived by hand for
    ``F = [[0, 1], [-lam^2, -2 lam]]``; the entry is
    ``variance (1 + lam h) e^(-lam h)``, the closed-form kernel.
    """
    lam = SQRT3 / length
    transitions = []
    for earlier, later in zip(times, times[1:], strict=False):
        h = later - earlier
        e = math.exp(-lam * h)
        transitions.append(
            [[e * (1 + lam * h), e * h], [-e * lam * lam * h, e * (1 - lam * h)]]
        )
    count = len(times)
    return {
        "diagonal": [variance + noise] * count,
        "left": [[1.0, 0.0]] * count,
        "right": [[variance, 0.0]] * count,
        "transitions": transitions,
    }


def matern32(variance: float, length: float, tau: float) -> float:
    """Return the closed-form Matern 3/2 kernel."""
    lam = SQRT3 / length
    return variance * (1.0 + lam * abs(tau)) * math.exp(-lam * abs(tau))


class TestSemiseparableNumericalSingularity(unittest.TestCase):
    """A pivot that is rounding residue is refused, not divided by."""

    @staticmethod
    def exponential_covariance(
        rng: random.Random, repeated: bool
    ) -> tuple[SymmetricSemiseparable, float, list[float]]:
        """Return ``variance * exp(-|t_i - t_j| / length)`` at sorted times.

        With ``repeated`` two consecutive times are equal, so the matrix has
        two equal rows and is singular.
        """
        size = rng.randint(3, 9)
        times = sorted(rng.uniform(0.0, 3.0) for _ in range(size))
        if repeated:
            position = rng.randrange(size - 1)
            times[position + 1] = times[position]
        variance = rng.uniform(0.3, 2.5)
        length = rng.uniform(0.3, 2.5)
        transitions = [
            [[math.exp(-(later - earlier) / length)]]
            for earlier, later in zip(times, times[1:], strict=False)
        ]
        matrix = SymmetricSemiseparable(
            [variance] * size, [[1.0]] * size, [[variance]] * size, transitions
        )
        return matrix, variance, times

    def test_singular_matrices_are_refused_whatever_the_rounding(self) -> None:
        """300 seeded singular covariances: ``factor`` raises for every one.

        The exact pivot at the second of two equal times is zero. In floating
        point it is zero or a residue of a few units in the last place of the
        diagonal entry, of either sign; a positive residue must not be taken
        for a pivot.
        """
        rng = random.Random(20261208)
        for trial in range(300):
            matrix, _, _ = self.exponential_covariance(rng, repeated=True)
            for flag in (True, False):
                with (
                    self.subTest(trial=trial, positive_definite=flag),
                    self.assertRaisesRegex(ValueError, r"pivot \d+"),
                ):
                    matrix.factor(require_positive_definite=flag)

    def test_a_small_but_resolved_pivot_is_kept(self) -> None:
        """Two times ``1e-10`` correlation lengths apart: the pivot is real.

        The exact second pivot is ``variance * (1 - exp(-2 d / length))``,
        about ``2e-10`` of the diagonal. It is computed from a difference of
        numbers near ``variance``, so its relative error is bounded by a few
        ``eps / 2e-10 = 1.1e-6``; the assertion allows ``1e-5``.
        """
        variance, length, gap = 1.7, 0.8, 0.8e-10
        decay = math.exp(-gap / length)
        matrix = SymmetricSemiseparable(
            [variance] * 2, [[1.0]] * 2, [[variance]] * 2, [[[decay]]]
        )
        factor = matrix.factor()
        expected = -variance * math.expm1(-2.0 * gap / length)
        self.assertAlmostEqual(factor.pivots[1] / expected, 1.0, delta=1e-5)

    def test_regular_matrices_of_the_same_family_still_factor(self) -> None:
        """The same family with distinct times factors, pivots as in closed form.

        For this Markov covariance the pivot at time ``t_k`` is
        ``variance * (1 - exp(-2 (t_k - t_(k-1)) / length))``.
        """
        rng = random.Random(8)
        for trial in range(100):
            matrix, variance, times = self.exponential_covariance(rng, repeated=False)
            gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
            if min(gaps) < 1e-3:
                continue
            factor = matrix.factor()
            length = -gaps[0] / math.log(matrix.entry(1, 0) / variance)
            for position, gap in enumerate(gaps, start=1):
                expected = -variance * math.expm1(-2.0 * gap / length)
                with self.subTest(trial=trial, position=position):
                    self.assertAlmostEqual(
                        factor.pivots[position] / expected, 1.0, delta=1e-9
                    )


class TestSemiseparableAtScale(unittest.TestCase):
    """Linear-cost structure: a 2000-point matrix is handled without a dense form."""

    def test_two_thousand_point_matern32_factor_and_solve(self) -> None:
        """Factor and solve a 2000 x 2000 Matern 3/2 matrix with a small residual.

        No dense matrix is formed. The residual ``A x - b`` is evaluated on 25
        rows by the closed-form kernel (O(n) per row, independent of the
        library) and compared with ``b``; the whole residual is also formed
        with ``matvec`` and checked. With noise variance 0.1 and signal
        variance 2 the condition number is below 1e5, so a residual of 1e-10
        times the right-hand side is a safe bound (a backward-stable solve
        gives about 1e-13). Cost is not asserted.
        """
        rng = random.Random(3)
        count = 2000
        times = [0.0]
        for _ in range(count - 1):
            times.append(times[-1] + rng.uniform(0.05, 0.5))
        variance, length, noise = 2.0, 1.5, 0.1
        matrix = build(matern32_case(times, variance, length, noise), exact=False)
        self.assertEqual(matrix.size, count)
        self.assertEqual(matrix.rank, 2)
        rhs = [rng.uniform(-1.0, 1.0) for _ in range(count)]
        factor = matrix.factor()
        solution = factor.solve(rhs)
        self.assertTrue(factor.positive_definite)
        self.assertEqual(factor.inertia(), (count, 0))
        top = max(abs(v) for v in rhs)
        residual = [a - b for a, b in zip(matrix.matvec(solution), rhs, strict=True)]
        self.assertLessEqual(max(abs(r) for r in residual), 1e-10 * top)
        for row in range(0, count, 80):
            value = (
                math.fsum(
                    matern32(variance, length, times[row] - times[j]) * solution[j]
                    for j in range(count)
                )
                + noise * solution[row]
            )
            self.assertLessEqual(abs(value - rhs[row]), 1e-10 * top)
        whitened = factor.solve_lower(rhs)
        quadratic = math.fsum(
            z * z / d for z, d in zip(whitened, factor.pivots, strict=True)
        )
        direct = math.fsum(r * s for r, s in zip(rhs, solution, strict=True))
        self.assertLessEqual(abs(quadratic - direct), 1e-9 * abs(direct))
        # log det A = sum log D with D_i between noise and variance + noise.
        for pivot in factor.pivots:
            self.assertGreater(pivot, noise * (1 - 1e-9))
            self.assertLessEqual(pivot, variance + noise)


class TestSemiseparableConditioning(unittest.TestCase):
    """A nearly singular positive definite matrix: what is lost, and how much."""

    def test_close_times_and_tiny_noise_matern32(self) -> None:
        """Eight Matern 3/2 points spaced 1e-1 ... 1e-4 apart with noise 1e-12.

        The matrix is defined by the stored float generators; the reference is
        the exact rational solve and ``mpmath.log(det)`` of that matrix, and
        ``mpmath.eigsy`` for the condition number. Observed in this
        environment (relative error of the solution, absolute error of the
        log determinant): spacing 1e-1, cond 2e3: 3e-15 and 1e-15; spacing
        1e-2, cond 2.5e6: 4e-12 and 4e-12; spacing 1e-3, cond 2.5e9: 1e-9 and
        4e-9; spacing 1e-4, cond 1.9e12: 1e-6 and 3e-6. The loss of digits
        follows the condition number. Only what is stable across platforms is
        asserted: the errors stay below ``cond * eps`` (a factor of at least
        150 under the observed values for the solution), the factorization
        still succeeds with positive pivots, the residual ``A x - y`` stays
        below ``1e-10`` (it is small although the solution is not accurate:
        the usual backward-stable behaviour), and ``condition_lower_bound``
        does not exceed the true condition number.
        """
        for delta in (1e-1, 1e-2, 1e-3, 1e-4):
            times = [0.0]
            for index in range(1, 8):
                times.append(times[-1] + delta * (1 + 0.3 * index))
            generators = matern32_case(times, 1.0, 1.0, 1e-12)
            matrix = build(generators, exact=False)
            data = [math.sin(3.0 * t) + 0.5 for t in times]
            dense = reference(generators)
            exact_solution = solve_exact(dense, data)
            eigenvalues = mpmath.eigsy(to_mp(dense), eigvals_only=True)
            condition = float(max(eigenvalues) / min(eigenvalues))
            determinant = det_exact(dense)
            exact_log = mpmath.log(
                mpmath.mpf(determinant.numerator) / determinant.denominator
            )
            with self.subTest(spacing=delta, condition=condition):
                factor = matrix.factor()
                solution = factor.solve(data)
                error = float(
                    max(
                        abs(F(s) - e)
                        for s, e in zip(solution, exact_solution, strict=True)
                    )
                    / max(abs(e) for e in exact_solution)
                )
                log_error = float(abs(factor.log_determinant() - exact_log))
                self.assertLessEqual(error, condition * EPS)
                self.assertLessEqual(log_error, condition * EPS)
                residual = max(
                    abs(a - b)
                    for a, b in zip(matrix.matvec(solution), data, strict=True)
                )
                self.assertLessEqual(residual, 1e-10)
                bound = factor.condition_lower_bound()
                self.assertLessEqual(bound, condition * 1.001)
                # A ratio of the largest to the smallest pivot is above one
                # whenever the pivots differ; its reciprocal is not.
                self.assertGreater(bound, 1.0)
                self.assertTrue(factor.positive_definite)


# ---------------------------------------------------------------------------
# Linear stochastic systems
# ---------------------------------------------------------------------------


def mp_matrix(rows: Sequence[Sequence[Any]]) -> Any:
    """Return an mpmath matrix of floats or Fractions without rounding them."""
    return mpmath.matrix(
        [
            [
                (
                    mpmath.mpf(v.numerator) / v.denominator
                    if isinstance(v, Fraction)
                    else mpmath.mpf(v)
                )
                for v in row
            ]
            for row in rows
        ]
    )


def relative_difference(result: Sequence[Sequence[Any]], expected: Any) -> float:
    """Return ``max|result - expected| / max|expected|`` in 40 digits."""
    size = len(result)
    top = max(abs(expected[i, j]) for i in range(size) for j in range(size))
    worst = max(
        abs(mpmath.mpf(result[i][j]) - expected[i, j])
        for i in range(size)
        for j in range(size)
    )
    return float(worst / top)


def finite_exponential(matrix: Matrix) -> Matrix:
    """Return ``sum_k M^k / k!`` of a nilpotent rational matrix."""
    size = len(matrix)
    total = identity(size)
    term = identity(size)
    for k in range(1, 2 * size + 2):
        term = [[v / k for v in row] for row in mat_mul(term, matrix)]
        total = [
            [a + b for a, b in zip(r, s, strict=True)]
            for r, s in zip(total, term, strict=True)
        ]
    return total


class TestMatrixExponential(unittest.TestCase):
    """``matrix_exponential`` against ``mpmath.expm`` and exact nilpotent sums."""

    def test_random_matrices_across_norms(self) -> None:
        """Random 1 x 1 to 4 x 4 matrices with infinity norm 1e-3 ... 50.

        Reference ``mpmath.expm`` at 40 digits applied to the same floats.
        Observed normwise relative error (max over 20 matrices per norm):
        2.5e-16 (norm 1e-3), 5e-16 (0.1), 1.4e-15 (1), 5.7e-15 (5), 6.9e-14
        (20), 5.7e-14 (50). The squaring phase grows the error with the
        number of squarings; the allowed bounds are 2e-15 (norm up to 0.1),
        5e-15 (norm 1), 2e-14 (norm 5) and 2e-13 (norm 20 and 50), each about
        three times the largest observed value.
        """
        rng = random.Random(7)
        for scale in (1e-3, 1e-1, 1.0, 5.0, 20.0, 50.0):
            bound = {1e-3: 2e-15, 1e-1: 2e-15, 1.0: 5e-15, 5.0: 2e-14}.get(scale, 2e-13)
            for size in (1, 2, 3, 4):
                for repeat in range(5):
                    rows = [
                        [rng.uniform(-1, 1) for _ in range(size)] for _ in range(size)
                    ]
                    norm = max(sum(abs(v) for v in row) for row in rows)
                    rows = [[v * scale / norm for v in row] for row in rows]
                    result = matrix_exponential(rows)
                    expected = mpmath.expm(mp_matrix(rows))
                    with self.subTest(norm=scale, size=size, repeat=repeat):
                        self.assertLessEqual(
                            relative_difference(result, expected),
                            bound,
                        )

    def test_nonnormal_matrices(self) -> None:
        """Strongly nonnormal triangular matrices with off-diagonal 10 ... 1000.

        ``[[-1, c], [0, -2]]`` has ``exp`` entry ``c (e^-1 - e^-2)``, so the
        result is dominated by the off-diagonal part; the 3 x 3 chain adds a
        second coupling. Observed normwise relative error against
        ``mpmath.expm``: 5e-16 and 3e-16 (c = 10), 9e-15 and 1e-14 (c =
        100), 2.3e-14 and 4.9e-14 (c = 1000). The bound 2e-13 is about four
        times the largest observed error; the norm of the matrix is up to
        1003, so ten squarings are involved.
        """
        for coupling in (10.0, 100.0, 1000.0):
            for rows in (
                [[-1.0, coupling], [0.0, -2.0]],
                [[-1.0, coupling, 0.0], [0.0, -2.0, coupling], [0.0, 0.0, -3.0]],
            ):
                with self.subTest(coupling=coupling, size=len(rows)):
                    self.assertLessEqual(
                        relative_difference(
                            matrix_exponential(rows), mpmath.expm(mp_matrix(rows))
                        ),
                        2e-13,
                    )

    def test_closed_forms(self) -> None:
        """Zero matrix, diagonal matrix and planar rotation against closed forms.

        ``exp(0) = I`` exactly; ``exp(diag(d)) = diag(e^d)``; for
        ``[[0, -t], [t, 0]]`` the result is the rotation by ``t``.
        """
        self.assertEqual(
            matrix_exponential([[0.0, 0.0], [0.0, 0.0]]), ((1.0, 0.0), (0.0, 1.0))
        )
        diagonal = matrix_exponential([[-2.0, 0.0], [0.0, 3.0]])
        self.assertLessEqual(abs(diagonal[0][0] / math.exp(-2.0) - 1.0), 1e-14)
        self.assertLessEqual(abs(diagonal[1][1] / math.exp(3.0) - 1.0), 1e-14)
        self.assertEqual(diagonal[0][1], 0.0)
        self.assertEqual(diagonal[1][0], 0.0)
        for t in (0.3, 2.0, 7.5):
            rotation = matrix_exponential([[0.0, -t], [t, 0.0]])
            expected = [
                [mpmath.cos(t), -mpmath.sin(t)],
                [mpmath.sin(t), mpmath.cos(t)],
            ]
            with self.subTest(angle=t):
                for i in range(2):
                    for j in range(2):
                        self.assertLessEqual(
                            abs(rotation[i][j] - expected[i][j]), 1e-14
                        )

    def test_scalar_matches_exp(self) -> None:
        """A 1 x 1 matrix gives ``exp(x)`` within a few units of roundoff."""
        for x in (-30.0, -1.5, 1e-9, 0.7, 12.0):
            with self.subTest(x=x):
                result = matrix_exponential([[x]])[0][0]
                self.assertLessEqual(abs(result / math.exp(x) - 1.0), 1e-13)

    def test_overflow_is_reported(self) -> None:
        """``exp(1000)`` leaves the double range and raises ``OverflowError``."""
        with self.assertRaises(OverflowError):
            matrix_exponential([[1000.0]])

    def test_exact_nilpotent_equals_the_finite_sum(self) -> None:
        """Strictly triangular and similarity-transformed nilpotent matrices.

        ``exp(N) = sum_(k < n) N^k / k!`` computed in this file with exact
        products; the library must agree with ``==``. A conjugate
        ``S N S^-1`` (rational ``S``) is nilpotent but not triangular.
        """
        rng = random.Random(31)
        for size in (1, 2, 3, 4, 5):
            strict = [
                [small(rng) if j > i else F(0) for j in range(size)]
                for i in range(size)
            ]
            with self.subTest(size=size, form="triangular"):
                self.assertEqual(
                    [list(r) for r in matrix_exponential(strict, exact=True)],
                    finite_exponential(strict),
                )
            if size >= 2:
                similarity = identity(size)
                for i in range(size):
                    for j in range(i):
                        similarity[i][j] = F(rng.randint(-3, 3), 2)
                inverse = [
                    list(solve_exact(similarity, [F(int(i == c)) for i in range(size)]))
                    for c in range(size)
                ]
                inverse = transpose(inverse)
                conjugate = mat_mul(mat_mul(similarity, strict), inverse)
                with self.subTest(size=size, form="conjugate"):
                    self.assertEqual(
                        [list(r) for r in matrix_exponential(conjugate, exact=True)],
                        finite_exponential(conjugate),
                    )

    def test_exact_nilpotent_known_values(self) -> None:
        """``exp([[0, 1], [0, 0]]) = [[1, 1], [0, 1]]`` and the 3 x 3 Jordan block."""
        self.assertEqual(
            matrix_exponential([[0, 1], [0, 0]], exact=True),
            ((F(1), F(1)), (F(0), F(1))),
        )
        block = matrix_exponential([[0, 1, 0], [0, 0, 1], [0, 0, 0]], exact=True)
        self.assertEqual(
            block,
            ((F(1), F(1), F(1, 2)), (F(0), F(1), F(1)), (F(0), F(0), F(1))),
        )
        self.assertEqual(matrix_exponential([[0]], exact=True), ((F(1),),))

    def test_exact_refuses_a_matrix_that_is_not_nilpotent(self) -> None:
        """Exact mode raises ``ValueError`` for matrices with a nonzero eigenvalue."""
        for rows in (
            [[1]],
            [[0, 1], [1, 0]],
            [[0, 1], [-1, 0]],
            [[F(1, 2), 0, 0], [0, 0, 1], [0, 0, 0]],
        ):
            with (
                self.subTest(rows=rows),
                self.assertRaisesRegex(ValueError, "nilpotent"),
            ):
                matrix_exponential(rows, exact=True)

    def test_input_validation(self) -> None:
        """Non-square, empty, non-sequence, bool and nonfinite inputs are refused."""
        for label, argument, error in (
            ("empty", [], ValueError),
            ("not square", [[1.0, 2.0]], ValueError),
            ("ragged", [[1.0, 2.0], [3.0]], ValueError),
            ("scalar", 2.0, TypeError),
            ("string", "ab", TypeError),
            ("row scalar", [1.0, 2.0], TypeError),
            ("bool", [[True]], TypeError),
            ("string entry", [["1"]], TypeError),
            ("nan", [[math.nan]], ValueError),
            ("inf", [[math.inf]], ValueError),
        ):
            with self.subTest(label):
                with self.assertRaises(error):
                    matrix_exponential(argument)


class TestDiscretization(unittest.TestCase):
    """``discretize_linear_sde`` against closed forms and ``mpmath.quad``."""

    def test_scalar_ornstein_uhlenbeck_closed_form(self) -> None:
        """``A = e^(-a h)`` and ``Q = q (1 - e^(-2 a h)) / (2 a)``, hand derivation.

        Relative agreement 1e-14 in 40-digit references, over rates and steps
        spanning four orders of magnitude.
        """
        for rate in (0.05, 1.0, 7.0):
            for step in (1e-3, 0.3, 2.0):
                transition, noise = discretize_linear_sde([[-rate]], [[0.8]], step)
                a = mpmath.mpf(rate)
                h = mpmath.mpf(step)
                expected_a = mpmath.exp(-a * h)
                expected_q = mpmath.mpf(0.8) * (1 - mpmath.exp(-2 * a * h)) / (2 * a)
                with self.subTest(rate=rate, step=step):
                    self.assertLessEqual(abs(transition[0][0] / expected_a - 1), 1e-14)
                    self.assertLessEqual(abs(noise[0][0] / expected_q - 1), 1e-13)

    def test_constant_velocity_exact_closed_form(self) -> None:
        """Nilpotent ``F = [[0, 1], [0, 0]]``, ``Q_c = diag(0, q)``, exact.

        ``A = [[1, h], [0, 1]]`` and ``Q = q [[h^3/3, h^2/2], [h^2/2, h]]``,
        by integrating ``exp(F s) Q_c exp(F' s)`` by hand; equality with
        ``==`` for several rational ``h`` and ``q``.
        """
        for h in (F(1, 3), F(2), F(7, 5)):
            for q in (F(1), F(5, 4)):
                transition, noise = discretize_linear_sde(
                    [[0, 1], [0, 0]], [[0, 0], [0, q]], h, exact=True
                )
                with self.subTest(h=h, q=q):
                    self.assertEqual(transition, ((F(1), h), (F(0), F(1))))
                    self.assertEqual(
                        noise,
                        (
                            (q * h**3 / 3, q * h**2 / 2),
                            (q * h**2 / 2, q * h),
                        ),
                    )

    def test_constant_velocity_float_closed_form(self) -> None:
        """The same model in floating point agrees with the closed form to 1e-14."""
        h, q = 0.37, 2.5
        transition, noise = discretize_linear_sde([[0, 1], [0, 0]], [[0, 0], [0, q]], h)
        expected = [
            [q * h**3 / 3, q * h**2 / 2],
            [q * h**2 / 2, q * h],
        ]
        self.assertEqual(transition, ((1.0, h), (0.0, 1.0)))
        for i in range(2):
            for j in range(2):
                self.assertLessEqual(abs(noise[i][j] / expected[i][j] - 1), 1e-14)

    def test_noise_covariance_against_quadrature(self) -> None:
        """``Q(h)`` of a stable 2 x 2 drift against ``mpmath.quad`` of the integral.

        ``Q = int_0^h exp(F s) Q_c exp(F' s) ds`` evaluated at 40 digits with
        ``mpmath.expm`` in the integrand, for a nonsymmetric drift and a full
        symmetric diffusion; ``A`` against ``mpmath.expm(F h)``. Tolerance
        1e-13 normwise (observed well below).
        """
        drift = [[-0.5, 1.2], [-0.3, -1.1]]
        diffusion = [[0.7, 0.2], [0.2, 0.4]]
        for step in (0.05, 0.9, 3.0):
            transition, noise = discretize_linear_sde(drift, diffusion, step)
            f = mp_matrix(drift)
            q = mp_matrix(diffusion)

            def integrand(s: Any, i: int, j: int, f: Any = f, q: Any = q) -> Any:
                """Return entry ``(i, j)`` of ``exp(F s) Q_c exp(F' s)``."""
                e = mpmath.expm(f * s)
                return (e * q * e.T)[i, j]

            expected = mpmath.matrix(2, 2)
            for i in range(2):
                for j in range(2):
                    expected[i, j] = mpmath.quad(
                        lambda s, i=i, j=j: integrand(s, i, j), [0, step]
                    )
            with self.subTest(step=step):
                self.assertLessEqual(relative_difference(noise, expected), 1e-13)
                self.assertLessEqual(
                    relative_difference(transition, mpmath.expm(f * step)), 1e-14
                )

    def test_noise_is_symmetric_and_positive_semidefinite(self) -> None:
        """``Q(h)`` is exactly symmetric in floats and has nonnegative eigenvalues.

        Eigenvalues from ``mpmath.eigsy`` of the exact matrix of the returned
        floats; the smallest may round to a tiny negative value only below
        1e-15 times the largest.
        """
        drift = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, -3.0, -3.0]]
        diffusion = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]]
        for step in (0.01, 0.5, 4.0):
            _, noise = discretize_linear_sde(drift, diffusion, step)
            with self.subTest(step=step):
                for i in range(3):
                    for j in range(3):
                        self.assertEqual(noise[i][j], noise[j][i])
                eigenvalues = mpmath.eigsy(to_mp(noise), eigvals_only=True)
                self.assertGreaterEqual(min(eigenvalues), -1e-15 * max(eigenvalues))

    def test_stationary_identity(self) -> None:
        """For a stable drift ``Q(h) = P - A P A'`` with ``P`` the Lyapunov solution.

        The reference is evaluated at 40 digits: ``P`` is the exact Kronecker
        solve of this file for the Matern 3/2 state (``P = diag(3, 12)``,
        checked by ``==``), ``A = mpmath.expm(F h)``. Observed normwise
        relative error of ``Q`` for steps 0.05, 0.3, 1.5 and 4: 5e-16, 2e-14,
        3e-13 and 5e-13. The loss relative to roundoff comes from the block
        matrix ``[[F, Q_c], [0, -F']] h``, which is strongly nonnormal (norm
        up to 400, nine squarings). The bounds 5e-15, 1e-13, 1.5e-12 and
        2e-12 are about three times the observed values. The transition
        ``A`` read from the same block exponential has relative error 4e-16,
        2.4e-15, 1.5e-14 and 1.3e-13 (bounds 2e-15, 1e-14, 5e-14, 4e-13),
        larger than that of ``matrix_exponential(F h)`` alone (2e-16, 2e-16,
        4e-15, 3e-14), because the block holds the growing ``exp(-F' h)``.
        """
        lam = F(2)
        drift = [[0, 1], [-lam * lam, -2 * lam]]
        diffusion = [[0, 0], [0, 4 * lam**3 * 3]]
        pmat = kron_lyapunov(drift, diffusion)
        self.assertEqual(pmat, [[F(3), F(0)], [F(0), F(12)]])
        stationary = to_mp(pmat)
        bounds = {0.05: 5e-15, 0.3: 1e-13, 1.5: 1.5e-12, 4.0: 2e-12}
        transition_bounds = {0.05: 2e-15, 0.3: 1e-14, 1.5: 5e-14, 4.0: 4e-13}
        for step, bound in bounds.items():
            transition, noise = discretize_linear_sde(drift, diffusion, step)
            exponential = mpmath.expm(to_mp(drift) * mpmath.mpf(step))
            expected = stationary - exponential * stationary * exponential.T
            with self.subTest(step=step):
                self.assertLessEqual(relative_difference(noise, expected), bound)
                self.assertLessEqual(
                    relative_difference(transition, exponential),
                    transition_bounds[step],
                )

    def test_refusals(self) -> None:
        """Asymmetric diffusion, nonpositive or nonfinite step, shape mismatch.

        Types: a bool or string step, non-sequence matrices.
        """
        drift = [[-1.0, 0.0], [0.0, -2.0]]
        diffusion = [[1.0, 0.1], [0.1, 1.0]]
        with self.assertRaisesRegex(ValueError, "symmetric"):
            discretize_linear_sde(drift, [[1.0, 0.1], [0.2, 1.0]], 1.0)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            discretize_linear_sde([[0, 1], [0, 0]], [[0, 0], [1, 1]], F(1), exact=True)
        for step in (0.0, -1.0, math.nan, math.inf, -math.inf):
            with self.subTest(step=step), self.assertRaises(ValueError):
                discretize_linear_sde(drift, diffusion, step)
        with self.assertRaises(ValueError):
            discretize_linear_sde(drift, diffusion, F(0), exact=False)
        with self.assertRaises(ValueError):
            discretize_linear_sde([[0, 1], [0, 0]], [[0, 0], [0, 1]], 0, exact=True)
        with self.assertRaises(ValueError):
            discretize_linear_sde(drift, [[1.0]], 1.0)
        with self.assertRaises(ValueError):
            discretize_linear_sde(drift, [[1.0, 0.0, 0.0]] * 3, 1.0)
        with self.assertRaises(ValueError):
            discretize_linear_sde([[1.0, 2.0]], [[1.0]], 1.0)
        for step in (True, "1", None):
            with self.subTest(step=step), self.assertRaises(TypeError):
                discretize_linear_sde(drift, diffusion, step)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            discretize_linear_sde(1.0, diffusion, 1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            discretize_linear_sde(drift, "ab", 1.0)  # type: ignore[arg-type]

    def test_exact_refuses_a_drift_that_is_not_nilpotent(self) -> None:
        """``exact=True`` with ``F = -1`` raises: ``exp(F h)`` is not rational."""
        with self.assertRaisesRegex(ValueError, "nilpotent"):
            discretize_linear_sde([[-1]], [[1]], 1, exact=True)


# ---------------------------------------------------------------------------
# Lyapunov equation
# ---------------------------------------------------------------------------


def kron_lyapunov(
    drift: Sequence[Sequence[Any]], diffusion: Sequence[Sequence[Any]]
) -> Matrix:
    """Solve ``F P + P F' + Q = 0`` through the full Kronecker system, exactly.

    The unknown is the full ``n^2`` vector ``vec(P)`` (row-major) of
    ``(F (x) I + I (x) F) vec(P) = -vec(Q)``; no symmetry is imposed.
    """
    size = len(drift)
    system = [[F(0)] * (size * size) for _ in range(size * size)]
    for i in range(size):
        for j in range(size):
            row = i * size + j
            for k in range(size):
                system[row][k * size + j] += F(drift[i][k])
                system[row][i * size + k] += F(drift[j][k])
    rhs = [-F(diffusion[i][j]) for i in range(size) for j in range(size)]
    flat = solve_exact(system, rhs)
    return [[flat[i * size + j] for j in range(size)] for i in range(size)]


def lyapunov_residual_exact(
    drift: Sequence[Sequence[Any]],
    diffusion: Sequence[Sequence[Any]],
    solution: Sequence[Sequence[Any]],
) -> Fraction:
    """Return ``max |F P + P F' + Q|`` in rational arithmetic."""
    first = mat_mul(drift, solution)
    second = mat_mul(solution, transpose(drift))
    size = len(drift)
    return max(
        abs(first[i][j] + second[i][j] + F(diffusion[i][j]))
        for i in range(size)
        for j in range(size)
    )


def stable_case(seed: int, size: int) -> tuple[Matrix, Matrix]:
    """Return a rational stable drift and a rational PSD diffusion.

    The drift is a triangular matrix with negative diagonal (eigenvalues
    ``-1 ... -3``, no two summing to zero) conjugated by a unit lower
    triangular rational matrix; the diffusion is ``B B'``.
    """
    rng = random.Random(seed)
    triangle = [
        [
            (-F(rng.randint(2, 6), 2) if i == j else F(rng.randint(-3, 3), 2))
            if j >= i
            else F(0)
            for j in range(size)
        ]
        for i in range(size)
    ]
    similarity = identity(size)
    for i in range(size):
        for j in range(i):
            similarity[i][j] = F(rng.randint(-2, 2), 2)
    inverse = transpose(
        [
            solve_exact(similarity, [F(int(i == c)) for i in range(size)])
            for c in range(size)
        ]
    )
    drift = mat_mul(mat_mul(similarity, triangle), inverse)
    factor = [[F(rng.randint(-3, 3), 2) for _ in range(size)] for _ in range(size)]
    diffusion = mat_mul(factor, transpose(factor))
    return drift, diffusion


class TestLyapunov(unittest.TestCase):
    """The Lyapunov solvers and the residual against exact references."""

    def test_exact_solution_equals_the_kronecker_solve_and_has_zero_residual(
        self,
    ) -> None:
        """Random stable rational drifts of order 1 to 5: ``==`` and residual 0.

        The reference is the full ``n^2``-unknown Kronecker system solved by
        Gaussian elimination here; the residual ``F P + P F' + Q`` is computed
        in this file and by ``lyapunov_residual(exact=True)``; both are 0.
        """
        for size in (1, 2, 3, 4, 5):
            for seed in range(3):
                drift, diffusion = stable_case(100 * size + seed, size)
                result = solve_continuous_lyapunov(drift, diffusion, exact=True)
                with self.subTest(size=size, seed=seed):
                    self.assertEqual(
                        [list(row) for row in result], kron_lyapunov(drift, diffusion)
                    )
                    self.assertEqual(
                        lyapunov_residual_exact(drift, diffusion, result), 0
                    )
                    self.assertEqual(
                        lyapunov_residual(drift, diffusion, result, exact=True), 0
                    )
                    for i in range(size):
                        for j in range(size):
                            self.assertEqual(result[i][j], result[j][i])

    def test_exact_stationary_covariance_of_random_cases_is_psd(self) -> None:
        """For stable drift and ``B B'`` diffusion the solution is accepted.

        Positive semidefiniteness is checked independently: the eigenvalues
        of ``P`` from ``mpmath.eigsy`` are nonnegative.
        """
        for size in (1, 2, 3, 4):
            drift, diffusion = stable_case(500 + size, size)
            result = stationary_covariance(drift, diffusion, exact=True)
            with self.subTest(size=size):
                self.assertEqual(
                    [list(row) for row in result], kron_lyapunov(drift, diffusion)
                )
                eigenvalues = mpmath.eigsy(to_mp(result), eigvals_only=True)
                self.assertGreaterEqual(min(eigenvalues), 0)

    def test_float_solution_agrees_with_the_exact_one(self) -> None:
        """Float ``P`` of the same stable systems is within 1e-12 relative.

        Systems are rounded to floats; the reference is the exact Kronecker
        solve of the stored floats. The systems are well conditioned
        (eigenvalues between -1 and -3, similarity entries up to 1).
        """
        for size in (1, 2, 3, 4):
            for seed in range(3):
                drift, diffusion = stable_case(700 + 10 * size + seed, size)
                drift_f = [[float(v) for v in row] for row in drift]
                diffusion_f = [[float(v) for v in row] for row in diffusion]
                expected = kron_lyapunov(drift_f, diffusion_f)
                result = solve_continuous_lyapunov(drift_f, diffusion_f)
                top = max(abs(v) for row in expected for v in row)
                with self.subTest(size=size, seed=seed):
                    for i in range(size):
                        for j in range(size):
                            self.assertLessEqual(
                                abs(F(result[i][j]) - expected[i][j]), F(1e-12) * top
                            )

    def test_scalar_ornstein_uhlenbeck_stationary_variance(self) -> None:
        """``P = q / (2 a)`` for ``dx = -a x dt + dw`` (scalar closed form)."""
        for a, q in ((F(1), F(1)), (F(3, 2), F(5)), (F(1, 7), F(2, 3))):
            with self.subTest(a=a, q=q):
                self.assertEqual(
                    solve_continuous_lyapunov([[-a]], [[q]], exact=True),
                    ((q / (2 * a),),),
                )
                self.assertEqual(
                    stationary_covariance([[-a]], [[q]], exact=True),
                    ((q / (2 * a),),),
                )
                value = stationary_covariance([[-float(a)]], [[float(q)]])[0][0]
                self.assertLessEqual(abs(value / float(q / (2 * a)) - 1), 4e-16)

    def test_matern32_state_closed_form(self) -> None:
        """Drift ``[[0, 1], [-l^2, -2 l]]``, ``Q_c = diag(0, 4 l^3 s)`` gives ``P``.

        ``P = diag(s, l^2 s)``.

        Closed form of the Matern 3/2 state covariance, exact for ``l = 2``
        and ``s = 3``, and for other rational ``l`` and ``s``.
        """
        for lam, variance in ((F(2), F(3)), (F(1, 2), F(7)), (F(5, 3), F(1, 4))):
            drift = [[0, 1], [-lam * lam, -2 * lam]]
            diffusion = [[0, 0], [0, 4 * lam**3 * variance]]
            expected = ((variance, F(0)), (F(0), lam * lam * variance))
            with self.subTest(lam=lam, variance=variance):
                self.assertEqual(
                    stationary_covariance(drift, diffusion, exact=True), expected
                )

    def test_zero_eigenvalue_is_refused(self) -> None:
        """Position and velocity with ``F = [[0, 1], [0, -2]]`` has no unique solution.

        The eigenvalues are 0 and -2; 0 added to itself is 0, so the position
        variance is not determined (it grows without bound) and the equation
        is refused.
        """
        with self.assertRaisesRegex(ValueError, "no unique solution"):
            solve_continuous_lyapunov([[0, 1], [0, -2]], [[0, 0], [0, 1]], exact=True)

    def test_eigenvalues_summing_to_zero_are_refused(self) -> None:
        """``F = diag(1, -1)`` (eigenvalues 1 and -1) has no unique solution.

        Also a rotation generator ``[[0, 1], [-1, 0]]`` (eigenvalues ``+-i``)
        and a 3 x 3 case with eigenvalues 2, -2 and 1.
        """
        cases = (
            [[1, 0], [0, -1]],
            [[0, 1], [-1, 0]],
            [[2, 0, 0], [0, -2, 0], [0, 0, 1]],
        )
        for drift in cases:
            diffusion = identity(len(drift))
            for exact in (True, False):
                with (
                    self.subTest(drift=drift, exact=exact),
                    self.assertRaisesRegex(ValueError, "no unique solution"),
                ):
                    solve_continuous_lyapunov(drift, diffusion, exact=exact)
                with self.assertRaisesRegex(ValueError, "no unique solution"):
                    stationary_covariance(drift, diffusion, exact=exact)

    def test_stationary_covariance_refuses_an_unstable_drift(self) -> None:
        """An unstable drift gives a negative solution that is refused, not repaired.

        ``F = 1``, ``Q_c = 1`` has ``P = -1/2``; ``F = diag(-1, 2)`` with
        ``Q_c = I`` has ``P = diag(1/2, -1/4)``. ``solve_continuous_lyapunov``
        returns those solutions.
        """
        for exact in (True, False):
            with self.subTest(exact=exact):
                self.assertEqual(
                    solve_continuous_lyapunov([[1]], [[1]], exact=exact)[0][0], -0.5
                )
                with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                    stationary_covariance([[1]], [[1]], exact=exact)
                with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                    stationary_covariance(
                        [[-1, 0], [0, 2]], [[1, 0], [0, 1]], exact=exact
                    )
        value = solve_continuous_lyapunov(
            [[-1, 0], [0, 2]], [[1, 0], [0, 1]], exact=True
        )
        self.assertEqual(value, ((F(1, 2), F(0)), (F(0), F(-1, 4))))

    def test_stationary_covariance_refuses_an_indefinite_diffusion(self) -> None:
        """A stable drift with ``Q_c`` indefinite or negative gives an indefinite ``P``.

        ``F = -1``, ``Q_c = -1`` gives ``P = -1/2``; ``F = -I``,
        ``Q_c = diag(1, -1)`` gives ``P = diag(1/2, -1/2)``.
        """
        for exact in (True, False):
            with self.subTest(exact=exact):
                with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                    stationary_covariance([[-1]], [[-1]], exact=exact)
                with self.assertRaisesRegex(ValueError, "positive semidefinite"):
                    stationary_covariance(
                        [[-1, 0], [0, -1]], [[1, 0], [0, -1]], exact=exact
                    )

    def test_stationary_covariance_accepts_singular_semidefinite_cases(self) -> None:
        """A singular PSD diffusion yields a singular PSD ``P`` that is accepted.

        ``F = diag(-1, -2)``, ``Q_c = diag(1, 0)`` gives ``P = diag(1/2, 0)``
        by hand; ``Q_c = 0`` gives ``P = 0``; the Matern 3/2 state has the
        rank-one diffusion ``diag(0, q)`` and a full-rank ``P``.
        """
        for exact in (True, False):
            with self.subTest(exact=exact):
                result = stationary_covariance(
                    [[-1, 0], [0, -2]], [[1, 0], [0, 0]], exact=exact
                )
                self.assertEqual(result, ((0.5, 0), (0, 0)))
                zero = stationary_covariance(
                    [[-1, 0], [0, -2]], [[0, 0], [0, 0]], exact=exact
                )
                self.assertEqual(zero, ((0, 0), (0, 0)))
        floats = stationary_covariance(
            [[0.0, 1.0], [-4.0, -4.0]], [[0.0, 0.0], [0.0, 96.0]]
        )
        self.assertLessEqual(abs(floats[0][0] / 3.0 - 1), 1e-14)
        self.assertLessEqual(abs(floats[1][1] / 12.0 - 1), 1e-14)

    def test_lyapunov_residual_values(self) -> None:
        """The residual is the largest entry of ``F P + P F' + Q_c`` in absolute value.

        For ``F = [[-1, 0], [1, -2]]``, ``Q = I`` and ``P = 0`` it is the
        largest entry of ``Q``; for a perturbed exact solution it equals the
        perturbation pushed through ``F`` (exact reference of this file).
        """
        drift = [[-1, 0], [1, -2]]
        diffusion = [[1, 0], [0, 1]]
        zero = [[0, 0], [0, 0]]
        self.assertEqual(lyapunov_residual(drift, diffusion, zero), 1.0)
        self.assertEqual(lyapunov_residual(drift, diffusion, zero, exact=True), 1)
        solution = kron_lyapunov(drift, diffusion)
        bumped = [
            [solution[0][0] + F(1, 3), solution[0][1]],
            [solution[1][0], solution[1][1]],
        ]
        expected = lyapunov_residual_exact(drift, diffusion, bumped)
        self.assertEqual(expected, F(2, 3))
        self.assertEqual(
            lyapunov_residual(drift, diffusion, bumped, exact=True), expected
        )
        self.assertLessEqual(
            abs(
                lyapunov_residual(
                    [[-1.0, 0], [1, -2]],
                    diffusion,
                    [[float(v) for v in r] for r in bumped],
                )
                - float(expected)
            ),
            1e-15,
        )
        self.assertEqual(
            lyapunov_residual(
                drift, diffusion, [list(r) for r in solution], exact=True
            ),
            0,
        )

    def test_float_solution_has_a_tiny_residual(self) -> None:
        """The float solution of a stable 3 x 3 system has residual below 1e-14."""
        drift = [[-1.0, 0.4, 0.0], [0.0, -2.0, 0.5], [0.3, 0.0, -1.5]]
        diffusion = [[1.0, 0.2, 0.0], [0.2, 0.5, 0.1], [0.0, 0.1, 0.3]]
        solution = solve_continuous_lyapunov(drift, diffusion)
        self.assertLessEqual(lyapunov_residual(drift, diffusion, solution), 1e-14)

    def test_input_validation(self) -> None:
        """Shape, symmetry and type refusals of the three entry points."""
        drift = [[-1.0, 0.0], [0.0, -2.0]]
        diffusion = [[1.0, 0.0], [0.0, 1.0]]
        for function in (solve_continuous_lyapunov, stationary_covariance):
            with self.subTest(function=function.__name__):
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    function(drift, [[1.0, 0.5], [0.0, 1.0]])
                with self.assertRaises(ValueError):
                    function(drift, [[1.0]])
                with self.assertRaises(ValueError):
                    function([[-1.0, 0.0]], [[1.0]])
                with self.assertRaises(ValueError):
                    function([], [])
                with self.assertRaises(TypeError):
                    function("ab", diffusion)  # type: ignore[arg-type]
                with self.assertRaises(TypeError):
                    function(drift, [[True, 0.0], [0.0, 1.0]])
                with self.assertRaises(ValueError):
                    function(drift, [[math.nan, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            lyapunov_residual(drift, diffusion, [[0.0]])
        with self.assertRaises(ValueError):
            lyapunov_residual(drift, [[1.0]], [[0.0, 0.0], [0.0, 0.0]])
        with self.assertRaises(TypeError):
            lyapunov_residual(drift, diffusion, 3.0)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
