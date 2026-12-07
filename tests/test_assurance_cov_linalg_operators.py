"""Guard branches of the operator classes, the Jacobi factory and Householder QR.

Expected values are exact: the operator applications are products of small
integer matrices written out in the docstrings, and the refusals are checked by
exception type and by a fragment of the message that names the reason.

References:
    [EQ-LINALG-OP-001], [EQ-LINALG-OP-002], [EQ-LINALG-OP-005],
    [EQ-LINALG-KRY-011], [EQ-LINALG-009]. Every case names the closed form it
    checks.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.linalg import (
    BlockDiagonalOperator,
    DiagonalCovariance,
    DiagonalOperator,
    SelectionOperator,
    SumOperator,
    VStackOperator,
    apply,
    apply_transpose,
    materialize,
    weighted_adjoint,
)
from uncertis.numerics.linalg.operators import (
    CallbackOperator,
    DenseOperator,
    OperatorBase,
)
from uncertis.numerics.linalg.preconditioners import jacobi_preconditioner
from uncertis.numerics.linalg.qr import householder_qr


class _Unimplemented(OperatorBase):
    """An operator that implements neither of the two actions."""

    __slots__ = ()


class _SizedDiagonal:
    """An operator-like object that exposes a diagonal of its own length.

    Attributes:
        shape: The reported shape.
        diagonal: The exposed diagonal.

    """

    def __init__(self, shape: tuple[int, int], diagonal: tuple[float, ...]) -> None:
        """Store the shape and the diagonal."""
        self.shape = shape
        self.diagonal = diagonal

    def matvec(self, vector: tuple[float, ...]) -> tuple[float, ...]:
        """Return the vector unchanged."""
        return tuple(vector)

    def rmatvec(self, vector: tuple[float, ...]) -> tuple[float, ...]:
        """Return the vector unchanged."""
        return tuple(vector)


class OperatorBaseContract(unittest.TestCase):
    """The base class refuses to act and describes itself."""

    def test_unimplemented_actions_raise_not_implemented(self) -> None:
        """Both actions of a bare subclass raise ``NotImplementedError``."""
        operator = _Unimplemented(2, 2, name="bare")
        with self.assertRaises(NotImplementedError):
            operator.matvec((1.0, 2.0))
        with self.assertRaises(NotImplementedError):
            operator.rmatvec((1.0, 2.0))

    def test_repr_names_the_class_and_the_shape(self) -> None:
        """A 2 x 3 dense operator reports its name and shape."""
        operator = DenseOperator(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        self.assertEqual(repr(operator), "DenseOperator('dense', shape=(2, 3))")

    def test_vector_that_is_a_string_is_refused(self) -> None:
        """A string is not a vector of real numbers."""
        operator = DenseOperator(((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaisesRegex(TypeError, "sequence of real numbers"):
            operator.matvec("ab")  # type: ignore[arg-type]

    def test_dimensions_must_be_integers(self) -> None:
        """A fractional row count is a type error naming the argument."""
        with self.assertRaisesRegex(TypeError, "rows must be an integer"):
            CallbackOperator((2.5, 2), lambda v: v, lambda v: v)  # type: ignore[arg-type]

    def test_shape_must_be_a_pair(self) -> None:
        """A shape with three entries is refused."""
        with self.assertRaisesRegex(TypeError, "shape must be a pair"):
            CallbackOperator((1, 2, 3), lambda v: v, lambda v: v)  # type: ignore[arg-type]


class OperatorConstructionRefusals(unittest.TestCase):
    """Composite operators refuse empty or inconsistent parts."""

    def test_empty_diagonal_is_refused(self) -> None:
        """A diagonal operator needs at least one entry."""
        with self.assertRaisesRegex(ValueError, "diagonal must be non-empty"):
            DiagonalOperator(())

    def test_selection_index_must_be_an_integer(self) -> None:
        """A float index is a type error."""
        with self.assertRaisesRegex(TypeError, "indices must be integers"):
            SelectionOperator(3, (0, 1.5))  # type: ignore[arg-type]

    def test_empty_sum_and_stacks_are_refused(self) -> None:
        """A sum, a vertical stack and a block diagonal need a part."""
        with self.assertRaisesRegex(ValueError, "terms must be non-empty"):
            SumOperator(())
        with self.assertRaisesRegex(ValueError, "blocks must be non-empty"):
            VStackOperator(())
        with self.assertRaisesRegex(ValueError, "blocks must be non-empty"):
            BlockDiagonalOperator(())

    def test_materializing_an_empty_operator_is_refused(self) -> None:
        """A shape ``(0, 2)`` has no matrix to read off."""
        empty = CallbackOperator((0, 2), lambda v: (), lambda v: (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "empty dimension"):
            materialize(empty)

    def test_weighted_adjoint_metric_dimensions_must_match(self) -> None:
        """A metric of dimension 3 does not fit a 2 x 2 operator."""
        operator = DenseOperator(((1.0, 0.0), (0.0, 1.0)))
        good = DiagonalCovariance((1.0, 1.0))
        bad = DiagonalCovariance((1.0, 1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "metric dimensions must match"):
            weighted_adjoint(operator, domain_metric=bad, range_metric=good)


class FunctionalApplication(unittest.TestCase):
    """``apply`` and ``apply_transpose`` act on any operator."""

    def test_apply_and_apply_transpose_of_a_dense_operator(self) -> None:
        """Apply ``A = [[1, 2, 0], [0, 1, 3]]`` and its transpose.

        ``A (1, 1, 1) = (3, 4)`` and ``A' (1, 1) = (1, 3, 3)``.
        """
        operator = DenseOperator(((1.0, 2.0, 0.0), (0.0, 1.0, 3.0)))
        self.assertEqual(apply(operator, (1.0, 1.0, 1.0)), (3.0, 4.0))
        self.assertEqual(apply_transpose(operator, (1.0, 1.0)), (1.0, 3.0, 3.0))


class JacobiFromAnOperator(unittest.TestCase):
    """The diagonal read from an operator must have the operator's size."""

    def test_exposed_diagonal_of_the_wrong_length_is_refused(self) -> None:
        """A 2 x 2 object that exposes one diagonal entry is inconsistent."""
        with self.assertRaisesRegex(ValueError, "does not match the operator size"):
            jacobi_preconditioner(operator=_SizedDiagonal((2, 2), (1.0,)))  # type: ignore[arg-type]


class HouseholderRankTolerance(unittest.TestCase):
    """The rank tolerance of the QR factorization lies strictly in ``(0, 1)``."""

    def test_tolerance_outside_the_open_interval_is_refused(self) -> None:
        """Zero and one are both refused by name."""
        for bad in (0.0, 1.0, -0.5):
            with self.subTest(tolerance=bad):
                with self.assertRaisesRegex(ValueError, "rank_tolerance must lie"):
                    householder_qr(((1.0, 0.0), (0.0, 1.0)), rank_tolerance=bad)


if __name__ == "__main__":
    unittest.main()
