"""Guard branches of the covariance factors and the prior-preconditioned operators.

Expected values are exact rational arithmetic written in each docstring: a
diagonal factor ``C = diag(s)`` whitens by ``r_i / s_i``; the prior-
preconditioned misfit is ``y + L' J' R^-1 J L y``; the split Hessian is
``L' H L``. All inputs are small integers or powers of two so that every
operation is exact in binary arithmetic.

References:
    [EQ-LINALG-COV-001], [EQ-LINALG-COVPRE-001], [EQ-LINALG-COVPRE-002].
    Every case names the closed form it checks.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg import conjugate_gradient
from uncertis.numerics.linalg.covariance_operators import (
    BlockDiagonalCovariance,
    DenseCovariance,
    DiagonalCovariance,
    ScaledIdentityCovariance,
    _CovarianceBase,
)
from uncertis.numerics.linalg.covariance_preconditioner import (
    PriorPreconditionedMisfit,
    SplitPriorPreconditioning,
    attach_backward_error,
)
from uncertis.numerics.linalg.operators import CallbackOperator, DenseOperator


class _Bare(_CovarianceBase):
    """A covariance factor that implements nothing of the abstract interface."""

    __slots__ = ()


class _CovarianceLike:
    """A covariance-like object that claims to be positive definite.

    It has neither ``solve`` nor ``to_dense``; the subclasses add one each.

    Attributes:
        dimension: What the object reports as its dimension.

    """

    is_positive_definite = True

    def __init__(self, dimension: object) -> None:
        """Store the reported dimension."""
        self.dimension = dimension

    def apply(self, vector: tuple[float, ...]) -> tuple[float, ...]:
        """Return the vector unchanged (the identity covariance)."""
        return tuple(vector)


class _SolvableLike(_CovarianceLike):
    """A covariance-like object that can apply its inverse."""

    def solve(self, vector: tuple[float, ...]) -> tuple[float, ...]:
        """Return the vector unchanged (the identity covariance)."""
        return tuple(vector)


class _DenseLike(_CovarianceLike):
    """A covariance-like object that reports a dense matrix.

    Attributes:
        matrix: What ``to_dense`` returns.

    """

    def __init__(self, dimension: int, matrix: tuple[tuple[float, ...], ...]) -> None:
        """Store the dimension and the dense matrix."""
        super().__init__(dimension)
        self.matrix = matrix

    def to_dense(self) -> tuple[tuple[float, ...], ...]:
        """Return the stored dense matrix."""
        return self.matrix


class AbstractCovarianceInterface(unittest.TestCase):
    """The base class refuses every operation it leaves to its subclasses."""

    def test_every_abstract_operation_raises_not_implemented(self) -> None:
        """Each documented operation of the bare base raises ``NotImplementedError``."""
        bare = _Bare()
        with self.assertRaises(NotImplementedError):
            bare.dimension  # noqa: B018
        for name in ("whiten", "whiten_transpose", "unwhiten", "unwhiten_transpose"):
            with self.subTest(operation=name), self.assertRaises(NotImplementedError):
                getattr(bare, name)((1.0,))
        with self.assertRaises(NotImplementedError):
            bare.log_det()


class DiagonalAndScaledIdentity(unittest.TestCase):
    """Diagonal factors refuse bad deviations; the isotropic one whitens by s."""

    def test_non_positive_deviation_is_refused(self) -> None:
        """A deviation of zero or below has no variance."""
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            DiagonalCovariance.from_standard_deviations((1.0, -2.0))
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            DiagonalCovariance.from_standard_deviations((1.0, math.inf))

    def test_scaled_identity_whitens_by_the_common_deviation(self) -> None:
        """Variance 4 means deviation 2: ``C^-1 (2, 4, 6) = (1, 2, 3)``."""
        factor = ScaledIdentityCovariance(3, 4.0)
        self.assertEqual(factor.dimension, 3)
        self.assertEqual(factor.whiten((2.0, 4.0, 6.0)), (1.0, 2.0, 3.0))
        self.assertEqual(factor.unwhiten((1.0, 2.0, 3.0)), (2.0, 4.0, 6.0))

    def test_scaled_identity_log_det(self) -> None:
        """``log det (4 I_3) = 3 log 4``, to the rounding of one logarithm."""
        factor = ScaledIdentityCovariance(3, 4.0)
        self.assertAlmostEqual(factor.log_det(), 3.0 * math.log(4.0), delta=1e-12)

    def test_scaled_identity_needs_a_positive_integer_dimension(self) -> None:
        """Dimension zero is refused by name."""
        with self.assertRaisesRegex(ValueError, "dimension must be a positive"):
            ScaledIdentityCovariance(0)


class DenseAndBlockRefusals(unittest.TestCase):
    """Dense and block factors name the reason for a malformed argument."""

    def test_covariance_must_be_square(self) -> None:
        """A 2 x 3 array is not a covariance matrix."""
        with self.assertRaisesRegex(ValueError, "covariance must be square"):
            DenseCovariance(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))

    def test_factor_must_be_square(self) -> None:
        """A 2 x 3 lower factor is refused as non-square."""
        with self.assertRaisesRegex(ValueError, "lower must be square"):
            DenseCovariance.from_factor(((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)))

    def test_factor_needs_a_positive_diagonal(self) -> None:
        """A zero on the diagonal makes ``L L'`` singular."""
        with self.assertRaisesRegex(ValueError, "positive diagonal"):
            DenseCovariance.from_factor(((0.0, 0.0), (1.0, 1.0)))

    def test_factor_must_be_lower_triangular(self) -> None:
        """A nonzero entry above the diagonal is refused."""
        with self.assertRaisesRegex(ValueError, "lower triangular"):
            DenseCovariance.from_factor(((1.0, 2.0), (0.0, 1.0)))

    def test_blocks_must_not_be_empty(self) -> None:
        """A block-diagonal covariance without blocks has no dimension."""
        with self.assertRaisesRegex(ValueError, "blocks must be non-empty"):
            BlockDiagonalCovariance(())

    def test_blocks_must_be_covariance_factors(self) -> None:
        """A bare number is not a covariance block."""
        with self.assertRaisesRegex(TypeError, "blocks must be covariance factors"):
            BlockDiagonalCovariance((DiagonalCovariance((1.0,)), 2.0))  # type: ignore[arg-type]


def _jacobian() -> DenseOperator:
    """Return ``J = [[1, 2]]``, a map from two unknowns to one datum.

    References:
        [EQ-LINALG-COVPRE-001]. Entries are exact in binary arithmetic.

    """
    return DenseOperator(((1.0, 2.0),))


class PriorPreconditionedMisfitGuards(unittest.TestCase):
    """The misfit ``I + L' J' R^-1 J L`` refuses inconsistent pieces."""

    def test_jacobian_without_rows_is_refused(self) -> None:
        """A Jacobian with zero rows has no data to misfit."""
        empty = CallbackOperator((0, 2), lambda v: (), lambda v: (0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "positive dimensions"):
            PriorPreconditionedMisfit(
                empty, DiagonalCovariance((1.0,)), DiagonalCovariance((1.0, 1.0))
            )

    def test_noise_without_solve_is_refused(self) -> None:
        """The noise must provide ``solve`` to apply ``R^-1``."""
        with self.assertRaisesRegex(TypeError, "must provide solve"):
            PriorPreconditionedMisfit(
                _jacobian(), _CovarianceLike(1), DiagonalCovariance((1.0, 1.0))
            )

    def test_noise_dimension_must_be_an_integer(self) -> None:
        """A noise object whose dimension is a string is refused by type."""
        with self.assertRaisesRegex(TypeError, "integer dimension"):
            PriorPreconditionedMisfit(
                _jacobian(), _SolvableLike("one"), DiagonalCovariance((1.0, 1.0))
            )

    def test_prior_dimension_must_match_the_columns(self) -> None:
        """A one-dimensional prior against two unknowns is refused with both."""
        with self.assertRaisesRegex(ValueError, "prior has dimension 1, expected 2"):
            PriorPreconditionedMisfit(
                _jacobian(), DiagonalCovariance((1.0,)), DiagonalCovariance((1.0,))
            )

    def test_prior_without_dense_form_cannot_be_factored(self) -> None:
        """A covariance-like prior needs ``to_dense`` to be Cholesky-factored."""
        with self.assertRaisesRegex(TypeError, "needs to_dense"):
            PriorPreconditionedMisfit(
                _jacobian(),
                DiagonalCovariance((1.0,)),
                _CovarianceLike(2),
            )

    def test_prior_that_is_not_definite_is_refused_by_its_factorization(self) -> None:
        """``[[1, 2], [2, 1]]`` has eigenvalue -1, so it has no Cholesky factor."""
        prior = _DenseLike(2, ((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "no Cholesky factor"):
            PriorPreconditionedMisfit(_jacobian(), DiagonalCovariance((1.0,)), prior)

    def test_transpose_equals_forward_and_counts_products(self) -> None:
        """Hand value of ``y + L' J' R^-1 J L y`` for ``y = (1, 1)``.

        With ``L = diag(1, 3)`` (prior variances 1 and 9), ``R = 4`` and
        ``J = [1, 2]``: ``L y = (1, 3)``, ``J L y = 7``, ``R^-1 * 7 = 7/4``,
        ``J' * 7/4 = (7/4, 7/2)``, ``L' * (...) = (7/4, 21/2)``; the sum with
        ``y`` is ``(11/4, 23/2)``. The operator is symmetric, so ``rmatvec``
        gives the same vector, and each application multiplies once by ``J``
        and once by ``J'``.
        """
        operator = PriorPreconditionedMisfit(
            _jacobian(), DiagonalCovariance((4.0,)), DiagonalCovariance((1.0, 9.0))
        )
        expected = (2.75, 11.5)
        self.assertEqual(operator.matvec((1.0, 1.0)), expected)
        self.assertEqual(operator.rmatvec((1.0, 1.0)), expected)
        counts = operator.jacobian_counts
        self.assertEqual((counts.forward, counts.transpose), (2, 2))


class SplitPriorGuards(unittest.TestCase):
    """The split Hessian ``L' H L`` is symmetric."""

    def test_transpose_equals_forward(self) -> None:
        """For ``H = diag(2, 8)`` and ``C = diag(4, 1)`` (``L = diag(2, 1)``).

        ``L' H L = diag(2 * 4, 8 * 1) = diag(8, 8)``, so ``(1, 2)`` maps to
        ``(8, 16)`` under both ``matvec`` and ``rmatvec``.
        """
        split = SplitPriorPreconditioning(
            DenseOperator(((2.0, 0.0), (0.0, 8.0))), DiagonalCovariance((4.0, 1.0))
        )
        self.assertEqual(split.matvec((1.0, 2.0)), (8.0, 16.0))
        self.assertEqual(split.rmatvec((1.0, 2.0)), (8.0, 16.0))


class BackwardErrorOfZeroData(unittest.TestCase):
    """A zero right-hand side has the zero solution and a zero gap."""

    def test_zero_data_gives_zero_recursive_gap(self) -> None:
        """``A x = 0`` is solved by ``x = 0`` with residual 0 and data norm 0.

        Both scales vanish, so the gap between the recursive and the true
        residual is reported as exactly zero rather than as ``0 / 0``.
        """
        operator = DenseOperator(((2.0, 0.0), (0.0, 3.0)))
        result = conjugate_gradient(operator, (0.0, 0.0))
        attached = attach_backward_error(operator, (0.0, 0.0), result)
        self.assertEqual(attached.recursive_residual_gap, 0.0)
        self.assertEqual(attached.eta, 0.0)


if __name__ == "__main__":
    unittest.main()
