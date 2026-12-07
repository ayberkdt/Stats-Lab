"""Guard branches of the sparse LU factorization and its SciPy bridges.

The matrix ``A = [[1, 0, 1], [1, 1, 1], [0, 0, 1]]`` has the exact solution
``x = (1, 2, 3)`` for ``b = (4, 6, 3)`` and ``A' x = b`` for
``x = (-2, 6, -1)`` (each row of ``A'`` multiplied out by hand in the
docstrings); all entries and multipliers are small integers, so every
operation of the elimination is exact. The SciPy cases are skipped where
SciPy is not installed.

References:
    [EQ-LINALG-SPLU-001], [EQ-LINALG-SPLU-003]. Every case names the closed
    form it checks.

"""

from __future__ import annotations

import importlib.util
import unittest

from uncertis.numerics.linalg.sparse import CSRMatrix
from uncertis.numerics.linalg.sparse_factorization import SparseFactorizationError
from uncertis.numerics.linalg.sparse_lu import (
    from_scipy_sparse,
    scipy_splu_solve,
    sparse_lu_factor,
    to_scipy_csr,
)

HAVE_SCIPY = (
    importlib.util.find_spec("scipy") is not None
    and importlib.util.find_spec("numpy") is not None
)


def _matrix() -> CSRMatrix:
    """Return ``[[1, 0, 1], [1, 1, 1], [0, 0, 1]]`` in CSR form.

    References:
        [EQ-LINALG-SPLU-001]. Entries are small integers.

    """
    return CSRMatrix(
        (3, 3), (0, 2, 5, 6), (0, 2, 0, 1, 2, 2), (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    )


class CancellationInTheUpperFactor(unittest.TestCase):
    """An entry of ``U`` that cancels exactly is not stored."""

    def test_exact_cancellation_leaves_the_solution_unchanged(self) -> None:
        """Third column: ``u_12 = a_12 - l_10 a_02 = 1 - 1 * 1 = 0``.

        The multiplier ``l_10`` is 1, so the entry above the diagonal of the
        second pivot row cancels to exactly zero and is dropped from ``U``;
        the solve of ``A x = (4, 6, 3)`` still gives ``(1, 2, 3)`` exactly.
        """
        factorization = sparse_lu_factor(_matrix())
        self.assertEqual(tuple(factorization.solve((4.0, 6.0, 3.0))), (1.0, 2.0, 3.0))


@unittest.skipUnless(HAVE_SCIPY, "SciPy is not installed")
class ScipyBridges(unittest.TestCase):
    """The SciPy conversions are copies with the stated types and checks."""

    def test_conversion_types(self) -> None:
        """``array=True`` gives a ``csr_array``, the default a ``csr_matrix``."""
        import scipy.sparse as sparse

        self.assertIsInstance(to_scipy_csr(_matrix()), sparse.csr_matrix)
        self.assertIsInstance(to_scipy_csr(_matrix(), array=True), sparse.csr_array)
        self.assertEqual(to_scipy_csr(_matrix()).shape, (3, 3))

    def test_conversion_refuses_a_list(self) -> None:
        """A nested list is not a sparse matrix of this library."""
        with self.assertRaisesRegex(TypeError, "must be a CSRMatrix"):
            to_scipy_csr([[1.0]])  # type: ignore[arg-type]

    def test_round_trip_of_integer_matrix(self) -> None:
        """An int64 SciPy matrix with small entries comes back as floats."""
        import numpy
        import scipy.sparse as sparse

        source = sparse.csr_matrix(numpy.array([[1, 0], [2, 3]], dtype=numpy.int64))
        result = from_scipy_sparse(source)
        self.assertEqual(tuple(result.data), (1.0, 2.0, 3.0))
        self.assertEqual(result.shape, (2, 2))

    def test_round_trip_of_float_matrix(self) -> None:
        """A float64 SciPy matrix keeps its stored values."""
        import numpy
        import scipy.sparse as sparse

        source = sparse.csr_matrix(numpy.array([[0.5, 0.0], [0.0, 2.5]]))
        self.assertEqual(tuple(from_scipy_sparse(source).data), (0.5, 2.5))

    def test_non_sparse_object_is_refused(self) -> None:
        """A dense NumPy array is not a SciPy sparse object."""
        import numpy

        with self.assertRaisesRegex(TypeError, "must be a SciPy sparse"):
            from_scipy_sparse(numpy.eye(2))

    def test_one_dimensional_sparse_array_is_refused(self) -> None:
        """A one-dimensional ``coo_array`` is not a matrix."""
        import numpy
        import scipy.sparse as sparse

        vector = sparse.coo_array(numpy.array([1.0, 2.0]))
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            from_scipy_sparse(vector)

    def test_complex_dtype_is_refused(self) -> None:
        """Complex entries have no float64 reading."""
        import numpy
        import scipy.sparse as sparse

        source = sparse.csr_matrix(numpy.array([[1j, 0.0], [0.0, 1.0]]))
        with self.assertRaisesRegex(TypeError, "unsupported dtype"):
            from_scipy_sparse(source)

    def test_integer_beyond_float64_precision_is_refused(self) -> None:
        """``2**62 + 1`` has no exact float64 value (spacing 1024 there)."""
        import numpy
        import scipy.sparse as sparse

        source = sparse.csr_matrix(
            numpy.array([[2**62 + 1, 0], [0, 1]], dtype=numpy.int64)
        )
        with self.assertRaisesRegex(ValueError, "not exactly representable"):
            from_scipy_sparse(source)

    def test_scipy_solve_matches_the_hand_solution(self) -> None:
        """Both SciPy solves equal the hand solutions.

        ``A x = (4, 6, 3)`` gives ``(1, 2, 3)``; ``A' x = (4, 6, 3)`` gives
        ``(-2, 6, -1)`` since the rows of ``A'`` are ``(1, 1, 0)``, ``(0, 1, 0)``
        and ``(1, 1, 1)``. Both are exact in this elimination.
        """
        forward = scipy_splu_solve(_matrix(), (4.0, 6.0, 3.0))
        backward = scipy_splu_solve(_matrix(), (4.0, 6.0, 3.0), transpose=True)
        self.assertEqual(forward.solution, (1.0, 2.0, 3.0))
        self.assertFalse(forward.transpose)
        self.assertEqual(backward.solution, (-2.0, 6.0, -1.0))
        self.assertTrue(backward.transpose)

    def test_scipy_refusal_of_a_singular_matrix_is_reported(self) -> None:
        """``[[1, 1], [1, 1]]`` is exactly singular and the refusal is raised."""
        singular = CSRMatrix((2, 2), (0, 2, 4), (0, 1, 0, 1), (1.0, 1.0, 1.0, 1.0))
        with self.assertRaisesRegex(SparseFactorizationError, "refused the matrix"):
            scipy_splu_solve(singular, (1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
