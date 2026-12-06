"""Scale and shape assurance for the dense Cholesky, solve and SVD kernels.

The pivot floor of ``cholesky_semidefinite`` and the squared column norms of
the one-sided Jacobi SVD must not depend on the absolute scale of the input,
and the triangular solves, ``cholesky`` and ``symmetric_eigen`` must refuse a
misshapen argument. References are exact power-of-two scaling relations
(``chol(4^k A) = 2^k chol(A)`` and ``S(2^k A) = 2^k S(A)`` bit for bit),
closed forms for diagonal matrices, the closed-form singular values of a small
matrix and reconstruction residuals summed with ``math.fsum``.

Fixed tolerances (chosen before the fix): ``CLOSED_FORM_RTOL`` for a value
compared with a closed form, ``RESIDUAL_RTOL`` for a reconstruction residual
relative to the largest entry.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.linalg import (
    DenseMatrixCovariance,
    cholesky,
    cholesky_semidefinite,
    cholesky_solve,
    numerical_rank,
    pseudo_inverse,
    singular_value_decomposition,
    solve_lower,
    solve_upper,
    symmetric_eigen,
)
from uncertis.numerics.linalg.dense import symmetrize

CLOSED_FORM_RTOL = 1e-13
RESIDUAL_RTOL = 1e-14

# A'A = [[14, 15], [15, 30]] has eigenvalues 39 and 5.
SVD_A = ((1.0, 2.0), (3.0, 1.0), (2.0, 5.0))
SVD_A_VALUES = (math.sqrt(39.0), math.sqrt(5.0))


def scaled(matrix, factor):
    """Return ``matrix`` with every entry multiplied by ``factor`` (exact for 2^k)."""
    return tuple(tuple(value * factor for value in row) for row in matrix)


def ldexp_matrix(matrix, exponent):
    """Return ``2^exponent`` times ``matrix`` by exact exponent shifts."""
    return tuple(tuple(math.ldexp(v, exponent) for v in row) for row in matrix)


def random_psd(rng, size, rank):
    """Return a seeded random symmetric positive semidefinite ``B B'`` matrix."""
    b = [[rng.uniform(-1.0, 1.0) for _ in range(rank)] for _ in range(size)]
    return tuple(
        tuple(math.fsum(b[i][k] * b[j][k] for k in range(rank)) for j in range(size))
        for i in range(size)
    )


def product_residual(lower, matrix):
    """Return ``max |A - L L'|`` with every inner product summed by fsum."""
    size = len(matrix)
    return max(
        abs(matrix[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(size)))
        for i in range(size)
        for j in range(size)
    )


def max_abs(matrix):
    """Return the largest absolute entry of a matrix."""
    return max(abs(v) for row in matrix for v in row)


class CholeskySemidefiniteScaleTest(unittest.TestCase):
    """The semidefinite pivot floor is relative to the largest entry."""

    def test_power_of_two_scaling_is_exact(self):
        """``chol(4^k A) = 2^k chol(A)`` bit for bit, also for rank-deficient A."""
        rng = random.Random(20261206)
        cases = [random_psd(rng, 4, 4), random_psd(rng, 4, 2), ((1.0, 1.0), (1.0, 1.0))]
        for matrix in cases:
            base = cholesky_semidefinite(matrix)
            for k in (-400, -90, -20, 20, 90, 400):
                got = cholesky_semidefinite(ldexp_matrix(matrix, 2 * k))
                self.assertEqual(got, ldexp_matrix(base, k), msg=f"k={k}")

    def test_tiny_off_diagonal_is_kept(self):
        """A PSD matrix near 1e-26 keeps its off-diagonal entry."""
        s = 1e-26
        factor = cholesky_semidefinite([[2 * s, s], [s, 2 * s]])
        expected = math.sqrt(s / 2.0)
        self.assertLessEqual(abs(factor[1][0] - expected), CLOSED_FORM_RTOL * expected)
        self.assertLessEqual(
            abs(factor[1][1] - math.sqrt(1.5 * s)), CLOSED_FORM_RTOL * math.sqrt(s)
        )

    def test_reconstruction_residual_at_small_scales(self):
        """``L L'`` reproduces a random PSD matrix scaled far below one."""
        rng = random.Random(7)
        matrix = random_psd(rng, 5, 3)
        for k in (-200, -100, -60):
            target = ldexp_matrix(matrix, k)
            lower = cholesky_semidefinite(target)
            self.assertLessEqual(
                product_residual(lower, target), RESIDUAL_RTOL * max_abs(target)
            )

    def test_indefinite_tiny_matrix_is_refused(self):
        """``diag(1, -1)`` is refused at every scale, tiny ones included."""
        for scale in (1e-12, 1e-30, 1e-300, 1.0, 1e30):
            with self.subTest(scale=scale):
                matrix = ((scale, 0.0), (0.0, -scale))
                with self.assertRaises(ValueError):
                    cholesky_semidefinite(matrix)
        with self.assertRaises(ValueError):
            DenseMatrixCovariance([[1e-12, 0.0], [0.0, -1e-12]])

    def test_relative_rounding_noise_is_accepted_at_any_scale(self):
        """A pivot of ``-1e-14`` times the largest entry is accepted at any scale."""
        for scale in (1e-30, 1.0, 1e30):
            with self.subTest(scale=scale):
                matrix = scaled(((1.0, 1.0), (1.0, 1.0 - 1e-14)), scale)
                factor = cholesky_semidefinite(matrix)
                self.assertEqual(factor[1][1], 0.0)

    def test_zero_matrix_gives_zero_factor(self):
        """The all-zero matrix keeps returning the zero factor."""
        self.assertEqual(
            cholesky_semidefinite([[0.0, 0.0], [0.0, 0.0]]),
            ((0.0, 0.0), (0.0, 0.0)),
        )

    def test_non_finite_entry_is_refused(self):
        """A NaN or infinite entry raises instead of passing as semidefinite."""
        for bad in (math.nan, math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cholesky_semidefinite([[1.0, 0.0], [0.0, bad]])


class SymmetrizeScaleTest(unittest.TestCase):
    """The symmetry tolerance of ``symmetrize`` is relative to the largest entry."""

    def test_tiny_asymmetric_matrix_is_refused(self):
        """A tiny matrix with mirror entries 0 and 5e-21 is not symmetric."""
        with self.assertRaises(ValueError):
            symmetrize([[1e-20, 5e-21], [0.0, 1e-20]])

    def test_zero_pair_and_zero_matrix_pass(self):
        """Exactly zero mirror pairs and the zero matrix are symmetric."""
        self.assertEqual(symmetrize([[0.0, 0.0], [0.0, 0.0]]), ((0.0, 0.0), (0.0, 0.0)))
        self.assertEqual(
            symmetrize([[1e-20, 0.0], [0.0, 2e-20]]), ((1e-20, 0.0), (0.0, 2e-20))
        )

    def test_decision_does_not_depend_on_scale(self):
        """The same relative mismatch is accepted or refused at every scale."""
        for scale in (1e-30, 1.0, 1e30):
            with self.subTest(scale=scale):
                near = scaled(((1.0, 0.5), (0.5 * (1.0 + 1e-14), 1.0)), scale)
                symmetrize(near)
                far = scaled(((1.0, 0.5), (0.5 * (1.0 + 1e-6), 1.0)), scale)
                with self.assertRaises(ValueError):
                    symmetrize(far)


class JacobiSvdScaleTest(unittest.TestCase):
    """The Jacobi SVD, rank and pseudo-inverse are valid across the double range."""

    def test_power_of_two_scaling_is_exact(self):
        """``S(2^k A) = 2^k S(A)`` with identical ``U`` and ``V`` on 50 matrices."""
        rng = random.Random(20261207)
        for _ in range(50):
            rows, cols = rng.randint(1, 5), rng.randint(1, 5)
            matrix = tuple(
                tuple(rng.uniform(-3.0, 3.0) for _ in range(cols)) for _ in range(rows)
            )
            base = singular_value_decomposition(matrix)
            for k in (-900, -520, -60, 60, 500, 900):
                other = singular_value_decomposition(ldexp_matrix(matrix, k))
                self.assertEqual(
                    other.singular_values,
                    tuple(math.ldexp(s, k) for s in base.singular_values),
                )
                self.assertEqual(other.u, base.u)
                self.assertEqual(other.v, base.v)

    def test_closed_form_singular_values_at_extreme_scales(self):
        """Singular values of a 3x2 matrix match ``sqrt(39), sqrt(5)`` at all scales."""
        for scale in (1e-300, 1e-170, 1e-158, 1e-156, 1e154, 1e300):
            with self.subTest(scale=scale):
                values = singular_value_decomposition(
                    scaled(SVD_A, scale)
                ).singular_values
                for got, want in zip(values, SVD_A_VALUES, strict=True):
                    self.assertLessEqual(
                        abs(got / scale - want), CLOSED_FORM_RTOL * want
                    )
                self.assertEqual(numerical_rank(scaled(SVD_A, scale)), 2)

    def test_diagonal_closed_form(self):
        """A diagonal matrix has its absolute diagonal sorted down as spectrum."""
        for scale in (1e-300, 1e-200, 1e-160, 1e200, 1e300):
            with self.subTest(scale=scale):
                matrix = ((3.0 * scale, 0.0), (0.0, -4.0 * scale))
                values = singular_value_decomposition(matrix).singular_values
                self.assertEqual(values, (4.0 * scale, 3.0 * scale))

    def test_reconstruction_residual(self):
        """``U diag(sigma) V'`` reproduces a random matrix far from unit scale."""
        rng = random.Random(11)
        matrix = tuple(
            tuple(rng.uniform(-1.0, 1.0) for _ in range(3)) for _ in range(4)
        )
        for k in (-950, -500, 500, 950):
            target = ldexp_matrix(matrix, k)
            rebuilt = singular_value_decomposition(target).reconstruct()
            gap = max(
                abs(a - b)
                for ra, rb in zip(target, rebuilt, strict=True)
                for a, b in zip(ra, rb, strict=True)
            )
            self.assertLessEqual(gap, 5e-15 * max_abs(target), msg=f"k={k}")

    def test_rank_is_relative_to_the_largest_singular_value(self):
        """Rank of ``diag(1, 1e-10)`` is 2 and of ``diag(1, 1e-17)`` is 1."""
        for scale in (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e200, 1e300):
            with self.subTest(scale=scale):
                self.assertEqual(
                    numerical_rank(((scale, 0.0), (0.0, 1e-10 * scale))), 2
                )
                self.assertEqual(
                    numerical_rank(((scale, 0.0), (0.0, 1e-17 * scale))), 1
                )

    def test_pseudo_inverse_of_scaled_identity(self):
        """The pseudo-inverse of ``s I`` is ``(1/s) I`` for s from 1e-300 to 1e300."""
        for scale in (1e-300, 1e-160, 1e-100, 1e100, 1e160, 1e300):
            with self.subTest(scale=scale):
                result = pseudo_inverse(((scale, 0.0), (0.0, scale)))
                want = 1.0 / scale
                for i in range(2):
                    self.assertLessEqual(
                        abs(result[i][i] - want), CLOSED_FORM_RTOL * want
                    )
                    self.assertEqual(result[i][1 - i], 0.0)

    def test_overflowing_pseudo_inverse_entry_raises(self):
        """A pseudo-inverse entry beyond the double range raises, not ``inf``."""
        with self.assertRaises(ValueError):
            pseudo_inverse(((5e-324, 0.0), (0.0, 5e-324)))

    def test_overflowing_singular_value_raises(self):
        """A singular value beyond the double range is refused."""
        with self.assertRaises(ValueError):
            singular_value_decomposition(((1e308, 1e308), (1e308, 1e308)))
        values = singular_value_decomposition(
            ((1e308, 0.0), (0.0, 1e308))
        ).singular_values
        self.assertEqual(values, (1e308, 1e308))

    def test_zero_matrix_is_unchanged(self):
        """The zero matrix keeps zero singular values, rank 0 and zero inverse."""
        zero = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
        self.assertEqual(singular_value_decomposition(zero).singular_values, (0.0, 0.0))
        self.assertEqual(numerical_rank(zero), 0)
        self.assertEqual(pseudo_inverse(zero), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))


class ShapeValidationTest(unittest.TestCase):
    """Misshapen arguments are refused instead of silently truncated."""

    def test_solve_lower_wrong_length(self):
        """A right-hand side of the wrong length raises in both directions."""
        lower = ((1.0, 0.0), (1.0, 1.0))
        for rhs in ((1.0,), (1.0, 2.0, 3.0)):
            with self.subTest(rhs=rhs):
                with self.assertRaises(ValueError):
                    solve_lower(lower, rhs)

    def test_solve_upper_and_cholesky_solve_wrong_length(self):
        """The upper solve and the factor solve refuse a wrong-length vector."""
        upper = ((1.0, 1.0), (0.0, 1.0))
        for rhs in ((1.0,), (1.0, 2.0, 3.0)):
            with self.subTest(rhs=rhs):
                with self.assertRaises(ValueError):
                    solve_upper(upper, rhs)
                with self.assertRaises(ValueError):
                    cholesky_solve(((1.0, 0.0), (1.0, 1.0)), rhs)

    def test_solves_still_correct(self):
        """A valid system is solved as before (closed form ``x = (1, 1)``)."""
        self.assertEqual(solve_lower(((1.0, 0.0), (1.0, 1.0)), (1.0, 2.0)), (1.0, 1.0))
        self.assertEqual(solve_upper(((1.0, 1.0), (0.0, 1.0)), (2.0, 1.0)), (1.0, 1.0))

    def test_cholesky_refuses_non_square(self):
        """A 2x3, 3x2 or ragged matrix is refused by ``cholesky``."""
        for matrix in (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
            ((1.0, 0.0), (0.0,)),
        ):
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    cholesky(matrix)

    def test_symmetric_eigen_refuses_non_square(self):
        """A 2x3 matrix is refused by ``symmetric_eigen``; a NaN too."""
        with self.assertRaises(ValueError):
            symmetric_eigen([[2.0, 1.0, 5.0], [1.0, 2.0, 5.0]])
        with self.assertRaises(ValueError):
            symmetric_eigen([[2.0, math.nan], [math.nan, 2.0]])


if __name__ == "__main__":
    unittest.main()
