"""Boundary tests for the guard branches of ``uq.surrogates.reduced_order``.

Refusals are asserted by exception type and a fragment of the message that
names the reason. Positive cases use independent facts: the eigenvalues of a
cyclic permutation matrix are the roots of unity; a Givens rotation must
annihilate its second component; the constant of a Galerkin model with no
other terms is ``V' c``; and SINDy on the exact vector field ``(-y, x)`` with
a quadratic library must return the support ``{y}`` and ``{x}`` with
coefficients ``-1`` and ``1``.
"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from uncertis.numerics.linalg.nonsymmetric import _block_eigenvalues
from uncertis.uq.surrogates import reduced_order as ro


class DictionaryTests(unittest.TestCase):
    """Validation and optional blocks of the feature dictionaries."""

    def test_empty_dictionary_is_refused(self) -> None:
        """A dictionary without functions has no feature."""
        with self.assertRaisesRegex(ValueError, "at least one function"):
            ro.FeatureDictionary(1, (), ())

    def test_names_must_pair_with_functions(self) -> None:
        """One function with two names is refused."""
        with self.assertRaisesRegex(ValueError, "same length"):
            ro.FeatureDictionary(1, (lambda state: 1.0,), ("a", "b"))

    def test_rbf_blocks_can_be_left_out(self) -> None:
        """Without constant and linear terms only the bumps remain."""
        full = ro.rbf_dictionary([(0.0,), (1.0,)], 0.5)
        bare = ro.rbf_dictionary(
            [(0.0,), (1.0,)], 0.5, include_constant=False, include_linear=False
        )
        self.assertEqual(full.names, ("1", "rbf0", "rbf1", "x0"))
        self.assertEqual(bare.names, ("rbf0", "rbf1"))
        self.assertEqual(bare.size, 2)


class EigenSolverTests(unittest.TestCase):
    """The QR iteration for eigenvalues and its helpers."""

    def test_block_without_coupling_keeps_its_diagonal(self) -> None:
        """One zero beside the diagonal suffices, also for two equal entries."""
        self.assertEqual(_block_eigenvalues(1.5, 0.0, 0.0, 1.5), (1.5, 1.5))
        self.assertEqual(_block_eigenvalues(3.0, 7.0, 0.0, 1.0), (3.0, 1.0))
        self.assertEqual(_block_eigenvalues(1.0, 0.0, 7.0, 3.0), (1.0, 3.0))

    def test_block_with_real_and_with_complex_eigenvalues(self) -> None:
        """``x^2 = 6`` keeps all digits, ``x^2 = -4`` gives an exact pair.

        Entries of size 1e200 and 1e-200 neither overflow nor vanish.
        """
        for size in (1.0, 1e200, 1e-200):
            far, near = _block_eigenvalues(0.0, 2.0 * size, 3.0 * size, 0.0)
            self.assertAlmostEqual(far.real / size, math.sqrt(6.0), places=14)
            self.assertAlmostEqual(near.real / size, -math.sqrt(6.0), places=14)
            self.assertEqual((far.imag, near.imag), (0.0, 0.0))
            upper, lower = _block_eigenvalues(size, -size, 4.0 * size, size)
            self.assertAlmostEqual(upper.real / size, 1.0, places=14)
            self.assertAlmostEqual(upper.imag / size, 2.0, places=14)
            self.assertEqual(upper.conjugate(), lower)
        # The small root of x^2 - x + 1e-12 is no difference of large numbers.
        _, small = _block_eigenvalues(1.0, 1e-6, -1e-6, 0.0)
        self.assertAlmostEqual(small.real / 1e-12, 1.0, places=11)

    def test_triangular_matrix_keeps_its_diagonal(self) -> None:
        """An upper-triangular matrix is already in Hessenberg form.

        The eigenvalues are the diagonal 3, 2, 1 (sorted by modulus).
        """
        values, _ = ro.eigen_general(
            [[1.0, 2.0, 3.0], [0.0, 2.0, 5.0], [0.0, 0.0, 3.0]]
        )
        for got, want in zip(values, (3.0, 2.0, 1.0), strict=True):
            self.assertAlmostEqual(abs(got - want), 0.0, delta=1e-9)

    def test_cyclic_permutation_needs_the_exceptional_shift(self) -> None:
        """The 4 x 4 cyclic shift has the eigenvalues 1, i, -1, -i.

        The shifts of the last block stall on this matrix (all eigenvalues have
        the same modulus); the iteration must still reach the four roots of
        unity within 1e-8.
        """
        n = 4
        shift = [[1.0 if j == (i + 1) % n else 0.0 for j in range(n)] for i in range(n)]
        values, _ = ro.eigen_general(shift)
        roots = [cmath.exp(2j * math.pi * k / n) for k in range(n)]
        for root in roots:
            self.assertLess(min(abs(v - root) for v in values), 1e-8)
        self.assertEqual(len(values), n)


class RankSelectionTests(unittest.TestCase):
    """The energy rule of the POD truncation."""

    def test_full_energy_selects_the_full_numerical_rank_despite_rounding(self) -> None:
        """The running sum of these squares is one ulp below their exact sum.

        A rule 'smallest r with cumulative >= energy * total' would not
        terminate inside the loop for energy 1; the documented answer for
        energy 1 is every mode of the numerical rank (5 here).
        """
        spectrum = (
            0.9522444552911937,
            0.7609477375418205,
            0.6768485398499744,
            0.5528595762929651,
            0.34570041470875246,
        )
        squares = [s * s for s in spectrum]
        running = 0.0
        for value in squares:
            running += value
        self.assertLess(running, math.fsum(squares))
        rank = ro._select_rank(spectrum, 5, None, 1.0, default_numerical=False)
        self.assertEqual(rank, 5)


class PodGuardTests(unittest.TestCase):
    """Length checks of the POD basis."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build a rank-two basis of a planar rotation embedded in 3-D."""
        cls.snapshots = [
            (math.cos(0.3 * k), math.sin(0.3 * k), 0.5 * math.cos(0.3 * k))
            for k in range(12)
        ]
        cls.basis = ro.fit_pod(cls.snapshots, rank=2)

    def test_state_derivative_and_coefficient_lengths_are_checked(self) -> None:
        """Wrong-length state, derivative and coefficient vectors are refused."""
        with self.assertRaisesRegex(ValueError, "basis dimension"):
            self.basis.project((1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "basis dimension"):
            self.basis.project_derivative((1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "basis rank"):
            self.basis.lift((1.0,))

    def test_relative_error_needs_non_zero_centred_snapshots(self) -> None:
        """Snapshots equal to the mean have zero norm to divide by."""
        with self.assertRaisesRegex(ValueError, "identically zero"):
            self.basis.reconstruction_error([self.basis.mean] * 3, relative=True)

    def test_absolute_error_of_the_mean_snapshots_is_zero(self) -> None:
        """The absolute error needs no reference and the mean has zero error."""
        self.assertEqual(self.basis.reconstruction_error([self.basis.mean] * 3), 0.0)


class GalerkinGuardTests(unittest.TestCase):
    """Validation of the intrusive Galerkin reduction and simulation."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the same rank-two basis as the POD tests."""
        snapshots = [
            (math.cos(0.3 * k), math.sin(0.3 * k), 0.5 * math.cos(0.3 * k))
            for k in range(12)
        ]
        cls.basis = ro.fit_pod(snapshots, rank=2)

    def test_constant_only_model_projects_the_constant(self) -> None:
        """With no linear or quadratic term the model is x' = V' c.

        The basis mean is zero (no centring), so the reduced right-hand side is
        the dot product of each mode with c, computed here from the modes.
        """
        c = (1.0, 0.0, 0.0)
        model = ro.galerkin_reduced_model(self.basis, constant=c)
        expected = [
            sum(mode[i] * c[i] for i in range(3)) for mode in self.basis.modes[:2]
        ]
        got = model.rhs((0.0, 0.0))
        for g, e in zip(got, expected, strict=True):
            self.assertAlmostEqual(g, e, places=14)

    def test_argument_shapes_are_checked(self) -> None:
        """Constant, linear, quadratic and input matrix shapes are refused."""
        with self.assertRaisesRegex(ValueError, "constant must have length n"):
            ro.galerkin_reduced_model(self.basis, constant=(1.0, 0.0))
        with self.assertRaisesRegex(ValueError, "linear must be n x n"):
            ro.galerkin_reduced_model(self.basis, linear=[[1.0] * 3] * 2)
        with self.assertRaisesRegex(ValueError, "vector of length n"):
            ro.galerkin_reduced_model(
                self.basis, quadratic=lambda x, y: (x[0] * y[0], 0.0)
            )
        with self.assertRaisesRegex(ValueError, "input_matrix must have n rows"):
            ro.galerkin_reduced_model(self.basis, input_matrix=[[1.0], [0.0]])

    def test_model_state_length_is_checked(self) -> None:
        """The reduced right-hand side and the simulation check their state."""
        model = ro.galerkin_reduced_model(self.basis, constant=(1.0, 0.0, 0.0))
        with self.assertRaisesRegex(ValueError, "reduced dimension"):
            model.rhs((0.0,))
        with self.assertRaisesRegex(ValueError, "reduced dimension"):
            model.simulate((0.0,), step=0.1, steps=2)

    def test_operator_inference_needs_more_samples_than_parameters(self) -> None:
        """Constant + linear + quadratic of rank 2 is 6 columns; 2 samples fail."""
        snapshots = [(math.cos(0.3 * k), math.sin(0.3 * k), 0.0) for k in range(2)]
        derivatives = [(0.0, 0.3, 0.0), (0.1, 0.3, 0.0)]
        with self.assertRaisesRegex(ValueError, "more parameters than samples"):
            ro.fit_operator_inference(
                self.basis, snapshots, derivatives, constant=True, quadratic=True
            )


class SindyGuardTests(unittest.TestCase):
    """Round limit, type check and empty library of the sparse regression."""

    @classmethod
    def setUpClass(cls) -> None:
        """Draw random states and the exact rotation field (-y, x)."""
        generator = random.Random(4)
        cls.states = [
            (generator.uniform(-1.0, 1.0), generator.uniform(-1.0, 1.0))
            for _ in range(30)
        ]
        cls.derivatives = [(-s[1], s[0]) for s in cls.states]
        cls.library = ro.polynomial_dictionary(2, 2)

    def test_exact_field_is_recovered_and_confirmed(self) -> None:
        """Library 1, x, y, x^2, xy, y^2: x' = -y and y' = x, converged."""
        fit = ro.fit_sindy(self.states, self.derivatives, self.library, threshold=0.05)
        self.assertEqual(fit.support(), ((2,), (1,)))
        self.assertAlmostEqual(fit.coefficients[0][2], -1.0, places=10)
        self.assertAlmostEqual(fit.coefficients[1][1], 1.0, places=10)
        self.assertEqual(fit.converged, (True, True))

    def test_one_pass_prunes_but_cannot_confirm_the_support(self) -> None:
        """After the pruning pass the support changed, so no convergence is claimed."""
        fit = ro.fit_sindy(
            self.states,
            self.derivatives,
            self.library,
            threshold=0.05,
            max_iterations=1,
        )
        self.assertEqual(fit.converged, (False, False))
        self.assertEqual(fit.iterations, (1, 1))
        self.assertEqual(fit.support(), ((2,), (1,)))

    def test_dictionary_must_be_a_feature_dictionary(self) -> None:
        """A string is not a library."""
        with self.assertRaisesRegex(TypeError, "must be a FeatureDictionary"):
            ro.fit_sindy(
                self.states,
                self.derivatives,
                "library",  # type: ignore[arg-type]
                threshold=0.05,
            )

    def test_library_of_zero_columns_explains_nothing(self) -> None:
        """No column may enter: coefficients are zero and the residual is one."""
        zero = ro.custom_dictionary(2, [lambda state: 0.0], ["zero"])
        fit = ro.fit_sindy(self.states, self.derivatives, zero, threshold=0.05)
        self.assertEqual(fit.coefficients, ((0.0,), (0.0,)))
        self.assertEqual(fit.support(), ((), ()))
        for residual in fit.relative_residuals:
            self.assertAlmostEqual(residual, 1.0, places=14)


if __name__ == "__main__":
    unittest.main()
