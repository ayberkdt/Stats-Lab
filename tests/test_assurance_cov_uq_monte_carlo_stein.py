"""Guard branches of the Stein control-variate estimators.

The target is the standard normal ``pi = N(0, 1)`` with score ``-x`` and a
fixed list of sample points, so no random generator enters. Expected values
come from identities that hold for every point set: a constant integrand has a
zero fitted correction and is returned unchanged, quadrature weights sum to
one, and for the degree-2 controls ``f(x) = x^2`` equals ``1 - h_2(x) / 2`` with
``h_2 = 2 + 2 x u`` the second control. Refusals are checked by type and reason.

References:
    [EQ-MC-STEIN-001] to [EQ-MC-STEIN-007] define the controls, the Stein kernel
    and the discrepancy; [REF-OATES-GIROLAMI-CHOPIN-2017, Section 2].

"""

from __future__ import annotations

import dataclasses
import unittest

from uncertis.uq.monte_carlo import (
    estimate_control_functional,
    estimate_control_functional_weights,
    estimate_zero_variance,
    median_heuristic_length_scale,
    stein_polynomial_controls,
)

POINTS = [-1.5, -0.9, -0.4, 0.1, 0.5, 0.9, 1.3, 1.8, -0.2, 0.7, -1.1, 0.3]


def score(x: float) -> float:
    """Return the score ``-x`` of the standard normal target."""
    return -x


def square(x: float) -> float:
    """Return ``x**2``, with mean 1 under the target."""
    return x * x


def five(x: float) -> float:
    """Return the constant 5."""
    return 5.0


class ZeroVarianceTests(unittest.TestCase):
    """Zero-variance control variates."""

    def test_constant_integrand_is_returned_unchanged(self) -> None:
        """A constant has zero variance, so the correction and the error vanish."""
        result = estimate_zero_variance(POINTS, five, score, degree=1)
        self.assertEqual(result.estimate, 5.0)
        self.assertEqual(result.standard_error, 0.0)
        self.assertEqual(result.raw_variance, 0.0)

    def test_quadratic_is_integrated_exactly_by_degree_two_controls(self) -> None:
        """``x^2 = 1 - h_2 / 2`` for every point, so the estimate is 1.

        The least-squares fit recovers ``theta = (0, -1/2)`` up to rounding of
        order 1e-16 on values of order one; 1e-12 is far above that and far
        below the raw spread of ``x^2`` over these points.

        """
        result = estimate_zero_variance(POINTS, square, score, degree=2)
        self.assertAlmostEqual(result.estimate, 1.0, delta=1e-12)
        self.assertLess(result.adjusted_variance, 1e-24)
        self.assertGreater(result.raw_variance, 0.1)
        self.assertGreater(result.variance_reduction_factor, 1e12)

    def test_option_refusals(self) -> None:
        """An unknown error method, an MCMC error on three points, a bad type."""
        with self.assertRaisesRegex(ValueError, "'iid' or 'mcmc'"):
            estimate_zero_variance(POINTS, square, score, standard_error="bootstrap")
        with self.assertRaisesRegex(ValueError, "at least four points"):
            estimate_zero_variance(
                POINTS[:3], square, score, degree=1, standard_error="mcmc"
            )
        with self.assertRaisesRegex(TypeError, "integrand must be callable"):
            estimate_zero_variance(POINTS, 3.0, score)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "iterable of points"):
            estimate_zero_variance(5.0, square, score)  # type: ignore[arg-type]

    def test_result_invariants_are_enforced_on_rebuild(self) -> None:
        """A result with an invalid field cannot be constructed.

        ``dataclasses.replace`` runs the validation again, so each altered
        field of a genuine result must be refused with its reason.

        """
        result = estimate_zero_variance(POINTS, square, score, degree=1)
        cases = (
            ({"degree": 3}, ValueError, "degree must be 1 or 2"),
            ({"confidence_interval": (0.0, 1.0)}, TypeError, "ConfidenceInterval"),
            (
                {"variance_reduction_factor": -1.0},
                ValueError,
                "variance_reduction_factor",
            ),
            ({"sample_size": 1}, ValueError, "at least two"),
            ({"integrand_evaluations": 3}, ValueError, "must not be below sample_size"),
        )
        for change, error, fragment in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(error, fragment):
                    dataclasses.replace(result, **change)


class PolynomialControlTests(unittest.TestCase):
    """The Langevin-Stein operator applied to monomials."""

    def test_control_values_and_refusals(self) -> None:
        """Point (1, 2) with score (3, 4).

        Degree 1 gives the score; degree 2 adds ``2 + 2 x_j u_j`` for the
        squares (8 and 18) and ``x_2 u_1 + x_1 u_2 = 6 + 4 = 10`` for the
        cross term, in the order (1,1), (1,2), (2,2).

        """
        self.assertEqual(
            stein_polynomial_controls((1.0, 2.0), (3.0, 4.0), degree=1), (3.0, 4.0)
        )
        self.assertEqual(
            stein_polynomial_controls((1.0, 2.0), (3.0, 4.0), degree=2),
            (3.0, 4.0, 8.0, 10.0, 18.0),
        )
        with self.assertRaisesRegex(ValueError, "degree must be 1 or 2"):
            stein_polynomial_controls((1.0,), (1.0,), degree=3)
        with self.assertRaisesRegex(ValueError, "non-empty and of equal length"):
            stein_polynomial_controls((1.0, 2.0), (1.0,))


class SampleValidationTests(unittest.TestCase):
    """Validation of points, scores and shapes."""

    def test_point_and_score_shapes(self) -> None:
        """An empty point, a scalar score for two dimensions and a text score."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            estimate_zero_variance([[], [1.0]], five, score)
        pairs = [(0.0, 0.0), (1.0, 1.0), (2.0, 0.5)]
        with self.assertRaisesRegex(ValueError, "must have length 2"):
            estimate_zero_variance(pairs, lambda p: 1.0, lambda p: 1.0, degree=1)
        with self.assertRaisesRegex(TypeError, "real number or a sequence"):
            estimate_zero_variance(pairs, lambda p: 1.0, lambda p: "ab", degree=1)

    def test_median_heuristic_needs_matching_points(self) -> None:
        """One point and points of different dimensions are refused."""
        with self.assertRaisesRegex(ValueError, "at least two sample points"):
            median_heuristic_length_scale([1.0])
        with self.assertRaisesRegex(ValueError, "same dimension"):
            median_heuristic_length_scale([[1.0], [1.0, 2.0]])


class ControlFunctionalTests(unittest.TestCase):
    """Kernel control functionals: constants and refusals."""

    def test_constant_integrand_with_a_fixed_scale(self) -> None:
        """The fit of a constant has no Stein part, so the estimate is the constant.

        The solves carry the ridge ``1e-8`` times the mean diagonal, so the
        recovered constant differs from 5 by about 1e-13 here; 1e-9 allows
        for it. The rule and the scale are reported as given.

        """
        result = estimate_control_functional(POINTS, five, score, length_scale=1.0)
        self.assertAlmostEqual(result.estimate, 5.0, delta=1e-9)
        self.assertEqual(result.length_scale_rule, "fixed")
        self.assertEqual(result.length_scales, (1.0, 1.0))

    def test_cross_validation_picks_a_candidate_scale(self) -> None:
        """With an explicit grid the chosen scale of every fold comes from the grid."""
        grid = [0.5, 1.0, 2.0]
        result = estimate_control_functional(
            POINTS, square, score, length_scale="cv", length_scale_candidates=grid
        )
        self.assertEqual(result.length_scale_rule, "cv")
        self.assertTrue(all(scale in grid for scale in result.length_scales))

    def test_weights_sum_to_one_and_reproduce_a_constant(self) -> None:
        """Quadrature weights sum to one, so a constant integrand returns itself."""
        result = estimate_control_functional_weights(
            POINTS, five, score, length_scale=1.0
        )
        self.assertAlmostEqual(sum(result.weights), 1.0, delta=1e-9)
        self.assertAlmostEqual(result.estimate, 5.0, delta=1e-9)

    def test_identical_points_force_a_diagonal_shift(self) -> None:
        """Two copies of one point give a singular kernel matrix.

        With regularization 0 the factorization first fails and a positive
        shift is added; by symmetry the weights are equal and the estimate of
        ``f(x) = x + 3`` at the single location 0 is 3.

        """
        result = estimate_control_functional_weights(
            [0.0, 0.0], lambda x: x + 3.0, score, length_scale=1.0, regularization=0.0
        )
        self.assertGreater(result.regularization, 0.0)
        self.assertLessEqual(result.regularization, 1e-2)
        self.assertAlmostEqual(result.weights[0], 0.5, delta=1e-9)
        self.assertAlmostEqual(result.estimate, 3.0, delta=1e-9)

    def test_scale_rule_and_fold_refusals(self) -> None:
        """Each invalid scale, grid, fold and error-method request names its cause."""
        with self.assertRaisesRegex(ValueError, "positive, 'median', or 'cv'"):
            estimate_control_functional(POINTS, square, score, length_scale="wide")
        with self.assertRaisesRegex(ValueError, "length_scale must be positive"):
            estimate_control_functional(POINTS, square, score, length_scale=-1.0)
        for grid in ([], [1.0, -2.0]):
            with self.subTest(grid=grid):
                with self.assertRaisesRegex(ValueError, "positive and non-empty"):
                    estimate_control_functional(
                        POINTS,
                        square,
                        score,
                        length_scale="cv",
                        length_scale_candidates=grid,
                    )
        with self.assertRaisesRegex(ValueError, "too few points"):
            estimate_control_functional(
                POINTS[:6], square, score, length_scale="cv", cv_folds=2
            )
        with self.assertRaisesRegex(ValueError, "'iid' or 'mcmc'"):
            estimate_control_functional(
                POINTS, square, score, length_scale=1.0, standard_error="x"
            )
        with self.assertRaisesRegex(ValueError, "at least two points"):
            estimate_control_functional(
                POINTS[:2], square, score, length_scale=1.0, folds=2
            )

    def test_result_invariants_are_enforced_on_rebuild(self) -> None:
        """Fold bookkeeping and quadrature weights are re-checked on rebuild."""
        result = estimate_control_functional(POINTS, square, score, length_scale=1.0)
        with self.assertRaisesRegex(ValueError, "one length scale and regularization"):
            dataclasses.replace(result, length_scales=(1.0,))
        weights = estimate_control_functional_weights(
            POINTS, square, score, length_scale=1.0
        )
        with self.assertRaisesRegex(ValueError, "one entry per sample point"):
            dataclasses.replace(weights, weights=weights.weights[:-1])
        shifted = tuple(w + 0.1 for w in weights.weights)
        with self.assertRaisesRegex(ValueError, "must sum to one"):
            dataclasses.replace(weights, weights=shifted)


if __name__ == "__main__":
    unittest.main()
