"""Guard branches of the joint errors-in-variables and quadratic gain models.

Refusals are checked for exception type and the reason in the message.
Closed forms used: noiseless data ``y = 2 x + 1`` are fitted by gain 2 and
offset 1, so the prediction at ``x = 5`` is 11; the exact quadratic
``y = 1 + 2 x + x^2 / 2`` has Jacobian ``2 + x``, equals 3.5 at ``x = 1`` and
is inverted at the reading 3.5 by ``x^2 + 4 x - 5 = 0``, root 1.

References:
    [EQ-MEAS-CAL-080], [EQ-MEAS-CAL-081], [EQ-MEAS-CAL-082],
    [EQ-MEAS-CAL-083], [EQ-MEAS-CAL-084], [EQ-MEAS-CAL-085].

"""

from __future__ import annotations

import unittest

from uncertis.measurement.calibration.calibration_gain_quadratic import (
    full_quadratic_terms,
    joint_eiv_coverage_study,
    joint_eiv_gain_fit,
    joint_eiv_negative_log_likelihood,
    joint_reference_covariance,
    quadratic_gain_coverage_study,
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
    square_terms,
)

LINE_X = [0.0, 1.0, 2.0, 3.0, 4.0]
LINE_Y = [2.0 * v + 1.0 for v in LINE_X]
CURVE_X = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
CURVE_Y = [1.0 + 2.0 * v + 0.5 * v * v for v in CURVE_X]


class ReferenceCovarianceGuards(unittest.TestCase):
    """The reference covariance specification is validated."""

    def test_boolean_is_not_a_variance(self) -> None:
        """``True`` is an int in Python but not a covariance."""
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            joint_reference_covariance(True, 2, 1)

    def test_empty_sequence_is_refused(self) -> None:
        """An empty list specifies nothing."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            joint_reference_covariance([], 2, 1)

    def test_one_covariance_per_standard(self) -> None:
        """Two covariance blocks for three standards are refused."""
        with self.assertRaisesRegex(ValueError, "one reference covariance per"):
            joint_reference_covariance([[[1.0]], [[1.0]]], 3, 1)


class InputShapeGuards(unittest.TestCase):
    """Rows and matrices are checked for emptiness and shape."""

    def test_empty_and_ragged_reference_rows(self) -> None:
        """No standards, an empty row and ragged rows are refused."""
        with self.assertRaisesRegex(ValueError, "x must not be empty"):
            quadratic_gain_fit([], [], [])
        with self.assertRaisesRegex(ValueError, "x must not be empty"):
            quadratic_gain_fit([[]], [[1.0]], [])
        with self.assertRaisesRegex(ValueError, "x must be rectangular"):
            quadratic_gain_fit([[1.0, 2.0], [3.0]], [1.0, 2.0], [])

    def test_empty_and_ragged_gain_matrices(self) -> None:
        """A gain with no rows, or with rows of different width, is refused."""
        common = dict(
            offset=[1.0],
            design=LINE_X,
            reference_covariance=1e-4,
            error_covariance=[[1e-2]],
            true_x=[2.0],
            new_covariance=[[1e-2]],
        )
        with self.assertRaisesRegex(ValueError, "gain must not be empty"):
            joint_eiv_coverage_study([], **common)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "gain must be rectangular"):
            joint_eiv_coverage_study([[1.0, 2.0], [3.0]], **common)  # type: ignore[arg-type]

    def test_x_and_y_need_the_same_number_of_standards(self) -> None:
        """Two references with one reading are refused by both fits."""
        with self.assertRaisesRegex(ValueError, "same number of standards"):
            quadratic_gain_fit([0.0, 1.0], [1.0], [])
        with self.assertRaisesRegex(ValueError, "same number of standards"):
            joint_eiv_gain_fit([0.0, 1.0, 2.0], [1.0, 2.0], 1e-4, [[1e-2]])

    def test_stated_coefficients_must_fit_the_data(self) -> None:
        """A gain with two columns cannot describe one-dimensional references."""
        with self.assertRaisesRegex(ValueError, "disagree with the data"):
            joint_eiv_negative_log_likelihood(
                [[1.0, 2.0]], [0.0], LINE_X, LINE_Y, 1e-4, [[1e-2]]
            )


class JointFitGuards(unittest.TestCase):
    """The joint fit validates its tolerance and size and reports non-convergence."""

    def test_tolerance_must_be_positive(self) -> None:
        """A zero tolerance would never be met."""
        with self.assertRaisesRegex(ValueError, "tolerance must be positive"):
            joint_eiv_gain_fit(LINE_X, LINE_Y, 1e-4, [[1e-2]], tolerance=0.0)

    def test_too_few_standards(self) -> None:
        """One input needs at least ``q + 2 = 3`` standards."""
        with self.assertRaisesRegex(ValueError, "at least 3 standards"):
            joint_eiv_gain_fit([0.0, 1.0], [1.0, 3.0], 1e-4, [[1e-2]])

    def test_noiseless_line_is_recovered_and_predicted(self) -> None:
        """Exact data ``y = 2 x + 1`` give gain 2, offset 1 and ``f(5) = 11``.

        The tolerance 1e-6 is far above the scaled Newton step 1e-12 at
        which the iteration stops.
        """
        fit = joint_eiv_gain_fit(LINE_X, LINE_Y, 1e-4, [[1e-2]])
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.gain[0][0], 2.0, delta=1e-6)
        self.assertAlmostEqual(fit.offset[0], 1.0, delta=1e-6)
        self.assertAlmostEqual(fit.predict([5.0])[0], 11.0, delta=1e-5)
        with self.assertRaisesRegex(ValueError, "one value per input"):
            fit.predict([1.0, 2.0])

    def test_unreachable_tolerance_is_reported_as_not_converged(self) -> None:
        """A tolerance of 1e-300 cannot be met by a noisy fit.

        The fit must say so and its step size must stay above the
        tolerance; the estimates remain near the generating values (gain 2,
        offset 1, noise of 0.01).
        """
        noisy = [v + 0.01 * (-1.0) ** i for i, v in enumerate(LINE_Y)]
        fit = joint_eiv_gain_fit(LINE_X, noisy, 1e-2, [[1e-2]], tolerance=1e-300)
        self.assertFalse(fit.converged)
        self.assertGreater(fit.step_size, 1e-300)
        self.assertAlmostEqual(fit.gain[0][0], 2.0, delta=0.05)


class JointCoverageGuards(unittest.TestCase):
    """The joint coverage study validates its arguments."""

    COMMON = dict(  # noqa: RUF012 - read-only shared arguments
        gain=[[2.0]],
        offset=[1.0],
        design=LINE_X,
        reference_covariance=1e-4,
        error_covariance=[[1e-2]],
        true_x=[2.0],
        new_covariance=[[1e-2]],
    )

    def test_shapes_must_agree(self) -> None:
        """Two offsets for one channel are refused."""
        args = dict(self.COMMON, offset=[1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "disagree in shape"):
            joint_eiv_coverage_study(**args)  # type: ignore[arg-type]

    def test_level_and_replications(self) -> None:
        """A level of 1.5, a boolean count and 10 replications are refused."""
        with self.assertRaisesRegex(ValueError, "level must be in"):
            joint_eiv_coverage_study(**self.COMMON, level=1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "replications must be an integer"):
            joint_eiv_coverage_study(**self.COMMON, replications=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least 20"):
            joint_eiv_coverage_study(**self.COMMON, replications=10)  # type: ignore[arg-type]


class QuadraticTermGuards(unittest.TestCase):
    """Term lists are validated."""

    def test_term_generators_need_a_positive_integer(self) -> None:
        """Zero, negative and boolean ``q`` are refused by both generators."""
        for q in (0, -1, True):
            with self.subTest(q=q):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    full_quadratic_terms(q)  # type: ignore[arg-type]
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    square_terms(q)  # type: ignore[arg-type]

    def test_term_generators_list_the_pairs(self) -> None:
        """For ``q = 2`` the full list has 3 pairs and the square list 2."""
        self.assertEqual(full_quadratic_terms(2), ((0, 0), (0, 1), (1, 1)))
        self.assertEqual(square_terms(2), ((0, 0), (1, 1)))

    def test_boolean_term_index_is_refused(self) -> None:
        """``True`` is not an index."""
        with self.assertRaisesRegex(ValueError, "must be integers"):
            quadratic_gain_fit(CURVE_X, CURVE_Y, [(True, 0)])


class QuadraticFitGuards(unittest.TestCase):
    """The quadratic fit, its prediction and Jacobian, and the inversion."""

    def test_columns_that_do_not_span_the_design(self) -> None:
        """All-zero references and ``x^2 = x`` on ``{0, 1}`` are refused."""
        with self.assertRaisesRegex(ValueError, "do not span the design"):
            quadratic_gain_fit([0.0] * 4, [1.0, 2.0, 3.0, 4.0], [])
        with self.assertRaisesRegex(ValueError, "do not span the design"):
            quadratic_gain_fit(
                [0.0, 1.0, 1.0, 0.0, 1.0], [1.0, 2.0, 3.0, 4.0, 5.0], [(0, 0)]
            )

    def test_exact_quadratic_prediction_and_jacobian(self) -> None:
        """``y = 1 + 2 x + x^2 / 2`` is recovered.

        The fit solves a six-point exact system, so rounding stays below
        1e-9.
        """
        fit = quadratic_gain_fit(CURVE_X, CURVE_Y, [(0, 0)], error_covariance=[[1.0]])
        self.assertAlmostEqual(fit.predict([1.0])[0], 3.5, delta=1e-9)
        self.assertAlmostEqual(fit.jacobian([1.0])[0][0], 3.0, delta=1e-9)
        with self.assertRaisesRegex(ValueError, "one value per input"):
            fit.predict([1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "one value per input"):
            fit.jacobian([1.0, 2.0])

    def test_inversion_from_a_given_start(self) -> None:
        """Reading 3.5 solves ``x^2 + 4 x - 5 = 0``; the root near 1.5 is 1."""
        fit = quadratic_gain_fit(CURVE_X, CURVE_Y, [(0, 0)], error_covariance=[[1.0]])
        inverse = quadratic_gain_inverse_prediction(fit, [3.5], [[0.01]], start=[1.5])
        self.assertTrue(inverse.converged)
        self.assertAlmostEqual(inverse.x[0], 1.0, delta=1e-8)


class QuadraticCoverageGuards(unittest.TestCase):
    """The quadratic coverage study validates its arguments."""

    COMMON = dict(  # noqa: RUF012 - read-only shared arguments
        gain=[[2.0]],
        quadratic=[[0.5]],
        offset=[1.0],
        terms=[(0, 0)],
        design=CURVE_X,
        true_x=[1.0],
        error_covariance=[[1e-2]],
        new_covariance=[[1e-2]],
    )

    def test_one_coefficient_per_term(self) -> None:
        """Two quadratic coefficients for one term are refused."""
        args = dict(self.COMMON, quadratic=[[0.5, 0.1]])
        with self.assertRaisesRegex(ValueError, "one coefficient per term"):
            quadratic_gain_coverage_study(**args)  # type: ignore[arg-type]

    def test_level_and_replications(self) -> None:
        """A level of 0, a float count and 5 replications are refused."""
        with self.assertRaisesRegex(ValueError, "level must be in"):
            quadratic_gain_coverage_study(**self.COMMON, level=0.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "replications must be an integer"):
            quadratic_gain_coverage_study(**self.COMMON, replications=50.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least 20"):
            quadratic_gain_coverage_study(**self.COMMON, replications=5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
