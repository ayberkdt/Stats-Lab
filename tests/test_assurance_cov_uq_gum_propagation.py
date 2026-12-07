"""Guard branches of the GUM propagation module.

Refusals are checked by exception type and the reason named in the message.
Where a guard changes a value (a zero-uncertainty input under finite-difference
derivatives, second-order terms with a fixed input, a singular Newton start)
the expected value is derived by hand in the docstring of the test.

References:
    [REF-JCGM-100-2008, Sections 4-5] for the propagation law,
    [EQ-MEAS-GUM-003] for the covariance sandwich, [EQ-MEAS-GUM-004] for the
    second-order terms and [EQ-MEAS-GUM-005] for the implicit form.

"""

from __future__ import annotations

import math
import unittest

from uncertis.uq.gum.propagation import (
    chi_square_radius,
    flag_repeated_inputs,
    gaussian_quadratic_moments,
    implicit_propagation,
    joint_box_coverage,
    joint_box_halfwidth,
    linearization_table,
    propagate_gum,
    type_a_evaluation,
    type_a_vector_evaluation,
    type_b_standard_uncertainty,
    welch_satterthwaite,
    welch_satterthwaite_correlated,
)


def product(x: list[float]) -> float:
    """Return ``x0 * x1``, the model with sensitivities ``(x1, x0)``."""
    return x[0] * x[1]


class TypeEvaluationGuardTests(unittest.TestCase):
    """Refusals of the Type A and Type B evaluations."""

    def test_type_a_needs_two_readings(self) -> None:
        """One reading has no spread."""
        with self.assertRaisesRegex(ValueError, "at least two readings"):
            type_a_evaluation([1.0])

    def test_type_b_refusals(self) -> None:
        """A negative half-width, a bad factor and a misplaced factor name the cause."""
        with self.assertRaisesRegex(ValueError, "half_width must be non-negative"):
            type_b_standard_uncertainty(-1.0, "rectangular")
        with self.assertRaisesRegex(ValueError, "coverage_factor must be positive"):
            type_b_standard_uncertainty(1.0, "normal", coverage_factor=0.0)
        with self.assertRaisesRegex(ValueError, "applies to the normal law only"):
            type_b_standard_uncertainty(1.0, "rectangular", coverage_factor=2.0)
        with self.assertRaisesRegex(ValueError, "unknown law 'gamma'"):
            type_b_standard_uncertainty(1.0, "gamma")

    def test_type_b_values(self) -> None:
        """``a / sqrt(3)`` and ``a / k`` for the same half-width 2."""
        self.assertAlmostEqual(
            type_b_standard_uncertainty(2.0, "rectangular"), 2.0 / math.sqrt(3.0), 15
        )
        self.assertEqual(
            type_b_standard_uncertainty(2.0, "normal", coverage_factor=4.0), 0.5
        )


class CoverageHelperGuardTests(unittest.TestCase):
    """The dimension must be a positive integer in the joint-coverage helpers."""

    def test_dimension_is_validated(self) -> None:
        """Zero, a boolean and a float are refused by all three helpers."""
        for dimension in (0, True, 2.5):
            for helper in (joint_box_coverage, joint_box_halfwidth, chi_square_radius):
                with self.subTest(dimension=dimension, helper=helper.__name__):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        helper(0.95, dimension)

    def test_joint_box_coverage_is_the_power(self) -> None:
        """Five 95 % intervals cover ``0.95**5`` jointly."""
        self.assertAlmostEqual(joint_box_coverage(0.95, 5), 0.95**5, delta=1e-15)


class WelchSatterthwaiteGuardTests(unittest.TestCase):
    """Shape and domain refusals of the degrees-of-freedom combination."""

    def test_independent_form(self) -> None:
        """Mismatched lengths, no contributions and a zero dof are refused."""
        with self.assertRaisesRegex(ValueError, "one degree of freedom"):
            welch_satterthwaite([1.0], [5.0, 6.0])
        with self.assertRaisesRegex(ValueError, "one degree of freedom"):
            welch_satterthwaite([], [])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            welch_satterthwaite([1.0], [0.0])

    def test_correlated_form(self) -> None:
        """Each shape and domain check names its reason.

        Perfectly anti-correlated equal contributions cancel, so the combined
        variance ``s1^2 + s2^2 + 2 r s1 s2 = 1 + 1 - 2`` is zero.

        """
        unit = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "one degree of freedom"):
            welch_satterthwaite_correlated([], [], [])
        with self.assertRaisesRegex(ValueError, "one degree of freedom"):
            welch_satterthwaite_correlated([1.0, 1.0], unit, [5.0])
        with self.assertRaisesRegex(ValueError, "unit diagonal"):
            welch_satterthwaite_correlated(
                [1.0, 1.0], [[1.0, 0.0], [0.0, 2.0]], [5.0, 5.0]
            )
        with self.assertRaisesRegex(ValueError, "must be symmetric"):
            welch_satterthwaite_correlated(
                [1.0, 1.0], [[1.0, 0.5], [0.0, 1.0]], [5.0, 5.0]
            )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            welch_satterthwaite_correlated([1.0, 1.0], unit, [5.0, -1.0])
        with self.assertRaisesRegex(ValueError, "combined variance must be positive"):
            welch_satterthwaite_correlated(
                [1.0, 1.0], [[1.0, -1.0], [-1.0, 1.0]], [5.0, 5.0]
            )


class PropagationGuardTests(unittest.TestCase):
    """Refusals of ``propagate_gum`` and its helpers."""

    def test_quadratic_moments_shapes(self) -> None:
        """A 2 x 3 matrix and a short linear vector are refused for two inputs."""
        cov = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "a_matrix must be 2 x 2"):
            gaussian_quadratic_moments(
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0.0, 0.0], 0.0, [0.0, 0.0], cov
            )
        with self.assertRaisesRegex(ValueError, "b_vector must match the mean"):
            gaussian_quadratic_moments(
                [[1.0, 0.0], [0.0, 1.0]], [0.0], 0.0, [0.0, 0.0], cov
            )

    def test_argument_refusals(self) -> None:
        """Negative variance, an unknown derivative method and a bad order."""
        with self.assertRaisesRegex(ValueError, "diagonal must be non-negative"):
            propagate_gum(lambda x: x[0], [1.0], [[-1.0]])
        with self.assertRaisesRegex(ValueError, "derivatives must be"):
            propagate_gum(lambda x: x[0], [1.0], [[1.0]], derivatives="spline")
        with self.assertRaisesRegex(ValueError, "order must be 1 or 2"):
            propagate_gum(lambda x: x[0], [1.0], [[1.0]], order=3)

    def test_u_needs_a_scalar_output(self) -> None:
        """The shortcut ``u`` is refused for a two-output model."""
        result = propagate_gum(lambda x: (x[0], 2.0 * x[0]), [1.0], [[1.0]])
        with self.assertRaisesRegex(ValueError, "scalar output"):
            _ = result.u

    def test_second_order_restrictions(self) -> None:
        """Second order needs a scalar output, autodiff and uncorrelated inputs."""
        with self.assertRaisesRegex(ValueError, "scalar output"):
            propagate_gum(lambda x: (x[0], x[0]), [1.0], [[1.0]], order=2)
        with self.assertRaisesRegex(ValueError, "derivatives='autodiff'"):
            propagate_gum(
                product,
                [1.0, 2.0],
                [[1.0, 0.0], [0.0, 1.0]],
                derivatives="symmetric",
                order=2,
            )
        with self.assertRaisesRegex(ValueError, "uncorrelated inputs"):
            propagate_gum(product, [1.0, 2.0], [[1.0, 0.5], [0.5, 1.0]], order=2)

    def test_fixed_input_with_finite_differences(self) -> None:
        """An input without uncertainty contributes nothing to the variance.

        For ``f = x0 x1`` at ``(2, 3)`` with ``u0 = 0`` and ``u1 = 2`` the
        variance is ``x0^2 u1^2 = 16`` and the contributions are ``(0, 4)``;
        both finite-difference variants agree with it.

        """
        covariance = [[0.0, 0.0], [0.0, 4.0]]
        for method in ("symmetric", "kragten"):
            with self.subTest(method=method):
                result = propagate_gum(
                    product, [2.0, 3.0], covariance, derivatives=method
                )
                self.assertAlmostEqual(result.covariance[0][0], 16.0, delta=1e-12)
                self.assertEqual(result.contributions, (0.0, 4.0))

    def test_second_order_with_a_fixed_input(self) -> None:
        """``f = x0 x1^2`` at ``(3, 2)`` with ``u0 = 0`` and ``u1 = 1/2``.

        First order: ``f_1 = 2 x0 x1 = 12``, variance ``(12 / 2)^2 = 36``.
        Second order (JCGM 100 5.1.2 note): ``f_11 = 2 x0 = 6`` and
        ``f_111 = 0`` add ``(1/2) f_11^2 u1^4 = 1.125``, giving 37.125; the
        mean shifts by ``(1/2) f_11 u1^2 = 0.75``, giving 12.75. The fixed
        input contributes no term.

        """

        def model(x: list[float]) -> float:
            """Return ``x0 * x1**2``."""
            return x[0] * x[1] * x[1]

        result = propagate_gum(model, [3.0, 2.0], [[0.0, 0.0], [0.0, 0.25]], order=2)
        self.assertAlmostEqual(result.covariance[0][0], 37.125, delta=1e-9)
        self.assertAlmostEqual(result.estimate[0], 12.75, delta=1e-12)
        self.assertEqual(set(result.second_order_terms), {(1, 1)})


class ImplicitPropagationGuardTests(unittest.TestCase):
    """Behaviour of the implicit form when Newton cannot proceed."""

    def test_residual_length_must_match_the_unknowns(self) -> None:
        """Two residual values for one unknown are refused."""
        with self.assertRaisesRegex(ValueError, "one value per unknown"):
            implicit_propagation(
                lambda y, x: [y[0] - x[0], y[0]], [1.0], [1.0], [[0.01]]
            )

    def test_singular_start_is_reported_as_unconverged(self) -> None:
        """``F = y^2 - x`` at ``y0 = 0`` has ``F_y = 0``: no Newton step exists.

        The residual there is ``-x = -1``; the result is not converged, keeps
        the start as the estimate, takes no iteration and carries no
        covariance.

        """
        result = implicit_propagation(
            lambda y, x: [y[0] * y[0] - x[0]], [0.0], [1.0], [[0.01]]
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.estimate, (0.0,))
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.residual_norm, 1.0)
        self.assertIsNone(result.covariance)
        self.assertIsNone(result.jacobian)


class TypeAVectorAndTableGuardTests(unittest.TestCase):
    """Shape refusals of the vector Type A evaluation and the tables."""

    def test_type_a_vector_shapes(self) -> None:
        """One indication, ragged rows and too few indications are refused."""
        with self.assertRaisesRegex(ValueError, "at least two joint"):
            type_a_vector_evaluation([[1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "same number of quantities"):
            type_a_vector_evaluation([[1.0, 2.0], [1.0], [3.0, 4.0]])
        with self.assertRaisesRegex(ValueError, "more joint indications"):
            type_a_vector_evaluation([[1.0, 2.0], [2.0, 1.0]])

    def test_linearization_table_shapes(self) -> None:
        """A wrong index, a wrong count and a vector model are refused."""
        with self.assertRaisesRegex(ValueError, "index is out of range"):
            linearization_table(lambda x: x[0], [1.0], [0.1], 3)
        with self.assertRaisesRegex(ValueError, "shapes disagree"):
            linearization_table(lambda x: x[0], [1.0], [0.1, 0.2], 0)
        with self.assertRaisesRegex(ValueError, "scalar model"):
            linearization_table(lambda x: (x[0], x[0]), [1.0], [0.1], 0)

    def test_repeated_inputs_need_matching_lengths(self) -> None:
        """One uncertainty per value is required; equal pairs are grouped."""
        with self.assertRaisesRegex(ValueError, "one standard uncertainty per value"):
            flag_repeated_inputs([1.0, 2.0], [0.1])
        self.assertEqual(
            flag_repeated_inputs([1.0, 2.0, 1.0], [0.1, 0.1, 0.1]), ((0, 2),)
        )


if __name__ == "__main__":
    unittest.main()
