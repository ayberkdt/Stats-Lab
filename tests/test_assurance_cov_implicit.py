"""Guard branches of the implicit-differentiation scaling and tangent routines.

Each case drives one refusal or fallback branch that the main suites leave
unexecuted. Expected values come from exact arithmetic written in the test:
a diagonal scaling multiplies entry ``(i, j)`` by ``s_i s_j``, a constraint
scaling multiplies row ``i`` by ``t_i``, and for ``F(u, theta) = u**2 - theta``
the tangent at the root ``u = 2``, ``theta = 4`` is ``du = d / (2 u)``.

References:
    [EQ-NUM-SCALE-001], [EQ-NUM-SCALE-002], [EQ-IMPL-LIN-001],
    [EQ-IMPL-RES-001]. Every case names the closed form it checks.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.implicit.scaling import ConstraintScaling, VariableScaling
from uncertis.numerics.implicit.tangent_adjoint import (
    ImplicitDerivativeError,
    linear_implicit_tangent,
    residual_implicit_tangent,
)


def _square_residual(u: tuple[float, ...], theta: tuple[float, ...]) -> tuple:
    """Return ``F(u, theta) = u**2 - theta`` for one unknown and one parameter.

    References:
        [EQ-IMPL-RES-001]. The root for ``theta = 4`` is ``u = 2``.

    """
    return (u[0] * u[0] - theta[0],)


class ScalingInputRefusals(unittest.TestCase):
    """Scalings refuse anything that is not a finite real sequence."""

    def test_scales_that_are_a_string_are_a_type_error(self) -> None:
        """A string of scales is not a sequence of numbers."""
        with self.assertRaisesRegex(TypeError, "scales must be a sequence"):
            VariableScaling("12")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "row_scales must be a sequence"):
            ConstraintScaling("12")  # type: ignore[arg-type]

    def test_vector_that_is_not_a_sequence_is_a_type_error(self) -> None:
        """A bare number is refused where a vector of the variables is needed."""
        scaling = VariableScaling((1.0, 2.0))
        with self.assertRaisesRegex(TypeError, "z must be a sequence"):
            scaling.to_physical(3.0)  # type: ignore[arg-type]

    def test_matrix_that_is_not_a_sequence_is_a_type_error(self) -> None:
        """A bare number is refused where a Hessian is needed."""
        scaling = VariableScaling((1.0, 2.0))
        with self.assertRaisesRegex(TypeError, "hessian must be a sequence"):
            scaling.hessian_to_scaled(3.0)  # type: ignore[arg-type]

    def test_jacobian_that_is_a_string_is_a_type_error(self) -> None:
        """A string is not a sequence of Jacobian rows."""
        with self.assertRaisesRegex(TypeError, "jacobian must be a sequence"):
            VariableScaling((1.0, 2.0)).jacobian_to_scaled("ab")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "jacobian must be a sequence"):
            ConstraintScaling((1.0, 2.0)).jacobian_to_scaled("ab")  # type: ignore[arg-type]

    def test_jacobian_without_rows_is_refused(self) -> None:
        """An empty Jacobian has no shape to scale and is refused by name."""
        with self.assertRaisesRegex(ValueError, "at least one row"):
            VariableScaling((1.0, 2.0)).jacobian_to_scaled(())
        with self.assertRaisesRegex(ValueError, "at least one row"):
            ConstraintScaling((1.0, 2.0)).jacobian_to_scaled(())


class ScalingOverflow(unittest.TestCase):
    """A scaled entry that overflows is refused, never returned as infinity."""

    def test_hessian_entry_that_overflows_is_refused(self) -> None:
        """``(1e10 * 1e10) * 1e300 = 1e320`` exceeds the largest double.

        The product ``s_i s_j = 1e20`` is finite, the entry is not, and no
        ordering of the three factors rescues it, so the entry is refused.
        """
        scaling = VariableScaling((1e10, 1e10))
        with self.assertRaisesRegex(ValueError, "hessian is not finite"):
            scaling.hessian_to_scaled(((1e300, 0.0), (0.0, 0.0)))


class ConstraintJacobianScaling(unittest.TestCase):
    """``J_hat = T J`` for a constraint scaling without variable scaling."""

    def test_rows_are_multiplied_by_the_row_scales(self) -> None:
        """Rows ``(1, 2)`` and ``(3, 4)`` scaled by ``(1, 2)`` are exact.

        Row 1 stays ``(1, 2)`` and row 2 becomes ``(6, 8)``; the width is read
        from the first row because no variable scaling is given.
        """
        scaling = ConstraintScaling((1.0, 2.0))
        result = scaling.jacobian_to_scaled(((1.0, 2.0), (3.0, 4.0)))
        self.assertEqual(result, ((1.0, 2.0), (6.0, 8.0)))

    def test_row_count_must_match_the_scales(self) -> None:
        """One row against two row scales is refused with both counts."""
        scaling = ConstraintScaling((1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "jacobian must have 2 rows, got 1"):
            scaling.jacobian_to_scaled(((1.0, 2.0),))

    def test_rows_that_are_numbers_are_refused(self) -> None:
        """Rows that are bare numbers have width zero and are refused."""
        scaling = ConstraintScaling((1.0, 2.0))
        with self.assertRaises(TypeError):
            scaling.jacobian_to_scaled((1.0, 2.0))  # type: ignore[arg-type]


class TangentInputRefusals(unittest.TestCase):
    """The tangent routines name the reason for a malformed argument."""

    def test_theta_that_is_a_string_is_refused(self) -> None:
        """A string is not a parameter vector."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "theta must be a seq"):
            linear_implicit_tangent(((2.0,),), (1.0,), "a", (1.0,))  # type: ignore[arg-type]

    def test_non_sequence_matrix_is_refused(self) -> None:
        """A bare number is not a matrix."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "matrix must be a seq"):
            linear_implicit_tangent(5.0, (1.0,), (1.0,), (1.0,))

    def test_empty_matrix_is_refused(self) -> None:
        """A matrix without rows is refused as empty."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "non-empty"):
            linear_implicit_tangent((), (1.0,), (1.0,), (1.0,))

    def test_non_sequence_derivative_list_is_refused(self) -> None:
        """The derivatives of the matrix must be a sequence, one per parameter."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "sequence of deriv"):
            linear_implicit_tangent(
                ((2.0,),),
                (1.0,),
                (1.0,),
                (1.0,),
                matrix_derivatives=7.0,
            )

    def test_jacobian_callback_returning_a_number_is_refused(self) -> None:
        """A Jacobian callback that returns a number is not a matrix."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "jacobian_u must be"):
            residual_implicit_tangent(
                _square_residual,
                (4.0,),
                (1.0,),
                u=(2.0,),
                jacobian_u=lambda u, theta: 3.0,  # type: ignore[arg-type,return-value]
            )

    def test_floor_and_tolerance_must_be_positive_finite_reals(self) -> None:
        """A non-numeric floor or a nan tolerance is refused by name."""
        with self.assertRaisesRegex(ImplicitDerivativeError, "u_floor must be a real"):
            residual_implicit_tangent(
                _square_residual,
                (4.0,),
                (1.0,),
                u=(2.0,),
                u_floor="x",  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ImplicitDerivativeError, "tolerance must be fin"):
            residual_implicit_tangent(
                _square_residual,
                (4.0,),
                (1.0,),
                u=(2.0,),
                tolerance=float("nan"),
            )


class MixedJacobians(unittest.TestCase):
    """One analytic Jacobian and one automatic Jacobian give the same tangent."""

    def test_analytic_u_jacobian_with_automatic_theta_jacobian(self) -> None:
        """``F_u = 2 u = 4`` is given; ``F_theta = -1`` comes from forward mode.

        The tangent is ``du = -F_u^-1 F_theta d = d / 4``, which for
        ``d = 1`` is exactly ``0.25``.
        """
        result = residual_implicit_tangent(
            _square_residual,
            (4.0,),
            (1.0,),
            u=(2.0,),
            jacobian_u=lambda u, theta: ((2.0 * u[0],),),
        )
        self.assertEqual(result.tangent, (0.25,))
        self.assertTrue(result.certificate.certified)

    def test_automatic_u_jacobian_with_analytic_theta_jacobian(self) -> None:
        """``F_theta = -1`` is given; ``F_u = 2 u`` comes from forward mode."""
        result = residual_implicit_tangent(
            _square_residual,
            (4.0,),
            (1.0,),
            u=(2.0,),
            jacobian_theta=lambda u, theta: ((-1.0,),),
        )
        self.assertEqual(result.tangent, (0.25,))
        self.assertTrue(result.certificate.certified)


class TangentResidualGate(unittest.TestCase):
    """The tangent equation is checked independently of the linear solve."""

    def test_rounding_of_the_unsolved_pieces_is_caught_at_a_tiny_tolerance(
        self,
    ) -> None:
        """A tolerance of 1e-300 admits only an exact solve and an exact check.

        For ``A = [[1, 1], [0.1, 1]]``, ``dA = [[0.3, 1], [0.3, 1]]``,
        ``db = (0.1, 1)`` the two linear solves have a backward error of
        exactly zero in double precision, while the check recomputes
        ``dA u`` and ``db`` from the unsolved inputs and differs by rounding
        (about 8e-18), so the tangent gate must refuse the result.
        """
        with self.assertRaisesRegex(ImplicitDerivativeError, "tangent residual"):
            linear_implicit_tangent(
                ((1.0, 1.0), (0.1, 1.0)),
                (1.0, 0.3),
                (1.0,),
                (1.0,),
                matrix_derivatives=(((0.3, 1.0), (0.3, 1.0)),),
                rhs_derivatives=((0.1, 1.0),),
                tolerance=1e-300,
            )


if __name__ == "__main__":
    unittest.main()
