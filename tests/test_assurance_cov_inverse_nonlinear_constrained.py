"""Guard branches of the bounded, robust and variable-projection solvers.

Expected values are closed forms. The scalar map ``G(x) = 2 x`` fitted to the
datum ``10`` on ``[0, 1]`` has the clamp ``min(10 / 2, 1) = 1`` as its
minimiser. The separable model ``y = c_1 + c_2 exp(-alpha t)`` is fitted to
data generated with ``c = (2, 3)`` and ``alpha = 1/2`` without noise, so every
converged run must return those values. Refusals are asserted by exception
type and a fragment of the message that names the reason. A stopped run must
report its stop reason and ``converged == False`` and keep the last feasible
point instead of presenting it as a solution.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.nonlinear.constrained import (
    bounded_gauss_newton,
    robust_gauss_newton,
    robust_weight,
    variable_projection,
    variable_projection_reduced_system,
)
from uncertis.inverse.nonlinear.gauss_newton import CallbackForward
from uncertis.numerics.linalg import ScaledIdentityCovariance

_TIMES = tuple(0.25 * i for i in range(12))
_DECAY_TIMES = tuple(0.25 * i for i in range(21))
_DATA = tuple(2.0 + 3.0 * math.exp(-0.5 * t) for t in _TIMES)


class _Scalar:
    """The scalar map ``G(x) = a x`` with switchable derivative defects.

    ``jvp_sign`` and ``vjp_sign`` multiply the two derivative actions, so the
    adjoint identity ``w'(J v) = (J'w)'v`` holds only when they are equal.
    ``dimension`` is the reported input dimension, and the ``*_length``
    arguments the length of what ``value``, ``jvp`` and ``vjp`` return.
    """

    output_dimension = 1

    def __init__(
        self,
        a: float = 2.0,
        *,
        jvp_sign: float = 1.0,
        vjp_sign: float = 1.0,
        dimension: object = 1,
        value_length: int = 1,
        jvp_length: int = 1,
        vjp_length: int = 1,
    ) -> None:
        """Store the slope and the defects."""
        self.a = a
        self.jvp_sign = jvp_sign
        self.vjp_sign = vjp_sign
        self.input_dimension = dimension
        self.value_length = value_length
        self.jvp_length = jvp_length
        self.vjp_length = vjp_length

    def value(self, x):
        """Return ``a x`` repeated ``value_length`` times."""
        return (self.a * x[0],) * self.value_length

    def jvp(self, x, v):
        """Return ``sign * a v`` repeated ``jvp_length`` times."""
        return (self.jvp_sign * self.a * v[0],) * self.jvp_length

    def vjp(self, x, w):
        """Return ``sign * a w`` repeated ``vjp_length`` times."""
        return (self.vjp_sign * self.a * w[0],) * self.vjp_length


def _basis(alpha):
    """Return the rows ``(1, exp(-alpha t))``."""
    return [(1.0, math.exp(-alpha[0] * t)) for t in _TIMES]


def _basis_derivative(alpha):
    """Return ``d Phi / d alpha`` as one ``m x 2`` matrix."""
    return [tuple((0.0, -t * math.exp(-alpha[0] * t)) for t in _TIMES)]


def _decay() -> CallbackForward:
    """Return ``G_i(a, b) = a exp(-b t_i)`` on 21 times with analytic derivatives."""
    times = _DECAY_TIMES
    return CallbackForward(
        2,
        len(times),
        lambda x: tuple(x[0] * math.exp(-x[1] * t) for t in times),
        lambda x, v: tuple(
            math.exp(-x[1] * t) * (v[0] - x[0] * t * v[1]) for t in times
        ),
        lambda x, w: (
            sum(wi * math.exp(-x[1] * t) for wi, t in zip(w, times, strict=True)),
            -x[0]
            * sum(wi * t * math.exp(-x[1] * t) for wi, t in zip(w, times, strict=True)),
        ),
    )


def _decay_data() -> tuple[float, ...]:
    """Return the noise-free data of ``(a, b) = (5, 0.3)``."""
    return tuple(5.0 * math.exp(-0.3 * t) for t in _DECAY_TIMES)


class ForwardMapContractTests(unittest.TestCase):
    """The solver refuses forward maps that break their own contract."""

    def test_data_entries_must_be_real(self) -> None:
        """A non-numeric data entry is a TypeError."""
        with self.assertRaisesRegex(TypeError, "data must contain real numbers"):
            bounded_gauss_newton(_Scalar(), ("a",), (0.0,), (1.0,), (0.5,))

    def test_dimension_must_be_an_integer(self) -> None:
        """A float ``input_dimension`` is a TypeError."""
        with self.assertRaisesRegex(TypeError, "input_dimension must be an integer"):
            bounded_gauss_newton(
                _Scalar(dimension=1.5), (10.0,), (0.0,), (1.0,), (0.5,)
            )

    def test_noise_must_be_a_covariance_factor_of_the_right_size(self) -> None:
        """A non-factor and a factor of the wrong dimension are refused."""
        with self.assertRaisesRegex(TypeError, "covariance factor"):
            bounded_gauss_newton(
                _Scalar(), (10.0,), (0.0,), (1.0,), (0.5,), noise="sigma"
            )
        with self.assertRaisesRegex(ValueError, "noise has dimension 2, expected 1"):
            bounded_gauss_newton(
                _Scalar(),
                (10.0,),
                (0.0,),
                (1.0,),
                (0.5,),
                noise=ScaledIdentityCovariance(2, 1.0),
            )

    def test_outputs_must_have_the_declared_length(self) -> None:
        """``value``, ``jvp`` and ``vjp`` must return ``m`` or ``n`` entries."""
        cases = (
            ({"value_length": 2}, "value\\(x\\) must have length 1, got 2"),
            ({"jvp_length": 2}, "jvp must have length 1, got 2"),
            ({"vjp_length": 2}, "vjp must have length 1, got 2"),
        )
        for options, message in cases:
            with self.subTest(**options):
                with self.assertRaisesRegex(ValueError, message):
                    bounded_gauss_newton(
                        _Scalar(**options), (10.0,), (0.0,), (5.0,), (0.5,)
                    )


class BoundedSolverStopTests(unittest.TestCase):
    """Stop reasons of bounded_gauss_newton."""

    def test_start_inside_the_margin_of_a_bound_moves_only_active_variables(
        self,
    ) -> None:
        """From ``x = 0.9999`` the single variable is active at the upper bound.

        ``G(x) = 2 x`` against the datum ``10`` has the unconstrained optimum
        ``5`` outside ``[0, 1]``, so the minimiser is the bound ``1`` with the
        variable reported active at the upper bound.
        """
        result = bounded_gauss_newton(_Scalar(), (10.0,), (0.0,), (1.0,), (0.9999,))
        self.assertTrue(result.converged)
        self.assertEqual(result.stop_reason, "projected_gradient")
        self.assertEqual(result.estimate, (1.0,))
        self.assertEqual(result.active_upper, (0,))

    def test_non_adjoint_derivatives_stop_at_the_start(self) -> None:
        """With ``vjp`` of the wrong sign no direction decreases the objective.

        The gradient comes from ``vjp`` and the step from ``jvp``; their
        product is not a descent direction, so the run must stop with
        ``line_search_failure`` at the start, ``converged == False``, without
        having moved.
        """
        result = bounded_gauss_newton(
            _Scalar(vjp_sign=-1.0), (10.0,), (0.0,), (50.0,), (0.5,)
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "line_search_failure")
        self.assertEqual(result.estimate, (0.5,))
        self.assertEqual(result.iterations, 0)

    def test_loose_step_tolerance_reports_stagnation(self) -> None:
        """A step tolerance of 10 declares the first accepted step stagnant.

        The exponential decay ``a exp(-b t)`` is fitted from ``(3, 1)`` to
        noise-free data of ``(5, 0.3)``; one step cannot reach the optimum, so
        the run stops with ``stop_reason == "step"`` and is not converged.
        """
        model = _decay()
        data = _decay_data()
        result = bounded_gauss_newton(
            model, data, (0.0, 0.0), (10.0, 2.0), (3.0, 1.0), step_tolerance=10.0
        )
        self.assertEqual(result.stop_reason, "step")
        self.assertFalse(result.converged)


class RobustSolverTests(unittest.TestCase):
    """robust_weight and robust_gauss_newton stop reasons."""

    def test_unknown_loss(self) -> None:
        """Only 'huber' and 'cauchy' have weights."""
        with self.assertRaisesRegex(ValueError, "loss must be 'huber' or 'cauchy'"):
            robust_weight("tukey", 1.0, 0.5)  # type: ignore[arg-type]

    def test_cauchy_weight_is_a_lorentzian(self) -> None:
        """``w = 1 / (1 + (e / c)^2)``: at ``e = c`` the weight is one half."""
        self.assertEqual(robust_weight("cauchy", 2.0, 2.0), 0.5)

    def test_non_adjoint_derivatives_stop_at_the_start(self) -> None:
        """A non-descent direction ends the run without moving the point."""
        result = robust_gauss_newton(_Scalar(vjp_sign=-1.0), (10.0,), initial=(0.5,))
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "line_search_failure")
        self.assertEqual(result.estimate, (0.5,))

    def test_loose_step_tolerance_reports_stagnation(self) -> None:
        """A step tolerance of 10 stops after one accepted step of the decay fit."""
        result = robust_gauss_newton(
            _decay(), _decay_data(), initial=(3.0, 1.0), step_tolerance=10.0
        )
        self.assertEqual(result.stop_reason, "step")
        self.assertFalse(result.converged)


class VariableProjectionGuardTests(unittest.TestCase):
    """Option and callback validation of variable_projection."""

    def test_option_combinations(self) -> None:
        """Wrong callback type, derivative mode and option mixes are refused."""
        with self.assertRaisesRegex(TypeError, "basis must be callable"):
            variable_projection("phi", _DATA, (1.0,))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "derivative must be"):
            variable_projection(_basis, _DATA, (1.0,), derivative="forward")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "step applies only to"):
            variable_projection(
                _basis,
                _DATA,
                (1.0,),
                basis_derivative=_basis_derivative,
                step=1e-6,
            )
        with self.assertRaisesRegex(ValueError, "rank_tolerance must be < 1"):
            variable_projection(
                _basis,
                _DATA,
                (1.0,),
                basis_derivative=_basis_derivative,
                rank_tolerance=1.0,
            )
        with self.assertRaisesRegex(ValueError, "jacobian_rank_tolerance must be < 1"):
            variable_projection(
                _basis,
                _DATA,
                (1.0,),
                basis_derivative=_basis_derivative,
                jacobian_rank_tolerance=1.0,
            )

    def test_basis_shape_is_checked(self) -> None:
        """A basis with no columns, ragged rows, or more columns than rows."""
        cases = (
            lambda alpha: [() for _ in _TIMES],
            lambda alpha: [(1.0, 2.0)] * (len(_TIMES) - 1) + [(1.0,)],
            lambda alpha: [(1.0,) * (len(_TIMES) + 1)] * len(_TIMES),
        )
        for basis in cases:
            with self.subTest():
                with self.assertRaisesRegex(ValueError, "rectangular m x k matrix"):
                    variable_projection_reduced_system(
                        basis, _DATA, (1.0,), derivative="central_difference"
                    )

    def test_basis_columns_must_not_change(self) -> None:
        """A basis that gains a column between calls is refused."""

        def growing(alpha):
            """Return two columns up to ``alpha = 1`` and three beyond."""
            extra = (1.0,) if alpha[0] > 1.0 else ()
            return [(1.0, math.exp(-alpha[0] * t)) + extra for t in _TIMES]

        with self.assertRaisesRegex(ValueError, "number of basis columns changed"):
            variable_projection_reduced_system(
                growing, _DATA, (1.0,), derivative="central_difference"
            )

    def test_analytic_derivative_shape_is_checked(self) -> None:
        """The derivative callback must return one ``m x k`` matrix per parameter."""
        with self.assertRaisesRegex(ValueError, "must return 1 matrices"):
            variable_projection_reduced_system(
                _basis, _DATA, (1.0,), basis_derivative=lambda alpha: []
            )
        with self.assertRaisesRegex(ValueError, "matrices must be m x k"):
            variable_projection_reduced_system(
                _basis, _DATA, (1.0,), basis_derivative=lambda alpha: [((1.0, 1.0),)]
            )

    def test_central_difference_needs_a_finite_basis(self) -> None:
        """An infinite basis at ``alpha + h`` has no difference quotient."""

        def blows_up(alpha):
            """Return a finite basis up to ``alpha = 1`` and infinite beyond."""
            return [
                (1.0, math.exp(-alpha[0] * t) if alpha[0] <= 1.0 else math.inf)
                for t in _TIMES
            ]

        with self.assertRaisesRegex(ValueError, "not finite at a finite-difference"):
            variable_projection_reduced_system(
                blows_up, _DATA, (1.0,), derivative="central_difference"
            )

    def test_rank_deficient_basis_has_no_reduced_system(self) -> None:
        """Two identical columns cannot be separated from the data."""
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            variable_projection_reduced_system(
                lambda alpha: [(1.0, 1.0) for _ in _TIMES],
                _DATA,
                (1.0,),
                basis_derivative=_basis_derivative,
            )

    def test_exhausted_line_search_is_reported(self) -> None:
        """With one backtracking trial the step from ``alpha = 8`` is rejected.

        At ``alpha = 8`` the exponential column has decayed to nearly zero
        after the first samples, so the full Gauss-Newton step overshoots. The
        run must stop with ``line_search_failure`` at the start point and not
        claim convergence.
        """
        result = variable_projection(
            _basis,
            _DATA,
            (8.0,),
            basis_derivative=_basis_derivative,
            max_backtracks=1,
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.stop_reason, "line_search_failure")
        self.assertEqual(result.alpha, (8.0,))

    def test_exact_data_are_recovered(self) -> None:
        """Without noise the fit returns ``alpha = 1/2`` and ``c = (2, 3)``.

        The gradient tolerance 1e-8 on a unit-scale problem bounds the
        parameter error by about 1e-7 for this well-conditioned model.
        """
        result = variable_projection(
            _basis, _DATA, (0.8,), basis_derivative=_basis_derivative
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.alpha[0], 0.5, delta=1e-7)
        self.assertAlmostEqual(result.coefficients[0], 2.0, delta=1e-6)
        self.assertAlmostEqual(result.coefficients[1], 3.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
