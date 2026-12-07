"""Guard branches of the Jacobian-product Levenberg-Marquardt solver.

The problems are linear residuals ``r(x) = x - b`` (Jacobian the identity) or
``r(x) = a x - 1`` (one column), whose steps and gradients are known by hand.
A run that cannot be trusted must end with a status other than converged and
the reason named: a vector-Jacobian product that is not the adjoint of the
forward product, a step whose predicted reduction underflows, a residual that
changes its length.

References:
    [EQ-OPT-OLM-001], [EQ-OPT-OLM-002] for the damped step and the predicted
    reduction, [REF-NOCEDAL-WRIGHT-2006, Section 10.3].

"""

from __future__ import annotations

import unittest

from uncertis.numerics.optimize import (
    derivative_product_callbacks,
    jacobian_operator,
    operator_least_squares,
)


def _identity_problem(
    b: tuple[float, ...],
):
    """Return ``(residual, jvp, vjp)`` of ``r(x) = x - b`` (``J = I``)."""
    return (
        lambda x: [xi - bi for xi, bi in zip(x, b, strict=True)],
        lambda x, v: list(v),
        lambda x, w: list(w),
    )


class InputRefusalTests(unittest.TestCase):
    """Argument validation before the first iteration."""

    def test_start_must_be_a_sequence(self) -> None:
        """A string is not a vector of reals."""
        residual, jvp, vjp = _identity_problem((1.0,))
        with self.assertRaisesRegex(TypeError, "x0 must be a sequence of real"):
            operator_least_squares(residual, jvp, vjp, "ab")  # type: ignore[arg-type]

    def test_start_entries_must_be_real(self) -> None:
        """A boolean entry is not a real number."""
        residual, jvp, vjp = _identity_problem((1.0,))
        with self.assertRaisesRegex(TypeError, "x0 must contain real"):
            operator_least_squares(residual, jvp, vjp, [True])

    def test_scaling_of_wrong_length(self) -> None:
        """One scaling entry for two parameters is refused."""
        residual, jvp, vjp = _identity_problem((1.0, 2.0))
        with self.assertRaisesRegex(ValueError, "scaling must have length 2, got 1"):
            operator_least_squares(residual, jvp, vjp, [0.0, 0.0], scaling=[1.0])

    def test_max_damping_below_initial_damping(self) -> None:
        """The run could not take a single attempt: refused."""
        residual, jvp, vjp = _identity_problem((1.0,))
        with self.assertRaisesRegex(ValueError, "max_damping must be at least"):
            operator_least_squares(
                residual, jvp, vjp, [0.0], initial_damping=1.0, max_damping=0.5
            )

    def test_residual_must_return_a_sequence(self) -> None:
        """A bare number is not a residual vector."""
        _, jvp, vjp = _identity_problem((1.0,))
        with self.assertRaisesRegex(TypeError, "residual must return a sequence"):
            operator_least_squares(lambda x: 5.0, jvp, vjp, [0.0])  # type: ignore[arg-type, return-value]

    def test_residual_must_not_be_empty(self) -> None:
        """A problem without residuals is refused."""
        _, jvp, vjp = _identity_problem((1.0,))
        with self.assertRaisesRegex(ValueError, "residual must be non-empty"):
            operator_least_squares(lambda x: [], jvp, vjp, [0.0])

    def test_residual_length_must_not_change(self) -> None:
        """A trial residual of length 3 after a start residual of length 2."""
        calls = 0

        def residual(x: tuple[float, ...]) -> list[float]:
            """Return two residuals at the start and three afterwards."""
            nonlocal calls
            calls += 1
            return [x[0] - 1.0, x[0] - 2.0] + ([0.0] if calls > 1 else [])

        with self.assertRaisesRegex(ValueError, "residual must return length 2, got 3"):
            operator_least_squares(
                residual,
                lambda x, v: [v[0], v[0]],
                lambda x, w: [w[0] + w[1]],
                [0.0],
            )

    def test_jacobian_operator_needs_callables(self) -> None:
        """A missing ``vjp`` is refused."""
        with self.assertRaisesRegex(TypeError, "jvp and vjp must be callable"):
            jacobian_operator(lambda x, v: v, None, [0.0], (1, 1))  # type: ignore[arg-type]

    def test_derivative_callbacks_need_a_callable(self) -> None:
        """A non-callable function is refused."""
        with self.assertRaisesRegex(TypeError, "function must be callable"):
            derivative_product_callbacks(None)  # type: ignore[arg-type]


class RunGuardTests(unittest.TestCase):
    """Runs that must stop without claiming success."""

    def test_adjoint_mismatch_after_the_probe_is_caught(self) -> None:
        """A ``vjp`` that is right on the probe direction but wrong elsewhere.

        With ``J = I`` the correct product is ``J'w = w``. The product used
        here adds ``0.5 (w0 - w1) (1, -1)``, which is orthogonal to the probe
        ``(1, 1)/sqrt(2)`` and so passes the dot test at the start. For the
        first step ``p`` (about ``-r/(1 + lambda)`` with ``r = (-1, -3)``) the
        dot test ``r'(J p) = g'p`` fails by ``-0.5 (r0 - r1)(p0 - p1)``, about
        0.1 of the scale, far above 1e-6. The run must end as inconsistent
        derivatives with the start point returned.
        """
        residual, jvp, _ = _identity_problem((1.0, 3.0))

        def vjp(x: tuple[float, ...], w: tuple[float, ...]) -> list[float]:
            """Return ``w + 0.5 (w0 - w1) (1, -1)``, not the adjoint of ``I``."""
            skew = 0.5 * (w[0] - w[1])
            return [w[0] + skew, w[1] - skew]

        result = operator_least_squares(residual, jvp, vjp, [0.0, 0.0])
        self.assertEqual(result.stop_reason, "inconsistent_derivatives")
        self.assertEqual(result.status, "invalid_structure")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, (0.0, 0.0))
        self.assertGreater(result.max_adjoint_mismatch, 1e-6)

    def test_underflowing_predicted_reduction_exhausts_the_damping(self) -> None:
        """``r = 1e-15 x - 1`` with ``lambda = 1e300``: the step underflows.

        At ``x = 0`` the gradient is ``-1e-15`` and the damped step is about
        ``g / lambda = 1e-315``; its predicted reduction ``g^2 / lambda`` is
        about ``1e-330``, below the smallest double, so it is not positive and
        no trial point is evaluated. Every attempt is refused, the damping
        grows by 10 per attempt until it passes ``max_damping``, and the run
        ends as stagnation at the start point.
        """
        result = operator_least_squares(
            lambda x: [1e-15 * x[0] - 1.0],
            lambda x, v: [1e-15 * v[0]],
            lambda x, w: [1e-15 * w[0]],
            [0.0],
            gradient_tolerance=0.0,
            initial_damping=1e300,
            max_damping=1e308,
        )
        self.assertEqual(result.stop_reason, "damping_exhausted")
        self.assertEqual(result.status, "stagnation")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, (0.0,))
        self.assertEqual(result.iterations, 0)
        self.assertEqual(result.rejected_steps, result.attempts)
        self.assertEqual(result.residual_evaluations, 1)


if __name__ == "__main__":
    unittest.main()
