"""Tail accuracy of the ``tanh`` and ``atan2`` derivatives and the implicit gate.

The references are closed forms evaluated without cancellation:
``sech(x)^2 = 4 e / (1 + e)^2`` with ``e = exp(-2 |x|)``, and the gradient of
``atan2`` at an exactly scaled point, which is a power-of-two multiple of the
gradient at ``(1, 3)``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics import admath as A
from uncertis.numerics import (
    derivative,
    gradient,
    hessian,
    hessian_vector_product,
    jacobian_vector_product,
    residual_implicit_adjoint,
    residual_implicit_tangent,
    reverse_gradient,
    reverse_hessian,
    value_and_hvp,
    value_and_vjp,
)
from uncertis.numerics.implicit.tangent_adjoint import PrimalNotConvergedError

_POINTS = (0.5, 5.0, 10.0, 15.0, 20.0, 40.0, 400.0, -20.0)
_FIRST = 1e-14
_SECOND = 1e-13
_SCALES = (-530, -1000, 0, 500, 600)


def _sech2(x: float) -> float:
    """Return ``sech(x)^2`` without cancellation or overflow."""
    e = math.exp(-2.0 * abs(x))
    return 4.0 * e / ((1.0 + e) * (1.0 + e))


def _tanh_second(x: float) -> float:
    """Return ``d^2 tanh / dx^2 = -2 tanh(x) sech(x)^2`` stably."""
    return -2.0 * math.tanh(x) * _sech2(x)


def _atan2_gradient(scale_exponent: int) -> tuple[float, float]:
    """Return the exact gradient of ``atan2(y, x)`` at ``2^k (1, 3)`` in (x, y)."""
    unit = math.ldexp(1.0, -scale_exponent)
    return (-3.0 / 10.0 * unit, 1.0 / 10.0 * unit)


class TestAssuranceAutodiffTails(unittest.TestCase):
    """Derivatives of ``tanh`` and ``atan2`` in the tails; implicit gate."""

    def assertClose(self, got: float, want: float, rel: float) -> None:
        """Assert ``got`` equals ``want`` to relative ``rel`` (exact if 0)."""
        if want == 0.0:
            self.assertEqual(got, 0.0)
        else:
            self.assertLessEqual(abs(got - want), rel * abs(want), (got, want))

    def test_tanh_first_derivative_forward(self) -> None:
        """Forward mode and its JVP give ``sech^2`` to 1e-14."""
        for x in _POINTS:
            with self.subTest(x=x):
                want = _sech2(x)
                self.assertClose(derivative(A.tanh, x), want, _FIRST)
                jvp = jacobian_vector_product(lambda v: (A.tanh(v[0]),), (x,), (1.0,))
                self.assertClose(jvp.product[0], want, _FIRST)
                self.assertClose(
                    gradient(lambda v: A.tanh(v[0]), (x,))[0], want, _FIRST
                )

    def test_tanh_first_derivative_reverse(self) -> None:
        """Reverse mode and its VJP give ``sech^2`` to 1e-14."""
        for x in _POINTS:
            with self.subTest(x=x):
                want = _sech2(x)
                got = reverse_gradient(lambda v: A.tanh(v[0]), (x,))[0]
                self.assertClose(got, want, _FIRST)
                vjp = value_and_vjp(lambda v: (A.tanh(v[0]),), (x,), (1.0,))
                self.assertClose(vjp.product[0], want, _FIRST)

    def test_tanh_second_derivative_all_routes(self) -> None:
        """Hessian and HVP through forward and reverse give ``-2 t sech^2``."""
        for x in _POINTS:
            with self.subTest(x=x):
                want = _tanh_second(x)
                f = lambda v: A.tanh(v[0])  # noqa: E731
                self.assertClose(hessian(f, (x,))[0][0], want, _SECOND)
                self.assertClose(reverse_hessian(f, (x,))[0][0], want, _SECOND)
                self.assertClose(
                    hessian_vector_product(f, (x,), (1.0,))[0], want, _SECOND
                )
                self.assertClose(
                    value_and_hvp(f, (x,), (1.0,)).product[0], want, _SECOND
                )

    def test_atan2_gradient_across_scales(self) -> None:
        """Forward and reverse gradients match the scaled exact value."""
        for k in _SCALES:
            with self.subTest(scale=k):
                s = math.ldexp(1.0, k)
                point = (s, 3.0 * s)
                want = _atan2_gradient(k)
                f = lambda v: A.atan2(v[1], v[0])  # noqa: E731
                for got in (gradient(f, point), reverse_gradient(f, point)):
                    self.assertClose(got[0], want[0], _FIRST)
                    self.assertClose(got[1], want[1], _FIRST)
                jvp = jacobian_vector_product(lambda v, f=f: (f(v),), point, (1.0, 0.0))
                self.assertClose(jvp.product[0], want[0], _FIRST)
                vjp = value_and_vjp(lambda v, f=f: (f(v),), point, (1.0,))
                self.assertClose(vjp.product[1], want[1], _FIRST)

    def test_atan2_equal_tiny_components(self) -> None:
        """At ``(1e-300, 1e-300)`` both modes return the finite gradient."""
        f = lambda v: A.atan2(v[1], v[0])  # noqa: E731
        point = (1e-300, 1e-300)
        for got in (gradient(f, point), reverse_gradient(f, point)):
            self.assertClose(got[0], -0.5e300, _FIRST)
            self.assertClose(got[1], 0.5e300, _FIRST)

    def test_implicit_gate_refuses_small_unconverged_component(self) -> None:
        """A small state component far from its root is not certified."""

        def residual(u: tuple, t: tuple) -> tuple:
            """Return a residual whose first component has root ``1e-10``."""
            return (1e10 * (u[0] ** 2 - 1e-20 * t[0]), u[1] - 1.0)

        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_tangent(residual, (1.0,), (1.0,), u=(3e-10, 1.0))
        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_adjoint(
                residual, (1.0,), lambda u, t: u[0], u=(3e-10, 1.0)
            )
        loose = residual_implicit_tangent(
            residual, (1.0,), (1.0,), u=(3e-10, 1.0), allow_uncertified=True
        )
        self.assertFalse(loose.certificate.certified)

    def test_implicit_gate_accepts_converged_mixed_scales(self) -> None:
        """The same system at its root is certified with tangent ``5e-11``."""

        def residual(u: tuple, t: tuple) -> tuple:
            """Return a residual whose first component has root ``1e-10``."""
            return (1e10 * (u[0] ** 2 - 1e-20 * t[0]), u[1] - 1.0)

        result = residual_implicit_tangent(residual, (1.0,), (1.0,), u=(1e-10, 1.0))
        self.assertTrue(result.certificate.certified)
        self.assertClose(result.tangent[0], 5e-11, 1e-12)
        self.assertEqual(result.tangent[1], 0.0)

    def test_implicit_gate_accepts_a_root_with_a_zero_component(self) -> None:
        """A root ``(sqrt(t), 0)`` exact to rounding is certified.

        The residual at the rounded root is one or two ulps of its terms, and
        the Newton correction of the zero component is that rounding, not an
        error of the point. The tangent is ``(1 / (2 sqrt(t)), 0)``.
        """

        def residual(u: tuple, t: tuple) -> tuple:
            """Return a residual with the root ``(sqrt(t), 0)``."""
            return (
                u[0] * u[0] + u[1] - t[0],
                A.sin(u[1]) + 0.1 * (u[0] - A.sqrt(t[0])),
            )

        for t in (2.0, 3.0, 5.0, 7.0, 0.3):
            with self.subTest(t=t):
                root = (math.sqrt(t), 0.0)
                result = residual_implicit_tangent(residual, (t,), (1.0,), u=root)
                self.assertTrue(result.certificate.certified)
                self.assertClose(result.tangent[0], 0.5 / math.sqrt(t), 1e-14)
                self.assertLessEqual(abs(result.tangent[1]), 1e-15)
                adjoint = residual_implicit_adjoint(
                    residual, (t,), lambda u, th: u[0], u=root
                )
                self.assertTrue(adjoint.certificate.certified)

    def test_implicit_gate_refuses_a_zero_component_far_from_its_root(self) -> None:
        """A component given as zero whose root is ``1e-3`` is not certified."""

        def residual(u: tuple, t: tuple) -> tuple:
            """Return a residual with the root ``(1, 1e-3 t)``."""
            return (u[0] - 1.0, u[1] - 1e-3 * t[0])

        with self.assertRaises(PrimalNotConvergedError):
            residual_implicit_tangent(residual, (1.0,), (1.0,), u=(1.0, 0.0))


if __name__ == "__main__":
    unittest.main()
