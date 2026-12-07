"""Guard branches of the first-order Riemannian methods and their checks.

The problems are quadratics on a Euclidean space, where the retraction is
the identity and the minimizer is known: ``f = (x0^2 + 4 x1^2) / 2`` has its
minimum at the origin with gradient ``(x0, 4 x1)``. A gradient routine that
disagrees with the objective must make a run stop with the line search or the
step test named, never with a converged status.

References:
    [EQ-OPT-RIEM-005], [EQ-OPT-RIEM-006] for the methods, [EQ-OPT-RIEM-007]
    for the gradient check, [EQ-OPT-RIEM-008] for the Hessian eigenvalues.

"""

from __future__ import annotations

import unittest

from uncertis.numerics.optimize import (
    EuclideanSpace,
    Sphere,
    SymmetricPositiveDefinite,
    check_gradient,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_steepest_descent,
)


def _quadratic(x: tuple[float, ...]) -> float:
    """Return ``(x0^2 + 4 x1^2) / 2``."""
    return 0.5 * (x[0] ** 2 + 4.0 * x[1] ** 2)


def _quadratic_gradient(x: tuple[float, ...]) -> tuple[float, float]:
    """Return the gradient ``(x0, 4 x1)`` of :func:`_quadratic`."""
    return (x[0], 4.0 * x[1])


class _Plain:
    """A manifold that delegates to ``base`` and hides what it need not expose."""

    def __init__(self, base, components=None) -> None:  # type: ignore[no-untyped-def]
        """Wrap ``base``; ``components`` is exposed only when given."""
        self._base = base
        self.name = "plain"
        self.ambient_size = base.ambient_size
        self.dimension = base.dimension
        if components is not None:
            self.components = components

    def check_point(self, x, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.check_point(x, tolerance=tolerance)

    def check_tangent(self, x, v, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.check_tangent(x, v, tolerance=tolerance)

    def inner(self, x, u, v):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.inner(x, u, v)

    def norm(self, x, v):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.norm(x, v)

    def project_tangent(self, x, z):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.project_tangent(x, z)

    def retract(self, x, v):  # type: ignore[no-untyped-def]
        """Delegate to the base manifold."""
        return self._base.retract(x, v)


class OptionTests(unittest.TestCase):
    """Negative tolerances are refused."""

    def test_negative_gradient_tolerance(self) -> None:
        """A negative tolerance could never be met."""
        with self.assertRaisesRegex(ValueError, "gradient_tolerance must be nonneg"):
            riemannian_steepest_descent(
                EuclideanSpace(2),
                _quadratic,
                _quadratic_gradient,
                [1.0, 1.0],
                gradient_tolerance=-1.0,
            )

    def test_negative_step_tolerance(self) -> None:
        """A negative step tolerance is refused."""
        with self.assertRaisesRegex(ValueError, "step_tolerance must be nonneg"):
            riemannian_steepest_descent(
                EuclideanSpace(2),
                _quadratic,
                _quadratic_gradient,
                [1.0, 1.0],
                step_tolerance=-1.0,
            )


class StopReasonTests(unittest.TestCase):
    """Stops that must not be reported as convergence."""

    def test_tiny_steps_stop_before_the_gradient_test(self) -> None:
        """With a step tolerance of 1e6 the first accepted step already ends the run.

        The first trial step of length 1 along ``-g`` from ``(1, 1)`` is
        accepted; its length is below 1e6 while the gradient is still above
        the tolerance, so the status is stagnation with the reason ``step``.
        """
        result = riemannian_steepest_descent(
            EuclideanSpace(2),
            _quadratic,
            _quadratic_gradient,
            [1.0, 1.0],
            step_tolerance=1e6,
        )
        self.assertEqual(result.stop_reason, "step")
        self.assertEqual(result.status, "stagnation")
        self.assertFalse(result.converged)

    def test_overflowing_gradient_norm_at_the_start(self) -> None:
        """A finite gradient whose norm overflows is not a usable gradient."""
        with self.assertRaisesRegex(ValueError, "gradient is not finite at x0"):
            riemannian_steepest_descent(
                EuclideanSpace(2),
                lambda x: 0.0,
                lambda x: (1.7e308, 1.7e308),
                [0.0, 0.0],
            )

    def test_wrong_gradient_after_the_first_step_ends_the_search(self) -> None:
        """A negated gradient at the second point sends the search uphill.

        ``(x0, 4 x1)`` is right at the start and negated at the first iterate,
        so the conjugate direction built from it is an ascent direction of the
        true objective. The Armijo search fails, the direction is reset to the
        reported steepest direction, fails again, and the run ends as
        ``line_search`` without a converged status.
        """
        calls = 0

        def gradient(x: tuple[float, ...]) -> tuple[float, float]:
            """Return the true gradient except at the second call."""
            nonlocal calls
            calls += 1
            sign = -1.0 if calls == 2 else 1.0
            return (sign * x[0], sign * 4.0 * x[1])

        result = riemannian_conjugate_gradient(
            EuclideanSpace(2),
            _quadratic,
            gradient,
            [1.0, 1.0],
            max_backtracks=3,
        )
        self.assertEqual(result.stop_reason, "line_search")
        self.assertFalse(result.converged)
        self.assertGreaterEqual(result.resets, 1)

    def test_refinement_point_with_non_finite_value_is_not_taken(self) -> None:
        """The quadratic refinement of the step may land where ``f`` is undefined.

        ``f = x^2 / 2`` on the line, with the value ``nan`` at the exact
        minimizer ``x = 0``. From ``x = 1`` with ``initial_step = 1/2`` the
        accepted step is ``x = 1/2`` with ``f = 1/8``; the quadratic through
        the two values has its minimum at the step 1, that is at ``x = 0``,
        where the objective is not finite. The trial there is counted, not
        taken, and the iterate stays ``1/2``.
        """
        result = riemannian_conjugate_gradient(
            EuclideanSpace(1),
            lambda x: float("nan") if x[0] == 0.0 else 0.5 * x[0] ** 2,
            lambda x: (x[0],),
            [1.0],
            initial_step=0.5,
            max_iterations=1,
        )
        self.assertEqual(result.x, (0.5,))
        self.assertEqual(result.value, 0.125)
        self.assertEqual(result.nonfinite_values, 1)
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertFalse(result.converged)


class HiddenMetricTests(unittest.TestCase):
    """Products that hide a component metric cannot be used."""

    def test_component_with_gradient_map_is_refused(self) -> None:
        """The affine-invariant metric of SPD is not the ambient dot product."""
        manifold = _Plain(Sphere(4), components=(SymmetricPositiveDefinite(2),))
        with self.assertRaisesRegex(ValueError, "metric that is not the ambient"):
            riemannian_steepest_descent(
                manifold,  # type: ignore[arg-type]
                lambda x: x[0],
                lambda x: (1.0, 0.0, 0.0, 0.0),
                [1.0, 0.0, 0.0, 0.0],
            )

    def test_nested_hidden_component_is_refused(self) -> None:
        """A component that itself hides an SPD factor is refused as well."""
        inner = _Plain(Sphere(4), components=(SymmetricPositiveDefinite(2),))
        outer = _Plain(Sphere(4), components=(inner,))
        with self.assertRaisesRegex(ValueError, "metric that is not the ambient"):
            riemannian_steepest_descent(
                outer,  # type: ignore[arg-type]
                lambda x: x[0],
                lambda x: (1.0, 0.0, 0.0, 0.0),
                [1.0, 0.0, 0.0, 0.0],
            )

    def test_plain_components_are_accepted(self) -> None:
        """Components without a metric of their own hide nothing.

        ``min x0`` on the unit sphere has its minimum ``-1`` at ``(-1, 0, 0)``.
        """
        inner = _Plain(Sphere(3))
        manifold = _Plain(Sphere(3), components=(inner,))
        result = riemannian_steepest_descent(
            manifold,  # type: ignore[arg-type]
            lambda x: x[0],
            lambda x: (1.0, 0.0, 0.0),
            [0.0, 1.0, 0.0],
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.value, -1.0, delta=1e-12)


class CheckGradientGuardTests(unittest.TestCase):
    """Refusals of ``check_gradient`` and the Hessian eigenvalues."""

    def test_no_exponents(self) -> None:
        """An empty scan has no best error."""
        with self.assertRaisesRegex(ValueError, "at least one entry"):
            check_gradient(
                EuclideanSpace(2),
                _quadratic,
                _quadratic_gradient,
                [1.0, 1.0],
                [1.0, 0.0],
                exponents=(),
            )

    def test_non_finite_gradient(self) -> None:
        """A nan gradient cannot be compared with differences."""
        with self.assertRaisesRegex(ValueError, "gradient is not finite at x"):
            check_gradient(
                EuclideanSpace(2),
                _quadratic,
                lambda x: (float("nan"), 0.0),
                [1.0, 1.0],
                [1.0, 0.0],
            )

    def test_manifold_without_hessian_action(self) -> None:
        """A manifold without ``riemannian_hvp`` has no Hessian eigenvalues."""
        with self.assertRaisesRegex(TypeError, "has no riemannian_hvp"):
            riemannian_hessian_eigenvalues(
                _Plain(EuclideanSpace(2)),  # type: ignore[arg-type]
                [1.0, 1.0],
                _quadratic_gradient,
                lambda x, v: (v[0], 4.0 * v[1]),
            )


if __name__ == "__main__":
    unittest.main()
