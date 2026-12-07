"""Guard branches of the Riemannian L-BFGS method and the transport check.

Reference values come from closed forms. The Rayleigh quotient ``x'Ax`` on the
unit sphere has its minimum at the smallest eigenvalue of ``A``, computed here
by the library's symmetric eigenvalue routine (a different routine from the
one under test). A gradient routine that disagrees with the objective must end
a run with the line search or the step test named, never as converged, and a
memory pair that cannot be used must be counted, not stored.

References:
    [EQ-OPT-RIEM-012] for the method and the vector transport,
    [REF-NOCEDAL-WRIGHT-2006, Section 7.2] for the two-loop recursion.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.linalg.dense import symmetric_eigen
from uncertis.numerics.optimize import (
    EuclideanSpace,
    Sphere,
    riemannian_lbfgs,
)
from uncertis.numerics.optimize.manifold.lbfgs import check_vector_transport

A4 = (
    (4.0, 1.0, 0.0, 0.0),
    (1.0, 3.0, 0.5, 0.0),
    (0.0, 0.5, 2.0, 0.2),
    (0.0, 0.0, 0.2, 1.0),
)


def _quadratic(x: tuple[float, ...]) -> float:
    """Return ``(x0^2 + 4 x1^2) / 2``, minimum 0 at the origin."""
    return 0.5 * (x[0] ** 2 + 4.0 * x[1] ** 2)


def _quadratic_gradient(x: tuple[float, ...]) -> tuple[float, float]:
    """Return the gradient ``(x0, 4 x1)`` of :func:`_quadratic`."""
    return (x[0], 4.0 * x[1])


def _rayleigh(x: tuple[float, ...]) -> float:
    """Return ``x'A x`` for the matrix ``A4``."""
    return sum(x[i] * A4[i][j] * x[j] for i in range(4) for j in range(4))


def _rayleigh_gradient(x: tuple[float, ...]) -> tuple[float, ...]:
    """Return ``2 A x``."""
    return tuple(2.0 * sum(A4[i][j] * x[j] for j in range(4)) for i in range(4))


class _ScaledMetricSphere:
    """A sphere whose metric is twice the ambient dot product (not the dot product)."""

    def __init__(self) -> None:
        """Wrap a sphere of dimension 2."""
        self._sphere = Sphere(3)
        self.name = "scaled_sphere"
        self.ambient_size = 3
        self.dimension = 2

    def check_point(self, x, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.check_point(x, tolerance=tolerance)

    def check_tangent(self, x, v, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.check_tangent(x, v, tolerance=tolerance)

    def inner(self, x, u, v):  # type: ignore[no-untyped-def]
        """Return twice the sphere's inner product."""
        return 2.0 * self._sphere.inner(x, u, v)

    def norm(self, x, v):  # type: ignore[no-untyped-def]
        """Return the norm of the doubled metric."""
        return math.sqrt(2.0) * self._sphere.norm(x, v)

    def project_tangent(self, x, z):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.project_tangent(x, z)

    def retract(self, x, v):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.retract(x, v)

    def transport(self, x, y, v):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.transport(x, y, v)


class OptionTests(unittest.TestCase):
    """Argument and start-point refusals."""

    def _run(self, **overrides: object) -> object:
        """Run L-BFGS on the quadratic from ``(1, 1)`` with the given options."""
        return riemannian_lbfgs(
            EuclideanSpace(2),
            _quadratic,
            _quadratic_gradient,
            [1.0, 1.0],
            **overrides,  # type: ignore[arg-type]
        )

    def test_negative_gradient_tolerance(self) -> None:
        """A negative gradient tolerance could never be met."""
        with self.assertRaisesRegex(ValueError, "gradient_tolerance must be nonneg"):
            self._run(gradient_tolerance=-1.0)

    def test_negative_step_tolerance(self) -> None:
        """A negative step tolerance is refused."""
        with self.assertRaisesRegex(ValueError, "step_tolerance must be nonneg"):
            self._run(step_tolerance=-1.0)

    def test_sufficient_decrease_range(self) -> None:
        """The Armijo constant must lie in ``(0, 1)``."""
        with self.assertRaisesRegex(ValueError, "sufficient_decrease must lie"):
            self._run(sufficient_decrease=1.5)

    def test_start_of_wrong_length(self) -> None:
        """A start of length 3 on a plane is refused."""
        with self.assertRaisesRegex(ValueError, "x0 must have length 2, got 3"):
            riemannian_lbfgs(
                EuclideanSpace(2),
                _quadratic,
                _quadratic_gradient,
                [1.0, 1.0, 1.0],
            )

    def test_objective_not_finite_at_the_start(self) -> None:
        """A nan objective at ``x0`` cannot start a descent."""
        with self.assertRaisesRegex(ValueError, "objective is not finite at x0"):
            riemannian_lbfgs(
                EuclideanSpace(2),
                lambda x: float("nan"),
                _quadratic_gradient,
                [1.0, 1.0],
            )

    def test_gradient_not_finite_at_the_start(self) -> None:
        """A nan gradient at ``x0`` cannot start a descent."""
        with self.assertRaisesRegex(ValueError, "gradient is not finite at x0"):
            riemannian_lbfgs(
                EuclideanSpace(2),
                _quadratic,
                lambda x: (float("nan"), 0.0),
                [1.0, 1.0],
            )

    def test_metric_that_is_not_the_dot_product(self) -> None:
        """The two-loop recursion needs the ambient dot product as the metric.

        With the doubled metric ``<g, g>`` is twice ``g'g``; the method must
        say so rather than build a direction in the wrong inner product.
        """
        with self.assertRaisesRegex(ValueError, "not the ambient dot product"):
            riemannian_lbfgs(
                _ScaledMetricSphere(),  # type: ignore[arg-type]
                lambda x: x[0],
                lambda x: (1.0, 0.0, 0.0),
                [0.0, 0.0, 1.0],
            )


class TransportCheckTests(unittest.TestCase):
    """Refusals of ``check_vector_transport``."""

    def test_direction_not_tangent(self) -> None:
        """The vector ``(1, 0, 0)`` is not tangent to the sphere at itself."""
        x = (1.0, 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "v is not tangent at x"):
            check_vector_transport(
                Sphere(3), x, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
            )


class RunGuardTests(unittest.TestCase):
    """Runs on which the quasi-Newton memory cannot help."""

    def test_wrong_gradient_at_the_first_iterate_resets_the_memory(self) -> None:
        """A negated gradient at the first iterate sends the direction uphill.

        The first step is exact. The second reported gradient is the negative
        of the true one, so the quasi-Newton direction ascends the true
        objective: the search fails, the memory is dropped, the reported
        steepest direction ascends as well, and the run ends as ``line_search``
        with the memory reset counted and no converged status.
        """
        calls = 0

        def gradient(x: tuple[float, ...]) -> tuple[float, float]:
            """Return the true gradient except at the second call."""
            nonlocal calls
            calls += 1
            sign = -1.0 if calls == 2 else 1.0
            return (sign * x[0], sign * 4.0 * x[1])

        result = riemannian_lbfgs(
            EuclideanSpace(2),
            _quadratic,
            gradient,
            [1.0, 1.0],
            max_backtracks=3,
        )
        self.assertEqual(result.stop_reason, "line_search")
        self.assertFalse(result.converged)
        self.assertGreaterEqual(result.memory_resets, 1)

    def test_wrong_gradient_from_the_start_is_a_line_search_failure(self) -> None:
        """With the gradient negated from the start no step decreases ``f``."""
        result = riemannian_lbfgs(
            EuclideanSpace(2),
            _quadratic,
            lambda x: (-x[0], -4.0 * x[1]),
            [1.0, 1.0],
            max_backtracks=3,
        )
        self.assertEqual(result.stop_reason, "line_search")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, (1.0, 1.0))

    def test_gradient_turning_non_finite_after_a_step(self) -> None:
        """A nan gradient after the first step ends the run as non-finite."""
        calls = 0

        def gradient(x: tuple[float, ...]) -> tuple[float, float]:
            """Return the true gradient first and nan afterwards."""
            nonlocal calls
            calls += 1
            return _quadratic_gradient(x) if calls == 1 else (math.nan, 0.0)

        result = riemannian_lbfgs(EuclideanSpace(2), _quadratic, gradient, [1.0, 1.0])
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)
        self.assertTrue(math.isnan(result.gradient_norm))

    def test_constant_gradient_gives_no_curvature_pairs(self) -> None:
        """For ``f = x0 + x1`` the gradient change ``y`` is zero at every step.

        No pair has positive curvature, so every candidate is skipped and none
        is stored. The objective is unbounded below; each of the five steps has
        metric length 1 along ``-(1, 1)/sqrt(2)``, so the run ends at the
        iteration limit at ``-5/sqrt(2)`` in each coordinate.
        """
        result = riemannian_lbfgs(
            EuclideanSpace(2),
            lambda x: x[0] + x[1],
            lambda x: (1.0, 1.0),
            [0.0, 0.0],
            max_iterations=5,
        )
        self.assertEqual(result.stop_reason, "max_iterations")
        self.assertFalse(result.converged)
        self.assertEqual(result.pairs_stored, 0)
        self.assertEqual(result.pairs_skipped, 5)
        expected = -5.0 / math.sqrt(2.0)
        self.assertAlmostEqual(result.x[0], expected, delta=1e-12)
        self.assertAlmostEqual(result.x[1], expected, delta=1e-12)

    def test_pair_dropped_after_transport_still_finds_the_smallest_eigenvalue(
        self,
    ) -> None:
        """A stored pair can lose its curvature test after transport.

        ``min x'A x`` on the unit sphere equals the smallest eigenvalue of
        ``A``. With a pair threshold of 0.8 a pair that passed the test when
        stored fails it after the projection transport on the next step and is
        dropped; the run must still reach the eigenvalue.
        """
        result = riemannian_lbfgs(
            Sphere(4),
            _rayleigh,
            _rayleigh_gradient,
            [0.5, -0.5, 0.5, -0.5],
            curvature_threshold=0.8,
            gradient_tolerance=1e-12,
        )
        smallest = symmetric_eigen(A4)[0][0]
        self.assertGreaterEqual(result.pairs_dropped, 1)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.value, smallest, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
