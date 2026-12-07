"""Guard branches of the embedded manifolds and the retraction check.

Expected values are closed forms of the manifolds: the identity matrix as a
point of ``SO(3)`` and of the Stiefel manifold, the unit sphere's second-order
retraction error ``t^2 / 2`` along a unit direction, and the polar factor of a
matrix with orthogonal columns of known lengths.

References:
    [EQ-OPT-RIEM-001] to [EQ-OPT-RIEM-004] for the manifolds, [EQ-OPT-RIEM-007]
    for the retraction check and [EQ-OPT-RIEM-011] for the polar retraction.

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    EuclideanSpace,
    PolarStiefel,
    ProductManifold,
    SpecialOrthogonal3,
    Sphere,
    Stiefel,
)
from uncertis.numerics.optimize.manifold.embedded import check_retraction


class _WithoutHessian:
    """A sphere seen through the base manifold protocol only (no Hessian action)."""

    def __init__(self) -> None:
        """Wrap a sphere of dimension 2 in the ambient space of size 3."""
        self._sphere = Sphere(3)
        self.name = "plain_sphere"
        self.ambient_size = 3
        self.dimension = 2

    def check_point(self, x, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.check_point(x, tolerance=tolerance)

    def check_tangent(self, x, v, *, tolerance=None):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.check_tangent(x, v, tolerance=tolerance)

    def inner(self, x, u, v):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.inner(x, u, v)

    def norm(self, x, v):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.norm(x, v)

    def project_tangent(self, x, z):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.project_tangent(x, z)

    def retract(self, x, v):  # type: ignore[no-untyped-def]
        """Delegate to the sphere."""
        return self._sphere.retract(x, v)


class ToleranceOptionTests(unittest.TestCase):
    """The geometric tolerance of a manifold is validated and readable."""

    def test_tolerance_must_be_real(self) -> None:
        """A string tolerance is refused."""
        with self.assertRaisesRegex(TypeError, "tolerance must be a real"):
            EuclideanSpace(2, tolerance="tight")  # type: ignore[arg-type]

    def test_tolerance_must_not_be_negative_or_nan(self) -> None:
        """A negative or nan tolerance is refused."""
        with self.assertRaisesRegex(ValueError, "tolerance must be nonnegative"):
            Sphere(3, tolerance=-1e-9)
        with self.assertRaisesRegex(ValueError, "tolerance must be nonnegative"):
            Sphere(3, tolerance=math.nan)

    def test_tolerance_is_reported(self) -> None:
        """The value given at construction is the one reported."""
        self.assertEqual(Sphere(3, tolerance=1e-7).tolerance, 1e-7)


class MatrixViewTests(unittest.TestCase):
    """The row-major matrix view of a flat point."""

    def test_stiefel_point_as_matrix(self) -> None:
        """The flat point ``(1, 0, 0, 1, 0, 0)`` is ``[[1, 0], [0, 1], [0, 0]]``."""
        point = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        self.assertEqual(
            Stiefel(3, 2).as_matrix(point),
            ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
        )

    def test_rotation_as_matrix(self) -> None:
        """The flat identity of ``SO(3)`` is the identity matrix."""
        flat = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        self.assertEqual(
            SpecialOrthogonal3().as_matrix(flat),
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        )


class PolarRetractionTests(unittest.TestCase):
    """The polar retraction for a very long tangent step."""

    def test_long_step_still_returns_an_orthonormal_frame(self) -> None:
        """``X + V`` has singular values ``1`` and ``sqrt(1 + 1e12)``.

        With ``X = [e1, e2]`` and ``V = [0, 1e6 e3]`` (tangent: ``X'V = 0``) the
        polar factor of ``X + V`` is ``[e1, e3 + ...]``; whatever the rounding
        of the inverse square root, the returned point must pass the
        orthogonality check of the manifold and have columns ``e1`` and ``e2``
        rotated towards ``e3`` only, so the first column stays ``e1``.
        """
        manifold = PolarStiefel(3, 2)
        x = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        v = (0.0, 0.0, 0.0, 0.0, 0.0, 1e6)
        y = manifold.retract(x, v)
        self.assertLessEqual(manifold.check_point(y, tolerance=1e-9), 1e-9)
        self.assertAlmostEqual(y[0], 1.0, delta=1e-12)
        self.assertAlmostEqual(y[2], 0.0, delta=1e-12)
        self.assertAlmostEqual(y[4], 0.0, delta=1e-12)


class ProductGuardTests(unittest.TestCase):
    """The Hessian action of a product needs a Hessian action of every part."""

    def test_component_without_hessian_is_refused(self) -> None:
        """``riemannian_hvp`` names the component that cannot supply it."""
        product = ProductManifold(Sphere(3), _WithoutHessian())  # type: ignore[arg-type]
        x = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        zero = (0.0,) * 6
        with self.assertRaisesRegex(NotImplementedError, "has no riemannian_hvp"):
            product.riemannian_hvp(x, zero, zero, zero)


class RetractionCheckGuardTests(unittest.TestCase):
    """The scan of ``check_retraction``."""

    X = (1.0, 0.0, 0.0)
    V = (0.0, 1.0, 0.0)

    def test_two_exponents_are_needed(self) -> None:
        """One exponent gives no slope."""
        with self.assertRaisesRegex(ValueError, "at least two"):
            check_retraction(Sphere(3), self.X, self.V, exponents=(3,))

    def test_repeated_exponent_is_inconclusive(self) -> None:
        """Two equal step sizes carry no slope information.

        Along the unit direction the sphere retraction ``(x + t u)/|x + t u|``
        has the error ``sqrt(1 + t^2) - 1`` in the first coordinate, about
        ``t^2 / 2`` and above 1e-14 for ``t = 1/8``, so two entries qualify,
        both at the same ``t``; the regression slope is undefined and the
        check must not call the retraction consistent.
        """
        result = check_retraction(Sphere(3), self.X, self.V, exponents=(3, 3))
        self.assertTrue(math.isnan(result.slope))
        self.assertFalse(result.conclusive)
        self.assertFalse(result.consistent)
        self.assertEqual(len(result.errors), 2)


if __name__ == "__main__":
    unittest.main()
