"""Tests of a product manifold with a symmetric positive-definite factor.

Requirement MR-09-02 (ADR-0458): ``ProductManifold`` accepts
:class:`SymmetricPositiveDefinite` as a factor. The product metric is the sum of
the factor metrics (the affine-invariant metric on the SPD block), the
Riemannian gradient, the retraction and the Hessian action act per factor, and
the Riemannian trust region and the first-order methods run on the product.

The fixture is a separable cost on ``S^2 x SPD(2)``:

``f(x, P) = x' A x + tr(Q^-1 P) - log det P``, with ``A = diag(1, 2, 5)`` and
``Q = [[2, 1/2], [1/2, 1]]``.

The Rayleigh part is minimal at ``x = +-e1`` with value ``1``; the SPD part has
the ambient gradient ``Q^-1 - P^-1`` and is minimal at ``P = Q`` with value
``2 - log det Q`` (the gradient vanishes only there). The Riemannian Hessian at
the minimum is the identity on the SPD block (``P sym(E) P = V`` for
``E = P^-1 V P^-1``) and ``2 (a_i - a_1)`` on the sphere block, so the spectrum
``{1, 1, 1, 2, 8}`` is known in closed form. A second fixture, the squared
affine-invariant distance to ``Q`` plus the Rayleigh quotient, is minimal at
``(e1, Q)`` with value ``1``; its gradient is checked against central
differences.

Expected values are closed forms or independent plain-loop 2 x 2 matrix code
written in this module; the factor classes are used only as the objects a
product must agree with.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.optimize import (
    EuclideanSpace,
    HessianManifold,
    Manifold,
    ProductManifold,
    Sphere,
    SymmetricPositiveDefinite,
    TransportManifold,
    check_gradient,
    check_retraction,
    check_second_order,
    riemannian_conjugate_gradient,
    riemannian_hessian_eigenvalues,
    riemannian_lbfgs,
    riemannian_steepest_descent,
    riemannian_trust_region,
)

A_DIAG = (1.0, 2.0, 5.0)
Q = (2.0, 0.5, 0.5, 1.0)
DET_Q = 2.0 * 1.0 - 0.5 * 0.5


def inverse2(m: Sequence[float]) -> tuple[float, ...]:
    """Return the inverse of a flat 2 x 2 matrix by the adjugate formula."""
    a, b, c, d = m
    det = a * d - b * c
    return (d / det, -b / det, -c / det, a / det)


def mul2(m: Sequence[float], n: Sequence[float]) -> tuple[float, ...]:
    """Return the product of two flat 2 x 2 matrices."""
    return (
        m[0] * n[0] + m[1] * n[2],
        m[0] * n[1] + m[1] * n[3],
        m[2] * n[0] + m[3] * n[2],
        m[2] * n[1] + m[3] * n[3],
    )


def sym2(m: Sequence[float]) -> tuple[float, ...]:
    """Return the symmetric part of a flat 2 x 2 matrix."""
    off = 0.5 * (m[1] + m[2])
    return (m[0], off, off, m[3])


def stein_value(p: Sequence[float]) -> float:
    """Return ``tr(Q^-1 P) - log det P``."""
    qi = inverse2(Q)
    trace = sum(qi[2 * i + k] * p[2 * k + i] for i in range(2) for k in range(2))
    return trace - math.log(p[0] * p[3] - p[1] * p[2])


def stein_gradient(p: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient gradient ``Q^-1 - P^-1``."""
    qi = inverse2(Q)
    pi = inverse2(p)
    return tuple(a - b for a, b in zip(qi, pi, strict=True))


def stein_hessian(p: Sequence[float], v: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient Hessian action ``P^-1 V P^-1``."""
    pi = inverse2(p)
    return mul2(mul2(pi, v), pi)


def rayleigh_value(x: Sequence[float]) -> float:
    """Return ``x' A x``."""
    return math.fsum(a * c * c for a, c in zip(A_DIAG, x, strict=True))


def rayleigh_gradient(x: Sequence[float]) -> tuple[float, ...]:
    """Return ``2 A x``."""
    return tuple(2.0 * a * c for a, c in zip(A_DIAG, x, strict=True))


def log_spd2(m: Sequence[float]) -> tuple[float, ...]:
    """Return the matrix logarithm of a flat symmetric positive 2 x 2 matrix."""
    values, vectors = symmetric_eigen(((m[0], m[1]), (m[2], m[3])))
    out = [[0.0, 0.0], [0.0, 0.0]]
    for k, lam in enumerate(values):
        for i in range(2):
            for j in range(2):
                out[i][j] += math.log(lam) * vectors[i][k] * vectors[j][k]
    return (out[0][0], out[0][1], out[1][0], out[1][1])


def sqrt_inverse2(m: Sequence[float]) -> tuple[float, ...]:
    """Return ``m^(-1/2)`` of a flat symmetric positive 2 x 2 matrix."""
    values, vectors = symmetric_eigen(((m[0], m[1]), (m[2], m[3])))
    out = [[0.0, 0.0], [0.0, 0.0]]
    for k, lam in enumerate(values):
        for i in range(2):
            for j in range(2):
                out[i][j] += vectors[i][k] * vectors[j][k] / math.sqrt(lam)
    return (out[0][0], out[0][1], out[1][0], out[1][1])


def distance_squared(p: Sequence[float]) -> float:
    """Return the squared affine-invariant distance from ``P`` to ``Q``."""
    root = sqrt_inverse2(Q)
    middle = sym2(mul2(mul2(root, p), root))
    lg = log_spd2(middle)
    return math.fsum(c * c for c in lg)


def distance_gradient(p: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient gradient of ``d(P, Q)^2``: ``-2 P^-1 Log_P(Q) P^-1``.

    ``Log_P(Q) = P^(1/2) log(P^(-1/2) Q P^(-1/2)) P^(1/2)``; the product
    ``P^-1 Log_P(Q) P^-1`` is formed as ``P^(-1/2) log(.) P^(-1/2)``.
    """
    root = sqrt_inverse2(p)
    lg = log_spd2(sym2(mul2(mul2(root, Q), root)))
    inner = mul2(mul2(root, lg), root)
    return tuple(-2.0 * c for c in inner)


def split(z: Sequence[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Cut a flat point of the product into the sphere and SPD blocks."""
    return tuple(z[:3]), tuple(z[3:])


def objective(z: Sequence[float]) -> float:
    """Return the separable cost ``x' A x + tr(Q^-1 P) - log det P``."""
    x, p = split(z)
    return rayleigh_value(x) + stein_value(p)


def gradient(z: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient gradient of :func:`objective`."""
    x, p = split(z)
    return rayleigh_gradient(x) + stein_gradient(p)


def hessian_action(z: Sequence[float], v: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient Hessian action of :func:`objective`."""
    x, p = split(z)
    vx, vp = split(v)
    return rayleigh_gradient(vx) + stein_hessian(p, vp)


def distance_objective(z: Sequence[float]) -> float:
    """Return ``x' A x + d(P, Q)^2``."""
    x, p = split(z)
    return rayleigh_value(x) + distance_squared(p)


def distance_cost_gradient(z: Sequence[float]) -> tuple[float, ...]:
    """Return the ambient gradient of :func:`distance_objective`."""
    x, p = split(z)
    return rayleigh_gradient(x) + distance_gradient(p)


# a point and two tangent vectors on S^2 x SPD(2)
NORM = math.sqrt(0.04 + 0.25 + 0.64)
X0 = tuple(c / NORM for c in (0.2, 0.5, 0.8))
P0 = (3.0, 0.4, 0.4, 0.7)
START = X0 + P0
# tangent to the sphere at X0 (orthogonalized in the test) and symmetric on SPD
SPHERE_DIRECTION = (0.3, -0.6, 0.1)
SPD_DIRECTION = (0.5, -0.2, -0.2, 0.3)


def sphere_tangent(x: Sequence[float], z: Sequence[float]) -> tuple[float, ...]:
    """Return ``z - <x, z> x``, the tangent projection on the unit sphere."""
    s = sum(a * b for a, b in zip(x, z, strict=True))
    return tuple(b - s * a for a, b in zip(x, z, strict=True))


TANGENT = sphere_tangent(X0, SPHERE_DIRECTION) + SPD_DIRECTION
OTHER_TANGENT = sphere_tangent(X0, (-0.2, 0.1, 0.4)) + (0.1, 0.35, 0.35, -0.6)
AMBIENT_GRADIENT = (0.7, -1.1, 0.4, 0.9, -0.3, 0.2, 1.4)
AMBIENT_HESSIAN = (0.2, 0.5, -0.6, 1.1, 0.25, -0.35, 0.8)


class EuclideanSpdMetricProduct(ProductManifold):
    """Mutant: the SPD block uses the Frobenius metric and the plain gradient."""

    def inner(
        self, x: Sequence[float], u: Sequence[float], v: Sequence[float]
    ) -> float:
        """Sum of the sphere metric and the plain dot product on the SPD block."""
        xs, ps = split(x)
        us, ups = split(u)
        vs, vps = split(v)
        sphere = self.components[0].inner(xs, us, vs)
        return sphere + math.fsum(a * b for a, b in zip(ups, vps, strict=True))

    def norm(self, x: Sequence[float], v: Sequence[float]) -> float:
        """Norm of the mutant metric."""
        return math.sqrt(self.inner(x, v, v))

    def riemannian_gradient(
        self, x: Sequence[float], euclidean_gradient: Sequence[float]
    ) -> tuple[float, ...]:
        """Plain tangent projection, no ``P sym(G) P`` on the SPD block."""
        return self.project_tangent(x, euclidean_gradient)


class FactorAgreement(unittest.TestCase):
    """MI-46 style per-factor checks of the product with an SPD block."""

    def setUp(self) -> None:
        """Build the product and its two factors."""
        self.sphere = Sphere(3)
        self.spd = SymmetricPositiveDefinite(2)
        self.product = ProductManifold(self.sphere, self.spd)

    def assert_vectors(
        self, a: Sequence[float], b: Sequence[float], tol: float
    ) -> None:
        """Assert equal length and entrywise closeness."""
        self.assertEqual(len(a), len(b))
        for p, q in zip(a, b, strict=True):
            self.assertAlmostEqual(p, q, delta=tol)

    def compare_with_factors(self, product: Any) -> None:
        """Raise ``AssertionError`` unless ``product`` acts factor by factor.

        Compares the metric, the norm, the gradient map, the retraction, the
        Hessian action and the frame with the single-factor classes (the
        tolerances are far above rounding and far below any metric change).
        """
        xs, ps = split(START)
        ts, tp = split(TANGENT)
        os, op = split(OTHER_TANGENT)
        expected_inner = self.sphere.inner(xs, ts, os) + self.spd.inner(ps, tp, op)
        self.assertAlmostEqual(
            product.inner(START, TANGENT, OTHER_TANGENT), expected_inner, delta=1e-12
        )
        expected_norm = math.hypot(self.sphere.norm(xs, ts), self.spd.norm(ps, tp))
        self.assertAlmostEqual(product.norm(START, TANGENT), expected_norm, delta=1e-12)
        gs, gp = AMBIENT_GRADIENT[:3], AMBIENT_GRADIENT[3:]
        expected_grad = tuple(self.sphere.project_tangent(xs, gs)) + tuple(
            self.spd.riemannian_gradient(ps, gp)
        )
        self.assert_vectors(
            product.riemannian_gradient(START, AMBIENT_GRADIENT), expected_grad, 1e-12
        )
        expected_retract = tuple(self.sphere.retract(xs, ts)) + tuple(
            self.spd.retract(ps, tp)
        )
        self.assert_vectors(product.retract(START, TANGENT), expected_retract, 1e-12)
        hs, hp = AMBIENT_HESSIAN[:3], AMBIENT_HESSIAN[3:]
        expected_hvp = tuple(self.sphere.riemannian_hvp(xs, ts, gs, hs)) + tuple(
            self.spd.riemannian_hvp(ps, tp, gp, hp)
        )
        self.assert_vectors(
            product.riemannian_hvp(START, TANGENT, AMBIENT_GRADIENT, AMBIENT_HESSIAN),
            expected_hvp,
            1e-12,
        )
        expected_frame = tuple(ts) + tuple(self.spd.to_orthonormal_frame(ps, tp))
        frame = product.to_orthonormal_frame(START, TANGENT)
        self.assert_vectors(frame, expected_frame, 1e-12)
        self.assert_vectors(
            product.from_orthonormal_frame(START, frame), TANGENT, 1e-12
        )
        # the frame is an isometry for the sum metric
        self.assertAlmostEqual(
            math.fsum(c * c for c in frame),
            product.inner(START, TANGENT, TANGENT),
            delta=1e-12,
        )

    def test_accepts_the_spd_factor(self) -> None:
        """MR-09-02: the product is built and has the sum dimensions."""
        self.assertEqual(self.product.ambient_size, 3 + 4)
        self.assertEqual(self.product.dimension, 2 + 3)
        self.assertEqual(self.product.name, "product(sphere, spd_affine_invariant)")
        self.assertIsInstance(self.product, Manifold)
        self.assertIsInstance(self.product, HessianManifold)
        self.assertTrue(self.product.hessian_available())
        # the SPD factor has no transport: the product reports it
        self.assertFalse(self.product.transport_available())
        self.assertFalse(isinstance(self.spd, TransportManifold))
        with self.assertRaises(NotImplementedError):
            self.product.transport(START, START, TANGENT)
        self.assertAlmostEqual(self.product.check_point(START), 0.0, delta=1e-14)
        self.assertAlmostEqual(
            self.product.check_tangent(START, TANGENT), 0.0, delta=1e-14
        )

    def test_blocks_agree_with_the_single_factor_classes(self) -> None:
        """Metric, gradient map, retraction, Hessian and frame act per factor."""
        self.compare_with_factors(self.product)

    def test_spd_block_uses_the_affine_invariant_metric(self) -> None:
        """The SPD part of the metric is ``tr(P^-1 U P^-1 V)``, not ``tr(U V)``."""
        xs, ps = split(START)
        tp = SPD_DIRECTION
        pinv = inverse2(ps)
        affine = sum(
            c * d
            for c, d in zip(
                mul2(mul2(pinv, tp), mul2(pinv, tp)), (1, 0, 0, 1), strict=True
            )
        )
        zero_sphere = (0.0, 0.0, 0.0)
        value = self.product.inner(START, zero_sphere + tp, zero_sphere + tp)
        self.assertAlmostEqual(value, affine, delta=1e-12)
        frobenius = math.fsum(c * c for c in tp)
        self.assertGreater(abs(value - frobenius), 1e-3)

    def test_gradient_map_is_the_riemannian_gradient(self) -> None:
        """``<grad, v>_x`` equals the ambient pairing ``<G, v>`` for every ``v``."""
        for direction in (TANGENT, OTHER_TANGENT):
            g = self.product.riemannian_gradient(START, AMBIENT_GRADIENT)
            pairing = math.fsum(
                a * b for a, b in zip(AMBIENT_GRADIENT, direction, strict=True)
            )
            self.assertAlmostEqual(
                self.product.inner(START, g, direction), pairing, delta=1e-12
            )

    def test_mutant_with_the_euclidean_metric_on_the_spd_block_fails(self) -> None:
        """A product with the Frobenius metric on the SPD block is detected."""
        mutant = EuclideanSpdMetricProduct(self.sphere, self.spd)
        with self.assertRaises(AssertionError):
            self.compare_with_factors(mutant)
        # the mutant's gradient is the plain projection, far from P sym(G) P
        right = self.product.riemannian_gradient(START, AMBIENT_GRADIENT)
        wrong = mutant.riemannian_gradient(START, AMBIENT_GRADIENT)
        self.assertGreater(
            max(abs(a - b) for a, b in zip(right, wrong, strict=True)), 0.1
        )
        # the product with the affine-invariant metric passes the gradient check
        good = check_gradient(self.product, objective, gradient, START, TANGENT)
        self.assertLess(good.relative_error, 1e-6)

    def test_taylor_checks_of_the_product_retraction(self) -> None:
        """The retraction is first order, and the Taylor models have slopes 2 and 3."""
        check = check_retraction(self.product, START, TANGENT)
        self.assertTrue(check.consistent)
        self.assertLess(check.identity_error, 1e-14)
        self.assertLess(check.max_point_residual, 1e-12)
        self.assertGreater(check.slope, 1.8)
        second = check_second_order(
            self.product, objective, gradient, hessian_action, START, TANGENT
        )
        self.assertAlmostEqual(second.gradient_slope, 2.0, delta=0.2)
        self.assertAlmostEqual(second.hessian_slope, 3.0, delta=0.3)

    def test_second_order_check_detects_a_dropped_curvature_term(self) -> None:
        """Without ``sym(V sym(G) P)`` on the SPD block the slope falls to 2."""

        class DroppedTerm(ProductManifold):
            """Mutant: the SPD Hessian action loses its connection term."""

            def riemannian_hvp(
                self, x: Any, v: Any, euclidean_gradient: Any, ehvp: Any
            ) -> tuple[float, ...]:
                """Use ``P sym(E) P`` on the SPD block (no gradient term)."""
                kept = tuple(euclidean_gradient[:3]) + (0.0,) * 4
                return super().riemannian_hvp(x, v, kept, ehvp)

        # a point far from Q, where the SPD gradient is large
        far = X0 + (0.3, 0.05, 0.05, 4.0)
        right = check_second_order(
            self.product, objective, gradient, hessian_action, far, TANGENT
        )
        mutant = DroppedTerm(self.sphere, self.spd)
        wrong = check_second_order(
            mutant, objective, gradient, hessian_action, far, TANGENT
        )
        self.assertGreater(right.hessian_slope, 2.6)
        self.assertLess(wrong.hessian_slope, 2.3)

    def test_tangent_basis_is_orthonormal_in_the_sum_metric(self) -> None:
        """``dimension`` vectors, tangent, Gram matrix the identity."""
        basis = self.product.tangent_basis(START)
        self.assertEqual(len(basis), self.product.dimension)
        for i, a in enumerate(basis):
            self.assertLess(self.product.check_tangent(START, a), 1e-12)
            for j, b in enumerate(basis):
                expected = 1.0 if i == j else 0.0
                self.assertAlmostEqual(
                    self.product.inner(START, a, b), expected, delta=1e-12
                )

    def test_nested_product(self) -> None:
        """A product containing a product with an SPD factor acts per block."""
        nested = ProductManifold(EuclideanSpace(1), self.product)
        z = (2.0,) + START
        v = (0.5,) + TANGENT
        g = (3.0,) + AMBIENT_GRADIENT
        expected = (3.0,) + tuple(
            self.product.riemannian_gradient(START, AMBIENT_GRADIENT)
        )
        self.assert_vectors(nested.riemannian_gradient(z, g), expected, 1e-12)
        self.assertEqual(len(nested.tangent_basis(z)), nested.dimension)
        frame = nested.to_orthonormal_frame(z, v)
        self.assertAlmostEqual(
            math.fsum(c * c for c in frame), nested.inner(z, v, v), delta=1e-12
        )

    def test_component_with_a_foreign_metric_and_no_frame_is_refused(self) -> None:
        """An unframed component whose metric is not the dot product raises."""

        class Scaled(EuclideanSpace):
            """Line with the metric ``4 u v`` and no frame maps."""

            def inner(self, x: Any, u: Any, v: Any) -> float:
                """Return ``4 u v``."""
                return 4.0 * super().inner(x, u, v)

        product = ProductManifold(Scaled(1), self.sphere)
        with self.assertRaisesRegex(ValueError, "metric"):
            product.to_orthonormal_frame((1.0, 1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))

    def test_framed_component_without_a_gradient_map_and_a_foreign_metric(
        self,
    ) -> None:
        """A framed factor with metric ``4 u v`` and no gradient map is refused.

        ``project_tangent`` would give the ambient gradient, which is wrong in
        the metric ``4 u v`` (the gradient there is a quarter of it), so the
        product and the methods that call it must raise, as the first-order
        methods did for a hidden metric before products had a gradient map.
        """

        class ScaledFramed(EuclideanSpace):
            """Line with the metric ``4 u v`` and its orthonormal frame maps."""

            def inner(self, x: Any, u: Any, v: Any) -> float:
                """Return ``4 u v``."""
                return 4.0 * super().inner(x, u, v)

            def norm(self, x: Any, v: Any) -> float:
                """Return ``2 |v|``."""
                return math.sqrt(self.inner(x, v, v))

            def to_orthonormal_frame(self, x: Any, v: Any) -> tuple[float, ...]:
                """Scale by 2."""
                return tuple(2.0 * c for c in v)

            def from_orthonormal_frame(self, x: Any, w: Any) -> tuple[float, ...]:
                """Scale by 1/2."""
                return tuple(c / 2.0 for c in w)

        product = ProductManifold(ScaledFramed(1), EuclideanSpace(1))
        with self.assertRaisesRegex(ValueError, "metric"):
            product.riemannian_gradient((1.0, 1.0), (-2.0, 2.0))

        def cost(z: Sequence[float]) -> float:
            return (z[0] - 2.0) ** 2 + z[1] ** 2

        def cost_gradient(z: Sequence[float]) -> tuple[float, ...]:
            return (2.0 * (z[0] - 2.0), 2.0 * z[1])

        def cost_hessian(z: Sequence[float], v: Sequence[float]) -> tuple[float, ...]:
            return (2.0 * v[0], 2.0 * v[1])

        with self.assertRaisesRegex(ValueError, "metric"):
            riemannian_steepest_descent(product, cost, cost_gradient, (1.0, 1.0))
        with self.assertRaisesRegex(ValueError, "metric"):
            riemannian_trust_region(
                product, cost, cost_gradient, cost_hessian, (1.0, 1.0)
            )


class SolversOnTheProduct(unittest.TestCase):
    """The trust region and the first-order methods on ``S^2 x SPD(2)``."""

    def setUp(self) -> None:
        """Build the product."""
        self.product = ProductManifold(Sphere(3), SymmetricPositiveDefinite(2))

    def test_trust_region_finds_the_exact_minimum(self) -> None:
        """MR-09-02: minimum ``1 + 2 - log det Q`` at ``(+-e1, Q)``."""
        result = riemannian_trust_region(
            self.product, objective, gradient, hessian_action, START, radius=0.5
        )
        self.assertEqual(result.status, "converged")
        x, p = split(result.x)
        self.assertAlmostEqual(abs(x[0]), 1.0, delta=1e-9)
        self.assertAlmostEqual(math.hypot(x[1], x[2]), 0.0, delta=1e-9)
        for got, want in zip(p, Q, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)
        self.assertAlmostEqual(result.value, 3.0 - math.log(DET_Q), delta=1e-12)
        self.assertLess(result.point_residual, 1e-12)

    def test_trust_region_from_several_starts_and_the_sign_of_the_eigenvector(
        self,
    ) -> None:
        """Both signs of the eigenvector give the same value; Q is unique."""
        for sphere_start in (
            (0.6, 0.0, 0.8),
            (-0.2, 0.3, math.sqrt(0.87)),
            (0.1, 0.9, math.sqrt(0.18)),
        ):
            for spd_start in ((1.0, 0.0, 0.0, 1.0), (0.2, 0.05, 0.05, 6.0)):
                result = riemannian_trust_region(
                    self.product,
                    objective,
                    gradient,
                    hessian_action,
                    sphere_start + spd_start,
                    radius=0.5,
                )
                self.assertEqual(result.status, "converged", (sphere_start, spd_start))
                self.assertAlmostEqual(result.value, 3.0 - math.log(DET_Q), delta=1e-10)

    def test_escape_from_a_saddle_with_an_spd_block(self) -> None:
        """At ``(e2, Q)`` the gradient is zero; the dense test finds eigenvalue -2."""
        saddle = (0.0, 1.0, 0.0) + Q
        stuck = riemannian_trust_region(
            self.product, objective, gradient, hessian_action, saddle
        )
        self.assertEqual(stuck.iterations, 0)
        self.assertFalse(stuck.second_order_checked)
        result = riemannian_trust_region(
            self.product,
            objective,
            gradient,
            hessian_action,
            saddle,
            escape_saddles=True,
        )
        self.assertEqual(result.status, "converged")
        self.assertTrue(result.second_order_checked)
        self.assertAlmostEqual(result.value, 3.0 - math.log(DET_Q), delta=1e-10)

    def test_hessian_spectrum_at_the_minimum(self) -> None:
        """The spectrum at the minimum is ``{1, 1, 1, 2, 8}`` (closed form)."""
        minimum = (1.0, 0.0, 0.0) + Q
        values = riemannian_hessian_eigenvalues(
            self.product, minimum, gradient, hessian_action
        )
        expected = (1.0, 1.0, 1.0, 2.0, 8.0)
        self.assertEqual(len(values), 5)
        for got, want in zip(sorted(values), expected, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)

    def test_hessian_spectrum_depends_on_the_metric(self) -> None:
        """With the Frobenius metric on the SPD block the spectrum is not that."""
        mutant = EuclideanSpdMetricProduct(Sphere(3), SymmetricPositiveDefinite(2))
        minimum = (1.0, 0.0, 0.0) + Q
        values = sorted(
            riemannian_hessian_eigenvalues(mutant, minimum, gradient, hessian_action)
        )
        expected = (1.0, 1.0, 1.0, 2.0, 8.0)
        self.assertEqual(len(values), 5)
        self.assertGreater(
            max(abs(got - want) for got, want in zip(values, expected, strict=True)),
            0.1,
        )

    def test_steepest_descent_on_the_distance_cost(self) -> None:
        """``x' A x + d(P, Q)^2`` is minimal at ``(e1, Q)`` with value 1."""
        check = check_gradient(
            self.product, distance_objective, distance_cost_gradient, START, TANGENT
        )
        self.assertLess(check.relative_error, 1e-6)
        result = riemannian_steepest_descent(
            self.product,
            distance_objective,
            distance_cost_gradient,
            START,
            gradient_tolerance=1e-7,
            max_iterations=2000,
        )
        self.assertEqual(result.status, "converged")
        x, p = split(result.x)
        self.assertAlmostEqual(abs(x[0]), 1.0, delta=1e-6)
        for got, want in zip(p, Q, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-6)
        self.assertAlmostEqual(result.value, 1.0, delta=1e-10)

    def test_methods_that_need_a_transport_say_so(self) -> None:
        """Conjugate gradient needs a transport the SPD factor lacks."""
        with self.assertRaises(TypeError):
            riemannian_conjugate_gradient(self.product, objective, gradient, START)
        with self.assertRaises(TypeError):
            riemannian_lbfgs(self.product, objective, gradient, START)


if __name__ == "__main__":
    unittest.main()
