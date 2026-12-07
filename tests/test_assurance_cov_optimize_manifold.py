"""Guard branches of the Riemannian trust region and the SPD manifold.

The Rayleigh quotient ``f(x) = x' A x`` with ``A = diag(1, 2, 3)`` on the unit
sphere ``S^2`` is the test problem: its critical points are the coordinate axes
with values ``1, 2, 3`` (the eigenvalues), the minimum is ``1`` at ``+-e_1``,
the Euclidean gradient is ``2 A x`` and the Hessian action is ``2 A v``. At the
maximiser ``e_3`` the Riemannian Hessian has the eigenvalues
``2 (a_i - 3) = -4, -2`` on the tangent plane, so the second-order test must
find negative curvature there. Refusals are checked by exception type and a
fragment of the message.

References:
    [EQ-OPT-RIEM-010], [EQ-OPT-RIEM-009], [REF-STEIHAUG-1983].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    SymmetricPositiveDefinite,
    check_second_order,
    riemannian_trust_region,
)
from uncertis.numerics.optimize.manifold.embedded import (
    EuclideanSpace,
    ProductManifold,
    Sphere,
)

_DIAGONAL = (1.0, 2.0, 3.0)


def _rayleigh(x: tuple[float, ...]) -> float:
    """Return ``x' A x`` for ``A = diag(1, 2, 3)``.

    References:
        [EQ-OPT-RIEM-010]. Closed form.

    """
    return sum(a * c * c for a, c in zip(_DIAGONAL, x, strict=True))


def _rayleigh_gradient(x: tuple[float, ...]) -> tuple[float, ...]:
    """Return the Euclidean gradient ``2 A x``.

    References:
        [EQ-OPT-RIEM-010]. Closed form.

    """
    return tuple(2.0 * a * c for a, c in zip(_DIAGONAL, x, strict=True))


def _rayleigh_hessian(x: tuple[float, ...], v: tuple[float, ...]) -> tuple[float, ...]:
    """Return the Euclidean Hessian action ``2 A v``.

    References:
        [EQ-OPT-RIEM-010]. Closed form.

    """
    return tuple(2.0 * a * c for a, c in zip(_DIAGONAL, v, strict=True))


class _SphereWithoutHessian(Sphere):
    """A sphere that does not offer ``riemannian_hvp``.

    References:
        [EQ-OPT-RIEM-010]. No equation is evaluated.

    """

    riemannian_hvp = None  # type: ignore[assignment]


class _SphereWithHiddenMetric(Sphere):
    """A sphere that exposes an SPD component and no gradient map of its own.

    References:
        [EQ-OPT-RIEM-010]. No equation is evaluated.

    """

    components = (SymmetricPositiveDefinite(2),)


class _ScaledSphere(Sphere):
    """A sphere with the metric ``2 <u, v>``, which is not the ambient one.

    References:
        [EQ-OPT-RIEM-010]. No equation is evaluated.

    """

    def inner(
        self, x: tuple[float, ...], u: tuple[float, ...], v: tuple[float, ...]
    ) -> float:
        """Return twice the ambient inner product.

        References:
            [EQ-OPT-RIEM-010]. No equation is evaluated.

        """
        return 2.0 * super().inner(x, u, v)


class TrustRegionArgumentTests(unittest.TestCase):
    """Argument and callback checks of the Riemannian trust region."""

    start = (0.6, 0.0, 0.8)

    def _run(self, **overrides: object) -> object:
        """Run the sphere problem from ``start`` with keyword overrides.

        References:
            [EQ-OPT-RIEM-010]. Closed form.

        """
        arguments: dict[str, object] = {
            "manifold": Sphere(3),
            "objective": _rayleigh,
            "gradient": _rayleigh_gradient,
            "hessian_action": _rayleigh_hessian,
            "initial": self.start,
        }
        arguments.update(overrides)
        return riemannian_trust_region(**arguments)  # type: ignore[arg-type]

    def test_numeric_options_are_checked(self) -> None:
        """A non-number, non-positive or non-integer option is refused."""
        cases = (
            (TypeError, "radius must be a real number", {"radius": "a"}),
            (ValueError, "radius must be finite and positive", {"radius": 0.0}),
            (ValueError, "radius must be finite and positive", {"radius": -1.0}),
            (TypeError, "max_iterations must be an int", {"max_iterations": 2.5}),
            (ValueError, "max_iterations must be at least 1", {"max_iterations": 0}),
        )
        for error, fragment, overrides in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(error, fragment):
                    self._run(**overrides)

    def test_gradient_of_the_wrong_length(self) -> None:
        """A gradient with the wrong number of entries is refused."""
        with self.assertRaisesRegex(ValueError, "gradient must have length 3"):
            self._run(gradient=lambda x: (1.0, 2.0))

    def test_hessian_action_of_the_wrong_length(self) -> None:
        """A Hessian action with the wrong number of entries is refused."""
        with self.assertRaisesRegex(ValueError, "hessian_action must have length 3"):
            self._run(hessian_action=lambda x, v: (1.0,))

    def test_objective_must_return_real(self) -> None:
        """A string objective value is a type error."""
        with self.assertRaisesRegex(TypeError, "must return a real number"):
            self._run(objective=lambda x: "a")

    def test_product_with_a_component_without_hessian(self) -> None:
        """A product with a component lacking ``riemannian_hvp`` is refused."""
        product = ProductManifold(Sphere(3), _SphereWithoutHessian(3))
        with self.assertRaisesRegex(TypeError, "has no riemannian_hvp"):
            self._run(manifold=product, initial=self.start + self.start)

    def test_hidden_component_metric_is_refused(self) -> None:
        """An SPD component hidden in a product-like object is refused."""
        with self.assertRaisesRegex(ValueError, "metric that is not the ambient"):
            self._run(manifold=_SphereWithHiddenMetric(3))

    def test_metric_that_is_not_the_ambient_one_needs_a_frame(self) -> None:
        """A metric other than the dot product without frame maps is refused."""
        with self.assertRaisesRegex(ValueError, "no to_orthonormal_frame"):
            self._run(manifold=_ScaledSphere(3))


class TrustRegionStopTests(unittest.TestCase):
    """Stops that are not convergence are reported as such."""

    start = (0.6, 0.0, 0.8)

    def test_minimum_radius_above_the_radius_stops_at_the_start(self) -> None:
        """A radius floor above the radius collapses the region at once.

        The start has a non-zero gradient, so the run must not claim
        convergence: it reports ``"radius_collapse"`` at the start point with
        its own value ``0.36 + 3 * 0.64 = 2.28``.

        """
        result = riemannian_trust_region(
            Sphere(3),
            _rayleigh,
            _rayleigh_gradient,
            _rayleigh_hessian,
            self.start,
            minimum_radius=2.0,
        )
        self.assertEqual(result.stop_reason, "radius_collapse")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, self.start)
        self.assertAlmostEqual(result.value, 2.28, delta=1e-12)

    def test_overflowing_gradient_stops_as_nonfinite(self) -> None:
        """A gradient so large that the model overflows is not a solution.

        With gradient entries of ``1e200`` the conjugate-gradient products
        overflow; the run reports ``"nonfinite"``, not converged, at the
        start point.

        """
        result = riemannian_trust_region(
            Sphere(3),
            _rayleigh,
            lambda x: (1e200, 1e200, 1e200),
            _rayleigh_hessian,
            self.start,
        )
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, self.start)

    def test_gradient_lost_after_an_accepted_step(self) -> None:
        """A NaN gradient at the first accepted point stops the run.

        The gradient is valid only at the start; after one accepted step it is
        NaN. The run reports ``"nonfinite"`` and not converged, at the
        accepted point whose value is below the start value 2.28 (a step was
        accepted because it decreased the objective).

        """

        def gradient(x: tuple[float, ...]) -> tuple[float, ...]:
            """Return the gradient at the start and NaN elsewhere."""
            if x == self.start:
                return _rayleigh_gradient(x)
            return (math.nan, 0.0, 0.0)

        result = riemannian_trust_region(
            Sphere(3), _rayleigh, gradient, _rayleigh_hessian, self.start
        )
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)
        self.assertLess(result.value, 2.28)
        self.assertNotEqual(result.x, self.start)


class TrustRegionEscapeTests(unittest.TestCase):
    """Second-order escape from first-order stationary points."""

    def test_escape_from_every_critical_axis(self) -> None:
        """Starting on a critical axis, the minimum value 1 is reached.

        The axes ``+-e_3`` (maximum, value 3) and ``e_2`` (saddle, value 2)
        are first-order stationary; the dense Hessian has a negative
        eigenvalue there (``-4`` and ``-2`` at ``e_3``, ``-2`` at ``e_2``), so
        the run escapes along it and ends at ``+-e_1`` with value ``1``. The
        value is the smallest eigenvalue of ``A``; the gradient tolerance
        1e-8 makes the value error about 1e-16, bounded here by 1e-12.

        """
        for start in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)):
            with self.subTest(start=start):
                result = riemannian_trust_region(
                    Sphere(3),
                    _rayleigh,
                    _rayleigh_gradient,
                    _rayleigh_hessian,
                    start,
                    escape_saddles=True,
                )
                self.assertTrue(result.converged)
                self.assertTrue(result.second_order_checked)
                self.assertGreaterEqual(result.negative_curvature_escapes, 1)
                self.assertAlmostEqual(result.value, 1.0, delta=1e-12)
                self.assertAlmostEqual(abs(result.x[0]), 1.0, delta=1e-8)

    def test_escape_with_a_loose_gradient_tolerance(self) -> None:
        """The escape step is a descent direction even with a nonzero gradient.

        With a huge ``gradient_tolerance`` the start counts as stationary
        although its gradient is not zero; the escape direction is signed so
        that ``<g, d> <= 0``. The run must not end above the start value
        2.28 (a first-order test with such a tolerance is meaningless, but
        the escape must not increase the objective).

        """
        for start in ((0.6, 0.0, 0.8), (-0.6, 0.0, 0.8), (0.6, 0.0, -0.8)):
            with self.subTest(start=start):
                result = riemannian_trust_region(
                    Sphere(3),
                    _rayleigh,
                    _rayleigh_gradient,
                    _rayleigh_hessian,
                    start,
                    gradient_tolerance=1e8,
                    escape_saddles=True,
                )
                self.assertLessEqual(result.value, 2.28 + 1e-12)


class SecondOrderCheckTests(unittest.TestCase):
    """The Taylor test reports what it cannot resolve."""

    def test_gradient_must_be_finite(self) -> None:
        """A NaN gradient at the base point is refused."""
        with self.assertRaisesRegex(ValueError, "gradient is not finite"):
            check_second_order(
                EuclideanSpace(2),
                lambda x: 3.0 * x[0] - x[1],
                lambda x: (math.nan, -1.0),
                lambda x, v: (0.0, 0.0),
                (0.1, 0.2),
                (1.0, 1.0),
            )

    def test_linear_objective_has_nothing_to_measure(self) -> None:
        """A linear objective has no Taylor error above the noise floor.

        ``f = 3 x_1 - x_2`` is exactly its first-order model, so every error
        is at rounding level; fewer than three entries are usable and the
        slopes and window are ``nan``, not a number invented from noise.

        """
        result = check_second_order(
            EuclideanSpace(2),
            lambda x: 3.0 * x[0] - x[1],
            lambda x: (3.0, -1.0),
            lambda x, v: (0.0, 0.0),
            (0.1, 0.2),
            (1.0, 1.0),
        )
        self.assertTrue(math.isnan(result.gradient_slope))
        self.assertTrue(math.isnan(result.hessian_slope))
        self.assertTrue(all(math.isnan(edge) for edge in result.window))


class SpdGuardTests(unittest.TestCase):
    """The SPD manifold at the edges of its retractions."""

    def test_retraction_name(self) -> None:
        """The constructor argument is reported back."""
        self.assertEqual(SymmetricPositiveDefinite(2).retraction_name, "exponential")
        self.assertEqual(
            SymmetricPositiveDefinite(2, retraction="quadratic").retraction_name,
            "quadratic",
        )

    def test_quadratic_retraction_that_overflows_is_refused(self) -> None:
        """A tangent vector of size 1e160 gives an infinite retraction.

        ``P + V + V P^-1 V / 2`` with ``P = I`` and ``V = 1e160 I`` has the
        entry ``0.5e320``, beyond the largest double, so the result is not
        finite and must be refused rather than returned.

        """
        manifold = SymmetricPositiveDefinite(2, retraction="quadratic")
        identity = (1.0, 0.0, 0.0, 1.0)
        with self.assertRaisesRegex(ValueError, "result is not finite"):
            manifold.retract(identity, (1e160, 0.0, 0.0, 1e160))

    def test_quadratic_retraction_value(self) -> None:
        """Control: ``I + 0.5 I + 0.5 * 0.25 I = 1.625 I`` for ``V = 0.5 I``.

        The entries are products and sums of exactly representable numbers
        up to the spectral rounding of the 2 x 2 eigendecomposition, so a
        tolerance of 1e-12 is far above the rounding.

        """
        manifold = SymmetricPositiveDefinite(2, retraction="quadratic")
        result = manifold.retract((1.0, 0.0, 0.0, 1.0), (0.5, 0.0, 0.0, 0.5))
        for got, want in zip(result, (1.625, 0.0, 0.0, 1.625), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
