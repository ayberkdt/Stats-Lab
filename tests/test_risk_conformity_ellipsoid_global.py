"""Tests for global risks and guard bands of an ellipsoidal acceptance region.

The stored values come from the fixture ``FX-14-GLOBAL-RISK`` of the
measurement roadmap (``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``:
process N(10, 1), tolerance [8, 12], measurement standard uncertainty 0.25,
acceptance [8.5, 11.5]) and are compared within half a unit of the last stored
digit. The global risks in three and four components have no stored value:
each is checked against a formula recomputed here by another route (the scalar
risks of ``uncertis.engineering.risk.global_conformity_risks`` at one component, the
ellipse integral of ``uncertis.engineering.risk.region_global_risks`` at two, a
one-dimensional integral of a noncentral chi-square law for concentric spheres
with isotropic laws, exact integrals of monomials over the unit sphere and a
seeded simulation within four standard errors), never used as an expected
value.

References:
    [EQ-MEAS-CONF-070], [EQ-MEAS-CONF-071], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    Ellipse,
    Ellipsoid,
    ellipsoid_global_risks,
    ellipsoid_guard_band,
    ellipsoid_probability,
    global_conformity_risks,
    region_global_risks,
    scale_ellipsoid,
)
from uncertis.engineering.risk.regions.ellipsoid_global import _Kernel, _sphere_rule
from uncertis.numerics import integrate
from uncertis.numerics.optimize import brent_root
from uncertis.stats.distributions import ChiSquare
from uncertis.stats.multivariate import noncentral_chi_square_cdf

_STANDARD = NormalDist()


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The decimal as written.

    Returns:
        ``0.5 * 10^-decimals``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def eye(k: int, scale: float = 1.0) -> list[list[float]]:
    """Return ``scale`` times the identity matrix.

    Args:
        k: Order.
        scale: Diagonal value.

    Returns:
        The matrix as nested lists.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation is evaluated.

    """
    return [[scale if i == j else 0.0 for j in range(k)] for i in range(k)]


def chol(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a positive definite matrix.

    Args:
        a: Symmetric positive definite matrix.

    Returns:
        The lower factor.

    References:
        [EQ-MEAS-CONF-070]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][t] * low[j][t] for t in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    return low


def simulate(
    tolerance: Ellipsoid,
    acceptance: Ellipsoid,
    mean: list[float],
    sq: list[list[float]],
    se: list[list[float]],
    draws: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Simulate items and return estimates with their standard errors.

    Args:
        tolerance: Tolerance ellipsoid.
        acceptance: Acceptance ellipsoid.
        mean: Mean of the true values.
        sq: Covariance of the true values.
        se: Covariance of the errors.
        draws: Number of items.
        seed: Seed of the generator.

    Returns:
        ``(estimate, standard error)`` of ``accept``, ``conform``, ``joint``,
        ``consumer`` and ``producer``.

    References:
        [EQ-MEAS-CONF-070]. Direct simulation of the model, used only as an
        independent check.

    """
    lq, le = chol(sq), chol(se)
    k = len(mean)
    rng = random.Random(seed)
    counts = {key: 0 for key in ("accept", "conform", "joint", "consumer", "producer")}
    for _ in range(draws):
        zq = [rng.gauss(0.0, 1.0) for _ in range(k)]
        ze = [rng.gauss(0.0, 1.0) for _ in range(k)]
        q = [
            mean[i] + math.fsum(lq[i][j] * zq[j] for j in range(i + 1))
            for i in range(k)
        ]
        y = [q[i] + math.fsum(le[i][j] * ze[j] for j in range(i + 1)) for i in range(k)]
        acc, con = acceptance.contains(y), tolerance.contains(q)
        counts["accept"] += acc
        counts["conform"] += con
        counts["joint"] += acc and con
        counts["consumer"] += acc and not con
        counts["producer"] += con and not acc
    out = {}
    for key, c in counts.items():
        p = c / draws
        out[key] = (p, math.sqrt(p * (1.0 - p) / draws))
    return out


def sphere_reference(
    k: int, sq: float, se: float, r_tol: float, r_acc: float
) -> tuple[float, float, float, float]:
    """Return the risks of concentric spheres with isotropic laws.

    With ``q ~ N(0, sq^2 I)``, ``y = q + e``, ``e ~ N(0, se^2 I)``, the
    squared norm of ``y`` is ``(sq^2 + se^2)`` times a chi-square variable and,
    given ``y``, ``|q|^2 / s^2`` is noncentral chi-square with noncentrality
    ``K^2 |y|^2 / s^2``, ``K = sq^2 / (sq^2 + se^2)``,
    ``s^2 = sq^2 se^2 / (sq^2 + se^2)`` (derived here).

    Args:
        k: Number of components.
        sq: Standard deviation of the true value per component.
        se: Standard deviation of the error per component.
        r_tol: Radius of the tolerance sphere.
        r_acc: Radius of the acceptance sphere.

    Returns:
        ``(consumer, producer, P(accept), P(conform))``.

    References:
        [EQ-MEAS-CONF-070]. The noncentral chi-square distribution function
        is [EQ-MVN-RICE-001].

    """
    sy2 = sq * sq + se * se
    gain = sq * sq / sy2
    s2 = sq * sq * se * se / sy2
    law = ChiSquare(float(k))

    def inner(x: float) -> float:
        """Return the chi-square density times the conformance probability.

        References:
            [EQ-MEAS-CONF-070].

        """
        lam = gain * gain * sy2 * x / s2
        return float(law.pdf(x)) * noncentral_chi_square_cdf(r_tol * r_tol / s2, k, lam)

    joint = integrate(
        inner, 0.0, r_acc * r_acc / sy2, abs_tol=1e-16, rel_tol=1e-13
    ).value
    p_acc = float(law.cdf(r_acc * r_acc / sy2))
    p_conf = float(law.cdf(r_tol * r_tol / (sq * sq)))
    return p_acc - joint, p_conf - joint, p_acc, p_conf


class StoredFixtureAndOneComponent(unittest.TestCase):
    """The scalar case and its stored fixture."""

    def test_fx_14_global_risk_stored_values_k1(self) -> None:
        """FX-14-GLOBAL-RISK: risks without and with the guard band w = 2u."""
        tol = Ellipsoid((10.0,), ((1.0,),), 4.0)
        cases = (
            (
                4.0,
                {
                    "consumer_risk": "0.008006084834",
                    "producer_risk": "0.01485088421",
                    "conditional_consumer_risk": "0.008448312275",
                },
            ),
            (
                2.25,
                {
                    "consumer_risk": "0.0001946147747",
                    "producer_risk": "0.1003044463",
                },
            ),
        )
        for level, stored in cases:
            risks = ellipsoid_global_risks(
                tol,
                Ellipsoid((10.0,), ((1.0,),), level),
                (10.0,),
                ((1.0,),),
                ((0.0625,),),
                radial_order=32,
                series_tolerance=1e-16,
            )
            for name, text in stored.items():
                with self.subTest(level=level, name=name):
                    self.assertAlmostEqual(
                        getattr(risks, name), float(text), delta=half_unit(text)
                    )

    def test_k1_equals_scalar_global_risks(self) -> None:
        """One component: ellipsoids are intervals, the risks are the scalar ones."""
        cases = (
            (10.0, 1.0, 0.25, 8.0, 12.0, 8.5, 11.5),
            (0.3, 0.8, 0.4, -1.0, 1.4, -0.7, 1.9),
            (5.0, 2.0, 1.1, 1.0, 6.0, 1.5, 6.5),
        )
        for mu, sp, um, lo, hi, alo, ahi in cases:
            tol = Ellipsoid(((lo + hi) / 2,), ((1.0,),), ((hi - lo) / 2) ** 2)
            acc = Ellipsoid(((alo + ahi) / 2,), ((1.0,),), ((ahi - alo) / 2) ** 2)
            ref = global_conformity_risks(
                mu, sp, um, lower=lo, upper=hi, accept_lower=alo, accept_upper=ahi
            )
            got = ellipsoid_global_risks(
                tol,
                acc,
                (mu,),
                ((sp * sp,),),
                ((um * um,),),
                radial_order=32,
                series_tolerance=1e-15,
            )
            with self.subTest(mu=mu):
                self.assertAlmostEqual(
                    got.consumer_risk, ref.consumer_risk, delta=1e-10
                )
                self.assertAlmostEqual(
                    got.producer_risk, ref.producer_risk, delta=1e-10
                )
                self.assertAlmostEqual(
                    got.probability_accept, ref.probability_accept, delta=1e-10
                )
                self.assertAlmostEqual(
                    got.probability_conform, ref.probability_conforming, delta=1e-10
                )

    def test_k1_guard_band_equals_scalar_root(self) -> None:
        """FX-14-GLOBAL-RISK: the guard factor of the stored risk is 0.75.

        The scalar guard band solved with Brent's method agrees.
        """
        tol = Ellipsoid((10.0,), ((1.0,),), 4.0)
        target = 0.0001946147747
        band = ellipsoid_guard_band(
            tol,
            (10.0,),
            ((1.0,),),
            ((0.0625,),),
            target,
            radial_order=32,
            series_tolerance=1e-15,
        )
        # acceptance [10 - 2 g, 10 + 2 g] and g = 0.75 is [8.5, 11.5]
        self.assertAlmostEqual(band.scale, 0.75, delta=2e-8)

        def gap(g: float) -> float:
            """Return the scalar consumer's risk at scale ``g`` minus the target.

            References:
                [EQ-MEAS-CONF-070].

            """
            r = global_conformity_risks(
                10.0,
                1.0,
                0.25,
                lower=8.0,
                upper=12.0,
                accept_lower=10.0 - 2.0 * g,
                accept_upper=10.0 + 2.0 * g,
            )
            return r.consumer_risk - target

        root = brent_root(gap, 0.3, 1.0, tolerance=1e-13).root
        self.assertAlmostEqual(band.scale, root, delta=1e-9)
        self.assertAlmostEqual(band.risks.consumer_risk, target, delta=1e-11)
        self.assertAlmostEqual(
            band.acceptance.level, (2.0 * band.scale) ** 2, delta=1e-12
        )

    def test_k1_scale_falls_with_the_target(self) -> None:
        """A smaller target consumer's risk needs a smaller acceptance scale."""
        tol = Ellipsoid((10.0,), ((1.0,),), 4.0)
        scales = []
        for target in (0.004, 0.001, 0.0002, 0.00005):
            band = ellipsoid_guard_band(
                tol, (10.0,), ((1.0,),), ((0.0625,),), target, radial_order=32
            )
            scales.append(band.scale)
            self.assertAlmostEqual(band.risks.consumer_risk, target, delta=1e-10)
        for a, b in zip(scales[:-1], scales[1:], strict=True):
            self.assertGreater(a, b)
        # a target above the risk of accepting every item cannot be met
        with self.assertRaises(ValueError):
            ellipsoid_guard_band(
                tol, (10.0,), ((1.0,),), ((0.0625,),), 0.0456, radial_order=32
            )


class PlaneAndSphere(unittest.TestCase):
    """Two components against the ellipse integral, spheres against a chi-square law."""

    def test_k2_equals_ellipse_global_risks(self) -> None:
        """Two components: equal to the ellipse integral of region_global_risks."""

        def shape(a: float, b: float, t: float) -> list[list[float]]:
            """Return the shape matrix of an ellipse with semi-axes ``a, b``.

            References:
                [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

            """
            p, q = 1.0 / a**2, 1.0 / b**2
            c, s = math.cos(t), math.sin(t)
            return [
                [p * c * c + q * s * s, (p - q) * c * s],
                [(p - q) * c * s, p * s * s + q * c * c],
            ]

        mu = (0.1, -0.2)
        sq = ((1.0, 0.35), (0.35, 0.7))
        se = ((0.09, 0.02), (0.02, 0.16))
        tol = Ellipse((0.2, -0.1), 2.6, 1.3, 0.6)
        acc = Ellipse((0.15, -0.15), 2.1, 1.0, 0.5)
        ref = region_global_risks(tol, acc, mu, sq, se, order=12)
        got = ellipsoid_global_risks(
            Ellipsoid((0.2, -0.1), shape(2.6, 1.3, 0.6)),
            Ellipsoid((0.15, -0.15), shape(2.1, 1.0, 0.5)),
            mu,
            sq,
            se,
            radial_order=24,
            angular_order=16,
            series_tolerance=1e-15,
        )
        self.assertAlmostEqual(got.consumer_risk, ref.consumer_risk, delta=1e-9)
        self.assertAlmostEqual(got.producer_risk, ref.producer_risk, delta=1e-9)
        self.assertAlmostEqual(
            got.probability_accept, ref.probability_accept, delta=1e-10
        )
        self.assertAlmostEqual(
            got.accept_and_conform, ref.accept_and_conform, delta=1e-9
        )

    def test_concentric_spheres_k3_and_k4_against_noncentral_chi_square(self) -> None:
        """Three and four components: concentric spheres, isotropic laws."""
        for k, orders, radii in (
            (3, (14, 10), (2.0, 1.7)),
            (3, (14, 10), (1.5, 1.9)),
            (4, (12, 8), (2.2, 1.8)),
        ):
            sq, se = 1.0, 0.45
            ref = sphere_reference(k, sq, se, *radii)
            got = ellipsoid_global_risks(
                Ellipsoid.ball((0.0,) * k, radii[0]),
                Ellipsoid.ball((0.0,) * k, radii[1]),
                (0.0,) * k,
                eye(k, sq * sq),
                eye(k, se * se),
                radial_order=orders[0],
                angular_order=orders[1],
            )
            with self.subTest(k=k, radii=radii):
                self.assertAlmostEqual(got.consumer_risk, ref[0], delta=1e-9)
                self.assertAlmostEqual(got.producer_risk, ref[1], delta=1e-9)
                self.assertAlmostEqual(got.probability_accept, ref[2], delta=1e-12)
                self.assertAlmostEqual(got.probability_conform, ref[3], delta=1e-12)
                self.assertTrue(got.converged)

    def test_error_indicators_follow_the_order(self) -> None:
        """The cubature error falls with the order and the estimate sees it."""
        k, sq, se, radii = 3, 1.0, 0.45, (2.0, 1.7)
        ref = sphere_reference(k, sq, se, *radii)
        errors = []
        estimates = []
        for orders in ((6, 4), (9, 6), (14, 10)):
            got = ellipsoid_global_risks(
                Ellipsoid.ball((0.0,) * k, radii[0]),
                Ellipsoid.ball((0.0,) * k, radii[1]),
                (0.0,) * k,
                eye(k, sq * sq),
                eye(k, se * se),
                radial_order=orders[0],
                angular_order=orders[1],
                estimate_error=True,
            )
            errors.append(abs(got.consumer_risk - ref[0]))
            estimates.append(got.error_estimate)
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertLess(errors[2], 1e-9)
        # the estimate bounds the error of the finer rule it compares with
        for err, est in zip(errors[:2], estimates[:2], strict=True):
            self.assertGreater(est, 0.0)
            self.assertLess(err, 3.0 * est)

    def test_sphere_rule_integrates_monomials_exactly(self) -> None:
        """The unit-sphere rule: area and second and fourth moments, k = 2 to 6."""
        for k in range(2, 7):
            area = 2.0 * math.pi ** (k / 2.0) / math.gamma(k / 2.0)
            rule = _sphere_rule(k, 8, 16)
            total = math.fsum(w for _, w in rule)
            m2 = math.fsum(w * v[0] ** 2 for v, w in rule)
            m22 = math.fsum(w * v[0] ** 2 * v[1] ** 2 for v, w in rule)
            m4 = math.fsum(w * v[0] ** 4 for v, w in rule)
            norms = max(abs(math.fsum(x * x for x in v) - 1.0) for v, _ in rule)
            with self.subTest(k=k):
                self.assertAlmostEqual(total, area, delta=1e-12 * area)
                self.assertAlmostEqual(m2, area / k, delta=1e-12 * area)
                self.assertAlmostEqual(m22, area / (k * (k + 2)), delta=1e-12 * area)
                self.assertAlmostEqual(
                    m4, 3.0 * area / (k * (k + 2)), delta=1e-12 * area
                )
                self.assertLess(norms, 1e-14)


MU3 = [0.1, -0.2, 0.3]
SQ3 = [[1.0, 0.4, 0.2], [0.4, 1.5, -0.3], [0.2, -0.3, 0.8]]
SE3 = [[0.36, 0.05, 0.0], [0.05, 0.49, 0.06], [0.0, 0.06, 0.25]]
TOL3 = Ellipsoid(
    (0.0, 0.0, 0.0), ((1.0, 0.3, 0.1), (0.3, 0.8, -0.2), (0.1, -0.2, 1.2)), 4.0
)
ACC3 = Ellipsoid(
    (0.05, -0.1, 0.1), ((1.2, 0.1, 0.0), (0.1, 0.9, 0.2), (0.0, 0.2, 1.1)), 3.2
)


class TiltedThreeComponents(unittest.TestCase):
    """A general tilted ellipsoid pair in three components."""

    def test_series_kernel_equals_ellipsoid_probability(self) -> None:
        """The shared-series kernel equals the library ellipsoid probability."""
        from uncertis.engineering.risk.regions.ellipsoid import _posterior

        post, gain, shift = _posterior(
            tuple(MU3), tuple(map(tuple, SQ3)), tuple(map(tuple, SE3))
        )
        kernel = _Kernel(TOL3, post, gain, shift, 1e-14, 4000)
        rng = random.Random(7)
        for _ in range(6):
            y = [rng.gauss(0.0, 1.5) for _ in range(3)]
            mean = [
                math.fsum(gain[i][j] * y[j] for j in range(3)) + shift[i]
                for i in range(3)
            ]
            ref = ellipsoid_probability(TOL3, mean, post, tolerance=1e-14)
            value, bound, ok = kernel.probability(y)
            self.assertTrue(ok)
            self.assertAlmostEqual(value, ref.probability, delta=1e-12)
            self.assertLess(bound, 1e-12)

    def test_global_risks_against_simulation_and_order(self) -> None:
        """Tilted ellipsoids, k = 3: five probabilities against 40,000 items."""
        fine = ellipsoid_global_risks(
            TOL3, ACC3, MU3, SQ3, SE3, radial_order=14, angular_order=10
        )
        coarse = ellipsoid_global_risks(
            TOL3,
            ACC3,
            MU3,
            SQ3,
            SE3,
            radial_order=8,
            angular_order=6,
            estimate_error=True,
        )
        self.assertLess(abs(coarse.consumer_risk - fine.consumer_risk), 2e-6)
        self.assertLess(abs(coarse.producer_risk - fine.producer_risk), 2e-6)
        self.assertLess(
            abs(coarse.consumer_risk - fine.consumer_risk), 10.0 * coarse.error_estimate
        )
        self.assertLess(fine.cubature_check, 1e-8)
        self.assertTrue(fine.converged)
        # internal consistency of the definitions
        self.assertAlmostEqual(
            fine.consumer_risk,
            fine.probability_accept - fine.accept_and_conform,
            delta=1e-15,
        )
        self.assertAlmostEqual(
            fine.producer_risk,
            fine.probability_conform - fine.accept_and_conform,
            delta=1e-15,
        )
        self.assertAlmostEqual(
            fine.conditional_consumer_risk,
            fine.consumer_risk / fine.probability_accept,
            delta=1e-15,
        )
        sim = simulate(TOL3, ACC3, MU3, SQ3, SE3, 40_000, 20261203)
        exact = {
            "accept": fine.probability_accept,
            "conform": fine.probability_conform,
            "joint": fine.accept_and_conform,
            "consumer": fine.consumer_risk,
            "producer": fine.producer_risk,
        }
        for key, value in exact.items():
            est, se = sim[key]
            with self.subTest(key=key):
                self.assertLess(abs(est - value), 4.0 * se)

    def test_risks_move_monotonically_with_the_guard_factor(self) -> None:
        """The consumer's risk rises and the producer's falls with the scale."""
        scales = (0.5, 0.7, 0.9, 1.0, 1.2, 1.6)
        consumer, producer = [], []
        for g in scales:
            r = ellipsoid_global_risks(
                TOL3,
                scale_ellipsoid(ACC3, g),
                MU3,
                SQ3,
                SE3,
                radial_order=6,
                angular_order=4,
            )
            consumer.append(r.consumer_risk)
            producer.append(r.producer_risk)
        for a, b in zip(consumer[:-1], consumer[1:], strict=True):
            self.assertLess(a, b)
        for a, b in zip(producer[:-1], producer[1:], strict=True):
            self.assertGreater(a, b)
        # very small regions accept nothing and very large ones everything
        tiny = ellipsoid_global_risks(
            TOL3,
            scale_ellipsoid(ACC3, 0.01),
            MU3,
            SQ3,
            SE3,
            radial_order=6,
            angular_order=4,
        )
        self.assertLess(tiny.consumer_risk, 1e-5)
        self.assertAlmostEqual(tiny.producer_risk, tiny.probability_conform, delta=1e-4)
        huge = ellipsoid_global_risks(
            TOL3,
            scale_ellipsoid(ACC3, 5.0),
            MU3,
            SQ3,
            SE3,
            radial_order=24,
            angular_order=8,
        )
        self.assertAlmostEqual(huge.probability_accept, 1.0, delta=1e-6)
        self.assertAlmostEqual(huge.producer_risk, 0.0, delta=1e-5)
        self.assertAlmostEqual(
            huge.consumer_risk, 1.0 - huge.probability_conform, delta=1e-5
        )

    def test_guard_band_meets_the_target(self) -> None:
        """Three components: the scale meets the target (finer rule, simulation)."""
        band = ellipsoid_guard_band(
            TOL3,
            MU3,
            SQ3,
            SE3,
            0.02,
            radial_order=8,
            angular_order=6,
            base_acceptance=ACC3,
        )
        self.assertAlmostEqual(band.risks.consumer_risk, 0.02, delta=1e-9)
        self.assertLess(band.evaluations, 40)
        self.assertEqual(band.acceptance.center, ACC3.center)
        self.assertAlmostEqual(
            band.acceptance.level, ACC3.level * band.scale**2, delta=1e-12
        )
        finer = ellipsoid_global_risks(
            TOL3, band.acceptance, MU3, SQ3, SE3, radial_order=14, angular_order=10
        )
        self.assertAlmostEqual(finer.consumer_risk, 0.02, delta=2e-6)
        sim = simulate(TOL3, band.acceptance, MU3, SQ3, SE3, 40_000, 99)
        est, se = sim["consumer"]
        self.assertLess(abs(est - 0.02), 4.0 * se)
        # the guard band shrinks the region and raises the producer's risk
        wide = ellipsoid_global_risks(
            TOL3, ACC3, MU3, SQ3, SE3, radial_order=8, angular_order=6
        )
        self.assertLess(band.scale, 1.0)
        self.assertGreater(band.risks.producer_risk, wide.producer_risk)

    def test_guard_band_defaults_to_the_tolerance_shape_and_refuses_bad_targets(
        self,
    ) -> None:
        """The default base is T and unattainable or invalid targets are refused."""
        band = ellipsoid_guard_band(
            TOL3, MU3, SQ3, SE3, 0.03, radial_order=6, angular_order=4
        )
        self.assertEqual(band.acceptance.center, TOL3.center)
        self.assertEqual(band.acceptance.matrix, TOL3.matrix)
        p_conf = ellipsoid_probability(TOL3, MU3, SQ3).probability
        with self.assertRaises(ValueError):
            ellipsoid_guard_band(
                TOL3,
                MU3,
                SQ3,
                SE3,
                1.0 - p_conf + 1e-3,
                radial_order=6,
                angular_order=4,
            )
        for bad in (0.0, -0.1, math.nan):
            with self.assertRaises(ValueError):
                ellipsoid_guard_band(TOL3, MU3, SQ3, SE3, bad)


class Validation(unittest.TestCase):
    """Inputs that must be refused."""

    def test_invalid_inputs(self) -> None:
        """Wrong sizes, orders and scales raise ValueError."""
        two = Ellipsoid.ball((0.0, 0.0), 1.0)
        three = Ellipsoid.ball((0.0, 0.0, 0.0), 1.0)
        with self.assertRaises(ValueError):
            ellipsoid_global_risks(three, two, MU3, SQ3, SE3)
        with self.assertRaises(ValueError):
            ellipsoid_global_risks(three, three, MU3, SQ3, SE3, radial_order=1)
        with self.assertRaises(ValueError):
            ellipsoid_global_risks(three, three, MU3, SQ3, SE3, angular_order=1)
        with self.assertRaises(ValueError):
            ellipsoid_global_risks(three, three, MU3, eye(2), SE3)
        with self.assertRaises(ValueError):
            ellipsoid_global_risks(
                three,
                three,
                MU3,
                SQ3,
                [[1.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
        for bad in (0.0, -1.0, math.inf):
            with self.assertRaises(ValueError):
                scale_ellipsoid(three, bad)
        doubled = scale_ellipsoid(three, 2.0)
        self.assertEqual(doubled.level, 4.0)
        self.assertTrue(doubled.contains((2.0, 0.0, 0.0)))
        self.assertFalse(doubled.contains((2.0001, 0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()
