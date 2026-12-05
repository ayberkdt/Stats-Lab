"""Tests for conformity risks of a bivariate measurand with shaped regions.

Printed values come from fixtures of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``,
``FX-14-GLOBAL-RISK`` and ``FX-14-SPECIFIC-RISK``) and are compared within the
propagated half unit of the last stored digit. The risks of elliptical and
polygonal regions have no stored value: each is checked against a formula
recomputed here by a different route (a closed form for a circle, polar
coordinates about the centre of an ellipse and a triangle fan about the
centroid of a polygon, both on product Gauss-Legendre rules in the plane, the
existing box code of ``uncertis.engineering.risk.lot_global_risks`` for a rectangle, a
rotation of everything, the total-probability identity) and by seeded
simulation within four standard errors, never used as an expected value.

References:
    [EQ-MEAS-CONF-050], [EQ-MEAS-CONF-051], [EQ-MEAS-CONF-052],
    [EQ-MEAS-CONF-053], [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable
from statistics import NormalDist

from uncertis.engineering.risk import (
    ConvexPolygon,
    Ellipse,
    LotModel,
    guard_banded_region,
    lot_global_risks,
    normal_box_probability,
    region_global_risks,
    region_probability,
    region_specific_risk,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule

_STANDARD = NormalDist()
_NODES = {n: _legendre_rule(n) for n in (16, 24, 40)}

Matrix = tuple[tuple[float, float], tuple[float, float]]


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


def density(mean: tuple[float, float], cov: Matrix) -> Callable[[float, float], float]:
    """Return the bivariate normal density written out with the determinant.

    Args:
        mean: Mean.
        cov: Covariance.

    Returns:
        The density function.

    References:
        [EQ-MEAS-CONF-050]. The density of a bivariate normal law.

    """
    det = cov[0][0] * cov[1][1] - cov[0][1] ** 2

    def f(x: float, y: float) -> float:
        """Evaluate the density.

        References:
            [EQ-MEAS-CONF-050].

        """
        dx, dy = x - mean[0], y - mean[1]
        q = (cov[1][1] * dx * dx - 2 * cov[0][1] * dx * dy + cov[0][0] * dy * dy) / det
        return math.exp(-0.5 * q) / (2 * math.pi * math.sqrt(det))

    return f


def gauss(
    f: Callable[[float], float], a: float, b: float, n: int, panels: int
) -> float:
    """Integrate by composite Gauss-Legendre panels.

    Args:
        f: Integrand.
        a: Lower end.
        b: Upper end.
        n: Nodes per panel (16, 24 or 40).
        panels: Number of panels.

    Returns:
        The integral.

    References:
        [REF-DAVIS-RABINOWITZ-1984, Section 2.7]. No equation of the registry.

    """
    nodes, weights = _NODES[n]
    h = (b - a) / panels
    total = 0.0
    for k in range(panels):
        mid = a + (k + 0.5) * h
        total += sum(
            w * f(mid + 0.5 * h * x) for x, w in zip(nodes, weights, strict=True)
        )
    return 0.5 * h * total


def polygon_mass(
    poly: ConvexPolygon, f: Callable[[float, float], float], n: int = 16
) -> float:
    """Integrate a function over a polygon by a triangle fan.

    Every triangle ``(c, v_i, v_{i+1})`` is mapped from the unit square by
    ``p = c + s ((1 - t)(v_i - c) + t (v_{i+1} - c))`` with Jacobian
    ``s |cross|``; ``c`` is the vertex mean (derived here).

    Args:
        poly: Polygon.
        f: Integrand ``f(x, y)``.
        n: Nodes per direction.

    Returns:
        The integral.

    References:
        [EQ-MEAS-CONF-050]. Independent of the slab rule of the library.

    """
    v = poly.vertices
    cx = sum(p[0] for p in v) / len(v)
    cy = sum(p[1] for p in v) / len(v)
    total = 0.0
    for i in range(len(v)):
        a, b = v[i], v[(i + 1) % len(v)]
        ax, ay, bx, by = a[0] - cx, a[1] - cy, b[0] - cx, b[1] - cy
        cross = abs(ax * by - ay * bx)

        def inner(
            s: float,
            ax: float = ax,
            ay: float = ay,
            bx: float = bx,
            by: float = by,
            cross: float = cross,
        ) -> float:
            """Integrate over the angle-like parameter at fixed radius.

            References:
                [EQ-MEAS-CONF-050].

            """
            return (
                s
                * cross
                * gauss(
                    lambda t: f(
                        cx + s * ((1 - t) * ax + t * bx),
                        cy + s * ((1 - t) * ay + t * by),
                    ),
                    0.0,
                    1.0,
                    n,
                    1,
                )
            )

        total += gauss(inner, 0.0, 1.0, n, 1)
    return total


def ellipse_mass(
    ell: Ellipse, f: Callable[[float, float], float], n: int = 24
) -> float:
    """Integrate a function over an ellipse in polar coordinates.

    ``p = c + rho (a cos(phi) u1 + b sin(phi) u2)`` with Jacobian
    ``rho a b``, ``rho`` in ``[0, 1]``.

    Args:
        ell: Ellipse.
        f: Integrand.
        n: Nodes per direction.

    Returns:
        The integral.

    References:
        [EQ-MEAS-CONF-050]. Independent of the slab rule of the library.

    """
    c, s = math.cos(ell.angle), math.sin(ell.angle)
    a, b = ell.semi_major, ell.semi_minor

    def over_phi(rho: float) -> float:
        """Integrate over the angle at fixed ``rho``.

        References:
            [EQ-MEAS-CONF-050].

        """

        def g(phi: float) -> float:
            """Evaluate the integrand at an angle.

            References:
                [EQ-MEAS-CONF-050].

            """
            ex, ey = rho * a * math.cos(phi), rho * b * math.sin(phi)
            return f(ell.center[0] + c * ex - s * ey, ell.center[1] + s * ex + c * ey)

        return rho * a * b * gauss(g, 0.0, 2 * math.pi, n, 6)

    return gauss(over_phi, 0.0, 1.0, n, 1)


def star_mass(region: object, mean: tuple[float, float], cov: Matrix) -> float:
    """Return the probability of a region that contains the mean, by angle.

    With ``q = m + L z`` (``L`` the lower Cholesky factor, ``z`` standard
    normal) and the whitened region star-shaped about the origin, the radial
    integral is closed: ``P = (1 / 2 pi) int (1 - exp(-r(phi)^2 / 2)) dphi``
    (derived here). For a polygon ``r`` is the distance to the edge line along
    the ray, for an ellipse ``r^-2 = u' L' B L u``. Independent of the slab
    rule of the library.

    Args:
        region: A polygon or an ellipse containing ``mean``.
        mean: Mean.
        cov: Covariance.

    Returns:
        The probability.

    References:
        [EQ-MEAS-CONF-050]. No equation of the registry is evaluated here.

    """
    l11 = math.sqrt(cov[0][0])
    l21 = cov[0][1] / l11
    l22 = math.sqrt(cov[1][1] - l21 * l21)

    def white(p: tuple[float, float]) -> tuple[float, float]:
        """Return ``L^-1 (p - mean)``.

        References:
            [EQ-MEAS-CONF-050].

        """
        dx, dy = p[0] - mean[0], p[1] - mean[1]
        z1 = dx / l11
        return (z1, (dy - l21 * z1) / l22)

    def radial(phi: float, r: float) -> float:
        """Return the angular density ``(1 - exp(-r^2 / 2)) / (2 pi)``.

        References:
            [EQ-MEAS-CONF-050].

        """
        return (1.0 - math.exp(-0.5 * r * r)) / (2 * math.pi)

    total = 0.0
    if isinstance(region, ConvexPolygon):
        z = [white(v) for v in region.vertices]
        for i in range(len(z)):
            a, b = z[i], z[(i + 1) % len(z)]
            e = (b[0] - a[0], b[1] - a[1])
            num = a[0] * e[1] - a[1] * e[0]
            phi0 = math.atan2(a[1], a[0])
            dphi = math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])

            def f(phi: float, num: float = num, e: tuple[float, float] = e) -> float:
                """Integrand along the edge.

                References:
                    [EQ-MEAS-CONF-050].

                """
                den = math.cos(phi) * e[1] - math.sin(phi) * e[0]
                return radial(phi, num / den)

            total += gauss(f, phi0, phi0 + dphi, 24, 4)
        return total
    assert isinstance(region, Ellipse)
    c, s = math.cos(region.angle), math.sin(region.angle)
    p, q = 1.0 / region.semi_major**2, 1.0 / region.semi_minor**2
    b11, b12, b22 = p * c * c + q * s * s, (p - q) * c * s, p * s * s + q * c * c
    # x = mean + L z - centre = L z + d, boundary (L z + d)' B (L z + d) = 1
    d = (mean[0] - region.center[0], mean[1] - region.center[1])

    def g(phi: float) -> float:
        """Radial distance of the whitened ellipse along a ray.

        References:
            [EQ-MEAS-CONF-050].

        """
        ux, uy = math.cos(phi), math.sin(phi)
        wx, wy = l11 * ux, l21 * ux + l22 * uy
        quad = b11 * wx * wx + 2 * b12 * wx * wy + b22 * wy * wy
        lin = b11 * wx * d[0] + b12 * (wx * d[1] + wy * d[0]) + b22 * wy * d[1]
        const = b11 * d[0] ** 2 + 2 * b12 * d[0] * d[1] + b22 * d[1] ** 2 - 1.0
        r = (-lin + math.sqrt(lin * lin - quad * const)) / quad
        return radial(phi, r)

    return gauss(g, 0.0, 2 * math.pi, 24, 6)


def shape_mass(region: object, f: Callable[[float, float], float]) -> float:
    """Integrate over a region by the independent rule of its kind.

    Args:
        region: A polygon or an ellipse.
        f: Integrand.

    Returns:
        The integral.

    References:
        [EQ-MEAS-CONF-050]. No equation of the registry is evaluated here.

    """
    if isinstance(region, ConvexPolygon):
        return polygon_mass(region, f)
    assert isinstance(region, Ellipse)
    return ellipse_mass(region, f, 16)


def posterior(
    mu: tuple[float, float], sq: Matrix, se: Matrix, y: tuple[float, float]
) -> tuple[tuple[float, float], Matrix]:
    """Return the posterior of the true value in the form of the conditional law.

    ``m = mu + Sq (Sq + Se)^-1 (y - mu)`` and ``S = Sq - Sq (Sq + Se)^-1 Sq``
    (the conditional law of ``q`` given ``y``, not the precision form of the
    library).

    Args:
        mu: Prior mean.
        sq: Prior covariance.
        se: Error covariance.
        y: Reading.

    Returns:
        Mean and covariance.

    References:
        [EQ-MEAS-CONF-051]. Conditioning of a joint normal law.

    """
    sy = [[sq[i][j] + se[i][j] for j in range(2)] for i in range(2)]
    det = sy[0][0] * sy[1][1] - sy[0][1] ** 2
    inv = [[sy[1][1] / det, -sy[0][1] / det], [-sy[0][1] / det, sy[0][0] / det]]
    g = [
        [sum(sq[i][k] * inv[k][j] for k in range(2)) for j in range(2)]
        for i in range(2)
    ]
    d = (y[0] - mu[0], y[1] - mu[1])
    m = (
        mu[0] + g[0][0] * d[0] + g[0][1] * d[1],
        mu[1] + g[1][0] * d[0] + g[1][1] * d[1],
    )
    s = tuple(
        tuple(sq[i][j] - sum(g[i][k] * sq[k][j] for k in range(2)) for j in range(2))
        for i in range(2)
    )
    return m, s  # type: ignore[return-value]


def sym(a: float, b: float, c: float) -> Matrix:
    """Return the symmetric matrix ``[[a, b], [b, c]]``.

    Args:
        a: Upper left entry.
        b: Off-diagonal entry.
        c: Lower right entry.

    Returns:
        The matrix.

    References:
        [EQ-MEAS-CONF-050]. No mathematical equation is evaluated.

    """
    return ((a, b), (b, c))


PENTAGON = ConvexPolygon(
    ((-2.0, -1.0), (1.5, -1.5), (2.5, 0.5), (0.5, 2.0), (-1.5, 1.2))
)
TRIANGLE = ConvexPolygon(((-2.5, -1.5), (3.0, -0.5), (0.0, 2.5)))
TILTED = Ellipse((0.2, -0.1), 2.6, 1.3, 0.6)
CIRCLE = Ellipse((0.1, 0.0), 2.0, 2.0)
RECT = ConvexPolygon.rectangle(-1.5, 2.0, -1.0, 1.7)
MU = (0.2, 0.1)
SQ = sym(1.0, 0.3, 0.5)
SE = sym(0.0625, 0.01, 0.04)


class RegionProbabilityTests(unittest.TestCase):
    """Probability that a bivariate normal vector lies in a region."""

    def test_circle_rayleigh_closed_form(self) -> None:
        """A centred circle and an isotropic law: ``1 - exp(-r^2 / (2 s^2))``."""
        for r, s in ((1.0, 1.0), (2.5, 0.8), (0.3, 1.7)):
            got = region_probability(
                Ellipse((0.5, -1.0), r, r), (0.5, -1.0), sym(s * s, 0.0, s * s)
            )
            self.assertAlmostEqual(
                got, 1.0 - math.exp(-r * r / (2 * s * s)), delta=1e-13
            )

    def test_rectangle_equals_box_code(self) -> None:
        """A rectangle polygon equals the box rule of the lot module (1e-10)."""
        for cov in (sym(1.0, 0.3, 0.5), sym(2.0, -1.1, 1.0), sym(1.0, 0.0, 4.0)):
            box = normal_box_probability(
                list(MU), [list(r) for r in cov], [-1.5, -1.0], [2.0, 1.7]
            )
            got = region_probability(RECT, MU, cov)
            self.assertAlmostEqual(got, box.value, delta=1e-10)

    def test_against_independent_quadrature(self) -> None:
        """Polygons and ellipses agree with the fan and polar rules (1e-9)."""
        cases = [
            (PENTAGON, (0.3, 0.2), sym(1.0, 0.4, 0.9)),
            (TRIANGLE, (0.5, 0.3), sym(1.5, -0.7, 1.2)),
            (TILTED, (0.6, 0.4), sym(1.2, 0.5, 0.8)),
            (CIRCLE, (0.9, -0.6), sym(0.7, 0.2, 1.1)),
        ]
        for region, mean, cov in cases:
            got = region_probability(region, mean, cov)
            ref = shape_mass(region, density(mean, cov))
            self.assertAlmostEqual(got, ref, delta=1e-9, msg=str(region))

    def test_refinement_and_order_do_not_change_the_value(self) -> None:
        """Doubling the panels or raising the order moves the value below 1e-12."""
        for region, mean, cov in (
            (PENTAGON, (0.3, 0.2), sym(1.0, 0.99, 1.0)),
            (TILTED, (0.6, 0.4), sym(1.2, 1.05, 1.0)),
            (TRIANGLE, (3.0, 3.0), sym(0.05, 0.0, 0.05)),
        ):
            base = region_probability(region, mean, cov)
            self.assertAlmostEqual(
                region_probability(region, mean, cov, refine=2), base, delta=1e-12
            )
            self.assertAlmostEqual(
                region_probability(region, mean, cov, order=20), base, delta=1e-12
            )

    def test_rotation_invariance(self) -> None:
        """Rotating region, mean and covariance together keeps the probability."""
        t = 0.83
        c, s = math.cos(t), math.sin(t)

        def rot(p: tuple[float, float]) -> tuple[float, float]:
            """Rotate a point.

            References:
                [EQ-MEAS-CONF-050].

            """
            return (c * p[0] - s * p[1], s * p[0] + c * p[1])

        cov = sym(1.0, 0.4, 0.9)
        r = ((c, -s), (s, c))
        rc = tuple(
            tuple(
                sum(r[i][k] * cov[k][m] * r[j][m] for k in range(2) for m in range(2))
                for j in range(2)
            )
            for i in range(2)
        )
        rot_poly = ConvexPolygon(tuple(rot(p) for p in PENTAGON.vertices))
        a = region_probability(PENTAGON, (0.3, 0.2), cov)
        b = region_probability(rot_poly, rot((0.3, 0.2)), rc)  # type: ignore[arg-type]
        self.assertAlmostEqual(a, b, delta=1e-12)
        rot_ell = Ellipse(
            rot(TILTED.center), TILTED.semi_major, TILTED.semi_minor, TILTED.angle + t
        )
        a = region_probability(TILTED, (0.3, 0.2), cov)
        b = region_probability(rot_ell, rot((0.3, 0.2)), rc)  # type: ignore[arg-type]
        self.assertAlmostEqual(a, b, delta=1e-12)

    def test_whole_plane_and_far_region(self) -> None:
        """A huge rectangle has probability one and a distant one zero."""
        big = ConvexPolygon.rectangle(-1e3, 1e3, -1e3, 1e3)
        self.assertAlmostEqual(region_probability(big, MU, SQ), 1.0, delta=1e-13)
        far = ConvexPolygon.rectangle(50, 51, 50, 51)
        self.assertEqual(region_probability(far, MU, SQ), 0.0)

    def test_simulation(self) -> None:
        """Seeded simulation of 200,000 draws is within four standard errors."""
        rng = random.Random(20261203)
        mean, cov = (0.3, 0.2), sym(1.0, 0.4, 0.9)
        l11 = math.sqrt(cov[0][0])
        l21 = cov[0][1] / l11
        l22 = math.sqrt(cov[1][1] - l21 * l21)
        n = 200_000
        draws = []
        for _ in range(n):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            draws.append((mean[0] + l11 * z1, mean[1] + l21 * z1 + l22 * z2))
        for region in (PENTAGON, TILTED):
            p = region_probability(region, mean, cov)
            hits = sum(region.contains(x, y) for x, y in draws)
            se = math.sqrt(p * (1 - p) / n)
            self.assertLess(abs(hits / n - p), 4 * se, msg=str(region))


class SpecificRiskTests(unittest.TestCase):
    """Specific risks of a reading."""

    def test_fx_14_specific_risk_flat_prior(self) -> None:
        """FX-14-SPECIFIC-RISK: the nonconformity of N(505, 5^2) below 500.

        The second coordinate is unrestricted (a tall rectangle), so the
        specific consumer's risk is the scalar one.
        """
        tall = ConvexPolygon.rectangle(500.0, 600.0, -1e3, 1e3)
        out = region_specific_risk((505.0, 0.0), tall, sym(25.0, 0.0, 1.0))
        text = "0.1586552539"
        self.assertLessEqual(abs(out.consumer_risk - float(text)), half_unit(text))
        self.assertAlmostEqual(out.producer_risk + out.consumer_risk, 1.0, delta=1e-15)

    def test_posterior_and_probability_against_conditioning(self) -> None:
        """The posterior and the conformance probability equal the conditional law."""
        y = (0.9, -0.3)
        for region in (PENTAGON, TILTED, RECT):
            out = region_specific_risk(
                y, region, SE, prior_mean=MU, prior_covariance=SQ, acceptance=RECT
            )
            m, s = posterior(MU, SQ, SE, y)
            self.assertAlmostEqual(out.posterior_mean[0], m[0], delta=1e-13)
            self.assertAlmostEqual(out.posterior_mean[1], m[1], delta=1e-13)
            for i in range(2):
                for j in range(2):
                    self.assertAlmostEqual(
                        out.posterior_covariance[i][j], s[i][j], delta=1e-13
                    )
            ref = star_mass(region, m, s)
            self.assertAlmostEqual(out.conform_probability, ref, delta=1e-12)
            self.assertTrue(out.accepted)

    def test_flat_prior_is_the_error_law(self) -> None:
        """Without a prior the posterior is ``N(y, Sigma_e)``."""
        out = region_specific_risk((0.4, 0.5), PENTAGON, SE)
        self.assertEqual(out.posterior_mean, (0.4, 0.5))
        self.assertEqual(out.posterior_covariance, SE)
        self.assertAlmostEqual(
            out.conform_probability,
            region_probability(PENTAGON, (0.4, 0.5), SE),
            delta=1e-15,
        )


class GlobalRiskTests(unittest.TestCase):
    """Global consumer's and producer's risks."""

    def test_rectangle_equals_lot_code(self) -> None:
        """For rectangles every quantity equals ``lot_global_risks`` at k = 2."""
        acc = ConvexPolygon.rectangle(-1.3, 1.8, -0.8, 1.5)
        got = region_global_risks(RECT, acc, MU, SQ, SE)
        sd_q = (math.sqrt(SQ[0][0]), math.sqrt(SQ[1][1]))
        sd_e = (math.sqrt(SE[0][0]), math.sqrt(SE[1][1]))
        model = LotModel(
            MU,
            sd_q,
            (
                (1.0, SQ[0][1] / (sd_q[0] * sd_q[1])),
                (SQ[0][1] / (sd_q[0] * sd_q[1]), 1.0),
            ),
            sd_e,
            (
                (1.0, SE[0][1] / (sd_e[0] * sd_e[1])),
                (SE[0][1] / (sd_e[0] * sd_e[1]), 1.0),
            ),
        )
        ref = lot_global_risks(
            model,
            lower=[-1.5, -1.0],
            upper=[2.0, 1.7],
            accept_lower=[-1.3, -0.8],
            accept_upper=[1.8, 1.5],
        )
        self.assertAlmostEqual(got.consumer_risk, ref.consumer_risk, delta=1e-10)
        self.assertAlmostEqual(got.producer_risk, ref.producer_risk, delta=1e-10)
        self.assertAlmostEqual(
            got.probability_accept, ref.probability_accept, delta=1e-10
        )
        self.assertAlmostEqual(
            got.probability_conform, ref.probability_all_conforming, delta=1e-10
        )
        self.assertAlmostEqual(
            got.accept_and_conform, ref.accept_and_all_conforming, delta=1e-10
        )

    def test_fx_14_global_risk_independent_components(self) -> None:
        """FX-14-GLOBAL-RISK: two independent copies of the stored scalar problem.

        With ``c = Phi(2) - Phi(-2)`` the stored scalar risks give
        ``P(accept and conform) = c - R_P`` and ``P(accept) = that + R_C``;
        for two independent components every probability is the square.
        """
        rc, rp = "0.008006084834", "0.01485088421"
        c = _STANDARD.cdf(2.0) - _STANDARD.cdf(-2.0)
        b = c - float(rp)
        a = b + float(rc)
        tol = 2.0 * (a + b) * (half_unit(rc) + half_unit(rp)) + 1e-13
        region = ConvexPolygon.rectangle(8.0, 12.0, 8.0, 12.0)
        got = region_global_risks(
            region, region, (10.0, 10.0), sym(1.0, 0.0, 1.0), sym(0.0625, 0.0, 0.0625)
        )
        self.assertLessEqual(abs(got.consumer_risk - (a * a - b * b)), tol)
        self.assertLessEqual(abs(got.producer_risk - (c * c - b * b)), tol)
        self.assertLessEqual(abs(got.probability_conform - c * c), 1e-12)

    def test_against_nested_independent_quadrature(self) -> None:
        """Shaped regions agree with a nested fan or polar quadrature (3e-10)."""
        sq, se = sym(1.0, 0.3, 0.5), sym(0.09, 0.02, 0.06)
        cases = [
            (PENTAGON, TILTED),
            (CIRCLE, TRIANGLE.scaled(0.8)),
        ]
        for tol_region, acc_region in cases:
            got = region_global_risks(tol_region, acc_region, MU, sq, se)
            fy = density(MU, sym(1.0 + 0.09, 0.3 + 0.02, 0.5 + 0.06))

            def conform(x: float, y: float, tol_region: object = tol_region) -> float:
                """Return ``P(q in T | y)`` by the independent rule.

                References:
                    [EQ-MEAS-CONF-051].

                """
                m, s = posterior(MU, sq, se, (x, y))
                return shape_mass(tol_region, density(m, s))

            both = shape_mass(acc_region, lambda x, y, fy=fy: fy(x, y) * conform(x, y))
            p_acc = shape_mass(acc_region, fy)
            p_conf = shape_mass(tol_region, density(MU, sq))
            self.assertAlmostEqual(got.accept_and_conform, both, delta=3e-10)
            self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-9)
            self.assertAlmostEqual(got.probability_conform, p_conf, delta=1e-9)
            self.assertAlmostEqual(got.consumer_risk, p_acc - both, delta=3e-10)
            self.assertAlmostEqual(got.producer_risk, p_conf - both, delta=3e-10)

    def test_total_probability_identity(self) -> None:
        """Accepting everything gives ``P(accept and conform) = P(conform)``."""
        big = ConvexPolygon.rectangle(-4.0, 4.0, -4.0, 4.0)
        sq, se = sym(0.25, 0.05, 0.16), sym(0.0225, 0.004, 0.0144)
        got = region_global_risks(Ellipse((0.2, 0.1), 1.0, 0.7, 0.5), big, MU, sq, se)
        self.assertAlmostEqual(
            got.accept_and_conform, got.probability_conform, delta=1e-9
        )
        self.assertAlmostEqual(got.producer_risk, 0.0, delta=1e-9)
        self.assertAlmostEqual(got.probability_accept, 1.0, delta=1e-9)

    def test_convergence_estimate(self) -> None:
        """The error estimate is small and the doubled rule agrees (1e-10)."""
        tol_region = Ellipse((0.2, 0.1), 1.2, 0.8, 0.3)
        acc = ConvexPolygon.rectangle(-1.0, 1.4, -0.7, 0.9)
        got = region_global_risks(tol_region, acc, MU, SQ, SE, estimate_error=True)
        self.assertLess(got.error_estimate, 1e-10)
        self.assertAlmostEqual(
            got.consumer_risk,
            region_global_risks(tol_region, acc, MU, SQ, SE, order=16).consumer_risk,
            delta=1e-10,
        )

    def test_simulation(self) -> None:
        """Seeded simulation of 100,000 items is within four standard errors."""
        rng = random.Random(77)
        n = 100_000
        lq = (math.sqrt(SQ[0][0]), SQ[0][1] / math.sqrt(SQ[0][0]))
        lq22 = math.sqrt(SQ[1][1] - lq[1] ** 2)
        le = (math.sqrt(SE[0][0]), SE[0][1] / math.sqrt(SE[0][0]))
        le22 = math.sqrt(SE[1][1] - le[1] ** 2)
        got = region_global_risks(TILTED, PENTAGON, MU, SQ, SE)
        counts = [0, 0, 0]
        for _ in range(n):
            z = [rng.gauss(0, 1) for _ in range(4)]
            q = (MU[0] + lq[0] * z[0], MU[1] + lq[1] * z[0] + lq22 * z[1])
            y = (q[0] + le[0] * z[2], q[1] + le[1] * z[2] + le22 * z[3])
            acc, conf = PENTAGON.contains(*y), TILTED.contains(*q)
            counts[0] += acc and not conf
            counts[1] += conf and not acc
            counts[2] += acc and conf
        for count, value in zip(
            counts,
            (got.consumer_risk, got.producer_risk, got.accept_and_conform),
            strict=True,
        ):
            se = math.sqrt(value * (1 - value) / n)
            self.assertLess(abs(count / n - value), 4 * se)


class GuardBandTests(unittest.TestCase):
    """Guard-banded acceptance regions."""

    def _boundary_risks(
        self, region: object, tol_region: object, count: int
    ) -> list[float]:
        """Evaluate the specific consumer's risk on a boundary by the independent rule.

        References:
            [EQ-MEAS-CONF-053].

        """
        out = []
        for i in range(count):
            y = region.boundary_point(i / count)  # type: ignore[attr-defined]
            m, s = posterior(MU, SQ, SE, y)
            out.append(1.0 - star_mass(tol_region, m, s))
        return out

    def test_boundary_risk_meets_the_target(self) -> None:
        """The largest boundary risk equals the target and no point exceeds it."""
        for tol_region, target in ((TILTED, 0.02), (PENTAGON, 0.01)):
            band = guard_banded_region(tol_region, MU, SQ, SE, target)
            self.assertTrue(band.binding)
            self.assertLess(band.scale, 1.0)
            self.assertAlmostEqual(band.boundary_risk, target, delta=1e-8)
            risks = self._boundary_risks(band.region, tol_region, 90)
            self.assertLessEqual(max(risks), target + 1e-7)
            # the maximum is attained: a fine sample comes within 1e-4
            self.assertGreater(max(risks), target - 1e-4)
            # the reported worst point has the reported risk
            m, s = posterior(MU, SQ, SE, band.worst_point)
            ref = 1.0 - star_mass(tol_region, m, s)
            self.assertAlmostEqual(ref, band.boundary_risk, delta=1e-7)

    def test_larger_scale_breaks_the_target(self) -> None:
        """A slightly larger region has a boundary risk above the target."""
        band = guard_banded_region(TILTED, MU, SQ, SE, 0.02)
        bigger = TILTED.scaled(band.scale + 1e-3, band.reference)
        risks = self._boundary_risks(bigger, TILTED, 90)
        self.assertGreater(max(risks), 0.02)

    def test_stricter_target_shrinks_more(self) -> None:
        """The scale falls as the target falls."""
        scales = [
            guard_banded_region(PENTAGON, MU, SQ, SE, t).scale for t in (0.05, 0.005)
        ]
        self.assertGreater(scales[0], scales[1])

    def test_loose_target_leaves_the_tolerance_region(self) -> None:
        """A target above the boundary risk of ``T`` returns ``T`` itself."""
        band = guard_banded_region(TILTED, MU, SQ, SE, 0.95)
        self.assertFalse(band.binding)
        self.assertEqual(band.scale, 1.0)

    def test_unreachable_target_is_an_error(self) -> None:
        """A target below the risk at the reference point cannot be met."""
        with self.assertRaises(ValueError):
            guard_banded_region(
                TILTED, MU, sym(1.0, 0.0, 1.0), sym(4.0, 0.0, 4.0), 1e-9
            )


class ValidationTests(unittest.TestCase):
    """Input checks."""

    def test_bad_inputs(self) -> None:
        """Invalid regions, covariances and options are rejected."""
        with self.assertRaises(ValueError):
            ConvexPolygon(((0, 0), (1, 0), (0.2, 0.1), (1, 1), (0, 1)))
        with self.assertRaises(ValueError):
            ConvexPolygon(((0, 0), (1, 1), (2, 2)))
        with self.assertRaises(ValueError):
            ConvexPolygon.rectangle(1, 0, 0, 1)
        with self.assertRaises(ValueError):
            Ellipse((0, 0), 1.0, 0.0)
        with self.assertRaises(ValueError):
            region_probability(RECT, MU, sym(1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            region_probability(RECT, MU, ((1.0, 0.1), (0.2, 1.0)))
        with self.assertRaises(ValueError):
            region_probability(RECT, (0.0, 0.0, 0.0), SQ)
        with self.assertRaises(ValueError):
            region_probability(RECT, MU, SQ, refine=0)
        with self.assertRaises(ValueError):
            region_specific_risk((0, 0), RECT, SE, prior_mean=MU)
        with self.assertRaises(ValueError):
            guard_banded_region(RECT, MU, SQ, SE, 1.5)

    def test_orientation_is_normalised(self) -> None:
        """A clockwise polygon is stored counterclockwise with the same probability."""
        cw = ConvexPolygon(PENTAGON.vertices[::-1])
        self.assertEqual(cw.vertices, PENTAGON.vertices)
        self.assertAlmostEqual(PENTAGON.area, 11.2, delta=1.0)


if __name__ == "__main__":
    unittest.main()
