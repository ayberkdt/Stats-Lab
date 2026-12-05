"""Tests for the guard bands of a polyhedral acceptance region.

The stored values come from the fixture ``FX-14-GLOBAL-RISK`` of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``: process N(10, 1),
tolerance [8, 12], measurement standard uncertainty 0.25, consumer's risk 0.008006084834
for the acceptance [8, 12] and 0.0001946147747 with producer's risk 0.1003044463 for the
acceptance [8.5, 11.5], the guard band ``w = 2u``). The other oracles are the polygon
integrals of ``uncertis.engineering.risk.region_global_risks`` in the plane (also for a
rectangle, which gives a value oracle for a box in two components), the scalar closed
form of the specific risk, the roots of
``uncertis.engineering.risk.guard_banded_region``, the inradius of a 3-4-5 triangle,
exact vertices of cubes, a simplex and an octahedron, the invariance of the distance
under a change of units, and seeded simulations and seeded boundary, edge and face
points. The box oracles built on ``uncertis.engineering.risk.normal_box_probability``
use the same lattice, the same shifts and the same integrand as the module: they check
the assembly of the vector ``(y, q)`` and the offsets, not the numerical value;
``uncertis.engineering.risk.lot_global_risks`` assembles ``(q, y)``, a different
lattice, and is compared only within the rule error. A root from the lattice rule with 2
copies has been seen several of its own parameter errors from the root of another rule,
so the comparisons with other rules use bounds in the risk or generous multiples of that
error.

References:
    [EQ-MEAS-CONF-100], [EQ-MEAS-CONF-101], [EQ-MEAS-CONF-102],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from itertools import product
from statistics import NormalDist

from uncertis.engineering.risk import (
    ConvexPolygon,
    LotModel,
    Polyhedron,
    guard_banded_region,
    inset_polyhedron,
    lot_global_risks,
    normal_box_probability,
    polyhedron_global_risks,
    polyhedron_guard_band,
    polyhedron_specific_guard_band,
    polyhedron_specific_risk,
    polyhedron_vertices,
    region_global_risks,
)
from uncertis.numerics.optimize import brent_root

_PHI = NormalDist().cdf

SQ3 = [[1.0, 0.3, 0.2], [0.3, 1.5, 0.1], [0.2, 0.1, 0.8]]
SE3 = [[0.2, 0.05, 0.0], [0.05, 0.1, 0.02], [0.0, 0.02, 0.15]]
SQ2 = [[1.0, 0.4], [0.4, 1.2]]
SE2 = [[0.2, 0.05], [0.05, 0.1]]
QUAD = [(-1.0, -1.0), (2.0, -0.5), (1.5, 2.0), (-0.5, 1.5)]


def polygon_region(vertices: list[tuple[float, float]]) -> Polyhedron:
    """Return a counterclockwise convex polygon as a polyhedron.

    Args:
        vertices: Vertices in counterclockwise order.

    Returns:
        The polyhedron with one face per edge.

    References:
        [EQ-MEAS-CONF-100]. No mathematical equation of the registry is
        evaluated.

    """
    rows, offs = [], []
    n = len(vertices)
    for i in range(n):
        (x0, y0), (x1, y1) = vertices[i], vertices[(i + 1) % n]
        a = (y1 - y0, -(x1 - x0))
        rows.append(a)
        offs.append(a[0] * x0 + a[1] * y0)
    return Polyhedron(tuple(rows), tuple(offs))


def correlation_model(
    mean: list[float], sq: list[list[float]], se: list[list[float]]
) -> LotModel:
    """Return the lot model with the covariances ``sq`` and ``se``.

    Args:
        mean: Process means.
        sq: Covariance of the true values.
        se: Covariance of the errors.

    Returns:
        A ``LotModel`` whose covariances are ``sq`` and ``se``.

    References:
        [EQ-MEAS-CONF-040]. No mathematical equation of the registry is
        evaluated beyond the conversion of covariances to correlations.

    """
    k = len(mean)
    psd = [math.sqrt(sq[i][i]) for i in range(k)]
    esd = [math.sqrt(se[i][i]) for i in range(k)]
    pcor = [
        [1.0 if i == j else sq[i][j] / (psd[i] * psd[j]) for j in range(k)]
        for i in range(k)
    ]
    ecor = [
        [1.0 if i == j else se[i][j] / (esd[i] * esd[j]) for j in range(k)]
        for i in range(k)
    ]
    return LotModel(
        tuple(mean),
        tuple(psd),
        tuple(tuple(r) for r in pcor),
        tuple(esd),
        tuple(tuple(r) for r in ecor),
    )


def cholesky(a: list[list[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a positive definite matrix.

    Args:
        a: Symmetric positive definite matrix.

    Returns:
        The lower factor.

    References:
        [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
        evaluated.

    """
    n = len(a)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][t] * low[j][t] for t in range(j))
            low[i][j] = math.sqrt(s) if i == j else s / low[j][j]
    return low


def simulate_consumer(
    tolerance: Polyhedron,
    acceptance: Polyhedron,
    mean: list[float],
    sq: list[list[float]],
    se: list[list[float]],
    draws: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Simulate items and return the two risks with their standard errors.

    Args:
        tolerance: Tolerance polyhedron.
        acceptance: Acceptance polyhedron.
        mean: Mean of the true values.
        sq: Covariance of the true values.
        se: Covariance of the errors.
        draws: Number of items.
        seed: Seed of the generator.

    Returns:
        The frequency of accepting a nonconforming item and its standard
        error, then the frequency of rejecting a conforming item and its
        standard error.

    References:
        [EQ-MEAS-CONF-082]. No mathematical equation of the registry is
        evaluated.

    """
    rng = random.Random(seed)
    lq, le = cholesky(sq), cholesky(se)
    k = len(mean)
    cons = prod_ = 0
    for _ in range(draws):
        zq = [rng.gauss(0.0, 1.0) for _ in range(k)]
        ze = [rng.gauss(0.0, 1.0) for _ in range(k)]
        q = [
            mean[i] + math.fsum(lq[i][j] * zq[j] for j in range(i + 1))
            for i in range(k)
        ]
        y = [q[i] + math.fsum(le[i][j] * ze[j] for j in range(i + 1)) for i in range(k)]
        ok, acc = tolerance.contains(q), acceptance.contains(y)
        cons += acc and not ok
        prod_ += ok and not acc
    pc, pp = cons / draws, prod_ / draws
    return (
        pc,
        math.sqrt(pc * (1.0 - pc) / draws),
        pp,
        math.sqrt(pp * (1.0 - pp) / draws),
    )


def sorted_points(points: tuple[tuple[float, ...], ...]) -> list[tuple[float, ...]]:
    """Return points rounded to nine decimals in lexicographic order.

    Args:
        points: The points.

    Returns:
        The sorted, rounded points.

    References:
        [EQ-MEAS-CONF-102]. No mathematical equation is evaluated.

    """
    return sorted(tuple(round(v, 9) for v in p) for p in points)


class VertexAndInsetTests(unittest.TestCase):
    """The vertices of a bounded polyhedron and the inward move of its faces."""

    def test_cube_has_its_eight_corners(self) -> None:
        """The box [-1, 2] x [0, 1] x [3, 5] has the eight exact corners."""
        verts = polyhedron_vertices(Polyhedron.box([-1, 0, 3], [2, 1, 5]))
        expected = sorted_points(tuple(product((-1.0, 2.0), (0.0, 1.0), (3.0, 5.0))))
        self.assertEqual(sorted_points(verts), expected)

    def test_octahedron_with_a_redundant_face_has_six_vertices(self) -> None:
        """|x| + |y| + |z| <= 1 has six vertices; a slack face adds none."""
        signs = list(product((1.0, -1.0), repeat=3))
        rows = tuple(signs) + ((1.0, 0.0, 0.0),)
        region = Polyhedron(rows, (1.0,) * 8 + (5.0,))
        expected = sorted_points(
            (
                (1.0, 0, 0),
                (-1.0, 0, 0),
                (0, 1.0, 0),
                (0, -1.0, 0),
                (0, 0, 1.0),
                (0, 0, -1.0),
            )
        )
        self.assertEqual(sorted_points(polyhedron_vertices(region)), expected)

    def test_simplex_vertices_and_the_scalar_case(self) -> None:
        """A simplex has k + 1 vertices and an interval its two endpoints."""
        simplex = Polyhedron(
            ((-1.0, 0, 0), (0, -1.0, 0), (0, 0, -1.0), (1.0, 1.0, 1.0)),
            (0.0, 0.0, 0.0, 2.0),
        )
        self.assertEqual(
            sorted_points(polyhedron_vertices(simplex)),
            sorted_points(((0, 0, 0), (2.0, 0, 0), (0, 2.0, 0), (0, 0, 2.0))),
        )
        self.assertEqual(
            sorted_points(polyhedron_vertices(Polyhedron.box([3.0], [7.0]))),
            [(3.0,), (7.0,)],
        )

    def test_empty_and_unbounded_regions(self) -> None:
        """An empty polyhedron has no vertex and an unbounded one is refused."""
        empty = Polyhedron(
            ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)), (0.0, -1.0, 1.0, 1.0)
        )
        self.assertEqual(polyhedron_vertices(empty), ())
        for bad in (
            Polyhedron.box([0.0, -math.inf], [1.0, math.inf]),
            Polyhedron(((1.0, 0.0), (0.0, 1.0)), (1.0, 1.0)),
            Polyhedron(((1.0, 1.0), (-1.0, -1.0)), (1.0, 1.0)),
            Polyhedron.box([0.0], [math.inf]),
        ):
            with self.assertRaises(ValueError):
                polyhedron_vertices(bad)
        with self.assertRaises(ValueError):
            polyhedron_vertices(Polyhedron.box([0, 0, 0], [1, 1, 1]), max_subsets=10)

    def test_inset_triangle_reaches_its_incentre(self) -> None:
        """The 3-4-5 triangle has inradius 1 and incentre (1, 1)."""
        tri = Polyhedron(((0.0, -1.0), (-1.0, 0.0), (3.0, 4.0)), (0.0, 0.0, 12.0))
        inset = inset_polyhedron(tri, 1.0)
        (vertex,) = polyhedron_vertices(inset)
        self.assertLess(max(abs(vertex[0] - 1.0), abs(vertex[1] - 1.0)), 1e-9)
        self.assertEqual(polyhedron_vertices(inset_polyhedron(tri, 1.01)), ())
        widened = inset_polyhedron(tri, -0.5)
        for (a, b), (c, d) in zip(tri.normals, widened.normals, strict=True):
            self.assertEqual((a, b), (c, d))
        self.assertAlmostEqual(widened.offsets[2], 12.0 + 0.5 * 5.0, places=14)

    def test_inset_cube_moves_every_face_by_the_distance(self) -> None:
        """A cube inset by d has half width h - d and the oblique shift is exact."""
        cube = Polyhedron.box([-2.0, -3.0], [2.0, 3.0])
        verts = sorted_points(polyhedron_vertices(inset_polyhedron(cube, 0.5)))
        self.assertEqual(verts, sorted_points(tuple(product((-1.5, 1.5), (-2.5, 2.5)))))
        slanted = Polyhedron(((3.0, 4.0),), (10.0,))
        self.assertAlmostEqual(
            inset_polyhedron(slanted, 2.0).offsets[0], 0.0, places=14
        )
        with self.assertRaises(ValueError):
            inset_polyhedron(cube, math.inf)


LATTICE = {"lattice_points": 4093, "lattice_copies": 2}


class FixtureTests(unittest.TestCase):
    """The scalar case against the stored risks of FX-14-GLOBAL-RISK."""

    @classmethod
    def setUpClass(cls) -> None:
        """Find the four scalar guard bands once.

        References:
            [EQ-MEAS-CONF-101]. No mathematical equation of the registry is
            evaluated.

        """
        cls.tol = Polyhedron.box([8.0], [12.0])
        args = ([10.0], [[1.0]], [[0.0625]])
        kw = {"centre": [10.0], "parameter_tolerance": 1e-7, **LATTICE}
        quick = {**kw, "estimate_parameter_error": False}
        cls.w2u_factor = polyhedron_guard_band(cls.tol, *args, 0.0001946147747, **kw)
        cls.w2u_distance = polyhedron_guard_band(
            cls.tol, *args, 0.0001946147747, mode="distance", **kw
        )
        cls.neutral = polyhedron_guard_band(cls.tol, *args, 0.008006084834, **quick)
        cls.wide = polyhedron_guard_band(cls.tol, *args, 0.012, **quick)

    def test_fx_14_global_risk_guard_band_w_2u_both_ways(self) -> None:
        """FX-14-GLOBAL-RISK: the consumer's risk 0.0001946147747 needs w = 2u."""
        for got, expected in ((self.w2u_factor, 0.75), (self.w2u_distance, 0.5)):
            self.assertLess(abs(got.parameter - expected), 2e-5, msg=got.mode)
            # the producer's risk of the same acceptance interval [8.5, 11.5]
            self.assertLess(abs(got.producer_risk - 0.1003044463), 2e-6, msg=got.mode)
            self.assertLess(abs(got.risks.consumer_risk - 0.0001946147747), 1e-8)
            self.assertEqual(got.acceptance.dimension, 1)
        # a symmetric interval: the distance is h (1 - f) with h = 2
        self.assertLess(
            abs(self.w2u_distance.parameter - 2.0 * (1.0 - self.w2u_factor.parameter)),
            2e-5,
        )

    def test_fx_14_global_risk_no_guard_band_is_the_neutral_parameter(self) -> None:
        """FX-14-GLOBAL-RISK: the risk 0.008006084834 of [8, 12] is at f = 1."""
        self.assertLess(abs(self.neutral.parameter - 1.0), 1e-4)
        self.assertLess(abs(self.neutral.producer_risk - 0.01485088421), 2e-6)

    def test_a_target_above_the_neutral_risk_widens_the_region(self) -> None:
        """A consumer's risk above 0.008006 needs a factor above 1."""
        self.assertGreater(self.wide.parameter, 1.0)
        self.assertLess(self.wide.producer_risk, self.neutral.producer_risk)
        self.assertLess(abs(self.wide.risks.consumer_risk - 0.012), 1e-8)

    def test_slope_and_error_report_the_rule_at_the_root(self) -> None:
        """The slope has the sign of the monotonicity and the error is positive."""
        self.assertGreater(self.w2u_factor.slope, 0.0)
        self.assertLess(self.w2u_distance.slope, 0.0)
        for got in (self.w2u_factor, self.w2u_distance):
            self.assertEqual(got.consumer_risk_error, got.risks.error_consumer)
            self.assertAlmostEqual(
                got.parameter_error, got.consumer_risk_error / abs(got.slope), places=15
            )
            self.assertGreater(got.evaluations, 3)
        # a slope check by hand: the density of the reading at the edge of the
        # interval times its coverage gives the order of d R_C / d f
        self.assertLess(abs(self.w2u_factor.slope - 0.0041), 5e-4)


class PlaneTests(unittest.TestCase):
    """The roots in the plane, shared across tests."""

    mu = [0.3, 0.2]
    centre = [0.5, 0.5]
    target = 0.03

    @classmethod
    def setUpClass(cls) -> None:
        """Compute the plane guard band once.

        References:
            [EQ-MEAS-CONF-101]. No mathematical equation of the registry is
            evaluated.

        """
        cls.tol = polygon_region(QUAD)
        cls.band = polyhedron_guard_band(
            cls.tol,
            cls.mu,
            SQ2,
            SE2,
            cls.target,
            centre=cls.centre,
            parameter_tolerance=1e-7,
            **LATTICE,
        )

    def test_plane_equals_the_root_of_the_polygon_integrals(self) -> None:
        """At k = 2: the root equals that of region_global_risks within its error."""
        poly = ConvexPolygon(tuple(QUAD))

        def gap(s: float) -> float:
            """Return the consumer's risk of the scaled polygon minus the target.

            References:
                [EQ-MEAS-CONF-052]. No mathematical equation of the registry is
                evaluated here.

            """
            region = poly.scaled(s, tuple(self.centre))
            risk = region_global_risks(
                poly, region, self.mu, SQ2, SE2, order=8
            ).consumer_risk
            return risk - self.target

        near = self.band.parameter
        ref = brent_root(gap, near - 0.03, near + 0.03, tolerance=1e-7).root
        self.assertLess(self.band.parameter, 1.0)
        # the two rules differ by the error of the lattice rule at the root
        self.assertLess(
            abs(self.band.parameter - ref), 10.0 * self.band.parameter_error
        )
        self.assertLess(abs(self.band.parameter - ref), 3e-3)
        self.assertLess(abs(self.band.risks.consumer_risk - self.target), 1e-7)

    def test_monotone_risks_in_the_factor_and_the_distance(self) -> None:
        """The consumer's risk rises and the producer's falls as the region grows."""
        for mode, values in (
            ("factor", (0.5, 0.8, 1.1)),
            ("distance", (0.5, 0.0, -0.4)),
        ):
            previous = None
            for t in values:
                region = (
                    self.tol.scaled(t, self.centre)
                    if mode == "factor"
                    else inset_polyhedron(self.tol, t)
                )
                r = polyhedron_global_risks(
                    self.tol, region, self.mu, SQ2, SE2, **LATTICE
                )
                if previous is not None:
                    self.assertGreater(r.consumer_risk, previous.consumer_risk)
                    self.assertLess(r.producer_risk, previous.producer_risk)
                previous = r

    def test_simulated_consumer_risk_at_the_root(self) -> None:
        """A seeded simulation of 15,000 items agrees with the risks at the root."""
        got = self.band
        cons, se_c, prod, se_p = simulate_consumer(
            self.tol, got.acceptance, self.mu, SQ2, SE2, 15_000, 20261203
        )
        slack = 4.0 * got.consumer_risk_error
        self.assertLess(abs(cons - self.target), 4.0 * se_c + slack)
        self.assertLess(abs(got.producer_risk - prod), 4.0 * se_p + slack)
        self.assertEqual(got.centre, tuple(self.centre))
        self.assertEqual(got.mode, "factor")


def box_consumer(
    mu: list[float],
    sq: list[list[float]],
    se: list[list[float]],
    lower: list[float],
    upper: list[float],
    f: float,
) -> float:
    """Return the consumer's risk of the box scaled by f about 0 from box rules.

    Args:
        mu: Mean of the true values.
        sq: Covariance of the true values.
        se: Covariance of the errors.
        lower: Lower tolerance limits.
        upper: Upper tolerance limits.
        f: Factor of the acceptance box.

    Returns:
        ``P(y in A) - P(y in A, q in T)`` from ``normal_box_probability`` with
        the lattice rule on the vector ``(y, q)``.

    References:
        [EQ-MEAS-CONF-040]. No mathematical equation of the registry is
        evaluated here.

    """
    k = len(mu)
    sy = [[sq[i][j] + se[i][j] for j in range(k)] for i in range(k)]
    cov = [sy[i] + sq[i] for i in range(k)] + [sq[i] + sq[i] for i in range(k)]
    kw = {"max_evaluations": 1, "lattice_copies": 2}
    al, au = [f * v for v in lower], [f * v for v in upper]
    p_acc = normal_box_probability(mu, sy, al, au, **kw).value
    both = normal_box_probability(mu + mu, cov, al + lower, au + upper, **kw).value
    return p_acc - both


class BoxRootTests(unittest.TestCase):
    """For a box the root equals that of the box probabilities of the lot module."""

    def lot_consumer(
        self,
        model: LotModel,
        lower: list[float],
        upper: list[float],
        f: float,
    ) -> float:
        """Return the lot consumer's risk of the box scaled by f about 0.

        Args:
            model: The lot model.
            lower: Lower tolerance limits.
            upper: Upper tolerance limits.
            f: Factor of the acceptance box.

        Returns:
            ``consumer_risk`` of ``lot_global_risks`` with the lattice rule.

        References:
            [EQ-MEAS-CONF-041]. No mathematical equation of the registry is
            evaluated here.

        """
        return lot_global_risks(
            model,
            lower=lower,
            upper=upper,
            accept_lower=[f * v for v in lower],
            accept_upper=[f * v for v in upper],
            max_evaluations=1,
            lattice_copies=2,
        ).consumer_risk

    def test_box_in_two_components_equals_the_box_probability_search(self) -> None:
        """At k = 2: the same search on box probabilities gives the same factor."""
        lower, upper, mu, target = [-2.0, -2.5], [2.0, 2.5], [0.1, -0.1], 0.01
        got = polyhedron_guard_band(
            Polyhedron.box(lower, upper),
            mu,
            SQ2,
            SE2,
            target,
            centre=[0.0, 0.0],
            parameter_tolerance=1e-8,
            estimate_parameter_error=False,
            **LATTICE,
        )
        # a sign change of the box-probability risk within 1e-6 of the root
        # (the same lattice, so this checks the assembly of the vector)
        lo = box_consumer(mu, SQ2, SE2, lower, upper, got.parameter - 1e-6)
        hi = box_consumer(mu, SQ2, SE2, lower, upper, got.parameter + 1e-6)
        self.assertLess(lo, target)
        self.assertGreater(hi, target)
        self.assertLess(got.parameter, 1.0)
        # a value oracle by Gauss-Legendre quadrature over the rectangle
        rect = ConvexPolygon.rectangle
        f = got.parameter
        ref = region_global_risks(
            rect(lower[0], upper[0], lower[1], upper[1]),
            rect(f * lower[0], f * upper[0], f * lower[1], f * upper[1]),
            mu,
            SQ2,
            SE2,
            order=8,
        ).consumer_risk
        self.assertLess(abs(ref - target), 2e-4)

    def test_box_in_three_components_meets_the_box_probability_risk(self) -> None:
        """At k = 3: the box-probability risk at the root is the target."""
        lower, upper = [-2.0, -2.5, -2.0], [2.0, 2.5, 2.0]
        mu, target = [0.1, -0.1, 0.2], 0.01
        got = polyhedron_guard_band(
            Polyhedron.box(lower, upper),
            mu,
            SQ3,
            SE3,
            target,
            centre=[0.0, 0.0, 0.0],
            parameter_tolerance=1e-4,
            estimate_parameter_error=False,
            **LATTICE,
        )
        risk = box_consumer(mu, SQ3, SE3, lower, upper, got.parameter)
        self.assertLess(abs(risk - target), 2e-5)
        self.assertLess(got.parameter, 1.0)
        self.assertEqual(got.acceptance.dimension, 3)
        # lot_global_risks assembles the vector as (q, y), so its lattice
        # samples the same probability differently; its risk at the root
        # differs by the rule error (8e-5 observed at 2 copies)
        model = correlation_model(mu, SQ3, SE3)
        lot = self.lot_consumer(model, lower, upper, got.parameter)
        self.assertLess(abs(lot - target), 5e-4)
        self.assertTrue(math.isnan(got.slope) and math.isnan(got.parameter_error))


class SpecificGuardBandTests(unittest.TestCase):
    """The worst specific consumer's risk is attained at a vertex."""

    mu = [0.3, 0.2]
    centre = [0.5, 0.5]
    target = 0.05

    @classmethod
    def setUpClass(cls) -> None:
        """Find the guard band of the quadrilateral once.

        References:
            [EQ-MEAS-CONF-102]. No mathematical equation of the registry is
            evaluated.

        """
        cls.tol = polygon_region(QUAD)
        cls.plane = polyhedron_specific_guard_band(
            cls.tol,
            SE2,
            cls.target,
            prior_mean=cls.mu,
            prior_covariance=SQ2,
            centre=cls.centre,
            parameter_tolerance=1e-7,
            **LATTICE,
        )

    def test_scalar_case_equals_the_closed_form(self) -> None:
        """At k = 1: the root equals a Brent search on the closed-form endpoint risk."""
        s2 = 1.0 / (1.0 + 16.0)
        gain, shift = 16.0 / 17.0, 10.0 / 17.0

        def risk(half: float) -> float:
            """Return the specific consumer's risk at y = 10 + half."""
            m = gain * (10.0 + half) + shift
            sd = math.sqrt(s2)
            return 1.0 - (_PHI((12.0 - m) / sd) - _PHI((8.0 - m) / sd))

        target = 0.05
        ref = brent_root(
            lambda f: risk(2.0 * f) - target, 0.01, 1.0, tolerance=1e-13
        ).root
        tol = Polyhedron.box([8.0], [12.0])
        for mode in ("factor", "distance"):
            got = polyhedron_specific_guard_band(
                tol,
                [[0.0625]],
                target,
                prior_mean=[10.0],
                prior_covariance=[[1.0]],
                mode=mode,
                centre=[10.0],
                parameter_tolerance=1e-12,
            )
            expected = ref if mode == "factor" else 2.0 * (1.0 - ref)
            self.assertLess(abs(got.parameter - expected), 1e-9, msg=mode)
            self.assertLess(abs(got.boundary_risk - target), 1e-10)
            self.assertTrue(got.binding)
            self.assertEqual(len(got.vertices), 2)
            self.assertEqual(got.error_estimate, 0.0)

    def test_plane_equals_the_boundary_search_of_the_regions_module(self) -> None:
        """At k = 2: the vertex root equals the scale of guard_banded_region."""
        got = self.plane
        ref = guard_banded_region(
            ConvexPolygon(tuple(QUAD)),
            self.mu,
            SQ2,
            SE2,
            self.target,
            reference=tuple(self.centre),
        )
        self.assertTrue(got.binding)
        self.assertLess(abs(got.parameter - ref.scale), 1e-4)
        # the worst boundary point of the other module is the vertex found here
        self.assertLess(
            max(
                abs(a - b)
                for a, b in zip(got.worst_vertex, ref.worst_point, strict=True)
            ),
            1e-3,
        )
        self.assertLess(abs(got.boundary_risk - self.target), 1e-6)
        self.assertEqual(len(got.vertices), 4)

    def test_no_boundary_point_has_a_larger_risk_than_a_vertex(self) -> None:
        """Seeded points on the edges of the guard band never exceed the vertex risk."""
        rng = random.Random(20261203)
        verts = self.plane.vertices
        worst = 0.0
        for _ in range(10):
            i = rng.randrange(4)
            a, b = verts[i], verts[(i + 1) % 4]
            u = rng.random()
            y = tuple(a[j] + u * (b[j] - a[j]) for j in range(2))
            worst = max(
                worst,
                polyhedron_specific_risk(
                    y,
                    self.tol,
                    SE2,
                    prior_mean=self.mu,
                    prior_covariance=SQ2,
                    **LATTICE,
                ).consumer_risk,
            )
        self.assertLessEqual(worst, self.plane.boundary_risk + 1e-7)
        # the largest sampled risk is close to the vertex risk: the edge is
        # not far from its worst end
        self.assertGreater(worst, 0.5 * self.plane.boundary_risk)

    def test_tetrahedron_in_three_components_has_its_worst_risk_at_a_vertex(
        self,
    ) -> None:
        """At k = 3: seeded points of a simplex are less risky than its vertices."""
        tol = Polyhedron(
            ((-1.0, 0, 0), (0, -1.0, 0), (0, 0, -1.0), (1.0, 1.0, 1.0)),
            (3.0, 3.0, 3.0, 6.0),
        )
        sq = [[2.0, 0.3, 0.0], [0.3, 2.0, 0.2], [0.0, 0.2, 2.0]]
        se = [[0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]]
        mu = [1.0, 1.0, 1.0]
        verts = polyhedron_vertices(tol)
        self.assertEqual(len(verts), 4)
        kw = {"prior_mean": mu, "prior_covariance": sq, **LATTICE}
        top = max(
            polyhedron_specific_risk(v, tol, se, **kw).consumer_risk for v in verts
        )
        rng = random.Random(7)
        for trial in range(6):
            # points on edges (two vertices) and on faces (three vertices)
            size = 2 + trial % 2
            chosen = rng.sample(range(4), size)
            w = [rng.random() + 0.05 for _ in chosen]
            total = sum(w)
            y = tuple(
                math.fsum(wi * verts[i][j] for wi, i in zip(w, chosen, strict=True))
                / total
                for j in range(3)
            )
            risk = polyhedron_specific_risk(y, tol, se, **kw).consumer_risk
            self.assertLessEqual(risk, top + 1e-5)
        # the vertex risks are well apart from the interior ones: the claim is
        # not met by a constant function
        centre = tuple(math.fsum(v[j] for v in verts) / 4.0 for j in range(3))
        inner = polyhedron_specific_risk(centre, tol, se, **kw).consumer_risk
        self.assertLess(inner, 0.5 * top)

    def test_not_binding_distance_and_validation(self) -> None:
        """A met target is returned unchanged; an unattainable one is refused."""
        tol = Polyhedron.box([8.0], [12.0])
        loose = polyhedron_specific_guard_band(
            tol,
            [[0.0625]],
            0.9,
            prior_mean=[10.0],
            prior_covariance=[[1.0]],
        )
        self.assertFalse(loose.binding)
        self.assertEqual(loose.parameter, 1.0)
        self.assertEqual(loose.acceptance, tol)
        with self.assertRaises(ValueError):
            # the risk at the centre of [8, 12] is already above this target
            polyhedron_specific_guard_band(
                tol, [[0.0625]], 1e-30, prior_mean=[10.0], prior_covariance=[[1.0]]
            )
        with self.assertRaises(ValueError):
            polyhedron_specific_guard_band(
                tol,
                [[0.0625]],
                1e-30,
                prior_mean=[10.0],
                prior_covariance=[[1.0]],
                mode="distance",
            )


class ReviewTests(unittest.TestCase):
    """Small roots, units, tolerances of the vertices and refusals."""

    def test_small_factor_root_keeps_its_slope_step_positive(self) -> None:
        """A root below 1e-3 gives a finite slope instead of an error."""
        got = polyhedron_guard_band(
            Polyhedron.box([-1.0], [1.0]),
            [0.9],
            [[1.0]],
            [[1.0]],
            1e-4,
            centre=[0.0],
            **LATTICE,
        )
        self.assertLess(got.parameter, 1e-3)
        self.assertGreater(got.parameter, 0.0)
        self.assertGreater(got.slope, 0.0)
        self.assertTrue(math.isfinite(got.parameter_error))

    def test_distance_does_not_depend_on_the_units(self) -> None:
        """The same problem in metres and micrometres gives proportional distances."""
        out = []
        for scale in (1.0, 1e-6):
            tol = Polyhedron.box([-10.0 * scale], [10.0 * scale])
            sd = 2.5 * scale
            glob = polyhedron_guard_band(
                tol,
                [0.0],
                [[(4.0 * scale) ** 2]],
                [[sd * sd]],
                0.001,
                mode="distance",
                **LATTICE,
            )
            spec = polyhedron_specific_guard_band(
                tol, [[sd * sd]], 0.05, mode="distance", **LATTICE
            )
            out.append((glob.parameter / scale, spec.parameter / scale))
        self.assertAlmostEqual(out[0][0], out[1][0], delta=1e-6 * abs(out[0][0]))
        self.assertAlmostEqual(out[0][1], out[1][1], delta=1e-6 * abs(out[0][1]))

    def test_vertex_tolerance_is_relative_to_the_region(self) -> None:
        """A tiny triangle with a cut corner far from the origin has 4 vertices."""
        for shift in (0.0, 1e4):
            leg = 1e-3
            region = Polyhedron(
                (
                    (-1.0, 0.0),
                    (0.0, -1.0),
                    (1.0, 1.0),
                    (1.0, 0.0),
                ),
                (-shift, -shift, 2.0 * shift + leg, shift + leg - 1e-6),
            )
            verts = polyhedron_vertices(region)
            self.assertEqual(len(verts), 4)
            for v in verts:
                self.assertTrue(
                    all(
                        math.fsum(a * c for a, c in zip(row, v, strict=True))
                        <= b + 1e-9 * leg + 1e-10
                        for row, b in zip(region.normals, region.offsets, strict=True)
                    )
                )

    def test_negative_distance_is_the_inset_of_the_faces_as_given(self) -> None:
        """A redundant face that touches the square cuts the widened region."""
        plain = Polyhedron.box([0.0, 0.0], [1.0, 1.0])
        extra = Polyhedron(plain.normals + ((1.0, 1.0),), plain.offsets + (2.0,))
        self.assertEqual(len(polyhedron_vertices(inset_polyhedron(plain, -0.2))), 4)
        self.assertEqual(len(polyhedron_vertices(inset_polyhedron(extra, -0.2))), 5)
        for d in (0.0, 0.1):
            self.assertEqual(
                sorted_points(polyhedron_vertices(inset_polyhedron(plain, d))),
                sorted_points(polyhedron_vertices(inset_polyhedron(extra, d))),
            )

    def test_centre_must_be_strictly_inside_and_unreachable_targets_stop_early(
        self,
    ) -> None:
        """A centre on the boundary and a target below the centre risk are refused."""
        tol = Polyhedron.box([8.0], [12.0])
        with self.assertRaises(ValueError):
            polyhedron_guard_band(
                tol, [10.0], [[1.0]], [[0.0625]], 0.01, centre=[12.0], **LATTICE
            )
        with self.assertRaises(ValueError):
            polyhedron_specific_guard_band(
                tol, [[0.0625]], 0.1, centre=[12.0], **LATTICE
            )
        with self.assertRaises(ValueError):
            # the flat-prior risk at the centre of [8, 12] is far above this
            polyhedron_specific_guard_band(
                Polyhedron.box([-1.0, -1.0], [1.0, 1.0]),
                [[4.0, 0.0], [0.0, 4.0]],
                1e-6,
                **LATTICE,
            )

    def test_specific_distance_with_a_flat_prior_in_the_plane(self) -> None:
        """A triangle, flat prior, target 0.2: the distance 0.468288763 (quadrature)."""
        tri = polygon_region([(-2.0, -1.5), (2.5, -1.0), (0.0, 2.5)])
        se = [[0.15, -0.03], [-0.03, 0.1]]
        got = polyhedron_specific_guard_band(
            tri, se, 0.2, mode="distance", parameter_tolerance=1e-7, **LATTICE
        )
        # the stored value comes from an independent Gauss-Legendre quadrature
        # of the posterior probability with an own polygon inset (order 32)
        self.assertLess(abs(got.parameter - 0.468288763), 1e-5)
        self.assertLess(abs(got.worst_vertex[0] + 1.196196), 1e-4)
        self.assertLess(abs(got.worst_vertex[1] + 0.939518), 1e-4)
        self.assertEqual(len(got.vertices), 3)


class ValidationTests(unittest.TestCase):
    """Invalid inputs are refused."""

    def test_invalid_inputs(self) -> None:
        """Bad targets, modes, centres, dimensions and rules raise ValueError."""
        tol = Polyhedron.box([8.0], [12.0])
        args = ([10.0], [[1.0]], [[0.0625]])
        with self.assertRaises(ValueError):
            polyhedron_guard_band(tol, *args, 0.0)
        with self.assertRaises(ValueError):
            polyhedron_guard_band(tol, *args, math.nan)
        with self.assertRaises(ValueError):
            # the risk 1 - P(conform) of accepting everything is about 0.0455
            polyhedron_guard_band(tol, *args, 0.5)
        with self.assertRaises(ValueError):
            polyhedron_guard_band(tol, *args, 0.01, mode="radius")
        with self.assertRaises(ValueError):
            polyhedron_guard_band(tol, *args, 0.01, centre=[20.0])
        with self.assertRaises(ValueError):
            polyhedron_guard_band(
                tol, *args, 0.01, base_acceptance=Polyhedron.box([0, 0], [1, 1])
            )
        with self.assertRaises(ValueError):
            polyhedron_guard_band(tol, *args, 0.01, lattice_copies=1)
        with self.assertRaises(ValueError):
            polyhedron_specific_guard_band(
                tol,
                [[0.0625]],
                0.1,
                centre=[20.0],
                prior_mean=[10.0],
                prior_covariance=[[1.0]],
            )
        with self.assertRaises(ValueError):
            polyhedron_specific_guard_band(
                Polyhedron.box([0.0], [math.inf]), [[0.0625]], 0.1
            )
        with self.assertRaises(ValueError):
            polyhedron_specific_guard_band(tol, [[0.0625]], 0.1, lattice_points=100)


if __name__ == "__main__":
    unittest.main()
