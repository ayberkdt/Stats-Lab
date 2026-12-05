"""Tests for the risks of a vector measurand with polyhedral regions.

The stored values come from the fixture ``FX-14-GLOBAL-RISK`` of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``: process N(10, 1),
tolerance [8, 12], measurement standard uncertainty 0.25, acceptance [8.5, 11.5]). The
risks of a polyhedron in three components have no stored value: each is checked against
a formula recomputed here by another route (rectangle probabilities of
``uncertis.engineering.risk.normal_box_probability`` for boxes, the polygon integrals of
``uncertis.engineering.risk.region_global_risks`` for two components, the orthant
formula of a trivariate normal law (classical, not read), exact products for a rotated
cube under isotropic laws, and a seeded simulation within four standard errors), never
used as an expected value.

References:
    [EQ-MEAS-CONF-080], [EQ-MEAS-CONF-081], [EQ-MEAS-CONF-082],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    ConvexPolygon,
    Polyhedron,
    global_conformity_risks,
    normal_box_probability,
    polyhedron_global_risks,
    polyhedron_probability,
    polyhedron_specific_risk,
    region_global_risks,
    region_specific_risk,
)

_PHI = NormalDist().cdf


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


def rotation(a: float, b: float, c: float) -> list[list[float]]:
    """Return a rotation of ``R^3`` as a product of three plane rotations.

    Args:
        a: Angle in the (1, 2) plane.
        b: Angle in the (1, 3) plane.
        c: Angle in the (2, 3) plane.

    Returns:
        An orthogonal matrix with unit rows.

    References:
        [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
        evaluated.

    """

    def plane(i: int, j: int, t: float) -> list[list[float]]:
        """Return the rotation by ``t`` in the plane of axes ``i`` and ``j``.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        m = [[1.0 if r == s else 0.0 for s in range(3)] for r in range(3)]
        m[i][i] = m[j][j] = math.cos(t)
        m[i][j], m[j][i] = -math.sin(t), math.sin(t)
        return m

    def mul(x: list[list[float]], y: list[list[float]]) -> list[list[float]]:
        """Return the matrix product.

        References:
            [EQ-MEAS-CONF-080]. No mathematical equation is evaluated.

        """
        return [
            [sum(x[i][t] * y[t][j] for t in range(3)) for j in range(3)]
            for i in range(3)
        ]

    return mul(mul(plane(0, 1, a), plane(0, 2, b)), plane(1, 2, c))


def rotated_cube(
    q: list[list[float]], centre: list[float], half: list[float]
) -> Polyhedron:
    """Return the cube ``|q_i . (x - centre)| <= half_i`` as a polyhedron.

    Args:
        q: Orthogonal matrix whose rows are the face normals.
        centre: Centre of the cube.
        half: Half widths along the rows of ``q``.

    Returns:
        The polyhedron with six faces.

    References:
        [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
        evaluated.

    """
    rows, offs = [], []
    for row, h in zip(q, half, strict=True):
        qc = sum(r * c for r, c in zip(row, centre, strict=True))
        rows.append(tuple(row))
        offs.append(qc + h)
        rows.append(tuple(-r for r in row))
        offs.append(-qc + h)
    return Polyhedron(tuple(rows), tuple(offs))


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


def simulate(
    tolerance: Polyhedron,
    acceptance: Polyhedron,
    mean: list[float],
    sq: list[list[float]],
    se: list[list[float]],
    draws: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Simulate items and return estimates with their standard errors.

    Args:
        tolerance: Tolerance polyhedron.
        acceptance: Acceptance polyhedron.
        mean: Mean of the true values.
        sq: Covariance of the true values.
        se: Covariance of the errors.
        draws: Number of items.
        seed: Seed of the generator.

    Returns:
        For ``accept``, ``conform``, ``consumer`` and ``producer`` the
        frequency and its standard error.

    References:
        [EQ-MEAS-CONF-082]. No mathematical equation of the registry is
        evaluated.

    """
    rng = random.Random(seed)
    lq, le = cholesky(sq), cholesky(se)
    k = len(mean)
    counts = {"accept": 0, "conform": 0, "consumer": 0, "producer": 0}
    for _ in range(draws):
        zq = [rng.gauss(0.0, 1.0) for _ in range(k)]
        ze = [rng.gauss(0.0, 1.0) for _ in range(k)]
        q = [mean[i] + sum(lq[i][j] * zq[j] for j in range(i + 1)) for i in range(k)]
        y = [q[i] + sum(le[i][j] * ze[j] for j in range(i + 1)) for i in range(k)]
        ok, acc = tolerance.contains(q), acceptance.contains(y)
        counts["accept"] += acc
        counts["conform"] += ok
        counts["consumer"] += acc and not ok
        counts["producer"] += ok and not acc
    out = {}
    for key, c in counts.items():
        p = c / draws
        out[key] = (p, math.sqrt(max(p * (1.0 - p), 1e-12) / draws))
    return out


SQ3 = [[1.0, 0.3, 0.2], [0.3, 1.5, 0.1], [0.2, 0.1, 0.8]]
SE3 = [[0.2, 0.05, 0.0], [0.05, 0.1, 0.02], [0.0, 0.02, 0.15]]
SQ2 = [[1.0, 0.4], [0.4, 1.2]]
SE2 = [[0.2, 0.05], [0.05, 0.1]]


def polygon_region(vertices: list[tuple[float, float]]) -> Polyhedron:
    """Return a counterclockwise convex polygon as a polyhedron.

    Args:
        vertices: Vertices in counterclockwise order.

    Returns:
        The polyhedron with one face per edge.

    References:
        [EQ-MEAS-CONF-080]. No mathematical equation of the registry is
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


class PolyhedronConstructionTests(unittest.TestCase):
    """The polyhedron value type."""

    def test_box_contains_and_infinite_limits(self) -> None:
        """A box has two faces per finite limit and an open end adds none."""
        box = Polyhedron.box([0.0, -math.inf, 1.0], [2.0, 3.0, math.inf])
        self.assertEqual(len(box.normals), 4)
        self.assertEqual(box.dimension, 3)
        self.assertTrue(box.contains([1.0, -50.0, 5.0]))
        self.assertFalse(box.contains([1.0, 4.0, 5.0]))
        self.assertFalse(box.contains([1.0, 0.0, 0.5]))

    def test_scaled_about_a_point(self) -> None:
        """Scaling maps the vertices of a square about its centre."""
        sq = Polyhedron.box([-1.0, -1.0], [1.0, 1.0]).scaled(0.5, [0.0, 0.0])
        self.assertTrue(sq.contains([0.5, -0.5]))
        self.assertFalse(sq.contains([0.51, 0.0]))
        off = Polyhedron.box([0.0, 0.0], [2.0, 2.0]).scaled(2.0, [0.0, 0.0])
        self.assertTrue(off.contains([3.99, 3.99]))
        self.assertFalse(off.contains([4.01, 1.0]))

    def test_invalid_inputs(self) -> None:
        """Bad shapes and values raise ``ValueError``."""
        with self.assertRaises(ValueError):
            Polyhedron((), ())
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, 0.0), (0.0, 0.0)), (1.0, 1.0))
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, 0.0), (1.0,)), (1.0, 1.0))
        with self.assertRaises(ValueError):
            Polyhedron(((1.0, 0.0),), (1.0, 2.0))
        with self.assertRaises(ValueError):
            Polyhedron.box([1.0], [0.0])
        box = Polyhedron.box([0.0, 0.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            box.scaled(0.0, [0.0, 0.0])
        with self.assertRaises(ValueError):
            polyhedron_probability(
                box, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], lattice_points=7
            )
        with self.assertRaises(ValueError):
            polyhedron_probability(box, [0.0], [[1.0]])
        with self.assertRaises(ValueError):
            polyhedron_probability(
                box, [0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]], lattice_copies=4
            )
        with self.assertRaises(ValueError):
            polyhedron_global_risks(
                box,
                Polyhedron.box([0.0], [1.0]),
                [0.0, 0.0],
                [[1.0, 0.0], [0.0, 1.0]],
                [[1.0, 0.0], [0.0, 1.0]],
            )
        with self.assertRaises(ValueError):
            polyhedron_specific_risk(
                [0.0, 0.0],
                box,
                [[1.0, 0.0], [0.0, 1.0]],
                prior_mean=[0.0, 0.0],
            )


class PolyhedronProbabilityTests(unittest.TestCase):
    """The probability of a polyhedron under a normal law."""

    def test_k1_is_a_difference_of_distribution_functions(self) -> None:
        """One component is exact."""
        got = polyhedron_probability(Polyhedron.box([8.0], [12.0]), [10.0], [[1.0]])
        self.assertEqual(got.method, "closed form")
        self.assertAlmostEqual(got.value, _PHI(2.0) - _PHI(-2.0), places=15)

    def test_box_equals_rectangle_probability_k3(self) -> None:
        """A box in three components equals the tensor rule of the box module."""
        lower, upper = [-1.0, -2.0, -1.5], [2.0, 1.5, 1.0]
        ref = normal_box_probability([0.0] * 3, SQ3, lower, upper).value
        got = polyhedron_probability(Polyhedron.box(lower, upper), [0.0] * 3, SQ3)
        self.assertLess(abs(got.value - ref), 5.0 * got.error_estimate + 1e-9)
        self.assertLess(got.error_estimate, 1e-6)

    def test_box_with_open_ends_k4(self) -> None:
        """A box with open ends in four components equals the box module."""
        s = [
            [1.0, 0.4, 0.1, 0.0],
            [0.4, 1.2, 0.3, 0.1],
            [0.1, 0.3, 0.9, 0.2],
            [0.0, 0.1, 0.2, 1.1],
        ]
        lower, upper = [-1.0, -math.inf, -0.5, -1.0], [1.5, 0.8, math.inf, 2.0]
        ref = normal_box_probability([0.2, 0.0, 0.1, -0.1], s, lower, upper).value
        got = polyhedron_probability(
            Polyhedron.box(lower, upper), [0.2, 0.0, 0.1, -0.1], s
        )
        self.assertLess(abs(got.value - ref), 5.0 * got.error_estimate + 1e-9)

    def test_polygon_equals_polygon_integral_k2(self) -> None:
        """Two components: a convex polygon equals the module of the plane."""
        verts = [(-1.0, -1.0), (2.0, -0.5), (1.5, 2.0), (-0.5, 1.5)]
        ref = region_global_risks(
            ConvexPolygon(tuple(verts)),
            ConvexPolygon(tuple(verts)),
            [0.3, 0.2],
            SQ2,
            SE2,
        )
        got = polyhedron_probability(polygon_region(verts), [0.3, 0.2], SQ2)
        self.assertLess(abs(got.value - ref.probability_conform), 1e-8)

    def test_orthant_of_trivariate_normal(self) -> None:
        """The orthant probability equals 1/8 + sum asin(rho_ij) / (4 pi).

        The formula is classical and was not read; the check is independent
        of the lattice rule.
        """
        cov = [[1.0, 0.5, -0.3], [0.5, 2.0, 0.4], [-0.3, 0.4, 1.5]]
        sd = [math.sqrt(cov[i][i]) for i in range(3)]
        rho = [(0, 1), (0, 2), (1, 2)]
        exact = 0.125 + sum(math.asin(cov[i][j] / (sd[i] * sd[j])) for i, j in rho) / (
            4.0 * math.pi
        )
        region = Polyhedron(
            ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)), (0.0, 0.0, 0.0)
        )
        got = polyhedron_probability(region, [0.0] * 3, cov)
        self.assertLess(abs(got.value - exact), 5.0 * got.error_estimate + 1e-9)

    def test_rotated_cube_isotropic_exact(self) -> None:
        """A rotated cube under an isotropic law is a product of intervals."""
        q = rotation(0.7, 0.4, 1.1)
        centre, half, mean, sd = (
            [0.4, -0.2, 0.3],
            [1.3, 0.8, 1.7],
            [0.1, 0.2, -0.1],
            0.9,
        )
        cube = rotated_cube(q, centre, half)
        cov = [[sd * sd if i == j else 0.0 for j in range(3)] for i in range(3)]
        exact = 1.0
        for row, h in zip(q, half, strict=True):
            d = sum(r * (c - m) for r, c, m in zip(row, centre, mean, strict=True))
            exact *= _PHI((d + h) / sd) - _PHI((d - h) / sd)
        got = polyhedron_probability(cube, mean, cov)
        self.assertLess(abs(got.value - exact), 5.0 * got.error_estimate + 1e-9)

    def test_half_space_and_slab_with_redundant_faces(self) -> None:
        """Half spaces and a slab with repeated faces have exact probabilities."""
        cov = [[1.0, 0.4, 0.2], [0.4, 1.3, 0.1], [0.2, 0.1, 0.7]]
        a = (1.0, -1.0, 0.5)
        var = sum(a[i] * cov[i][j] * a[j] for i in range(3) for j in range(3))
        half = Polyhedron((a,), (0.0,))
        got = polyhedron_probability(half, [0.0] * 3, cov)
        self.assertLess(abs(got.value - 0.5), 5.0 * got.error_estimate + 1e-9)
        slab = Polyhedron(
            (a, tuple(-v for v in a), tuple(2 * v for v in a), (0.0, 0.0, 1.0)),
            (1.0, 0.5, 2.0, 40.0),
        )
        want = _PHI(1.0 / math.sqrt(var)) - _PHI(-0.5 / math.sqrt(var))
        got2 = polyhedron_probability(slab, [0.0] * 3, cov)
        self.assertLess(abs(got2.value - want), 5.0 * got2.error_estimate + 1e-9)

    def test_empty_polyhedron_has_probability_zero(self) -> None:
        """Contradictory faces give probability zero."""
        empty = Polyhedron(((1.0, 1.0, 1.0), (-1.0, -1.0, -1.0)), (-1.0, -1.0))
        got = polyhedron_probability(
            empty,
            [0.0] * 3,
            [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)],
        )
        self.assertEqual(got.value, 0.0)

    def test_simulation_general_polyhedron(self) -> None:
        """Seven oblique faces in three components agree with a simulation."""
        rows = (
            (1.0, 1.0, 1.0),
            (1.0, -1.0, 0.0),
            (-1.0, 0.5, 0.0),
            (0.0, -1.0, -1.0),
            (0.3, 0.0, -1.0),
            (-1.0, -1.0, 1.0),
            (0.2, 0.9, 0.4),
        )
        region = Polyhedron(rows, (3.0, 2.0, 2.0, 2.5, 1.5, 2.0, 3.0))
        mean = [0.1, 0.0, 0.1]
        got = polyhedron_probability(region, mean, SQ3)
        rng = random.Random(20261203)
        low = cholesky(SQ3)
        draws, hits = 20_000, 0
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(3)]
            x = [
                mean[i] + sum(low[i][j] * z[j] for j in range(i + 1)) for i in range(3)
            ]
            hits += region.contains(x)
        p = hits / draws
        se = math.sqrt(p * (1.0 - p) / draws)
        self.assertLess(abs(got.value - p), 4.0 * se)


class PolyhedronSpecificRiskTests(unittest.TestCase):
    """The specific risks of a reading."""

    def test_k2_equals_polygon_module(self) -> None:
        """Two components: the conformance probability equals the polygon one."""
        verts = [(-1.0, -1.0), (2.0, -0.5), (1.5, 2.0), (-0.5, 1.5)]
        kwargs = {"prior_mean": [0.3, 0.2], "prior_covariance": SQ2}
        ref = region_specific_risk(
            [0.4, 0.9], ConvexPolygon(tuple(verts)), SE2, **kwargs
        )
        got = polyhedron_specific_risk([0.4, 0.9], polygon_region(verts), SE2, **kwargs)
        self.assertLess(
            abs(got.conformance_probability - ref.conform_probability), 1e-7
        )
        self.assertAlmostEqual(got.consumer_risk + got.producer_risk, 1.0, places=15)
        for a, b in zip(got.posterior_mean, ref.posterior_mean, strict=True):
            self.assertAlmostEqual(a, b, places=12)

    def test_rotated_cube_flat_prior_exact(self) -> None:
        """Flat prior and isotropic error: a rotated cube is a product."""
        q = rotation(0.3, 1.2, 0.5)
        centre, half, y, u = [0.0, 0.5, -0.5], [1.0, 1.4, 0.9], [0.2, 0.7, -0.9], 0.6
        cube = rotated_cube(q, centre, half)
        se = [[u * u if i == j else 0.0 for j in range(3)] for i in range(3)]
        exact = 1.0
        for row, h in zip(q, half, strict=True):
            d = sum(r * (c - v) for r, c, v in zip(row, centre, y, strict=True))
            exact *= _PHI((d + h) / u) - _PHI((d - h) / u)
        accept = Polyhedron.box([-1.0] * 3, [1.0] * 3)
        got = polyhedron_specific_risk(y, cube, se, acceptance=accept)
        self.assertLess(
            abs(got.conformance_probability - exact), 5.0 * got.error_estimate + 1e-9
        )
        self.assertTrue(got.accepted)
        self.assertEqual(got.posterior_mean, tuple(y))

    def test_prior_posterior_matches_simulation(self) -> None:
        """With a prior the conformance probability agrees with a simulation."""
        rows = ((1.0, 1.0, 0.0), (-1.0, 0.0, 1.0), (0.0, -1.0, -1.0), (0.5, 0.5, 0.5))
        region = Polyhedron(rows, (2.0, 1.5, 1.8, 1.4))
        mean = [0.1, -0.1, 0.2]
        y = [0.3, 0.2, -0.2]
        got = polyhedron_specific_risk(
            y, region, SE3, prior_mean=mean, prior_covariance=SQ3
        )
        rng = random.Random(7)
        low = cholesky([list(r) for r in got.posterior_covariance])
        draws, hits = 20_000, 0
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(3)]
            x = [
                got.posterior_mean[i] + sum(low[i][j] * z[j] for j in range(i + 1))
                for i in range(3)
            ]
            hits += region.contains(x)
        p = hits / draws
        se = math.sqrt(p * (1.0 - p) / draws)
        self.assertLess(abs(got.conformance_probability - p), 4.0 * se)


class PolyhedronGlobalRiskTests(unittest.TestCase):
    """The global risks of a polyhedral acceptance region."""

    def test_fx_14_global_risk_stored_values_k1(self) -> None:
        """FX-14-GLOBAL-RISK: risks without and with the guard band w = 2u."""
        tol = Polyhedron.box([8.0], [12.0])
        cases = (
            (
                Polyhedron.box([8.0], [12.0]),
                {
                    "consumer_risk": "0.008006084834",
                    "producer_risk": "0.01485088421",
                    "conditional_consumer_risk": "0.008448312275",
                },
            ),
            (
                Polyhedron.box([8.5], [11.5]),
                {
                    "consumer_risk": "0.0001946147747",
                    "producer_risk": "0.1003044463",
                },
            ),
        )
        for acc, stored in cases:
            got = polyhedron_global_risks(
                tol,
                acc,
                [10.0],
                [[1.0]],
                [[0.0625]],
                lattice_points=16381,
                lattice_copies=4,
            )
            for name, text in stored.items():
                # The joint probability is a one-dimensional lattice sum: it
                # reproduces the stored digits to the lattice error, 1e-9.
                self.assertLess(abs(getattr(got, name) - float(text)), 1e-9, msg=name)
        self.assertLess(half_unit("0.1003044463"), 1e-9)

    def test_k1_equals_scalar_global_risks(self) -> None:
        """One component: the risks are those of the scalar module."""
        cases = (
            (0.3, 0.8, 0.4, -1.0, 1.4, -0.7, 1.9),
            (5.0, 2.0, 1.1, 1.0, 6.0, 1.5, 6.5),
        )
        for mu, sp, um, lo, hi, alo, ahi in cases:
            ref = global_conformity_risks(
                mu, sp, um, lower=lo, upper=hi, accept_lower=alo, accept_upper=ahi
            )
            got = polyhedron_global_risks(
                Polyhedron.box([lo], [hi]),
                Polyhedron.box([alo], [ahi]),
                [mu],
                [[sp * sp]],
                [[um * um]],
                lattice_copies=4,
            )
            self.assertAlmostEqual(
                got.probability_accept, ref.probability_accept, places=14
            )
            self.assertLess(abs(got.consumer_risk - ref.consumer_risk), 1e-7)
            self.assertLess(abs(got.producer_risk - ref.producer_risk), 1e-7)

    def test_k2_equals_polygon_module(self) -> None:
        """Two components: a convex polygon equals the module of the plane."""
        tv = [(-1.0, -1.0), (2.0, -0.5), (1.5, 2.0), (-0.5, 1.5)]
        av = [(-0.8, -0.8), (1.8, -0.3), (1.3, 1.8), (-0.3, 1.3)]
        ref = region_global_risks(
            ConvexPolygon(tuple(tv)), ConvexPolygon(tuple(av)), [0.3, 0.2], SQ2, SE2
        )
        got = polyhedron_global_risks(
            polygon_region(tv),
            polygon_region(av),
            [0.3, 0.2],
            SQ2,
            SE2,
        )
        self.assertLess(abs(got.probability_accept - ref.probability_accept), 1e-8)
        self.assertLess(abs(got.probability_conform - ref.probability_conform), 1e-8)
        self.assertLess(abs(got.consumer_risk - ref.consumer_risk), 5e-5)
        self.assertLess(abs(got.producer_risk - ref.producer_risk), 5e-5)
        self.assertLess(abs(got.accept_and_conform - ref.accept_and_conform), 5e-5)

    def test_box_equals_rectangle_probabilities_k3(self) -> None:
        """A box acceptance and tolerance in three components equals the box rule."""
        tl, tu = [-2.0, -2.5, -2.0], [2.0, 2.5, 2.0]
        al, au = [-1.6, -2.0, -1.7], [1.7, 2.1, 1.6]
        mu = [0.1, -0.1, 0.2]
        sy = [[SQ3[i][j] + SE3[i][j] for j in range(3)] for i in range(3)]
        cov = [sy[i] + [SQ3[i][j] for j in range(3)] for i in range(3)] + [
            SQ3[i] + SQ3[i] for i in range(3)
        ]
        # the tensor rule of the box module is not accurate in six dimensions
        # (its own error estimate is about 1e-2), so its lattice rule is used;
        # it is the same lattice, so this checks the assembly of the six-vector
        # (the exact products of the rotated cubes check the rule itself)
        ref = normal_box_probability(mu + mu, cov, al + tl, au + tu, max_evaluations=1)
        both = ref.value
        p_acc = normal_box_probability(mu, sy, al, au).value
        p_conf = normal_box_probability(mu, SQ3, tl, tu).value
        got = polyhedron_global_risks(
            Polyhedron.box(tl, tu),
            Polyhedron.box(al, au),
            mu,
            SQ3,
            SE3,
        )
        self.assertLess(abs(got.probability_accept - p_acc), 5e-5)
        self.assertLess(abs(got.probability_conform - p_conf), 5e-5)
        tol = 5.0 * math.hypot(got.error_joint, ref.error_estimate) + 1e-6
        self.assertLess(abs(got.accept_and_conform - both), tol)
        self.assertLess(abs(got.consumer_risk - (p_acc - both)), 2.0 * tol)
        self.assertLess(abs(got.producer_risk - (p_conf - both)), 2.0 * tol)

    def test_rotated_cubes_isotropic_equal_product_of_scalar_risks(self) -> None:
        """A rotated cube under isotropic laws has independent coordinates."""
        q = rotation(0.7, 0.4, 1.1)
        sp, um, mean = 1.1, 0.35, [0.2, -0.3, 0.1]
        ct, ht = [0.1, 0.0, -0.1], [2.0, 2.4, 1.8]
        ca, ha = [0.1, 0.0, -0.1], [1.6, 2.1, 1.3]
        tol, acc = rotated_cube(q, ct, ht), rotated_cube(q, ca, ha)
        sq = [[sp * sp if i == j else 0.0 for j in range(3)] for i in range(3)]
        se = [[um * um if i == j else 0.0 for j in range(3)] for i in range(3)]
        p_acc = p_conf = both = 1.0
        for row, h1, h2 in zip(q, ht, ha, strict=True):
            m = sum(r * v for r, v in zip(row, mean, strict=True))
            c1 = sum(r * v for r, v in zip(row, ct, strict=True))
            c2 = sum(r * v for r, v in zip(row, ca, strict=True))
            s = global_conformity_risks(
                m,
                sp,
                um,
                lower=c1 - h1,
                upper=c1 + h1,
                accept_lower=c2 - h2,
                accept_upper=c2 + h2,
            )
            p_acc *= s.probability_accept
            p_conf *= s.probability_conforming
            both *= s.probability_accept - s.consumer_risk
        got = polyhedron_global_risks(tol, acc, mean, sq, se, lattice_copies=4)
        self.assertLess(abs(got.probability_accept - p_acc), 5e-5)
        self.assertLess(abs(got.probability_conform - p_conf), 5e-5)
        tolerance = max(5.0 * got.error_joint, 1e-6)
        self.assertLess(abs(got.accept_and_conform - both), tolerance)
        self.assertLess(abs(got.consumer_risk - (p_acc - both)), 2.0 * tolerance)
        self.assertLess(abs(got.producer_risk - (p_conf - both)), 2.0 * tolerance)

    def test_simulation_general_polyhedra(self) -> None:
        """Oblique acceptance and tolerance polyhedra agree with a simulation."""
        rows = (
            (1.0, 1.0, 1.0),
            (1.0, -1.0, 0.0),
            (-1.0, 0.5, 0.0),
            (0.0, -1.0, -1.0),
            (0.3, 0.0, -1.0),
            (-1.0, -1.0, 1.0),
        )
        tol = Polyhedron(rows, (3.0, 2.0, 2.0, 2.5, 1.5, 2.0))
        acc = tol.scaled(0.9, [0.3, 0.0, 0.0])
        mean = [0.1, 0.0, 0.1]
        got = polyhedron_global_risks(tol, acc, mean, SQ3, SE3, lattice_copies=4)
        sim = simulate(tol, acc, mean, SQ3, SE3, 20_000, 20261203)
        pairs = (
            (got.probability_accept, "accept"),
            (got.probability_conform, "conform"),
            (got.consumer_risk, "consumer"),
            (got.producer_risk, "producer"),
        )
        for value, key in pairs:
            p, se = sim[key]
            slack = 4.0 * se + 4.0 * got.error_consumer
            self.assertLess(abs(value - p), slack, msg=key)
        self.assertAlmostEqual(
            got.conditional_consumer_risk,
            got.consumer_risk / got.probability_accept,
            places=15,
        )

    def test_guard_band_trades_consumer_for_producer_risk(self) -> None:
        """Shrinking the acceptance polyhedron lowers the consumer's risk."""
        rows = (
            (1.0, 1.0, 1.0),
            (1.0, -1.0, 0.0),
            (-1.0, 0.5, 0.0),
            (0.0, -1.0, -1.0),
            (0.3, 0.0, -1.0),
            (-1.0, -1.0, 1.0),
        )
        tol = Polyhedron(rows, (3.0, 2.0, 2.0, 2.5, 1.5, 2.0))
        centre = [0.3, 0.0, 0.0]
        mean = [0.1, 0.0, 0.1]
        previous = None
        for factor in (1.0, 0.7):
            r = polyhedron_global_risks(
                tol, tol.scaled(factor, centre), mean, SQ3, SE3, lattice_copies=4
            )
            if previous is not None:
                self.assertLess(r.consumer_risk, previous.consumer_risk)
                self.assertGreater(r.producer_risk, previous.producer_risk)
            previous = r


if __name__ == "__main__":
    unittest.main()
