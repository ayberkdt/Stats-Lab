"""Geodesics and parallel transport against closed forms and a reference program."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Chart,
    CoordinateMap,
    GeodesicFlow,
    Metric,
    TensorField,
    cartesian,
    spherical_map,
    tensor,
)
from uncertis.numerics.optimize.manifold.spd import SymmetricPositiveDefinite

SPHERE = Metric(
    Chart("sphere", ("theta", "phi")),
    lambda x: [[1.0, 0.0], [0.0, admath.sin(x[0]) ** 2]],
)
HALF_PLANE = Metric(
    Chart("half plane", ("x", "y"), lambda x: x[1] > 0),
    lambda x: [[1 / x[1] ** 2, 0.0], [0.0, 1 / x[1] ** 2]],
)
# The major axis in metres and the flattening of WGS 84.
AXIS, FLATTENING = 6378137.0, 1 / 298.257223563


def ellipsoid() -> Metric:
    """Return the metric of WGS 84 in latitude and longitude, in major axes."""
    square = FLATTENING * (2 - FLATTENING)

    def place(x):
        n = 1 / admath.sqrt(1 - square * admath.sin(x[0]) ** 2)
        return [
            n * admath.cos(x[0]) * admath.cos(x[1]),
            n * admath.cos(x[0]) * admath.sin(x[1]),
            n * (1 - square) * admath.sin(x[0]),
        ]

    chart = Chart("geodetic", ("latitude", "longitude"))
    return Metric.induced(CoordinateMap(chart, cartesian(3), place))


class DistanceTests(unittest.TestCase):
    """The geodesic between two points."""

    def test_spheres_and_the_hyperbolic_plane(self) -> None:
        """Lengths against the formulas with a cosine."""
        rng = random.Random(1)
        sphere, plane = GeodesicFlow(SPHERE), GeodesicFlow(HALF_PLANE)
        for number in range(6):
            p = (rng.uniform(0.6, 2.5), rng.uniform(-1.2, 1.2))
            q = (rng.uniform(0.6, 2.5), rng.uniform(-1.2, 1.2))
            exact = math.acos(
                math.cos(p[0]) * math.cos(q[0])
                + math.sin(p[0]) * math.sin(q[0]) * math.cos(p[1] - q[1])
            )
            found = sphere.logarithm(p, q)
            with self.subTest(space="sphere", number=number):
                self.assertTrue(found.converged)
                self.assertAlmostEqual(found.length, exact, 13)
                self.assertLess(found.geodesic.drift, 1e-14)
                # The exponential map is the inverse.
                for a, b in zip(sphere.exponential(found.velocity), q, strict=True):
                    self.assertAlmostEqual(a, b, 11)
            p = (rng.uniform(-3, 3), math.exp(rng.uniform(-1, 1)))
            q = (rng.uniform(-3, 3), math.exp(rng.uniform(-1, 1)))
            exact = math.acosh(
                1 + ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) / (2 * p[1] * q[1])
            )
            with self.subTest(space="plane", number=number):
                self.assertAlmostEqual(plane.distance(p, q), exact, 12)

    def test_distances_on_the_earth(self) -> None:
        """Four pairs of places against GeographicLib 2.1, to a millionth of a metre."""
        flow = GeodesicFlow(ellipsoid())
        for start, end, metres in (
            ((40.6, -73.8), (51.6, -0.5), 5551759.4003186785),
            ((-33.9, 18.4), (28.6, 77.2), 9283851.257806454),
            ((0.5, -20.0), (-0.25, 35.0), 6123073.811809035),
            ((48.9, 2.4), (30.0, 31.2), 3213298.529190592),
        ):
            p, q = (tuple(map(math.radians, v)) for v in (start, end))
            with self.subTest(start=start):
                self.assertAlmostEqual(flow.distance(p, q) * AXIS, metres, 6)

    def test_covariance_matrices(self) -> None:
        """The metric of positive matrices against the class for optimization."""

        def product(a, b):
            return [
                [a[i][0] * b[0][j] + a[i][1] * b[1][j] for j in range(2)]
                for i in range(2)
            ]

        def matrix(x):
            a, b, c = x
            d = a * c - b * b
            inverse = [[c / d, -b / d], [-b / d, a / d]]
            units = [[[1, 0], [0, 0]], [[0, 1], [1, 0]], [[0, 0], [0, 1]]]
            parts = [product(inverse, unit) for unit in units]
            rows = []
            for p in parts:
                squares = (product(p, q) for q in parts)
                rows.append([s[0][0] + s[1][1] for s in squares])
            return rows

        chart = Chart("matrices", ("a", "b", "c"), lambda x: x[0] * x[2] > x[1] ** 2)
        flow = GeodesicFlow(Metric(chart, matrix))
        p, q = (2.0, 0.3, 1.0), (0.5, -0.2, 3.0)
        found = flow.logarithm(p, q)
        self.assertTrue(found.converged)
        space = SymmetricPositiveDefinite(2)
        exact = space.distance((2.0, 0.3, 0.3, 1.0), (0.5, -0.2, -0.2, 3.0))
        self.assertAlmostEqual(found.length, exact, 12)

    def test_the_antipode(self) -> None:
        """At a conjugate point there are many shortest ways; one is found."""
        flow = GeodesicFlow(SPHERE)
        found = flow.logarithm((1.0, 0.2), (math.pi - 1.0, 0.2 + math.pi))
        self.assertTrue(found.converged)
        self.assertAlmostEqual(found.length, math.pi, 10)

    def test_a_result_that_is_not_good_enough_says_so(self) -> None:
        """One integration is not enough, and without a curve an error is raised."""
        flow = GeodesicFlow(SPHERE)
        found = flow.logarithm((0.7, 0.0), (2.0, 1.5), max_iterations=1)
        self.assertFalse(found.converged)
        self.assertGreater(found.residual, 1e-3)
        with self.assertRaises(ValueError):
            flow.logarithm((0.7, 0.0), (0.7, 0.0))


class CurveTests(unittest.TestCase):
    """Geodesics from a start and a velocity."""

    def test_a_straight_line_in_curved_coordinates(self) -> None:
        """Spherical coordinates of flat space."""
        change = spherical_map()
        metric = Metric.induced(change)
        point = (1.3, 0.8, 2.1)
        velocity = tensor(metric.chart, point, "u", [0.2, -0.3, 0.4])
        curve = GeodesicFlow(metric).geodesic(velocity, 2.0)
        start, step = change(point), velocity.transformed(change).components
        for time in (0.0, 0.7, 2.0):
            place = change(curve.at(time))
            for a, b, c in zip(place, start, step, strict=True):
                self.assertAlmostEqual(a, b + time * c, 13)
            speed = metric.size(curve.velocity(time))
            self.assertAlmostEqual(speed, metric.size(velocity), 13)
        self.assertAlmostEqual(curve.length, 2.0 * math.hypot(*step), 13)

    def test_orbits_and_light_around_a_mass(self) -> None:
        """A circular orbit stays one, and light is deflected by ``4 M / b``."""
        mass = 1.0
        chart = Chart("orbit plane", ("t", "r", "phi"), lambda x: x[1] > 2 * mass)
        metric = Metric(
            chart,
            lambda x: [
                [-(1 - 2 * mass / x[1]), 0, 0],
                [0, 1 / (1 - 2 * mass / x[1]), 0],
                [0, 0, x[1] ** 2],
            ],
        )
        flow = GeodesicFlow(metric)
        r = 8.0
        clock = 1 / math.sqrt(1 - 3 * mass / r)
        turn = math.sqrt(mass / r**3) * clock
        start = tensor(chart, (0.0, r, 0.0), "u", [clock, 0.0, turn])
        orbit = flow.geodesic(start, 6 * math.pi / turn)
        self.assertAlmostEqual(orbit.square, -1.0, 14)
        self.assertAlmostEqual(orbit.end.point[1], r, 11)
        self.assertAlmostEqual(orbit.end.point[2], 6 * math.pi, 11)
        with self.assertRaises(ValueError):
            _ = orbit.length
        b, far = 1000.0, 1e6
        lapse = 1 - 2 * mass / far
        ray = tensor(
            chart,
            (0.0, far, 0.0),
            "u",
            [1 / lapse, -math.sqrt(1 - lapse * (b / far) ** 2), b / far**2],
        )
        path = flow.geodesic(ray, 2 * far)
        self.assertLess(abs(path.square), 1e-15)
        self.assertLess(path.drift, 1e-14)
        bend = path.end.point[2] - math.pi + 2 * math.asin(b / far)
        exact = 4 * mass / b + 15 * math.pi / 4 * (mass / b) ** 2
        self.assertAlmostEqual(bend, exact, delta=1e-7)

    def test_what_is_refused(self) -> None:
        """Covectors, foreign charts and metrics that cannot be recorded."""
        flow = GeodesicFlow(SPHERE)
        point = (1.0, 0.2)
        with self.assertRaises(ValueError):
            flow.geodesic(tensor(SPHERE.chart, point, "d", [1.0, 0.0]))
        with self.assertRaises(ValueError):
            flow.geodesic(tensor(HALF_PLANE.chart, point, "u", [1.0, 0.0]))
        field = TensorField(SPHERE.chart, "dd", lambda x: [[1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            GeodesicFlow(Metric.of_field(field))
        curve = flow.geodesic(tensor(SPHERE.chart, point, "u", [0.1, 0.2]))
        with self.assertRaises(ValueError):
            curve.at(1.5)


class TransportTests(unittest.TestCase):
    """Tensors that are carried along curves."""

    def test_products_are_kept(self) -> None:
        """Along a geodesic its velocity is carried along, and all products stay."""
        flow, metric, point = GeodesicFlow(SPHERE), SPHERE, (1.0, 0.2)
        v = tensor(metric.chart, point, "u", [0.3, 0.9])
        a = tensor(metric.chart, point, "u", [1.0, -0.4])
        curve = flow.geodesic(v, 2.0)
        one, two = flow.transport(a, v, 2.0), flow.transport(v, v, 2.0)
        self.assertLess((two - curve.end).largest, 1e-13)
        self.assertAlmostEqual(metric.inner(one, one), metric.inner(a, a), 13)
        self.assertAlmostEqual(metric.inner(one, two), metric.inner(a, v), 13)
        # Lowering an index and carrying the tensor along can be exchanged.
        both = flow.transport(metric.lowered(a.outer(v), 1), v, 2.0)
        other = metric.lowered(one.outer(two), 1)
        self.assertLess((both - other).largest, 1e-13)

    def test_a_closed_curve_turns_a_vector(self) -> None:
        """Around a circle of latitude by ``2 pi cos theta``, as for a pendulum."""
        flow, theta = GeodesicFlow(SPHERE), 1.0
        first = tensor(SPHERE.chart, (theta, 0.0), "u", [1.0, 0.0])
        last = flow.transport_along(
            first, lambda s: [theta + 0.0 * s, s], 2.0 * math.pi
        )
        angle = 2.0 * math.pi * math.cos(theta)
        self.assertAlmostEqual(last.components[0], math.cos(angle), 13)
        self.assertAlmostEqual(
            last.components[1] * math.sin(theta), -math.sin(angle), 13
        )
        with self.assertRaises(ValueError):
            flow.transport_along(first, lambda s: [0.5 + 0.0 * s, s], 1.0)
        with self.assertRaises(ValueError):
            flow.transport_along(first, lambda s: [s], 1.0)


if __name__ == "__main__":
    unittest.main()
