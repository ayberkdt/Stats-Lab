"""Metrics, connections and curvature against closed forms, exactly where possible."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from test_geometry_fields import random_polynomial, random_vector

from uncertis.numerics import admath
from uncertis.numerics.geometry import (
    Chart,
    CoordinateMap,
    DifferentialForm,
    Metric,
    TensorField,
    cartesian,
    cylindrical_map,
    lie_derivative,
    scalar_field,
    spherical_map,
    tensor,
    vector_field,
)


def random_metric(rng, n) -> Metric:
    """Return a metric with polynomial components, definite near the origin."""
    chart = Chart("q", tuple("abcd"[:n]))
    parts = {(i, j): random_polynomial(rng, n) for i in range(n) for j in range(i, n)}

    def matrix(x):
        return [
            [
                (12 + i if i == j else Fraction(1, 5)) + parts[min(i, j), max(i, j)](x)
                for j in range(n)
            ]
            for i in range(n)
        ]

    return Metric(chart, matrix)


def round_sphere(n, radius) -> Metric:
    """Return the metric of a sphere with ``n`` angles."""

    def matrix(x):
        rows = [[0.0] * n for _ in range(n)]
        size = radius * radius
        for k in range(n):
            rows[k][k] = size
            size = size * admath.sin(x[k]) ** 2
        return rows

    return Metric(Chart("sphere", tuple(f"a{k}" for k in range(n))), matrix)


def black_hole(mass, spin) -> Metric:
    """Return the metric of Kerr with the coordinate ``u = cos theta``."""

    def matrix(x):
        _, r, u, _ = x
        side, sigma = 1 - u * u, r * r + spin * spin * u * u
        delta = r * r - 2 * mass * r + spin * spin
        turn = -2 * mass * spin * r * side / sigma
        around = r * r + spin * spin + 2 * mass * spin**2 * r * side / sigma
        return [
            [-(1 - 2 * mass * r / sigma), 0, 0, turn],
            [0, sigma / delta, 0, 0],
            [0, 0, sigma / side, 0],
            [turn, 0, 0, around * side],
        ]

    return Metric(Chart("Kerr", ("t", "r", "u", "phi")), matrix)


def square_of(metric, field, point):
    """Return the full contraction of a field with itself."""
    value = field.at(point)
    return metric.inner(value, value)


class CurvatureTests(unittest.TestCase):
    """Spaces whose curvature is known."""

    def test_spheres_and_hyperbolic_spaces(self) -> None:
        """``R_ijkl = K (g_ik g_jl - g_il g_jk)`` with constant ``K``."""
        for n in (2, 3, 4):
            upper = Metric(
                Chart("half space", tuple(f"x{k}" for k in range(n))),
                lambda x, n=n: [
                    [9 / x[-1] ** 2 if i == j else 0 for j in range(n)]
                    for i in range(n)
                ],
            )
            for metric, k, point in (
                (round_sphere(n, 2.0), 0.25, [0.7 + 0.2 * i for i in range(n)]),
                (upper, -1 / 9, [0.3 * i + 0.2 for i in range(n)]),
            ):
                with self.subTest(n=n, k=k):
                    g = metric.tensor.at(point)
                    low = metric.lowered(metric.riemann.at(point), 0)
                    size = low.largest
                    for i, j, a, b in itertools.product(range(n), repeat=4):
                        exact = k * (g[i, a] * g[j, b] - g[i, b] * g[j, a])
                        self.assertAlmostEqual(
                            low[i, j, a, b], exact, delta=1e-13 * size
                        )
                    ricci = metric.ricci.at(point) - (n - 1) * k * g
                    self.assertLess(ricci.largest, 1e-13 * g.largest)
                    scalar = metric.scalar_curvature(point)
                    self.assertAlmostEqual(scalar, n * (n - 1) * k, 12)
                    if n > 2:
                        # Such spaces are flat up to a factor.
                        self.assertLess(metric.weyl.at(point).largest, 1e-12 * size)
                    u = tensor(metric.chart, point, "u", [1.0] * n)
                    v = tensor(
                        metric.chart, point, "u", [(-0.7) ** i for i in range(n)]
                    )
                    self.assertAlmostEqual(metric.sectional_curvature(u, v), k, 12)

    def test_black_holes_exactly(self) -> None:
        """The empty space around a rotating mass, in fractions.

        The Ricci tensor is zero, and the square of the curvature is the closed form of
        [REF-HENRY-2000]. Without rotation it is ``48 M^2 / r^6``.
        """
        mass = Fraction(3, 2)
        r, u = Fraction(7), Fraction(1, 3)
        point = (Fraction(0), r, u, Fraction(2))
        for spin in (Fraction(0), Fraction(4, 5)):
            metric = black_hole(mass, spin)
            with self.subTest(spin=spin):
                self.assertEqual(set(metric.ricci.at(point).components), {0})
                c = (spin * u) ** 2
                exact = (
                    48
                    * mass**2
                    * (r**2 - c)
                    * ((r**2 + c) ** 2 - 16 * r**2 * c)
                    / (r**2 + c) ** 6
                )
                self.assertEqual(square_of(metric, metric.riemann, point), exact)
                # In empty space the whole curvature is the part without traces.
                self.assertEqual(square_of(metric, metric.weyl, point), exact)
                self.assertEqual(metric.signature(point), (3, 1))
                floats = [float(v) for v in point]
                self.assertLess(metric.ricci.at(floats).largest, 1e-14)
        self.assertEqual(
            square_of(black_hole(mass, 0), black_hole(mass, 0).riemann, point),
            48 * mass**2 / r**6,
        )

    def test_an_expanding_universe(self) -> None:
        """The equations of Friedmann from the Einstein tensor."""
        chart = Chart("cosmos", ("t", "x", "y", "z"))
        for power in (0.5, 2 / 3):
            metric = Metric(
                chart,
                lambda x, power=power: [
                    [
                        (-1 if i == 0 else x[0] ** (2 * power)) if i == j else 0
                        for j in range(4)
                    ]
                    for i in range(4)
                ],
            )
            t = 1.7
            rate, second = power / t, power * (power - 1) / t**2
            mixed = metric.raised(metric.einstein.at((t, 0.0, 0.0, 0.0)), 0)
            with self.subTest(power=power):
                self.assertAlmostEqual(mixed[0, 0], -3 * rate**2, 13)
                for k in (1, 2, 3):
                    self.assertAlmostEqual(mixed[k, k], -2 * second - rate**2, 13)

    def test_surfaces_in_space(self) -> None:
        """A torus and an ellipsoid with their curvature of Gauss."""
        big, small = 2.0, 0.7
        torus = CoordinateMap(
            Chart("torus", ("u", "v")),
            cartesian(3),
            lambda x: [
                (big + small * admath.cos(x[1])) * admath.cos(x[0]),
                (big + small * admath.cos(x[1])) * admath.sin(x[0]),
                small * admath.sin(x[1]),
            ],
        )
        a, b = 2.0, 1.2
        ellipsoid = CoordinateMap(
            Chart("ellipsoid", ("w", "p")),
            cartesian(3),
            lambda x: [
                a * admath.sin(x[0]) * admath.cos(x[1]),
                a * admath.sin(x[0]) * admath.sin(x[1]),
                b * admath.cos(x[0]),
            ],
        )
        for change, point, exact in (
            (
                torus,
                (0.3, 1.9),
                math.cos(1.9) / (small * (big + small * math.cos(1.9))),
            ),
            (
                ellipsoid,
                (0.8, 0.3),
                b**2 / (a**2 * math.cos(0.8) ** 2 + b**2 * math.sin(0.8) ** 2) ** 2,
            ),
        ):
            metric = Metric.induced(change)
            self.assertAlmostEqual(metric.scalar_curvature(point) / 2, exact, 13)

    def test_identities_of_random_metrics(self) -> None:
        """All symmetries and both identities of Bianchi, exactly."""
        rng = random.Random(4)
        for n in (2, 3, 4):
            metric = random_metric(rng, n)
            point = tuple(Fraction(rng.randint(1, 5), 11) for _ in range(n))
            every = range(n)
            with self.subTest(n=n):
                flat = metric.covariant_derivative(metric.tensor).at(point)
                self.assertEqual(flat.largest, 0.0)
                r = metric.lowered(metric.riemann.at(point), 0)
                self.assertGreater(r.largest, 0.0)
                for i, j, k, m in itertools.product(every, repeat=4):
                    self.assertEqual(r[i, j, k, m], -r[j, i, k, m])
                    self.assertEqual(r[i, j, k, m], r[k, m, i, j])
                    self.assertEqual(r[i, j, k, m] + r[i, k, m, j] + r[i, m, j, k], 0)
                slope = metric.covariant_derivative(metric.riemann).at(point)
                self.assertGreater(slope.largest, 0.0)
                for i, j, k, m, p in itertools.product(every, repeat=5):
                    self.assertEqual(
                        slope[i, j, k, m, p]
                        + slope[i, j, m, p, k]
                        + slope[i, j, p, k, m],
                        0,
                    )
                mixed = metric.field_raised(metric.einstein, 0)
                self.assertEqual(metric.divergence(mixed).at(point).largest, 0.0)

    def test_two_derivatives_and_the_curvature(self) -> None:
        """``V^c_;ab - V^c_;ba = R^c_dba V^d``, which fixes the sign of the tensor."""
        rng = random.Random(5)
        metric = random_metric(rng, 3)
        field = random_vector(rng, metric.chart)
        point = tuple(Fraction(rng.randint(1, 5), 11) for _ in range(3))
        twice = metric.covariant_derivative(metric.covariant_derivative(field)).at(
            point
        )
        r, v = metric.riemann.at(point), field.at(point)
        for c, a, b in itertools.product(range(3), repeat=3):
            self.assertEqual(
                twice[c, a, b] - twice[c, b, a],
                sum(r[c, d, b, a] * v[d] for d in range(3)),
            )

    def test_motions_keep_the_metric(self) -> None:
        """A rotation field has a Lie derivative of zero, a dilation does not."""
        sphere = round_sphere(2, 1.0)
        turn = vector_field(
            sphere.chart,
            lambda x: [
                admath.sin(x[1]),
                admath.cos(x[0]) / admath.sin(x[0]) * admath.cos(x[1]),
            ],
        )
        point = (0.9, 0.4)
        self.assertLess(lie_derivative(turn, sphere.tensor).at(point).largest, 1e-15)
        plane = Metric.euclidean(cartesian(2))
        grow = vector_field(plane.chart, lambda x: x)
        found = lie_derivative(grow, plane.tensor).at((0.3, 0.4))
        self.assertEqual(found.components, (2.0, 0.0, 0.0, 2.0))


class ConnectionTests(unittest.TestCase):
    """The Christoffel symbols and derivatives in several coordinates."""

    def test_symbols_and_their_rule(self) -> None:
        """Polar coordinates of space, and the transformation that is no tensor."""
        change = spherical_map()
        metric = Metric.induced(change)
        point = (1.3, 0.8, 2.1)
        symbols = metric.christoffel(point).symbols
        r, s, c = point[0], math.sin(0.8), math.cos(0.8)
        known = {
            (0, 1, 1): -r,
            (0, 2, 2): -r * s * s,
            (1, 0, 1): 1 / r,
            (1, 2, 2): -s * c,
            (2, 0, 2): 1 / r,
            (2, 1, 2): c / s,
        }
        for k, i, j in itertools.product(range(3), repeat=3):
            exact = known.get((k, min(i, j), max(i, j)), 0.0)
            self.assertAlmostEqual(symbols[k][i][j], exact, 14)
        flat = metric.christoffel(point).transformed(change)
        self.assertLess(max(abs(v) for a in flat.symbols for b in a for v in b), 1e-14)
        plane = Metric.euclidean(change.target).christoffel(change(point))
        back = plane.transformed(change.inverted()).symbols
        for k, i, j in itertools.product(range(3), repeat=3):
            self.assertAlmostEqual(back[k][i][j], symbols[k][i][j], 13)
        # As the components of a tensor they would stay zero.
        self.assertGreater(abs(symbols[0][1][1]), 1.0)

    def test_the_derivative_does_not_depend_on_the_chart(self) -> None:
        """The covariant derivative is a tensor, the partial one is not."""
        change = spherical_map()
        outer, inner = Metric.euclidean(change.target), Metric.induced(change)
        field = TensorField(
            change.target,
            "ud",
            lambda x: [
                [x[0] * x[1], x[2], 1],
                [admath.sin(x[2]), x[0], x[1] ** 2],
                [0, x[0] * x[2], admath.exp(x[1])],
            ],
        )
        back = change.inverted()
        point = (1.3, 0.8, 2.1)
        moved = field.transformed(back)
        one = outer.covariant_derivative(field).transformed(back).at(point)
        two = inner.covariant_derivative(moved).at(point)
        self.assertGreater(one.largest, 0.5)
        self.assertLess((one - two).largest, 1e-13)
        partial = [v for value in moved.expand(point, 1) for v in value.gradient()]
        away = max(abs(a - b) for a, b in zip(partial, one.components, strict=True))
        self.assertGreater(away, 0.5)

    def test_vector_analysis(self) -> None:
        """Gradient, divergence and Laplacian in curvilinear coordinates."""
        change = spherical_map()
        metric = Metric.induced(change)
        point = (1.3, 0.8, 2.1)
        chart = metric.chart
        # r^3 sin^2 theta cos theta cos 2 phi is harmonic.
        harmonic = scalar_field(
            chart,
            lambda x: (
                x[0] ** 3
                * admath.sin(x[1]) ** 2
                * admath.cos(x[1])
                * admath.cos(2 * x[2])
            ),
        )
        self.assertAlmostEqual(metric.laplacian(harmonic)(point), 0.0, 13)
        square = scalar_field(chart, lambda x: x[0] ** 2)
        self.assertAlmostEqual(metric.laplacian(square)(point), 6.0, 13)
        slope = metric.gradient(harmonic).at(point)
        value = harmonic(point)
        self.assertAlmostEqual(slope[0], 3 * value / 1.3, 13)
        self.assertAlmostEqual(
            slope[2], -2 * math.tan(4.2) * value / (1.3 * math.sin(0.8)) ** 2, 13
        )
        # Its length is that of the gradient in Cartesian coordinates.
        flat = Metric.euclidean(change.target)
        z = scalar_field(change.target, lambda x: x[2] * (x[0] ** 2 - x[1] ** 2))
        other = flat.gradient(z).at(change(point))
        self.assertAlmostEqual(metric.size(slope), flat.size(other), 13)
        # The divergence of e_r / r^2 is zero, that of the position is three.
        for power, exact in ((-2, 0.0), (1, 3.0)):
            flow = vector_field(chart, lambda x, power=power: [x[0] ** power, 0, 0])
            self.assertAlmostEqual(metric.divergence(flow)(point), exact, 14)
        # Bending of a plate: Laplacian of the Laplacian of r^4 is 64 in a plane.
        plane = Metric.induced(cylindrical_map())
        w = scalar_field(plane.chart, lambda x: x[0] ** 4)
        twice = plane.laplacian(plane.laplacian(w))
        self.assertAlmostEqual(twice((0.6, 0.1, 0.0)), 64.0, 11)

    def test_forms_and_the_metric(self) -> None:
        """The Hodge dual, the codifferential, and a field of a charge."""
        change = spherical_map()
        metric = Metric.induced(change)
        point = (1.3, 0.8, 2.1)
        for k in range(4):
            form = DifferentialForm(
                metric.chart,
                k,
                lambda x, k=k: [
                    admath.sin(x[0] + i) * x[1] + x[2] for i in range(math.comb(3, k))
                ],
            )
            twice = metric.hodge(metric.hodge(form)).components(point)
            for a, b in zip(
                twice.values(), form.components(point).values(), strict=True
            ):
                self.assertAlmostEqual(a, b, 13)
        form = DifferentialForm(
            metric.chart, 1, lambda x: [x[0], x[0] ** 2 * admath.sin(x[2]), x[1]]
        )
        found = metric.codifferential(form).components(point)[()]
        flow = metric.field_raised(form.field(), 0)
        self.assertAlmostEqual(found, -metric.divergence(flow)(point), 13)
        self.assertGreater(abs(found), 0.5)
        # The volume of a ball.
        ball = DifferentialForm(metric.chart, 0, lambda x: 1)
        inside = metric.hodge(ball).integral(
            CoordinateMap(metric.chart, metric.chart, lambda x: x),
            [(1e-9, 1.0), (1e-9, math.pi - 1e-9), (0.0, 2 * math.pi)],
        )
        self.assertAlmostEqual(inside.value, 4 * math.pi / 3, 7)
        space_time = Metric(
            Chart("events", ("t", "r", "theta", "phi")),
            lambda x: [
                [-1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, x[1] ** 2, 0],
                [0, 0, 0, (x[1] * admath.sin(x[2])) ** 2],
            ],
        )
        charge = DifferentialForm(space_time.chart, 1, lambda x: {(0,): -1 / x[1]})
        field = charge.derivative()
        place = (0.0, 1.7, 0.6, 0.2)
        self.assertGreater(field.components(place)[0, 1] ** 2, 0.1)
        for zero in (
            field.derivative(),
            space_time.hodge(field).derivative(),
            space_time.codifferential(field),
        ):
            self.assertLess(max(map(abs, zero.components(place).values())), 1e-15)

    def test_what_a_metric_refuses(self) -> None:
        """Matrices without symmetry, singular places, wrong indices."""
        chart = cartesian(2)
        plane = Metric.euclidean(chart)
        point = (1.0, 2.0)
        u = tensor(chart, point, "u", [1.0, 0.0])
        w = tensor(chart, point, "d", [1.0, 0.0])
        for action in (
            lambda: Metric(chart, lambda x: [[1, 0.5], [0, 1]]).tensor.at(point),
            lambda: Metric.of_field(vector_field(chart, lambda x: x)),
            lambda: plane.lowered(w, 0),
            lambda: plane.raised(w, 1),
            lambda: plane.inner(u, w),
            lambda: plane.weyl,
            lambda: plane.gradient(vector_field(chart, lambda x: x)),
            lambda: plane.divergence(plane.tensor),
            lambda: plane.sectional_curvature(u, w),
            lambda: plane.codifferential(DifferentialForm(chart, 0, lambda x: x[0])),
        ):
            with self.assertRaises(ValueError):
                action()
        with self.assertRaises(ArithmeticError):
            plane.sectional_curvature(u, 2 * u)
        with self.assertRaises(ArithmeticError):
            Metric(chart, lambda x: [[x[0], 0], [0, 1]]).inverse.at((0.0, 1.0))
        minus = Metric(chart, lambda x: [[-1, 0], [0, 1]])
        with self.assertRaises(ValueError):
            minus.size(u)
        with self.assertRaises(ArithmeticError):
            # The root of two is no fraction.
            Metric(chart, lambda x: [[2, 0], [0, 1]]).volume_density().at(
                (Fraction(1, 2), Fraction(1))
            )
        exact = Metric(chart, lambda x: [[4 * x[0] ** 2, 0], [0, 9]]).volume_density()
        self.assertEqual(exact((Fraction(1, 2), Fraction(1))), 3)


if __name__ == "__main__":
    unittest.main()
