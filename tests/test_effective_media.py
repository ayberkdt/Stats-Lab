"""Bounds of effective properties against media with a closed form."""

import itertools
import math
import random
import unittest
from types import SimpleNamespace

from uncertis.numerics import admath
from uncertis.numerics.linalg import inverse_spd, symmetric_eigen
from uncertis.numerics.pde import effective_property
from uncertis.numerics.pde.periodic import (
    _bound_of_fluxes,
    _energy_of_potentials,
    _Pieces,
    _Torus,
)


def _contains(case, result, direction, exact, gap=None):
    """Check one direction and, if given, how near the bounds are."""
    low, high = result.along(direction)
    case.assertLessEqual(low, exact * (1.0 + 1e-13))
    case.assertGreaterEqual(high, exact * (1.0 - 1e-13))
    if gap is not None:
        case.assertLess(high - low, gap * exact)


def _wave(x):
    """Return a medium that equals its reciprocal after a shift; contrast 10."""
    half = 0.5 * math.log(10.0)
    two_pi = 2.0 * math.pi
    return admath.exp(half * admath.sin(two_pi * x[0]) * admath.sin(two_pi * x[1]))


class ClosedFormTests(unittest.TestCase):
    """Media whose effective property is known."""

    def test_layers(self):
        """Layers have the harmonic mean across and the mean value along them."""
        for d in (1, 2, 3):
            values = [1.0, 4.0, 2.5]
            picture = values
            for _ in range(d - 1):
                picture = [[v, v] if isinstance(v, float) else [v, v] for v in picture]
            if d == 3:
                picture = [[[v, v], [v, v]] for v in values]
            result = effective_property(picture, 2)
            across = 3.0 / sum(1.0 / v for v in values)
            along = sum(values) / 3.0
            exact = [across] + [along] * (d - 1)
            for j, value in enumerate(exact):
                unit = [float(i == j) for i in range(d)]
                _contains(self, result, unit, value, 1e-9)

    def test_layers_in_a_slanted_direction(self):
        """Slanted layers give a full matrix."""

        def medium(x):
            return 2.0 + admath.sin(math.pi * x[0] + 2.0 * math.pi * x[1] / 3.0)

        result = effective_property(medium, 32, period=[2.0, 3.0])
        normal = [math.pi, 2.0 * math.pi / 3.0]
        size = math.hypot(*normal)
        n = [v / size for v in normal]
        across = math.sqrt(3.0)
        _contains(self, result, n, across, 0.03)
        _contains(self, result, [n[1], -n[0]], 2.0, 0.03)
        # The entry outside of the diagonal is (sqrt(3) - 2) n_0 n_1.
        exact = (across - 2.0) * n[0] * n[1]
        for m in (result.lower, result.upper):
            self.assertAlmostEqual(m[0][1], exact, delta=0.02)
            self.assertEqual(m[0][1], m[1][0])

    def test_checkerboard(self):
        """The root of the product lies inside, and finer grids are sharper."""
        gaps = []
        for cells in (4, 8, 16):
            result = effective_property([[1.0, 10.0], [10.0, 1.0]], cells)
            _contains(self, result, [1.0, 0.0], math.sqrt(10.0))
            _contains(self, result, [1.0, 1.0], math.sqrt(10.0))
            gaps.append(result.gap)
        self.assertLess(gaps[2], 0.12)
        self.assertGreater(gaps[0], gaps[1])
        self.assertGreater(gaps[1], gaps[2])

    def test_smooth_medium(self):
        """A medium that equals its shifted reciprocal has the value one."""
        result = effective_property(_wave, 32)
        _contains(self, result, [1.0, 0.0], 1.0, 0.05)
        _contains(self, result, [0.3, -0.7], 1.0, 0.05)
        self.assertLess(result.harmonic[1], result.lower[0][0])
        self.assertGreater(result.mean[0], result.upper[0][0])

    def test_product_of_two_functions(self):
        """Products of two functions have a closed form."""

        def bessel(x):
            return math.fsum(
                (0.25 * x * x) ** k / math.factorial(k) ** 2 for k in range(20)
            )

        def medium(x):
            two_pi = 2.0 * math.pi
            return admath.exp(
                0.5 * admath.cos(two_pi * x[0]) + 0.4 * admath.cos(two_pi * x[1])
            )

        result = effective_property(medium, (24, 32))
        self.assertEqual(result.cells, (24, 32))
        _contains(self, result, [1.0, 0.0], bessel(0.4) / bessel(0.5), 0.02)
        _contains(self, result, [0.0, 1.0], bessel(0.5) / bessel(0.4), 0.02)

    def test_kinks(self):
        """Functions with kinks are enclosed."""

        def medium(x):
            return 1.0 + abs(x[0] - 0.47) + 0.0 * x[1]

        result = effective_property(medium, 16)
        across = 1.0 / (math.log(1.47) + math.log(1.53))
        along = 1.0 + 0.5 * (0.47**2 + 0.53**2)
        _contains(self, result, [1.0, 0.0], across, 0.03)
        _contains(self, result, [0.0, 1.0], along, 0.03)

    def test_values_between_the_points(self):
        """Functions are not replaced by their values at points."""

        # The points in the middle of four cells see too little of both functions.
        def convex(x):
            return 1.0 + 4.0 * (x[0] - 0.5) ** 2 + 0.0 * x[1]

        def reciprocal(x):
            return 1.0 / convex(x)

        _contains(self, effective_property(convex, 4), [0.0, 1.0], 4.0 / 3.0, 0.2)
        _contains(self, effective_property(reciprocal, 4), [1.0, 0.0], 0.75, 0.5)


def _energy(medium, result, i, k):
    """Integrate the energy of two potentials with three points per direction."""
    shape, d = result.cells, len(result.cells)
    nodes = [(0.5 + s * math.sqrt(0.15), w) for s, w in ((-1, 5), (0, 8), (1, 5))]

    def corner(p, place):
        """Return a potential at a corner."""
        index = 0
        for v, n in zip(place, shape, strict=True):
            index = index * n + v % n
        return p[index]

    total = []
    for cell in itertools.product(*map(range, shape)):
        for rule in itertools.product(nodes, repeat=d):
            t = [node for node, _ in rule]
            x = [(c + v) / n for c, v, n in zip(cell, t, shape, strict=True)]
            product = 0.0
            for j in range(d):
                slopes = []
                for m in (i, k):
                    slope = float(m == j)
                    for ends in itertools.product((0, 1), repeat=d):
                        weight = math.prod(
                            (2 * e - 1) * shape[j] if q == j else (v if e else 1.0 - v)
                            for q, (e, v) in enumerate(zip(ends, t, strict=True))
                        )
                        place = [c + e for c, e in zip(cell, ends, strict=True)]
                        slope += weight * corner(result.potentials[m], place)
                    slopes.append(slope)
                product += slopes[0] * slopes[1]
            total.append(math.prod(w / 18.0 for _, w in rule) * medium(x) * product)
    return math.fsum(total) / math.prod(shape)


class BoundTests(unittest.TestCase):
    """The bounds hold for every medium, grid and accuracy."""

    def test_upper_bound_is_an_energy(self):
        """The energies equal those of an independent integration."""
        rng = random.Random(3)
        for size in ((3, 4), (3, 2, 2)):
            table = {
                p: math.exp(rng.gauss(0.0, 1.0))
                for p in itertools.product(*map(range, size))
            }

            def nested(p, size=size, table=table):
                if len(p) == len(size):
                    return table[p]
                return [nested((*p, k)) for k in range(size[len(p)])]

            def medium(x, size=size, table=table):
                return table[tuple(int(v * n) for v, n in zip(x, size, strict=True))]

            result = effective_property(nested(()), 2)
            for i in range(len(size)):
                for k in range(i + 1):
                    self.assertAlmostEqual(
                        result.upper[i][k], _energy(medium, result, i, k), places=9
                    )

    def test_upper_bound_of_a_function_is_above_its_energy(self):
        """For functions the upper bound lies above the energy, but not far."""

        def medium(x):
            return 1.0 + 0.8 * admath.sin(2.0 * math.pi * (x[0] + x[1]))

        distances = []
        for cells in (8, 16):
            result = effective_property(medium, cells)
            energy = _energy(medium, result, 0, 0)
            self.assertGreater(result.upper[0][0], energy)
            distances.append(result.upper[0][0] - energy)
        # The radius falls with the square of the size of the cells.
        self.assertLess(distances[1], 0.3 * distances[0])

    def test_energies_with_planes(self):
        """Planes under the coefficient are integrated exactly, for both bounds."""
        rng = random.Random(4)
        for shape in ((3, 2), (2, 3, 2)):
            d, size = len(shape), math.prod(shape)
            torus = _Torus(shape, (1.0,) * d)
            draw = [[rng.gauss(0.0, 1.0) for _ in range(size)] for _ in range(6 * d)]
            pieces = _Pieces([5.0 + v for v in draw[0]], draw[1 : 1 + d], [0.0] * size)
            places = list(itertools.product(*map(range, shape)))

            def medium(x, shape=shape, pieces=pieces, places=places):
                cell = tuple(int(v * n) for v, n in zip(x, shape, strict=True))
                k = places.index(cell)
                middle = [(c + 0.5) / n for c, n in zip(cell, shape, strict=True)]
                return pieces.center[k] + sum(
                    s[k] * (v - m)
                    for s, v, m in zip(pieces.slopes, x, middle, strict=True)
                )

            potentials = draw[-d:]
            result = SimpleNamespace(cells=shape, potentials=potentials)
            upper = _energy_of_potentials(torus, pieces, potentials)
            for i in range(d):
                for k in range(d):
                    reference = _energy(medium, result, i, k)
                    self.assertAlmostEqual(upper[i][k], reference, places=9)
            # Constant fluxes: the energy is the mean value of the coefficient.
            flux = [[[float(i == j)] * size for i in range(d)] for j in range(d)]
            flux[0][0] = draw[-1]
            lower = _bound_of_fluxes(torus, pieces, flux)
            before = torus.last[0](draw[-1])
            mean = math.fsum(draw[-1]) / size
            energy = math.fsum(
                math.fsum(
                    w
                    * (pieces.center[k] + pieces.slopes[0][k] * t / shape[0])
                    * (0.5 * (a + b) + t * (a - b)) ** 2
                    for t, w in ((-math.sqrt(0.15), 5), (0.0, 8), (math.sqrt(0.15), 5))
                )
                / 18.0
                for k, (a, b) in enumerate(zip(draw[-1], before, strict=True))
            )
            self.assertAlmostEqual(lower[0][0], mean**2 * size / energy, places=9)

    def test_bounds_without_a_good_solver(self):
        """A bad solver gives wider bounds and no wrong ones."""
        exact = math.sqrt(10.0)
        for accuracy in (0.9, 0.1):
            result = effective_property(
                [[1.0, 10.0], [10.0, 1.0]], 8, accuracy=accuracy
            )
            _contains(self, result, [1.0, 0.0], exact)
        fine = effective_property([[1.0, 10.0], [10.0, 1.0]], 8)
        self.assertGreaterEqual(result.upper[0][0], fine.upper[0][0] * (1.0 - 1e-9))

    def test_quarter_turn(self):
        """Both bounds agree with the relation of a medium and its reciprocal."""
        # In the plane A(1/a) = R A(a)^(-1) R' for every medium.
        rng = random.Random(1)
        for _ in range(4):
            picture = [
                [math.exp(rng.gauss(0.0, 1.0)) for _ in range(5)] for _ in range(4)
            ]
            one = effective_property(picture, 3)
            two = effective_property([[1.0 / v for v in row] for row in picture], 3)
            other = inverse_spd(two.upper)
            turned = ((other[1][1], -other[0][1]), (-other[1][0], other[0][0]))
            # The upper bound of the reciprocal is a lower bound here.
            difference = [
                [u - v for u, v in zip(p, q, strict=True)]
                for p, q in zip(one.upper, turned, strict=True)
            ]
            self.assertGreater(min(symmetric_eigen(difference)[0]), 0.0)
            order = [
                [u - v for u, v in zip(p, q, strict=True)]
                for p, q in zip(one.upper, one.lower, strict=True)
            ]
            self.assertGreater(min(symmetric_eigen(order)[0]), 0.0)

    def test_ball_in_a_cube(self):
        """A ball in a cube lies between known bounds."""
        n = 8
        picture = [
            [
                [
                    10.0
                    if sum(((k + 0.5) / n - 0.5) ** 2 for k in (i, j, m)) < 0.1
                    else 1.0
                    for m in range(n)
                ]
                for j in range(n)
            ]
            for i in range(n)
        ]
        share = sum(v > 1.0 for a in picture for b in a for v in b) / n**3
        result = effective_property(picture)
        # Hashin and Shtrikman: 1 + f / (1 / 9 + (1 - f) / 3).
        smallest = 1.0 + share / (1.0 / 9.0 + (1.0 - share) / 3.0)
        low, high = result.along([1.0, 0.0, 0.0])
        self.assertGreater(high, smallest)
        self.assertLess(low, high)
        self.assertLess(high, result.mean[0])
        self.assertAlmostEqual(low, result.along([0.0, 0.0, 1.0])[0], places=6)

    def test_diffusion_in_a_potential(self):
        """The formula for one variable is met."""

        def factor(x):
            return admath.exp(-admath.cos(2.0 * math.pi * x[0]))

        result = effective_property(factor, 48, period=[1.0]).per_mean()
        exact = 1.0 / 1.2660658777520084**2
        _contains(self, result, [1.0], exact, 0.01)
        self.assertLessEqual(result.mean[0], 1.0)
        self.assertGreaterEqual(result.mean[1], 1.0)

    def test_potentials_are_periodic_parts(self):
        """The potentials have the slopes of two layers."""
        result = effective_property([[1.0, 1.0], [4.0, 4.0]], 1)
        # The slope is larger where the medium conducts less: 1.6 and 0.4.
        p = result.potentials[0]
        self.assertAlmostEqual((p[2] - p[0]) / 0.5 + 1.0, 1.6, places=6)
        self.assertAlmostEqual((p[0] - p[2]) / 0.5 + 1.0, 0.4, places=6)

    def test_refusals(self):
        """Wrong media and settings are refused."""

        def crossing(x):
            return admath.sin(x[0])

        def pole(x):
            return 1.0 / (x[0] - 0.5) ** 2

        for medium in (
            [[1.0, -1.0], [1.0, 1.0]],
            [[1.0, 2.0], [1.0]],
            [],
            [[[[1.0]]]],
            crossing,
            pole,
        ):
            with self.assertRaises(ValueError):
                effective_property(medium)
        with self.assertRaises(ValueError):
            effective_property([[1.0]], [1, 1, 1])
        with self.assertRaises(ValueError):
            effective_property([[1.0]], period=[1.0])
        with self.assertRaises(ValueError):
            effective_property([[1.0]]).along([0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
