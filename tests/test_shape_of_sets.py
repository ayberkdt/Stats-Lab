"""Parts, tunnels and cavities of sets, regions of an event, and modes of a sample."""

import itertools
import math
import random
import unittest

from uncertis.numerics import admath
from uncertis.numerics.topology import (
    PersistenceDiagram,
    bottleneck_distance,
    function_persistence,
    grid_persistence,
    point_persistence,
    set_parts,
    set_shape,
)
from uncertis.numerics.verified import Interval
from uncertis.stats.descriptive import count_modes
from uncertis.stats.descriptive.modality import _Band
from uncertis.stats.distributions import Exponential, LogNormal, Normal, Uniform
from uncertis.uq.propagation import certify_probability, certify_regions


def _square(x):
    return sum(v * v for v in x)


def _disc(x, center, radius):
    return sum((v - c) ** 2 for v, c in zip(x, center, strict=True)) - radius**2


def _torus(x, thickness=0.4):
    across = admath.sqrt(x[0] ** 2 + x[1] ** 2 + 1e-9) - 1.0
    return across**2 + x[2] ** 2 - thickness**2


class PartsTests(unittest.TestCase):
    """Number and size of the parts of a set."""

    def test_one_disc(self):
        """The number, a point, the hull and both bounds of the area are right."""
        found = set_parts(lambda x: _square(x) - 1.0, [(-2.0, 2.0)] * 2, gap=0.02)
        self.assertTrue(found.complete)
        self.assertEqual((len(found), found.undecided, found.unassigned), (1, 0, 0.0))
        part = found.parts[0]
        self.assertLess(part.least, math.pi)
        self.assertGreater(part.most, math.pi)
        self.assertLess(part.most - part.least, 0.03 * math.pi)
        self.assertIs(part.at_border, False)
        self.assertLessEqual(_square(part.point), 1.0)
        for a, b in part.hull:
            self.assertLess(-1.3, a)
            self.assertLessEqual(a, -1.0)
            self.assertLessEqual(1.0, b)
            self.assertLess(b, 1.3)

    def test_cells_cover_the_part(self):
        """Points of the set lie in cells, and cells inside hold no other point."""
        found = set_parts(lambda x: _square(x) - 1.0, [(-2.0, 2.0)] * 2)
        rng = random.Random(1)
        for _ in range(300):
            x = [rng.uniform(-2.0, 2.0) for _ in range(2)]
            held = [
                inside
                for box, inside in found.parts[0].cells
                if all(a <= v <= b for v, (a, b) in zip(x, box, strict=True))
            ]
            if _square(x) <= 1.0:
                self.assertTrue(held)
            elif held:
                self.assertFalse(any(held))

    def test_a_small_part_far_away(self):
        """A disc with a radius of 0.02 in a box of size six is found."""

        def f(x):
            return _disc(x, (-1.5, -1.5), 1.0) * _disc(x, (2.2, 2.1), 0.02)

        found = set_parts(f, [(-3.0, 3.0)] * 2)
        self.assertTrue(found.complete)
        self.assertEqual(len(found), 2)
        self.assertLess(math.dist(found.parts[1].point, (2.2, 2.1)), 0.02)
        self.assertLessEqual(found.parts[1].least, math.pi * 0.02**2)
        self.assertGreaterEqual(found.parts[1].most, math.pi * 0.02**2)

    def test_parts_at_the_border(self):
        """Parts that are cut off by the box say so."""
        found = set_parts(lambda x: 1.0 - x[0] ** 2 + 0.0 * x[1], [(-2.0, 2.0)] * 2)
        self.assertEqual([p.at_border for p in found.parts], [True, True])

    def test_empty_and_full(self):
        """An empty and a full box are decided at once."""
        empty = set_parts(lambda x: _square(x) + 0.1, [(-1.0, 1.0)] * 3)
        self.assertEqual((len(empty), empty.complete), (0, True))
        full = set_parts(lambda x: _square(x) - 4.0, [(-1.0, 1.0)] * 3)
        self.assertEqual((len(full), full.complete), (1, True))
        self.assertAlmostEqual(full.parts[0].least, 8.0, places=12)
        self.assertLessEqual(full.parts[0].least, 8.0)
        self.assertGreaterEqual(full.parts[0].most, 8.0)

    def test_a_point_stays_open(self):
        """A set that is a single point is reported as undecided."""
        found = set_parts(_square, [(-1.0, 1.3)] * 2, max_cells=500)
        self.assertFalse(found.complete)
        self.assertEqual(len(found), 0)
        self.assertGreater(found.undecided, 0)
        self.assertGreater(found.unassigned, 0.0)

    def test_touching_discs_are_a_lower_bound(self):
        """Two discs that touch are not counted as two."""

        def f(x):
            return _disc(x, (-1.0, 0.0), 1.0) * _disc(x, (1.0, 0.0), 1.0)

        found = set_parts(f, [(-3.0, 3.1)] * 2, max_cells=1000)
        self.assertFalse(found.complete)
        self.assertEqual(len(found), 1)

    def test_a_narrow_gap(self):
        """Two half planes with a gap around a side of the cells are separate."""
        cut = -3.0 + 6.1 * 0.4871

        def f(x):
            return 0.01 - (x[0] - cut) ** 2 + 0.0 * x[1]

        found = set_parts(f, [(-3.0, 3.1)] * 2)
        self.assertEqual((len(found), found.complete), (2, True))

    def test_cones_that_meet_in_a_side(self):
        """All cells are decided, but not whether the set crosses their side."""
        cut = -1.0 + 2.0 * 0.4871

        def cones(x):
            return x[1] ** 2 - (x[0] - cut) ** 2

        found = set_parts(cones, [(-1.0, 1.0)] * 2, max_cells=300)
        self.assertEqual((len(found), found.complete), (1, False))

    def test_strict_sets_and_zero(self):
        """Zero belongs to the closed set and not to the open one."""

        def ramp(x):
            return x[0] * 0.0 + 0.0

        self.assertEqual(len(set_parts(ramp, [(0.0, 1.0)])), 1)
        opened = set_parts(ramp, [(0.0, 1.0)], strict=True)
        self.assertEqual((len(opened), opened.complete), (0, True))

    def test_weights(self):
        """The size can be the mass of a law."""

        def mass(a, b):
            return Interval(b * b) - a * a

        found = set_parts(lambda x: x[0] - 0.5, [(0.0, 1.0)], weights=[mass], gap=0.01)
        self.assertLessEqual(found.parts[0].least, 0.25)
        self.assertGreaterEqual(found.parts[0].most, 0.25)
        self.assertLess(found.parts[0].most - found.parts[0].least, 0.01)

    def test_four_variables(self):
        """Two separate parts are proved in four variables."""

        def f(x):
            return 0.5 - sum(
                admath.exp(-sum((v - c) ** 2 for v in x)) for c in (-1.2, 1.2)
            )

        found = set_parts(f, [(-3.0, 3.0)] * 4, gap=math.inf)
        self.assertEqual((len(found), found.complete), (2, True))

    def test_refusals(self):
        """Wrong arguments are refused."""
        for box in ([], [(1.0, 0.0)], [(0.0, math.inf)]):
            with self.assertRaises(ValueError):
                set_parts(_square, box)
        with self.assertRaises(ValueError):
            set_parts(_square, [(0.0, 1.0)], gap=0.0)
        with self.assertRaises(ValueError):
            set_parts(_square, [(0.0, 1.0)], weights=[])


class ShapeTests(unittest.TestCase):
    """Tunnels and cavities."""

    def test_plane(self):
        """Parts and holes of four sets in the plane."""

        def ring(x):
            return (_square(x) - 1.0) * (_square(x) - 2.0)

        cases = [
            (lambda x: _square(x) - 1.0, (1, 0)),
            (ring, (1, 1)),
            (lambda x: ring(x) * _disc(x, (0.1, 0.1), 0.4), (2, 1)),
            (lambda x: 2.0 - _square(x), (1, 1)),
        ]
        for f, numbers in cases:
            found = set_shape(f, [(-2.0, 2.1)] * 2)
            self.assertTrue(found.complete)
            self.assertEqual(found.numbers, numbers)
            self.assertEqual(found.euler, numbers[0] - numbers[1])
            self.assertEqual(len(found.holes), numbers[1])

    def test_space(self):
        """A ball, a shell, a ring and the rest around a ring."""

        def shell(x):
            return (_square(x) - 1.0) * (_square(x) - 2.5)

        cases = [
            (lambda x: _square(x) - 1.0, (1, 0, 0), 1),
            (shell, (1, 0, 1), 2),
            (_torus, (1, 1, 0), 0),
            (lambda x: -_torus(x), (1, 1, 1), 1),
        ]
        for f, numbers, euler in cases:
            found = set_shape(f, [(-2.0, 2.1)] * 3)
            self.assertEqual(found.numbers, numbers)
            self.assertEqual(found.euler, euler)

    def test_line_and_more_variables(self):
        """One variable has parts only; four have no complete list."""
        line = set_shape(lambda x: admath.sin(5.0 * x[0]), [(-3.0, 3.0)])
        self.assertEqual(line.numbers, (5,))
        four = set_shape(lambda x: _square(x) - 1.0, [(-1.5, 1.6)] * 4)
        self.assertIsNone(four.numbers)
        self.assertEqual((len(four.parts), len(four.holes), four.euler), (1, 0, 1))

    def test_not_decided(self):
        """An undecided set has no numbers."""
        found = set_shape(_square, [(-1.0, 1.3)] * 2, max_cells=300)
        self.assertFalse(found.complete)
        self.assertIsNone(found.numbers)
        self.assertIsNone(found.euler)
        with self.assertRaises(ValueError):
            set_shape(_square, [])


def _reduced(cells, level, border, dimension):
    """Return all pairs by elimination on the whole boundary matrix."""
    order = sorted(cells, key=lambda c: (level[c], dimension[c], c))
    place = {c: k for k, c in enumerate(order)}
    lowest, pairs, used = {}, [], set()
    for k, cell in enumerate(order):
        column = {place[b] for b in border(cell)}
        while column:
            last = max(column)
            if last not in lowest:
                lowest[last] = column
                pairs.append((dimension[order[last]], level[order[last]], level[cell]))
                used |= {last, k}
                break
            column = column ^ lowest[last]
    pairs += [
        (dimension[c], level[c], math.inf) for k, c in enumerate(order) if k not in used
    ]
    return sorted(p for p in pairs if p[1] != p[2])


def _pairs(diagram):
    return sorted((f.dimension, f.birth, f.death) for f in diagram.features)


class PersistenceTests(unittest.TestCase):
    """Features of all level sets."""

    def test_random_grids(self):
        """All pairs equal those of a full elimination."""
        rng = random.Random(5)
        for trial in range(45):
            d = 1 + trial % 3
            shape = [rng.randint(2, (20, 7, 4)[d - 1]) for _ in range(d)]
            points = list(itertools.product(*map(range, shape)))
            values = {
                p: rng.random() if trial % 2 else float(rng.randint(0, 3))
                for p in points
            }

            def nested(p, shape=shape, values=values):
                if len(p) == len(shape):
                    return values[p]
                return [nested((*p, k)) for k in range(shape[len(p)])]

            level, size = {}, {}
            cells = list(itertools.product(*(range(2 * n - 1) for n in shape)))
            for c in cells:
                sides = [(v // 2,) if v % 2 == 0 else (v // 2, v // 2 + 1) for v in c]
                level[c] = max(values[p] for p in itertools.product(*sides))
                size[c] = sum(v % 2 for v in c)

            def border(c):
                return [
                    (*c[:j], c[j] + s, *c[j + 1 :])
                    for j in range(len(c))
                    if c[j] % 2
                    for s in (-1, 1)
                ]

            found = grid_persistence(nested(()))
            self.assertEqual(_pairs(found), _reduced(cells, level, border, size))

    def test_random_points(self):
        """The same for points, their distances and a last distance."""
        rng = random.Random(6)
        for trial in range(40):
            n, top = rng.randint(1, 8), trial % 3
            points = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(n)]
            if trial % 4 == 0:
                points = [[float(rng.randint(0, 2)) for _ in range(2)] for _ in points]
            table = [[math.dist(p, q) for q in points] for p in points]
            cells, level, size = [], {}, {}
            for k in range(top + 2):
                for c in itertools.combinations(range(n), k + 1):
                    cells.append(c)
                    pairs = itertools.combinations(c, 2)
                    level[c] = max([table[i][j] for i, j in pairs], default=0.0)
                    size[c] = k

            def border(c):
                return [c[:j] + c[j + 1 :] for j in range(len(c))] if c[1:] else []

            reference = [p for p in _reduced(cells, level, border, size) if p[0] <= top]
            found = point_persistence(table, distances=True, dimension=top)
            self.assertEqual(_pairs(found), reference)
            last = rng.uniform(0.0, 2.0)
            cut = point_persistence(points, dimension=top, largest=last)
            self.assertEqual(
                _pairs(cut),
                sorted(
                    (k, b, d if d <= last else math.inf)
                    for k, b, d in reference
                    if b <= last
                ),
            )

    def test_loop_of_a_cycle(self):
        """Noisy points on a circle have one long loop."""
        rng = random.Random(7)
        angles = [2.0 * math.pi * k / 50 for k in range(50)]
        points = [
            (math.cos(a) + rng.gauss(0.0, 0.05), math.sin(a) + rng.gauss(0.0, 0.05))
            for a in angles
        ]
        diagram = point_persistence(points)
        long = diagram.lasting(1, 0.5)
        self.assertEqual(len(long), 1)
        self.assertLess(abs(long[0].death - math.sqrt(3.0)), 0.2)
        self.assertEqual(diagram.numbers(1.0), (1, 1))

    def test_levels_of_a_function(self):
        """The levels of a ring are found within the proved error."""

        def f(x):
            return (admath.sqrt(_square(x) + 1e-6) - 1.0) ** 2

        diagram = function_persistence(f, [(-2.0, 2.0)] * 2, 60)
        self.assertGreater(diagram.error, 0.1)
        self.assertEqual(len(diagram.lasting(0)), 1)
        loops = diagram.lasting(1)
        self.assertEqual(len(loops), 1)
        self.assertAlmostEqual(loops[0].birth, 0.0, delta=diagram.error)
        self.assertAlmostEqual(loops[0].death, 1.0, delta=diagram.error)
        sharp = function_persistence(f, [(-2.0, 2.0)] * 2, 60, last=1.1)
        self.assertLess(sharp.error, 0.6 * diagram.error)
        self.assertEqual(len(sharp.lasting(1)), 1)

    def test_error_covers_the_change(self):
        """The error is above every change inside of a cell and not far above."""

        def f(x):
            return admath.sin(3.0 * x[0]) * x[1]

        box, cells = [(-1.0, 1.0), (0.0, 2.0)], (9, 5)
        diagram = function_persistence(f, box, cells)
        rng, worst = random.Random(8), 0.0
        for _ in range(4000):
            j, k = rng.randrange(9), rng.randrange(5)
            pair = [
                f(((j + rng.random()) * 2 / 9 - 1.0, (k + rng.random()) * 2 / 5))
                for _ in range(2)
            ]
            worst = max(worst, abs(pair[0] - pair[1]))
        self.assertGreaterEqual(diagram.error, worst)
        self.assertLess(diagram.error, 3.0 * worst)

    def test_peaks(self):
        """Peaks of values are the parts for falling levels."""
        values = [0.0, 3.0, 1.0, 2.0, 0.5, 0.6, 0.0]
        diagram = grid_persistence(values, descending=True, error=0.2)
        self.assertTrue(diagram.descending)
        peaks = diagram.lasting(0)
        self.assertEqual([p.place for p in peaks], [(1,), (3,)])
        self.assertEqual((peaks[0].birth, peaks[0].death), (3.0, -math.inf))
        self.assertEqual((peaks[1].birth, peaks[1].death), (2.0, 1.0))
        self.assertEqual(len(diagram.lasting(0, 0.0)), 3)
        self.assertEqual(diagram.numbers(1.5), (2,))
        self.assertEqual(diagram.numbers(0.55), (2,))

    def test_distance_of_diagrams(self):
        """The distance is at most the largest change of the values."""
        rng = random.Random(9)
        for _ in range(12):
            first = [[rng.random() for _ in range(6)] for _ in range(6)]
            change = 0.05
            second = [[v + rng.uniform(-change, change) for v in row] for row in first]
            a, b = grid_persistence(first), grid_persistence(second)
            largest = max(
                abs(p - q)
                for r, s in zip(first, second, strict=True)
                for p, q in zip(r, s, strict=True)
            )
            for k in (0, 1):
                distance = bottleneck_distance(a, b, k)
                self.assertLessEqual(distance, largest + 1e-15)
                self.assertEqual(distance, bottleneck_distance(b, a, k))
                self.assertEqual(bottleneck_distance(a, a, k), 0.0)

    def test_distance_with_unmatched_features(self):
        """Short features shrink to nothing at half of their length."""
        one = grid_persistence([0.0, 5.0, 1.0, 1.5, 1.2])
        two = grid_persistence([0.0, 5.0, 2.0])
        # The parts (1, 5) and (2, 5) are matched, and (1.2, 1.5) shrinks to nothing.
        self.assertAlmostEqual(bottleneck_distance(one, two, 0), 1.0)
        three = grid_persistence([0.0, 5.0, 1.0])
        self.assertAlmostEqual(bottleneck_distance(one, three, 0), 0.15)
        self.assertEqual(bottleneck_distance(one, PersistenceDiagram(()), 0), math.inf)

    def test_refusals(self):
        """Wrong arguments are refused."""
        for values in ([[1.0, 2.0], [3.0]], [], [math.nan], [[[[1.0]]]]):
            with self.assertRaises(ValueError):
                grid_persistence(values)
        with self.assertRaises(ValueError):
            grid_persistence([1.0], error=-1.0)
        with self.assertRaises(ValueError):
            point_persistence([[0.0, 1.0], [2.0, 0.0]], distances=True)
        with self.assertRaises(ValueError):
            point_persistence([[0.0], [1.0, 2.0]])
        with self.assertRaises(ValueError):
            point_persistence([[0.0]], dimension=3)
        with self.assertRaises(ValueError):
            function_persistence(_square, [(0.0, 1.0)] * 4, 2)
        with self.assertRaises(ValueError):
            function_persistence(_square, [(0.0, 1.0)] * 2, [2])


class RegionTests(unittest.TestCase):
    """Separate regions of an event."""

    def test_two_tails(self):
        """Both tails are found with bounds that contain the exact probability."""
        laws = [Normal(0.0, 1.0), Normal(0.0, 1.0)]

        def g(x):
            return 4.0 - 0.5 * (x[0] + x[1]) ** 2

        found = certify_regions(g, laws)
        self.assertTrue(found.complete)
        self.assertEqual(len(found), 2)
        exact = 0.5 * math.erfc(math.sqrt(2.0))
        for region in found.regions:
            self.assertLess(region.lower, exact)
            self.assertGreater(region.upper, exact)
            self.assertLess(region.upper - region.lower, 0.15 * exact)
            self.assertTrue(region.at_border)
            self.assertLess(g(region.point), 1e-9)
            self.assertLess(math.hypot(*region.point), 2.2)
        low, high = found.probability
        self.assertLess(low, 2.0 * exact)
        self.assertGreater(high, 2.0 * exact)

    def test_all_laws_in_their_units(self):
        """Bounds agree with the certified probability; boxes have units."""
        laws = [LogNormal(1.0, 0.1), Uniform(1.0, 2.0), Exponential(1.0)]

        def g(x):
            return x[0] * x[1] - x[2]

        found = certify_regions(g, laws, outside=1e-6, gap=0.3)
        self.assertEqual(len(found), 1)
        reference = certify_probability(g, laws, tolerance=2e-3)
        low, high = found.probability
        self.assertLess(low, reference.upper)
        self.assertGreater(high, reference.lower)
        self.assertLess(g(found.regions[0].point), 1e-9)
        box = found.regions[0].box
        self.assertGreater(box[0][0], 1.5)
        self.assertAlmostEqual(box[1][0], 1.0, places=12)
        self.assertGreater(box[2][1], 13.0)

    def test_threshold_and_outside(self):
        """The part that is left out belongs to the upper bound."""

        def value(x):
            return x[0]

        found = certify_regions(value, [Normal(0.0, 1.0)], -1.0, outside=1e-3, gap=1e-5)
        exact = 0.5 * math.erfc(1.0 / math.sqrt(2.0))
        self.assertGreater(found.outside, 1e-4)
        self.assertLessEqual(found.outside, 1e-3)
        low, high = found.probability
        self.assertLess(low, exact)
        self.assertGreater(high, exact)
        self.assertLess(found.regions[0].upper, exact)

    def test_refusals(self):
        """Wrong arguments are refused."""
        with self.assertRaises(TypeError):
            certify_regions(lambda x: x[0], [(0.0, 1.0)])
        with self.assertRaises(TypeError):
            certify_regions(lambda x: 0.0, [])


class ModeTests(unittest.TestCase):
    """Modes of the law of a sample."""

    def test_two_groups(self):
        """Two separate groups are two modes with 95 percent confidence."""
        rng = random.Random(1)
        sample = [rng.gauss(rng.choice((-3.0, 3.0)), 1.0) for _ in range(600)]
        found = count_modes(sample, seed=1, replicates=99)
        self.assertEqual(found.at_least, 2)
        self.assertEqual(len(found.modes), 2)
        self.assertLess(found.modes[0][1], 0.0)
        self.assertGreater(found.modes[1][0], 0.0)
        self.assertEqual(found.p_value, 0.01)
        self.assertGreater(found.distances[0], 3.0 * found.distances[1])
        self.assertGreaterEqual(found.distances[1], found.distances[2])

    def test_one_group(self):
        """Laws with one mode are not given a second one."""
        rng = random.Random(2)
        for law in (
            rng.random,
            lambda: rng.gauss(0.0, 1.0),
            lambda: rng.expovariate(1),
        ):
            found = count_modes([law() for _ in range(300)], seed=3, replicates=199)
            self.assertEqual(found.at_least, 1)
            self.assertGreater(found.p_value, 0.05)

    def test_radius(self):
        """The bound of the band decides between one and two modes."""
        # Two clusters of equal size: the nearest law with one mode is a quarter away.
        sample = [k * 1e-3 for k in range(50)] + [1000.0 + k * 1e-3 for k in range(50)]
        found = count_modes(sample, seed=1, replicates=19)
        self.assertAlmostEqual(found.distances[0], 0.25, delta=0.01)
        self.assertEqual(found.at_least, 2)
        for share, modes in ((0.995, 2), (1.005, 1)):
            radius = share * found.distances[0]
            confidence = 1.0 - 2.0 * math.exp(-200.0 * radius**2)
            result = count_modes(sample, confidence, seed=1, replicates=1)
            self.assertEqual(result.at_least, modes)

    def test_distance_of_a_small_sample(self):
        """The distance is the radius at which one mode becomes possible."""
        # Values 0, 1, 2, 3 are as near to one mode as four values can be.
        self.assertAlmostEqual(_Band([0.0, 1.0, 2.0, 3.0]).distance(1), 0.125)
        # Two pairs: the slopes 1/4, 1/36, 1/4 need a change of the middle.
        values = [0.0, 1.0, 10.0, 11.0]
        band = _Band(values)
        exact = band.distance(1)
        self.assertGreater(exact, 0.125)
        self.assertEqual(len(band.modes(exact * (1.0 + 1e-5))), 1)
        self.assertEqual(len(band.modes(exact * (1.0 - 1e-5))), 2)
        self.assertAlmostEqual(band.distance(2), 0.125)

    def test_large_samples_are_scaled(self):
        """Long samples are compared with shorter uniform ones."""
        rng = random.Random(4)
        found = count_modes([rng.random() for _ in range(3000)], seed=5, replicates=39)
        self.assertGreater(found.p_value, 0.05)
        self.assertEqual(found.size, 3000)
        two = [rng.gauss(rng.choice((-1.35, 1.35)), 1.0) for _ in range(4000)]
        self.assertLessEqual(count_modes(two, seed=5, replicates=39).p_value, 0.05)

    def test_rounded_values(self):
        """Few ties are accepted, coarse rounding is refused."""
        rng = random.Random(5)
        fine = [round(rng.gauss(0.0, 1.0), 2) for _ in range(200)]
        self.assertEqual(count_modes(fine, seed=1, replicates=19).at_least, 1)
        coarse = [float(round(rng.gauss(0.0, 1.0))) for _ in range(200)]
        with self.assertRaises(ValueError):
            count_modes(coarse)

    def test_refusals(self):
        """Wrong arguments are refused."""
        for sample in ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, math.nan]):
            with self.assertRaises(ValueError):
                count_modes(sample)
        with self.assertRaises(ValueError):
            count_modes([1.0, 2.0, 3.0, 4.0], 1.0)


if __name__ == "__main__":
    unittest.main()
