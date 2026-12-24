"""Tests of convex sets against vertices, sampled points and exact programs."""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.numerics.sets import (
    ConstrainedZonotope,
    Ellipsoid,
    HalfSpaces,
    Relation,
    SumOfImages,
)
from uncertis.numerics.sets._program import box_program
from uncertis.numerics.verified import Interval, Zonotope

Rows = list[list[float]]


def corners(normals: Rows, levels: Sequence[float]) -> list[tuple[float, float]]:
    """Return the corners of a polygon by trying all pairs of edges."""
    found = []
    for (a, k), (b, m) in itertools.combinations(
        list(zip(normals, levels, strict=True)), 2
    ):
        size = a[0] * b[1] - a[1] * b[0]
        if abs(size) < 1e-9:
            continue
        x = (k * b[1] - m * a[1]) / size
        y = (a[0] * m - b[0] * k) / size
        if all(
            h[0] * x + h[1] * y <= v + 1e-9
            for h, v in zip(normals, levels, strict=True)
        ):
            found.append((x, y))
    return found


def polygon(rng: random.Random) -> tuple[Rows, list[float], ConstrainedZonotope]:
    """Return a random polygon as inequalities and as a set."""
    box = [(-rng.uniform(0.5, 2.0), rng.uniform(0.5, 2.0)) for _ in range(2)]
    normals = [[rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)] for _ in range(3)]
    levels = [rng.uniform(0.1, 1.2) for _ in range(3)]
    found = ConstrainedZonotope.from_halfspaces(normals, levels, box)
    sides = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]
    ends = [box[0][1], -box[0][0], box[1][1], -box[1][0]]
    return [*normals, *sides], [*levels, *ends], found


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return a scalar product."""
    return math.fsum(p * q for p, q in zip(a, b, strict=True))


def direction(rng: random.Random, n: int = 2) -> list[float]:
    """Return a random direction."""
    return [rng.gauss(0.0, 1.0) for _ in range(n)]


class ProgramTests(unittest.TestCase):
    """The linear program behind the support functions."""

    def test_any_multipliers_give_a_bound(self) -> None:
        """The bound is right for poor multipliers and tight for the computed ones."""
        rng = random.Random(3)
        for _ in range(40):
            self.one_program(rng)

    def one_program(self, rng: random.Random) -> None:
        """Check the bounds of one random program."""
        m, n = rng.randint(1, 5), rng.randint(6, 15)
        columns = [direction(rng, m) for _ in range(n)]
        widths = [rng.uniform(0.0, 2.0) for _ in range(n)]
        inside = [w * rng.uniform(-0.9, 0.9) for w in widths]
        right = [
            math.fsum(c[i] * z for c, z in zip(columns, inside, strict=True))
            for i in range(m)
        ]
        gain = direction(rng, n)

        def bound(y: Sequence[float]) -> float:
            """Return ``b'y + sum w |r - A'y|``."""
            return dot(right, y) + math.fsum(
                w * abs(r - dot(c, y))
                for w, r, c in zip(widths, gain, columns, strict=True)
            )

        z, y = box_program(columns, right, gain, widths)
        value = dot(gain, z)
        self.assertAlmostEqual(bound(y), value, delta=1e-8)
        self.assertGreaterEqual(value, dot(gain, inside) - 1e-9)
        for _ in range(5):
            self.assertGreaterEqual(bound(direction(rng, m)), value - 1e-9)

    def test_point_in_the_middle(self) -> None:
        """Without a gain the distances to all bounds have the largest product."""
        # ``z_1 + z_2 = 1`` with ``|z_1| <= 1`` and ``|z_2| <= 3``.
        z, _ = box_program([[1.0], [1.0]], [1.0], None, [1.0, 3.0])
        self.assertAlmostEqual(z[0] + z[1], 1.0, delta=1e-9)
        slope = 2.0 * z[0] / (1.0 - z[0] ** 2) - 2.0 * z[1] / (9.0 - z[1] ** 2)
        self.assertAlmostEqual(slope, 0.0, delta=1e-2)


class ConstrainedZonotopeTests(unittest.TestCase):
    """Bounded polyhedra."""

    def test_support_of_polygons(self) -> None:
        """The bound equals the largest value at a corner, and is never below it."""
        rng = random.Random(1)
        for _ in range(60):
            normals, levels, found = polygon(rng)
            points = corners(normals, levels)
            for _ in range(4):
                d = direction(rng)
                exact = max(dot(d, p) for p in points)
                self.assertGreaterEqual(found.support(d), exact - 1e-12)
                self.assertLess(found.support(d), exact + 1e-7)
            self.assertIs(found.relation, Relation.EXACT)

    def test_operations(self) -> None:
        """Images, sums, products and intersections have the known support functions."""
        rng = random.Random(2)
        for _ in range(40):
            normals, levels, first = polygon(rng)
            others, ends, second = polygon(rng)
            a, b = corners(normals, levels), corners(others, ends)
            matrix = [direction(rng), direction(rng)]
            shift = direction(rng)
            d = direction(rng)
            image = [
                [dot(row, p) + s for row, s in zip(matrix, shift, strict=True)]
                for p in a
            ]
            cases = [
                (first.linear_map(matrix, shift), max(dot(d, p) for p in image)),
                (
                    first.plus(second),
                    max(dot(d, p) for p in a) + max(dot(d, p) for p in b),
                ),
                (
                    first.meet(second),
                    max(
                        dot(d, p)
                        for p in corners([*normals, *others], [*levels, *ends])
                    ),
                ),
            ]
            for found, exact in cases:
                self.assertAlmostEqual(found.support(d), exact, delta=1e-7)
                self.assertGreaterEqual(found.support(d), exact - 1e-11)
            pair = first.times(second)
            e = direction(rng, 4)
            exact = max(dot(e[:2], p) for p in a) + max(dot(e[2:], p) for p in b)
            self.assertAlmostEqual(pair.support(e), exact, delta=1e-7)

    def test_meet_with_a_matrix(self) -> None:
        """States with a measured sum are cut out of a box in three dimensions."""
        box = ConstrainedZonotope.from_box([(-1.0, 1.0)] * 3)
        measured = ConstrainedZonotope.from_box([(1.9, 2.0)])
        found = box.meet(measured, [[1.0, 1.0, 0.0]])
        self.assertAlmostEqual(-found.support([-1.0, 0.0, 0.0]), 0.9, delta=1e-9)
        self.assertAlmostEqual(found.support([0.0, 0.0, 1.0]), 1.0, delta=1e-9)
        self.assertTrue(box.meet(measured, [[0.5, 0.5, 0.0]]).is_empty())

    def test_points_are_decided(self) -> None:
        """Points inside and outside are proved to be so."""
        rng = random.Random(4)
        for _ in range(25):
            normals, levels, found = polygon(rng)
            middle = found.some_point()
            assert middle is not None
            self.assertTrue(found.contains(middle))
            for _ in range(8):
                x = [rng.uniform(-2.0, 2.0) for _ in range(2)]
                room = min(k - dot(h, x) for h, k in zip(normals, levels, strict=True))
                if abs(room) > 1e-6:
                    self.assertIs(found.contains(x), room > 0.0)

    def test_emptiness_is_proved(self) -> None:
        """Nearly touching half-spaces are told apart."""
        box = [(-1.0, 1.0)] * 2
        for gap in (1e-6, 1e-9):
            normals = [[1.0, 1.0], [-1.0, -1.0]]
            apart = ConstrainedZonotope.from_halfspaces(normals, [0.3, -0.3 - gap], box)
            thin = ConstrainedZonotope.from_halfspaces(normals, [0.3, -0.3 + gap], box)
            self.assertIs(apart.is_empty(), True)
            self.assertEqual(apart.support([1.0, 0.0]), -math.inf)
            self.assertIsNone(apart.some_point())
            self.assertIs(thin.is_empty(), False)

    def test_points_beside_a_flat_set(self) -> None:
        """The smallest distance from a line is never taken for a point on it."""
        line = ConstrainedZonotope((0.0, 0.0), ((1.0, 1.0),))
        self.assertIsNot(line.contains([0.3, 0.3]), False)
        self.assertIsNot(line.contains([0.3, math.nextafter(0.3, 1.0)]), True)
        self.assertIs(line.contains([0.3, 0.3 + 1e-9]), False)

    def test_exact_conditions_are_solvable(self) -> None:
        """Equations without slack are solved with a proof."""
        rng = random.Random(8)
        for _ in range(20):
            generators = [direction(rng, 3) for _ in range(10)]
            conditions = [direction(rng, 4) for _ in range(10)]
            e = [rng.uniform(-0.8, 0.8) for _ in range(10)]
            levels = [
                math.fsum(c[i] * v for c, v in zip(conditions, e, strict=True))
                for i in range(4)
            ]
            found = ConstrainedZonotope(
                (0.0, 0.0, 0.0), tuple(generators), tuple(conditions), tuple(levels)
            )
            self.assertIs(found.is_empty(), False)
            x = [
                math.fsum(g[i] * v for g, v in zip(generators, e, strict=True))
                for i in range(3)
            ]
            self.assertTrue(found.contains(x))

    def test_reductions_are_larger(self) -> None:
        """A simpler set contains the old one, says so, and is not much larger."""
        rng = random.Random(6)
        growth = []
        for _ in range(25):
            _, _, first = polygon(rng)
            _, _, second = polygon(rng)
            found = first.plus(second)
            small = found.reduced(3, 3)
            self.assertLessEqual(len(small.generators), 3)
            self.assertLessEqual(len(small.levels), 3)
            self.assertIs(small.relation, Relation.OUTER)
            for _ in range(5):
                d = direction(rng)
                self.assertGreaterEqual(small.support(d), found.support(d) - 1e-7)
                growth.append(small.support(d) / found.support(d))
        self.assertLess(sum(growth) / len(growth), 1.6)
        self.assertIs(found.reduced(100).relation, Relation.EXACT)

    def test_rounding_goes_outward(self) -> None:
        """The images of exact points stay inside after a hundred turns."""
        c, s = math.cos(0.7), math.sin(0.7)
        turn = ((c, -s), (s, c))
        found = ConstrainedZonotope.from_box([(0.1, 0.3), (-0.2, 0.7)])
        for _ in range(100):
            found = found.linear_map(turn)
        size = math.hypot(c, s) ** 100
        angle = 100.0 * math.atan2(s, c)
        x = [0.3, 0.7]
        moved = [
            size * (math.cos(angle) * x[0] - math.sin(angle) * x[1]),
            size * (math.sin(angle) * x[0] + math.cos(angle) * x[1]),
        ]
        self.assertGreater(min(found.padding), 0.0)
        self.assertLess(max(found.padding), 1e-9)
        self.assertLessEqual(len(found.generators), 12)
        self.assertLess(found.support([1.0, 0.0]), max(moved[0], 0.9))
        for d in ([1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]):
            self.assertGreaterEqual(found.support(d), dot(d, moved) - 1e-13)

    def test_zonotopes_of_the_other_package(self) -> None:
        """Both classes agree."""
        zonotope = Zonotope((1.0, 2.0), ((0.5, 0.1), (-0.2, 0.4)))
        found = ConstrainedZonotope.from_zonotope(zonotope)
        self.assertIn(
            found.support([1.0, -2.0]),
            zonotope.support([1.0, -2.0]) + Interval(-1e-15, 1e-15),
        )

    def test_outline(self) -> None:
        """The outline of a square is the square."""
        square = ConstrainedZonotope.from_box([(-1.0, 1.0), (0.0, 2.0)])
        found = sorted((round(x, 9), round(y, 9)) for x, y in square.outline(4))
        self.assertEqual(found, [(-1.0, 0.0), (-1.0, 2.0), (1.0, 0.0), (1.0, 2.0)])
        with self.assertRaises(ValueError):
            square.outline(2)

    def test_refusals(self) -> None:
        """Shapes that do not fit are refused."""
        with self.assertRaises(ValueError):
            ConstrainedZonotope((0.0,), ((1.0, 2.0),))
        with self.assertRaises(ValueError):
            ConstrainedZonotope((0.0,), ((1.0,),), (), (1.0,))
        with self.assertRaises(ValueError):
            ConstrainedZonotope((0.0,), padding=(-1.0,))
        box = ConstrainedZonotope.from_box([(0.0, 1.0)])
        with self.assertRaises(ValueError):
            box.plus(ConstrainedZonotope.from_box([(0.0, 1.0)] * 2))
        with self.assertRaises(ValueError):
            box.support([1.0, 2.0])


def random_ellipsoid(rng: random.Random, n: int, rank: int | None = None) -> Ellipsoid:
    """Return an ellipsoid from a random root of its matrix."""
    root = [direction(rng, rank or n) for _ in range(n)]
    shape = tuple(tuple(dot(p, q) for q in root) for p in root)
    return Ellipsoid(tuple(direction(rng, n)), shape)


def reach(e: Ellipsoid, d: Sequence[float]) -> float:
    """Return the support function from its formula."""
    square = dot(d, [dot(row, d) for row in e.shape])
    return dot(d, e.center) + math.sqrt(max(square, 0.0))


class EllipsoidTests(unittest.TestCase):
    """Ellipsoids and what fits into them."""

    def test_support_and_images(self) -> None:
        """Images are exact and rounded outward."""
        rng = random.Random(12)
        for _ in range(40):
            e = random_ellipsoid(rng, 3)
            d = direction(rng, 3)
            self.assertAlmostEqual(e.support(d), reach(e, d), delta=1e-12)
            self.assertGreaterEqual(e.support(d), reach(e, d))
            matrix = [direction(rng, 3) for _ in range(2)]
            q = direction(rng)
            turned = [dot(q, [row[j] for row in matrix]) for j in range(3)]
            image = e.linear_map(matrix, [1.0, 2.0])
            exact = reach(e, turned) + q[0] + 2.0 * q[1]
            self.assertAlmostEqual(image.support(q), exact, delta=1e-9)
            self.assertGreaterEqual(image.support(q), exact - 1e-13)

    def test_sums_are_covered(self) -> None:
        """The sum lies inside, and is touched in the chosen direction."""
        rng = random.Random(13)
        for _ in range(40):
            sets = [random_ellipsoid(rng, 3, rank) for rank in (3, 1, 2)]
            d = direction(rng, 3)
            plain = sets[0].plus(*sets[1:])
            tight = sets[0].plus(*sets[1:], direction=d)
            self.assertIs(plain.relation, Relation.OUTER)
            exact = math.fsum(reach(e, d) for e in sets)
            self.assertAlmostEqual(
                tight.support(d), exact, delta=1e-6 * abs(exact) + 1e-9
            )
            for _ in range(5):
                q = direction(rng, 3)
                total = math.fsum(reach(e, q) for e in sets)
                self.assertGreaterEqual(plain.support(q), total - 1e-12)
                self.assertGreaterEqual(tight.support(q), total - 1e-12)

    def test_common_points_are_covered(self) -> None:
        """Every point in both sets is in the result, for all shares."""
        rng = random.Random(14)
        first = Ellipsoid((0.0, 0.0), ((1.0, 0.3), (0.3, 0.5)))
        second = Ellipsoid((0.8, 0.2), ((0.6, -0.2), (-0.2, 1.0)))

        def inside(e: Ellipsoid, x: Sequence[float]) -> bool:
            """Return whether a point lies in a flat ellipsoid of two dimensions."""
            (a, b), (_, c) = e.shape
            u, v = x[0] - e.center[0], x[1] - e.center[1]
            size = a * c - b * b
            return (c * u * u - 2.0 * b * u * v + a * v * v) / size <= 1.0 + 1e-9

        common = [
            x
            for x in (
                [rng.uniform(-1.0, 2.0), rng.uniform(-1.0, 1.5)] for _ in range(3000)
            )
            if inside(first, x) and inside(second, x)
        ]
        self.assertGreater(len(common), 100)
        for share in (0.1, 0.5, 0.9):
            found = first.meet(second, share)
            assert found is not None
            self.assertTrue(all(inside(found, x) for x in common))
        far = Ellipsoid((5.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        self.assertIsNone(first.meet(far))

    def test_refusals(self) -> None:
        """Matrices must be symmetric and not negative."""
        with self.assertRaises(ValueError):
            Ellipsoid((0.0, 0.0), ((1.0, 0.5), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            Ellipsoid((0.0, 0.0), ((1.0, 2.0), (2.0, 1.0)))
        flat = Ellipsoid((0.0, 0.0), ((1.0, 0.0), (0.0, 0.0)))
        with self.assertRaises(ValueError):
            flat.meet(flat)


class CombinationTests(unittest.TestCase):
    """Sums of images, limits and labels."""

    def test_sum_of_different_sets(self) -> None:
        """A box, an ellipsoid and a shift are added without an approximation."""
        rng = random.Random(15)
        box = ConstrainedZonotope.from_box([(-1.0, 2.0)] * 2)
        for _ in range(30):
            e = random_ellipsoid(rng, 3)
            first = tuple(tuple(direction(rng)) for _ in range(3))
            second = tuple(tuple(direction(rng, 3)) for _ in range(3))
            found = SumOfImages(((first, box), (second, e)), (1.0, 2.0, 3.0))
            d = direction(rng, 3)
            u = [dot(d, [row[j] for row in first]) for j in range(2)]
            v = [dot(d, [row[j] for row in second]) for j in range(3)]
            exact = dot(d, (1.0, 2.0, 3.0)) + reach(e, v)
            exact += math.fsum(max(-x, 2.0 * x) for x in u)
            self.assertAlmostEqual(found.support(d), exact, delta=1e-11)
            self.assertGreaterEqual(found.support(d), exact)
            around = found.enclosed_by([d])
            self.assertAlmostEqual(around.support(d), exact, delta=1e-7)
            self.assertIs(around.relation, Relation.OUTER)

    def test_limits(self) -> None:
        """Margins tell how much room is left."""
        limits = HalfSpaces.from_box([(-1.0, 1.0), (-2.0, 2.0)])
        inside = ConstrainedZonotope.from_box([(0.0, 0.5), (-1.0, 1.0)])
        self.assertTrue(limits.encloses(inside))
        self.assertAlmostEqual(min(limits.margins(inside)), 0.5, delta=1e-12)
        self.assertFalse(
            limits.encloses(ConstrainedZonotope.from_box([(0.0, 1.1), (0.0, 1.0)]))
        )
        part = limits.within([(-3.0, 0.0), (-3.0, 0.0)])
        self.assertAlmostEqual(part.support([-1.0, -1.0]), 3.0, delta=1e-9)

    def test_labels(self) -> None:
        """An outer and an inner step together prove nothing."""
        exact, outer, inner = Relation.EXACT, Relation.OUTER, Relation.INNER
        self.assertIs(exact & outer, outer)
        self.assertIs(outer & outer, outer)
        self.assertIs(inner & exact, inner)
        self.assertIs(outer & inner, Relation.HEURISTIC)
        self.assertIs(Relation.HEURISTIC & exact, Relation.HEURISTIC)


if __name__ == "__main__":
    unittest.main()
