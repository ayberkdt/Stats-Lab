"""Subspaces as points, spaces between parameters, and models with a bound for all."""

import math
import random
import unittest

from uncertis.dynamics.reduction import (
    LinearSystem,
    SpaceFamily,
    SystemFamily,
    balanced_truncation,
    project,
    reduce_family,
)
from uncertis.numerics.linalg import matmul, transpose
from uncertis.numerics.optimize import Grassmann, riemannian_trust_region


def _flat(rows):
    return tuple(float(v) for row in rows for v in row)


def _drawn(rng, manifold, size=1.0):
    """Return a random point and a random tangent vector of a certain size."""
    n, p = manifold.shape
    x = manifold.spanned([[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(p)])
    v = manifold.project_tangent(x, [rng.gauss(0.0, 1.0) for _ in range(n * p)])
    length = math.hypot(*v)
    return x, tuple(size * a / length for a in v)


def _same(manifold, x, y):
    """Return the largest entry of the difference of both projections."""
    a, b = (matmul(m, transpose(m)) for m in map(manifold.as_matrix, (x, y)))
    return max(
        abs(p - q) for r, s in zip(a, b, strict=True) for p, q in zip(r, s, strict=True)
    )


class GrassmannTests(unittest.TestCase):
    """Shortest ways, angles and mean values of subspaces."""

    def test_known_angles(self):
        """Two planes in four dimensions with the angles 0.3 and 1.2."""
        space = Grassmann(4, 2)
        a, b = 0.3, 1.2
        x = _flat([[1, 0], [0, 1], [0, 0], [0, 0]])
        y = _flat(
            [[math.cos(a), 0], [0, math.cos(b)], [math.sin(a), 0], [0, math.sin(b)]]
        )
        for basis in ([[1, 0], [0, 1]], [[0.6, -0.8], [0.8, 0.6]]):
            turned = _flat(matmul(space.as_matrix(y), tuple(map(tuple, basis))))
            angles = space.principal_angles(x, turned)
            self.assertAlmostEqual(angles[0], a, places=14)
            self.assertAlmostEqual(angles[1], b, places=14)
            self.assertAlmostEqual(
                space.distance(x, turned), math.hypot(a, b), places=14
            )
            way = space.logarithm(x, turned)
            for v, w in zip(way, [0, 0, 0, 0, a, 0, 0, b], strict=True):
                self.assertAlmostEqual(v, w, places=14)
        self.assertEqual(space.dimension, 4)
        self.assertEqual(space.name, "grassmann")

    def test_there_and_back(self):
        """The logarithm is the inverse of the exponential, also for tiny ways."""
        rng = random.Random(1)
        for size in (1e-9, 1e-4, 0.5, 1.5):
            for n, p in ((3, 1), (5, 2), (7, 4)):
                space = Grassmann(n, p)
                x, v = _drawn(rng, space, size)
                y = space.exponential(x, v)
                space.check_point(y)
                self.assertAlmostEqual(space.distance(x, y), size, delta=1e-14)
                way = space.logarithm(x, y)
                for a, b in zip(way, v, strict=True):
                    self.assertAlmostEqual(a, b, delta=2e-15)
                # The way leaves the space at a right angle, also if it is tiny.
                rest = space.project_tangent(x, way)
                for a, b in zip(way, rest, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-13 * size)

    def test_right_angle(self):
        """Orthogonal directions have no unique shortest way."""
        space = Grassmann(3, 1)
        with self.assertRaises(ValueError):
            space.logarithm((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        self.assertAlmostEqual(
            space.distance((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), 0.5 * math.pi
        )

    def test_transport(self):
        """Vectors keep their lengths and angles, and the way stays a way."""
        rng = random.Random(2)
        space = Grassmann(6, 3)
        x, v = _drawn(rng, space, 1.1)
        w = _drawn(rng, space)[1]
        w = space.project_tangent(x, w)
        # Another basis of the space at the end of the way.
        end = space.as_matrix(space.exponential(x, v))
        mixed = ((2.0, 1.0, 0.0), (0.0, 1.0, 1.0), (0.5, 0.0, 1.0))
        y = space.spanned(transpose(matmul(end, mixed)))
        first, second = space.transport(x, y, v), space.transport(x, y, w)
        space.check_tangent(y, first)
        self.assertAlmostEqual(space.norm(y, second), space.norm(x, w), places=13)
        self.assertAlmostEqual(
            space.inner(y, first, second), space.inner(x, v, w), places=13
        )
        # The way back starts against the direction in which the way arrived.
        for a, b in zip(space.logarithm(y, x), first, strict=True):
            self.assertAlmostEqual(a, -b, places=12)

    def test_derivatives(self):
        """The second derivative is the change of the slope along a way."""
        rng = random.Random(3)
        n, p = 5, 2
        space = Grassmann(n, p)
        a = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
        a = tuple(tuple(a[i][j] + a[j][i] for j in range(n)) for i in range(n))

        def image(x):
            return _flat(matmul(a, space.as_matrix(x)))

        def value(x):
            return 0.5 * sum(p * q for p, q in zip(x, image(x), strict=True))

        x, v = _drawn(rng, space)
        bend = space.riemannian_hvp(x, v, image(x), image(v))
        space.check_tangent(x, bend)
        h = 1e-4
        ahead, behind = (
            value(space.exponential(x, [s * h * c for c in v])) for s in (1.0, -1.0)
        )
        self.assertAlmostEqual(
            space.inner(x, v, bend),
            (ahead - 2.0 * value(x) + behind) / h**2,
            delta=1e-5,
        )

    def test_optimizer(self):
        """The space of the largest eigenvalues is found by the trust region."""
        n, p = 6, 2
        space = Grassmann(n, p)
        values = [5.0, 4.0, 1.0, 0.5, -1.0, -2.0]

        def objective(x):
            m = space.as_matrix(x)
            return -0.5 * sum(
                d * v * v for d, row in zip(values, m, strict=True) for v in row
            )

        def gradient(x):
            m = space.as_matrix(x)
            return _flat(
                [[-d * v for v in row] for d, row in zip(values, m, strict=True)]
            )

        start = _drawn(random.Random(4), space)[0]
        found = riemannian_trust_region(
            space, objective, gradient, lambda _, v: gradient(v), start
        )
        best = _flat([[float(i == j) for j in range(p)] for i in range(n)])
        self.assertLess(space.distance(found.x, best), 1e-6)

    def test_mean(self):
        """The mean of spaces around one space is that space."""
        rng = random.Random(5)
        space = Grassmann(5, 2)
        x, v = _drawn(rng, space, 0.6)
        points = [space.exponential(x, [s * a for a in v]) for s in (-1.0, 1.0)]
        self.assertLess(_same(space, space.mean(points), x), 1e-12)
        third = space.exponential(x, [a / 3.0 for a in v])
        self.assertLess(_same(space, space.mean(points, [1.0, 2.0]), third), 1e-12)
        with self.assertRaises(ValueError):
            space.mean([])
        with self.assertRaises(ValueError):
            space.mean(points, [0.0, 0.0])

    def test_refusals(self):
        """Dependent columns and vectors inside of the space are refused."""
        space = Grassmann(3, 2)
        with self.assertRaises(ValueError):
            space.spanned([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
        with self.assertRaises(ValueError):
            space.spanned([[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            Grassmann(2, 3)
        x = _flat([[1, 0], [0, 1], [0, 0]])
        with self.assertRaises(ValueError):
            space.check_tangent(x, _flat([[0, 1], [0, 0], [0, 0]]))


class SpaceFamilyTests(unittest.TestCase):
    """Spaces between given parameters."""

    def test_turning_plane(self):
        """A plane that turns evenly is met exactly at all angles."""

        def exact(t):
            return [[math.cos(t), math.sin(t), 0.0], [0.0, 0.0, 1.0]]

        family = SpaceFamily([0.0, 0.5, 1.2], [exact(t) for t in (0.0, 0.5, 1.2)])
        space = family.manifold
        for t in (0.0, 0.2, 0.5, 0.9, 1.2, 1.4):
            found = family.space(t)
            self.assertLess(
                _same(
                    space,
                    _flat(zip(*found, strict=True)),
                    _flat(zip(*exact(t), strict=True)),
                ),
                1e-12,
            )
        self.assertAlmostEqual(family.angles[0], 0.5)
        self.assertAlmostEqual(family.angles[2], 0.7)
        near = _flat(zip(*family.nearest(0.8), strict=True))
        self.assertLess(_same(space, near, _flat(zip(*exact(0.5), strict=True))), 1e-14)

    def test_weights(self):
        """The shares reproduce linear functions and the natural spline."""
        line = [[1.0, 0.0]]
        family = SpaceFamily([0.0, 1.0, 3.0, 4.0], [line] * 4)
        for t in (-1.0, 0.0, 0.4, 2.0, 3.7, 5.0):
            w = family.weights(t)
            self.assertAlmostEqual(sum(w), 1.0, places=12)
            self.assertAlmostEqual(
                sum(a * b for a, b in zip(w, (0.0, 1.0, 3.0, 4.0), strict=True)),
                t,
                places=11,
            )
        # Natural spline through (0, 1, 0) at 0, 1, 2: 1.5 t - 0.5 t^3 on the left.
        spline = SpaceFamily([0.0, 1.0, 2.0], [line] * 3)
        self.assertAlmostEqual(spline.weights(0.5)[1], 0.75 - 0.0625, places=12)
        plane = SpaceFamily([(0, 0), (1, 0), (0, 2), (1, 2), (0.5, 1)], [line] * 5)
        w = plane.weights((0.3, 1.5))
        self.assertAlmostEqual(w[1] + w[3] + 0.5 * w[4], 0.3, places=11)
        self.assertAlmostEqual(2.0 * (w[2] + w[3]) + w[4], 1.5, places=11)
        flat = SpaceFamily([(0, 0), (1, 1)], [line] * 2)
        self.assertAlmostEqual(sum(flat.weights((0.2, 0.9))), 1.0, places=12)

    def test_refusals(self):
        """Spaces need one shape and different parameters."""
        line = [[1.0, 0.0]]
        for parameters, spaces in (
            ([0.0], [line]),
            ([0.0, 0.0], [line, line]),
            ([0.0, 1.0], [line, [[1.0, 0.0, 0.0]]]),
            ([0.0, (1.0, 2.0)], [line, line]),
            ([0.0, 1.0], [line, [[0.0, 1.0]]]),
        ):
            with self.assertRaises(ValueError):
                SpaceFamily(parameters, spaces)
        with self.assertRaises(ValueError):
            SpaceFamily([0.0, 1.0], [line, [[1.0, 0.1]]]).weights((0.0, 1.0))


def _rod(ratio, n=24):
    """Return a rod whose middle third conducts differently."""
    parts = [ratio if n // 3 <= i < 2 * n // 3 else 1.0 for i in range(n + 1)]
    a = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j, k in ((i - 1, parts[i]), (i + 1, parts[i + 1])):
            a[i][i] -= k * n**2
            if 0 <= j < n:
                a[i][j] += k * n**2
    inputs = [[float(n) * (i == 0)] for i in range(n)]
    outputs = [
        [float(j == n // 2) for j in range(n)],
        [float(j == n - 3) for j in range(n)],
    ]
    return LinearSystem(a, inputs, outputs)


def _error(one, two):
    """Return the largest difference of two transfer functions on some frequencies."""
    worst = 0.0
    for k in range(-8, 17):
        s = 1j * 10.0 ** (0.25 * k)
        a, b = one.transfer(s), two.transfer(s)
        worst = max(
            worst, math.hypot(*(abs(p[0] - q[0]) for p, q in zip(a, b, strict=True)))
        )
    return worst


class InterpolatedModelTests(unittest.TestCase):
    """Models in spaces between given parameters."""

    @classmethod
    def setUpClass(cls):
        """Reduce the rod for five ratios on an even logarithmic scale."""
        cls.at = [-1.0, -0.5, 0.0, 0.5, 1.0]
        cls.given = [balanced_truncation(_rod(10.0**e), order=4) for e in cls.at]
        cls.family = SpaceFamily(
            cls.at, [m.lift for m in cls.given], [m.restriction for m in cls.given]
        )

    def test_given_models(self):
        """At a given ratio the reduced model comes back."""
        for e, given in zip(self.at, self.given, strict=True):
            model = self.family.model(_rod(10.0**e), e)
            self.assertLess(_error(model, given.model), 1e-9)

    def test_between(self):
        """Between them it is nearly as good as a model made for that ratio."""
        one = SpaceFamily(self.at, [m.lift for m in self.given])
        for e in (-0.8, -0.3, 0.2, 0.7):
            system = _rod(10.0**e)
            best = balanced_truncation(system, order=4)
            found = _error(self.family.model(system, e), system)
            self.assertLess(found, 3.0 * _error(best.model, system))
            # The nearest given model, and the projection without tests.
            near = min(range(5), key=lambda k: abs(self.at[k] - e))
            self.assertLess(found, 0.3 * _error(self.given[near].model, system))
            self.assertLess(found, 0.5 * _error(one.model(system, e), system))

    def test_mass(self):
        """A mass matrix changes nothing if the system is written with it."""
        weights = [1.0 + 0.5 * (i % 3) for i in range(24)]

        def heavy(system):
            return LinearSystem(
                [
                    [w * v for v in r]
                    for w, r in zip(weights, system.state, strict=True)
                ],
                [
                    [w * v for v in r]
                    for w, r in zip(weights, system.inputs, strict=True)
                ],
                system.outputs,
                mass=[[w * (i == j) for j in range(24)] for i, w in enumerate(weights)],
            )

        given = [balanced_truncation(heavy(_rod(10.0**e)), order=4) for e in self.at]
        family = SpaceFamily(
            self.at, [m.lift for m in given], [m.restriction for m in given]
        )
        for e in (-1.0, 0.2):
            found = family.model(heavy(_rod(10.0**e)), e)
            other = self.family.model(_rod(10.0**e), e)
            self.assertLess(_error(found, other), 1e-4 if e == 0.2 else 1e-6)

    def test_refusals(self):
        """Spaces that do not fit to their tests give no model."""
        lifts = [[[1.0, 0.0, 0.0]], [[1.0, 0.1, 0.0]]]
        tests = [[[0.0, 1.0, 0.0]], [[0.0, 1.0, 0.0]]]
        family = SpaceFamily([0.0, 1.0], lifts, tests)
        falling = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        system = LinearSystem(falling, [[1.0], [1.0], [1.0]], [[1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            family.model(system, 0.0)
        with self.assertRaises(ValueError):
            family.model(_rod(1.0), 0.0)
        with self.assertRaises(ValueError):
            SpaceFamily([0.0, 1.0], lifts, [[[1.0, 0.0]], [[0.0, 1.0]]])
        # The tests turn the sign of a motion that grows without its partner.
        state = [[-1.0, 4.0], [0.0, -2.0]]
        turned = SpaceFamily(
            [0.0, 1.0], [[[1.0, 1.0]], [[1.0, 1.1]]], [[[1.0, 0.0]], [[1.0, 0.1]]]
        )
        with self.assertRaises(ValueError):
            turned.model(LinearSystem(state, [[1.0], [1.0]], [[1.0, 0.0]]), 0.0)


class ModelFamilyTests(unittest.TestCase):
    """One space for all parameters with a bound."""

    @classmethod
    def setUpClass(cls):
        """Collect one family for all tests."""
        cls.family = reduce_family(_rod, [0.2, 0.5, 1.0, 2.0, 5.0], 1e-5)

    def test_bounds_at_new_parameters(self):
        """Every new model is nearer to the large one than its bound says."""
        self.assertTrue(self.family.converged)
        self.assertLess(len(self.family.chosen), 5)
        for ratio in (0.3, 0.8, 1.4, 4.0):
            model = self.family.at(ratio, tolerance=1e-3)
            true = _error(_rod(ratio), model.model)
            self.assertLessEqual(true, model.error)
            self.assertLessEqual(model.error, 1e-3)
            self.assertLess(model.order, 8)
            self.assertLess(model.error, 30.0 * true)
            # The bound contains the error of the projection.
            direct = balanced_truncation(_rod(ratio), order=model.order)
            self.assertLess(model.error, 1.2 * direct.error + 2e-5)

    def test_columns_for_the_full_state(self):
        """Lift and restriction belong to the large system."""
        model, system = self.family.at(1.7, order=5), _rod(1.7)

        def product(a, b):
            return math.fsum(p * q for p, q in zip(a, b, strict=True))

        for i, test in enumerate(model.restriction):
            for k, column in enumerate(model.lift):
                self.assertAlmostEqual(product(test, column), float(i == k), places=9)
                moved = [product(row, column) for row in system.state]
                self.assertAlmostEqual(
                    product(test, moved) / model.model.state[i][k], 1.0, places=6
                )
        for row, small in zip(system.outputs, model.model.outputs, strict=True):
            for column, value in zip(model.lift, small, strict=True):
                self.assertAlmostEqual(product(row, column), value, places=9)

    def test_choice(self):
        """The next system is the one with the largest bound."""
        candidates = [0.2, 0.5, 1.0, 2.0, 5.0]
        first = reduce_family(_rod, candidates, 1e-5, largest=1)
        self.assertEqual(first.chosen, (1.0,))
        bounds = [project(_rod(p), first.space).gain_error for p in candidates]
        self.assertAlmostEqual(first.bound, max(bounds), places=12)
        self.assertEqual(self.family.chosen[1], candidates[bounds.index(max(bounds))])

    def test_error_of_the_space(self):
        """A poor space is part of the bound, also if no state is left out."""
        poor = reduce_family(_rod, [0.2, 5.0], 1e-9, directions=1, largest=1)
        self.assertEqual(len(poor.space), 2)
        for ratio in (0.5, 2.0):
            model = poor.at(ratio, order=2)
            true = _error(_rod(ratio), model.model)
            self.assertGreater(true, 1e-4)
            self.assertLessEqual(true, model.error)

    def test_limits(self):
        """A limit that is too small is reported and not hidden."""
        poor = reduce_family(_rod, [0.2, 5.0], 1e-9, directions=1, largest=1)
        self.assertFalse(poor.converged)
        self.assertGreater(poor.bound, 1e-9)
        with self.assertRaises(ValueError):
            poor.at(1.0, tolerance=1e-9)
        with self.assertRaises(ValueError):
            reduce_family(_rod, [], 1e-3)

        def growing(ratio):
            system = _rod(ratio, 6)
            state = [
                [v + 1e4 * (j == i + 1) for j, v in enumerate(row)]
                for i, row in enumerate(system.state)
            ]
            return LinearSystem(state, system.inputs, system.outputs)

        with self.assertRaises(ValueError):
            reduce_family(growing, [1.0], 1e-3)


def _parts(n=18):
    """Return conduction in two halves of a rod, and a flow along it."""
    halves = [[[0.0] * n for _ in range(n)] for _ in range(2)]
    for i in range(n + 1):
        half = halves[0] if i <= n // 2 else halves[1]
        for a in (i - 1, i):
            for b in (i - 1, i):
                if 0 <= a < n and 0 <= b < n:
                    half[a][b] -= float(n * n) * (1.0 if a == b else -1.0)
    flow = [
        [0.5 * n * ((j == i - 1) - (j == i + 1)) for j in range(n)] for i in range(n)
    ]
    return halves[0], halves[1], flow


class SystemFamilyTests(unittest.TestCase):
    """Bounds from tables, whose cost does not depend on the size of the systems."""

    @classmethod
    def setUpClass(cls):
        """Collect one family with a flow and a mass matrix."""
        n = 18
        heat = [[float(n) * (i == 1)] for i in range(n)]
        seen = [[float(j == n - 3) for j in range(n)]]
        mass = [[(1.0 + 0.5 * (i > 9)) * (i == j) for j in range(n)] for i in range(n)]
        cls.systems = SystemFamily(
            _parts(), lambda p: (1.0, p[0], p[1]), heat, seen, mass=mass
        )
        candidates = [(k, v) for k in (0.3, 1.0, 3.0) for v in (0.0, 2.0)]
        cls.family = reduce_family(cls.systems, candidates, 1e-5)

    def test_sum(self):
        """The system is the weighted sum of its parts."""
        found = self.systems((2.0, 0.5)).state.to_dense(max_entries=1000)
        for i, row in enumerate(found):
            for j, value in enumerate(row):
                known = sum(
                    t * part[i][j]
                    for t, part in zip((1.0, 2.0, 0.5), _parts(), strict=True)
                )
                self.assertAlmostEqual(value, known, places=9)

    def test_bounds(self):
        """The bound from tables holds and is close to that of a new projection."""
        for p in ((0.4, 1.0), (1.5, 0.3), (2.7, 1.9), (0.3, -1.0)):
            system = self.systems(p)
            model = self.family.at(p, order=4)
            self.assertLessEqual(_error(system, model.model), model.error)
            direct = project(system, self.family.space)
            tables = self.family._tables.project(p)
            self.assertGreaterEqual(tables.gain_error, 0.99 * direct.gain_error)
            self.assertLess(tables.gain_error, 12.0 * direct.gain_error)
            for one, two in (
                (tables.model.state, direct.model.state),
                (tables.model.inputs, direct.model.inputs),
            ):
                for a, b in zip(_flat(one), _flat(two), strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-8 * (1.0 + abs(b)))
            low, high = system.noise_deviation()[0]
            other = tables.model.noise_deviation()[0]
            self.assertLessEqual(other[0] - high, tables.noise_error)
            self.assertLessEqual(low - other[1], tables.noise_error)

    def test_columns_are_optional(self):
        """The columns for the full state can be left out."""
        full = self.family.at((1.2, 0.4), order=3)
        small = self.family.at((1.2, 0.4), order=3, columns=False)
        self.assertEqual(small.model, full.model)
        self.assertEqual((small.lift, small.restriction), ((), ()))
        self.assertEqual(len(full.lift[0]), 18)

    def test_poor_space(self):
        """The tables keep the bound if the space is poor or the energy differs."""
        poor = reduce_family(self.systems, [(1.0, 0.0)], 1e-12, directions=1, largest=1)
        for p in ((0.1, 0.0), (1.0, 3.0), (10.0, 0.0)):
            model = poor.at(p, order=2)
            true = _error(self.systems(p), model.model)
            self.assertGreater(true, 1e-5)
            self.assertLessEqual(true, model.error)
            direct = project(self.systems(p), poor.space)
            self.assertGreaterEqual(
                poor._tables.project(p).gain_error, 0.999 * direct.gain_error
            )

    def test_reference(self):
        """At a chosen system the tables give the bound of a new projection."""
        p = (1.5, 2.0)
        poor = reduce_family(self.systems, [p], 1e-12, directions=1, largest=1)
        direct = project(self.systems(p), poor.space)
        tables = poor._tables.project(p)
        for a, b in (
            (tables.gain_error, direct.gain_error),
            (tables.noise_error, direct.noise_error),
        ):
            self.assertAlmostEqual(a / b, 1.0, places=6)

    def test_refusals(self):
        """Parts that add energy, negative shares, and wrong numbers of shares."""
        with self.assertRaises(ValueError):
            self.family.at((-0.5, 0.0), order=2)
        first, second, _ = _parts()
        both = [
            [a + b for a, b in zip(r, q, strict=True)]
            for r, q in zip(first, second, strict=True)
        ]
        odd = SystemFamily(
            (first, both),
            lambda p: (1.0 - p, p),
            self.systems.inputs,
            self.systems.outputs,
        )
        with self.assertRaises(ValueError):
            reduce_family(odd, [2.0], 1e-3)
        one, two = [[-1.0, 0.0], [0.0, 1.0]], [[-1.0, 0.0], [0.0, -3.0]]
        heat, seen = [[1.0], [1.0]], [[1.0, 1.0]]
        growing = SystemFamily((one, two), lambda p: (p, 1.0), heat, seen)
        with self.assertRaises(ValueError):
            reduce_family(growing, [0.5], 1e-3)
        wrong = SystemFamily((one, two), lambda p: (p,), heat, seen)
        with self.assertRaises(ValueError):
            wrong(1.0)
        with self.assertRaises(ValueError):
            SystemFamily((), lambda p: (), heat, seen)
        # A part that is positive semidefinite, but not by the sizes of its entries.
        dense = [[-1.0, 0.9, 0.9], [0.9, -1.0, -0.8], [0.9, -0.8, -1.0]]
        rest = [[-0.1 * (i == j) for j in range(3)] for i in range(3)]
        fine = SystemFamily(
            (dense, rest), lambda p: (p, 1.0), [[1.0], [0.0], [0.0]], [[0.0, 0.0, 1.0]]
        )
        found = reduce_family(fine, [1.0, 2.0], 1e-6)
        model = found.at(1.5, order=1)
        self.assertLessEqual(_error(fine(1.5), model.model), model.error)


if __name__ == "__main__":
    unittest.main()
