"""Tests of the linearization of Carleman and its bounds."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Callable, Sequence
from typing import Any

from uncertis.dynamics.operators import carleman_system
from uncertis.dynamics.operators.carleman import _Majorant

Field = Callable[[Sequence[Any]], Sequence[Any]]


def integrated(
    field: Field, start: Sequence[float], time: float, steps: int = 2000
) -> list[float]:
    """Return the solution from a method of Runge and Kutta of order four."""
    x, h = list(start), time / steps
    for _ in range(steps):
        a = field(x)
        b = field([v + 0.5 * h * s for v, s in zip(x, a, strict=True)])
        c = field([v + 0.5 * h * s for v, s in zip(x, b, strict=True)])
        d = field([v + h * s for v, s in zip(x, c, strict=True)])
        x = [
            v + h / 6.0 * (p + 2.0 * q + 2.0 * r + s)
            for v, p, q, r, s in zip(x, a, b, c, d, strict=True)
        ]
    return x


def spiral(x: Sequence[Any]) -> list[Any]:
    """Return a damped rotation with squares."""
    return [
        -0.5 * x[0] + 2.0 * x[1] + 0.1 * x[0] * x[1],
        -2.0 * x[0] - 0.5 * x[1] + 0.2 * x[0] ** 2,
    ]


def random_field(rng: random.Random, n: int, degree: int, forced: bool) -> Field:
    """Return a random polynomial vector field."""
    linear = [
        [rng.gauss(0.0, 0.5) - 0.8 * (i == j) for j in range(n)] for i in range(n)
    ]
    squares = [
        [[rng.gauss(0.0, 0.25) for _ in range(n)] for _ in range(n)] for _ in range(n)
    ]
    cubes = [[rng.gauss(0.0, 0.2) for _ in range(n)] for _ in range(n)]
    push = [rng.gauss(0.0, 0.05) * forced for _ in range(n)]

    def field(x: Sequence[Any]) -> list[Any]:
        """Return the value."""
        found = []
        for i in range(n):
            total = push[i] + sum(linear[i][j] * x[j] for j in range(n))
            for j in range(n):
                for k in range(n):
                    total = total + squares[i][j][k] * x[j] * x[k]
                if degree > 2:
                    total = total + cubes[i][j] * x[j] * x[j] * x[(j + 1) % n]
            found.append(total)
        return found

    return field


class BoundTests(unittest.TestCase):
    """The bound contains the error."""

    def test_scalar_equation(self) -> None:
        """For one state the bound is the error itself."""
        for order in (1, 3, 6):
            system = carleman_system(
                lambda x: [-x[0] + 0.5 * x[0] ** 2], (0.0,), order=order
            )
            self.assertEqual(system.unknowns, order)
            for start, time in ((0.5, 1.0), (1.0, 3.0), (1.6, 0.5)):
                q = 0.5 * start * (1.0 - math.exp(-time))
                exact = math.exp(-time) * start / (1.0 - q)
                found = system.solution((start,), time)
                gap = abs(found.state[0] - exact)
                self.assertLessEqual(gap, found.error + 1e-15)
                self.assertGreater(gap, 0.99 * found.truncation)

    def test_random_systems(self) -> None:
        """Random systems with squares, cubes and forces."""
        rng = random.Random(6)
        done = refused = 0
        while done < 40:
            n, degree = rng.randint(1, 3), rng.randint(2, 3)
            field = random_field(rng, n, degree, forced=rng.random() < 0.4)
            system = carleman_system(
                field, (0.0,) * n, degree=degree, order=rng.randint(2, 5)
            )
            start = [rng.gauss(0.0, 0.25) for _ in range(n)]
            time = rng.choice((0.3, 1.0, 2.5))
            try:
                found = system.solution(start, time)
            except ValueError:
                self.assertLess(system.horizon(start), 1.05 * time)
                refused += 1
                continue
            done += 1
            gap = math.dist(found.state, integrated(field, start, time, 800))
            self.assertLessEqual(gap, found.error + 1e-11)
            self.assertAlmostEqual(found.error, found.truncation + found.exponential)
            self.assertGreater(system.horizon(start), 0.95 * time)
        self.assertLess(refused, 40)

    def test_convergence(self) -> None:
        """Bound and error fall with the order; the center may be any equilibrium."""
        exact = integrated(spiral, (0.5, 0.2), 1.0)
        errors, bounds = [], []
        for order in (1, 2, 4, 6):
            found = carleman_system(spiral, (0.0, 0.0), order=order).solution(
                (0.5, 0.2), 1.0
            )
            errors.append(math.dist(found.state, exact))
            bounds.append(found.error)
        for a, b in zip(errors, errors[1:], strict=False):
            self.assertLess(b, 0.2 * a)
        for a, b in zip(bounds, bounds[1:], strict=False):
            self.assertLess(b, 0.2 * a)

        def shifted(x: Sequence[Any]) -> list[Any]:
            """Return the same motion around another point."""
            return spiral([x[0] - 3.0, x[1] + 1.0])

        moved = carleman_system(shifted, (3.0, -1.0), order=4).solution(
            (3.5, -0.8), 1.0
        )
        self.assertAlmostEqual(moved.state[0] - 3.0, exact[0], delta=1e-4)
        self.assertAlmostEqual(moved.state[1] + 1.0, exact[1], delta=1e-4)

    def test_coordinates(self) -> None:
        """Strong shear: the bound exists for all times in suitable coordinates."""

        def field(x: Sequence[Any]) -> list[Any]:
            """Return a stable system whose linear part grows at first."""
            return [
                -x[0] + 8.0 * x[1] + 0.05 * x[1] ** 2,
                -2.0 * x[1] + 0.05 * x[0] ** 2,
            ]

        system = carleman_system(field, (0.0, 0.0), order=5)
        self.assertEqual(system.horizon((0.1, 0.05)), 1e6)
        found = system.solution((0.1, 0.05), 20.0)
        self.assertLess(found.error, 1e-6)
        exact = integrated(field, (0.1, 0.05), 20.0, 8000)
        self.assertLessEqual(math.dist(found.state, exact), found.error)

    def test_comparison_equation(self) -> None:
        """The stepwise bound is close to the closed form for squares."""
        system = carleman_system(lambda x: [-x[0] + 0.5 * x[0] ** 2], (0.0,), order=4)
        frame = system._frames[0]
        for start, time in ((0.5, 1.0), (1.0, 10.0), (3.0, 0.5)):
            closed = _Majorant(frame, 4).closed_form(start, time)
            stepped = _Majorant(frame, 4)
            stepped.closed_form = lambda *_: math.inf  # type: ignore[method-assign]
            found = stepped.errors(start, time)
            assert found is not None
            self.assertGreaterEqual(found[0][0], closed * (1.0 - 1e-9))
            self.assertLess(found[0][0], 1.05 * closed)
        self.assertEqual(_Majorant(frame, 4).closed_form(6.0, 2.0), math.inf)
        self.assertIsNone(_Majorant(frame, 4).errors(6.0, 2.0))

    def test_refusals(self) -> None:
        """No bound beyond its range; vector fields that are no polynomials."""
        system = carleman_system(lambda x: [x[0] ** 2], (0.0,), order=3)
        self.assertAlmostEqual(system.horizon((0.5,)), 2.0, delta=1e-3)
        system.solution((0.5,), 1.9)
        for start, time in (((0.5,), 2.1), ((0.5,), -1.0), ((0.5, 0.1), 1.0)):
            with self.assertRaises(ValueError):
                system.solution(start, time)
        with self.assertRaises(ValueError):
            carleman_system(lambda x: [x[0] ** 3], (0.0,), degree=2)
        with self.assertRaises(ValueError):
            carleman_system(lambda x: [1.0 / (1.0 + x[0])], (0.0,))
        with self.assertRaises(ValueError):
            carleman_system(lambda x: [x[0], x[0]], (0.0,))
        with self.assertRaises(ValueError):
            carleman_system(lambda x: [], ())
        rest = carleman_system(spiral, (0.0, 0.0)).solution((0.0, 0.0), 5.0)
        self.assertEqual(rest.state, (0.0, 0.0))
        self.assertLess(rest.error, 1e-12)


class MomentTests(unittest.TestCase):
    """Mean and covariance through a nonlinear equation."""

    @staticmethod
    def box(
        center: Sequence[float], half: Sequence[float]
    ) -> Callable[[tuple[int, ...]], float]:
        """Return the mean values of products for a uniform law on a box."""

        def products(alpha: tuple[int, ...]) -> float:
            """Return the mean value of one product."""
            total = 1.0
            for k, c, h in zip(alpha, center, half, strict=True):
                total *= math.fsum(
                    math.comb(k, j) * c ** (k - j) * h**j / (j + 1)
                    for j in range(0, k + 1, 2)
                )
            return total

        return products

    def test_against_a_product_rule(self) -> None:
        """Mean and covariance from a rule with many points."""
        center, half, time = (0.1, -0.1), (0.2, 0.15), 1.5
        nodes = (
            -0.9061798459386640,
            -0.5384693101056831,
            0.0,
            0.5384693101056831,
            0.9061798459386640,
        )
        weights = (
            0.1184634425280945,
            0.2393143352496832,
            0.2844444444444444,
            0.2393143352496832,
            0.1184634425280945,
        )
        points, shares = [], []
        for u, p in zip(nodes, weights, strict=True):
            for v, q in zip(nodes, weights, strict=True):
                start = (center[0] + half[0] * u, center[1] + half[1] * v)
                points.append(integrated(spiral, start, time, 300))
                shares.append(p * q)
        mean = [
            math.fsum(w * x[i] for w, x in zip(shares, points, strict=True))
            for i in (0, 1)
        ]
        covariance = [
            [
                math.fsum(
                    w * (x[i] - mean[i]) * (x[j] - mean[j])
                    for w, x in zip(shares, points, strict=True)
                )
                for j in (0, 1)
            ]
            for i in (0, 1)
        ]
        for order in (2, 4, 6):
            system = carleman_system(spiral, (0.0, 0.0), order=order)
            found = system.moments(self.box(center, half), math.hypot(0.3, 0.25), time)
            self.assertLessEqual(math.dist(found.mean, mean), found.mean_error + 1e-10)
            gap = math.sqrt(
                math.fsum(
                    (found.covariance[i][j] - covariance[i][j]) ** 2
                    for i in (0, 1)
                    for j in (0, 1)
                )
            )
            self.assertLessEqual(gap, found.covariance_error + 1e-10)
        self.assertLess(found.mean_error, 1e-6)
        self.assertLess(found.covariance_error, 1e-5)

    def test_point_law(self) -> None:
        """Without spread the mean is the solution and the covariance zero."""
        system = carleman_system(spiral, (0.0, 0.0), order=5)
        found = system.moments(
            lambda a: 0.3 ** a[0] * 0.1 ** a[1], math.hypot(0.3, 0.1), 0.8
        )
        single = system.solution((0.3, 0.1), 0.8)
        for a, b in zip(found.mean, single.state, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-11)
        self.assertLess(max(abs(v) for row in found.covariance for v in row), 1e-5)

    def test_refusals(self) -> None:
        """Order, radius and the product of order zero."""
        system = carleman_system(spiral, (0.0, 0.0), order=2)
        with self.assertRaises(ValueError):
            system.moments(lambda a: 0.0, 0.1, 1.0)
        with self.assertRaises(ValueError):
            system.moments(lambda a: float(sum(a) == 0), -0.1, 1.0)
        with self.assertRaises(ValueError):
            system.moments(lambda a: float(sum(a) == 0), 100.0, 1.0)
        with self.assertRaises(ValueError):
            carleman_system(spiral, (0.0, 0.0), order=1).moments(
                lambda a: 1.0, 0.1, 1.0
            )


if __name__ == "__main__":
    unittest.main()
