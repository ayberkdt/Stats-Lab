"""Tests of ``exp(t A) v`` with a bound, and of the integrator built on it."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.numerics import admath
from uncertis.numerics.linalg import (
    CSRMatrix,
    from_dense,
    from_triplets,
    matrix_exponential,
    matvec,
)
from uncertis.numerics.spectral import (
    exponential_action,
    exponential_rosenbrock,
    growth_rate_bound,
    phi_action,
)


def distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the length of a difference."""
    return math.dist(a, b)


def diffusion(n: int) -> CSRMatrix:
    """Return the second difference on ``n`` inner points of a unit interval."""
    h = 1.0 / (n + 1)
    entries = [(i, i, -2.0 / h**2) for i in range(n)]
    for i in range(1, n):
        entries += [(i, i - 1, 1.0 / h**2), (i - 1, i, 1.0 / h**2)]
    found = from_triplets((n, n), entries)
    assert isinstance(found, CSRMatrix)
    return found


class Turn:
    """A rotation in the plane as an operator without entries."""

    shape = (2, 2)

    def matvec(self, v: Sequence[float]) -> tuple[float, ...]:
        """Return the product."""
        return (-v[1], v[0])

    def rmatvec(self, v: Sequence[float]) -> tuple[float, ...]:
        """Return the product with the transpose."""
        return (v[1], -v[0])


class ActionTests(unittest.TestCase):
    """The vector and its bound."""

    def test_random_matrices(self) -> None:
        """The bound holds, and it is not far from the error."""
        rng = random.Random(1)
        quotients = []
        for number in range(60):
            n = rng.choice((3, 8, 25, 50))
            scale = 10.0 ** rng.uniform(-1.0, 0.7)
            a = [
                [scale * rng.gauss(0.0, 1.0) / math.sqrt(n) for _ in range(n)]
                for _ in range(n)
            ]
            if number % 3 == 0:
                for i in range(n):
                    a[i][i] -= 2.0 * scale
            v = [rng.gauss(0.0, 1.0) for _ in range(n)]
            time = rng.uniform(0.1, 2.0)
            exact = matvec(
                matrix_exponential(tuple(tuple(time * x for x in row) for row in a)),
                tuple(v),
            )
            tolerance = 10.0 ** rng.uniform(-10.0, -3.0)
            matrix: Any = a if number % 2 else from_dense(a)
            found = exponential_action(matrix, v, time, tolerance=tolerance)
            error = distance(found.value, exact)
            self.assertLessEqual(error, found.bound)
            self.assertGreaterEqual(found.products, 1)
            if error > 1e-12 * math.hypot(*exact):
                quotients.append(found.bound / error)
                self.assertLess(found.bound, 1.2 * tolerance * math.hypot(*v))
        quotients.sort()
        self.assertGreater(len(quotients), 15)
        self.assertLess(quotients[len(quotients) // 2], 100.0)

    def test_diffusion(self) -> None:
        """A stiff matrix with known eigenvectors; several steps are needed."""
        n = 150
        a = diffusion(n)
        h = 1.0 / (n + 1)
        self.assertLess(growth_rate_bound(a), 1e-9)

        def mode(k: int) -> list[float]:
            """Return an eigenvector."""
            return [math.sin(k * math.pi * (i + 1) * h) for i in range(n)]

        def rate(k: int) -> float:
            """Return its eigenvalue."""
            return -4.0 / h**2 * math.sin(0.5 * k * math.pi * h) ** 2

        shares = {1: 1.0, 4: -0.5, 11: 0.3, 60: 0.2, 149: 0.1}
        start = [
            math.fsum(c * m for c, m in zip(shares.values(), row, strict=True))
            for row in zip(*(mode(k) for k in shares), strict=True)
        ]
        for time in (1e-4, 1e-2):
            found = exponential_action(a, start, time, tolerance=1e-8, space=20)
            exact = [
                math.fsum(
                    c * math.exp(time * rate(k)) * m
                    for (k, c), m in zip(shares.items(), row, strict=True)
                )
                for row in zip(*(mode(k) for k in shares), strict=True)
            ]
            self.assertLessEqual(distance(found.value, exact), found.bound)
            self.assertLess(found.bound, 1.1e-8 * math.hypot(*start))
        rough = [float((7 * i) % 11) for i in range(n)]
        found = exponential_action(a, rough, 1e-2, tolerance=1e-8, space=20)
        self.assertGreater(found.steps, 1)
        halves = exponential_action(a, rough, 5e-3, tolerance=1e-10)
        halves = exponential_action(a, halves.value, 5e-3, tolerance=1e-10)
        self.assertLess(distance(found.value, halves.value), found.bound + 1e-8)

    def test_many_steps(self) -> None:
        """The errors of all steps enter the bound."""
        rng = random.Random(5)
        for _ in range(12):
            n = 15
            a = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
            # A rotation keeps every error until the end.
            a = [[a[i][j] - a[j][i] for j in range(n)] for i in range(n)]
            v = [rng.gauss(0.0, 1.0) for _ in range(n)]
            found = exponential_action(a, v, 2.0, tolerance=1e-3, space=5)
            exact = matvec(
                matrix_exponential(tuple(tuple(2.0 * x for x in row) for row in a)),
                tuple(v),
            )
            self.assertGreater(found.steps, 20)
            self.assertLessEqual(distance(found.value, exact), found.bound)
            self.assertLess(found.bound, 1.01e-3 * math.hypot(*v))

    def test_operators_and_small_spaces(self) -> None:
        """An operator needs a growth rate; a closed space ends the search."""
        with self.assertRaises(ValueError):
            exponential_action(Turn(), (1.0, 0.0), 1.0)
        found = exponential_action(Turn(), (1.0, 0.0), 3.0, growth=0.0)
        self.assertLess(distance(found.value, (math.cos(3), math.sin(3))), 1e-14)
        self.assertEqual((found.products, found.steps), (2, 1))
        eye = [[2.0, 0.0], [0.0, 2.0]]
        found = exponential_action(eye, (3.0, 4.0), 0.5)
        self.assertLess(distance(found.value, (3 * math.e, 4 * math.e)), 1e-14)
        self.assertEqual(found.products, 1)
        self.assertEqual(exponential_action(eye, (0.0, 0.0)).value, (0.0, 0.0))
        self.assertEqual(exponential_action(eye, (1.0, 2.0), 0.0).value, (1.0, 2.0))

    def test_growth_rates(self) -> None:
        """Eigenvalues of the symmetric part and discs."""
        self.assertAlmostEqual(
            growth_rate_bound([[0.0, 2.0], [0.0, 0.0]]), 1.0, delta=1e-14
        )
        self.assertAlmostEqual(
            growth_rate_bound(from_dense([[0.0, 2.0], [0.0, 0.0]])), 1.0, delta=1e-14
        )
        big = [[float(i == j) * -3.0 + 0.01 for j in range(70)] for i in range(70)]
        self.assertAlmostEqual(growth_rate_bound(big), -2.3, delta=1e-12)

    def test_growth_that_is_too_large_for_a_float(self) -> None:
        """An infinite bound is reported, and a result that is too large is refused."""
        matrix = [[0.0, 3000.0], [0.0, -1.0]]
        found = exponential_action(matrix, (1.0, 1.0), 1.0)
        exact = 1.0 - 3000.0 * math.expm1(-1.0)
        self.assertAlmostEqual(found.value[0] / exact, 1.0, places=9)
        self.assertEqual(found.bound, math.inf)
        self.assertLess(exponential_action(matrix, (0.0, 1.0), 1e-3).bound, 1e-12)
        with self.assertRaisesRegex(ArithmeticError, "too large for a float"):
            exponential_action([[1e4, 0.0], [0.0, 1.0]], (1.0, 1.0), 1.0)

    def test_wrong_input_is_refused(self) -> None:
        """Shapes, times and tolerances."""
        a = [[1.0, 0.0], [0.0, 1.0]]
        for wrong in (
            {"vector": (1.0,)},
            {"time": -1.0},
            {"tolerance": 0.0},
            {"space": 1},
            {"matrix": [[1.0, 2.0]]},
            {"matrix": from_dense([[1.0, 2.0]])},
        ):
            given: dict[str, Any] = {"matrix": a, "vector": (1.0, 0.0), **wrong}
            with self.assertRaises(ValueError):
                exponential_action(**given)
        with self.assertRaises(ValueError):
            phi_action(a, [])
        with self.assertRaises(ValueError):
            phi_action(a, [(1.0, 0.0), (1.0,)])
        with self.assertRaises(ValueError):
            phi_action(a, [(1.0, 0.0)] * 2, -1.0)
        with self.assertRaises(ValueError):
            phi_action(a, [(1.0, 0.0)] * 2, tolerance=0.0)


class PhiTests(unittest.TestCase):
    """Functions of exponential integrators."""

    @staticmethod
    def phi(k: int, z: float) -> float:
        """Return ``phi_k`` from its series or from its recursion."""
        if abs(z) < 1.0:
            return math.fsum(z**j / math.factorial(j + k) for j in range(30))
        value = math.exp(z)
        for j in range(k):
            value = (value - 1.0 / math.factorial(j)) / z
        return value

    def test_diagonal_matrices(self) -> None:
        """Every coordinate follows a scalar formula."""
        rng = random.Random(2)
        rates = (-9.0, -2.0, -0.1, 0.0, 0.7, 2.0)
        a = [[r if i == j else 0.0 for j in range(6)] for i, r in enumerate(rates)]
        for order in range(5):
            vectors = [[rng.gauss(0.0, 1.0) for _ in rates] for _ in range(order + 1)]
            for time in (0.3, 1.0, 2.0):
                found = phi_action(a, vectors, time, tolerance=1e-11)
                exact = [
                    math.fsum(
                        time**k * self.phi(k, time * r) * b[i]
                        for k, b in enumerate(vectors)
                    )
                    for i, r in enumerate(rates)
                ]
                self.assertLessEqual(distance(found.value, exact), found.bound)
                self.assertLess(found.bound, 1e-8)

    def test_special_cases(self) -> None:
        """Zero vectors and the time zero."""
        a = [[-1.0]]
        self.assertEqual(phi_action(a, [(0.0,), (0.0,)]).value, (0.0,))
        self.assertEqual(phi_action(a, [(2.0,), (1.0,)], 0.0).value, (2.0,))
        found = phi_action(a, [(2.0,), (0.0,)], 1.0)
        self.assertAlmostEqual(found.value[0], 2.0 / math.e, delta=1e-15)


class IntegratorTests(unittest.TestCase):
    """Stiff equations."""

    def test_order_four(self) -> None:
        """The error falls with the fourth power of the tolerance's step."""

        def oscillator(y: Sequence[Any]) -> list[Any]:
            """Return the oscillator of van der Pol."""
            return [y[1], 2 * (1 - y[0] * y[0]) * y[1] - y[0]]

        reference = exponential_rosenbrock(
            oscillator, (1.0, 0.5), (0.0, 1.0), tolerance=1e-12
        ).states[-1]
        errors, counts = [], []
        for tolerance in (1e-5, 1e-7, 1e-9):
            found = exponential_rosenbrock(
                oscillator, (1.0, 0.5), (0.0, 1.0), tolerance=tolerance
            )
            errors.append(distance(found.states[-1], reference))
            counts.append(found.steps)
        self.assertLess(errors[2], 1e-9)
        order = math.log(errors[1] / errors[2]) / math.log(counts[2] / counts[1])
        self.assertGreater(order, 3.3)

    def test_stiff_relaxation(self) -> None:
        """A fast approach to a slow curve does not limit the step."""

        def relaxation(y: Sequence[Any]) -> list[Any]:
            """Return the equation of Prothero and Robinson with its time."""
            pull = -1e4 * (y[0] - admath.cos(y[1]))
            return [pull - admath.sin(y[1]), 1.0 + 0.0 * y[1]]

        times = (0.0, 0.5, 2.0)
        found = exponential_rosenbrock(relaxation, (1.0, 0.0), times, tolerance=1e-6)
        for t, y in zip(times, found.states, strict=True):
            self.assertAlmostEqual(y[0], math.cos(t), delta=1e-6)
            self.assertAlmostEqual(y[1], t, delta=1e-12)
        # An explicit method needs about 7,000 steps for stability.
        self.assertLess(found.steps, 200)

    def test_reaction_and_diffusion(self) -> None:
        """A wave with a known shape, with a sparse matrix of derivatives."""
        n = 60
        width = 20.0
        h = width / (n + 1)
        base = diffusion(n)
        entries = [
            (i, base.indices[k], base.data[k] / width**2)
            for i in range(n)
            for k in range(base.indptr[i], base.indptr[i + 1])
        ]
        speed = 1.0 / math.sqrt(2.0)

        def wave(x: float, t: float) -> float:
            """Return the front of ``u' = u'' + 2 u (1 - u)(u - 1/4)``."""
            return 1.0 / (1.0 + math.exp(x - 0.5 * t))

        del speed
        points = [(i + 1) * h - 10.0 for i in range(n)]

        def matrix(y: Sequence[float]) -> CSRMatrix:
            """Return the derivative of the right-hand side."""
            slopes = [
                (i, i, 2.0 * (-3.0 * u * u + 2.5 * u - 0.25)) for i, u in enumerate(y)
            ]
            found = from_triplets((n, n), entries + slopes)
            assert isinstance(found, CSRMatrix)
            return found

        diffusive = from_triplets((n, n), entries)

        def slope(y: Sequence[Any]) -> list[Any]:
            """Return the right-hand side with the left end held at one."""
            found = list(diffusive.matvec(y))
            found[0] += 1.0 / h**2
            return [
                a + 2.0 * u * (1.0 - u) * (u - 0.25)
                for a, u in zip(found, y, strict=True)
            ]

        found = exponential_rosenbrock(
            slope,
            [wave(x, 0.0) for x in points],
            (0.0, 2.0),
            jacobian=matrix,
            tolerance=1e-5,
        )
        exact = [wave(x, 2.0) for x in points]
        self.assertLess(
            max(abs(a - b) for a, b in zip(found.states[-1], exact, strict=True)), 0.02
        )
        self.assertGreater(found.products, 0)

    def test_wrong_input_is_refused(self) -> None:
        """Times, tolerances and steps."""

        def still(y: Sequence[Any]) -> Sequence[Any]:
            """Return no motion."""
            return [0.0 * v for v in y]

        for times in ((0.0,), (0.0, 0.0)):
            with self.assertRaises(ValueError):
                exponential_rosenbrock(still, (1.0,), times)
        with self.assertRaises(ValueError):
            exponential_rosenbrock(still, (1.0,), (0.0, 1.0), tolerance=2.0)
        with self.assertRaises(ValueError):
            exponential_rosenbrock(still, (1.0,), (0.0, 1.0), first_step=0.0)


if __name__ == "__main__":
    unittest.main()
