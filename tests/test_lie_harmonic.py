"""Fourier series on the rotations against closed forms and matrix exponentials."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.lie import (
    SE3,
    SO3,
    RotationFunction,
    representation_generators,
    rotation_representation,
)
from uncertis.numerics.linalg import identity, matmul, matrix_exponential, transpose


def largest_gap(a, b):
    """Return the largest difference of two matrices."""
    return max(
        abs(x - y) for r, s in zip(a, b, strict=True) for x, y in zip(r, s, strict=True)
    )


def random_series(rng, degree):
    """Return a series with random coefficients that fall with the degree."""
    return RotationFunction(
        tuple(
            tuple(
                tuple(rng.gauss(0, 1) / (1 + k) for _ in range(2 * k + 1))
                for _ in range(2 * k + 1)
            )
            for k in range(degree + 1)
        )
    )


def series_gap(f, g):
    """Return the largest difference of two series."""
    return max(
        largest_gap(a, b) for a, b in zip(f.coefficients, g.coefficients, strict=True)
    )


class RepresentationTests(unittest.TestCase):
    """The matrices of single rotations."""

    def test_products_and_lengths_up_to_degree_32(self) -> None:
        """Products and lengths up to degree 32."""
        rng = random.Random(1)
        for tilt in (None, 0.0, 1e-9, math.pi - 1e-7, math.pi):
            a = SO3.random(rng.getrandbits(32))
            b = SO3.random(rng.getrandbits(32))
            if tilt is not None:
                a = SO3.exp((0, 0, 0.7)) @ SO3.exp((0, tilt, 0)) @ SO3.exp((0, 0, 2.1))
            parts = (rotation_representation(g, 32) for g in (a, b, a @ b))
            for k, (x, y, z) in enumerate(zip(*parts, strict=True)):
                self.assertLess(largest_gap(matmul(x, y), z), 1e-13, msg=(tilt, k))
                self.assertLess(
                    largest_gap(matmul(x, transpose(x)), identity(2 * k + 1)), 1e-13
                )

    def test_exponentials_of_the_generators(self) -> None:
        """Exponentials of the generators."""
        v = (0.4, -1.1, 0.7)
        matrices = rotation_representation(SO3.exp(v), 7)
        for degree in (1, 2, 4, 7):
            generators = representation_generators(degree)
            size = 2 * degree + 1
            total = [
                [
                    sum(w * u[i][j] for w, u in zip(v, generators, strict=True))
                    for j in range(size)
                ]
                for i in range(size)
            ]
            self.assertLess(
                largest_gap(matrix_exponential(total), matrices[degree]), 1e-14
            )
            x, y, z = generators
            bracket = [
                [a - b for a, b in zip(r, s, strict=True)]
                for r, s in zip(matmul(x, y), matmul(y, x), strict=True)
            ]
            self.assertLess(largest_gap(bracket, z), 1e-13)

    def test_degree_one_is_the_rotation(self) -> None:
        """Degree one is the rotation."""
        g = SO3.random(4)
        matrix, found = g.matrix(), rotation_representation(g, 1)[1]
        order = (1, 2, 0)
        for i, p in enumerate(order):
            for j, q in enumerate(order):
                self.assertAlmostEqual(found[i][j], matrix[p][q], delta=1e-15)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        with self.assertRaises(ValueError):
            rotation_representation(SE3.identity(), 2)
        with self.assertRaises(ValueError):
            rotation_representation(SO3.identity(), 97)
        with self.assertRaises(ValueError):
            representation_generators(-1)
        with self.assertRaises(ValueError):
            RotationFunction(())
        with self.assertRaises(ValueError):
            RotationFunction((((1.0,),), ((1.0,),)))


class TransformTests(unittest.TestCase):
    """Coefficients, values and integrals."""

    def test_series_and_back(self) -> None:
        """Series and back."""
        rng = random.Random(2)
        f = random_series(rng, 6)
        self.assertLess(series_gap(RotationFunction.from_function(f.at, 6), f), 1e-13)
        f = random_series(rng, 24)
        again = f.multiplied(lambda g: 1.0, points=24)
        self.assertLess(series_gap(again, f), 1e-13)

    def test_integrals(self) -> None:
        """Integrals."""
        rng = random.Random(3)
        f, g = random_series(rng, 3), random_series(rng, 3)
        product = RotationFunction.from_function(
            lambda x: f.at(x) * g.at(x), 0, points=3
        )
        self.assertAlmostEqual(product.integral, f.inner(g), delta=1e-12)
        self.assertAlmostEqual(f.inner(f), f.squared_norm(), delta=1e-12)
        g = SO3.random(1)
        mean = f.expectation(lambda x: [x.matrix()[0][1], 1.0], points=4)
        size = RotationFunction((*f.coefficients[:2],))
        self.assertAlmostEqual(mean[0], size.mean_matrix()[0][1], delta=1e-12)
        self.assertAlmostEqual(mean[1], 1.0, delta=1e-13)

    def test_product_of_two_rotations(self) -> None:
        """Product of two rotations."""
        rng = random.Random(4)
        f, h = random_series(rng, 3), random_series(rng, 3)
        g = SO3.random(5)
        wanted = RotationFunction.from_function(
            lambda k: f.at(k) * h.at(k.inverse() @ g), 0, points=3
        ).integral
        self.assertAlmostEqual(f.convolve(h).at(g), wanted, delta=1e-12)

    def test_moved_and_inverted(self) -> None:
        """Moved and inverted."""
        rng = random.Random(5)
        f = random_series(rng, 5)
        a, b, g = (SO3.random(k) for k in (1, 2, 3))
        self.assertAlmostEqual(f.moved(a, b).at(a @ g @ b), f.at(g), delta=1e-12)
        self.assertAlmostEqual(f.inverted().at(g.inverse()), f.at(g), delta=1e-12)

    def test_posterior(self) -> None:
        """Posterior."""
        prior = RotationFunction.heat_kernel(0.2, 16).moved(SO3.random(9))
        seen, reference = (0.0, 0.6, 0.8), (1.0, 0.0, 0.0)

        def likelihood(g):
            """Return the density of a measured direction."""
            return math.exp(
                3.0 * sum(p * q for p, q in zip(seen, g.act(reference), strict=True))
            )

        posterior = prior.multiplied(likelihood)
        fine = prior.multiplied(likelihood, points=44)
        self.assertLess(series_gap(posterior, fine), 1e-12)
        self.assertAlmostEqual(
            posterior.integral, prior.expectation(lambda g: [likelihood(g)])[0], 12
        )
        self.assertAlmostEqual(posterior.normalized().integral, 1.0)
        g = SO3.random(10)
        self.assertAlmostEqual(posterior.at(g), prior.at(g) * likelihood(g), delta=1e-3)
        self.assertLess(posterior.tail(), 1e-5)


class DiffusionTests(unittest.TestCase):
    """Drift and diffusion."""

    def test_heat_kernel_against_the_sum_of_normal_laws(self) -> None:
        """Heat kernel against the sum of normal laws."""
        for variance, degree in ((0.05, 40), (0.3, 20), (2.0, 8)):
            kernel = RotationFunction.heat_kernel(variance, degree)
            for angle in (0.3, 1.0, 2.0, 3.1):
                total = sum(
                    (-1) ** k
                    * (angle - 2 * math.pi * k)
                    * math.exp(-((angle - 2 * math.pi * k) ** 2) / (2 * variance))
                    for k in range(-6, 7)
                )
                wanted = (
                    math.exp(variance / 8)
                    * math.sqrt(2 * math.pi / variance)
                    / (variance * math.sin(0.5 * angle))
                    * total
                )
                found = kernel.at(SO3.exp((0.6 * angle, 0.0, 0.8 * angle)))
                self.assertAlmostEqual(
                    found, wanted, delta=1e-10 * kernel.at(SO3.identity())
                )

    def test_moments_against_linear_equations(self) -> None:
        """Moments against linear equations."""
        # E R and E (R x R) obey linear equations with constant matrices.
        start = SO3.random(6)
        velocity = (0.5, -0.2, 1.0)
        diffusion = ((0.3, 0.05, 0.0), (0.05, 0.6, 0.1), (0.0, 0.1, 0.2))
        time = 0.8
        units = [SO3.hat([float(i == j) for j in range(3)]) for i in range(3)]
        slope = [[0.0] * 3 for _ in range(3)]
        for i in range(3):
            for r in range(3):
                for c in range(3):
                    slope[r][c] += velocity[i] * units[i][r][c]
        for i in range(3):
            for j in range(3):
                product = matmul(units[i], units[j])
                for r in range(3):
                    for c in range(3):
                        slope[r][c] += 0.5 * diffusion[i][j] * product[r][c]
        wide = [[0.0] * 9 for _ in range(9)]
        for a in range(9):
            for b in range(9):
                (p, q), (r, s) = divmod(a, 3), divmod(b, 3)
                value = slope[p][r] * (q == s) + (p == r) * slope[q][s]
                value += sum(
                    diffusion[i][j] * units[i][p][r] * units[j][q][s]
                    for i in range(3)
                    for j in range(3)
                )
                wide[a][b] = value
        density = RotationFunction.heat_kernel(0.0, 3).moved(start)
        later = density.evolved(velocity, diffusion, time)
        first = matmul(
            start.matrix(),
            matrix_exponential([[time * v for v in row] for row in slope]),
        )
        self.assertLess(largest_gap(later.mean_matrix(), first), 1e-13)
        grown = matrix_exponential([[time * v for v in row] for row in wide])
        r = start.matrix()

        def second(g):
            """Return all products of two entries of the rotation matrix."""
            m = g.matrix()
            return [
                m[i][j] * m[k][n]
                for i in range(3)
                for k in range(3)
                for j in range(3)
                for n in range(3)
            ]

        found = later.expectation(second)
        for i in range(3):
            for k in range(3):
                row = [r[i][a] * r[k][b] for a in range(3) for b in range(3)]
                for target in range(9):
                    wanted = sum(row[c] * grown[c][target] for c in range(9))
                    self.assertAlmostEqual(
                        found[27 * i + 9 * k + target], wanted, delta=1e-12
                    )

    def test_steps_can_be_joined(self) -> None:
        """Steps can be joined."""
        kernel = RotationFunction.heat_kernel(0.1, 8).moved(SO3.random(7))
        velocity = (0.5, -0.2, 1.0)
        diffusion = ((0.1, 0.02, 0.0), (0.02, 0.3, 0.0), (0.0, 0.0, 0.05))
        once = kernel.evolved(velocity, diffusion, 0.7)
        twice = kernel.evolved(velocity, diffusion, 0.3).evolved(
            velocity, diffusion, 0.4
        )
        self.assertLess(series_gap(once, twice), 1e-14)
        long = kernel.evolved(velocity, diffusion, 400.0)
        self.assertLess(series_gap(long, RotationFunction.uniform(8)), 1e-12)

    def test_wrong_input_is_refused(self) -> None:
        """Wrong input is refused."""
        kernel = RotationFunction.uniform(2)
        zero = ((0.0,),)
        with self.assertRaises(ValueError):
            RotationFunction.heat_kernel(-1.0, 3)
        with self.assertRaises(ValueError):
            kernel.evolved((0, 0), ((0, 0), (0, 0)), 1.0)
        with self.assertRaises(ValueError):
            kernel.evolved((0, 0, 0), ((0,) * 3,) * 3, -1.0)
        with self.assertRaises(ValueError):
            RotationFunction.uniform(0).mean_matrix()
        with self.assertRaises(ValueError):
            RotationFunction.from_function(lambda g: 1.0, 3, points=2)
        with self.assertRaises(ValueError):
            RotationFunction((zero,)).normalized()
        with self.assertRaisesRegex(ValueError, "ends at the degree"):
            RotationFunction.uniform(60).multiplied(lambda g: 1.0)


if __name__ == "__main__":
    unittest.main()
