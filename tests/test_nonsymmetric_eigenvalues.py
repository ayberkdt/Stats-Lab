"""Eigenvalues of general real matrices against exact ones."""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.linalg import eigen_nonsymmetric


def product(a, b):
    """Return the product of two matrices of integers."""
    turned = list(zip(*b, strict=True))
    return [
        [sum(p * q for p, q in zip(row, c, strict=True)) for c in turned] for row in a
    ]


def similar(rng, blocks, steps):
    """Return a matrix of integers with the eigenvalues of the diagonal blocks.

    Every step adds a multiple of a row to another one and undoes it in the columns,
    so all numbers stay exact.
    """
    n = sum(map(len, blocks))
    a = [[0] * n for _ in range(n)]
    start = 0
    for block in blocks:
        for i, row in enumerate(block):
            for j, v in enumerate(row):
                a[start + i][start + j] = v
        start += len(block)
    for _ in range(steps):
        i, j = rng.sample(range(n), 2)
        c = rng.choice([-1, 1])
        a[i] = [u + c * v for u, v in zip(a[i], a[j], strict=True)]
        for row in a:
            row[j] -= c * row[i]
    return a


class ExactEigenvaluesTests(unittest.TestCase):
    """The spectrum of a real matrix is symmetric, and it is the right one."""

    def assert_spectrum(self, matrix, exact, tolerance):
        """Compare the eigenvalues as sets."""
        found = list(eigen_nonsymmetric(matrix)[0])
        self.assertEqual(
            sorted((z.real, abs(z.imag)) for z in found if z.imag > 0.0),
            sorted((z.real, abs(z.imag)) for z in found if z.imag < 0.0),
        )
        for value in sorted(exact, key=lambda z: (z.real, z.imag)):
            nearest = min(found, key=lambda z: abs(z - value))
            self.assertLess(abs(nearest - value), tolerance)
            found.remove(nearest)

    def test_integer_matrices_with_known_eigenvalues(self) -> None:
        """Real numbers and conjugate pairs stay what they are."""
        rng = random.Random(3)
        for _ in range(200):
            reals = rng.sample(range(-9, 10), rng.randint(0, 4))
            count = rng.randint(0, 2)
            pairs = {(rng.randint(-6, 6), rng.randint(1, 6)) for _ in range(count)}
            blocks = [[[v]] for v in reals]
            blocks += [[[p, q], [-q, p]] for p, q in sorted(pairs)]
            if len(reals) + 2 * len(pairs) < 2:
                continue
            exact = [complex(v) for v in reals]
            exact += [complex(p, s * q) for p, q in pairs for s in (1, -1)]
            matrix = similar(rng, blocks, 6)
            size = max(abs(v) for row in matrix for v in row)
            self.assert_spectrum(matrix, exact, 1e-9 * size)
            real = [z for z in eigen_nonsymmetric(matrix)[0] if z.imag == 0.0]
            self.assertEqual(len(real), len(reals))

    def test_two_real_eigenvalues_are_not_joined(self) -> None:
        """They are -0.817 and -0.760 on both sides of a rounding error.

        A complex iteration returned them with imaginary parts of a few rounding
        errors. They were taken for a conjugate pair and replaced by their mean.
        """
        matrix = [
            [0.5317618545755142, 0.24569652384303436, -0.934146952301395],
            [0.14415552410267632, 0.1165371173743718, 0.4342662831388301],
            [-0.38471677232135115, -1.6240714724827514, -1.4653816066137328],
        ]
        for k in range(-50, 51):
            moved = [[v + k * 1e-15 for v in row] for row in matrix]
            found = sorted(z.real for z in eigen_nonsymmetric(moved)[0])
            self.assertAlmostEqual(found[0], -0.81715985, delta=1e-7)
            self.assertAlmostEqual(found[1], -0.75989121, delta=1e-7)
            self.assertAlmostEqual(found[2], 0.75996843, delta=1e-7)
            # The characteristic polynomial vanishes there.
            for x in found:
                a = [
                    [v - (x if i == j else 0.0) for j, v in enumerate(row)]
                    for i, row in enumerate(moved)
                ]
                determinant = math.fsum(
                    a[0][i]
                    * (
                        a[1][(i + 1) % 3] * a[2][(i + 2) % 3]
                        - a[1][(i + 2) % 3] * a[2][(i + 1) % 3]
                    )
                    for i in range(3)
                )
                self.assertLess(abs(determinant), 1e-14)

    def test_matrices_that_stop_a_plain_iteration(self) -> None:
        """All eigenvalues of a cyclic permutation have the same modulus."""
        for n in range(2, 13):
            for sign in (1.0, -1.0):
                matrix = [[float(i == j + 1) for j in range(n)] for i in range(n)]
                matrix[0][n - 1] = sign
                turn = 0.0 if sign > 0.0 else math.pi
                exact = [
                    complex(math.cos(t), math.sin(t))
                    for t in ((turn + math.tau * k) / n for k in range(n))
                ]
                with self.subTest(n=n, sign=sign):
                    self.assert_spectrum(matrix, exact, 1e-13)

    def test_repeated_eigenvalues(self) -> None:
        """A Jordan block loses half or more of the digits, not the sum."""
        for n in (2, 3, 4):
            block = [
                [2.0 if i == j else float(j == i + 1) for j in range(n)]
                for i in range(n)
            ]
            found = eigen_nonsymmetric(block)[0]
            self.assertLess(max(abs(z - 2.0) for z in found), 1e-15 ** (1.0 / n) * 4)
            self.assertAlmostEqual(sum(found).real, 2.0 * n, delta=1e-13)


if __name__ == "__main__":
    unittest.main()
