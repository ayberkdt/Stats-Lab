"""Tests of reduced models with bounds of their error."""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.dynamics.reduction import (
    LinearSystem,
    ReducedModel,
    balanced_truncation,
    project,
)
from uncertis.numerics.linalg import COOBuilder, CSRMatrix, symmetric_eigen
from uncertis.numerics.matrix_equations import StableForm, lyapunov_factor
from uncertis.numerics.spectral import h_infinity_norm

Rows = list[list[float]]


def norm(matrix: Sequence[Sequence[complex]]) -> float:
    """Return the largest singular value of a small complex matrix."""
    width = len(matrix[0])
    square = [
        [sum((row[i].conjugate() * row[j] for row in matrix), 0j) for j in range(width)]
        for i in range(width)
    ]
    # The real form of a Hermitian matrix has every eigenvalue twice.
    real = [[v.real for v in row] + [-v.imag for v in row] for row in square]
    real += [[v.imag for v in row] + [v.real for v in row] for row in square]
    return math.sqrt(max(max(symmetric_eigen(tuple(map(tuple, real)))[0]), 0.0))


def distance(full: LinearSystem, small: LinearSystem, value: complex) -> float:
    """Return the norm of the difference of two transfer functions."""
    first, second = full.transfer(value), small.transfer(value)
    return norm(
        [
            [x - y for x, y in zip(p, q, strict=True)]
            for p, q in zip(first, second, strict=True)
        ]
    )


def random_system(
    rng: random.Random, *, direct: bool = False, mass: bool = False
) -> LinearSystem:
    """Return a stable system with a few states, inputs and outputs."""
    n, m, p = rng.randint(3, 9), rng.randint(1, 2), rng.randint(1, 3)
    g = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(n)]
    reach = max(math.fsum(map(abs, row)) for row in g)
    for share in (0.3, 0.5, 0.7, 1.0):
        a = [
            [g[i][j] - (share * reach if i == j else 0.0) for j in range(n)]
            for i in range(n)
        ]
        try:
            StableForm(a)
        except ValueError:
            continue
        break
    b = [[rng.gauss(0.0, 1.0) for _ in range(m)] for _ in range(n)]
    c = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(p)]
    d = [[rng.gauss(0.0, 1.0) for _ in range(m)] for _ in range(p)] if direct else None
    weights = None
    if mass:
        weights = [
            [1.5 + 0.2 * i if i == j else 0.0 for j in range(n)] for i in range(n)
        ]
        for i in range(n - 1):
            weights[i][i + 1] = weights[i + 1][i] = 0.3
        a = [
            [math.fsum(w * r[j] for w, r in zip(row, a, strict=True)) for j in range(n)]
            for row in weights
        ]
    return LinearSystem(a, b, c, d, weights)


def rod(n: int, wind: float = 0.0) -> CSRMatrix:
    """Return diffusion and transport on an interval."""
    h = 1.0 / (n + 1)
    builder = COOBuilder((n, n))
    for i in range(n):
        builder.add(i, i, -2.0 / h**2)
        if i:
            builder.add(i, i - 1, 1.0 / h**2 + 0.5 * wind / h)
        if i + 1 < n:
            builder.add(i, i + 1, 1.0 / h**2 - 0.5 * wind / h)
    return builder.to_csr()


class BalancedTests(unittest.TestCase):
    """Systems with full matrices."""

    def test_error_is_below_the_bound(self) -> None:
        """Random systems at many frequencies, with and without a direct part."""
        rng = random.Random(1)
        closest = 0.0
        for trial in range(24):
            system = random_system(rng, direct=trial % 2 == 1, mass=trial % 3 == 2)
            order = rng.randint(1, system.size)
            found = balanced_truncation(system, order=order, steady=trial % 4 == 3)
            self.assertTrue(found.proved)
            self.assertEqual(found.order, order)
            errors = [
                distance(system, found.model, 1j * w)
                for w in (0.0, *(1.5**k for k in range(-9, 14)))
            ]
            self.assertLessEqual(max(errors), found.error)
            closest = max(closest, max(errors) / found.error)
            if trial % 4 == 3:
                self.assertLess(errors[0], 1e-11)
        self.assertGreater(closest, 0.5)

    def test_bound_is_attained(self) -> None:
        """With ``B = C'`` and symmetric ``A`` the error at rest equals the bound."""
        poles = [0.3, 1.0, 2.5, 7.0, 20.0]
        a = [[-poles[i] if i == j else 0.0 for j in range(5)] for i in range(5)]
        b = [1.0, 0.7, 1.3, 2.0, 1.1]
        system = LinearSystem(a, [[v] for v in b], [b])
        for order in (1, 2, 3):
            found = balanced_truncation(system, order=order)
            error = distance(system, found.model, 0.0)
            tail = 2.0 * math.fsum(found.singular_values[order:])
            self.assertAlmostEqual(error, tail, delta=1e-13)
            self.assertLessEqual(error, found.error)
            self.assertLess(found.error, tail + 1e-12)

    def test_known_singular_values(self) -> None:
        """One pole, and the product of two all-pass factors.

        ``1/(s + a)`` has the singular value ``1/(2 a)``. For ``n`` states with an
        all-pass function of size one all of them are one.
        """
        found = balanced_truncation(LinearSystem([[-4.0]], [[1.0]], [[1.0]]), order=1)
        self.assertAlmostEqual(found.singular_values[0], 0.125, places=15)
        # ``(s - 1)(s - 3)/((s + 1)(s + 3)) = 1 - 8 s/((s + 1)(s + 3))``.
        system = LinearSystem(
            [[0.0, 1.0], [-3.0, -4.0]], [[0.0], [1.0]], [[0.0, -8.0]], [[1.0]]
        )
        found = balanced_truncation(system, order=2)
        for value in found.singular_values:
            self.assertAlmostEqual(value, 1.0, delta=1e-14)

    def test_tolerance(self) -> None:
        """The smallest order that satisfies a tolerance is taken."""
        rng = random.Random(5)
        system = random_system(rng)
        wide = balanced_truncation(system, order=system.size)
        for goal in (0.5, 0.1, 1e-3):
            found = balanced_truncation(
                system, tolerance=goal * wide.singular_values[0]
            )
            self.assertLessEqual(found.error, goal * wide.singular_values[0])
            if found.order > 1:
                less = balanced_truncation(system, order=found.order - 1)
                self.assertGreater(less.error, goal * wide.singular_values[0])
        with self.assertRaises(ValueError):
            balanced_truncation(system, tolerance=1e-18)

    def test_agrees_with_the_norm_of_the_difference(self) -> None:
        """An independent bound from both sides for the largest gain."""
        system = random_system(random.Random(7))
        found = balanced_truncation(system, order=2)
        n, k = system.size, 2
        full, small = system, found.model
        a = [[*row, *([0.0] * k)] for row in _rows(full)]
        a += [[*([0.0] * n), *row] for row in _rows(small)]
        gain = h_infinity_norm(
            a,
            [*full.inputs, *small.inputs],
            [
                [*p, *(-v for v in q)]
                for p, q in zip(full.outputs, small.outputs, strict=True)
            ],
        )
        self.assertLessEqual(gain.lower, found.error)
        self.assertGreater(gain.upper, 0.2 * found.error)

    def test_noise(self) -> None:
        """The deviation of the difference, from the Gramian of both systems."""
        rng = random.Random(8)
        for trial in range(6):
            system = random_system(rng, mass=trial % 2 == 1)
            found = balanced_truncation(system, order=2)
            assert found.noise_error is not None
            full = system.noise_deviation()
            for (low, high), row in zip(full, system.outputs, strict=True):
                self.assertLess(high - low, 1e-12 * high)
                self.assertEqual(len(row), system.size)
            small = found.model.noise_deviation()
            for p, q, error in zip(full, small, found.noise_error, strict=True):
                # Deviations of two variables differ by at most that of the difference.
                self.assertLessEqual(abs(p[0] - q[0]), error * (1.0 + 1e-12))

    def test_states_can_be_lifted(self) -> None:
        """Lift and restriction belong together, also with a mass matrix."""
        rng = random.Random(9)
        for steady in (False, True):
            system = random_system(rng, mass=True)
            found = balanced_truncation(system, order=2, steady=steady)
            assert isinstance(system.mass, tuple)
            for i, test in enumerate(found.restriction):
                for j, mode in enumerate(found.lift):
                    value = math.fsum(
                        test[k] * v * mode[m]
                        for k, row in enumerate(system.mass)
                        for m, v in enumerate(row)
                    )
                    self.assertAlmostEqual(value, float(i == j), delta=1e-11)

    def test_refusals(self) -> None:
        """Arguments out of range and systems without a connection."""
        system = LinearSystem([[-1.0, 0.0], [0.0, -2.0]], [[1.0], [0.0]], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            balanced_truncation(system)
        with self.assertRaises(ValueError):
            balanced_truncation(system, order=1, tolerance=0.1)
        with self.assertRaises(ValueError):
            balanced_truncation(system, order=0)
        with self.assertRaises(ValueError):
            # The second state is not reached.
            balanced_truncation(system, order=2)
        with self.assertRaises(ValueError):
            balanced_truncation(
                LinearSystem([[-1.0, 0.0], [0.0, -2.0]], [[1.0], [0.0]], [[0.0, 1.0]]),
                order=1,
            )
        with self.assertRaises(ValueError):
            balanced_truncation(LinearSystem([[0.5]], [[1.0]], [[1.0]]), order=1)


def _rows(system: LinearSystem) -> Rows:
    """Return the matrix of the states as rows."""
    assert isinstance(system.state, tuple)
    return [list(row) for row in system.state]


class SparseTests(unittest.TestCase):
    """Sparse systems in two steps with a certificate."""

    def compare(self, system: LinearSystem, found: ReducedModel) -> float:
        """Check the bound at many frequencies and return the largest error."""
        errors = [
            distance(system, found.model, 1j * w)
            for w in (0.0, *(2.0**k for k in range(-2, 16)))
        ]
        self.assertLessEqual(max(errors), found.error)
        return max(errors)

    def test_rod(self) -> None:
        """Heat at one end, thermometers elsewhere, with and without transport."""
        n = 120
        for wind in (0.0, 80.0):
            system = LinearSystem(
                rod(n, wind),
                [
                    [float(i < 12), 0.0] if i < 60 else [0.0, float(i > 110)]
                    for i in range(n)
                ],
                [
                    [float(50 <= i < 60) / 10 for i in range(n)],
                    [float(i == 90) for i in range(n)],
                ],
            )
            gain = norm(system.transfer(0.0))
            found = balanced_truncation(system, tolerance=1e-5 * gain)
            self.assertTrue(found.proved)
            self.assertLess(found.order, 20)
            error = self.compare(system, found)
            self.assertGreater(error, 0.02 * found.error)
            # The bound for noise against the full solution.
            assert found.noise_error is not None
            for p, q, e in zip(
                system.noise_deviation(),
                found.model.noise_deviation(),
                found.noise_error,
                strict=True,
            ):
                self.assertLessEqual(p[0] - q[1], e)
                self.assertLessEqual(q[0] - p[1], e)
                self.assertLess(p[1] - p[0], 1e-5 * p[1])

    def test_finite_elements(self) -> None:
        """A mass matrix that is not diagonal."""
        n = 60
        h = 1.0 / (n + 1)
        stiff, mass = COOBuilder((n, n)), COOBuilder((n, n))
        for i in range(n):
            stiff.add(i, i, -2.0 / h)
            mass.add(i, i, 4.0 * h / 6.0)
            for j in (i - 1, i + 1):
                if 0 <= j < n:
                    stiff.add(i, j, 1.0 / h)
                    mass.add(i, j, h / 6.0)
        system = LinearSystem(
            stiff.to_csr(),
            [[h * float(i < 9)] for i in range(n)],
            [[h * float(i > 40) for i in range(n)]],
            None,
            mass.to_csr(),
        )
        found = balanced_truncation(system, tolerance=1e-7)
        self.assertGreater(self.compare(system, found), 0.05 * found.error)

    def test_projection_on_given_functions(self) -> None:
        """Any functions may span the space; the bound shows how good they are."""
        n = 50
        system = LinearSystem(
            rod(n),
            [[float(i < 10)] for i in range(n)],
            [[float(i > 35) for i in range(n)]],
        )
        errors = []
        for count in (2, 6, 14):
            waves = [
                [math.sin(math.pi * k * (i + 1) / (n + 1)) for i in range(n)]
                for k in range(1, count + 1)
            ]
            found = project(system, waves)
            self.assertEqual(found.model.size, count + 2)
            assert found.gain_error is not None and found.noise_error is not None
            worst = max(
                distance(system, found.model, 1j * w)
                for w in (0.0, *(2.0**k for k in range(-2, 16)))
            )
            self.assertLessEqual(worst, found.gain_error)
            errors.append(found.gain_error)
            gap = system.noise_deviation()[0][0] - found.model.noise_deviation()[0][1]
            self.assertLessEqual(gap, found.noise_error)
        self.assertGreater(errors[0], 10.0 * errors[1])
        self.assertGreater(errors[1], 10.0 * errors[2])

    def test_noise_of_the_difference(self) -> None:
        """The bound for noise against the Gramian of the full and the small system."""
        n = 24
        system = LinearSystem(
            rod(n, 30.0),
            [[float(i < 5)] for i in range(n)],
            [[float(i > 17) for i in range(n)]],
        )
        found = balanced_truncation(system, order=3)
        assert isinstance(system.state, CSRMatrix) and found.noise_error is not None
        dense = system.state.to_dense(max_entries=n * n)
        a = [[*row, 0.0, 0.0, 0.0] for row in dense]
        a += [[*([0.0] * n), *row] for row in _rows(found.model)]
        root = lyapunov_factor(a, [*system.inputs, *found.model.inputs])
        row = [*system.outputs[0], *(-v for v in found.model.outputs[0])]
        exact = math.hypot(
            *(math.fsum(map(float.__mul__, row, c)) for c in zip(*root, strict=True))
        )
        self.assertLessEqual(exact, found.noise_error[0])
        self.assertLess(found.noise_error[0], exact * (1.0 + 1e-3))

    def test_energy_that_grows(self) -> None:
        """Without falling energy the result is marked as an estimate."""
        n = 8
        builder = COOBuilder((n, n))
        for i in range(n):
            builder.add(i, i, -1.0 - 0.2 * i)
            if i + 1 < n:
                builder.add(i, i + 1, 4.0)
        system = LinearSystem(
            builder.to_csr(),
            [[float(i == n - 1)] for i in range(n)],
            [[1.0] + [0.0] * 7],
        )
        found = balanced_truncation(system, order=5)
        self.assertFalse(found.proved)
        self.assertIsNone(found.noise_error)
        with self.assertRaises(ValueError):
            system.noise_deviation()


class SystemTests(unittest.TestCase):
    """The class of linear systems."""

    def test_transfer(self) -> None:
        """An oscillator at three points of the plane."""
        system = LinearSystem(
            [[0.0, 1.0], [-4.0, -0.5]], [[0.0], [1.0]], [[1.0, 0.0]], [[0.25]]
        )
        for s in (0.0, 1.5j, 0.3 - 2.0j):
            exact = 1.0 / (s * s + 0.5 * s + 4.0) + 0.25
            self.assertAlmostEqual(
                abs(system.transfer(s)[0][0] - exact), 0.0, delta=1e-15
            )
        with self.assertRaises(ArithmeticError):
            LinearSystem([[-1.0]], [[1.0]], [[1.0]]).transfer(-1.0)

    def test_noise_of_an_oscillator(self) -> None:
        """``x'' + c x' + k x = w`` has the variance ``1/(2 c k)``."""
        system = LinearSystem([[0.0, 1.0], [-4.0, -0.5]], [[0.0], [1.0]], [[1.0, 0.0]])
        low, high = system.noise_deviation()[0]
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)
        self.assertLess(high - low, 1e-13)
        with self.assertRaises(ValueError):
            LinearSystem([[-1.0]], [[1.0]], [[1.0]], [[1.0]]).noise_deviation()

    def test_shapes(self) -> None:
        """Matrices that do not fit."""
        with self.assertRaises(ValueError):
            LinearSystem([[1.0, 2.0]], [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[1.0]], [[1.0], [2.0]], [[1.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[1.0]], [[1.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[1.0]], [[1.0]], [[1.0]], [[1.0, 2.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[1.0]], [[1.0]], [[1.0]], None, [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[math.nan]], [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            LinearSystem([[1.0]], [], [[1.0]])
        with self.assertRaises(ValueError):
            project(LinearSystem([[-1.0]], [[1.0]], [[1.0]]), [[1.0, 2.0]])


if __name__ == "__main__":
    unittest.main()
