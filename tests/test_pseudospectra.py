"""Tests of pseudospectra, growth and gains against closed forms."""

from __future__ import annotations

import math
import random
import unittest
from typing import Any

from uncertis.numerics.spectral import (
    SpectralBounds,
    distance_to_instability,
    h_infinity_norm,
    kreiss_constant,
    numerical_range,
    power_growth,
    pseudospectral_abscissa,
    resolvent_norm,
    transient_growth,
)
from uncertis.numerics.spectral.pseudospectra import _line_is_free


def shifted_block(gain: float, rate: float = 1.0) -> list[list[float]]:
    """Return a block with the eigenvalue ``-rate`` twice and a coupling."""
    return [[-rate, gain], [0.0, -rate]]


class BoundsCase(unittest.TestCase):
    """A check that a number lies between two bounds."""

    def contains(self, found: SpectralBounds, exact: float, width: float) -> None:
        """Check both bounds and their distance."""
        slack = 1e-11 * (1.0 + abs(exact))
        self.assertLessEqual(found.lower, exact + slack)
        self.assertGreaterEqual(found.upper, exact - slack)
        self.assertLessEqual(found.upper - found.lower, width + slack)
        self.assertLessEqual(found.lower, found.middle)
        self.assertLessEqual(found.middle, found.upper)


class PseudospectrumTests(BoundsCase):
    """Eigenvalues of near matrices."""

    def test_resolvent_of_a_block(self) -> None:
        """``|z + 1|^2 = s (s + k)`` for the smallest singular value ``s``."""
        rng = random.Random(1)
        for _ in range(40):
            gain = 10.0 ** rng.uniform(-3.0, 3.0)
            z = complex(rng.gauss(-1.0, 1.0), rng.gauss(0.0, 1.0))
            square = abs(z + 1.0) ** 2
            smallest = 2.0 * square / (gain + math.sqrt(gain**2 + 4.0 * square))
            found = resolvent_norm(shifted_block(gain), z)
            self.contains(found, 1.0 / smallest, 1e-7 / smallest)
        self.assertEqual(resolvent_norm(shifted_block(1.0), -1.0).upper, math.inf)

    def test_abscissa_of_a_block(self) -> None:
        """The set is a disc with the radius ``(e^2 + e k)^(1/2)``."""
        for gain in (0.0, 1.0, 100.0):
            for size in (1e-6, 1e-2, 1.0):
                found = pseudospectral_abscissa(shifted_block(gain), size)
                radius = math.sqrt(size**2 + size * gain)
                self.contains(found, radius - 1.0, 5e-3 * radius)

    def test_normal_matrices(self) -> None:
        """For normal matrices the set grows by the size of the change."""
        c, s = math.cos(0.4), math.sin(0.4)
        turn = [[c, -s], [s, c]]
        a = [
            [
                sum(turn[i][k] * d * turn[j][k] for k, d in enumerate((-2.0, 0.5)))
                for j in range(2)
            ]
            for i in range(2)
        ]
        found = pseudospectral_abscissa(a, 0.25, tolerance=1e-4)
        self.contains(found, 0.75, 1e-4)
        rotation = [[-0.1, 3.0], [-3.0, -0.1]]
        found = pseudospectral_abscissa(rotation, 0.5)
        self.contains(found, 0.4, 2e-3)
        point: Any = found.point
        self.assertAlmostEqual(abs(point.imag), 3.0, delta=1e-6)

    def test_point_between_the_eigenvalues(self) -> None:
        """The farthest point lies on the real axis, the eigenvalues do not."""
        # With s = x^2 on the axis: (s + 1)^2 + 1 = 2 s + 100.01.
        found = pseudospectral_abscissa([[-1.0, 10.0], [-0.1, -1.0]], 1.0)
        self.contains(found, 98.01**0.25 - 1.0, 5e-3)
        point: Any = found.point
        self.assertAlmostEqual(point.imag, 0.0, delta=1e-6)

    def test_a_line_through_the_set_is_never_free(self) -> None:
        """The discs do not step over a narrow part of the set."""
        n, size = 6, 1e-3
        shift = 3.7
        t = [
            [
                complex(-1.0, shift) if i == j else 1.0 + 0.0j if j == i + 1 else 0.0j
                for j in range(n)
            ]
            for i in range(n)
        ]
        edge = pseudospectral_abscissa(t, size, tolerance=1e-4)
        width = edge.lower + 1.0
        for k in range(60):
            line = -1.0 + width * (1.0 - 10.0 ** (-1.0 - 0.05 * k))
            self.assertLess(_line_is_free(t, line, size), 0)
        self.assertGreater(_line_is_free(t, edge.upper, size), 0)

    def test_distance_to_instability(self) -> None:
        """A block, a rotation and matrices that are not stable."""
        for gain in (0.0, 1.0, 1000.0):
            exact = 2.0 / (gain + math.sqrt(gain**2 + 4.0))
            found = distance_to_instability(shifted_block(gain))
            self.contains(found, exact, 2e-3 * exact)
        found = distance_to_instability([[-0.1, 3.0], [-3.0, -0.1]])
        self.contains(found, 0.1, 1e-3)
        with self.assertRaises(ValueError):
            distance_to_instability([[0.0]])

    def test_change_that_reaches_the_axis(self) -> None:
        """The upper bound is reached by a change of this size."""
        a = [[-1.0, 5.0, 0.0], [0.0, -2.0, 7.0], [0.0, 0.0, -0.5]]
        found = distance_to_instability(a)
        # The determinant of A - E vanishes for the best change of rank one at z = 0.
        self.assertLess(found.upper, 0.05)
        self.contains(
            resolvent_norm(a, complex(0.0, found.point)),
            1.0 / found.upper,
            1e-6 / found.upper,
        )


class GrowthTests(BoundsCase):
    """Exponentials and powers."""

    def test_growth_of_a_block(self) -> None:
        """The largest value of ``exp(-t) exp(asinh(k t/2))``."""
        for gain in (2.5, 10.0, 300.0):
            half = math.sqrt(0.25 * gain**2 - 1.0)
            time = 2.0 * half / gain
            exact = math.exp(math.asinh(half) - time)
            found = transient_growth(shifted_block(gain))
            self.contains(found, exact, 1.1e-3 * exact)
            point: Any = found.point
            self.assertAlmostEqual(point, time, delta=0.05)

    def test_no_growth(self) -> None:
        """If the symmetric part is negative the largest norm is one."""
        found = transient_growth(shifted_block(1.5))
        self.assertEqual((found.lower, found.upper), (1.0, 1.0))
        with self.assertRaises(ValueError):
            transient_growth([[0.0, 1.0], [0.0, -1.0]])
        with self.assertRaises(ValueError):
            transient_growth(shifted_block(3.0), tolerance=0.0)

    def test_chains(self) -> None:
        """A chain of eight decaying states grows before it decays."""
        n = 8
        chain = [
            [-1.0 if i == j else 1.8 if j == i + 1 else 0.0 for j in range(n)]
            for i in range(n)
        ]
        found = transient_growth(chain)
        # exp(t A) is known: entries exp(-t) (1.8 t)^k / k!. Its norm at one time.
        time: Any = found.point
        entries = [
            math.exp(-time) * (1.8 * time) ** k / math.factorial(k) for k in range(n)
        ]
        frobenius = math.sqrt(math.fsum((n - k) * v * v for k, v in enumerate(entries)))
        self.assertLess(found.lower, frobenius)
        self.assertGreater(found.lower, max(entries))
        self.assertGreater(found.lower, 10.0)

    def test_powers(self) -> None:
        """Powers of a block are known."""
        rate, gain = 0.9, 2.0
        exact = 1.0
        for k in range(1, 400):
            corner = k * gain * rate ** (k - 1)
            top = 0.5 * (corner + math.sqrt(corner**2 + 4.0 * rate ** (2 * k)))
            exact = max(exact, top)
        found = power_growth([[rate, gain], [0.0, rate]])
        self.contains(found, exact, 1e-9)
        self.assertAlmostEqual(power_growth([[0.5]]).upper, 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            power_growth([[1.0]])

    def test_constant_of_kreiss(self) -> None:
        """One for normal matrices; below the growth for all."""
        found = kreiss_constant([[-1.0, 0.0], [0.0, -3.0]])
        self.assertAlmostEqual(found.lower, 1.0, delta=1e-9)
        block = shifted_block(30.0)
        found = kreiss_constant(block)
        growth = transient_growth(block)
        self.assertLessEqual(found.lower, growth.upper)
        self.assertGreaterEqual(2.0 * math.e * found.lower, growth.lower)
        # x |R(x)| = x (k + (k^2 + 4 (x+1)^2)^(1/2)) / (2 (x+1)^2) on the real axis.
        exact = max(
            x
            * (30.0 + math.sqrt(900.0 + 4.0 * (x + 1.0) ** 2))
            / (2.0 * (x + 1.0) ** 2)
            for x in (0.001 * k for k in range(1, 20000))
        )
        self.assertAlmostEqual(found.lower, exact, delta=2e-3 * exact)


class RangeAndGainTests(BoundsCase):
    """Numerical range and gains of systems."""

    def test_numerical_range_of_a_block(self) -> None:
        """A disc around the eigenvalue with half the coupling as radius."""
        found = numerical_range(shifted_block(4.0), directions=24)
        for z in found.inner:
            self.assertAlmostEqual(abs(z + 1.0), 2.0, delta=1e-12)
        for z in found.outer:
            self.assertGreaterEqual(abs(z + 1.0), 2.0 - 1e-12)
            self.assertLess(abs(z + 1.0), 2.0 / math.cos(math.pi / 24) + 1e-9)
        self.assertAlmostEqual(found.abscissa, 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            numerical_range([[1.0]], directions=2)

    def test_inner_and_outer_polygon(self) -> None:
        """Values for random vectors lie in the outer polygon."""
        rng = random.Random(3)
        a = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(4)]
        found = numerical_range(a, directions=16)
        for _ in range(200):
            v = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(4)]
            norm = sum(abs(x) ** 2 for x in v)
            z = (
                sum(
                    v[i].conjugate() * a[i][j] * v[j]
                    for i in range(4)
                    for j in range(4)
                )
                / norm
            )
            for p, q in zip(
                found.outer, found.outer[1:] + found.outer[:1], strict=True
            ):
                side = (q - p).conjugate() * (z - p)
                self.assertGreater(side.imag, -1e-12)

    def test_gain_of_an_oscillator(self) -> None:
        """``1/(2 d (1 - d^2)^(1/2))`` for the damping ``d``."""
        for damping in (0.01, 0.2):
            a = [[0.0, 1.0], [-1.0, -2.0 * damping]]
            found = h_infinity_norm(a, [[0.0], [1.0]], [[1.0, 0.0]])
            exact = 0.5 / (damping * math.sqrt(1.0 - damping**2))
            self.contains(found, exact, 1.1e-3 * exact)
            point: Any = found.point
            self.assertAlmostEqual(
                abs(point), math.sqrt(1.0 - 2.0 * damping**2), delta=1e-4
            )

    def test_gain_at_high_frequencies(self) -> None:
        """A direct path can be the largest gain."""
        found = h_infinity_norm([[-1.0]], [[1.0]], [[-1.0]], [[2.0]])
        # 2 - 1/(1 + i w) has the modulus between one and two.
        self.contains(found, 2.0, 5e-3)
        self.assertEqual(found.point, math.inf)
        found = h_infinity_norm([[-1.0]], [[1.0, 1.0]], [[3.0], [4.0]])
        self.contains(found, 5.0 * math.sqrt(2.0), 1e-2)

    def test_wrong_input_is_refused(self) -> None:
        """Shapes, stability and tolerances."""
        with self.assertRaises(ValueError):
            h_infinity_norm([[1.0]], [[1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            h_infinity_norm([[-1.0]], [[1.0], [1.0]], [[1.0]])
        with self.assertRaises(ValueError):
            h_infinity_norm([[-1.0]], [[1.0]], [[1.0]], [[1.0, 1.0]])
        with self.assertRaises(ValueError):
            pseudospectral_abscissa([[-1.0]], 0.0)
        with self.assertRaises(ValueError):
            pseudospectral_abscissa([[-1.0]], 1.0, tolerance=2.0)


if __name__ == "__main__":
    unittest.main()
