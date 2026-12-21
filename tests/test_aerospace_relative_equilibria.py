"""Tests for the modes and the frequency sum rule of rotating equilibria.

Expected values come from independent routes: the closed-form frequencies of
the triangular libration points and of the relative motion about a circular
orbit, the determinant of the characteristic matrix evaluated in complex
arithmetic, the field of random point masses written in this file, and the
published periods of the stable equilibrium of asteroid Bennu.

References:
    [EQ-AERO-RELEQ-001], [EQ-AERO-RELEQ-002], [REF-SCHEERES-ETAL-2019-BENNU].

"""

from __future__ import annotations

import cmath
import math
import random
import unittest

from uncertis.engineering.aerospace import (
    GRAVITATIONAL_CONSTANT,
    density_from_frequencies,
    frequency_square_sum,
    remaining_frequency,
    rotating_equilibrium_modes,
)

AXIS = (0.0, 0.0, 1.0)


def point_mass_jacobian(
    masses: list[float], places: list[list[float]]
) -> list[list[float]]:
    """Return the Jacobian at the origin of the attraction of point masses."""
    total = [[0.0] * 3 for _ in range(3)]
    for mass, place in zip(masses, places, strict=True):
        r2 = sum(c * c for c in place)
        for i in range(3):
            for j in range(3):
                total[i][j] += (
                    mass * (3.0 * place[i] * place[j] - r2 * (i == j)) / r2**2.5
                )
    return total


def characteristic(
    jacobian: list[list[float]], w: list[float], lam: complex
) -> complex:
    """Return ``det(lam^2 I + 2 lam [w]x - G - |w|^2 I + w w')`` by expansion."""
    cross = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]]
    rate2 = sum(c * c for c in w)
    m = [
        [
            (lam * lam - rate2) * (i == j)
            + 2.0 * lam * cross[i][j]
            - jacobian[i][j]
            + w[i] * w[j]
            for j in range(3)
        ]
        for i in range(3)
    ]
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def random_field(rng: random.Random) -> tuple[list[list[float]], list[float]]:
    """Return the field of random masses and a spin axis in any direction."""
    places = [[rng.gauss(0.0, 1.0) + 0.3 for _ in range(3)] for _ in range(5)]
    masses = [rng.uniform(0.05, 0.4) for _ in range(5)]
    return (
        point_mass_jacobian(masses, places),
        [rng.gauss(0.0, 1.0) for _ in range(3)],
    )


class ModeTests(unittest.TestCase):
    """The modes against closed forms and the characteristic matrix."""

    def test_triangular_point_matches_the_classical_frequencies(self) -> None:
        """At L4, ``f^2 = (1 -+ sqrt(1 - 27 m (1 - m))) / 2`` and 1."""
        for m in (0.0001, 0.01215, 0.038):
            off = 0.75 * math.sqrt(3.0) * (1.0 - 2.0 * m)
            jacobian = [[-0.25, off, 0.0], [off, 1.25, 0.0], [0.0, 0.0, -1.0]]
            modes = rotating_equilibrium_modes(jacobian, AXIS)
            split = math.sqrt(1.0 - 27.0 * m * (1.0 - m))
            expected = (0.5 * (1.0 - split), 0.5 * (1.0 + split), 1.0)
            for value, reference in zip(
                modes.squared_frequencies, expected, strict=True
            ):
                self.assertAlmostEqual(value.real, reference, places=11)
                self.assertAlmostEqual(value.imag, 0.0, places=11)
            self.assertTrue(modes.stable)

    def test_triangular_point_is_unstable_above_the_routh_ratio(self) -> None:
        """Above the Routh mass ratio two squared frequencies are complex."""
        m = 0.0386
        off = 0.75 * math.sqrt(3.0) * (1.0 - 2.0 * m)
        jacobian = [[-0.25, off, 0.0], [off, 1.25, 0.0], [0.0, 0.0, -1.0]]
        modes = rotating_equilibrium_modes(jacobian, AXIS)
        self.assertFalse(modes.stable)
        self.assertGreater(max(abs(z.imag) for z in modes.squared_frequencies), 1e-3)

    def test_circular_orbit_has_the_drift_mode(self) -> None:
        """Relative motion about a circular orbit: 0, n and n, not stable."""
        n = 1.1e-3
        jacobian = [[2 * n * n, 0, 0], [0, -n * n, 0], [0, 0, -n * n]]
        modes = rotating_equilibrium_modes(jacobian, (0.0, 0.0, n))
        for value, reference in zip(
            modes.squared_frequencies, (0.0, 1.0, 1.0), strict=True
        ):
            self.assertAlmostEqual(abs(value / (n * n) - reference), 0.0, places=6)
        self.assertFalse(modes.stable)

    def test_random_fields_solve_the_characteristic_equation(self) -> None:
        """Every mode makes the characteristic matrix singular."""
        rng = random.Random(20261221)
        for _ in range(200):
            jacobian, w = random_field(rng)
            modes = rotating_equilibrium_modes(jacobian, w)
            scale = sum(c * c for c in w) + max(abs(c) for r in jacobian for c in r)
            for square in modes.squared_frequencies:
                residual = characteristic(jacobian, w, cmath.sqrt(-square))
                self.assertLess(abs(residual), 1e-9 * (scale + abs(square)) ** 3)

    def test_random_fields_obey_the_sum_rule(self) -> None:
        """The sum is ``2 |w|^2`` for any vacuum field and any spin axis."""
        rng = random.Random(7)
        for _ in range(200):
            jacobian, w = random_field(rng)
            modes = rotating_equilibrium_modes(jacobian, w)
            total = sum(modes.squared_frequencies)
            scale = max(abs(z) for z in modes.squared_frequencies)
            expected = 2.0 * sum(c * c for c in w)
            self.assertLess(abs(total - expected), 1e-11 * scale)
            self.assertLess(abs(modes.square_sum - expected), 1e-11 * scale)

    def test_invalid_input_is_refused(self) -> None:
        """Asymmetric, misshapen or spinless input raises ``ValueError``."""
        good = [[2.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
        with self.assertRaises(ValueError):
            rotating_equilibrium_modes([[0, 1, 0], [0, 0, 0], [0, 0, 0]], AXIS)
        with self.assertRaises(ValueError):
            rotating_equilibrium_modes(good, (0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            rotating_equilibrium_modes(good[:2], AXIS)
        with self.assertRaises(ValueError):
            rotating_equilibrium_modes(good, (0.0, 1.0))


class SumRuleTests(unittest.TestCase):
    """The sum rule and its two uses."""

    def test_bennu_published_periods_obey_the_sum_rule(self) -> None:
        """Periods 5.8, 8.6 and 3.9 h and the 4.296056 h spin agree to rounding."""
        spin = 2.0 * math.pi / 4.296056
        periods = (5.8, 8.6, 3.9)
        low = sum((2.0 * math.pi / (p + 0.05)) ** 2 for p in periods)
        high = sum((2.0 * math.pi / (p - 0.05)) ** 2 for p in periods)
        self.assertLess(low, frequency_square_sum(spin))
        self.assertGreater(high, frequency_square_sum(spin))

    def test_bennu_third_period_follows_from_the_other_two(self) -> None:
        """The in-plane periods give the published 3.9 h out-of-plane period."""
        spin = 2.0 * math.pi / 4.296056
        third = remaining_frequency(spin, 2 * math.pi / 5.8, 2 * math.pi / 8.6)
        self.assertEqual(third.imag, 0.0)
        self.assertAlmostEqual(2.0 * math.pi / third.real, 3.9, delta=0.05)

    def test_missing_unstable_direction_is_imaginary(self) -> None:
        """At a collinear point the third value is the growth rate."""
        c = 4.0
        plane = 0.5 * (2.0 - c + math.sqrt(9.0 * c * c - 8.0 * c))
        growth2 = 0.5 * (c - 2.0 + math.sqrt(9.0 * c * c - 8.0 * c))
        third = remaining_frequency(1.0, math.sqrt(plane), math.sqrt(c))
        self.assertAlmostEqual(third.real, 0.0, places=12)
        self.assertAlmostEqual(third.imag**2, growth2, places=12)

    def test_sun_earth_l1_periods_give_the_operational_doubling_time(self) -> None:
        """Two oscillation periods give the 16-day doubling used for WIND."""
        year = 365.25636
        growth = remaining_frequency(
            2.0 * math.pi / year, 2.0 * math.pi / 175.06, 2.0 * math.pi / 181.25
        )
        self.assertEqual(growth.real, 0.0)
        self.assertAlmostEqual(math.log(2.0) / growth.imag, 16.0, delta=0.5)

    def test_density_inside_a_uniform_sphere(self) -> None:
        """At the centre of a spinning uniform sphere the density comes back."""
        density, spin = 1190.0, 1e-4
        g = -4.0 * math.pi * GRAVITATIONAL_CONSTANT * density / 3.0
        jacobian = [[g * (i == j) for j in range(3)] for i in range(3)]
        modes = rotating_equilibrium_modes(jacobian, (0.0, 0.0, spin))
        root = math.sqrt(-g)
        # Inertial frequency k seen in the rotating frame: k - w, k and k + w.
        expected = (root - spin, root, root + spin)
        for value, reference in zip(modes.squared_frequencies, expected, strict=True):
            self.assertAlmostEqual(value.real / reference**2, 1.0, places=10)
        self.assertAlmostEqual(
            density_from_frequencies(spin, expected) / density, 1.0, places=10
        )

    def test_invalid_levels_are_refused(self) -> None:
        """A zero spin, a negative density or frequency raises ``ValueError``."""
        with self.assertRaises(ValueError):
            frequency_square_sum(0.0)
        with self.assertRaises(ValueError):
            frequency_square_sum(1.0, -1.0)
        with self.assertRaises(ValueError):
            remaining_frequency(1.0, -1.0, 1.0)
        with self.assertRaises(ValueError):
            density_from_frequencies(1.0, (1.0, 1.0))
        with self.assertRaises(ValueError):
            density_from_frequencies(1.0, (1.0, 1.0, -1.0))


if __name__ == "__main__":
    unittest.main()
