"""Tests for the semi-major-axis direction and the orbital directional cubature.

Expected values come from independent routes:

* the gradient of the semi-major axis against central finite differences of
  the vis-viva expression;
* a closed-form two-body propagator written in this file (elements to state,
  then the Kepler equation in the eccentric anomaly and the ``f`` and ``g``
  functions), validated by a return to the start after one period and by
  conservation of energy and angular momentum;
* a reference rule with many more points (41 line points, degree-five
  complement), whose own agreement with a larger one is checked in the
  accuracy test.

References:
    [EQ-AERO-ORBUQ-001], [EQ-MEAS-FUS-156].

"""

from __future__ import annotations

import math
import unittest
from collections.abc import Sequence

from uncertis.engineering.aerospace import (
    orbital_cubature_transform,
    semi_major_axis_gradient,
)
from uncertis.measurement import (
    directional_cubature_transform,
    positive_cubature_transform,
)
from uncertis.numerics.linalg import cholesky_semidefinite

MU = 398600.4418
SEMI_MAJOR = 7000.0
PERIOD = 2.0 * math.pi * math.sqrt(SEMI_MAJOR**3 / MU)


def semi_major_axis(state: Sequence[float]) -> float:
    """Return the vis-viva semi-major axis of a six-state.

    Args:
        state: Position (km) then velocity (km/s).

    Returns:
        ``1 / (2 / r - v.v / mu)``.

    References:
        [EQ-AERO-ORBUQ-001]. Oracle (vis-viva, classical).

    """
    r = math.sqrt(sum(c * c for c in state[:3]))
    v2 = sum(c * c for c in state[3:])
    return 1.0 / (2.0 / r - v2 / MU)


def elements_to_state(
    a: float, e: float, inc: float, raan: float, argp: float
) -> tuple[float, ...]:
    """Return the state at perigee (mean anomaly zero) for given elements.

    Args:
        a: Semi-major axis in km.
        e: Eccentricity.
        inc: Inclination in rad.
        raan: Right ascension of the ascending node in rad.
        argp: Argument of perigee in rad.

    Returns:
        Position (km) and velocity (km/s) in the inertial frame.

    References:
        [EQ-AERO-ORBUQ-001]. Oracle (classical orbital mechanics).

    """
    r = a * (1.0 - e)
    pos = (r, 0.0, 0.0)
    vel = (0.0, math.sqrt(MU / (a * (1.0 - e * e))) * (1.0 + e), 0.0)
    c, s = math.cos, math.sin
    rot = (
        (
            c(raan) * c(argp) - s(raan) * s(argp) * c(inc),
            -c(raan) * s(argp) - s(raan) * c(argp) * c(inc),
            s(raan) * s(inc),
        ),
        (
            s(raan) * c(argp) + c(raan) * s(argp) * c(inc),
            -s(raan) * s(argp) + c(raan) * c(argp) * c(inc),
            -c(raan) * s(inc),
        ),
        (s(argp) * s(inc), c(argp) * s(inc), c(inc)),
    )

    def apply(v: Sequence[float]) -> tuple[float, ...]:
        """Rotate a perifocal vector to the inertial frame.

        Args:
            v: A perifocal vector.

        Returns:
            ``R v``.

        References:
            [EQ-AERO-ORBUQ-001]. No mathematical equation is evaluated.

        """
        return tuple(sum(rot[i][j] * v[j] for j in range(3)) for i in range(3))

    return apply(pos) + apply(vel)


def kepler_propagate(state: Sequence[float], dt: float) -> tuple[float, ...]:
    """Propagate a two-body state exactly with the ``f`` and ``g`` functions.

    Args:
        state: Position (km) and velocity (km/s) of an elliptic orbit.
        dt: Time step in s.

    Returns:
        The state after ``dt``: the Kepler equation
        ``n dt = dE + c1 (1 - cos dE) - c2 sin dE`` with ``c1 = r0.v0 /
        sqrt(mu a)`` and ``c2 = 1 - r0 / a`` is solved for the eccentric
        anomaly difference by Newton's method.

    References:
        [EQ-AERO-ORBUQ-001]. Oracle (Battin; Vallado, ``f`` and ``g`` series
        in the universal form, classical).

    """
    r0v, v0v = state[:3], state[3:]
    r0 = math.sqrt(sum(c * c for c in r0v))
    a = semi_major_axis(state)
    sigma = sum(x * y for x, y in zip(r0v, v0v, strict=True)) / math.sqrt(MU)
    c1, c2 = sigma / math.sqrt(a), 1.0 - r0 / a
    target = math.sqrt(MU / a**3) * dt
    e_diff = target
    for _ in range(100):
        residual = e_diff + c1 * (1.0 - math.cos(e_diff)) - c2 * math.sin(e_diff)
        slope = 1.0 + c1 * math.sin(e_diff) - c2 * math.cos(e_diff)
        step = (residual - target) / slope
        e_diff -= step
        if abs(step) < 1e-15 * max(1.0, abs(e_diff)):
            break
    cos_e, sin_e = math.cos(e_diff), math.sin(e_diff)
    r = a + (r0 - a) * cos_e + sigma * math.sqrt(a) * sin_e
    f = 1.0 - a / r0 * (1.0 - cos_e)
    g = dt - math.sqrt(a**3 / MU) * (e_diff - sin_e)
    f_dot = -math.sqrt(MU * a) / (r * r0) * sin_e
    g_dot = 1.0 - a / r * (1.0 - cos_e)
    return tuple(f * x + g * y for x, y in zip(r0v, v0v, strict=True)) + tuple(
        f_dot * x + g_dot * y for x, y in zip(r0v, v0v, strict=True)
    )


def nominal_state() -> tuple[float, ...]:
    """Return the nominal state of the accuracy test.

    Returns:
        The state for ``a = 7000 km``, ``e = 0.01``, ``i = 50 deg``,
        ``RAAN = 30 deg``, ``argp = 40 deg`` and mean anomaly zero.

    References:
        [EQ-AERO-ORBUQ-001]. No mathematical equation is evaluated.

    """
    d2r = math.pi / 180.0
    return elements_to_state(SEMI_MAJOR, 0.01, 50.0 * d2r, 30.0 * d2r, 40.0 * d2r)


class SemiMajorAxisGradientTests(unittest.TestCase):
    """The gradient of the semi-major axis."""

    def test_matches_central_differences(self) -> None:
        """Each entry agrees with a central difference to 1e-7 of the largest."""
        state = nominal_state()
        grad = semi_major_axis_gradient(state[:3], state[3:])
        self.assertEqual(len(grad), 6)
        scale = max(abs(g) for g in grad)
        for i in range(6):
            h = 1e-2 if i < 3 else 1e-5
            up = list(state)
            down = list(state)
            up[i] += h
            down[i] -= h
            fd = (semi_major_axis(up) - semi_major_axis(down)) / (2.0 * h)
            self.assertLess(abs(fd - grad[i]), 1e-7 * scale, i)

    def test_circular_orbit_gradient_is_along_velocity_and_radius(self) -> None:
        """On a circular orbit the gradient is ``2 r_vec / r`` and ``2 a^2 v / mu``."""
        r = 7000.0
        v = math.sqrt(MU / r)
        grad = semi_major_axis_gradient((r, 0.0, 0.0), (0.0, v, 0.0))
        self.assertAlmostEqual(grad[0], 2.0, places=12)
        self.assertAlmostEqual(grad[4], 2.0 * r * r * v / MU, places=9)
        self.assertEqual((grad[1], grad[2], grad[3], grad[5]), (0.0,) * 4)

    def test_validation(self) -> None:
        """Hyperbolic, parabolic and malformed inputs raise ``ValueError``."""
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0, 0.0), (0.0, 12.0, 0.0))
        escape = math.sqrt(2.0 * MU / 7000.0)
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0, 0.0), (0.0, escape, 0.0))
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0), (0.0, 7.5, 0.0))
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0, 0.0), (0.0, 7.5, 0.0, 0.0))
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0, 0.0), (0.0, float("nan"), 0.0))
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((0.0, 0.0, 0.0), (0.0, 7.5, 0.0))
        with self.assertRaises(ValueError):
            semi_major_axis_gradient((7000.0, 0.0, 0.0), (0.0, 7.5, 0.0), mu=0.0)


class KeplerPropagatorTests(unittest.TestCase):
    """The propagator used as the oracle of the accuracy test."""

    def test_returns_to_the_start_after_one_period(self) -> None:
        """One period maps the state to itself to 1e-8 km (km/s)."""
        state = nominal_state()
        back = kepler_propagate(state, PERIOD)
        self.assertLess(max(abs(a - b) for a, b in zip(state, back, strict=True)), 1e-8)

    def test_conserves_energy_and_angular_momentum(self) -> None:
        """Vis-viva ``a`` and ``r x v`` are unchanged at an arbitrary time."""
        state = nominal_state()
        later = kepler_propagate(state, 12345.678)
        self.assertAlmostEqual(semi_major_axis(later) / SEMI_MAJOR, 1.0, places=12)

        def momentum(s: Sequence[float]) -> tuple[float, float, float]:
            """Return ``r x v``.

            Args:
                s: A six-state.

            Returns:
                The cross product.

            References:
                [EQ-AERO-ORBUQ-001]. No mathematical equation is evaluated.

            """
            r, v = s[:3], s[3:]
            return (
                r[1] * v[2] - r[2] * v[1],
                r[2] * v[0] - r[0] * v[2],
                r[0] * v[1] - r[1] * v[0],
            )

        h0, h1 = momentum(state), momentum(later)
        for x, y in zip(h0, h1, strict=True):
            self.assertLess(abs(x - y), 1e-9 * 7.5 * 7000.0)
        self.assertGreater(
            max(abs(a - b) for a, b in zip(state, later, strict=True)), 1000.0
        )


class OrbitalCubatureTests(unittest.TestCase):
    """The directional rule on a long two-body propagation."""

    def test_validation(self) -> None:
        """A state that is not a six-vector raises ``ValueError``."""
        state = nominal_state()
        cov = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]
        with self.assertRaises(ValueError):
            orbital_cubature_transform(lambda x: x, state[:5], cov)
        with self.assertRaises(ValueError):
            orbital_cubature_transform(lambda x: x, (7000.0, 0, 0, 0, 12.0, 0), cov)
        # One line point would return a wrong covariance (no variance along
        # the drift direction); the transform refuses it.
        with self.assertRaisesRegex(ValueError, "at least 2"):
            orbital_cubature_transform(lambda x: x, state, cov, line_points=1)

    def test_identity_propagation_returns_the_input_moments(self) -> None:
        """With ``propagate`` the identity, the moments are the input ones."""
        state = nominal_state()
        cov = [[0.0] * 6 for _ in range(6)]
        for i in range(3):
            cov[i][i] = 1.0
            cov[i + 3][i + 3] = 1e-6
        res = orbital_cubature_transform(lambda x: x, state, cov)
        self.assertEqual(res.points, 150)
        for i in range(6):
            self.assertLess(abs(res.mean[i] - state[i]), 1e-11)
            self.assertLess(abs(res.covariance[i][i] - cov[i][i]), 1e-12)

    def test_mean_error_after_long_propagation(self) -> None:
        """The 150-point directional rule beats the degree-seven positive rule.

        Two-body, ``a = 7000 km``, ``e = 0.01``, ``i = 50 deg``, initial
        standard deviations 1 km and 1 m/s per axis, 100 periods. Measured
        errors of the propagated mean in units of the reference covariance
        (Mahalanobis, reference 41 line points with a degree-five
        complement): 1.4e-8 for 15 line points with degree three (150
        points) and 5.6e-4 for the positive degree-seven rule (137 points).
        """
        state = nominal_state()
        cov = [[0.0] * 6 for _ in range(6)]
        for i in range(3):
            cov[i][i] = 1.0
            cov[i + 3][i + 3] = 1e-6

        def propagate(x: Sequence[float]) -> tuple[float, ...]:
            """Return the state 100 periods later.

            Args:
                x: The initial state.

            Returns:
                The propagated state.

            References:
                [EQ-AERO-ORBUQ-001]. No mathematical equation is evaluated.

            """
            return kepler_propagate(x, 100.0 * PERIOD)

        gradient = semi_major_axis_gradient(state[:3], state[3:])
        reference = directional_cubature_transform(
            propagate, state, cov, gradient, 41, 5
        )
        factor = cholesky_semidefinite(reference.covariance)

        def error(mean: Sequence[float]) -> float:
            """Return the Mahalanobis distance to the reference mean.

            Args:
                mean: A propagated mean.

            Returns:
                ``sqrt(d' S^-1 d)`` with ``S`` the reference covariance.

            References:
                [EQ-AERO-ORBUQ-001]. No mathematical equation is evaluated.

            """
            d = [a - b for a, b in zip(mean, reference.mean, strict=True)]
            z: list[float] = []
            for i in range(6):
                z.append(
                    (d[i] - sum(factor[i][j] * z[j] for j in range(i))) / factor[i][i]
                )
            return math.sqrt(sum(c * c for c in z))

        directional = orbital_cubature_transform(propagate, state, cov)
        isotropic = positive_cubature_transform(propagate, state, cov, 7)
        self.assertEqual((directional.points, isotropic.points), (150, 137))
        # The reference is itself accurate: a larger rule agrees to 1e-9.
        larger = directional_cubature_transform(propagate, state, cov, gradient, 61, 7)
        self.assertLess(error(larger.mean), 1e-9)
        self.assertGreater(error(isotropic.mean), 1e-5)
        self.assertLess(error(directional.mean) * 100.0, error(isotropic.mean))


if __name__ == "__main__":
    unittest.main()
