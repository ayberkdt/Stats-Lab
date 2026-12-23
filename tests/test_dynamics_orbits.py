"""Tests of periodic orbits, families, manifolds and the three-body problem.

References (ADR-0620): 30-digit values of the van der Pol oscillator, a
published orbit of the Lorenz system, systems whose multipliers and
bifurcations are known in closed form, exact separatrices, and integrations
with ``mpmath`` that do not use the package (``dynamics_oracles``).
"""

from __future__ import annotations

import math
import unittest

from dynamics_oracles import (
    EARTH_MOON,
    LORENZ_AB_PERIOD,
    VAN_DER_POL_AMPLITUDE,
    VAN_DER_POL_PERIOD,
    solution,
    three_body_space,
)

from uncertis.dynamics import (
    ContinuationError,
    continue_periodic_orbits,
    continue_symmetric_orbits,
    find_periodic_orbit,
    find_symmetric_orbit,
    orbit_manifold_seeds,
    parameterize_manifold,
)
from uncertis.engineering.aerospace import ThreeBodyProblem
from uncertis.numerics import TaylorFlow, admath


def _lorenz(t, x):
    return (
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / 3,
    )


class PeriodicOrbits(unittest.TestCase):
    """Single orbits and their multipliers."""

    def test_van_der_pol(self) -> None:
        """Period to fourteen digits; the second multiplier from the trace."""
        flow = TaylorFlow(lambda t, x: (x[1], (1 - x[0] ** 2) * x[1] - x[0]), 2)
        orbit = find_periodic_orbit(flow, [2.0, 0.0], 6.5)
        self.assertAlmostEqual(orbit.period, float(VAN_DER_POL_PERIOD), delta=2e-14)
        self.assertAlmostEqual(orbit.multipliers[0].real, 1.0, delta=1e-12)
        self.assertTrue(orbit.stable)
        # The amplitude is the largest x on the orbit.
        top = flow.crossing(
            orbit.state, lambda x: x[1], horizon=8.0, direction=-1
        ).state[0]
        self.assertAlmostEqual(top, float(VAN_DER_POL_AMPLITUDE), delta=1e-13)
        # Liouville: the product of the multipliers is exp of the mean trace.
        extended = TaylorFlow(
            lambda t, x: (x[1], (1 - x[0] ** 2) * x[1] - x[0], 1 - x[0] ** 2), 3
        )
        growth = extended.integrate([*orbit.state, 0.0], orbit.period).final[2]
        product = orbit.multipliers[0] * orbit.multipliers[1]
        self.assertAlmostEqual(product.real, math.exp(growth), delta=1e-13)
        self.assertAlmostEqual(orbit.exponents[1], growth / orbit.period, delta=1e-9)

    def test_unstable_orbit_in_segments(self) -> None:
        """Orbit AB of the Lorenz system by single and multiple shooting."""
        flow = TaylorFlow(_lorenz, 3)
        for segments in (1, 5):
            orbit = find_periodic_orbit(
                flow, [-13.7, -19.5, 27.1], 1.55, segments=segments
            )
            self.assertAlmostEqual(orbit.period, float(LORENZ_AB_PERIOD), delta=1e-11)
            self.assertAlmostEqual(orbit.multipliers[0].real, 4.712947273, delta=1e-7)
            self.assertFalse(orbit.stable)

    def test_a_poor_guess_is_tried_again_in_pieces(self) -> None:
        """Five percent away the iteration over the whole orbit leaves for a point."""
        flow = TaylorFlow(_lorenz, 3)
        guess = [-13.31, -20.665, 25.782]
        with self.assertRaisesRegex(ContinuationError, "equilibrium"):
            find_periodic_orbit(flow, guess, 1.5906, segments=1)
        orbit = find_periodic_orbit(flow, guess, 1.5906)
        self.assertAlmostEqual(orbit.period, float(LORENZ_AB_PERIOD), delta=1e-11)

    def test_member_of_a_conservative_family(self) -> None:
        """The pendulum with a prescribed period keeps it."""
        flow = TaylorFlow(lambda t, x: (x[1], -admath.sin(x[0])), 2)
        orbit = find_periodic_orbit(flow, [1.0, 0.0], 7.0, fixed_period=True)
        self.assertEqual(orbit.period, 7.0)
        self.assertLess(orbit.closure, 1e-12)
        self.assertAlmostEqual(abs(orbit.stability_indices[0]), 1.0, delta=1e-10)
        free = find_periodic_orbit(flow, [1.0, 0.0], 6.6)
        self.assertLess(free.closure, 1e-12)

    def test_equilibrium_is_not_an_orbit(self) -> None:
        """A guess that falls onto an equilibrium is refused."""
        flow = TaylorFlow(
            lambda t, x: (
                x[0] * (1 - x[0] ** 2 - x[1] ** 2) - x[1],
                x[1] * (1 - x[0] ** 2 - x[1] ** 2) + x[0],
            ),
            2,
        )
        with self.assertRaises(ContinuationError):
            find_periodic_orbit(flow, [1e-3, 0.0], 6.28)
        orbit = find_periodic_orbit(flow, [0.9, 0.0], 6.0)
        self.assertAlmostEqual(orbit.period, math.tau, delta=1e-12)
        self.assertAlmostEqual(
            orbit.multipliers[1].real, math.exp(-2 * math.tau), delta=1e-12
        )


def _circle(z):
    """Return the slopes of a stable unit circle of period two pi."""
    x, y = z
    r = 1 - x * x - y * y
    return x * r - y, y * r + x


class Bifurcations(unittest.TestCase):
    """Special orbits of families with known multipliers."""

    def test_fold_of_cycles(self) -> None:
        """``r' = r (p + r^2 - r^4)`` has a fold at ``p = -1/4``."""

        def field(t, x, p):
            s = x[0] ** 2 + x[1] ** 2
            g = p[0] + s - s * s
            return (x[0] * g - x[1], x[1] * g + x[0])

        flow = TaylorFlow(field, 2, parameters=1)
        start = find_periodic_orbit(flow, [1.0, 0.0], 6.28, parameters=[0.0])
        family = continue_periodic_orbits(
            flow,
            start,
            parameter_range=(-1, 0.3),
            direction=-1,
            max_step=0.1,
            # The unstable orbits shrink to the equilibrium at p = 0.
            stop=lambda orbit: math.hypot(*orbit.state) < 0.3,
        )
        (fold,) = [b for b in family.bifurcations if b.kind == "fold"]
        self.assertAlmostEqual(fold.orbit.parameters[0], -0.25, delta=1e-10)
        x, y = fold.orbit.state
        self.assertAlmostEqual(x * x + y * y, 0.5, delta=1e-5)
        # The other half of the family is unstable.
        self.assertTrue(family.orbits[0].stable)
        self.assertFalse(family.orbits[-1].stable)

    def test_period_doubling(self) -> None:
        """A transverse frame that turns by half gives ``-exp(2 pi p)``."""

        def field(t, z, p):
            a, b = _circle(z[:2])
            u, v = z[2], z[3]
            half, sum_ = 0.5 * (p[0] - 1), 0.5 * (p[0] + 1)
            c, s = z[0], z[1]
            size = u * u + v * v
            return (
                a,
                b,
                half * u + sum_ * (c * u + s * v) - 0.5 * v - u * size,
                half * v + sum_ * (s * u - c * v) + 0.5 * u - v * size,
            )

        flow = TaylorFlow(field, 4, parameters=1)
        start = find_periodic_orbit(flow, [1.0, 0, 0, 0], 6.28, parameters=[-0.3])
        smallest = min(v.real for v in start.multipliers)
        self.assertAlmostEqual(smallest, -math.exp(-0.3 * math.tau), delta=1e-9)
        family = continue_periodic_orbits(
            flow, start, parameter_range=(-0.4, 0.2), max_step=0.1
        )
        (double,) = [b for b in family.bifurcations if b.kind == "period_doubling"]
        self.assertAlmostEqual(double.orbit.parameters[0], 0.0, delta=1e-9)
        state, period = double.doubled_guess(0.2)
        orbit = find_periodic_orbit(flow, state, period, parameters=[0.04])
        self.assertAlmostEqual(orbit.period, 2 * math.tau, delta=1e-10)
        # On the new orbit the transverse radius is sqrt(p).
        self.assertAlmostEqual(math.hypot(*orbit.state[2:]), 0.2, delta=1e-9)

    def test_birth_of_a_torus(self) -> None:
        """A transverse pair ``exp(2 pi (p +- i w))`` leaves the unit circle."""

        def field(t, z, p):
            a, b = _circle(z[:2])
            u, v = z[2], z[3]
            size = u * u + v * v
            return (
                a,
                b,
                p[0] * u - 0.3 * v - u * size,
                0.3 * u + p[0] * v - v * size,
            )

        flow = TaylorFlow(field, 4, parameters=1)
        start = find_periodic_orbit(flow, [1.0, 0, 0, 0], 6.28, parameters=[-0.2])
        family = continue_periodic_orbits(
            flow, start, parameter_range=(-0.3, 0.2), max_step=0.1
        )
        (torus,) = [b for b in family.bifurcations if b.kind == "torus"]
        self.assertAlmostEqual(torus.orbit.parameters[0], 0.0, delta=1e-9)
        self.assertEqual(
            [b.kind for b in family.bifurcations if b.kind != "torus"], []
        )

    def test_cascade_of_the_roessler_system(self) -> None:
        """The doubled orbit exists after the first doubling only."""

        def field(t, x, p):
            return (-x[1] - x[2], x[0] + 0.2 * x[1], 0.2 + x[2] * (x[0] - p[0]))

        flow = TaylorFlow(field, 3, parameters=1)
        start = find_periodic_orbit(flow, [0.0, -3.9, 0.04], 5.73, parameters=[2.3])
        family = continue_periodic_orbits(
            flow, start, parameter_range=(2.0, 3.2), max_step=0.4
        )
        (double,) = [b for b in family.bifurcations if b.kind == "period_doubling"]
        value = double.orbit.parameters[0]
        self.assertAlmostEqual(value, 2.8324, delta=1e-3)
        state, period = double.doubled_guess(0.2)
        orbit = find_periodic_orbit(flow, state, period, parameters=[value + 0.1])
        self.assertAlmostEqual(orbit.period, 2 * double.orbit.period, delta=0.1)
        self.assertTrue(orbit.stable)
        half = flow.integrate(orbit.state, 0.5 * orbit.period, parameters=[value + 0.1])
        gap = max(abs(a - b) for a, b in zip(half.final, orbit.state, strict=True))
        self.assertGreater(gap, 0.05)


class SymmetricOrbits(unittest.TestCase):
    """Reversible systems."""

    def test_family_of_the_pendulum(self) -> None:
        """Every orbit of the family has the period of the elliptic integral."""
        import mpmath

        flow = TaylorFlow(lambda t, x: (x[1], -admath.sin(x[0])), 2)
        start = find_symmetric_orbit(flow, [0.5, 0.0], 3.2, (1, -1), fixed=0)
        family = continue_symmetric_orbits(
            flow,
            start,
            (1, -1),
            direction=[1.0, 0.0],
            step=0.1,
            max_step=0.3,
            max_points=9,
        )
        for orbit in family.orbits:
            exact = 4 * mpmath.ellipk(mpmath.sin(orbit.state[0] / 2) ** 2)
            self.assertAlmostEqual(orbit.period, float(exact), delta=1e-12)

    def test_bad_reflection(self) -> None:
        """The reflection must fix half of the states."""
        flow = TaylorFlow(_lorenz, 3)
        with self.assertRaises(ValueError):
            find_symmetric_orbit(flow, [1.0, 0, 0], 1.0, (1, -1, -1), fixed=0)
        with self.assertRaises(ValueError):
            find_symmetric_orbit(flow, [1.0, 0, 0], 1.0, (1, -1, 0), fixed=0)


class Manifolds(unittest.TestCase):
    """Charts of equilibria and tubes of orbits."""

    def test_separatrix_of_the_pendulum(self) -> None:
        """The energy on both manifolds of the upper equilibrium is one."""
        for stable, sign in ((True, -1.0), (False, 1.0)):
            chart = parameterize_manifold(
                lambda x: (x[1], -admath.sin(x[0])),
                [math.pi, 0.0],
                stable=stable,
                order=15,
            )
            self.assertAlmostEqual(chart.eigenvalues[0].real, sign, delta=1e-14)
            for s in (-1.0, -0.4, 0.7, 1.0):
                x, v = chart.point([s])
                self.assertAlmostEqual(0.5 * v * v - math.cos(x), 1.0, delta=1e-12)
            self.assertLess(chart.defect([1.0]), 1e-11)
            self.assertGreater(abs(chart.point([1.0])[0] - math.pi), 0.3)

    def test_flow_on_the_chart_is_linear(self) -> None:
        """Moving the state and moving the coordinates commute."""

        def field(x):
            return _lorenz(0.0, x)

        root = math.sqrt(72.0)
        flow = TaylorFlow(_lorenz, 3)
        for point, stable, start, time in (
            ((0.0, 0.0, 0.0), True, (0.6, 0.5), 0.1),
            ((root, root, 27.0), False, (0.5, 0.3), 0.5),
        ):
            chart = parameterize_manifold(field, point, stable=stable, order=18)
            self.assertEqual(len(chart.dynamics), 2)
            moved = flow.integrate(chart.point(start), time).final
            other = chart.point(chart.coordinates(start, time))
            for a, b in zip(moved, other, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-11)
            self.assertEqual(len(chart.boundary(12)), 12)

    def test_resonance_is_refused(self) -> None:
        """``2 * 1 = 2`` leaves the square of the first coordinate undetermined."""
        with self.assertRaises(ContinuationError):
            parameterize_manifold(
                lambda x: (x[0], 2 * x[1] + x[0] ** 2), [0.0, 0.0], stable=False
            )
        with self.assertRaises(ContinuationError):
            parameterize_manifold(
                lambda x: (x[1], -x[0], x[2]), [0.0, 0.0, 0.0], stable=True
            )

    def test_tube_of_an_orbit(self) -> None:
        """The offsets are carried into each other and contract as they should."""
        flow = TaylorFlow(_lorenz, 3)
        orbit = find_periodic_orbit(flow, [-13.7, -19.5, 27.1], 1.55)
        away, count = 1e-6, 5
        ring = flow.integrate(orbit.state, orbit.period)
        for stable, sign in ((False, 1.0), (True, -1.0)):
            seeds = orbit_manifold_seeds(
                flow, orbit, stable=stable, count=count, distance=away
            )
            span = sign * orbit.period / count
            for k in range(count - 1):
                point, after = (
                    ring((sign * orbit.period * m / count) % orbit.period)
                    for m in (k, k + 1)
                )
                self.assertAlmostEqual(math.dist(seeds[k], point), away, delta=1e-12)
                moved = flow.integrate(seeds[k], span).final
                offset = [a - b for a, b in zip(moved, after, strict=True)]
                other = [a - b for a, b in zip(seeds[k + 1], after, strict=True)]
                along = sum(a * b for a, b in zip(offset, other, strict=True))
                self.assertAlmostEqual(
                    along / math.hypot(*offset) / away, 1.0, delta=1e-5
                )
        # The stable multiplier is 1.2e-10: the orbit is reached in one period.
        end = flow.integrate(seeds[0], orbit.period).final
        self.assertLess(math.dist(end, orbit.state), 0.01 * away)
        with self.assertRaises(ValueError):
            orbit_manifold_seeds(flow, orbit, stable=True, side=0)


def _gap(run, period: float, state) -> float:
    """Return the distance of a state from a periodic orbit."""
    best = min(range(500), key=lambda k: math.dist(state, run(period * k / 500)))
    low, high = period * (best - 1) / 500, period * (best + 1) / 500
    for _ in range(60):
        a, b = low + (high - low) / 3, high - (high - low) / 3
        if math.dist(state, run(a % period)) < math.dist(state, run(b % period)):
            high = b
        else:
            low = a
    return math.dist(state, run(0.5 * (low + high) % period))


class ThreeBody(unittest.TestCase):
    """Orbits of the restricted three-body problem."""

    def test_lagrange_points(self) -> None:
        """The force vanishes; the triangular points are stable for small mu."""
        for mu in (EARTH_MOON, 3.0542e-6, 0.3, 0.5):
            problem = ThreeBodyProblem(mu)
            points = problem.lagrange_points()
            self.assertEqual([p.name for p in points], ["L1", "L2", "L3", "L4", "L5"])
            for point in points:
                force = problem.motion((*point.position, 0.0, 0.0, 0.0))
                self.assertLess(max(map(abs, force)), 2e-13)
            critical = 0.5 * (1 - math.sqrt(23 / 27))
            self.assertEqual(points[3].linearly_stable, mu < critical)
            self.assertFalse(points[0].linearly_stable)
        with self.assertRaises(ValueError):
            ThreeBodyProblem(0.6)

    def test_halo_orbit_closes_in_an_independent_integration(self) -> None:
        """Branch point, symmetry and closure of a halo orbit about L2."""
        problem = ThreeBodyProblem(EARTH_MOON)
        family = problem.halo_family(2, max_points=5)
        first = family.orbits[0]
        self.assertGreater(first.state[2], 0.0)
        # Beside the branch point the index out of the plane is one.
        self.assertAlmostEqual(first.stability_indices[1], 1.0, delta=1e-3)
        orbit = family.orbits[-1]
        self.assertGreater(orbit.state[2], 0.02)
        end = solution(three_body_space, orbit.state, orbit.period, 20)
        for a, b in zip(end, orbit.state, strict=True):
            self.assertLess(abs(a - b), 1e-10)

    def test_planar_family(self) -> None:
        """The family starts at the linear frequency and keeps the integral."""
        problem = ThreeBodyProblem(EARTH_MOON)
        orbit = problem.lyapunov_orbit(1, 1e-4)
        self.assertAlmostEqual(orbit.period, math.tau / 2.334385885, delta=1e-5)
        run = problem.flow.integrate(orbit.state, orbit.period)
        for k in range(7):
            state = run(orbit.period * k / 6)
            self.assertAlmostEqual(
                problem.jacobi_constant(state),
                problem.jacobi_constant(orbit.state),
                delta=1e-14,
            )
        values = sorted(abs(v) for v in orbit.multipliers)
        self.assertAlmostEqual(values[0] * values[-1], 1.0, delta=1e-6)
        with self.assertRaises(ValueError):
            problem.lyapunov_orbit(4, 0.01)

    def test_tubes(self) -> None:
        """Seeds of the stable manifold wind onto the orbit forward in time."""
        problem = ThreeBodyProblem(EARTH_MOON)
        orbit = problem.lyapunov_orbit(1, 5e-3)
        for stable in (True, False):
            seeds = problem.manifold_seeds(orbit, stable=stable, count=3, distance=1e-5)
            for seed in seeds:
                span = 1.0 if stable else -1.0
                moved = problem.flow.integrate(seed, span).final
                near = problem.flow.integrate(orbit.state, orbit.period)
                # The rate of the linear motion at L1 is 2.93.
                self.assertLess(_gap(near, orbit.period, moved), 1e-6)


if __name__ == "__main__":
    unittest.main()
