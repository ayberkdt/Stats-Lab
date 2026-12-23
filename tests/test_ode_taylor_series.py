"""Tests of the Taylor series integrator and its section crossings (ADR-0619).

References: closed forms, ``mpmath.odefun`` with 25 digits
(``dynamics_oracles``), conserved quantities and central differences.
"""

from __future__ import annotations

import math
import random
import unittest

import mpmath
from dynamics_oracles import (
    EARTH_MOON,
    LORENZ_AB_PERIOD,
    LORENZ_AB_STATE,
    lorenz,
    solution,
    three_body,
)

from uncertis.numerics import admath
from uncertis.numerics.ode.taylor_series import (
    TaylorFlow,
    polynomial_roots_on_unit,
)


def _oscillator(t, x):
    return (x[1], -x[0])


def _lorenz(t, x):
    return (
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / 3,
    )


def _three_body(t, x):
    a, b, u, v = x
    mu = EARTH_MOON
    r1 = admath.hypot(a + mu, b) ** 3
    r2 = admath.hypot(a - 1 + mu, b) ** 3
    return (
        u,
        v,
        2 * v + a - (1 - mu) * (a + mu) / r1 - mu * (a - 1 + mu) / r2,
        -2 * u + b - (1 - mu) * b / r1 - mu * b / r2,
    )


def _jacobi_constant(x) -> float:
    a, b, u, v = x
    mu = EARTH_MOON
    return (
        a * a
        + b * b
        + 2 * (1 - mu) / math.hypot(a + mu, b)
        + 2 * mu / math.hypot(a - 1 + mu, b)
        - u * u
        - v * v
    )


class Integration(unittest.TestCase):
    """Values, dense output and derivatives."""

    def test_closed_form(self) -> None:
        """After a thousand periods the error is at the rounding level."""
        flow = TaylorFlow(_oscillator, 2)
        time = 2000 * math.pi
        final = flow.integrate([1.0, 0.0], time, dense=False).final
        self.assertAlmostEqual(final[0], math.cos(time), delta=1e-13)
        self.assertAlmostEqual(final[1], -math.sin(time), delta=1e-13)

    def test_against_high_precision(self) -> None:
        """Lorenz system and three-body problem agree with 25 digits."""
        for field, oracle, start, time, delta in (
            (_lorenz, lorenz, (1.0, 1.0, 1.0), 2.0, 1e-13),
            (_three_body, three_body, (0.82, 0.0, 0.0, 0.15), 1.5, 1e-14),
        ):
            got = TaylorFlow(field, len(start)).integrate(start, time).final
            for g, w in zip(got, solution(oracle, start, time, 25), strict=True):
                self.assertAlmostEqual(g, float(w), delta=delta)

    def test_conserved_quantity(self) -> None:
        """The Jacobi constant keeps fourteen digits over a long arc."""
        flow = TaylorFlow(_three_body, 4)
        start = (0.5, 0.0, 0.0, 1.2)
        final = flow.integrate(start, 100.0, dense=False).final
        self.assertAlmostEqual(
            _jacobi_constant(final), _jacobi_constant(start), delta=5e-14
        )

    def test_published_periodic_orbit(self) -> None:
        """Orbit AB of the Lorenz system closes after its published period."""
        flow = TaylorFlow(_lorenz, 3)
        final = flow.integrate(LORENZ_AB_STATE, float(LORENZ_AB_PERIOD)).final
        for a, b in zip(final, LORENZ_AB_STATE, strict=True):
            self.assertAlmostEqual(a, b, delta=2e-10)

    def test_dense_output(self) -> None:
        """The polynomials of the steps give every time, also backward."""
        flow = TaylorFlow(_oscillator, 2)
        for span in (7.3, -7.3):
            run = flow.integrate([1.0, 0.0], span, start=2.0)
            self.assertEqual(len(run.coefficients), run.step_count)
            for k in range(101):
                s = span * k / 100
                state = run(2.0 + s)
                self.assertAlmostEqual(state[0], math.cos(s), delta=1e-14)
                self.assertAlmostEqual(state[1], -math.sin(s), delta=1e-14)
            with self.assertRaises(ValueError):
                run(2.0 + 1.1 * span)
        with self.assertRaises(ValueError):
            flow.integrate([1.0, 0.0], 1.0, dense=False)(0.5)

    def test_time_dependent_system(self) -> None:
        """``y' = -2 t y`` has the solution of Gauss."""
        flow = TaylorFlow(lambda t, y: (-2 * t * y[0],), 1)
        self.assertAlmostEqual(
            flow.integrate([math.exp(-1.0)], 2.0, start=-1.0).final[0],
            math.exp(-1.0),
            delta=1e-15,
        )

    def test_derivatives_against_central_differences(self) -> None:
        """Derivatives in the initial state and the parameters."""
        def field(t, y, p):
            return (y[1], -p[0] * admath.sin(y[0]) - p[1] * y[1] + admath.cos(t))

        flow = TaylorFlow(field, 2, parameters=2)
        y0, p0 = [0.4, -0.3], [1.3, 0.2]
        run = flow.integrate(y0, 3.0, parameters=p0, derivative=True)
        h = 1e-5
        for j in range(2):
            for which, table in (
                ("y", run.derivative),
                ("p", run.parameter_derivative),
            ):
                ends = []
                for sign in (1, -1):
                    y, p = list(y0), list(p0)
                    (y if which == "y" else p)[j] += sign * h
                    ends.append(flow.integrate(y, 3.0, parameters=p).final)
                for i in range(2):
                    slope = (ends[0][i] - ends[1][i]) / (2 * h)
                    self.assertAlmostEqual(table[i][j], slope, delta=2e-9)

    def test_tangents_are_products_with_the_derivative(self) -> None:
        """Integrating ``V`` gives ``M V``."""
        flow = TaylorFlow(_lorenz, 3)
        v = [[1.0, 0.5], [0.0, -2.0], [3.0, 0.25]]
        whole = flow.integrate([1.0, 2.0, 20.0], 0.8, derivative=True).derivative
        part = flow.integrate([1.0, 2.0, 20.0], 0.8, tangents=v).derivative
        for i in range(3):
            for j in range(2):
                want = sum(whole[i][k] * v[k][j] for k in range(3))
                delta = 1e-12 * abs(want) + 1e-13
                self.assertAlmostEqual(part[i][j], want, delta=delta)

    def test_liouville_formula(self) -> None:
        """The determinant of the derivative is ``exp(trace * time)``."""
        flow = TaylorFlow(_lorenz, 3)
        a, b, c = flow.integrate([1.0, 2.0, 20.0], 0.5, derivative=True).derivative
        determinant = (
            a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
        )
        exact = math.exp(-0.5 * (10 + 1 + 8 / 3))
        self.assertAlmostEqual(determinant, exact, delta=1e-13)

    def test_singularity(self) -> None:
        """A solution that ends in finite time raises an error."""
        flow = TaylorFlow(lambda t, x: (x[0] ** 2,), 1)
        self.assertAlmostEqual(flow.integrate([1.0], 0.99).final[0], 100.0, delta=1e-10)
        with self.assertRaises(ArithmeticError):
            flow.integrate([1.0], 1.5)

    def test_zero_span_and_bad_input(self) -> None:
        """An empty span returns the initial state; wrong shapes are refused."""
        flow = TaylorFlow(_oscillator, 2)
        run = flow.integrate([1.0, 2.0], 0.0, derivative=True)
        self.assertEqual(run.final, (1.0, 2.0))
        self.assertEqual(run.derivative, ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            flow.integrate([1.0], 1.0)
        with self.assertRaises(ValueError):
            flow.integrate([math.nan, 0.0], 1.0)
        with self.assertRaises(ValueError):
            TaylorFlow(lambda t, x: (x[0],), 2)


class Crossings(unittest.TestCase):
    """Zeros of a section function along the solution."""

    def test_times_and_derivatives(self) -> None:
        """Crossings of the axis happen at known times."""
        flow = TaylorFlow(_oscillator, 2)

        def section(x):
            return x[0]

        for count in (1, 2, 5):
            hit = flow.crossing([1.0, 0.0], section, horizon=30.0, crossings=count)
            self.assertAlmostEqual(hit.time, (count - 0.5) * math.pi, delta=1e-14)
        up = flow.crossing([1.0, 0.0], section, horizon=30.0, direction=1)
        self.assertAlmostEqual(up.time, 1.5 * math.pi, delta=1e-14)
        back = flow.crossing([1.0, 0.0], section, horizon=-30.0)
        self.assertAlmostEqual(back.time, -0.5 * math.pi, delta=1e-14)
        # The map (x, v) -> v at the first zero of x is -|(x, v)|.
        hit = flow.crossing([0.6, 0.8], section, horizon=9.0, derivative=True)
        self.assertAlmostEqual(hit.state[1], -1.0, delta=1e-14)
        self.assertAlmostEqual(hit.derivative[1][0], -0.6, delta=1e-14)
        self.assertAlmostEqual(hit.derivative[1][1], -0.8, delta=1e-14)
        self.assertAlmostEqual(hit.derivative[0][0], 0.0, delta=1e-14)

    def test_derivative_of_the_crossing_time(self) -> None:
        """The derivative agrees with a central difference."""
        flow = TaylorFlow(_three_body, 4)
        start = [0.82, 0.01, 0.0, 0.16]

        def section(x):
            return x[1]

        hit = flow.crossing(start, section, horizon=5.0, derivative=True)
        h = 1e-6
        for j in range(4):
            ends = []
            for sign in (1, -1):
                moved = list(start)
                moved[j] += sign * h
                ends.append(flow.crossing(moved, section, horizon=5.0))
            slope = (ends[0].time - ends[1].time) / (2 * h)
            self.assertAlmostEqual(
                hit.time_derivative[j], slope, delta=1e-6 * max(1, abs(slope))
            )
            slope = (ends[0].state[2] - ends[1].state[2]) / (2 * h)
            self.assertAlmostEqual(
                hit.derivative[2][j], slope, delta=1e-6 * max(1, abs(slope))
            )

    def test_two_crossings_within_one_step(self) -> None:
        """A dip below the level between two steps is found."""
        flow = TaylorFlow(_oscillator, 2)
        depth = 1e-9

        def section(x):
            return x[1] + 1 - depth

        half = math.acos(1 - depth)
        for count, time in ((1, math.pi / 2 - half), (2, math.pi / 2 + half)):
            hit = flow.crossing([1.0, 0.0], section, horizon=4.0, crossings=count)
            self.assertAlmostEqual(hit.time, time, delta=1e-11)
        with self.assertRaises(ArithmeticError):
            flow.crossing([1.0, 0.0], lambda x: x[1] + 1 + depth, horizon=4.0)

    def test_start_on_the_section(self) -> None:
        """The zero at the initial time is not a crossing."""
        flow = TaylorFlow(_oscillator, 2)
        hit = flow.crossing([0.0, 1.0], lambda x: x[0], horizon=9.0)
        self.assertAlmostEqual(hit.time, math.pi, delta=1e-14)

    def test_bad_direction(self) -> None:
        """Only three directions exist."""
        flow = TaylorFlow(_oscillator, 2)
        with self.assertRaises(ValueError):
            flow.crossing([1.0, 0.0], lambda x: x[0], horizon=1.0, direction=2)


class PolynomialRoots(unittest.TestCase):
    """Isolation of the zeros of a polynomial in ``(0, 1]``."""

    def test_products_of_linear_factors(self) -> None:
        """Random simple zeros are all found."""
        rng = random.Random(31)
        for _ in range(200):
            inside = sorted(rng.uniform(0.02, 0.98) for _ in range(rng.randint(0, 5)))
            gaps = [b - a for a, b in zip(inside, inside[1:], strict=False)]
            if gaps and min(gaps) < 0.02:
                continue
            outside = [rng.choice((-1, 1)) * rng.uniform(1.1, 3) for _ in range(3)]
            coefficients = [1.0]
            for root in inside + outside:
                shifted = [0.0, *coefficients]
                coefficients = [
                    a - root * b
                    for a, b in zip(shifted, [*coefficients, 0.0], strict=True)
                ]
            found = polynomial_roots_on_unit(coefficients)
            self.assertEqual(len(found), len(inside))
            for a, b in zip(found, inside, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)

    def test_dyadic_zeros_and_the_right_end(self) -> None:
        """Zeros at the points of division and at one are found once."""
        # (s - 1/4)(s - 1/2)(s - 3/4)
        found = polynomial_roots_on_unit([-0.09375, 0.6875, -1.5, 1.0])
        self.assertEqual(len(found), 3)
        for a, b in zip(found, (0.25, 0.5, 0.75), strict=True):
            self.assertAlmostEqual(a, b, delta=1e-14)
        self.assertEqual(polynomial_roots_on_unit([-1.0, 0.0, 1.0]), [1.0])
        self.assertEqual(polynomial_roots_on_unit([0.0, 1.0]), [])

    def test_touching_zero_is_not_a_crossing(self) -> None:
        """A double zero has no change of sign."""
        self.assertEqual(polynomial_roots_on_unit([0.09, -0.6, 1.0]), [])
        self.assertEqual(polynomial_roots_on_unit([3.0]), [])

    def test_agreement_with_mpmath(self) -> None:
        """Zeros of random polynomials of degree 12 agree with ``polyroots``."""
        rng = random.Random(32)
        with mpmath.workdps(40):
            for _ in range(30):
                c = [rng.gauss(0, 1) for _ in range(13)]
                roots = mpmath.polyroots(c[::-1], maxsteps=500, extraprec=400)
                want = sorted(
                    float(r.real)
                    for r in roots
                    if abs(mpmath.im(r)) < 1e-25 and 0 < mpmath.re(r) < 1
                )
                got = polynomial_roots_on_unit(c)
                self.assertEqual(len(got), len(want))
                for a, b in zip(got, want, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
