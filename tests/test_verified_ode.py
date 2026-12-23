"""Tests of validated integration and of existence proofs (ADR-0619).

The enclosures are compared with closed forms and with ``mpmath.odefun`` at 25 to
35 digits (``dynamics_oracles``). The proofs are compared with published or
separately computed orbits; problems without the property have to fail.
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
    VAN_DER_POL_AMPLITUDE,
    VAN_DER_POL_PERIOD,
    lorenz,
    solution,
    three_body,
)

from uncertis.numerics import admath
from uncertis.numerics.ode.taylor_series import TaylorFlow
from uncertis.numerics.verified import (
    FlowSet,
    Interval,
    VerificationError,
    verified_crossing,
    verified_eigenpair,
    verified_flow,
    verified_flow_map,
    verify_periodic_orbit,
    verify_shooting,
)


def _oscillator(t, x):
    return (x[1], -x[0])


def _van_der_pol(t, x):
    return (x[1], (1 - x[0] * x[0]) * x[1] - x[0])


def _lorenz(t, x):
    return (
        10 * (x[1] - x[0]),
        x[0] * (28 - x[2]) - x[1],
        x[0] * x[1] - 8 * x[2] / 3,
    )


def _three_body(t, x):
    a, b, u, v = x
    mu = EARTH_MOON
    r1, r2 = (a + mu) ** 2 + b * b, (a - 1 + mu) ** 2 + b * b
    k1, k2 = (1 - mu) / (r1 * admath.sqrt(r1)), mu / (r2 * admath.sqrt(r2))
    return (
        u,
        v,
        2 * v + a - k1 * (a + mu) - k2 * (a - 1 + mu),
        -2 * u + b - (k1 + k2) * b,
    )


def _contains(box, point) -> bool:
    return all(b.lo <= p <= b.hi for b, p in zip(box, point, strict=True))


class ValidatedFlow(unittest.TestCase):
    """Enclosures of solutions and of their derivatives."""

    def test_against_high_precision(self) -> None:
        """The box contains the solution with 25 digits and is narrow."""
        for field, oracle, start, time in (
            (_lorenz, lorenz, (1.0, 1.0, 1.0), 2.0),
            (_three_body, three_body, (0.82, 0.0, 0.0, 0.15), 1.5),
        ):
            flow = verified_flow(field, start, time)
            self.assertTrue(_contains(flow.state, solution(oracle, start, time, 25)))
            self.assertLess(max(v.width for v in flow.state), 1e-11)

    def test_rotation_has_no_wrapping(self) -> None:
        """A box that turns ten times keeps its size."""
        start = [(0.9, 1.1), (-0.1, 0.1)]
        flow = verified_flow(_oscillator, start, 20 * math.pi)
        for box, side in zip(flow.state, start, strict=True):
            self.assertAlmostEqual(box.lo, side[0], delta=1e-12)
            self.assertAlmostEqual(box.hi, side[1], delta=1e-12)

    def test_sets_contain_every_solution(self) -> None:
        """Solutions from random points of the set stay in the boxes."""
        rng = random.Random(41)
        start = [(1.94, 1.96), (-0.01, 0.01)]
        flow = verified_flow(_van_der_pol, start, 2.5)
        plain = TaylorFlow(_van_der_pol, 2)
        points = []
        for _ in range(200):
            x = [rng.choice((*side, rng.uniform(*side))) for side in start]
            run = plain.integrate(x, 2.5)
            points.append(run.final)
            self.assertTrue(_contains(flow.state, run.final))
            for segment in flow.segments[::3]:
                middle = 0.5 * (segment.start + segment.end)
                self.assertTrue(_contains(segment.enclosure, run(middle)))
        spread = max(p[0] for p in points) - min(p[0] for p in points)
        self.assertLess(flow.state[0].width, 2.0 * spread)
        for whole, last in zip(flow.range, flow.state, strict=True):
            self.assertGreater(whole.width, last.width)

    def test_derivatives(self) -> None:
        """The derivative of the flow of a rotation is a rotation."""
        flow = verified_flow(_oscillator, [1.0, 0.5], 2.0, derivative=True)
        with mpmath.workdps(30):
            c, s = mpmath.cos(2), mpmath.sin(2)
            for row, want in zip(flow.derivative, ((c, s), (-s, c)), strict=True):
                self.assertTrue(_contains(row, want))
        plain = TaylorFlow(_lorenz, 3).integrate([1.0, 2.0, 20.0], 1.0, derivative=True)
        flow = verified_flow(_lorenz, [1.0, 2.0, 20.0], 1.0, derivative=True)
        for row, want in zip(flow.derivative, plain.derivative, strict=True):
            for box, value in zip(row, want, strict=True):
                self.assertLess(abs(box.midpoint - value), 1e-10)
                self.assertLess(box.width, 1e-9)

    def test_time_dependence_and_direction(self) -> None:
        """Forward and backward runs of ``y' = -2 t y``."""

        def field(t, y):
            return (-2 * t * y[0],)

        for start, span in ((-1.0, 2.5), (1.0, -2.5), (0.0, 1.0)):
            flow = verified_flow(field, [1.0], span, start=start)
            with mpmath.workdps(30):
                first, last = mpmath.mpf(start), mpmath.mpf(span + start)
                exact = mpmath.exp(first**2 - last**2)
                self.assertTrue(_contains(flow.state, [exact]))
            self.assertTrue(flow.time.contains(start + span))
            self.assertLess(flow.state[0].width, 1e-13 * float(exact))

    def test_interval_duration_and_parameters(self) -> None:
        """All final times and all parameters are covered."""
        rate, span = Interval(0.9, 1.1), Interval(0.95, 1.0)
        flow = verified_flow(lambda t, y: (-rate * y[0],), [1.0], span)
        self.assertLessEqual(flow.state[0].lo, math.exp(-1.1))
        self.assertGreaterEqual(flow.state[0].hi, math.exp(-0.9 * 0.95))
        # The parameter as a state of its own keeps its dependence.
        kept = verified_flow(lambda t, y: (-y[1] * y[0], 0 * y[0]), [1.0, rate], span)
        self.assertLessEqual(kept.state[0].lo, math.exp(-1.1))
        self.assertGreaterEqual(kept.state[0].hi, math.exp(-0.9 * 0.95))
        self.assertLess(kept.state[0].width, 0.7 * flow.state[0].width)

    def test_interval_duration_longer_than_a_step(self) -> None:
        """A step inside the wanted durations does not lose the earlier ones."""

        def field(t, x):
            return (x[1], admath.sin(t) - x[0] * x[0] * x[0])

        plain = TaylorFlow(field, 2)
        box = [(0.3, 0.301), (-0.2, -0.199)]
        for low, high in ((0.05, 0.3), (0.0, 0.4), (2.0, 3.5), (-1.5, -0.2)):
            span = Interval(low, high)
            flow = verified_flow(field, box, span, start=0.5, derivative=True)
            curved = verified_flow_map(field, box, span, start=0.5, degree=2)
            seen = []
            for k in range(26):
                time = low + (high - low) * k / 25
                run = plain.integrate([0.3, -0.199], time, start=0.5, derivative=True)
                seen.append(run.final)
                self.assertTrue(_contains(flow.state, run.final), (low, high, time))
                self.assertTrue(_contains(curved.state, run.final), (low, high, time))
                for box_row, row in zip(flow.derivative, run.derivative, strict=True):
                    self.assertTrue(_contains(box_row, row), (low, high, time))
                value = [m.evaluate([-1.0, 1.0]) for m in curved.models]
                self.assertTrue(_contains(value, run.final), (low, high, time))
            for side, values in zip(flow.state, zip(*seen, strict=True), strict=True):
                self.assertLess(side.width, 1.1 * (max(values) - min(values)) + 0.1)

    def test_correlated_initial_states(self) -> None:
        """The image of a skew set is smaller than that of its box."""
        z = [(-1.0, 1.0), (-1.0, 1.0)]
        skew = FlowSet.from_map([1.0, 0.0], [[0.1, 0.0], [0.099, 0.005]], z)
        flow = verified_flow(_oscillator, skew, math.pi / 4)
        boxed = verified_flow(_oscillator, skew.hull(), math.pi / 4)
        self.assertLess(flow.state[1].width, 0.2 * boxed.state[1].width)
        quarter = verified_flow(_oscillator, skew, math.pi / 2)
        sums = quarter.final.image(lambda x: x[0] + x[1])
        hull = quarter.state[0] + quarter.state[1]
        self.assertLess(sums.width, 0.1 * hull.width)

    def test_blow_up_is_refused(self) -> None:
        """No enclosure is returned beyond the end of a solution."""
        with self.assertRaises(VerificationError):
            verified_flow(lambda t, x: (x[0] ** 2,), [1.0], 1.5)
        flow = verified_flow(lambda t, x: (x[0] ** 2,), [1.0], 0.9)
        self.assertTrue(flow.state[0].contains(10.0))

    def test_bad_arguments(self) -> None:
        """A span with both signs and an unbounded set are refused."""
        with self.assertRaises(ValueError):
            verified_flow(_oscillator, [1.0, 0.0], Interval(-1, 1))
        with self.assertRaises(ValueError):
            verified_flow(_oscillator, [(0.0, math.inf), 0.0], 1.0)
        with self.assertRaises(ValueError):
            verified_flow(lambda t, x: (x[0],), [1.0, 0.0], 1.0)
        with self.assertRaises(VerificationError):
            verified_flow(_oscillator, [1.0, 0.0], 100.0, max_steps=3)


class FlowMaps(unittest.TestCase):
    """The flow as polynomials in the initial state with a proved error."""

    def test_wide_set(self) -> None:
        """Every solution lies in the evaluated models; the errors are small.

        For the same set :func:`verified_flow` has to give up.
        """
        start = [(1.9, 2.0), (-0.05, 0.05)]
        with self.assertRaises(VerificationError):
            verified_flow(_van_der_pol, start, 2.5)
        flow = verified_flow_map(_van_der_pol, start, 2.5, degree=6)
        self.assertEqual(flow.variables, (0, 1))
        self.assertLess(max(m.remainder.width for m in flow.models), 5e-5)
        plain = TaylorFlow(_van_der_pol, 2)
        rng = random.Random(43)
        for _ in range(200):
            s = [rng.choice((-1.0, 1.0, rng.uniform(-1, 1))) for _ in range(2)]
            x = [
                0.5 * (low + high) + 0.5 * (high - low) * t
                for (low, high), t in zip(start, s, strict=True)
            ]
            final = plain.integrate(x, 2.5, dense=False).final
            for model, value in zip(flow.models, final, strict=True):
                self.assertTrue(model.evaluate(s).contains(value))
            self.assertTrue(_contains(flow.state, final))

    def test_error_falls_with_the_degree(self) -> None:
        """Two more degrees divide the remainder by more than ten."""
        start = [(1.9, 2.0), (-0.05, 0.05)]
        widths = []
        for degree in (2, 4, 6):
            flow = verified_flow_map(_van_der_pol, start, 2.0, degree=degree)
            widths.append(flow.models[0].remainder.width)
        self.assertGreater(widths[0], 10 * widths[1])
        self.assertGreater(widths[1], 10 * widths[2])

    def test_parameter_and_backward_time(self) -> None:
        """The model of ``exp(-p t)`` in the parameter, and the way back."""
        flow = verified_flow_map(
            lambda t, y: (-y[1] * y[0], 0 * y[0]), [1.0, (0.9, 1.1)], 1.0, degree=5
        )
        self.assertEqual(flow.variables, (1,))
        for s in (-1.0, -0.3, 0.0, 1.0):
            exact = math.exp(-(1.0 + 0.1 * s))
            value = flow.models[0].evaluate([s])
            self.assertLess(abs(value.midpoint - exact), 1e-9)
            self.assertTrue(value.inflate(0.0, 1e-15).contains(exact))
        back = verified_flow_map(_oscillator, [(0.9, 1.1), 0.0], -math.pi / 2)
        value = back.models[1].evaluate([1.0]).inflate(0.0, 1e-15)
        self.assertTrue(value.contains(1.1))

    def test_correlated_set(self) -> None:
        """The variables are the parameters of the set."""
        skew = FlowSet.from_map([1.0, 0.0], [[0.1, 0.0], [0.09, 0.01]], [(-2, 2)] * 2)
        flow = verified_flow_map(_oscillator, skew, 1.0, degree=2)
        c, s = math.cos(1.0), math.sin(1.0)
        for z in ((-2.0, 2.0), (1.0, 0.5)):
            x, v = 1.0 + 0.1 * z[0], 0.09 * z[0] + 0.01 * z[1]
            value = flow.models[0].evaluate([z[0] / 2, z[1] / 2])
            self.assertLess(abs(value.midpoint - (c * x + s * v)), 1e-9)

    def test_point_is_refused(self) -> None:
        """A point has no variables."""
        with self.assertRaises(ValueError):
            verified_flow_map(_oscillator, [1.0, 0.0], 1.0)


class ValidatedCrossing(unittest.TestCase):
    """Enclosures of Poincare maps."""

    def test_point(self) -> None:
        """Time, state and derivative of a crossing of the oscillator."""
        hit = verified_crossing(
            _oscillator, [0.6, 0.8], lambda x: x[0], horizon=9.0, derivative=True
        )
        with mpmath.workdps(30):
            x, v = mpmath.mpf(0.6), mpmath.mpf(0.8)
            size = mpmath.sqrt(x**2 + v**2)
            time = mpmath.pi / 2 + mpmath.atan2(v, x)
            self.assertTrue(hit.time.lo <= time <= hit.time.hi)
            self.assertTrue(_contains(hit.state, [0, -size]))
            self.assertTrue(_contains(hit.derivative[1], [-x / size, -v / size]))
            self.assertTrue(_contains(hit.derivative[0], [0, 0]))
        self.assertLess(hit.time.width, 1e-13)

    def test_sets_directions_and_counts(self) -> None:
        """Every solution of a set crosses inside the enclosure."""
        start = [(0.9, 1.1), (-0.05, 0.05)]
        hit = verified_crossing(
            _oscillator, start, lambda x: x[0], horizon=20.0, direction=1, crossings=2
        )
        rng = random.Random(42)
        for _ in range(200):
            x, v = (rng.choice((*side, rng.uniform(*side))) for side in start)
            time = 3.5 * math.pi + math.atan2(v, x)
            self.assertTrue(hit.time.contains(time))
            self.assertTrue(hit.state[1].contains(math.hypot(x, v)))
        self.assertLess(hit.state[1].width, 0.26)

    def test_tangency_and_absence(self) -> None:
        """A touching solution is not certified, nor is a missing crossing."""
        for level in (1.0, 1.0000001):
            with self.assertRaises(VerificationError):
                verified_crossing(
                    _oscillator, [1.0, 0.0], lambda x, c=level: x[0] + c, horizon=5.0
                )
        with self.assertRaises(ValueError):
            verified_crossing(_oscillator, [1.0, 0.0], lambda x: x[0], horizon=0.0)

    def test_search_ends_where_the_solutions_end(self) -> None:
        """Steps shrink towards the end of a solution, near the time 2.37.

        Without a smallest step the length reached zero here, and the search for a
        crossing divided it for ever.
        """

        def slopes(t, x):
            x = x[0]
            return (0.471 * admath.exp(-x * x) + 1.458 * x + 0.137 * x**2,)

        with self.assertRaisesRegex(VerificationError, "at time 2.37"):
            verified_crossing(
                slopes,
                [Interval(0.18039628702532592, 0.18039700095982997)],
                lambda x: 0.0436495525634677 * x[0] - 0.3239738667408954,
                horizon=4.5,
                crossings=2,
                max_steps=150,
            )

    def test_start_on_the_section_and_backward(self) -> None:
        """The start does not count; backward time gives negative times."""
        hit = verified_crossing(_oscillator, [0.0, 1.0], lambda x: x[0], horizon=9.0)
        self.assertTrue(hit.time.contains(math.pi))
        hit = verified_crossing(_oscillator, [1.0, 0.0], lambda x: x[0], horizon=-9.0)
        self.assertTrue(hit.time.contains(-math.pi / 2))


class ExistenceProofs(unittest.TestCase):
    """Computer-assisted proofs of orbits."""

    def test_van_der_pol_limit_cycle(self) -> None:
        """Existence, period to twelve digits and stability."""
        proof = verify_periodic_orbit(_van_der_pol, [2.0086, 0.0], 6.6633)
        with mpmath.workdps(40):
            period = mpmath.mpf(VAN_DER_POL_PERIOD)
            self.assertTrue(proof.period.lo < period < proof.period.hi)
            # The section through the guess is the axis v = 0.
            self.assertTrue(
                _contains(proof.state, [mpmath.mpf(VAN_DER_POL_AMPLITUDE), 0])
            )
        self.assertLess(proof.period.width, 1e-11)
        trivial, stable = proof.multipliers
        self.assertTrue(trivial.real.contains(1.0))
        self.assertLess(stable.modulus.hi, 1e-3)

    def test_lorenz_orbit(self) -> None:
        """The published orbit AB exists and is unstable."""
        proof = verify_periodic_orbit(_lorenz, LORENZ_AB_STATE, float(LORENZ_AB_PERIOD))
        self.assertTrue(proof.period.contains(float(LORENZ_AB_PERIOD)))
        self.assertLess(proof.period.width, 1e-11)
        self.assertGreater(proof.multipliers[0].modulus.lo, 4.7)
        self.assertLess(proof.multipliers[0].modulus.hi, 4.72)

    def test_lyapunov_orbit_of_the_three_body_problem(self) -> None:
        """A planar orbit about L1 exists and is unstable.

        The orbits form a family, so the abscissa is fixed and the half-period
        condition of the symmetric orbit is solved.
        """
        x0 = 0.8289151257723574
        proof = verify_shooting(
            _three_body,
            [0.0713, 1.3536],
            initial=lambda p: (x0, 0.0, 0.0, p[0]),
            duration=lambda p: p[1],
            residual=lambda a, b, p: (b[1], b[2]),
        )
        self.assertLess(proof.unknowns.width, 1e-10)
        self.assertTrue(proof.duration.contains(1.353603143619347))
        flow = verified_flow(
            _three_body, proof.initial, 2 * proof.duration, derivative=True
        )
        # A full period closes the orbit.
        for end, begin in zip(flow.state, proof.initial, strict=True):
            self.assertTrue((end - begin).contains(0.0))
        direction = [1.0, -0.4, 2.0, -1.5]
        matrix = [[v.midpoint for v in row] for row in flow.derivative]
        for _ in range(30):
            image = [
                sum(a * b for a, b in zip(row, direction, strict=True))
                for row in matrix
            ]
            size = max(image, key=abs)
            direction = [v / size for v in image]
        pair = verified_eigenpair(flow.derivative, size, direction)
        self.assertGreater(pair.modulus.lo, 1000.0)

    def test_family_without_a_condition_is_refused(self) -> None:
        """A periodic orbit of a conservative system is not isolated."""
        with self.assertRaises(VerificationError):
            verify_periodic_orbit(_oscillator, [1.0, 0.0], 2 * math.pi)
        with self.assertRaises(ValueError):
            verify_periodic_orbit(
                lambda t, x: (x[1], -x[0] + admath.cos(t)), [1.0, 0.0], 6.28
            )
        with self.assertRaises(ValueError):
            verify_periodic_orbit(_oscillator, [0.0, 0.0], 6.28)

    def test_boundary_value_problem(self) -> None:
        """The pendulum of a given half period has the known amplitude."""
        # x(0) = a, x'(0) = 0 and x = 0 after a quarter of the period 4 K(k).
        amplitude = 1.0
        with mpmath.workdps(30):
            quarter = mpmath.ellipk(mpmath.sin(mpmath.mpf(amplitude) / 2) ** 2)
        time = Interval(float(quarter)).inflate(0.0, 1e-15)
        proof = verify_shooting(
            lambda t, x: (x[1], -admath.sin(x[0])),
            [0.9],
            initial=lambda p: (p[0], 0.0),
            duration=lambda p: time,
            residual=lambda a, b, p: (b[0],),
        )
        self.assertTrue(proof.initial[0].contains(amplitude))
        self.assertLess(proof.initial[0].width, 1e-12)


if __name__ == "__main__":
    unittest.main()
