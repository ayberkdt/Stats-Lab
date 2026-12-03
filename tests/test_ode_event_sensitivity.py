"""Tests for the exact discrete sensitivities of fixed-step RK4 and of an event.

Expected values come from routes that do not use the code under test:

- the closed form of the discrete map for ``x' = -theta x``: one RK4 step
  multiplies ``x`` by ``R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24`` with
  ``z = -theta h``, so ``x_N = R^N`` and ``dx_N/dtheta = -h N R^(N-1) R'(z)``,
  evaluated with exact ``fractions.Fraction`` arithmetic;
- the exact flows ``x = exp(-theta t)`` and the harmonic oscillator
  ``x'' = -theta x`` (``x = cos(w t)``, ``w = sqrt(theta)``), with their
  derivatives and event times written out by hand;
- central finite differences of the very same discrete map
  (:func:`probstat.numerics.integrate_fixed_step`), and
- the existing forward-sensitivity routine
  :func:`probstat.inverse.ode_sensitivity`, which integrates the augmented
  system by RK4.

Orders are read from least-squares slopes of log error against log step over
a ladder of steps, never from pinned floating-point values.
"""

from __future__ import annotations

import math
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction

from probstat.inverse import ode_sensitivity
from probstat.numerics import (
    AutodiffUnsupportedError,
    EventSensitivity,
    FixedTimeSensitivity,
    NonTransversalEventError,
    admath,
    integrate_fixed_step,
    integrate_to_event,
    rk4_event_sensitivity,
    rk4_state_sensitivity,
)


def decay_rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return ``-theta x`` (exponential decay, AF-08).

    References:
        [EQ-NUM-ODE-004].

    """
    return [-theta[0] * x[0]]


def oscillator_rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
    """Return ``(v, -theta x)`` (harmonic oscillator).

    References:
        [EQ-NUM-ODE-004].

    """
    return [x[1], -theta[0] * x[0]]


def slope(steps: Sequence[float], errors: Sequence[float]) -> float:
    """Return the least-squares slope of ``log error`` against ``log step``.

    References:
        [EQ-NUM-ODE-004]. No equation is evaluated beyond the fit.

    """
    xs = [math.log(h) for h in steps]
    ys = [math.log(e) for e in errors]
    mean_x = math.fsum(xs) / len(xs)
    mean_y = math.fsum(ys) / len(ys)
    numerator = math.fsum(
        (a - mean_x) * (b - mean_y) for a, b in zip(xs, ys, strict=True)
    )
    return numerator / math.fsum((a - mean_x) ** 2 for a in xs)


def rk4_factor(z: Fraction) -> tuple[Fraction, Fraction]:
    """Return ``R(z)`` and ``R'(z)`` of the RK4 stability polynomial.

    References:
        [EQ-NUM-ODE-004]. The polynomial ``1 + z + z^2/2 + z^3/6 + z^4/24`` of
        one RK4 step for ``x' = lambda x`` is evaluated exactly.

    """
    value = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    derivative = 1 + z + z**2 / 2 + z**3 / 6
    return value, derivative


def discrete_decay(theta: Fraction, h: Fraction, n: int) -> tuple[Fraction, Fraction]:
    """Return ``x_N`` and ``dx_N/dtheta`` of RK4 on ``x' = -theta x``, ``x_0 = 1``.

    References:
        [EQ-NUM-ODE-004]. The closed form of the discrete map is evaluated
        exactly.

    """
    r, dr = rk4_factor(-theta * h)
    return r**n, -h * n * r ** (n - 1) * dr


def sensitivity_of_decay(h: float, steps: int) -> FixedTimeSensitivity:
    """Return the discrete sensitivity of the AF-08 decay problem.

    References:
        [EQ-NUM-ODE-004].

    """
    return rk4_state_sensitivity(decay_rhs, [2.0], [1.0], step=h, steps=steps)


class Af08StateTests(unittest.TestCase):
    """AF-08: ``x' = -theta x``, ``theta = 2``, ``x(1) = exp(-2)``."""

    def test_af_08_discrete_value_and_derivative_are_the_exact_closed_form(
        self,
    ) -> None:
        """State and sensitivity equal the exact discrete closed form (Fraction)."""
        for n in (1, 4, 8):
            h = Fraction(1, n)
            value, derivative = discrete_decay(Fraction(2), h, n)
            result = sensitivity_of_decay(1.0 / n, n)
            self.assertAlmostEqual(
                result.final_state[0] / float(value), 1.0, delta=1e-14
            )
            self.assertAlmostEqual(
                result.final_sensitivity[0][0] / float(derivative), 1.0, delta=1e-13
            )

    def test_af_08_every_grid_point_matches_the_closed_form(self) -> None:
        """The whole grid, not only the end, follows ``R^n`` and its derivative."""
        n = 16
        result = sensitivity_of_decay(1.0 / n, n)
        self.assertEqual(len(result.times), n + 1)
        for index in range(1, n + 1):
            value, derivative = discrete_decay(Fraction(2), Fraction(1, n), index)
            self.assertAlmostEqual(
                result.states[index][0] / float(value), 1.0, delta=1e-14
            )
            self.assertAlmostEqual(
                result.sensitivities[index][0][0] / float(derivative), 1.0, delta=1e-13
            )

    def test_af_08_state_is_bitwise_the_state_of_integrate_fixed_step(self) -> None:
        """The primal state equals the existing integrator's state exactly."""
        reference = integrate_fixed_step(
            lambda t, y: [-2.0 * y[0]], 0.0, [1.0], step=0.1, steps=10
        )
        result = sensitivity_of_decay(0.1, 10)
        self.assertEqual(result.states, reference.states)
        self.assertEqual(result.times, reference.times)

    def test_af_08_rk4_value_and_sensitivity_converge_with_order_four(self) -> None:
        """Errors against ``exp(-2)`` and ``-exp(-2)`` fall like ``h^4``."""
        steps = (0.2, 0.1, 0.05)
        value_errors = []
        derivative_errors = []
        for h in steps:
            result = sensitivity_of_decay(h, round(1.0 / h))
            value_errors.append(abs(result.final_state[0] - math.exp(-2.0)))
            derivative_errors.append(
                abs(result.final_sensitivity[0][0] + math.exp(-2.0))
            )
        self.assertTrue(all(e > 1e-9 for e in value_errors + derivative_errors))
        for errors in (value_errors, derivative_errors):
            self.assertGreater(slope(steps, errors), 3.8)
            self.assertLess(slope(steps, errors), 4.4)

    def test_af_08_discrete_derivative_is_a_central_difference_of_the_same_map(
        self,
    ) -> None:
        """Against a Richardson central difference of the discrete map itself."""
        h = 0.1

        def final(theta: float) -> float:
            """Return ``x_N`` of the discrete map at ``theta``."""
            trajectory = integrate_fixed_step(
                lambda t, y: [-theta * y[0]], 0.0, [1.0], step=h, steps=10
            )
            return trajectory.final_state[0]

        def central(eps: float) -> float:
            """Return the central difference of step ``eps``."""
            return (final(2.0 + eps) - final(2.0 - eps)) / (2.0 * eps)

        eps = 1e-3
        richardson = (4.0 * central(eps / 2.0) - central(eps)) / 3.0
        exact = sensitivity_of_decay(h, 10).final_sensitivity[0][0]
        self.assertLess(abs(exact - richardson), 1e-9 * abs(exact))

    def test_af_08_discrete_sensitivity_differs_from_the_continuous_one(self) -> None:
        """At a coarse step the discrete derivative is not the exact ``-exp(-2)``."""
        coarse = sensitivity_of_decay(0.5, 2).final_sensitivity[0][0]
        self.assertGreater(abs(coarse + math.exp(-2.0)), 1e-3)
        _, derivative = discrete_decay(Fraction(2), Fraction(1, 2), 2)
        self.assertAlmostEqual(coarse, float(derivative), delta=1e-15)

    def test_work_is_four_right_hand_side_calls_per_step(self) -> None:
        """Four forward-mode evaluations per step; no user Jacobian calls."""
        result = sensitivity_of_decay(0.1, 10)
        self.assertEqual(result.rhs_evaluations, 40)
        self.assertEqual(result.jacobian_evaluations, 0)
        self.assertEqual(result.method, "rk4")


class Af08EventTests(unittest.TestCase):
    """AF-08: the event ``x = 1/2`` at ``t* = ln 2 / 2`` and its derivatives."""

    @staticmethod
    def event(t: float, x: Sequence[float], theta: Sequence[float]) -> float:
        """Return ``x - 1/2``.

        References:
            [EQ-NUM-ODE-005].

        """
        return x[0] - 0.5  # type: ignore[no-any-return]

    def locate(self, h: float) -> EventSensitivity:
        """Return the event sensitivity of the decay problem at step ``h``.

        References:
            [EQ-NUM-ODE-005].

        """
        return rk4_event_sensitivity(decay_rhs, self.event, [2.0], [1.0], step=h)

    def test_af_08_event_time_state_and_derivatives(self) -> None:
        """A fine step reproduces ``ln2/2``, ``-ln2/4`` and a zero total."""
        result = self.locate(0.01)
        self.assertAlmostEqual(result.time, math.log(2.0) / 2.0, delta=1e-9)
        self.assertAlmostEqual(result.state[0], 0.5, delta=1e-9)
        self.assertAlmostEqual(
            result.time_sensitivity[0], -math.log(2.0) / 4.0, delta=1e-8
        )
        self.assertAlmostEqual(result.total_state_sensitivity[0][0], 0.0, delta=1e-14)
        self.assertAlmostEqual(result.event_rate, -1.0, delta=1e-8)
        self.assertLess(result.event_rate, 0.0)

    def test_af_08_total_event_state_derivative_is_zero_at_any_step(self) -> None:
        """``g = x - 1/2`` fixes the event state, whatever the step."""
        for h in (0.3, 0.1, 0.037):
            self.assertAlmostEqual(
                self.locate(h).total_state_sensitivity[0][0], 0.0, delta=1e-14
            )

    def test_af_08_event_derivatives_converge_with_order_four(self) -> None:
        """Errors of ``t*``, ``dt*/dtheta`` and the sensitivity fall like ``h^4``.

        The Hermite error constant depends on where the event sits inside its
        step, so the band around 4 is wider than for a fixed time.
        """
        steps = (0.16, 0.08, 0.04, 0.02)
        time_errors = []
        derivative_errors = []
        for h in steps:
            result = self.locate(h)
            time_errors.append(abs(result.time - math.log(2.0) / 2.0))
            derivative_errors.append(
                abs(result.time_sensitivity[0] + math.log(2.0) / 4.0)
            )
        self.assertTrue(all(e > 1e-10 for e in time_errors + derivative_errors))
        for errors in (time_errors, derivative_errors):
            self.assertGreater(slope(steps, errors), 3.5)
            self.assertLess(slope(steps, errors), 4.8)

    def test_af_08_agrees_with_a_difference_of_the_existing_locator(self) -> None:
        """Both derivatives of ``t*`` agree up to their own ``O(h^4)`` errors.

        The finite difference differentiates the Hermite locator of
        :func:`integrate_to_event`; the new value differentiates the continuous
        event equation under the discrete flow. At ``h = 0.05`` each differs
        from ``-ln2/4`` by well below ``1e-6``; the bound ``2e-6`` is twice the
        larger of the two measured errors plus the difference-quotient error.
        """
        h = 0.05
        eps = 1e-6

        def located(theta: float) -> float:
            """Return the event time of the existing locator at ``theta``."""
            return integrate_to_event(
                lambda t, y: [-theta * y[0]],
                [1.0],
                lambda t, y: y[0] - 0.5,
                step=h,
            ).time

        difference = (located(2.0 + eps) - located(2.0 - eps)) / (2.0 * eps)
        new = self.locate(h).time_sensitivity[0]
        self.assertLess(abs(new - difference), 2e-6)
        self.assertLess(abs(new + math.log(2.0) / 4.0), 1e-6)

    def test_event_time_equals_the_existing_locator(self) -> None:
        """The located time and state are those of ``integrate_to_event``."""
        result = self.locate(0.05)
        reference = integrate_to_event(
            lambda t, y: [-2.0 * y[0]], [1.0], lambda t, y: y[0] - 0.5, step=0.05
        )
        self.assertAlmostEqual(result.time, reference.time, delta=1e-14)
        self.assertAlmostEqual(result.state[0], reference.state[0], delta=1e-14)
        self.assertEqual(result.steps, reference.steps)

    def test_work_counts(self) -> None:
        """Four right-hand-side calls per step, one initial and one at the event."""
        result = self.locate(0.1)
        self.assertEqual(result.rhs_evaluations, 4 * result.steps + 2)
        self.assertEqual(result.jacobian_evaluations, 0)
        self.assertGreater(result.event_evaluations, result.steps)

    def test_derivative_label_names_what_is_differentiated(self) -> None:
        """The record states that it is not the locator that is differentiated."""
        text = self.locate(0.1).derivative_of
        self.assertIn("continuous event equation", text)
        self.assertIn("not of the Hermite locator", text)

    def test_af_08_grazing_event_is_refused(self) -> None:
        """``g = (x - 1/2)^2`` touches zero without crossing; no zero is returned."""
        for h in (0.2, 0.05, 0.013):
            with self.assertRaises(NonTransversalEventError) as caught:
                rk4_event_sensitivity(
                    decay_rhs,
                    lambda t, x, th: (x[0] - 0.5) ** 2,
                    [2.0],
                    [1.0],
                    step=h,
                )
            self.assertIn("without a clean crossing", str(caught.exception))
        self.assertTrue(issubclass(NonTransversalEventError, ValueError))

    def test_slow_crossing_is_refused_by_the_transversality_rule(self) -> None:
        """Approaching ``0.5`` from above and crossing it at rate ``-2e-9``.

        With ``x' = -theta (x - a)``, ``a = 0.5 - 1e-9``, the crossing rate is
        ``-theta 1e-9`` while ``g`` closed from ``1/2`` at a rate of about
        ``0.05``; the ratio ``4e-8`` is below the default ``1e-6``. A looser
        tolerance accepts the same crossing, showing it is the rule that
        refuses.
        """
        a = 0.5 - 1e-9

        def rhs(t: float, x: Sequence[float], theta: Sequence[float]) -> list[float]:
            """Return ``-theta (x - a)``."""
            return [-theta[0] * (x[0] - a)]

        def event(t: float, x: Sequence[float], theta: Sequence[float]) -> float:
            """Return ``x - 1/2``."""
            return x[0] - 0.5  # type: ignore[no-any-return]

        with self.assertRaises(NonTransversalEventError) as caught:
            rk4_event_sensitivity(rhs, event, [2.0], [1.0], step=0.1)
        self.assertIn("not transversal", str(caught.exception))
        accepted = rk4_event_sensitivity(
            rhs, event, [2.0], [1.0], step=0.1, transversality_tolerance=1e-12
        )
        self.assertLess(accepted.event_rate, 0.0)

    def test_an_event_that_does_not_occur_raises_runtime_error(self) -> None:
        """No sign change within ``max_steps`` is a ``RuntimeError``, not a value."""
        with self.assertRaises(RuntimeError):
            rk4_event_sensitivity(
                decay_rhs,
                lambda t, x, th: x[0] + 1.0,
                [2.0],
                [1.0],
                step=0.1,
                max_steps=50,
            )

    def test_event_function_must_start_positive(self) -> None:
        """``g(t0) <= 0`` is refused."""
        with self.assertRaises(ValueError):
            rk4_event_sensitivity(
                decay_rhs, lambda t, x, th: x[0] - 2.0, [2.0], [1.0], step=0.1
            )


class OscillatorTests(unittest.TestCase):
    """A second analytic case: ``x'' = -theta x`` from ``(1, 0)``.

    The exact flow is ``x = cos(w t)``, ``v = -w sin(w t)`` with
    ``w = sqrt(theta)``; ``dx/dtheta = -t sin(w t)/(2 w)`` and
    ``dv/dtheta = -sin(w t)/(2 w) - t cos(w t)/2``. The first zero of ``x`` is
    ``t* = pi/(2 w)``, so ``dt*/dtheta = -pi/(4 w^3)``, the event state is
    ``(0, -w)`` and its total derivative is ``(0, -1/(2 w))``.
    """

    theta = 1.3

    def test_fixed_time_sensitivity_converges_to_the_exact_derivative(self) -> None:
        """Both components of ``S`` at ``t = 2`` converge with order four.

        The leading error coefficient of ``dv/dtheta`` passes through zero
        near ``t = 1.2`` and ``dx/dtheta`` near ``t = 2.4``, where a fitted
        slope is not 4; ``t = 2`` is clear of both.
        """
        w = math.sqrt(self.theta)
        t = 2.0
        exact = (
            -t * math.sin(w * t) / (2.0 * w),
            -math.sin(w * t) / (2.0 * w) - t * math.cos(w * t) / 2.0,
        )
        steps = (0.2, 0.1, 0.05, 0.025)
        errors: list[list[float]] = [[], []]
        for h in steps:
            result = rk4_state_sensitivity(
                oscillator_rhs,
                [self.theta],
                [1.0, 0.0],
                step=h,
                steps=round(t / h),
            )
            for i in range(2):
                errors[i].append(abs(result.final_sensitivity[i][0] - exact[i]))
        for column in errors:
            self.assertGreater(slope(steps, column), 3.6)
            self.assertLess(slope(steps, column), 4.6)

    def test_event_time_state_and_total_derivative(self) -> None:
        """Event ``x = 0``: time, state and all derivatives against the closed form."""
        w = math.sqrt(self.theta)
        t_star = math.pi / (2.0 * w)
        dt = -math.pi / (4.0 * w**3)
        steps = (0.16, 0.08, 0.04, 0.02)
        time_errors = []
        dt_errors = []
        total_errors = []
        for h in steps:
            result = rk4_event_sensitivity(
                oscillator_rhs,
                lambda t, x, th: x[0],
                [self.theta],
                [1.0, 0.0],
                step=h,
            )
            time_errors.append(abs(result.time - t_star))
            dt_errors.append(abs(result.time_sensitivity[0] - dt))
            total_errors.append(
                abs(result.total_state_sensitivity[1][0] + 1.0 / (2.0 * w))
            )
            self.assertAlmostEqual(
                result.total_state_sensitivity[0][0], 0.0, delta=1e-13
            )
        for errors in (time_errors, dt_errors, total_errors):
            self.assertGreater(slope(steps, errors), 3.4)
            self.assertLess(slope(steps, errors), 5.0)
        self.assertLess(dt_errors[-1], 1e-7)
        self.assertLess(total_errors[-1], 1e-7)

    def test_fixed_time_matches_the_existing_forward_sensitivity_routine(self) -> None:
        """The augmented-system RK4 of ``ode_sensitivity`` gives the same tangent."""
        theta = [self.theta]

        def jacobian_y(
            t: float, y: Sequence[float], th: Sequence[float]
        ) -> list[list[float]]:
            """Return ``df/dx``."""
            return [[0.0, 1.0], [-th[0], 0.0]]

        def jacobian_theta(
            t: float, y: Sequence[float], th: Sequence[float]
        ) -> list[list[float]]:
            """Return ``df/dtheta``."""
            return [[0.0], [-y[0]]]

        existing = ode_sensitivity(
            lambda t, y, th: oscillator_rhs(t, y, th),
            theta,
            [1.0, 0.0],
            [1.2],
            steps_per_interval=12,
            jacobian_y=jacobian_y,
            jacobian_theta=jacobian_theta,
        )
        mine = rk4_state_sensitivity(
            oscillator_rhs, theta, [1.0, 0.0], step=0.1, steps=12
        )
        for i in range(2):
            self.assertAlmostEqual(
                mine.final_sensitivity[i][0], existing.sensitivity[i][0], delta=1e-12
            )

    def test_user_jacobians_equal_forward_mode_and_are_counted(self) -> None:
        """Supplied Jacobians give the same tangent as the dual-number route."""

        def jacobian_y(
            t: float, y: Sequence[float], th: Sequence[float]
        ) -> list[list[float]]:
            """Return ``df/dx``."""
            return [[0.0, 1.0], [-th[0], 0.0]]

        def jacobian_theta(
            t: float, y: Sequence[float], th: Sequence[float]
        ) -> list[list[float]]:
            """Return ``df/dtheta``."""
            return [[0.0], [-y[0]]]

        automatic = rk4_state_sensitivity(
            oscillator_rhs, [self.theta], [1.0, 0.0], step=0.1, steps=12
        )
        supplied = rk4_state_sensitivity(
            oscillator_rhs,
            [self.theta],
            [1.0, 0.0],
            step=0.1,
            steps=12,
            jacobian_y=jacobian_y,
            jacobian_theta=jacobian_theta,
        )
        for i in range(2):
            self.assertAlmostEqual(
                supplied.final_sensitivity[i][0],
                automatic.final_sensitivity[i][0],
                delta=1e-14,
            )
        self.assertEqual(supplied.jacobian_evaluations, 48)
        self.assertEqual(supplied.rhs_evaluations, 48)
        self.assertEqual(automatic.jacobian_evaluations, 0)


class MoreCases(unittest.TestCase):
    """Two parameters, an initial sensitivity, and ``t``/``theta`` in the event."""

    def test_two_parameters_converge_to_the_exact_derivatives(self) -> None:
        """``x' = -a x + b``: ``x = b/a + (x0 - b/a) exp(-a t)``, both columns."""
        a, b, x0, t = 1.5, 0.7, 2.0, 1.0

        def rhs(t_: float, x: Sequence[float], th: Sequence[float]) -> list[float]:
            """Return ``-a x + b``."""
            return [-th[0] * x[0] + th[1]]

        decay = math.exp(-a * t)
        d_a = -b / a**2 + (b / a**2) * decay - (x0 - b / a) * t * decay
        d_b = (1.0 - decay) / a
        steps = (0.2, 0.1, 0.05)
        errors: list[list[float]] = [[], []]
        for h in steps:
            result = rk4_state_sensitivity(
                rhs, [a, b], [x0], step=h, steps=round(t / h)
            )
            errors[0].append(abs(result.final_sensitivity[0][0] - d_a))
            errors[1].append(abs(result.final_sensitivity[0][1] - d_b))
        for column in errors:
            self.assertGreater(slope(steps, column), 3.6)
            self.assertLess(slope(steps, column), 4.6)

    def test_initial_sensitivity_enters_the_discrete_derivative(self) -> None:
        """``x(0) = theta``: ``x_N = theta R^N`` and its derivative, exactly."""
        theta, h, n = Fraction(2), Fraction(1, 4), 4
        r, dr = rk4_factor(-theta * h)
        exact = r**n + theta * (-h * n * r ** (n - 1) * dr)
        result = rk4_state_sensitivity(
            decay_rhs,
            [float(theta)],
            [float(theta)],
            step=float(h),
            steps=n,
            initial_sensitivity=[[1.0]],
        )
        self.assertAlmostEqual(
            result.final_sensitivity[0][0] / float(exact), 1.0, delta=1e-13
        )

    def test_event_with_explicit_time_dependence(self) -> None:
        """``g = x - 0.8 + 0.1 t``: the ``g_t`` term of the denominator.

        The exact event solves ``exp(-theta t) = 0.8 - 0.1 t`` (bisection here),
        and ``dt*/dtheta = t e^(-theta t) / (0.1 - theta e^(-theta t))`` by the
        implicit function theorem on the exact flow.
        """
        theta = 2.0

        def residual(t: float) -> float:
            """Return ``exp(-theta t) - 0.8 + 0.1 t``."""
            return math.exp(-theta * t) - 0.8 + 0.1 * t

        low, high = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (low + high)
            if residual(mid) > 0.0:
                low = mid
            else:
                high = mid
        t_star = 0.5 * (low + high)
        ex = math.exp(-theta * t_star)
        expected = t_star * ex / (0.1 - theta * ex)
        result = rk4_event_sensitivity(
            decay_rhs,
            lambda t, x, th: x[0] - 0.8 + 0.1 * t,
            [theta],
            [1.0],
            step=0.01,
        )
        self.assertAlmostEqual(result.time, t_star, delta=1e-9)
        self.assertAlmostEqual(result.time_sensitivity[0], expected, delta=1e-8)

    def test_event_with_explicit_parameter_dependence(self) -> None:
        """``g = x - theta/4``: the ``g_theta`` term of the numerator.

        The event ``exp(-theta t) = theta/4`` gives ``t* = (ln 4 - ln theta)/
        theta`` and ``dt*/dtheta = (-1 - (ln 4 - ln theta))/theta^2``.
        """
        theta = 2.0
        t_star = (math.log(4.0) - math.log(theta)) / theta
        expected = (-1.0 - (math.log(4.0) - math.log(theta))) / theta**2
        result = rk4_event_sensitivity(
            decay_rhs,
            lambda t, x, th: x[0] - th[0] / 4.0,
            [theta],
            [1.0],
            step=0.01,
        )
        self.assertAlmostEqual(result.time, t_star, delta=1e-9)
        self.assertAlmostEqual(result.time_sensitivity[0], expected, delta=1e-8)

    def test_supplied_event_gradient_equals_forward_mode(self) -> None:
        """A user ``event_gradient`` gives the same derivatives as dual numbers."""
        automatic = rk4_event_sensitivity(
            decay_rhs, lambda t, x, th: x[0] - th[0] / 4.0, [2.0], [1.0], step=0.05
        )
        supplied = rk4_event_sensitivity(
            decay_rhs,
            lambda t, x, th: x[0] - th[0] / 4.0,
            [2.0],
            [1.0],
            step=0.05,
            event_gradient=lambda t, x, th: (0.0, [1.0], [-0.25]),
        )
        self.assertAlmostEqual(
            supplied.time_sensitivity[0], automatic.time_sensitivity[0], delta=1e-14
        )
        self.assertAlmostEqual(supplied.time, automatic.time, delta=1e-14)

    def test_admath_right_hand_side_is_differentiated(self) -> None:
        """A right-hand side using ``admath`` works; the derivative is exact."""

        def rhs(t: float, x: Sequence[float], th: Sequence[float]) -> list[float]:
            """Return ``-theta sin(x)``."""
            return [-th[0] * admath.sin(x[0])]

        h = 0.05
        theta = 0.9

        def final(value: float) -> float:
            """Return ``x_N`` of the discrete map at ``theta = value``."""
            trajectory = integrate_fixed_step(
                lambda t, y: [-value * math.sin(y[0])], 0.0, [1.2], step=h, steps=20
            )
            return trajectory.final_state[0]

        eps = 1e-3
        central = lambda e: (final(theta + e) - final(theta - e)) / (2.0 * e)  # noqa: E731
        richardson = (4.0 * central(eps / 2.0) - central(eps)) / 3.0
        result = rk4_state_sensitivity(rhs, [theta], [1.2], step=h, steps=20)
        self.assertAlmostEqual(result.final_sensitivity[0][0], richardson, delta=1e-9)


class RefusalTests(unittest.TestCase):
    """Invalid inputs fail loudly."""

    def test_float_only_right_hand_side_raises_autodiff_error(self) -> None:
        """``math.exp`` on a dual is refused, not silently differentiated wrongly."""
        with self.assertRaises(AutodiffUnsupportedError):
            rk4_state_sensitivity(
                lambda t, x, th: [-th[0] * math.exp(x[0])],
                [1.0],
                [1.0],
                step=0.1,
                steps=2,
            )

    def test_invalid_arguments(self) -> None:
        """Steps, step size, shapes and non-finite values are refused."""
        good: dict[str, object] = {"step": 0.1, "steps": 2}

        def call(**overrides: object) -> FixedTimeSensitivity:
            """Call with the good arguments updated by ``overrides``."""
            args = {**good, **overrides}
            return rk4_state_sensitivity(
                decay_rhs,
                args.pop("theta", [2.0]),  # type: ignore[arg-type]
                args.pop("y0", [1.0]),  # type: ignore[arg-type]
                **args,  # type: ignore[arg-type]
            )

        self.assertEqual(call().rhs_evaluations, 8)
        for bad in (0.0, -0.1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                call(step=bad)
        for bad_steps in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                call(steps=bad_steps)
        with self.assertRaises(ValueError):
            call(theta=[])
        with self.assertRaises(ValueError):
            call(y0=[])
        with self.assertRaises(ValueError):
            call(theta=[math.nan])
        with self.assertRaises(ValueError):
            call(initial_sensitivity=[[1.0, 2.0]])
        with self.assertRaises(ValueError):
            call(t0=math.inf)
        with self.assertRaises(TypeError):
            call(y0=["a"])

    def test_wrong_shapes_from_user_functions(self) -> None:
        """A wrong-length slope or Jacobian is refused."""
        with self.assertRaises(ValueError):
            rk4_state_sensitivity(
                lambda t, x, th: [x[0], x[0]], [1.0], [1.0], step=0.1, steps=1
            )
        with self.assertRaises(ValueError):
            rk4_state_sensitivity(
                decay_rhs,
                [2.0],
                [1.0],
                step=0.1,
                steps=1,
                jacobian_y=lambda t, x, th: [[1.0, 2.0]],
                jacobian_theta=lambda t, x, th: [[1.0]],
            )
        with self.assertRaises(ValueError):
            rk4_state_sensitivity(
                decay_rhs,
                [2.0],
                [1.0],
                step=0.1,
                steps=1,
                jacobian_y=lambda t, x, th: [[1.0]],
            )

    def test_blow_up_is_refused(self) -> None:
        """A step beyond the stability limit ends in a non-finite state."""
        with self.assertRaises(ValueError):
            rk4_state_sensitivity(decay_rhs, [1e6], [1.0], step=1e3, steps=200)

    def test_zero_steps_returns_the_start(self) -> None:
        """No step: the initial state and sensitivity, no evaluations."""
        result = rk4_state_sensitivity(
            decay_rhs, [2.0], [1.0], step=0.1, steps=0, initial_sensitivity=[[3.0]]
        )
        self.assertEqual(result.states, ((1.0,),))
        self.assertEqual(result.sensitivities, (((3.0,),),))
        self.assertEqual(result.rhs_evaluations, 0)

    def test_event_argument_validation(self) -> None:
        """Tolerances and ``max_steps`` are validated."""
        base: Callable[..., EventSensitivity] = lambda **kw: rk4_event_sensitivity(  # noqa: E731
            decay_rhs, lambda t, x, th: x[0] - 0.5, [2.0], [1.0], step=0.1, **kw
        )
        for name in ("transversality_tolerance", "grazing_tolerance"):
            with self.assertRaises(ValueError):
                base(**{name: 0.0})
        for bad in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                base(max_steps=bad)


if __name__ == "__main__":
    unittest.main()
