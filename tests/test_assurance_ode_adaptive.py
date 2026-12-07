"""Assurance tests of the adaptive embedded Runge-Kutta integrator.

The references are closed forms: ``exp(-t)`` for decay, ``cos t`` and
``sin t`` for the harmonic oscillator, and the exact return of a Kepler orbit
to its initial state after one period ``2 pi`` (semi-major axis one, unit
gravitational parameter). The bit-for-bit step sequences of the ordinary
problems were recorded from the integrator before the error norm was made
overflow-safe, and are compared as hexadecimal floats.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse.adjoint.adaptive import AdaptiveStepError, adaptive_integrate


def _decay(t, y, th):
    return [-y[0]]


def _oscillator(t, y, th):
    return [y[1], -y[0]]


_E = 0.5


def _kepler(t, y, th):
    r3 = math.hypot(y[0], y[1]) ** 3
    return [y[2], y[3], -y[0] / r3, -y[1] / r3]


_KEPLER_Y0 = [1.0 - _E, 0.0, 0.0, math.sqrt((1.0 + _E) / (1.0 - _E))]


class UnresolvedComponents(unittest.TestCase):
    """The default absolute tolerance can hide a small state; the result says so."""

    def test_tiny_state_is_listed(self):
        """A state of 1e-150 under the default atol has no significant digit."""
        sol = adaptive_integrate(_decay, [0.0], [1e-150], 5.0)
        self.assertEqual(sol.unresolved_components, (0,))
        ratio = sol.final_state[0] / 1e-150
        # The reported value is wrong by a factor of about forty; the field is
        # what tells the caller.
        self.assertGreater(ratio / math.exp(-5.0), 10.0)

    def test_scaled_atol_resolves_it(self):
        """A scaled atol leaves nothing unresolved and the value is right."""
        sol = adaptive_integrate(_decay, [0.0], [1e-150], 5.0, atol=1e-9 * 1e-150)
        self.assertEqual(sol.unresolved_components, ())
        ratio = sol.final_state[0] / 1e-150
        self.assertLess(abs(ratio / math.exp(-5.0) - 1.0), 2e-6)

    def test_only_the_small_component_is_listed(self):
        """A 1e-12 component beside an order-one component is the only one listed."""

        def rhs(t, y, th):
            return [-y[0], -y[1]]

        sol = adaptive_integrate(rhs, [0.0], [1e-12, 1.0], 2.0)
        self.assertEqual(sol.unresolved_components, (0,))

    def test_identically_zero_component_is_not_listed(self):
        """A component that is exactly zero throughout is not unresolved."""

        def rhs(t, y, th):
            return [-y[0], 0.0]

        sol = adaptive_integrate(rhs, [0.0], [1.0, 0.0], 2.0)
        self.assertEqual(sol.unresolved_components, ())

    def test_component_through_zero_reaching_order_one_is_not_listed(self):
        """The sine starts at zero but reaches one: resolved."""
        sol = adaptive_integrate(_oscillator, [0.0], [0.0, 1.0], 3.0)
        self.assertEqual(sol.unresolved_components, ())

    def test_scalar_state_at_atol_boundary(self):
        """A state exactly at atol counts as dominated (not larger than atol)."""
        sol = adaptive_integrate(_decay, [0.0], [1e-9], 1.0, atol=1e-9)
        self.assertEqual(sol.unresolved_components, (0,))


class ToleranceValidation(unittest.TestCase):
    """A relative tolerance of 100 percent or more controls nothing."""

    def test_rtol_one_or_more_is_refused(self):
        """A tolerance rtol >= 1 raises ValueError instead of returning garbage."""
        for rtol in (1.0, 2.0, 1e3):
            with self.assertRaisesRegex(ValueError, "rtol"):
                adaptive_integrate(
                    _oscillator, [0.0], [1.0, 0.0], 100.0, rtol=rtol, atol=1.0
                )

    def test_rtol_just_below_one_is_accepted(self):
        """The refusal is exactly at one."""
        sol = adaptive_integrate(_decay, [0.0], [1.0], 1.0, rtol=0.5)
        self.assertEqual(sol.rtol, 0.5)

    def test_unreachable_tolerance_is_a_step_error(self):
        """Tolerances of 1e-300 end in AdaptiveStepError, not OverflowError."""
        with self.assertRaises(AdaptiveStepError):
            adaptive_integrate(
                _oscillator, [0.0], [1.0, 0.0], 1.0, rtol=1e-300, atol=1e-300
            )
        with self.assertRaises(AdaptiveStepError):
            adaptive_integrate(_decay, [0.0], [1.0], 1.0, rtol=1e-300, atol=1e-300)


class OverflowSafeNorm(unittest.TestCase):
    """The error norm change leaves ordinary step sequences bit-identical."""

    RECORDED = {
        "decay": (
            23,
            0,
            ["0x1.b99425443fb4dp-8"],
            "0x1.4529656bf94ccp-1",
        ),
        "oscillator": (
            248,
            20,
            ["0x1.a1e042a94a638p-2", "-0x1.d36d8e9dd84e5p-1"],
            "0x1.e8b4c1d32479ep-1",
        ),
        "kepler": (
            89,
            10,
            [
                "0x1.0000003666a45p-1",
                "-0x1.347bd23d51000p-21",
                "0x1.578763ecf2000p-20",
                "0x1.bb67ae448837bp+0",
            ],
            "0x1.e5cf2cbcdff9bp-1",
        ),
    }

    def _check(self, name, sol):
        accepted, rejected, final, worst = self.RECORDED[name]
        self.assertEqual(sol.accepted_steps, accepted)
        self.assertEqual(sol.rejected_steps, rejected)
        self.assertEqual([v.hex() for v in sol.final_state], final)
        self.assertEqual(sol.max_error_estimate.hex(), worst)

    def test_decay(self):
        """The decay y' = -y with the default tolerances."""
        sol = adaptive_integrate(_decay, [0.0], [1.0], 5.0)
        self._check("decay", sol)
        self.assertLess(abs(sol.final_state[0] - math.exp(-5.0)), 1e-8)

    def test_oscillator(self):
        """Harmonic oscillator to t = 20."""
        sol = adaptive_integrate(
            _oscillator, [0.0], [1.0, 0.0], 20.0, rtol=1e-8, atol=1e-10
        )
        self._check("oscillator", sol)
        self.assertLess(abs(sol.final_state[0] - math.cos(20.0)), 1e-6)
        self.assertLess(abs(sol.final_state[1] + math.sin(20.0)), 1e-6)

    def test_kepler(self):
        """A Kepler orbit with e = 1/2 returns to its start after one period."""
        sol = adaptive_integrate(
            _kepler, [0.0], _KEPLER_Y0, 2.0 * math.pi, rtol=1e-8, atol=1e-10
        )
        self._check("kepler", sol)
        for got, want in zip(sol.final_state, _KEPLER_Y0, strict=True):
            self.assertLess(abs(got - want), 1e-5)


class TimeOrigin(unittest.TestCase):
    """The default minimum step needs 64 representable times per step."""

    def test_far_origin_message_and_class(self):
        """A span of five at t0 = 1e15 is refused with a message about the origin."""
        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(_decay, [0.0], [1.0], 1e15 + 5.0, t0=1e15)
        self.assertIsInstance(ctx.exception, ValueError)
        text = str(ctx.exception)
        self.assertIn("fewer than 64 representable times", text)
        self.assertIn("shift the time origin", text)

    def test_moderate_origin_still_works(self):
        """t0 = 1e8 with span five is accurate."""
        sol = adaptive_integrate(
            _decay, [0.0], [1.0], 1e8 + 5.0, t0=1e8, rtol=1e-10, atol=1e-12
        )
        self.assertLess(abs(sol.final_state[0] - math.exp(-5.0)), 1e-11)


class RightHandSideFailures(unittest.TestCase):
    """Arithmetic exceptions of the right-hand side inside a trial step."""

    def test_overflow_in_trial_ends_in_step_error_naming_it(self):
        """The ODE y' = y^2 past t = 1 with a right-hand side that refuses huge states.

        The exact solution 1 / (1 - t) reaches 1e6 a distance 1e-6 before the
        blow-up, which the controller resolves in doubles.
        """

        def rhs(t, y, th):
            if abs(y[0]) > 1e6:
                raise OverflowError("too large")
            return [y[0] ** 2]

        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(rhs, [0.0], [1.0], 2.0)
        self.assertIn("OverflowError", str(ctx.exception))

    def test_zero_division_in_trial_ends_in_step_error_naming_it(self):
        """A division by zero at a trial stage is a failed trial."""

        def rhs(t, y, th):
            if t > 0.5:
                raise ZeroDivisionError("division by zero")
            return [1.0]

        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(rhs, [0.0], [0.0], 2.0)
        self.assertIn("ZeroDivisionError", str(ctx.exception))

    def test_math_domain_error_in_trial(self):
        """A square root outside its domain is a rejected trial."""

        def rhs(t, y, th):
            return [math.sqrt(1.0 - t)]

        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(rhs, [0.0], [0.0], 2.0)
        self.assertIn("ValueError", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ValueError)
        self.assertNotIsInstance(ctx.exception.__cause__, AdaptiveStepError)

    def test_trial_exception_is_retried_with_smaller_step(self):
        """A right-hand side that refuses large stage states is retried smaller."""
        seen = {"raised": 0}

        def rhs(t, y, th):
            if t > 0.5 and seen["raised"] < 1:
                seen["raised"] += 1
                raise OverflowError("transient")
            return [-y[0]]

        sol = adaptive_integrate(rhs, [0.0], [1.0], 1.0, initial_step=1.0)
        self.assertEqual(seen["raised"], 1)
        self.assertGreaterEqual(sol.rejected_steps, 1)
        self.assertLess(abs(sol.final_state[0] - math.exp(-1.0)), 1e-6)

    def test_exception_at_initial_point_is_a_value_error(self):
        """An invalid problem is not a step failure."""

        def rhs(t, y, th):
            raise OverflowError("boom")

        with self.assertRaises(ValueError) as ctx:
            adaptive_integrate(rhs, [0.0], [1.0], 1.0)
        self.assertNotIsInstance(ctx.exception, AdaptiveStepError)
        self.assertIn("OverflowError", str(ctx.exception))
        self.assertIn("initial", str(ctx.exception))

    def test_other_exceptions_propagate_unchanged(self):
        """TypeError and KeyError are not swallowed; a ValueError is named."""

        def raiser(exc):
            def rhs(t, y, th):
                if t > 0.2:
                    raise exc
                return [-y[0]]

            return rhs

        with self.assertRaises(TypeError):
            adaptive_integrate(raiser(TypeError("bug")), [0.0], [1.0], 1.0)
        with self.assertRaises(KeyError):
            adaptive_integrate(raiser(KeyError("k")), [0.0], [1.0], 1.0)
        original = ValueError("the model refuses this state")
        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(raiser(original), [0.0], [1.0], 1.0)
        self.assertIn("the model refuses this state", str(ctx.exception))
        self.assertIs(ctx.exception.__cause__, original)

    def test_wrong_length_is_reported_immediately(self):
        """A right-hand side with the wrong number of components is named as such."""

        def rhs(t, y, th):
            return [1.0, 2.0]

        with self.assertRaisesRegex(
            ValueError, "the right-hand side returned 2 values for a state of 1"
        ) as ctx:
            adaptive_integrate(rhs, [0.0], [1.0], 1.0)
        self.assertNotIsInstance(ctx.exception, AdaptiveStepError)

    def test_wrong_length_at_a_later_stage(self):
        """The length is checked on every evaluation, not only the first."""

        def rhs(t, y, th):
            return [1.0] if t < 0.3 else [1.0, 1.0, 1.0]

        with self.assertRaisesRegex(ValueError, "returned 3 values for a state of 1"):
            adaptive_integrate(rhs, [0.0], [0.0], 1.0, initial_step=0.5)

    def test_non_finite_right_hand_side_is_named(self):
        """A run that dies on non-finite right-hand-side values says so."""

        def rhs(t, y, th):
            return [math.inf if t > 0.5 else 1.0]

        with self.assertRaises(AdaptiveStepError) as ctx:
            adaptive_integrate(rhs, [0.0], [0.0], 1.0)
        self.assertIn("non-finite right-hand side near t =", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
