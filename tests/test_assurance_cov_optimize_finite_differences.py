"""Guard branches of the finite-difference derivatives.

Expected values are hand derivations on polynomials, for which a difference
quotient is a closed form:

* the first-order quotient of ``x**2`` from ``x = 0`` with step ``1`` is
  ``(f(1) - f(0)) / 1 = 1`` although ``f'(0) = 0``;
* the backward second-order formula ``-(-3 f0 + 4 f1 - f2) / (2 h)`` is exact
  for a quadratic: for ``f = x**2 + x`` at ``0`` with ``h = 1`` it is
  ``-(0 + 0 - 2) / 2 = 1 = f'(0)``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    central_gradient,
    central_jacobian,
    checked_central_jacobian,
    forward_gradient,
)


def _square_plus_line_on_left(point: tuple[float, ...]) -> float:
    """Return ``x**2 + x``, refusing points to the right of ``0.5``."""
    (x,) = point
    if x > 0.5:
        raise ValueError("outside the domain")
    return x * x + x


class RelativeStepAndReturnType(unittest.TestCase):
    """Bad step factors and non-numeric objective values are refused."""

    def test_relative_step_must_be_positive(self) -> None:
        """A zero or negative relative step is refused by name."""
        for bad in (0.0, -1e-6):
            with self.subTest(relative_step=bad):
                with self.assertRaisesRegex(
                    ValueError, "relative_step must be positive"
                ):
                    central_gradient(lambda p: p[0] ** 2, [1.0], relative_step=bad)

    def test_bool_objective_is_refused(self) -> None:
        """A ``bool`` is not a real number for the objective."""
        with self.assertRaisesRegex(TypeError, "objective must return a real number"):
            central_gradient(lambda _p: True, [1.0])

    def test_non_numeric_objective_is_refused(self) -> None:
        """A string or ``None`` is not convertible to a real number."""
        for value in ("text", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    TypeError, "objective must return a real number"
                ):
                    central_gradient(lambda _p, v=value: v, [1.0])


class OneSidedFallbacks(unittest.TestCase):
    """A function failing on one side gets a one-sided quotient."""

    def test_first_order_when_two_steps_fail(self) -> None:
        """Only ``f(1)`` and ``f(0)`` exist: the quotient is ``1``, not ``f'(0)=0``."""

        def function(point: tuple[float, ...]) -> float:
            (x,) = point
            if not 0.0 <= x <= 1.5:
                raise ValueError("outside the domain")
            return x * x

        gradient, evaluations = central_gradient(function, [0.0], step=1.0)
        self.assertEqual(gradient, (1.0,))
        self.assertEqual(evaluations, 4)

    def test_backward_second_order_when_upper_side_fails(self) -> None:
        """Central gradient at ``0`` with the right side outside the domain is ``1``."""
        gradient, evaluations = central_gradient(
            _square_plus_line_on_left, [0.0], step=1.0
        )
        self.assertEqual(gradient, (1.0,))
        self.assertEqual(evaluations, 4)

    def test_forward_gradient_falls_back_to_the_left(self) -> None:
        """The forward quotient fails at ``x + h`` and uses ``x - h`` and ``x - 2h``."""
        gradient, _ = forward_gradient(_square_plus_line_on_left, [0.0], step=1.0)
        self.assertEqual(gradient, (1.0,))

    def test_forward_gradient_needs_the_centre_value(self) -> None:
        """``1 / x`` raises at ``0``, which the forward quotient needs."""

        def function(point: tuple[float, ...]) -> float:
            return 1.0 / point[0]

        with self.assertRaisesRegex(ValueError, "not finite at the evaluation point"):
            forward_gradient(function, [0.0], step=1.0)


class VectorOutputLength(unittest.TestCase):
    """A vector function must keep its output length."""

    def test_central_jacobian_length_change(self) -> None:
        """Two components to the right of the point, one to the left."""

        def function(point: tuple[float, ...]) -> tuple[float, ...]:
            (x,) = point
            return (x, x) if x > 1.0 else (x,)

        with self.assertRaisesRegex(ValueError, "changed output length"):
            central_jacobian(function, [1.0], step=0.5)

    def test_checked_jacobian_length_change(self) -> None:
        """The checked Jacobian names the same refusal."""

        def function(point: tuple[float, ...]) -> tuple[float, ...]:
            (x,) = point
            return (x, x) if x != 1.0 else (x,)

        with self.assertRaisesRegex(ValueError, "changed its output length"):
            checked_central_jacobian(function, [1.0])

    def test_max_levels_must_be_an_integer(self) -> None:
        """A float or ``bool`` level count is a ``TypeError``."""
        for bad in (3.5, True):
            with self.subTest(max_levels=bad):
                with self.assertRaisesRegex(TypeError, "max_levels must be an integer"):
                    checked_central_jacobian(
                        lambda p: (p[0],),
                        [1.0],
                        max_levels=bad,  # type: ignore[arg-type]
                    )


class ProbeThatCannotBeEvaluated(unittest.TestCase):
    """A failed probe confirms nothing, so the step keeps halving."""

    def test_probe_failure_forces_more_levels(self) -> None:
        """``x**2`` at ``1``: the exact derivative ``2`` is kept either way.

        The central quotient of a quadratic is exact up to rounding, at most
        ``eps * 4 / h`` with ``h`` near ``1e-6``, below ``1e-9``.
        """
        seen: list[float] = []

        def record(point: tuple[float, ...]) -> tuple[float]:
            seen.append(point[0])
            return (point[0] ** 2,)

        clean = checked_central_jacobian(record, [1.0])
        probe_points = {seen[-1], seen[-2]}

        def blind(point: tuple[float, ...]) -> tuple[float]:
            if point[0] in probe_points:
                raise ValueError("outside the domain")
            return (point[0] ** 2,)

        result = checked_central_jacobian(blind, [1.0])
        self.assertAlmostEqual(clean.jacobian[0][0], 2.0, delta=1e-9)
        self.assertAlmostEqual(result.jacobian[0][0], 2.0, delta=1e-9)
        self.assertTrue(math.isfinite(result.error_estimate[0][0]))
        self.assertGreater(result.evaluations, clean.evaluations)


_H0 = 2.220446049250313e-16 ** (1.0 / 3.0)


def _narrow_ripple(width_exponent: int, domain: float | None = None):
    """Return ``x**2 + 1e-3 sin(pi (x - 1) / w)`` with ``w = h0 2**-width_exponent``.

    ``h0`` is the first step of the checked Jacobian at ``x = 1``. For large
    ``width_exponent`` the ripple is narrower than every step the routine
    tries, so no difference formula can resolve it. When ``domain`` is given
    the function raises ``ValueError`` farther than ``domain`` from ``1``.
    """
    width = _H0 * 2.0**-width_exponent

    def function(point: tuple[float, ...]) -> tuple[float]:
        x = point[0]
        if domain is not None and abs(x - 1.0) > domain:
            raise ValueError("outside the domain")
        return (x * x + 1e-3 * math.sin(math.pi * (x - 1.0) / width),)

    return function


class FeatureNarrowerThanEveryStep(unittest.TestCase):
    """A ripple narrower than all steps is never certified as a plateau.

    The ripple has period ``2 w`` with ``w`` below the finest step, so the
    quotients carry its slope only through rounding of the step. The true
    derivative is ``2 + 1e-3 pi / w``, about ``1.4e14`` here, and no quotient
    reaches it.
    """

    def test_probe_disagreement_is_not_certified(self) -> None:
        """Every probe at ``0.37 h`` disagrees: three probes end in ``no_plateau``."""
        result = checked_central_jacobian(_narrow_ripple(38), [1.0])
        self.assertEqual(result.status, (("no_plateau",),))
        self.assertFalse(result.verified)
        self.assertGreater(result.error_estimate[0][0], 0.0)

    def test_step_runs_out_before_a_probe_can_confirm(self) -> None:
        """Seven early domain failures use up the halvings; the step reaches rounding.

        The function is only defined within ``1.5 h0 / 128`` of the point, so
        the first seven steps fail and the halving that remains hits the
        spacing of floating-point numbers at ``1`` before ``max_levels``
        levels are formed.
        """
        function = _narrow_ripple(38, domain=1.5 * _H0 * 2.0**-7)
        result = checked_central_jacobian(function, [1.0], max_levels=29)
        self.assertEqual(result.status, (("no_plateau",),))
        self.assertFalse(result.verified)
        self.assertGreater(result.steps[0][0], 0.0)

    def test_step_collapses_while_levels_are_still_being_formed(self) -> None:
        """With 30 levels allowed the step collapses on the 30th halving.

        After seven failures the level steps are ``h0 2**-7`` down to
        ``h0 2**-35``; the next, ``h0 2**-36`` is about ``0.4`` spacings of
        floating-point numbers at ``1``, so ``1 + h`` equals ``1``.
        """
        function = _narrow_ripple(38, domain=1.5 * _H0 * 2.0**-7)
        result = checked_central_jacobian(function, [1.0], max_levels=30)
        self.assertEqual(result.status, (("no_plateau",),))
        self.assertFalse(result.verified)

    def test_step_cannot_shrink_below_the_spacing_of_the_point(self) -> None:
        """Failing on both sides eight times leaves no two usable steps."""
        function = _narrow_ripple(0, domain=1e-30)
        with self.assertRaisesRegex(ValueError, "no two usable central steps"):
            checked_central_jacobian(function, [1.0])


if __name__ == "__main__":
    unittest.main()
