"""Guard branches of the Levenberg-Marquardt solver and its covariance helper.

Each case has a closed-form answer: linear residuals ``x - a`` have the least
squares point at the mean of the shifts; ``r = sqrt(1 - x)`` decreases to the
boundary ``x = 1`` of its domain and has no stationary point; residuals that
depend on the parameters only through their sum have a line of minimizers.
Where a stop is reported as not converged the test checks the flag and the
words of the message that name the reason.

The rounding-level noise used below is an integer hash of the bit pattern of
``x`` scaled to about 1e-15, built from integer and IEEE arithmetic only, so it
is the same on every platform.

References:
    [REF-MORE-1978] for the trust-region iteration, [EQ-OPT-LM-001],
    [EQ-OPT-LM-002] and [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

"""

from __future__ import annotations

import math
import struct
import unittest

from uncertis.numerics.optimize import gauss_newton_covariance, least_squares


def _noise(value: float) -> float:
    """Return a deterministic pseudo-random number in ``[-1, 1]`` from ``value``."""
    bits = struct.unpack("<Q", struct.pack("<d", value))[0]
    mixed = (bits * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    mixed ^= mixed >> 29
    return (mixed & 0xFFFFF) / 0xFFFFF * 2.0 - 1.0


class ArgumentRefusalTests(unittest.TestCase):
    """Inputs the solver refuses before any iteration."""

    def test_empty_start(self) -> None:
        """A problem without parameters is refused."""
        with self.assertRaisesRegex(ValueError, "x0 must be non-empty"):
            least_squares(lambda x: (1.0,), [])

    def test_tolerance_outside_the_open_unit_interval(self) -> None:
        """A tolerance of 1.5 is not a relative tolerance."""
        with self.assertRaisesRegex(ValueError, "strictly between zero and one"):
            least_squares(lambda x: (x[0],), [1.0], tolerance=1.5)

    def test_fewer_residuals_than_parameters(self) -> None:
        """One residual cannot determine two parameters."""
        with self.assertRaisesRegex(ValueError, "at least as many residuals"):
            least_squares(lambda x: (x[0],), [1.0, 2.0])


class StopRuleTests(unittest.TestCase):
    """Convergence messages with a closed-form reference."""

    def test_exactly_orthogonal_start(self) -> None:
        """``r = (x - 1, x + 1)`` at ``x = 0`` is ``(-1, 1)``, orthogonal to ``J``.

        The Jacobian column is ``(1, 1)``, the product with ``r`` is exactly
        zero, and the least-squares point is ``0``: the solver stops at once.
        """
        result = least_squares(lambda x: (x[0] - 1.0, x[0] + 1.0), [0.0])
        self.assertTrue(result.converged)
        self.assertEqual(result.x, (0.0,))
        self.assertIn("orthogonal", result.message)
        self.assertEqual(result.iterations, 0)

    def test_minimum_on_a_domain_boundary_is_not_a_minimum(self) -> None:
        """``r = sqrt(1 - x)`` has ``f = (1 - x)/2``, decreasing up to ``x = 1``.

        There is no stationary point: the gradient is ``-1/2`` everywhere. The
        iterates approach the boundary and the residual cannot be evaluated
        beyond it; the solver must not call the stalled point a minimum.
        """
        result = least_squares(lambda x: (math.sqrt(1.0 - x[0]),), [0.0])
        self.assertFalse(result.converged)
        self.assertIn("not orthogonal", result.message)
        self.assertGreater(result.x[0], 0.9999)
        self.assertLessEqual(result.x[0], 1.0)

    def test_tolerance_below_rounding_certifies_nothing(self) -> None:
        """A noisy residual at the exact minimum 0 is not certified at 1e-40.

        ``r = (x - 1 + e, x + 1, x + e')`` with rounding-level noise ``e`` has
        the least-squares point ``0`` to about 1e-16. The solver stops there at
        the start, but with a tolerance of 1e-40 the cosine bound ``1e-20`` is
        below what rounding noise allows, so the result is reported as not
        converged. At ``x = 0`` there is no unit-in-the-last-place shift to
        measure the noise with, so it is taken as zero.
        """
        amp = 2.5781742992677087e-16
        result = least_squares(
            lambda x: (
                x[0] - 1.0 + amp * _noise(x[0]),
                x[0] + 1.0,
                x[0] + amp * _noise(x[0] + 1.0),
            ),
            [0.0],
            tolerance=1e-40,
        )
        self.assertEqual(result.x, (0.0,))
        self.assertFalse(result.converged)
        self.assertIn("not orthogonal", result.message)

    def test_tolerance_that_rounding_can_meet(self) -> None:
        """At tolerance 1e-20 the solver stops at rounding level.

        ``r = (x0 - 1, x1 + 2, x0 + x1 + 3)`` has the normal equations
        ``2 x0 + x1 = -2`` and ``x0 + 2 x1 = -5`` with the solution
        ``(1/3, -8/3)``. The accepted cosine is ``10 sqrt(1e-20) = 1e-9``,
        which bounds the error of the point by about
        ``1e-9 ||r|| / sigma_min^2``, below 1e-7.
        """
        result = least_squares(
            lambda x: (x[0] - 1.0, x[1] + 2.0, x[0] + x[1] + 3.0),
            [10.0, 5.0],
            tolerance=1e-20,
        )
        self.assertTrue(result.converged)
        self.assertIn("rounding level", result.message)
        self.assertAlmostEqual(result.x[0], 1.0 / 3.0, delta=1e-7)
        self.assertAlmostEqual(result.x[1], -8.0 / 3.0, delta=1e-7)

    def test_trust_radius_at_rounding_level_of_x(self) -> None:
        """Noise of 4e-15 in ``r = (x + 3/2, x + 1, x/2)`` stops on the radius.

        Normal equation: ``(x + 3/2) + (x + 1) + x/4 = 0``, so ``x = -10/9``.
        The noise keeps the reduction from ever being exactly zero; the
        radius shrinks to the rounding level of ``x`` and the solver stops
        there. The point is within 1e-8 of ``-10/9`` (the noise is 4e-15, the
        curvature is 2.25).
        """
        amp = 3.6942664891467805e-15
        result = least_squares(
            lambda x: (
                x[0] + 1.5 + amp * _noise(x[0]),
                x[0] + 1.0,
                0.5 * x[0] + amp * _noise(x[0] + 1.0),
            ),
            [7.5],
            tolerance=1e-20,
        )
        self.assertIn("trust radius at rounding level", result.message)
        self.assertAlmostEqual(result.x[0], -10.0 / 9.0, delta=1e-8)

    def test_dependent_columns_still_reach_the_minimum_value(self) -> None:
        """``r = (s - 1, s - 3)`` with ``s = x0 + x1`` is minimal on ``s = 2``.

        Both columns equal ``(1, 1)``, so the Jacobian is rank deficient and
        the minimizer is a line. The solver must reach a point of that line.
        The relative reduction test stops the run when the cost changes by less
        than the tolerance, which allows an error of order
        ``sqrt(tolerance)`` in ``s``; 1e-6 is a safe bound for the default
        tolerance 1e-10.
        """
        result = least_squares(
            lambda x: (x[0] + x[1] - 1.0, x[0] + x[1] - 3.0), [0.0, 0.0]
        )
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.x[0] + result.x[1], 2.0, delta=1e-6)


class CovarianceGuardTests(unittest.TestCase):
    """Refusals of ``gauss_newton_covariance``."""

    def test_exact_fit_has_no_variance_estimate(self) -> None:
        """Two residuals for two parameters give ``m - n = 0`` degrees of freedom."""
        result = least_squares(lambda x: (x[0] - 1.0, x[1] - 2.0), [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "more residuals than parameters"):
            gauss_newton_covariance(result)

    def test_known_variance_must_be_positive(self) -> None:
        """A zero noise variance would give a zero covariance, not an estimate."""
        result = least_squares(lambda x: (x[0] - 1.0, x[0] - 2.0, x[0] - 4.0), [0.0])
        with self.assertRaisesRegex(ValueError, "noise_variance must be positive"):
            gauss_newton_covariance(result, noise_variance=0.0)


if __name__ == "__main__":
    unittest.main()
