"""Guard branches of Brent's root finder and the feasibility restoration.

Expected values are hand derivations:

* ``x**3 - 2`` has the root ``2**(1/3)``, about ``1.2599``; two iterations of
  Brent's method on ``[0, 5]`` cannot reach the tolerance ``1e-12``;
* a restoration phase whose residual never decreases is damped by ``10`` per
  rejected trial from ``1e-3``, so it gives up after ``15`` or ``16``
  rejections (``1e-3 * 10**15`` equals ``1e12`` up to rounding, which decides
  whether the fifteenth already exceeds the limit).
"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    FeasibilityFilter,
    brent_root,
    restore_feasibility,
)
from uncertis.numerics.optimize.constrained.filter_line_search import FilterOptions


class BrentIterationBudget(unittest.TestCase):
    """An exhausted iteration budget is reported, not hidden."""

    def test_two_iterations_do_not_converge(self) -> None:
        """``x**3 = 2`` on ``[0, 5]`` after two iterations is not a root."""
        result = brent_root(lambda x: x**3 - 2.0, 0.0, 5.0, max_iterations=2)
        self.assertFalse(result.converged)
        self.assertEqual(result.iterations, 2)
        self.assertGreater(abs(result.value), 1e-6)
        self.assertGreater(abs(result.root - 2.0 ** (1.0 / 3.0)), 1e-6)

    def test_enough_iterations_do_converge(self) -> None:
        """The same call with the default budget reaches ``2**(1/3)``."""
        result = brent_root(lambda x: x**3 - 2.0, 0.0, 5.0)
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.root, 2.0 ** (1.0 / 3.0), delta=1e-11)


class FilterStart(unittest.TestCase):
    """The filter refuses a start violation that is not a number."""

    def test_negative_start_violation(self) -> None:
        """``theta_start = -1`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "theta_start must be finite"):
            FeasibilityFilter(FilterOptions(), -1.0)

    def test_nan_start_violation(self) -> None:
        """``theta_start = nan`` is refused by name."""
        with self.assertRaisesRegex(ValueError, "theta_start must be finite"):
            FeasibilityFilter(FilterOptions(), math.nan)


class RestorationExits(unittest.TestCase):
    """The restoration phase ends with a reason when it cannot continue."""

    def test_no_row_left_but_exit_test_fails(self) -> None:
        """No violated row and a failing exit test: no step, no success."""
        outcome = restore_feasibility(lambda _x: ([], []), [1.0], lambda _x: False)
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.steps, 0)
        self.assertEqual(outcome.x, (1.0,))
        self.assertIn("no violated row is left", outcome.reason)

    def test_residual_that_never_decreases_exhausts_the_damping(self) -> None:
        """A constant residual rejects every trial until ``d > 1e12``."""
        outcome = restore_feasibility(
            lambda _x: ([1.0], [(1.0,)]), [0.0], lambda _x: False
        )
        self.assertFalse(outcome.success)
        self.assertFalse(outcome.stationary)
        self.assertEqual(outcome.steps, 0)
        self.assertIn(outcome.rejected, (15, 16))
        self.assertIn("damping grew beyond 1e12", outcome.reason)
        self.assertEqual(outcome.violation_end, outcome.violation_start)

    def test_unsolvable_system_exhausts_the_damping(self) -> None:
        """A Jacobian with a nan entry cannot be factorised at any damping."""
        outcome = restore_feasibility(
            lambda _x: ([1.0], [(math.nan,)]), [0.0], lambda _x: False
        )
        self.assertFalse(outcome.success)
        self.assertEqual(outcome.steps, 0)
        self.assertIn("damping grew beyond 1e12", outcome.reason)


if __name__ == "__main__":
    unittest.main()
