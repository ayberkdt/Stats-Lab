"""A stated rounding error of the objective in ``minimize_bfgs``.

The test objective is a convex quadratic rounded to a multiple of a step
``d``: ``f(x) = d round(q(x)/d)`` with ``q(x) = (x - c)' A (x - c) / 2``.
It is evaluated with additions, multiplications and ``floor`` only, so it is
the same on every platform, and it has a rounding error of exactly ``d/2``
that the optimizer cannot know. The gradient passed in is the exact gradient
of ``q``. Near the minimiser the line search finds no decrease, and the run
stalls with a gradient far above the tolerance.

If ``f(x) <= f(c) + d`` then ``q(x) <= 3 d / 2``, hence
``|x - c| <= sqrt(3 d / lambda_min(A))``; that is the bound used for the
accepted points.
"""

from __future__ import annotations

import math
import unittest
from unittest import mock

from uncertis.numerics.optimize import minimize_bfgs
from uncertis.uq.surrogates import gaussian_process as gp_module
from uncertis.uq.surrogates.gaussian_process import (
    GaussianProcessRegularization,
    fit_gaussian_process,
)

_A = ((3.0, 1.0), (1.0, 2.0))
_CENTRE = (0.5, -0.25)
_SMALLEST_EIGENVALUE = 0.5 * (5.0 - math.sqrt(5.0))
_STARTS = ((2.0, 1.0), (-1.5, 3.0), (10.0, -7.0))
_STEPS = (1e-6, 1e-8, 1e-10)


def _quadratic(x: tuple[float, ...]) -> float:
    """Return ``(x - c)' A (x - c) / 2``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. No equation is evaluated.

    """
    u, v = x[0] - _CENTRE[0], x[1] - _CENTRE[1]
    return 0.5 * (_A[0][0] * u * u + 2.0 * _A[0][1] * u * v + _A[1][1] * v * v)


def _gradient(x: tuple[float, ...]) -> list[float]:
    """Return ``A (x - c)``, the gradient of the quadratic before rounding.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. No equation is evaluated.

    """
    u, v = x[0] - _CENTRE[0], x[1] - _CENTRE[1]
    return [_A[0][0] * u + _A[0][1] * v, _A[1][0] * u + _A[1][1] * v]


def _rounded(step: float):
    """Return the quadratic rounded to a multiple of ``step``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is evaluated.

    """
    return lambda x: math.floor(_quadratic(x) / step + 0.5) * step


class StatedObjectiveNoiseTests(unittest.TestCase):
    """What the statement changes, and what it does not."""

    def test_stalled_run_is_not_converged_without_the_statement(self) -> None:
        """The optimizer alone reports the stall as a failure."""
        for step in _STEPS:
            for start in _STARTS:
                with self.subTest(step=step, start=start):
                    result = minimize_bfgs(
                        _rounded(step),
                        start,
                        gradient=_gradient,
                        gradient_tolerance=1e-10,
                    )
                    self.assertFalse(result.converged, result.message)
                    self.assertGreater(result.gradient_norm, 1e-10)

    def test_statement_accepts_the_stall_and_changes_no_iterate(self) -> None:
        """With the step stated, the same point is returned as converged."""
        for step in _STEPS:
            for start in _STARTS:
                with self.subTest(step=step, start=start):
                    plain = minimize_bfgs(
                        _rounded(step),
                        start,
                        gradient=_gradient,
                        gradient_tolerance=1e-10,
                    )
                    stated = minimize_bfgs(
                        _rounded(step),
                        start,
                        gradient=_gradient,
                        gradient_tolerance=1e-10,
                        objective_noise=step,
                    )
                    self.assertTrue(stated.converged, stated.message)
                    self.assertIn("stated", stated.message)
                    self.assertEqual(stated.x, plain.x)
                    self.assertEqual(stated.value, plain.value)
                    self.assertEqual(stated.iterations, plain.iterations)
                    self.assertEqual(stated.evaluations, plain.evaluations)
                    distance = math.hypot(
                        stated.x[0] - _CENTRE[0], stated.x[1] - _CENTRE[1]
                    )
                    self.assertLessEqual(
                        distance, math.sqrt(3.0 * step / _SMALLEST_EIGENVALUE)
                    )

    def test_function_form_receives_the_point_and_its_value(self) -> None:
        """A function of the point and the value gives the same result."""
        step = 1e-8
        seen: list[tuple[tuple[float, ...], float]] = []

        def noise(x: tuple[float, ...], value: float) -> float:
            """Record the call and return the step.

            References:
                [REF-NOCEDAL-WRIGHT-2006, Section 8.1]. No equation is
                evaluated.

            """
            seen.append((tuple(x), value))
            return step

        constant = minimize_bfgs(
            _rounded(step),
            _STARTS[0],
            gradient=_gradient,
            gradient_tolerance=1e-10,
            objective_noise=step,
        )
        result = minimize_bfgs(
            _rounded(step),
            _STARTS[0],
            gradient=_gradient,
            gradient_tolerance=1e-10,
            objective_noise=noise,
        )
        self.assertEqual(result, constant)
        self.assertEqual(seen, [(tuple(result.x), result.value)])

    def test_smaller_statement_than_the_predicted_decrease_is_refused(self) -> None:
        """A stated error below the predicted decrease certifies nothing."""
        step = 1e-6
        result = minimize_bfgs(
            _rounded(step),
            _STARTS[0],
            gradient=_gradient,
            gradient_tolerance=1e-10,
            objective_noise=1e-12,
        )
        self.assertFalse(result.converged, result.message)

    def test_smooth_run_is_untouched(self) -> None:
        """An objective that reaches the gradient tolerance ignores it."""
        plain = minimize_bfgs(_quadratic, _STARTS[1], gradient=_gradient)
        stated = minimize_bfgs(
            _quadratic, _STARTS[1], gradient=_gradient, objective_noise=1.0
        )
        self.assertTrue(plain.converged)
        self.assertEqual(stated, plain)

    def test_objective_unbounded_below_is_still_refused(self) -> None:
        """No stated error makes a run without curvature information converge."""
        cases = (
            (lambda x: x[0], [0.0], lambda x: [1.0]),
            (lambda x: -(x[0] ** 2), [1.0], lambda x: [-2.0 * x[0]]),
            (lambda x: x[0] + 2.0 * x[1], [0.0, 0.0], None),
        )
        for index, (function, start, gradient) in enumerate(cases):
            with self.subTest(case=index):
                result = minimize_bfgs(
                    function, start, gradient=gradient, objective_noise=1e300
                )
                self.assertFalse(result.converged, result.message)

    def test_stall_on_the_first_search_is_not_accepted(self) -> None:
        """A run whose first line search finds no decrease is not certified.

        From a start within the rounding step of the minimiser the rounded
        objective does not decrease along the first search direction. The
        decrease that the unit model predicts there, ``|g|^2 / 2``, is below
        the stated error, but that model has seen no curvature and its
        prediction has no scale: the statement is read only after an update.
        """
        for step, offset in ((1e-6, 3e-4), (1e-8, 3e-5), (1e-10, 3e-6)):
            start = (_CENTRE[0] + offset, _CENTRE[1])
            with self.subTest(step=step):
                predicted = 0.5 * math.fsum(g * g for g in _gradient(start))
                self.assertLess(predicted, step)
                result = minimize_bfgs(
                    _rounded(step),
                    start,
                    gradient=_gradient,
                    gradient_tolerance=1e-10,
                    objective_noise=step,
                )
                self.assertFalse(result.converged, result.message)
                self.assertEqual(result.iterations, 0)
                self.assertIn("line search could not decrease", result.message)

    def test_invalid_statements(self) -> None:
        """A negative or non-finite error is an error of the caller."""
        for bad in (-1.0, math.inf, math.nan):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    minimize_bfgs(
                        _quadratic, [1.0, 1.0], gradient=_gradient, objective_noise=bad
                    )
                with self.assertRaises(ValueError):
                    minimize_bfgs(
                        _rounded(1e-8),
                        _STARTS[0],
                        gradient=_gradient,
                        gradient_tolerance=1e-10,
                        objective_noise=lambda x, value, bad=bad: bad,
                    )

    def test_stated_error_is_accepted_when_the_line_search_ends(self) -> None:
        """A large stated error accepts a linear objective after a curvature update.

        ``x + 2 y`` from ``(1e15, 1e15)`` reaches the step tolerance after one
        update of the model; the decrease it predicts is below the stated
        error, which is the caller's statement and is not checked.
        """
        result = minimize_bfgs(
            lambda x: x[0] + 2.0 * x[1], [1e15, 1e15], objective_noise=1e300
        )
        self.assertTrue(result.converged, result.message)
        self.assertIn("stated rounding error", result.message)


class GaussianProcessStatesItsNoiseTests(unittest.TestCase):
    """The regularized fit passes its rounding noise to the optimizer."""

    @staticmethod
    def _noise_arguments(regularization):
        """Return the ``objective_noise`` arguments of every optimizer call."""
        points = [(0.1 * k,) for k in range(12)]
        values = [math.sin(3.0 * p[0]) for p in points]
        seen = []

        def spy(*args, **kwargs):
            """Record the keyword and delegate to the optimizer."""
            seen.append(kwargs.get("objective_noise"))
            return minimize_bfgs(*args, **kwargs)

        with mock.patch.object(gp_module, "minimize_bfgs", spy):
            fit_gaussian_process(points, values, seed=1, regularization=regularization)
        return seen

    def test_regularized_fit_states_the_noise(self) -> None:
        """Every optimizer run of the regularized fit receives a noise function."""
        seen = self._noise_arguments(GaussianProcessRegularization())
        self.assertTrue(seen)
        self.assertTrue(all(callable(entry) for entry in seen))

    def test_unregularized_fit_states_nothing(self) -> None:
        """Without regularization the condition number is unbounded: no statement."""
        seen = self._noise_arguments(None)
        self.assertTrue(seen)
        self.assertTrue(all(entry is None for entry in seen))


if __name__ == "__main__":
    unittest.main()
