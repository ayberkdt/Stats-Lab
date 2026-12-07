"""Guard branches of the unconstrained minimizers must refuse or flag, not guess.

Covers ``bounds``, ``box_projected``, ``bfgs``, ``lbfgs``, ``multistart``,
``nelder_mead`` and the Steihaug/Newton-CG ``trust_region`` of
``uncertis.numerics.optimize.unconstrained``. Expected values come from:

* closed forms of the objectives used (a quadratic ``(x - 0.7)^2``, the linear
  ``f = x_2`` on a half line, the ramp ``-x`` with a jump);
* exact values of the documented formulas of the reparametrization
  ``x = u + 1 - sqrt(z^2 + 1)`` (derivative ``-z / sqrt(z^2 + 1)``) and of the
  projected-gradient residual;
* hand derivations in the docstring for the interpolation and curvature
  repair helpers.

A run that cannot certify its answer must say ``converged=False`` and give the
reason in the message; the tests check the flag, a message fragment and that
the returned point is the last safe iterate, not a claimed solution.

References:
    [REF-NOCEDAL-WRIGHT-2006], [REF-JAMES-ROOS-1975], [REF-STEIHAUG-1983],
    [REF-NELDER-MEAD-1965].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    minimize_bfgs,
    minimize_lbfgs,
    minimize_nelder_mead,
    multi_start,
    steihaug_cg,
    trust_region_newton_cg,
)
from uncertis.numerics.optimize.unconstrained.bfgs import _interpolate
from uncertis.numerics.optimize.unconstrained.bounds import BoxTransform
from uncertis.numerics.optimize.unconstrained.box_projected import (
    box_kkt_report,
    minimize_box_projected,
    projected_gradient_residual,
)
from uncertis.numerics.optimize.unconstrained.lbfgs import _safeguarded_pair


def _square(point: tuple[float, ...]) -> float:
    """Return ``x^2`` of the first coordinate.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. Closed form.

    """
    return point[0] ** 2


def _square_gradient(point: tuple[float, ...]) -> tuple[float, ...]:
    """Return the gradient ``2 x`` of :func:`_square`.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. Closed form.

    """
    return (2.0 * point[0],)


class BoxTransformGuardTests(unittest.TestCase):
    """Malformed bounds are refused with the reason named."""

    def test_wrong_number_of_pairs(self) -> None:
        """One pair per coordinate is required."""
        with self.assertRaisesRegex(ValueError, "one \\(low, high\\) pair"):
            BoxTransform.from_bounds([(0.0, 1.0)], 2)

    def test_pair_of_wrong_length(self) -> None:
        """A triple in place of a pair is refused."""
        with self.assertRaisesRegex(ValueError, "must be a \\(low, high\\) pair"):
            BoxTransform.from_bounds([(0.0, 1.0), (0.0, 1.0, 2.0)], 2)

    def test_nan_and_infinite_lower_bounds(self) -> None:
        """A NaN bound or a lower bound of ``+inf`` names the coordinate."""
        for pair in ((math.nan, 1.0), (0.0, math.nan), (math.inf, None)):
            with self.subTest(pair=pair):
                with self.assertRaisesRegex(
                    ValueError, "invalid bound for coordinate 0"
                ):
                    BoxTransform.from_bounds([pair], 1)

    def test_upper_only_derivative(self) -> None:
        """The upper-bound map has derivative ``-z / sqrt(z^2 + 1)``.

        For ``x = u + 1 - sqrt(z^2 + 1)`` the derivative at ``z = 3`` is
        ``-3 / sqrt(10)``; a central difference of the map, whose error is
        ``O(h^2) = 1e-12`` for ``h = 1e-6``, agrees to 1e-8.

        """
        transform = BoxTransform.from_bounds([(None, 2.0)], 1)
        derivative = transform.derivative((3.0,))[0]
        self.assertAlmostEqual(derivative, -3.0 / math.sqrt(10.0), delta=1e-15)
        h = 1e-6
        numeric = (
            transform.to_outer((3.0 + h,))[0] - transform.to_outer((3.0 - h,))[0]
        ) / (2.0 * h)
        self.assertAlmostEqual(derivative, numeric, delta=1e-8)


class BoxProjectedGuardTests(unittest.TestCase):
    """The projected-gradient method and its KKT report at their guards."""

    def test_scalar_nan_bound_is_refused(self) -> None:
        """A NaN scalar bound is refused, not treated as no bound."""
        with self.assertRaisesRegex(ValueError, "lower must not be NaN"):
            projected_gradient_residual([0.0], [1.0], math.nan, None)

    def test_sequence_nan_bound_is_refused(self) -> None:
        """A NaN entry in a per-coordinate bound is refused."""
        with self.assertRaisesRegex(ValueError, "lower must not be NaN"):
            projected_gradient_residual([0.0, 0.0], [1.0, 1.0], [math.nan, 0.0], None)

    def test_none_entry_means_no_bound(self) -> None:
        """A ``None`` entry is a missing bound.

        With ``x = (0, 0)``, ``g = (1, 1)`` and lower bounds ``(None, 0)``:
        coordinate 0 is free, so the residual is ``g_0 = 1``; coordinate 1
        has ``x - g = -1 <= 0``, so it is ``(x_1 - 0) / 1 = 0``.

        """
        residual = projected_gradient_residual(
            [0.0, 0.0], [1.0, 1.0], [None, 0.0], None
        )
        self.assertEqual(residual, (1.0, 0.0))

    def test_report_gradient_length(self) -> None:
        """A gradient of the wrong length is refused by the KKT report."""
        with self.assertRaisesRegex(ValueError, "gradient length"):
            box_kkt_report([0.0], [1.0, 2.0], None, None)

    def test_report_negative_tolerance(self) -> None:
        """Negative tolerances are refused by the KKT report."""
        for tolerance, bound_tolerance in ((-1.0, 0.0), (1e-8, -1.0)):
            with self.subTest(tolerance=tolerance, bound_tolerance=bound_tolerance):
                with self.assertRaisesRegex(ValueError, "non-negative"):
                    box_kkt_report(
                        [0.0],
                        [1.0],
                        None,
                        None,
                        tolerance=tolerance,
                        bound_tolerance=bound_tolerance,
                    )

    def test_report_on_a_box_narrower_than_the_bound_tolerance(self) -> None:
        """Both bounds within tolerance give a multiplier on the side hit.

        The box ``[-1e-3, 1e-3]`` with ``bound_tolerance = 1`` counts the
        point ``x = 0`` as on both bounds. By the documented rule the gradient
        ``g = 1`` pointing into the box gives the lower multiplier
        ``max(g, 0) = 1`` and the upper one ``max(-g, 0) = 0``; ``g = -1``
        gives the opposite. No coordinate is free.

        """
        for gradient, lam, mu in ((1.0, 1.0, 0.0), (-1.0, 0.0, 1.0)):
            with self.subTest(gradient=gradient):
                report = box_kkt_report(
                    [0.0], [gradient], -1e-3, 1e-3, bound_tolerance=1.0
                )
                self.assertEqual(report.lower_multipliers, (lam,))
                self.assertEqual(report.upper_multipliers, (mu,))
                self.assertEqual(report.at_lower, (0,))
                self.assertEqual(report.at_upper, (0,))
                self.assertEqual(report.free, ())

    def test_run_refusals(self) -> None:
        """Every malformed run argument is refused with its reason."""

        def objective(point: tuple[float, ...]) -> float:
            """Return ``x_2``; closed form."""
            return point[1]

        def gradient(point: tuple[float, ...]) -> tuple[float, ...]:
            """Return the gradient ``(0, 1)`` of :func:`objective`."""
            return (0.0, 1.0)

        start = [0.3, 1.0]
        cases = (
            (
                ValueError,
                "x0 must be non-empty",
                lambda: minimize_box_projected(objective, gradient, [], None, None),
            ),
            (
                TypeError,
                "memory must be an integer",
                lambda: minimize_box_projected(
                    objective, gradient, start, None, None, memory=1.5
                ),
            ),  # type: ignore[arg-type]
            (
                ValueError,
                "positive integer",
                lambda: minimize_box_projected(
                    objective, gradient, start, None, None, max_function_evaluations=0
                ),
            ),
            (
                ValueError,
                "positive integer",
                lambda: minimize_box_projected(
                    objective,
                    gradient,
                    start,
                    None,
                    None,
                    max_function_evaluations=True,
                ),
            ),
            (
                ValueError,
                "gradient_tolerance must be non-negative",
                lambda: minimize_box_projected(
                    objective, gradient, start, None, None, gradient_tolerance=-1.0
                ),
            ),
            (
                TypeError,
                "must return a real number",
                lambda: minimize_box_projected(
                    lambda p: True, gradient, start, None, None
                ),
            ),
            (
                ValueError,
                "gradient length",
                lambda: minimize_box_projected(
                    objective, lambda p: (1.0,), start, None, None
                ),
            ),
            (
                ValueError,
                "not finite at the starting point",
                lambda: minimize_box_projected(
                    lambda p: math.nan, gradient, start, None, None
                ),
            ),
        )
        for error, fragment, call in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(error, fragment):
                    call()

    def test_free_coordinate_with_zero_gradient_takes_no_subspace_step(self) -> None:
        """A free coordinate with zero gradient gives no quasi-Newton step.

        ``f(x) = x_2`` on ``R x [0, inf)`` from ``(0.3, 1)``: the Cauchy step
        moves ``x_2`` to its bound 0 and nothing else; coordinate 1 is free
        with gradient 0, so the free-subspace slope is 0 and no subspace step
        is taken. The minimum value is 0 at any ``x_1``, here ``x_1 = 0.3``.

        """
        result = minimize_box_projected(
            lambda p: p[1], lambda p: (0.0, 1.0), [0.3, 1.0], [None, 0.0], None
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.x, (0.3, 0.0))
        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.subspace_steps, 0)
        self.assertTrue(result.kkt.satisfied)


class BfgsGuardTests(unittest.TestCase):
    """BFGS refusals, line-search failures and interpolation fallbacks."""

    def test_argument_refusals(self) -> None:
        """Malformed arguments are refused with the reason named."""
        cases = (
            (ValueError, "x0 must be non-empty", lambda: minimize_bfgs(_square, [])),
            (
                ValueError,
                "gradient_tolerance must be non-negative",
                lambda: minimize_bfgs(_square, [1.0], gradient_tolerance=-1.0),
            ),
            (
                ValueError,
                "step_tolerance must be non-negative",
                lambda: minimize_bfgs(_square, [1.0], step_tolerance=-1.0),
            ),
            (
                TypeError,
                "max_iterations must be an integer",
                lambda: minimize_bfgs(_square, [1.0], max_iterations=2.0),
            ),  # type: ignore[arg-type]
            (
                ValueError,
                "not finite at the starting point",
                lambda: minimize_bfgs(lambda p: math.nan, [1.0]),
            ),
            (
                TypeError,
                "must return a real number",
                lambda: minimize_bfgs(lambda p: True, [1.0]),
            ),
            (
                ValueError,
                "gradient length",
                lambda: minimize_bfgs(_square, [1.0], gradient=lambda p: (1.0, 2.0)),
            ),
        )
        for error, fragment, call in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(error, fragment):
                    call()

    def test_jump_after_a_ramp_is_not_converged(self) -> None:
        """A ramp that jumps up cannot be minimised: the run says so.

        ``f(x) = -x`` for ``x <= 1`` and ``10`` beyond, with the gradient of
        the ramp ``-1``, has no minimiser (the infimum of the left branch,
        ``-1``, is attained at ``x = 1``, but the gradient there is not zero
        and every step to the right is uphill). The line search accepts
        ``x = 1`` and then cannot decrease further; the result keeps that
        point with ``converged=False``.

        """

        def ramp(point: tuple[float, ...]) -> float:
            """Return ``-x`` for ``x <= 1`` and ``10`` beyond."""
            return -point[0] if point[0] <= 1.0 else 10.0

        result = minimize_bfgs(ramp, [0.0], gradient=lambda p: (-1.0,))
        self.assertFalse(result.converged)
        self.assertIn("line search could not decrease", result.message)
        self.assertEqual(result.x, (1.0,))
        self.assertEqual(result.value, -1.0)

    def test_undefined_gradient_region_stops_the_run(self) -> None:
        """A gradient that fails inside the line search shortens, then stops.

        ``f = x^2`` with a gradient that is NaN for ``x < 1.5``: the line
        search cannot evaluate a slope there, so the run cannot reach the
        minimiser 0 and must not claim it. It ends not converged at a point
        that was evaluated with a finite gradient (``x >= 1.5``).

        """

        def gradient(point: tuple[float, ...]) -> tuple[float, ...]:
            """Return ``2 x``, NaN left of 1.5."""
            return (math.nan,) if point[0] < 1.5 else (2.0 * point[0],)

        result = minimize_bfgs(_square, [4.0], gradient=gradient)
        self.assertFalse(result.converged)
        self.assertGreaterEqual(result.x[0], 1.5)
        self.assertEqual(result.value, result.x[0] ** 2)

    def test_overflowing_difference_gradient_stops_the_run(self) -> None:
        """A central difference that overflows is not used as a slope.

        ``f = -x`` for ``x < 2.00001`` and ``1e307`` beyond. Near ``x = 2``
        the central difference spans the jump, ``(1e307 + 2) / (2 h)`` with
        ``h`` about 1e-5, which exceeds the largest double, so the gradient
        there is not finite. The run must not accept such a slope: it ends
        not converged on the ramp side of the jump with the ramp value.

        """

        def objective(point: tuple[float, ...]) -> float:
            """Return ``-x`` left of 2.00001 and ``1e307`` beyond."""
            return -point[0] if point[0] < 2.00001 else 1e307

        result = minimize_bfgs(objective, [0.0])
        self.assertFalse(result.converged)
        self.assertLess(result.x[0], 2.00001)
        self.assertEqual(result.value, -result.x[0])

    def test_raising_gradient_region_stops_the_run(self) -> None:
        """A gradient that raises ``ValueError`` inside the line search too.

        Same objective ``x^2``; the gradient raises for ``x < 1.5`` as a
        domain failure. The run must not converge to 0.

        """

        def gradient(point: tuple[float, ...]) -> tuple[float, ...]:
            """Return ``2 x``, raise left of 1.5."""
            if point[0] < 1.5:
                raise ValueError("outside the domain of the gradient")
            return (2.0 * point[0],)

        result = minimize_bfgs(_square, [4.0], gradient=gradient)
        self.assertFalse(result.converged)
        self.assertGreaterEqual(result.x[0], 1.5)

    def test_interpolation_falls_back_to_bisection(self) -> None:
        """Without a usable interpolant the trial is the midpoint.

        Three hand-built brackets on ``[0, 1]`` (midpoint 0.5):

        * cubic radicand ``d1^2 - s_l s_h < 0``: slopes ``1, 1`` with
          ``f(0) = 0`` and ``f(1) = 0.8`` give ``d1 = 2 - 3 * 0.8 = -0.4``
          and radicand ``0.16 - 1 < 0``;
        * cubic denominator zero: ``f(0) = f(1) = 0`` with slopes ``1`` and
          ``-1`` give ``d1 = 0``, ``d2 = 1`` and
          ``s_h - s_l + 2 d2 = 0``;
        * quadratic curvature not positive: ``f(0) = 0``, slope ``-1`` and
          ``f(1) = -5`` give curvature ``-5 - 0 + 1 = -4 <= 0``.

        """
        self.assertEqual(_interpolate(0.0, 0.0, 1.0, 1.0, 0.8, 1.0), 0.5)
        self.assertEqual(_interpolate(0.0, 0.0, 1.0, 1.0, 0.0, -1.0), 0.5)
        self.assertEqual(_interpolate(0.0, 0.0, -1.0, 1.0, -5.0, None), 0.5)


class LbfgsGuardTests(unittest.TestCase):
    """L-BFGS refusals and the curvature-repair guards."""

    def test_negative_iteration_limit(self) -> None:
        """A negative ``max_iterations`` is refused."""
        with self.assertRaisesRegex(ValueError, "max_iterations must be non-negative"):
            minimize_lbfgs(_square, _square_gradient, [1.0], max_iterations=-1)

    def test_boolean_objective(self) -> None:
        """A boolean objective value is a type error, not 0 or 1."""
        with self.assertRaisesRegex(TypeError, "must return a real number"):
            minimize_lbfgs(lambda p: True, _square_gradient, [1.0])

    def test_zero_step_has_no_pair(self) -> None:
        """A zero step stores no curvature pair, whatever the policy."""
        for policy in ("skip", "damp"):
            with self.subTest(policy=policy):
                self.assertIsNone(
                    _safeguarded_pair((0.0, 0.0), (1.0, 1.0), 1.0, policy)
                )

    def test_damping_is_skipped_when_theta_leaves_the_unit_interval(self) -> None:
        """Damping is refused when ``theta > 1``.

        With ``s = (1, 0)``, ``y = (1e-11, 1)``: ``s'y = 1e-11`` is below
        ``1e-10 ||s|| ||y||`` so the pair fails the plain test. With
        ``gamma = 9e10``: ``s'Bs = 1 / gamma = 1.11e-11``, the denominator
        ``s'Bs - s'y = 1.1e-12`` is positive and
        ``theta = 0.2 * 1.11e-11 / 1.1e-12 = 2.02 > 1``, so the pair is
        skipped rather than extrapolated.

        """
        self.assertIsNone(_safeguarded_pair((1.0, 0.0), (1e-11, 1.0), 9e10, "damp"))

    def test_damped_curvature_that_underflows_is_skipped(self) -> None:
        """A repaired pair whose curvature underflows to zero is skipped.

        ``s = (1.6e-162, 0)`` has ``s's = 4.94e-324`` (the smallest
        subnormal); with ``y = (-1, 0)`` and ``gamma = 1`` the repair has
        ``theta = 6.2e-162`` and the repaired curvature
        ``s'(theta y + (1 - theta) s) = -7.4e-324`` underflows to a
        non-positive number, so the pair must not be stored.

        """
        self.assertIsNone(_safeguarded_pair((1.6e-162, 0.0), (-1.0, 0.0), 1.0, "damp"))

    def test_damping_gives_positive_curvature_in_the_ordinary_case(self) -> None:
        """Control: an ordinary failing pair is repaired to ``0.2 s'Bs``.

        ``s = (1, 0)``, ``y = (-1, 0)``, ``gamma = 1``: ``s'Bs = 1``,
        ``s'y = -1``, ``theta = 0.2 / 2 = 0.1`` and the repaired curvature
        is ``0.2 s'Bs = 0.2``.

        """
        pair = _safeguarded_pair((1.0, 0.0), (-1.0, 0.0), 1.0, "damp")
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual(pair[2], "damped")
        self.assertAlmostEqual(pair[1], 0.2, delta=1e-15)


class MultiStartGuardTests(unittest.TestCase):
    """Multi-start refuses bad input and records failed runs."""

    def test_start_count_and_method_and_x0(self) -> None:
        """Invalid start count, method and first start are refused."""

        def quad(point: tuple[float, ...]) -> float:
            """Return ``(x - 0.7)^2``; closed form."""
            return (point[0] - 0.7) ** 2

        for starts in (0, True, 2.0):
            with self.subTest(starts=starts):
                with self.assertRaisesRegex(ValueError, "starts must be a positive"):
                    multi_start(quad, [(0.0, 1.0)], starts=starts)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "method must be"):
            multi_start(quad, [(0.0, 1.0)], method="newton")
        with self.assertRaisesRegex(ValueError, "x0 length must match"):
            multi_start(quad, [(0.0, 1.0)], x0=[0.1, 0.2])

    def test_every_run_failing_is_an_error(self) -> None:
        """When no run has a finite value there is no best run to report."""
        with self.assertRaisesRegex(ValueError, "every multi-start run failed"):
            multi_start(lambda p: math.nan, [(0.0, 1.0)], starts=2, seed=1)

    def test_failed_run_is_recorded_not_chosen(self) -> None:
        """A run that raises is kept as failed and never wins.

        The objective ``(x - 0.7)^2`` is made NaN within ``1e-9`` of the
        first start 0.1, so that run raises at its start. The other starts
        are random in ``(0, 1)`` and miss that point. The best run is the
        minimiser 0.7 of the quadratic; the gradient tolerance 1e-8 bounds
        ``|x - 0.7|`` by about 1e-8, and 1e-5 allows for the finite-difference
        gradient.

        """

        def objective(point: tuple[float, ...]) -> float:
            """Return ``(x - 0.7)^2`` except NaN near 0.1."""
            if abs(point[0] - 0.1) < 1e-9:
                return math.nan
            return (point[0] - 0.7) ** 2

        result = multi_start(objective, [(0.0, 1.0)], starts=3, seed=1, x0=[0.1])
        failed = result.runs[0]
        self.assertFalse(failed.converged)
        self.assertTrue(math.isinf(failed.value))
        self.assertTrue(failed.message.startswith("run failed"))
        self.assertTrue(result.best.converged)
        self.assertAlmostEqual(result.best.x[0], 0.7, delta=1e-5)


class NelderMeadGuardTests(unittest.TestCase):
    """Nelder-Mead refusals and the unconfirmed-convergence message."""

    def test_empty_start(self) -> None:
        """An empty start point is refused."""
        with self.assertRaisesRegex(ValueError, "x0 must be non-empty"):
            minimize_nelder_mead(lambda p: 0.0, [])

    def test_flat_valley_is_reported_as_undetermined(self) -> None:
        """A valley without minimiser is not converged and says why.

        ``(x y - 1)^2 + x^-10`` has the valley ``y = 1 / x`` with infimum 0
        and no minimiser. At the start ``(20, 0.05)`` the value is
        ``20^-10 = 9.8e-14`` and a restart reproduces it within the
        tolerance while moving the point, so the minimiser is undetermined.

        """

        def valley(point: tuple[float, ...]) -> float:
            """Return ``(x y - 1)^2 + x^-10``."""
            residual = point[0] * point[1] - 1.0
            t = 1.0 / (point[0] * point[0])
            return residual * residual + t * t * t * t * t

        self.assertLess(valley((20.0, 0.05)), 1e-10)
        result = minimize_nelder_mead(valley, [20.0, 0.05])
        self.assertFalse(result.converged)
        self.assertIn("minimiser is not determined", result.message)


class SteihaugAndNewtonCgGuardTests(unittest.TestCase):
    """Argument checks of the Steihaug solver and the Newton-CG method."""

    def test_gradient_must_be_real_nonempty_finite(self) -> None:
        """A bad gradient vector is refused for its reason."""

        def action(vector: tuple[float, ...]) -> tuple[float, ...]:
            """Return ``2 v``, the Hessian action of ``|x|^2``."""
            return tuple(2.0 * v for v in vector)

        cases = (
            (TypeError, "must contain real numbers", [1.0, "a"]),
            (ValueError, "must not be empty", []),
            (ValueError, "must be finite", [1.0, math.nan]),
        )
        for error, fragment, gradient in cases:
            with self.subTest(fragment=fragment):
                with self.assertRaisesRegex(error, fragment):
                    steihaug_cg(gradient, action, 1.0, tolerance=0.0)

    def test_hessian_action_must_be_callable(self) -> None:
        """A number in place of the Hessian action is a type error."""
        with self.assertRaisesRegex(TypeError, "hessian_action must be callable"):
            steihaug_cg([1.0, 1.0], 5, 1.0, tolerance=0.0)  # type: ignore[arg-type]

    def test_objective_must_be_callable(self) -> None:
        """A number in place of the objective is a type error."""
        with self.assertRaisesRegex(TypeError, "objective must be callable"):
            trust_region_newton_cg(
                5,
                _square_gradient,
                lambda x, v: (2.0 * v[0],),
                [1.0],  # type: ignore[arg-type]
            )

    def test_objective_must_return_real(self) -> None:
        """A string objective value is a type error."""
        with self.assertRaisesRegex(TypeError, "objective must return a real number"):
            trust_region_newton_cg(
                lambda x: "a",  # type: ignore[arg-type,return-value]
                _square_gradient,
                lambda x, v: (2.0 * v[0],),
                [1.0],
            )

    def test_gradient_length_and_finiteness_at_the_start(self) -> None:
        """A gradient of the wrong length or with an infinity is refused."""

        def action(
            point: tuple[float, ...], vector: tuple[float, ...]
        ) -> tuple[float, ...]:
            """Return ``2 v``."""
            return (2.0 * vector[0],)

        with self.assertRaisesRegex(ValueError, "gradient must have length 1"):
            trust_region_newton_cg(_square, lambda x: (1.0, 2.0), action, [1.0])
        with self.assertRaisesRegex(ValueError, "gradient is not finite"):
            trust_region_newton_cg(_square, lambda x: (math.inf,), action, [1.0])

    def test_non_finite_hessian_action_stops_without_a_solution(self) -> None:
        """An infinite Hessian action stops the run, not converged.

        For ``f = x^2`` from ``x = 1`` the gradient is ``2``, far from zero;
        with an infinite Hessian action no step can be formed, so the run
        reports ``"nonfinite"``, not converged, and returns the start point
        with its own value ``1``.

        """
        result = trust_region_newton_cg(
            _square, _square_gradient, lambda x, v: (math.inf,), [1.0]
        )
        self.assertEqual(result.stop_reason, "nonfinite")
        self.assertFalse(result.converged)
        self.assertEqual(result.x, (1.0,))
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.history[-1].inner_reason, "nonfinite")


if __name__ == "__main__":
    unittest.main()
