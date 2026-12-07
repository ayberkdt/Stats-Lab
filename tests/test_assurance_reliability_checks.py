"""Second-order FORM check, bivariate normal tails and empty sampling runs.

References are closed forms or mpmath integrals of the conditional law.
"""

from __future__ import annotations

import math
import unittest
import warnings
from collections.abc import Callable
from types import MappingProxyType

from uncertis.engineering.reliability import (
    FORMResult,
    ModelLimitState,
    design_point_importance_sampling,
    form_hlrf,
    line_sampling,
    series_system_bounds,
)
from uncertis.engineering.reliability.adaptive import NoFailureObservedWarning
from uncertis.engineering.reliability.systems import bivariate_normal_cdf
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_OUTPUT = (QuantityOfInterest("y", "response"),)


def _limit_state(function: Callable[[tuple[float, ...]], float], size: int):
    """Return a standard-normal limit state ``function(u) <= 0`` in ``size`` inputs."""
    names = [f"u{i + 1}" for i in range(size)]
    inputs = JointInput.independent(*(RandomInput(n, Normal(0, 1)) for n in names))

    def response(point):
        return {"y": function(tuple(point[n] for n in names))}

    return ModelLimitState(
        ProbabilisticModel(inputs, response, _OUTPUT), "y", 0.0, "below"
    )


def _upper_tail(a: float, b: float, rho: float) -> mpmath.mpf:
    """Return ``P(X > a, Y > b)`` from the one-dimensional conditional integral."""
    with mpmath.workdps(50):
        a, b, r = mpmath.mpf(a), mpmath.mpf(b), mpmath.mpf(rho)
        s = mpmath.sqrt(1 - r * r)

        def density(x):
            return mpmath.npdf(x) * mpmath.erfc((b - r * x) / s / mpmath.sqrt(2)) / 2

        points = {a}
        for step in (
            "0.01",
            "0.03",
            "0.1",
            "0.3",
            "1",
            "2",
            "4",
            "8",
            "16",
            "32",
            "64",
        ):
            points.add(a + mpmath.mpf(step))
        if r != 0:
            centre = b / r
            for factor in (0, 1, 3, 10, 30):
                for sign in (-1, 1):
                    point = centre + sign * factor * s
                    if point > a:
                        points.add(point)
            if centre > a:
                for step in ("0.01", "0.1", "1", "4", "16"):
                    points.add(centre + mpmath.mpf(step))
        ordered = sorted(points)
        scale = max(density(p) for p in ordered)
        if scale == 0:
            return mpmath.mpf(0)
        upper = ordered[-1] + 40
        return scale * mpmath.quad(
            lambda x: density(x) / scale, [*ordered, upper], maxdegree=10
        )


class FormMinimumCheckTests(unittest.TestCase):
    """The converged FORM point is tested for a negative second-order term."""

    def test_saddle_point_is_refuted(self) -> None:
        """The stationary point (5, 0) of a concave-away limit state is refuted."""
        state = _limit_state(lambda u: 5.0 - u[0] - 0.3 * u[1] ** 2, 2)
        result = form_hlrf(state)
        self.assertEqual(result.minimum_check, "refuted")
        self.assertFalse(result.converged)
        self.assertIn("not a local minimum", result.message)

    def test_start_off_the_saddle_finds_the_minimum(self) -> None:
        """A start off the saddle reaches the true nearest point."""
        state = _limit_state(lambda u: 5.0 - u[0] - 0.3 * u[1] ** 2, 2)
        result = form_hlrf(state, start=(0.0, 0.5))
        # Minimizing (5 - 0.3 t^2)^2 + t^2 gives t^2 = 100 / 9.
        t = math.sqrt(100.0 / 9.0)
        reference = math.hypot(5.0 - 0.3 * t * t, t)
        self.assertTrue(result.converged)
        self.assertEqual(result.minimum_check, "not_refuted")
        self.assertAlmostEqual(result.beta, reference, places=5)

    def test_curvature_away_from_the_origin_is_not_refuted(self) -> None:
        """A limit state bending away from the origin passes the check."""
        state = _limit_state(lambda u: 5.0 - u[0] + 0.3 * u[1] ** 2, 2)
        result = form_hlrf(state)
        self.assertEqual(result.minimum_check, "not_refuted")
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.beta, 5.0, places=6)

    def test_ball_failure_domain_is_not_refuted(self) -> None:
        """A convex failure domain (a ball) passes the check."""
        state = _limit_state(lambda u: math.hypot(u[0] - 6.0, u[1]) - 1.0, 2)
        result = form_hlrf(state)
        self.assertEqual(result.minimum_check, "not_refuted")
        self.assertAlmostEqual(result.beta, 5.0, places=5)

    def test_opt_out_reproduces_the_unchecked_result(self) -> None:
        """With ``check_minimum=False`` the saddle is accepted as before."""
        state = _limit_state(lambda u: 5.0 - u[0] - 0.3 * u[1] ** 2, 2)
        result = form_hlrf(state, check_minimum=False)
        self.assertEqual(result.minimum_check, "not_checked")
        self.assertTrue(result.converged)
        self.assertEqual(result.message, "converged")

    def test_cost_is_two_evaluations_per_tangent_direction(self) -> None:
        """The check costs ``2 (n - 1)`` evaluations and leaves the point unchanged."""
        function = lambda u: 5.0 - u[0] + 0.3 * u[1] ** 2 + 0.2 * u[2] ** 2  # noqa: E731
        checked = form_hlrf(_limit_state(function, 3))
        plain = form_hlrf(_limit_state(function, 3), check_minimum=False)
        self.assertEqual(checked.evaluations - plain.evaluations, 2 * (3 - 1))
        self.assertEqual(checked.beta, plain.beta)

    def test_one_dimension_has_nothing_to_refute(self) -> None:
        """A one-dimensional point has no tangent direction."""
        result = form_hlrf(_limit_state(lambda u: 3.0 - u[0], 1))
        self.assertEqual(result.minimum_check, "not_refuted")
        self.assertTrue(result.converged)


class BivariateNormalTailTests(unittest.TestCase):
    """The upper tail keeps its relative accuracy where the scheme loses it."""

    def test_reported_case(self) -> None:
        """``Phi_2(-15, -15; 0.99)`` matches the conditional integral."""
        value = bivariate_normal_cdf(-15.0, -15.0, 0.99)
        reference = float(_upper_tail(15, 15, 0.99))
        self.assertLess(abs(value - reference) / reference, 1e-10)

    def test_grid_relative_accuracy(self) -> None:
        """Relative error stays below 1e-10 on the whole argument grid."""
        grid = (-38.0, -15.0, -8.0, -3.0, 2.0)
        rhos = (-0.99, 0.0, 0.5, 0.925, 0.99, 0.999999)
        checked = 0
        for i, h in enumerate(grid):
            for k in grid[i:]:
                for rho in rhos:
                    reference = float(_upper_tail(-h, -k, rho))
                    if reference < 1e-300:
                        continue
                    value = bivariate_normal_cdf(h, k, rho)
                    with self.subTest(h=h, k=k, rho=rho):
                        self.assertLess(abs(value - reference) / reference, 1e-10)
                    checked += 1
        self.assertGreater(checked, 40)

    def test_ordinary_arguments_agree_to_absolute_1e_15(self) -> None:
        """Ordinary arguments are accurate to 1e-15 absolute."""
        for h in (-6.0, -2.5, 1.0):
            for k in (-5.0, 0.5, 6.0):
                for rho in (-0.95, 0.3, 0.93, 0.99):
                    reference = float(_upper_tail(-h, -k, rho))
                    value = bivariate_normal_cdf(h, k, rho)
                    with self.subTest(h=h, k=k, rho=rho):
                        self.assertLess(abs(value - reference), 1e-15)

    def test_scheme_value_on_request(self) -> None:
        """``relative_tail=False`` is the scheme: 1e-15 absolute, tail not kept.

        References:
            The conditional integral above at 50 digits. The last assertion
            is the negative control of the default path: on the reported
            case the scheme value is off by more than a tenth in relative
            terms, which the default must not be.

        """
        for h in (-6.0, -2.5, 1.0):
            for k in (-5.0, 0.5, 6.0):
                for rho in (-0.95, 0.3, 0.93, 0.99):
                    reference = float(_upper_tail(-h, -k, rho))
                    scheme = bivariate_normal_cdf(h, k, rho, relative_tail=False)
                    with self.subTest(h=h, k=k, rho=rho):
                        self.assertLess(abs(scheme - reference), 1e-15)
                        if reference >= 1e-3:
                            self.assertEqual(scheme, bivariate_normal_cdf(h, k, rho))
        reference = float(_upper_tail(15, 15, 0.99))
        scheme = bivariate_normal_cdf(-15.0, -15.0, 0.99, relative_tail=False)
        self.assertLess(abs(scheme - reference), 1e-15)
        self.assertGreater(abs(scheme - reference) / reference, 0.1)

    def test_negative_correlation_with_both_arguments_in_the_tail(self) -> None:
        """A strongly negative correlation keeps its relative accuracy.

        References:
            The conditional integral above at 50 digits. The two stored
            values are that integral printed to twelve digits; they guard
            the reference itself.

        """
        cases = (
            (1.0, 0.5, -0.95, 2.53651533338e-8),
            (2.5, -2.4, -0.9999, 2.93823794041e-17),
        )
        for a, b, rho, stored in cases:
            with self.subTest(a=a, b=b, rho=rho):
                reference = float(_upper_tail(a, b, rho))
                self.assertLess(abs(reference - stored) / stored, 1e-10)
                value = bivariate_normal_cdf(-a, -b, rho)
                self.assertLess(abs(value - reference) / reference, 1e-10)

    def test_tail_below_the_smallest_double_is_zero(self) -> None:
        """A tail whose integrand underflows everywhere is ``0.0``, not an error.

        References:
            With ``rho = -1 + 1e-16`` the event ``X > 3, Y > 3`` needs a
            standard normal deviate above ``6 / sqrt(1 - rho^2) = 4e8``, so
            the probability is below ``exp(-8e16)``. The call used to raise
            ``OverflowError`` from the exponential of the peak position.

        """
        value = bivariate_normal_cdf(
            -2.9999999998823075, -2.9999999999750715, -0.9999999999999999
        )
        self.assertEqual(value, 0.0)
        for rho in (-0.9999999999999999, -0.99999999999, -0.999999):
            for a in (3.0, 8.0, 37.0):
                with self.subTest(rho=rho, a=a):
                    value = bivariate_normal_cdf(-a, -a, rho)
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLess(value, 1e-300)

    def test_ditlevsen_bounds_bracket_the_exact_union(self) -> None:
        """Ditlevsen bounds bracket the exact union of two equal components."""
        for beta in (3.0, 8.0, 15.0, 30.0):
            for rho in (0.5, 0.9, 0.99):
                forms = (
                    _form(beta, (1.0, 0.0)),
                    _form(beta, (rho, math.sqrt(1 - rho**2))),
                )
                bounds = series_system_bounds(forms)
                single = float(mpmath.ncdf(-mpmath.mpf(beta)))
                union = 2.0 * single - float(_upper_tail(beta, beta, rho))
                with self.subTest(beta=beta, rho=rho):
                    self.assertLessEqual(bounds.ditlevsen_lower, union * (1 + 1e-9))
                    self.assertGreaterEqual(bounds.ditlevsen_upper, union * (1 - 1e-9))
                    self.assertLess(bounds.ditlevsen_upper, 1.5 * union)


def _form(beta: float, alpha: tuple[float, float]) -> FORMResult:
    """Return a converged component FORM result with the given index and direction."""
    probability = float(mpmath.ncdf(-mpmath.mpf(beta)))
    point = tuple(beta * a for a in alpha)
    return FORMResult(
        limit_state="component",
        beta=beta,
        probability=probability,
        design_point_u=point,
        design_point_x=point,
        alpha=alpha,
        importance_factors=MappingProxyType({"u1": alpha[0] ** 2, "u2": alpha[1] ** 2}),
        gamma=MappingProxyType({"u1": alpha[0], "u2": alpha[1]}),
        gradient_u=tuple(-a for a in alpha),
        limit_state_value=0.0,
        iterations=1,
        evaluations=1,
        gradient_evaluations=0,
        converged=True,
        message="converged",
    )


class NoFailureObservedTests(unittest.TestCase):
    """Estimators that see no failure must not claim a zero standard error."""

    def setUp(self) -> None:
        """Build a limit state whose design point lies at distance six."""
        self.state = _limit_state(lambda u: 6.0 - (u[0] + u[1]) / math.sqrt(2.0), 2)

    def test_importance_sampling_without_failure(self) -> None:
        """Importance sampling with a wrong center reports an undefined error."""
        with self.assertWarns(NoFailureObservedWarning):
            result = design_point_importance_sampling(
                self.state, 1000, center=(0.0, 0.0), seed=1
            )
        self.assertEqual(result.failures, 0)
        self.assertEqual(result.probability, 0.0)
        self.assertTrue(math.isnan(result.standard_error))
        interval = result.estimate.confidence_interval
        self.assertEqual((interval.lower, interval.upper), (0.0, 1.0))
        self.assertIn("no failure observed", interval.method)

    def test_line_sampling_without_failure(self) -> None:
        """Line sampling along a safe direction reports an undefined error."""
        with self.assertWarns(NoFailureObservedWarning):
            result = line_sampling(self.state, 20, direction=(-1.0, -1.0), seed=1)
        self.assertEqual(result.probability, 0.0)
        self.assertTrue(math.isnan(result.standard_error))
        self.assertTrue(all(math.isinf(d) for d in result.distances))

    def test_runs_with_failures_are_unchanged_and_silent(self) -> None:
        """Runs with failures keep their values and issue no warning."""
        centre = (6.0 / math.sqrt(2.0),) * 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = design_point_importance_sampling(
                self.state, 500, center=centre, seed=3
            )
            lines = line_sampling(self.state, 50, seed=3)
            curved = line_sampling(
                _limit_state(lambda u: 5.0 - u[0] + 0.01 * u[1] ** 2 * u[0], 2),
                40,
                direction=(1.0, 0.0),
                seed=5,
            )
        # Values printed by the estimators before the no-failure handling
        # existed. They pass through the exponential and the logarithm of the
        # C library, whose last bit differs between platforms, so they are
        # compared to twelve digits.
        for got, old in (
            (result.probability, 9.998587928617627e-10),
            (result.standard_error, 1.0901977121909066e-10),
            (lines.probability, 9.865876420282626e-10),
            (curved.probability, 2.1893154745127506e-07),
            (curved.standard_error, 9.874177098977787e-09),
        ):
            self.assertLessEqual(abs(got - old), 1e-12 * old)
        self.assertEqual(result.failures, 270)
        self.assertEqual(lines.standard_error, 0.0)


if __name__ == "__main__":
    unittest.main()
