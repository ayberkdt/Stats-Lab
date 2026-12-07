"""Checked central-difference Jacobian: error estimates against exact derivatives.

Every reference derivative is a closed form evaluated with mpmath at 40
digits. The acceptance rule is fixed here: an entry reported as ``"plateau"``
must have a true error of at most ``ALLOWANCE`` times its error estimate. The
estimate is an indicator built from the observed sequence, not a bound, so
the factor is above one; it is not tuned per case.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.numerics.optimize import (
    JACOBIAN_CHECK_STATUSES,
    CheckedJacobian,
    central_jacobian,
    checked_central_jacobian,
)

try:
    import mpmath as mp
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

ALLOWANCE = 4.0
mpf = mp.mpf


def _true_error(value: float, exact: mp.mpf) -> mp.mpf:
    """Return the absolute error of ``value`` at 40 digits."""
    return abs(mpf(value) - exact)


class SmoothCases(unittest.TestCase):
    """Smooth functions at ordinary and extreme scales."""

    def setUp(self) -> None:
        """Use 40 digits for every reference."""
        mp.mp.dps = 40

    def _check(self, function, exact, point, typical_scale=None, relative=1e-6):
        """Assert plateau status, an honest estimate and a small error."""
        result = checked_central_jacobian(function, point, typical_scale=typical_scale)
        self.assertIsInstance(result, CheckedJacobian)
        reference = exact([mpf(v) for v in point])
        for i, row in enumerate(result.jacobian):
            for j, value in enumerate(row):
                with self.subTest(point=point, entry=(i, j)):
                    self.assertEqual(result.status[i][j], "plateau")
                    error = _true_error(value, reference[i][j])
                    estimate = mpf(result.error_estimate[i][j])
                    self.assertLessEqual(error, ALLOWANCE * estimate)
                    scale = abs(reference[i][j])
                    if scale > 0:
                        self.assertLessEqual(error, relative * scale)
        return result

    def test_cube_at_three_scales_with_the_default_scale(self) -> None:
        """x^3 at 1e-12, 1 and 1e12 with no scale information."""
        for x in (1e-12, 1.0, 1e12):
            self._check(lambda v: (v[0] ** 3,), lambda v: [[3 * v[0] ** 2]], [x])

    def test_plain_difference_fails_where_the_checked_one_holds(self) -> None:
        """The same accuracy rule rejects the single-step quotient at 1e-12."""
        exact = 3 * mpf(1e-12) ** 2
        plain, _ = central_jacobian(lambda v: (v[0] ** 3,), [1e-12])
        self.assertGreater(_true_error(plain[0][0], exact), 1e6 * exact)
        checked = checked_central_jacobian(lambda v: (v[0] ** 3,), [1e-12])
        self.assertLessEqual(_true_error(checked.jacobian[0][0], exact), 1e-6 * exact)

    def test_exponential_over_its_range(self) -> None:
        """The exponential at 1e-12, 1, 50 and -700."""
        for x in (1e-12, 1.0, 50.0, -700.0):
            self._check(lambda v: (math.exp(v[0]),), lambda v: [[mp.exp(v[0])]], [x])

    def test_logarithm_next_to_its_boundary(self) -> None:
        """The logarithm at 1e-300 to 1e12: the step must stay in the domain."""
        for x in (1e-300, 1e-12, 1.0, 1e12):
            self._check(lambda v: (math.log(v[0]),), lambda v: [[1 / v[0]]], [x])

    def test_square_root_next_to_zero(self) -> None:
        """The square root at 1e-20 and 1e-8."""
        for x in (1e-20, 1e-8):
            self._check(
                lambda v: (math.sqrt(v[0]),), lambda v: [[1 / (2 * mp.sqrt(v[0]))]], [x]
            )

    def test_rational_function_near_its_pole(self) -> None:
        """1 / (1 + a x) with a = 1e7, from far to within 1 % of the pole."""
        a = 1e7

        def exact(v):
            """Return the exact derivative."""
            return [[-mpf(a) / (1 + mpf(a) * v[0]) ** 2]]

        for x in (1.0, 1e-7, 1e-12, -0.99e-7):
            self._check(lambda v: (1.0 / (1.0 + a * v[0]),), exact, [x])

    def test_tangent_close_to_its_pole(self) -> None:
        """The tangent at 1.5707 and 1.57079632."""
        for x in (1.5707, 1.57079632):
            self._check(
                lambda v: (math.tan(v[0]),), lambda v: [[1 / mp.cos(v[0]) ** 2]], [x]
            )

    def test_fast_oscillation_with_the_default_scale(self) -> None:
        """sin(1e6 x): the first steps span thousands of radians."""
        for x in (0.3, 1e-3):
            self._check(
                lambda v: (math.sin(1e6 * v[0]),),
                lambda v: [[mpf(1e6) * mp.cos(mpf(1e6) * v[0])]],
                [x],
            )

    def test_oscillation_whose_first_steps_span_several_wavelengths(self) -> None:
        """0.62 sin(2.92 x / 1e-9): coarse quotients agree without being right."""
        for x in (-4.16e-10, 1e-10, 3.3e-10):
            self._check(
                lambda v: (0.62 * math.sin(2.92 * v[0] / 1e-9),),
                lambda v: [
                    [
                        mpf(0.62)
                        * mpf(2.92)
                        / mpf(1e-9)
                        * mp.cos(mpf(2.92) * v[0] / mpf(1e-9))
                    ]
                ],
                [x],
            )

    def test_mixed_scale_residual(self) -> None:
        """Three residuals of two unknowns twelve decades apart."""

        def residual(v):
            """Return the residual vector."""
            return (1e-6 * v[0], 1e6 * v[1], v[0] * v[1])

        def exact(v):
            """Return the exact Jacobian."""
            return [[mpf(1e-6), mpf(0)], [mpf(0), mpf(1e6)], [v[1], v[0]]]

        for point in ([1e-7, 1e5], [1e12, 1e-12]):
            result = self._check(residual, exact, point)
            self.assertTrue(result.verified)
            self.assertEqual(len(result.steps), 3)
            self.assertEqual(len(result.steps[0]), 2)

    def test_rational_model_with_a_small_coefficient(self) -> None:
        """A four-parameter rational model whose last coefficient is 2.4e-7."""
        t = 300.0

        def model(b):
            """Return the model value."""
            return ((b[0] + b[1] * t) / (1.0 + b[2] * t + b[3] * t**2),)

        def exact(b):
            """Return the exact gradient."""
            numerator = b[0] + b[1] * t
            denominator = 1 + b[2] * t + b[3] * t**2
            return [
                [
                    1 / denominator,
                    t / denominator,
                    -numerator * t / denominator**2,
                    -numerator * t**2 / denominator**2,
                ]
            ]

        self._check(model, exact, [1.08, -0.12, -5.8e-3, 2.4e-7])

    def test_large_additive_constant_gives_an_honest_estimate(self) -> None:
        """1e12 + sin x: the estimate reflects the lost digits."""
        result = checked_central_jacobian(lambda v: (1e12 + math.sin(v[0]),), [0.3])
        error = _true_error(result.jacobian[0][0], mp.cos(mpf(0.3)))
        self.assertLessEqual(error, ALLOWANCE * mpf(result.error_estimate[0][0]))
        self.assertGreater(result.error_estimate[0][0], 1e-6)


class NonSmoothCases(unittest.TestCase):
    """Kinks and jumps must not be reported as verified derivatives."""

    def test_absolute_value_at_its_kink(self) -> None:
        """|x| at 0 has no derivative."""
        result = checked_central_jacobian(lambda v: (abs(v[0]),), [0.0])
        self.assertEqual(result.status[0][0], "nonsmooth")
        self.assertFalse(result.verified)
        self.assertGreaterEqual(result.error_estimate[0][0], 0.5)

    def test_absolute_value_next_to_its_kink(self) -> None:
        """|x| at 1e-9 has derivative 1: coarse steps straddle the kink."""
        result = checked_central_jacobian(lambda v: (abs(v[0]),), [1e-9])
        self.assertEqual(result.status[0][0], "plateau")
        self.assertAlmostEqual(result.jacobian[0][0], 1.0, delta=1e-9)

    def test_jump_at_the_point(self) -> None:
        """A unit step at the point of evaluation."""
        result = checked_central_jacobian(
            lambda v: (1.0 if v[0] >= 0.5 else 0.0,), [0.5]
        )
        self.assertNotEqual(result.status[0][0], "plateau")
        self.assertIn(result.status[0][0], JACOBIAN_CHECK_STATUSES)

    def test_clip_next_to_its_corner(self) -> None:
        """min(x, 1) at 1 - 1e-10 has derivative 1."""
        result = checked_central_jacobian(lambda v: (min(v[0], 1.0),), [1.0 - 1e-10])
        if result.status[0][0] == "plateau":
            self.assertAlmostEqual(result.jacobian[0][0], 1.0, delta=1e-4)

    def test_once_differentiable_function(self) -> None:
        """max(x, 0)^2 at 0 has derivative 0."""
        result = checked_central_jacobian(lambda v: (max(v[0], 0.0) ** 2,), [0.0])
        self.assertLessEqual(
            abs(result.jacobian[0][0]), ALLOWANCE * result.error_estimate[0][0] + 1e-300
        )


class AliasedPlateaus(unittest.TestCase):
    """Oscillation far below the starting step: three traced regressions.

    With no scale information the first steps are thousands of wavelengths
    wide and successive halvings can agree by coincidence of the phases.
    """

    CASES = (
        (2.9195247502881987, 0.624928325240846, -0.0, 1e-9, -4.160701956768788e-10),
        (-0.662445023836386, 0.6005596151811596, -1e12, 1e-8, -6.213023301285914e-09),
        (-0.761144631905148, 0.7528223489325173, -1e12, 1e-9, 1.8755908875404866e-09),
    )

    def test_no_false_plateau(self) -> None:
        """A plateau entry is right to within its estimate, or it is not a plateau."""
        mp.mp.dps = 40
        for a, b, shift, scale, x0 in self.CASES:
            with self.subTest(scale=scale, x0=x0):
                result = checked_central_jacobian(
                    lambda v, a=a, b=b, shift=shift, scale=scale: (
                        shift + math.sin(a * v[0] / scale) * b,
                    ),
                    [x0],
                )
                exact = (
                    mp.cos(mpf(a) * mpf(x0) / mpf(scale)) * mpf(b) * mpf(a) / mpf(scale)
                )
                if result.status[0][0] == "plateau":
                    error = _true_error(result.jacobian[0][0], exact)
                    self.assertLessEqual(
                        error, ALLOWANCE * mpf(result.error_estimate[0][0])
                    )

    def test_single_step_quotient_is_wrong_here(self) -> None:
        """The plain quotient misses the first case by its whole value."""
        a, b, shift, scale, x0 = self.CASES[0]
        plain, _ = central_jacobian(
            lambda v: (shift + math.sin(a * v[0] / scale) * b,), [x0]
        )
        exact = b * a / scale * math.cos(a * x0 / scale)
        self.assertGreater(abs(plain[0][0] - exact), 0.9 * abs(exact))


class SeededSweep(unittest.TestCase):
    """Random smooth compositions over eighteen decades of scale."""

    def test_no_plateau_entry_understates_its_error(self) -> None:
        """600 cases: every plateau estimate holds; most cases are plateaus."""
        mp.mp.dps = 40
        rng = random.Random(20261206)
        plateaus = 0
        total = 600
        for case in range(total):
            scale = 10.0 ** rng.randint(-9, 9)
            a = rng.uniform(0.3, 3.0) * rng.choice((-1, 1))
            b = rng.uniform(0.3, 3.0)
            shift = rng.choice((0.0, 0.0, 1e6, 1e12)) * rng.choice((1, -1))
            kind = rng.randrange(6)
            x0 = scale * rng.uniform(0.2, 2.0) * rng.choice((-1, 1))
            u = mpf(x0) / mpf(scale)
            if kind == 0:

                def function(v, a=a, b=b, shift=shift, scale=scale):
                    """Return a shifted sine."""
                    return (shift + math.sin(a * v[0] / scale) * b,)

                exact = mp.cos(mpf(a) * u) * mpf(b) * mpf(a) / mpf(scale)
            elif kind == 1:

                def function(v, a=a, shift=shift, scale=scale):
                    """Return a shifted exponential."""
                    return (shift + math.exp(a * v[0] / scale),)

                exact = mp.exp(mpf(a) * u) * mpf(a) / mpf(scale)
            elif kind == 2:

                def function(v, b=b, shift=shift, scale=scale):
                    """Return a shifted Lorentzian."""
                    return (shift + 1.0 / (b + (v[0] / scale) ** 2),)

                exact = -2 * u / mpf(scale) / (mpf(b) + u**2) ** 2
            elif kind == 3:

                def function(v, a=a, b=b, shift=shift, scale=scale):
                    """Return a shifted arctangent."""
                    return (shift + math.atan(a * v[0] / scale) * b,)

                exact = mpf(b) * mpf(a) / mpf(scale) / (1 + (mpf(a) * u) ** 2)
            elif kind == 4:

                def function(v, b=b, shift=shift, scale=scale):
                    """Return a shifted quintic."""
                    return (shift + (v[0] / scale) ** 5 - b * (v[0] / scale) ** 2,)

                exact = (5 * u**4 - 2 * mpf(b) * u) / mpf(scale)
            else:

                def function(v, a=a, b=b, shift=shift, scale=scale):
                    """Return a shifted logarithm of a quadratic."""
                    return (shift + math.log(b + (v[0] / scale) ** 2) * a,)

                exact = mpf(a) * 2 * u / mpf(scale) / (mpf(b) + u**2)
            typical = rng.choice((None, [scale]))
            result = checked_central_jacobian(function, [x0], typical_scale=typical)
            if result.status[0][0] != "plateau":
                continue
            plateaus += 1
            error = _true_error(result.jacobian[0][0], exact)
            with self.subTest(case=case, kind=kind, scale=scale, typical=typical):
                self.assertLessEqual(
                    error, ALLOWANCE * mpf(result.error_estimate[0][0])
                )
        self.assertGreaterEqual(plateaus, int(0.97 * total))


class Interface(unittest.TestCase):
    """Record, cost and refusals."""

    def test_record_shape_and_cost(self) -> None:
        """Two outputs of three unknowns: shapes, cost bounds, verified flag."""
        result = checked_central_jacobian(
            lambda v: (v[0] * v[1] + v[2], math.exp(v[0]) - v[2] ** 2), [0.5, 2.0, -1.5]
        )
        for matrix in (
            result.jacobian,
            result.error_estimate,
            result.status,
            result.steps,
        ):
            self.assertEqual(len(matrix), 2)
            self.assertTrue(all(len(row) == 3 for row in matrix))
        self.assertTrue(result.verified)
        self.assertGreaterEqual(result.evaluations, 1 + 3 * 8)
        self.assertLessEqual(result.evaluations, 1 + 3 * (2 * 24 + 6))
        self.assertTrue(all(h > 0.0 for row in result.steps for h in row))
        expected = ((2.0, 0.5, 1.0), (math.exp(0.5), 0.0, 3.0))
        for i in range(2):
            for j in range(3):
                self.assertAlmostEqual(
                    result.jacobian[i][j], expected[i][j], delta=1e-8
                )

    def test_typical_scale_reduces_the_cost(self) -> None:
        """A correct scale needs far fewer levels than the default at 1e-12."""
        slow = checked_central_jacobian(lambda v: (v[0] ** 3,), [1e-12])
        fast = checked_central_jacobian(
            lambda v: (v[0] ** 3,), [1e-12], typical_scale=1e-12
        )
        self.assertLess(fast.evaluations, slow.evaluations)
        self.assertEqual(fast.status[0][0], "plateau")

    def test_refusals(self) -> None:
        """Invalid arguments and unusable functions are refused."""
        with self.assertRaises(TypeError):
            checked_central_jacobian(lambda v: (v[0],), [1.0], max_levels=3.0)
        with self.assertRaises(TypeError):
            checked_central_jacobian(lambda v: (v[0],), [1.0], max_levels=True)
        for bad in (2, 31):
            with self.assertRaises(ValueError):
                checked_central_jacobian(lambda v: (v[0],), [1.0], max_levels=bad)
        with self.assertRaises(ValueError):
            checked_central_jacobian(lambda v: (v[0],), [1.0], typical_scale=0.0)
        with self.assertRaises(ValueError):
            checked_central_jacobian(lambda v: (math.log(v[0]),), [-1.0])
        with self.assertRaises(ValueError):
            checked_central_jacobian(lambda v: (v[0],), [math.nan])

    def test_output_length_change_is_refused(self) -> None:
        """A function whose output length depends on the point is refused."""

        def ragged(v):
            """Return one value at 1.0 and two elsewhere."""
            return (v[0],) if v[0] == 1.0 else (v[0], v[0])

        with self.assertRaises(ValueError):
            checked_central_jacobian(ragged, [1.0])

    def test_function_defined_nowhere_else(self) -> None:
        """A function that fails at every moved point has no usable step."""

        def isolated(v):
            """Return a value only at 1.0."""
            if v[0] != 1.0:
                raise ValueError("outside the domain")
            return (1.0,)

        with self.assertRaises(ValueError):
            checked_central_jacobian(isolated, [1.0])

    def test_level_limit_is_reported_not_hidden(self) -> None:
        """With three levels an unresolved case is not called a plateau."""
        result = checked_central_jacobian(
            lambda v: (math.sin(1e6 * v[0]),), [0.3], max_levels=3
        )
        exact = 1e6 * math.cos(1e6 * 0.3)
        if result.status[0][0] == "plateau":
            self.assertLessEqual(
                abs(result.jacobian[0][0] - exact),
                ALLOWANCE * result.error_estimate[0][0],
            )


if __name__ == "__main__":
    unittest.main()
