"""Rectangle probabilities of a normal vector whose mass lies in a tail.

References use no library routine. For two coordinates with correlation
``rho`` and ``s = sqrt(1 - rho^2)``,

    P(a <= X1 <= b, X2 >= c) = int_c^inf phi(y) [Phi((b - rho y) / s)
                                                 - Phi((a - rho y) / s)] dy,

and for an equicorrelated vector ``X_i = sqrt(rho) F + sqrt(1 - rho) E_i``
the coordinates are independent given the factor ``F``, so every rectangle
probability is the one-dimensional integral over ``F`` of the product of the
interval probabilities of the ``E_i``. Both integrands are positive; an
interval probability is taken from the tail on which it has no cancellation,
the integrand is divided by its largest value on the grid of break points
before the quadrature, so that its tolerance acts on a function of order one,
and each value is computed at 30 digits and compared with 20.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.risk import normal_box_probability

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

_INF = math.inf


def _mass(low, high):
    """Return the standard normal mass of an interval without cancellation."""
    if low == -_INF:
        return mpmath.ncdf(high)
    if high == _INF:
        return mpmath.ncdf(-low)
    if low > 0:
        return mpmath.ncdf(-low) - mpmath.ncdf(-high)
    return mpmath.ncdf(high) - mpmath.ncdf(low)


def _scaled_quad(function, points):
    """Integrate a positive function after dividing it by its largest value."""
    middles = [(points[i] + points[i + 1]) / 2 for i in range(len(points) - 1)]
    top = max(function(p) for p in [*points, *middles])
    return top * mpmath.quad(lambda x: function(x) / top, points)


def _strip(rho, low, high, cut, digits):
    """Return ``P(low <= X1 <= high, X2 >= cut)`` for a correlated pair."""
    mpmath.mp.dps = digits
    rho, cut = mpmath.mpf(rho), mpmath.mpf(cut)
    s = mpmath.sqrt(1 - rho * rho)

    def inside(y):
        lower = -_INF if low == -_INF else (low - rho * y) / s
        upper = _INF if high == _INF else (high - rho * y) / s
        return mpmath.npdf(y) * _mass(lower, upper)

    points = [cut + step for step in (0, 0.05, 0.2, 0.5, 1, 2, 4, 8, 16)]
    return _scaled_quad(inside, points)


def _factor(rho, limits, digits):
    """Return the rectangle probability of an equicorrelated vector."""
    mpmath.mp.dps = digits
    rho = mpmath.mpf(rho)
    load, rest = mpmath.sqrt(rho), mpmath.sqrt(1 - rho)

    def integrand(f):
        value = mpmath.npdf(f)
        for low, high in limits:
            lower = -_INF if low == -_INF else (low - load * f) / rest
            upper = _INF if high == _INF else (high - load * f) / rest
            value *= _mass(lower, upper)
        return value

    return _scaled_quad(integrand, [mpmath.mpf(x) for x in range(-12, 31, 2)])


def _reference(function, *args):
    """Return a reference at 30 digits after checking it against 20."""
    coarse = function(*args, 20)
    fine = function(*args, 30)
    if abs(coarse - fine) > mpmath.mpf(10) ** -15 * fine:
        raise AssertionError("the reference is not settled")
    return fine


def _relative(observed, exact):
    """Return ``|observed - exact| / exact`` as a float."""
    return float(abs(mpmath.mpf(observed) - exact) / exact)


def _pair(rho):
    """Return the covariance of a standardized pair."""
    return [[1.0, rho], [rho, 1.0]]


class RegionBeyondTheWindow(unittest.TestCase):
    """A region beyond 7.5 standard deviations keeps its probability."""

    def test_half_plane_is_the_normal_tail(self) -> None:
        """``P(X1 >= c)`` with the other coordinate free is ``Q(c)``."""
        for cut in (6.0, 8.0, 10.0, 20.0):
            with self.subTest(cut=cut):
                mpmath.mp.dps = 30
                exact = mpmath.ncdf(-mpmath.mpf(cut))
                got = normal_box_probability(
                    [0.0, 0.0], _pair(0.5), [cut, -_INF], [_INF, _INF]
                )
                self.assertLess(_relative(got.value, exact), 1e-12)
                got = normal_box_probability(
                    [0.0, 0.0], _pair(0.5), [-_INF, -_INF], [_INF, -cut]
                )
                self.assertLess(_relative(got.value, exact), 1e-12)

    def test_coordinate_without_a_limit_is_left_out(self) -> None:
        """A free coordinate costs nothing and leaves no numerical error."""
        got = normal_box_probability(
            [0.0, 1.0, 0.0],
            [[1.0, 0.5, 0.2], [0.5, 2.0, -0.3], [0.2, -0.3, 1.5]],
            [-_INF, 0.0, -_INF],
            [_INF, 3.0, _INF],
        )
        mpmath.mp.dps = 30
        scale = mpmath.sqrt(2)
        exact = mpmath.ncdf(2 / scale) - mpmath.ncdf(-1 / scale)
        self.assertLess(_relative(got.value, exact), 1e-15)
        self.assertEqual(
            (got.method, got.evaluations, got.error_estimate, got.dimension),
            ("closed form", 1, 0.0, 3),
        )
        free = normal_box_probability([0.0, 0.0], _pair(0.3), [-_INF] * 2, [_INF] * 2)
        self.assertEqual((free.value, free.error_estimate), (1.0, 0.0))

    def test_quadrant_in_the_tail(self) -> None:
        """Both coordinates beyond the same limit, three correlations."""
        for rho in (-0.5, 0.3, 0.9):
            for cut in (5.0, 8.0):
                with self.subTest(rho=rho, cut=cut):
                    exact = _reference(_strip, rho, cut, _INF, cut)
                    got = normal_box_probability(
                        [0.0, 0.0], _pair(rho), [cut, cut], [_INF, _INF]
                    )
                    self.assertLess(_relative(got.value, exact), 1e-10)

    def test_deeper_tail_is_integrated_first(self) -> None:
        """Two tails of different depth agree in both orders of the limits."""
        for rho, deep, shallow in ((0.9, 8.0, 5.0), (0.8, 10.0, 3.0), (0.95, 7.0, 6.0)):
            with self.subTest(rho=rho, deep=deep, shallow=shallow):
                exact = _reference(_strip, rho, shallow, _INF, deep)
                first = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [deep, shallow], [_INF, _INF]
                )
                second = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [shallow, deep], [_INF, _INF]
                )
                self.assertLess(_relative(first.value, exact), 1e-10)
                self.assertLess(_relative(second.value, exact), 1e-10)


class TailCoordinateBehindAWideOne(unittest.TestCase):
    """The order of the coordinates does not decide the result in a tail.

    A coordinate with a wide interval that is integrated before a correlated
    coordinate in a tail has its level cut at 7.5 standard deviations of its
    own law, although the mass that goes with the tail value lies beyond: with
    a correlation of 0.5 the probability of ``|X1| <= 9, X2 >= 8`` lost
    ``3.7e-5`` of its value, and more for limits further out.
    """

    def test_wide_interval_first(self) -> None:
        """The same rectangle in both orders agrees with the reference."""
        for rho, wide, cut in ((0.5, 9.0, 8.0), (0.5, 12.0, 11.0), (0.8, 14.0, 13.0)):
            with self.subTest(rho=rho, wide=wide, cut=cut):
                exact = _reference(_strip, rho, -wide, wide, cut)
                first = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [-wide, cut], [wide, _INF]
                )
                second = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [cut, -wide], [_INF, wide]
                )
                self.assertLess(_relative(first.value, exact), 1e-10)
                self.assertLess(_relative(second.value, exact), 1e-10)

    def test_three_coordinates_with_the_tail_last(self) -> None:
        """An equicorrelated triple with the tail coordinate in each place."""
        rho = 0.5
        covariance = [[1.0 if i == j else rho for j in range(3)] for i in range(3)]
        limits = [(-10.0, 10.0), (-10.0, 10.0), (9.0, _INF)]
        exact = _reference(_factor, rho, limits)
        for shift in range(3):
            with self.subTest(shift=shift):
                order = limits[shift:] + limits[:shift]
                got = normal_box_probability(
                    [0.0] * 3,
                    covariance,
                    [low for low, _ in order],
                    [high for _, high in order],
                )
                self.assertLess(_relative(got.value, exact), 1e-9)

    def test_ordinary_rectangles_are_unchanged(self) -> None:
        """A rectangle around the mean keeps the value of the plain order."""
        rho = 0.4
        covariance = [[1.0 if i == j else rho for j in range(3)] for i in range(3)]
        limits = [(-1.0, 2.0), (-2.5, 0.5), (-0.3, 3.0)]
        exact = _reference(_factor, rho, limits)
        got = normal_box_probability(
            [0.0] * 3,
            covariance,
            [low for low, _ in limits],
            [high for _, high in limits],
        )
        self.assertLess(_relative(got.value, exact), 1e-12)


class MassOutsideTheWindows(unittest.TestCase):
    """The stated error contains what the windows of the levels leave out."""

    def test_rectangle_wider_than_the_window(self) -> None:
        """A square of half width 9 has probability one to sixteen digits.

        The first level stops at 7.5 standard deviations and so the value is
        ``6.4e-14`` below one; the stated error was ``6.7e-16``.
        """
        for rho, half in ((0.5, 9.0), (-0.3, 12.0), (0.0, 30.0)):
            with self.subTest(rho=rho, half=half):
                got = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [-half, -half], [half, half]
                )
                # the complement is below 4 Q(9) = 4.5e-19
                self.assertLessEqual(abs(got.value - 1.0), got.error_estimate)
                self.assertLess(got.error_estimate, 1e-13)

    def test_three_coordinates(self) -> None:
        """Two outer levels: the error of a wide cube is covered."""
        rho = 0.5
        covariance = [[1.0 if i == j else rho for j in range(3)] for i in range(3)]
        got = normal_box_probability([0.0] * 3, covariance, [-10.0] * 3, [10.0] * 3)
        self.assertLessEqual(abs(got.value - 1.0), got.error_estimate)
        self.assertLess(got.error_estimate, 2e-13)

    def test_ordinary_rectangle_has_no_allowance(self) -> None:
        """Limits inside the windows add nothing to the stated error."""
        got = normal_box_probability([0.0, 0.0], _pair(0.5), [-1.0, -2.0], [2.0, 0.5])
        self.assertLess(got.error_estimate, 1e-15)

    def test_tail_value_is_within_its_stated_error(self) -> None:
        """A tail rectangle states an error that covers its true error."""
        for rho, wide, cut in ((0.5, 9.0, 8.0), (0.8, 14.0, 13.0)):
            with self.subTest(rho=rho, wide=wide, cut=cut):
                exact = _reference(_strip, rho, -wide, wide, cut)
                got = normal_box_probability(
                    [0.0, 0.0], _pair(rho), [-wide, cut], [wide, _INF]
                )
                self.assertLessEqual(
                    float(abs(mpmath.mpf(got.value) - exact)), got.error_estimate
                )
                self.assertLess(got.error_estimate, 1e-11 * got.value)


if __name__ == "__main__":
    unittest.main()
