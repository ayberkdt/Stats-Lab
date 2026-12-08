"""Kernel regression and LOESS must not depend on the origin of ``x`` or ``y``.

The leave-one-out score of :func:`kernel_regression` is a sum of squared
prediction errors; a common shift of ``x`` and a common shift of ``y`` leave
it unchanged. The expected values come from exact rational arithmetic
(:class:`fractions.Fraction`): the Epanechnikov kernel ``1 - u^2`` is a
polynomial, so with a dyadic bandwidth the local-constant and local-linear
leave-one-out predictions and their scores are rational numbers. The tricube
weights of LOESS ``(1 - |u|^3)^3`` are rational too when ``u`` is a ratio of
two data differences, so the local-linear LOESS fit is computed exactly. All
data are multiples of ``1/1024`` and all shifts are powers of two, so the
shifted data are exact doubles and the exact answer is the same at every
offset. For the Gaussian kernel, which has no rational form, the relation to
the unshifted result is tested instead.

References:
    [REF-NADARAYA-1964], [REF-FAN-GIJBELS-1996], [REF-CLEVELAND-1979]. The
    estimators are evaluated in closed form with rational numbers.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.smoothing.smoothing import kernel_regression, loess

SHIFTS = (0.0, 2.0**20, 2.0**30, 2.0**40, -(2.0**40))


def dyadic(n: int, seed: int) -> list[float]:
    """Return ``n`` multiples of ``1/1024`` in ``[-4, 4]``.

    References:
        [REF-FAN-GIJBELS-1996]. Test data only.

    """
    rng = random.Random(seed)
    return [rng.randrange(-4096, 4097) / 1024.0 for _ in range(n)]


def exact_epanechnikov_loo_score(
    x: list[float], y: list[float], h: Fraction, degree: int
) -> Fraction:
    """Return the exact leave-one-out score with the Epanechnikov kernel.

    The estimate at ``x_i`` without observation ``i`` is the intercept of the
    kernel-weighted polynomial fit of the other points, weights
    ``1 - u^2`` for ``|u| < 1`` with ``u = (x_k - x_i)/h``.

    References:
        [REF-FAN-GIJBELS-1996]. Equation [EQ-SMOOTH-012] in closed form.

    """
    n = len(x)
    total = Fraction(0)
    for i in range(n):
        u = [(Fraction(x[k]) - Fraction(x[i])) / h for k in range(n)]
        w = [
            1 - v * v if abs(v) < 1 and k != i else Fraction(0) for k, v in enumerate(u)
        ]
        yy = [Fraction(v) for v in y]
        s0 = sum(w)
        t0 = sum(a * b for a, b in zip(w, yy, strict=True))
        if degree == 0:
            value = t0 / s0
        else:
            s1 = sum(a * b for a, b in zip(w, u, strict=True))
            s2 = sum(a * b * b for a, b in zip(w, u, strict=True))
            t1 = sum(a * b * c for a, b, c in zip(w, u, yy, strict=True))
            value = (s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1)
        total += (yy[i] - value) ** 2
    return total / n


def exact_loess_fitted(x: list[float], y: list[float], q: int) -> list[Fraction]:
    """Return the exact local-linear LOESS fit at the data with ``q`` neighbours.

    References:
        [REF-CLEVELAND-1979]. Equation [EQ-SMOOTH-009] in closed form.

    """
    xs = [Fraction(v) for v in x]
    ys = [Fraction(v) for v in y]
    out: list[Fraction] = []
    for x0 in xs:
        h = sorted(abs(v - x0) for v in xs)[q - 1]
        u = [(v - x0) / h for v in xs]
        w = [(1 - abs(t) ** 3) ** 3 if abs(t) < 1 else Fraction(0) for t in u]
        s0 = sum(w)
        s1 = sum(a * b for a, b in zip(w, u, strict=True))
        s2 = sum(a * b * b for a, b in zip(w, u, strict=True))
        t0 = sum(a * b for a, b in zip(w, ys, strict=True))
        t1 = sum(a * b * c for a, b, c in zip(w, u, ys, strict=True))
        out.append((s2 * t0 - s1 * t1) / (s0 * s2 - s1 * s1))
    return out


class KernelRegressionOriginTests(unittest.TestCase):
    """The cross-validation score and the selected bandwidth ignore the origin."""

    def test_exact_score_at_every_origin(self) -> None:
        """Epanechnikov scores equal the exact rational score for any shifts.

        ``x`` and ``y`` are shifted separately and together, and the kernel
        is of degree 0 and 1. The tolerance ``1e-11`` relative: the score is a
        sum of squares of well-conditioned predictions, so rounding costs a
        few units of ``2.2e-16``, not a multiple of the offset.
        """
        x, y = dyadic(14, 31), dyadic(14, 32)
        h = Fraction(6)
        for degree in (0, 1):
            want = float(exact_epanechnikov_loo_score(x, y, h, degree))
            for sx in SHIFTS:
                for sy in SHIFTS:
                    with self.subTest(degree=degree, x_shift=sx, y_shift=sy):
                        fit = kernel_regression(
                            [v + sx for v in x],
                            [v + sy for v in y],
                            bandwidth=float(h),
                            degree=degree,
                            kernel="epanechnikov",
                        )
                        self.assertAlmostEqual(fit.cv_score / want, 1.0, delta=1e-11)

    def test_cv_curve_and_selected_bandwidth_do_not_move(self) -> None:
        """The Gaussian curve of bandwidths and scores equals the unshifted one.

        Compared with the result at no shift. The local-linear determinant
        ``s0 s2 - s1^2`` cancels to about ``1e-8`` of its terms at the first
        bandwidths that have a finite score (indices 5 to 7 of the 25), so
        the score there is itself uncertain by ``1e8 * 2.2e-16`` times a few,
        and gets ``1e-6``; elsewhere ``1e-9``, far above rounding but far
        below the offset effect this test guards against (the score at index 6
        changed by a factor of 23 at ``2^30``).
        """
        x, y = dyadic(14, 33), dyadic(14, 34)
        base = kernel_regression(x, y)
        shifts = (
            (2.0**30, 0.0),
            (0.0, 2.0**30),
            (2.0**40, -(2.0**40)),
            (2.0**26, 2.0**26),
        )
        for sx, sy in shifts:
            with self.subTest(x_shift=sx, y_shift=sy):
                fit = kernel_regression([v + sx for v in x], [v + sy for v in y])
                self.assertEqual(len(fit.cv_curve), len(base.cv_curve))
                for index, ((h, score), (h0, score0)) in enumerate(
                    zip(fit.cv_curve, base.cv_curve, strict=True)
                ):
                    self.assertAlmostEqual(h / h0, 1.0, delta=1e-9)
                    if math.isinf(score0):
                        self.assertEqual(score, score0)
                    else:
                        delta = 1e-6 if index <= 7 else 1e-9
                        self.assertAlmostEqual(score / score0, 1.0, delta=delta)
                self.assertAlmostEqual(fit.bandwidth / base.bandwidth, 1.0, delta=1e-9)

    def test_fitted_values_follow_the_shift_of_y(self) -> None:
        """Fitted values at a shifted ``y`` differ from the base ones by the shift.

        The shifted fitted values are doubles of size ``|shift|``, so each is
        compared to ``base + shift`` within two units of its own last place.
        """
        x, y = dyadic(14, 35), dyadic(14, 36)
        base = kernel_regression(x, y, kernel="epanechnikov", bandwidth=6.0)
        for shift in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(y_shift=shift):
                fit = kernel_regression(
                    [v + 2.0**30 for v in x],
                    [v + shift for v in y],
                    kernel="epanechnikov",
                    bandwidth=6.0,
                )
                for got, want in zip(fit.fitted, base.fitted, strict=True):
                    self.assertLessEqual(
                        abs(got - (want + shift)), 2.0 * math.ulp(got) + 1e-11
                    )

    def test_predict_at_the_data_equals_the_fitted_values(self) -> None:
        """``predict`` at the data points reproduces ``fitted`` far from zero.

        Both go through the same estimate, so they agree to one unit in the
        last place of the (large) fitted values.
        """
        x, y = dyadic(14, 37), dyadic(14, 38)
        for shift in (0.0, 2.0**30, -(2.0**40)):
            with self.subTest(y_shift=shift):
                xs = [v + shift for v in x]
                fit = kernel_regression(
                    xs,
                    [v + shift for v in y],
                    kernel="epanechnikov",
                    bandwidth=6.0,
                )
                for got, want in zip(fit.predict(xs), fit.fitted, strict=True):
                    self.assertLessEqual(abs(got - want), math.ulp(want))


class KernelRegressionScaleTests(unittest.TestCase):
    """The unit of ``x`` or ``y`` does not change the selection or hide the data."""

    def test_unit_of_x_scales_the_bandwidth_only(self) -> None:
        """``x`` times ``2^e``: same scores, bandwidths times ``2^e``.

        The rule-of-thumb bandwidth of ``x`` vanished (reported as a constant
        ``x``) at ``2^-664`` and overflowed at ``2^531``. Every ratio ``(x -
        x0)/h`` is unchanged by an exact power of two, so the scores must
        equal the base ones to rounding (``1e-9``).
        """
        x, y = dyadic(14, 71), dyadic(14, 72)
        base = kernel_regression(x, y)
        for exponent in (-664, -531, 531, 664):
            with self.subTest(exponent=exponent):
                fit = kernel_regression([math.ldexp(v, exponent) for v in x], y)
                for (h, score), (h0, score0) in zip(
                    fit.cv_curve, base.cv_curve, strict=True
                ):
                    self.assertAlmostEqual(
                        h / math.ldexp(h0, exponent), 1.0, delta=1e-9
                    )
                    if math.isinf(score0):
                        self.assertEqual(score, score0)
                    else:
                        self.assertAlmostEqual(score / score0, 1.0, delta=1e-6)

    def test_unit_of_y_scales_the_scores_by_its_square(self) -> None:
        """``y`` times ``2^e``: scores times ``2^(2e)``, fitted values times ``2^e``."""
        x, y = dyadic(14, 73), dyadic(14, 74)
        base = kernel_regression(x, y, kernel="epanechnikov", bandwidth=6.0)
        for exponent in (-531, -300, 300):
            with self.subTest(exponent=exponent):
                fit = kernel_regression(
                    x,
                    [math.ldexp(v, exponent) for v in y],
                    kernel="epanechnikov",
                    bandwidth=6.0,
                )
                self.assertAlmostEqual(
                    fit.cv_score / math.ldexp(base.cv_score, 2 * exponent),
                    1.0,
                    delta=1e-12,
                )
                for got, want in zip(fit.fitted, base.fitted, strict=True):
                    self.assertAlmostEqual(
                        got / math.ldexp(want, exponent), 1.0, delta=1e-12
                    )

    def test_unrepresentable_score_is_refused_with_a_reason(self) -> None:
        """Squared errors beyond the float range are refused, not an OverflowError."""
        x, y = dyadic(14, 75), dyadic(14, 76)
        with self.assertRaisesRegex(ValueError, "representable"):
            kernel_regression(
                x, [math.ldexp(v, 531) for v in y], kernel="epanechnikov", bandwidth=6.0
            )

    def test_constant_x_is_still_refused_as_constant(self) -> None:
        """A really constant ``x`` keeps the 'constant' reason at every scale."""
        for exponent in (-664, 0, 664):
            with self.subTest(exponent=exponent):
                with self.assertRaisesRegex(ValueError, "constant"):
                    kernel_regression(
                        [math.ldexp(2.0, exponent)] * 5, [1.0, 2.0, 3.0, 4.0, 5.0]
                    )


class LoessOriginTests(unittest.TestCase):
    """LOESS fitted values are right to the rounding of the fitted values."""

    def test_fitted_and_residuals_against_the_exact_fit(self) -> None:
        """Local-linear fit at shifts of ``x`` and ``y`` up to ``2**40``.

        The exact fit is rational. A fitted value is a double of the size of
        the shift, so it can be right to half a unit in its last place; the
        test allows one unit (``math.ulp``) plus ``1e-12`` for the part that
        does not grow with the shift. The residual is formed on the centred
        responses, so it does not inherit that rounding and gets ``1e-12``.
        """
        x, y = dyadic(16, 41), dyadic(16, 42)
        span = 0.5
        q = 8
        exact = exact_loess_fitted(x, y, q)
        for sx in SHIFTS:
            for sy in SHIFTS:
                with self.subTest(x_shift=sx, y_shift=sy):
                    fit = loess([v + sx for v in x], [v + sy for v in y], span=span)
                    for i, (got, want) in enumerate(
                        zip(fit.fitted, exact, strict=True)
                    ):
                        target = float(want) + sy
                        allowed = math.ulp(got) + 1e-12
                        self.assertLessEqual(
                            abs(got - target), allowed, msg=f"fitted {i}"
                        )
                        residual = y[i] - float(want)
                        self.assertLessEqual(
                            abs(fit.residuals[i] - residual),
                            1e-12,
                            msg=f"residual {i}",
                        )

    def test_predict_at_the_data_equals_the_fitted_values(self) -> None:
        """``predict`` at the data points reproduces ``fitted`` far from zero."""
        x, y = dyadic(16, 43), dyadic(16, 44)
        for shift in (0.0, 2.0**30, -(2.0**40)):
            with self.subTest(y_shift=shift):
                xs = [v + shift for v in x]
                fit = loess(xs, [v + shift for v in y], span=0.5)
                for got, want in zip(fit.predict(xs), fit.fitted, strict=True):
                    self.assertLessEqual(abs(got - want), math.ulp(want))

    def test_robustness_iterations_do_not_see_the_offset(self) -> None:
        """Bisquare iterations give the same weights at any offset of ``y``.

        The robustness weights depend only on the residuals, which do not
        change with a shift of ``y``; the exact shifts used here are exact in
        the data, so the weights must agree with the unshifted ones to ``1e-9``.
        """
        x = dyadic(16, 45)
        noise = dyadic(16, 46)
        y = [0.25 * v + round(e) / 128.0 for v, e in zip(x, noise, strict=True)]
        y[3] += 40.0
        base = loess(x, y, span=0.5, robustness_iterations=2)
        for shift in (2.0**30, -(2.0**40)):
            with self.subTest(y_shift=shift):
                fit = loess(
                    x, [v + shift for v in y], span=0.5, robustness_iterations=2
                )
                for got, want in zip(
                    fit.robustness_weights, base.robustness_weights, strict=True
                ):
                    self.assertAlmostEqual(got, want, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
