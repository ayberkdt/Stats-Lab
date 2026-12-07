"""Automatic smoothing selection of ``fit_smoothing_spline`` on straight-line data.

When the weighted least-squares line reproduces the data to rounding, every
smoothing value fits the data exactly and the GCV and REML criteria are
degenerate; the smoothest fit is the line itself (effective degrees of
freedom 2, residual variance 0).  The references here are the exact line
``a + b x`` evaluated in rational arithmetic and the closed-form leverage
``w_i (1/W + (x_i - xbar)^2 / Sxx)`` of a weighted straight-line regression.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.smoothing.splines import fit_smoothing_spline

METHODS = ("reml", "gcv")


def _line(a: float, b: float, xs: list[float]) -> list[float]:
    """Return ``a + b x`` at each point, rounded once to a float."""
    return [float(Fraction(a) + Fraction(b) * Fraction(x)) for x in xs]


def _exact(a: float, b: float, x: float) -> Fraction:
    """Return the exact value of ``a + b x`` for float inputs."""
    return Fraction(a) + Fraction(b) * Fraction(x)


class StraightLineDataTests(unittest.TestCase):
    """Noise-free linear and constant data take the straight-line limit."""

    def check_line(self, fit, a: float, b: float, xs: list[float], scale: float):
        """Assert the record is the exact line to rounding."""
        self.assertEqual(fit.smoothing, math.inf)
        self.assertEqual(fit.edf, 2.0)
        self.assertEqual(fit.scale, 0.0)
        self.assertTrue(all(c == 0.0 for c in fit.second_derivatives))
        self.assertAlmostEqual(math.fsum(fit.leverage), 2.0, places=12)
        lo, hi = min(xs), max(xs)
        pts = [lo - (hi - lo), lo, lo + 0.37 * (hi - lo), 0.5 * (lo + hi), hi]
        pts.append(hi + 2.0 * (hi - lo))
        pts.extend(xs)
        for p, v in zip(pts, fit.predict(pts), strict=True):
            err = abs(Fraction(v) - _exact(a, b, p))
            self.assertLessEqual(float(err) / scale, 1e-12, msg=f"x={p!r}")

    def test_default_reml_on_exact_line(self):
        """The default path no longer refuses an exact line (was ValueError)."""
        xs = [float(i) for i in range(10)]
        fit = fit_smoothing_spline(xs, [2.0 * x + 1.0 for x in xs])
        self.assertEqual(fit.method, "reml")
        self.check_line(fit, 1.0, 2.0, xs, 19.0)

    def test_gcv_on_exact_line(self):
        """GCV no longer interpolates with edf 10 and scale 0."""
        xs = [float(i) for i in range(10)]
        fit = fit_smoothing_spline(xs, [2.0 * x + 1.0 for x in xs], method="gcv")
        self.assertEqual(fit.method, "gcv")
        self.check_line(fit, 1.0, 2.0, xs, 19.0)

    def test_constant_data(self):
        """Constant data is the line with slope zero."""
        xs = [float(i) for i in range(10)]
        for method in METHODS:
            fit = fit_smoothing_spline(xs, [3.0] * 10, method=method)
            self.check_line(fit, 3.0, 0.0, xs, 3.0)

    def test_unequal_weights(self):
        """Weights do not change an exact line."""
        rng = random.Random(5)
        xs = [0.0, 0.4, 1.1, 1.5, 2.9, 3.0, 4.7, 5.2]
        ws = [rng.uniform(0.1, 9.0) for _ in xs]
        ys = _line(-1.5, 0.75, xs)
        for method in METHODS:
            fit = fit_smoothing_spline(xs, ys, method=method, weights=ws)
            self.check_line(fit, -1.5, 0.75, xs, 4.0)
            # Leverage of a weighted line: w_i (1/W + (x_i - xbar)^2 / Sxx).
            total = math.fsum(ws)
            xbar = math.fsum(w * x for w, x in zip(ws, xs, strict=True)) / total
            sxx = math.fsum(w * (x - xbar) ** 2 for w, x in zip(ws, xs, strict=True))
            for h, w, x in zip(fit.leverage, ws, xs, strict=True):
                ref = w * (1.0 / total + (x - xbar) ** 2 / sxx)
                self.assertAlmostEqual(h, ref, places=12)

    def test_unordered_input(self):
        """The fit sorts the knots before detecting the line."""
        xs = [5.0, 1.0, 3.0, 0.0, 4.0, 2.0]
        fit = fit_smoothing_spline(xs, [0.5 * x - 2.0 for x in xs])
        self.assertEqual(fit.knots, (0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
        self.check_line(fit, -2.0, 0.5, sorted(xs), 2.0)

    def test_three_points(self):
        """Three collinear points are the smallest accepted size."""
        xs = [0.0, 1.0, 3.0]
        for method in METHODS:
            fit = fit_smoothing_spline(xs, [1.0, 3.0, 7.0], method=method)
            self.check_line(fit, 1.0, 2.0, xs, 7.0)
        with self.assertRaises(ValueError):
            fit_smoothing_spline([0.0, 1.0], [0.0, 1.0])

    def test_band_is_zero_width(self):
        """The Bayesian band of a zero-variance line has zero width."""
        xs = [float(i) for i in range(8)]
        fit = fit_smoothing_spline(xs, [4.0 - x for x in xs])
        band = fit.band()
        for lo, mid, hi in zip(band.lower, band.estimate, band.upper, strict=True):
            self.assertEqual(lo, mid)
            self.assertEqual(hi, mid)

    def test_user_smoothing_unaffected(self):
        """A supplied ``smoothing`` keeps the fixed-lambda path."""
        xs = [float(i) for i in range(10)]
        fit = fit_smoothing_spline(xs, [2.0 * x + 1.0 for x in xs], smoothing=0.5)
        self.assertEqual(fit.method, "fixed")
        self.assertEqual(fit.smoothing, 0.5)
        self.assertLess(fit.edf, 10.0)


class ScaleInvarianceTests(unittest.TestCase):
    """The line test is invariant to shifting and scaling x and y."""

    XS = [float(i) for i in range(10)]

    def smoothing_of(self, xs, ys, method="reml"):
        """Return the selected smoothing of a fit."""
        return fit_smoothing_spline(xs, ys, method=method).smoothing

    def test_linear_at_all_scales(self):
        """Linear data is detected for every x scale, y scale and shift."""
        for xscale in (1e-6, 1.0, 1e6):
            for yscale in (1e-150, 1.0, 1e150):
                for shift in (0.0, 1e3):
                    xs = [xscale * x for x in self.XS]
                    ys = [yscale * (shift + 2.0 * x + 1.0) for x in self.XS]
                    for method in METHODS:
                        with self.subTest(xscale=xscale, yscale=yscale, shift=shift):
                            self.assertEqual(
                                self.smoothing_of(xs, ys, method), math.inf
                            )

    def test_curved_at_all_scales(self):
        """Curved data is never treated as degenerate, at any scale or shift."""
        for xscale in (1e-6, 1.0, 1e6):
            for yscale in (1e-150, 1.0, 1e150):
                for shift in (0.0, 1e3):
                    xs = [xscale * x for x in self.XS]
                    ys = [yscale * (shift + math.sin(0.7 * x)) for x in self.XS]
                    for method in METHODS:
                        with self.subTest(xscale=xscale, yscale=yscale, shift=shift):
                            s = self.smoothing_of(xs, ys, method)
                            self.assertTrue(math.isfinite(s))

    def test_shifted_curvature_is_kept(self):
        """A curvature far above rounding survives a large common offset."""
        ys = [1e6 + 1e-3 * x * x for x in self.XS]
        for method in METHODS:
            self.assertTrue(math.isfinite(self.smoothing_of(self.XS, ys, method)))

    def test_linear_plus_one_curved_point(self):
        """A single off-line point is real structure."""
        ys = [2.0 * x + 1.0 for x in self.XS]
        ys[4] += 1e-6
        for method in METHODS:
            self.assertTrue(math.isfinite(self.smoothing_of(self.XS, ys, method)))
        ys = [2.0 * x + 1.0 for x in self.XS]
        ys[4] += 1.0
        for method in METHODS:
            self.assertTrue(math.isfinite(self.smoothing_of(self.XS, ys, method)))

    def test_random_exact_lines(self):
        """Exact lines with rounded coefficients are detected."""
        rng = random.Random(11)
        for _ in range(200):
            n = rng.randint(3, 30)
            xs = sorted(rng.sample(range(-500, 500), n))
            xs = [0.37 * x + rng.choice((0.0, 1e4)) for x in xs]
            a, b = rng.uniform(-9, 9), rng.uniform(-9, 9)
            ys = _line(a, b, xs)
            self.assertEqual(self.smoothing_of(xs, ys), math.inf)

    def test_noise_above_rounding_is_kept(self):
        """Noise of relative size 1e-12 takes the existing selection path."""
        rng = random.Random(3)
        ys = [2.0 * x + 1.0 + 1e-12 * rng.gauss(0, 1) for x in self.XS]
        for method in METHODS:
            self.assertTrue(math.isfinite(self.smoothing_of(self.XS, ys, method)))


def _noisy(n: int = 10) -> tuple[list[float], list[float]]:
    """Return a fixed noisy curve with a well-determined smoothing choice."""
    rng = random.Random(2)
    xs = [float(i) for i in range(n)]
    return xs, [math.sin(0.7 * x) + 0.1 * x + 0.2 * rng.gauss(0, 1) for x in xs]


def _rel(a: float, b: float) -> float:
    """Return ``|a - b| / |b|`` (``|a|`` when ``b`` is zero)."""
    return abs(a - b) / abs(b) if b != 0.0 else abs(a)


class ScaleEquivarianceTests(unittest.TestCase):
    """The fit is equivariant under scaling of y and of x.

    With ``y -> s y`` the values and second derivatives scale by ``s``, the
    residual variance and the GCV score by ``s^2``, and ``lambda`` and the
    effective degrees of freedom do not change.  With ``x -> c x`` the
    penalty integral of ``g''^2`` scales by ``c^-3``, so the same fit has
    ``lambda -> c^3 lambda``, second derivatives scale by ``c^-2``, and the
    REML criterion changes by ``(n - 2) log 2 (ey - 1.5 ex)`` for power-of-two
    scalings ``2^ey`` and ``2^ex``.
    """

    YEXP = (-500, -2, 0, 3, 498, 505)
    XEXP = (-300, -20, 0, 20, 300)

    def check(self, method: str, ey: int, ex: int, smoothing: float | None = None):
        """Compare a scaled fit with the unscaled one."""
        xs, ys = _noisy()
        ref = fit_smoothing_spline(xs, ys, method=method, smoothing=smoothing)
        sx, sy = math.ldexp(1.0, ex), math.ldexp(1.0, ey)
        lam = None if smoothing is None else smoothing * sx**3
        fit = fit_smoothing_spline(
            [sx * x for x in xs], [sy * y for y in ys], method=method, smoothing=lam
        )
        # A fixed lambda is exactly equivariant; a selected one is found by a
        # golden-section search with tolerance 1e-7 in log lambda, whose path
        # depends on the rounding of the criterion, so the fits agree only to
        # the accuracy of that search (checked at 1e-6).
        tol = 1e-12 if smoothing is not None else 1e-6
        vmax = max(abs(v) for v in ref.values)
        for a, b in zip(fit.values, ref.values, strict=True):
            self.assertLessEqual(abs(a / sy - b) / vmax, tol)
        gmax = max(abs(v) for v in ref.second_derivatives)
        for a, b in zip(fit.second_derivatives, ref.second_derivatives, strict=True):
            self.assertLessEqual(abs(a * sx**2 / sy - b) / gmax, tol)
        self.assertLessEqual(_rel(fit.smoothing / sx**3, ref.smoothing), tol)
        self.assertLessEqual(_rel(fit.edf, ref.edf), tol)
        self.assertLessEqual(_rel(fit.scale / sy**2, ref.scale), tol)
        crit = fit.criterion
        if method == "reml" and smoothing is None:
            shift = (len(xs) - 2) * math.log(2.0) * (ey - 1.5 * ex)
            self.assertLessEqual(abs(crit - shift - ref.criterion), tol)
        elif method == "gcv" or smoothing is not None:
            self.assertLessEqual(_rel(crit / sy**2, ref.criterion), tol)
        self.assertEqual(len(fit.profile), len(ref.profile))
        for (r1, _), (r0, _) in zip(fit.profile, ref.profile, strict=True):
            self.assertLessEqual(abs(r1 - r0 - 3.0 * ex * math.log(2.0)), 1e-9)
        self.assertEqual(fit.knots, tuple(sx * x for x in xs))

    def test_y_scale_selected(self):
        """Selection is equivariant for response scales from 2^-500 to 2^505."""
        for method in METHODS:
            for ey in self.YEXP:
                with self.subTest(method=method, ey=ey):
                    self.check(method, ey, 0)

    def test_x_scale_selected(self):
        """Selection is equivariant for knot scales from 2^-300 to 2^300."""
        for method in METHODS:
            for ex in self.XEXP:
                with self.subTest(method=method, ex=ex):
                    self.check(method, 0, ex)

    def test_joint_scale_selected(self):
        """Selection is equivariant for combined x and y scalings."""
        for method in METHODS:
            for ey, ex in ((498, -20), (-498, 20), (498, 300), (-300, -300)):
                with self.subTest(method=method, ey=ey, ex=ex):
                    self.check(method, ey, ex)

    def test_fixed_smoothing_scaled(self):
        """A supplied lambda is in the units of the data and scales as c^3."""
        for ey, ex in ((0, 0), (498, -20), (-20, 330), (0, -300), (505, 0)):
            with self.subTest(ey=ey, ex=ex):
                self.check("reml", ey, ex, smoothing=0.3)

    def test_decimal_scales(self):
        """Non-power-of-two scales 1e-150, 1e150 (x and y) agree with scale 1."""
        xs, ys = _noisy()
        ref = fit_smoothing_spline(xs, ys, method="gcv")
        for yscale in (1e-150, 1e150):
            for xscale in (1e-6, 1e6):
                fit = fit_smoothing_spline(
                    [xscale * x for x in xs], [yscale * y for y in ys], method="gcv"
                )
                self.assertLessEqual(_rel(fit.edf, ref.edf), 1e-6)
                vmax = max(abs(v) for v in ref.values)
                for a, b in zip(fit.values, ref.values, strict=True):
                    self.assertLessEqual(abs(a / yscale - b) / vmax, 1e-6)

    def test_unrepresentable_variance_is_refused(self):
        """A residual variance beyond the float range raises ValueError."""
        xs, ys = _noisy()
        with self.assertRaisesRegex(ValueError, "representable"):
            fit_smoothing_spline(xs, [1e200 * y for y in ys], method="gcv")

    def test_unrepresentable_smoothing_is_refused(self):
        """A lambda that cannot be stored in the data's units raises ValueError."""
        xs, ys = _noisy()
        for scale in (1e150, 1e-150):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "representable"):
                    fit_smoothing_spline([scale * x for x in xs], ys, method="gcv")
        with self.assertRaisesRegex(ValueError, "representable"):
            fit_smoothing_spline([1e150 * x for x in xs], ys, smoothing=1e-300)


if __name__ == "__main__":
    unittest.main()
