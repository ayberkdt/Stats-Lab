"""Straight-line calibration at extreme response scale and with an offset in x.

The references are exact: ``fractions.Fraction`` arithmetic on the float inputs
for the linear least-squares quantities, and a 60-digit ``decimal`` evaluation
of the unified York iteration and of the Fieller quadratic. The Student-t
quantile with four degrees of freedom is solved from its closed-form
distribution function.
"""

from __future__ import annotations

import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from uncertis.measurement.calibration.calibration import ols_line, york_line
from uncertis.measurement.calibration.calibration_nonlinear import (
    calibration_inverse_interval,
    gls_line,
)
from uncertis.measurement.calibration.polynomial import polynomial_calibration

BX = [1, 2, 3, 4, 5.5, 7]
BZ = [2.1, 3.9, 6.2, 7.8, 11.3, 13.9]
BU = [0.1, 0.2, 0.1, 0.5, 0.3, 0.05]
GLS_COV = [
    [0.04, 0.01, 0, 0, 0, 0.002],
    [0.01, 0.09, 0.01, 0, 0, 0],
    [0, 0.01, 0.04, 0.005, 0, 0],
    [0, 0, 0.005, 0.25, 0.02, 0],
    [0, 0, 0, 0.02, 0.09, 0.01],
    [0.002, 0, 0, 0, 0.01, 0.0025],
]
GLS_COV_X = [[0.04 if i == j else 0.01 for j in range(6)] for i in range(6)]
OFFSETS = (0.0, 1e6, 1e9, 1e12)
TOLERANCE = 1e-10


def _rel(value: float, exact: Fraction | Decimal) -> float:
    """Return ``|value - exact| / |exact|`` evaluated exactly."""
    ex = Fraction(exact)
    if ex == 0:
        return float(abs(Fraction(value)))
    return float(abs(Fraction(value) - ex) / abs(ex))


def _exact_ols(x: list[float], z: list[float]) -> dict[str, Fraction]:
    """Return the exact OLS quantities of the float inputs."""
    n = len(x)
    xs = [Fraction(v) for v in x]
    zs = [Fraction(v) for v in z]
    mx, mz = sum(xs) / n, sum(zs) / n
    sxx = sum((a - mx) ** 2 for a in xs)
    sxz = sum((a - mx) * (b - mz) for a, b in zip(xs, zs, strict=True))
    slope = sxz / sxx
    icpt = mz - slope * mx
    rss = sum((b - slope * a - icpt) ** 2 for a, b in zip(xs, zs, strict=True))
    s2 = rss / (n - 2)
    return {
        "slope": slope,
        "intercept": icpt,
        "rss": rss,
        "va": s2 / sxx,
        "vb": s2 * (Fraction(1, n) + mx * mx / sxx),
    }


def _exact_wls(x: list[float], z: list[float], u: list[float]) -> dict[str, Fraction]:
    """Return the exact weighted least-squares quantities (known variances)."""
    xs = [Fraction(v) for v in x]
    zs = [Fraction(v) for v in z]
    w = [1 / Fraction(v) ** 2 for v in u]
    sw = sum(w)
    mx = sum(a * b for a, b in zip(w, xs, strict=True)) / sw
    mz = sum(a * b for a, b in zip(w, zs, strict=True)) / sw
    sxx = sum(wi * (a - mx) ** 2 for wi, a in zip(w, xs, strict=True))
    sxz = sum(wi * (a - mx) * (b - mz) for wi, a, b in zip(w, xs, zs, strict=True))
    slope = sxz / sxx
    icpt = mz - slope * mx
    chi = sum(
        wi * (b - slope * a - icpt) ** 2 for wi, a, b in zip(w, xs, zs, strict=True)
    )
    return {
        "slope": slope,
        "intercept": icpt,
        "S": chi,
        "va": 1 / sxx,
        "vb": 1 / sw + mx * mx / sxx,
    }


def _solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a small rational linear system by Gauss-Jordan elimination."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        p = aug[col][col]
        aug[col] = [v / p for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                f = aug[r][col]
                aug[r] = [a - f * b for a, b in zip(aug[r], aug[col], strict=True)]
    return [aug[i][n] for i in range(n)]


def _exact_gls(
    x: list[float], z: list[float], cov: list[list[float]]
) -> dict[str, Fraction]:
    """Return the exact generalised least-squares line and its covariance."""
    n = len(x)
    c = [[Fraction(v) for v in row] for row in cov]
    cx = _solve(c, [Fraction(v) for v in x])
    c1 = _solve(c, [Fraction(1)] * n)
    cz = _solve(c, [Fraction(v) for v in z])
    xs = [Fraction(v) for v in x]
    zs = [Fraction(v) for v in z]
    n11 = sum(a * b for a, b in zip(xs, cx, strict=True))
    n12 = sum(a * b for a, b in zip(xs, c1, strict=True))
    n22 = sum(c1)
    r1 = sum(a * b for a, b in zip(xs, cz, strict=True))
    r2 = sum(cz)
    det = n11 * n22 - n12 * n12
    slope = (n22 * r1 - n12 * r2) / det
    icpt = (n11 * r2 - n12 * r1) / det
    res = [b - slope * a - icpt for a, b in zip(xs, zs, strict=True)]
    cres = _solve(c, res)
    return {
        "slope": slope,
        "intercept": icpt,
        "S": sum(a * b for a, b in zip(res, cres, strict=True)),
        "va": n22 / det,
        "vb": n11 / det,
    }


def _profiled_objective(
    x: list[float],
    z: list[float],
    cov_z: list[list[float]],
    cov_x: list[list[float]],
    slope: Fraction,
) -> Fraction:
    """Return ``min_b r' (Sz + a^2 Sx)^-1 r`` with ``r = z - a x - b``, exactly."""
    n = len(x)
    omega = [
        [
            Fraction(cov_z[i][j]) + slope * slope * Fraction(cov_x[i][j])
            for j in range(n)
        ]
        for i in range(n)
    ]
    shifted = [Fraction(b) - slope * Fraction(a) for a, b in zip(x, z, strict=True)]
    ones = _solve([row[:] for row in omega], [Fraction(1)] * n)
    weighted = _solve([row[:] for row in omega], shifted[:])
    intercept = sum(weighted) / sum(ones)
    residual = [v - intercept for v in shifted]
    solved = _solve([row[:] for row in omega], residual[:])
    return sum((a * b for a, b in zip(residual, solved, strict=True)), Fraction(0))


def _decimal_york(
    x: list[float],
    z: list[float],
    ux: list[float],
    uz: list[float],
) -> dict[str, Decimal]:
    """Return the York fixed point of the float inputs to about 50 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        n = len(x)
        xs = [Decimal(v) for v in x]
        zs = [Decimal(v) for v in z]
        sx = [Decimal(v) for v in ux]
        sz = [Decimal(v) for v in uz]
        mx = sum(xs, Decimal(0)) / n
        mz = sum(zs, Decimal(0)) / n
        sxx = sum(((v - mx) ** 2 for v in xs), Decimal(0))
        sxz = sum(
            ((a - mx) * (b - mz) for a, b in zip(xs, zs, strict=True)),
            Decimal(0),
        )
        a = sxz / sxx
        for _ in range(4000):
            w = [1 / (sz[i] ** 2 + a * a * sx[i] ** 2) for i in range(n)]
            sw = sum(w, Decimal(0))
            xb = sum((w[i] * xs[i] for i in range(n)), Decimal(0)) / sw
            zb = sum((w[i] * zs[i] for i in range(n)), Decimal(0)) / sw
            u = [v - xb for v in xs]
            v = [t - zb for t in zs]
            beta = [
                w[i] * (u[i] * sz[i] ** 2 + a * v[i] * sx[i] ** 2) for i in range(n)
            ]
            new = sum((w[i] * beta[i] * v[i] for i in range(n)), Decimal(0)) / sum(
                (w[i] * beta[i] * u[i] for i in range(n)), Decimal(0)
            )
            done = abs(new - a) <= Decimal(10) ** -48 * abs(new)
            a = new
            if done:
                break
        w = [1 / (sz[i] ** 2 + a * a * sx[i] ** 2) for i in range(n)]
        sw = sum(w, Decimal(0))
        xb = sum((w[i] * xs[i] for i in range(n)), Decimal(0)) / sw
        zb = sum((w[i] * zs[i] for i in range(n)), Decimal(0)) / sw
        u = [v - xb for v in xs]
        v = [t - zb for t in zs]
        beta = [w[i] * (u[i] * sz[i] ** 2 + a * v[i] * sx[i] ** 2) for i in range(n)]
        adj = [xb + b for b in beta]
        xm = sum((w[i] * adj[i] for i in range(n)), Decimal(0)) / sw
        va = 1 / sum((w[i] * (adj[i] - xm) ** 2 for i in range(n)), Decimal(0))
        b0 = zb - a * xb
        s = sum(
            (w[i] * (zs[i] - a * xs[i] - b0) ** 2 for i in range(n)),
            Decimal(0),
        )
        return {"slope": a, "intercept": b0, "S": s, "va": va}


def _t_quantile_four_dof(probability: Decimal) -> Decimal:
    """Return the Student-t quantile with four degrees of freedom.

    The distribution function is ``1/2 + (3/8) s (1 - s^2 / 12)`` with
    ``s = t / sqrt(1 + t^2 / 4)``; it is inverted by bisection.
    """
    with localcontext() as ctx:
        ctx.prec = 60
        lo, hi = Decimal(0), Decimal(100)
        for _ in range(250):
            mid = (lo + hi) / 2
            s = mid / (1 + mid * mid / 4).sqrt()
            cdf = Decimal("0.5") + Decimal(3) / 8 * s * (1 - s * s / 12)
            if cdf < probability:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2


def _exact_interval(
    x: list[float], z: list[float], z0: float
) -> tuple[Decimal, Decimal]:
    """Return the exact single-use 95 percent Fieller limits of the float inputs."""
    n = len(x)
    ref = _exact_ols(x, z)
    xs = [Fraction(v) for v in x]
    zs = [Fraction(v) for v in z]
    mx, mz = sum(xs) / n, sum(zs) / n
    sxx = sum((a - mx) ** 2 for a in xs)
    with localcontext() as ctx:
        ctx.prec = 60

        def dec(f: Fraction) -> Decimal:
            """Convert a rational number to a decimal."""
            return Decimal(f.numerator) / Decimal(f.denominator)

        t = _t_quantile_four_dof(Decimal("0.975"))
        a = dec(ref["slope"])
        s2 = dec(ref["rss"] / (n - 2))
        num = dec(Fraction(z0) - mz)
        v11 = s2 * (1 + Decimal(1) / n)
        v22 = s2 / dec(sxx)
        t2 = t * t
        qa = a * a - t2 * v22
        qb = -2 * num * a
        qc = num * num - t2 * v11
        disc = (qb * qb - 4 * qa * qc).sqrt()
        r1, r2 = (-qb - disc) / (2 * qa), (-qb + disc) / (2 * qa)
        lo, hi = min(r1, r2), max(r1, r2)
        return dec(mx) + lo, dec(mx) + hi


class OlsOffsetTest(unittest.TestCase):
    """The OLS fit does not depend on an offset of the references."""

    def test_offsets_keep_rss_and_covariance(self) -> None:
        """RSS and the covariance agree with the exact values at every offset."""
        for off in OFFSETS:
            x = [v + off for v in BX]
            fit = ols_line(x, BZ)
            ref = _exact_ols(x, BZ)
            with self.subTest(offset=off):
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), 1e-12)
                self.assertLessEqual(_rel(fit.intercept, ref["intercept"]), 1e-12)
                self.assertLessEqual(_rel(fit.objective, ref["rss"]), TOLERANCE)
                assert fit.covariance is not None
                self.assertLessEqual(_rel(fit.covariance[0][0], ref["va"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.covariance[1][1], ref["vb"]), TOLERANCE)

    def test_large_offsets_keep_rss(self) -> None:
        """Offsets of 1e14 and 1e15 (inputs still on the 1/8 grid) stay exact."""
        for off in (1e14, 1e15):
            x = [v + off for v in BX]
            fit = ols_line(x, BZ)
            ref = _exact_ols(x, BZ)
            with self.subTest(offset=off):
                self.assertLessEqual(_rel(fit.objective, ref["rss"]), TOLERANCE)
                assert fit.covariance is not None
                self.assertLessEqual(_rel(fit.covariance[0][0], ref["va"]), TOLERANCE)


class YorkOffsetTest(unittest.TestCase):
    """The York fit does not depend on an offset of the references."""

    def test_zero_ux_matches_weighted_least_squares(self) -> None:
        """With u_x = 0 the fit is exact weighted least squares."""
        for off in OFFSETS:
            x = [v + off for v in BX]
            fit = york_line(x, BZ, [0.0] * 6, BU)
            ref = _exact_wls(x, BZ, BU)
            with self.subTest(offset=off):
                self.assertTrue(fit.converged)
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), 1e-12)
                self.assertLessEqual(_rel(fit.objective, ref["S"]), TOLERANCE)
                assert fit.covariance is not None
                self.assertLessEqual(_rel(fit.covariance[0][0], ref["va"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.covariance[1][1], ref["vb"]), TOLERANCE)

    def test_positive_ux_converges_at_every_offset(self) -> None:
        """With u_x > 0 the iteration converges to the exact fixed point."""
        ux, uz = [0.1] * 6, [0.2] * 6
        for off in OFFSETS:
            x = [v + off for v in BX]
            fit = york_line(x, BZ, ux, uz)
            ref = _decimal_york(x, BZ, ux, uz)
            with self.subTest(offset=off):
                self.assertTrue(fit.converged)
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.objective, ref["S"]), TOLERANCE)
                assert fit.covariance is not None
                self.assertLessEqual(_rel(fit.covariance[0][0], ref["va"]), TOLERANCE)


class YorkScaleTest(unittest.TestCase):
    """The York slope tolerance is unit free and extreme scales are rescaled."""

    _POWERS = (-150, -100, -50, -15, -9, -3, 0, 3, 9, 50, 100, 150)

    def _check(self, ux: list[float], uz_base: float) -> None:
        """Compare the slope with the fixed point for every scale."""
        for k in self._POWERS:
            sc = 10.0**k
            z = [v * sc for v in BZ]
            uz = [uz_base * sc] * 6
            with self.subTest(scale=sc, ux=ux[0]):
                fit = york_line(BX, z, ux, uz)
                ref = _decimal_york(BX, z, ux, uz)
                self.assertTrue(fit.converged)
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), 1e-12)
                self.assertLessEqual(_rel(fit.objective, ref["S"]), 1e-10)

    def test_both_units_far_below_one(self) -> None:
        """References and indications of size 1e-100 to 1e-200 are rescaled.

        Without the exact power of two the squares underflow and the
        iteration divides by zero.
        """
        for kx, kz in ((-150, -150), (-150, -100), (-100, -150), (-200, -150)):
            sx, sz = 10.0**kx, 10.0**kz
            x = [v * sx for v in BX]
            z = [v * sz for v in BZ]
            ux, uz = [0.3 * sx] * 6, [0.2 * sz] * 6
            with self.subTest(x_scale=sx, z_scale=sz):
                fit = york_line(x, z, ux, uz)
                ref = _decimal_york(x, z, ux, uz)
                self.assertTrue(fit.converged)
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), 1e-12)

    def test_slope_below_the_normal_range_is_refused(self) -> None:
        """A slope that is a subnormal number is refused although its variance is not.

        References spread over ``1e150`` and indications over ``1e-160`` give
        a slope of ``1e-310``, which has fewer than 16 digits in double
        precision. With ``u_z = 1e10`` the variance of the slope is ``1e-281``,
        an ordinary number, so only the check of the slope itself can refuse
        the fit. Indications ten decades larger give a slope of ``1e-300`` and
        are accepted.
        """
        x = [-2e150, -1e150, 0.0, 1e150, 2e150]
        z = [-2e-160, -1e-160, 0.0, 1e-160, 2e-160]
        zero, uz = [0.0] * 5, [1e10] * 5
        for sign in (1.0, -1.0):
            with self.subTest(sign=sign):
                with self.assertRaises(ValueError) as caught:
                    york_line(x, [sign * v for v in z], zero, uz)
                self.assertTrue(
                    str(caught.exception).startswith("slope is not representable"),
                    str(caught.exception),
                )
        fit = york_line(x, [v * 1e10 for v in z], zero, uz)
        self.assertLessEqual(_rel(fit.slope, 1e-300), 1e-12)
        assert fit.covariance is not None
        self.assertLessEqual(_rel(fit.covariance[0][0], 1e-281), 1e-12)

    def test_constant_ux_half(self) -> None:
        """u_x = 0.5 with u_z = 0.2 sc over fifteen decades."""
        self._check([0.5] * 6, 0.2)

    def test_constant_ux_tenth(self) -> None:
        """u_x = 0.1 with u_z = 0.1 sc over three hundred decades."""
        self._check([0.1] * 6, 0.1)

    def test_unit_scale_iterations_stay_small(self) -> None:
        """The relative test does not need more than a few extra iterations."""
        fit = york_line(BX, BZ, [0.5] * 6, [0.2] * 6)
        self.assertTrue(fit.converged)
        self.assertLessEqual(fit.iterations, 12)

    def test_x_scale(self) -> None:
        """Units of x scale the slope and leave S unchanged."""
        for k in (-150, -50, 50, 150):
            sc = 10.0**k
            x = [v * sc for v in BX]
            ux = [0.3 * sc] * 6
            with self.subTest(scale=sc):
                fit = york_line(x, BZ, ux, [0.2] * 6)
                ref = _decimal_york(x, BZ, ux, [0.2] * 6)
                self.assertTrue(fit.converged)
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), 1e-12)


class GlsOffsetTest(unittest.TestCase):
    """The GLS fit with a full indication covariance survives an offset."""

    def test_offsets(self) -> None:
        """Slope, intercept, S and covariance agree with the exact solution."""
        for off in OFFSETS:
            x = [v + off for v in BX]
            fit = gls_line(x, BZ, GLS_COV).line
            ref = _exact_gls(x, BZ, GLS_COV)
            with self.subTest(offset=off):
                self.assertLessEqual(_rel(fit.slope, ref["slope"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.intercept, ref["intercept"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.objective, ref["S"]), TOLERANCE)
                assert fit.covariance is not None
                self.assertLessEqual(_rel(fit.covariance[0][0], ref["va"]), TOLERANCE)
                self.assertLessEqual(_rel(fit.covariance[1][1], ref["vb"]), TOLERANCE)


class GlsReferenceCovarianceScaleTest(unittest.TestCase):
    """The line with a reference covariance does not depend on the units."""

    def _data(
        self, kx: int, kz: int
    ) -> tuple[list[float], list[float], list[list[float]], list[list[float]]]:
        """Return the problem with x in units of ``2^-kx`` and z of ``2^-kz``."""
        px, pz = 2.0**kx, 2.0**kz
        return (
            [v * px for v in BX],
            [v * pz for v in BZ],
            [[c * pz * pz for c in row] for row in GLS_COV],
            [[c * px * px for c in row] for row in GLS_COV_X],
        )

    def test_units_of_x_and_z(self) -> None:
        """Powers of two in the units move slope and intercept by exact factors.

        A slope of ``2^-40`` beside an intercept of order one was not resolved:
        the fit ended with ``converged=False`` and a slope off by per cent.
        """
        base = gls_line(*self._data(0, 0)).line
        self.assertTrue(base.converged)
        for kx, kz in ((20, -20), (30, -10), (-25, 25), (40, 0), (0, -40), (-33, -33)):
            with self.subTest(kx=kx, kz=kz):
                fit = gls_line(*self._data(kx, kz)).line
                self.assertTrue(fit.converged)
                self.assertLessEqual(
                    _rel(fit.slope * 2.0 ** (kx - kz), Fraction(base.slope)), 1e-12
                )
                self.assertLessEqual(
                    _rel(fit.intercept * 2.0 ** (-kz), Fraction(base.intercept)), 1e-12
                )
                self.assertLessEqual(
                    _rel(fit.objective, Fraction(base.objective)), 1e-12
                )

    def test_fitted_slope_is_a_minimiser_of_the_exact_objective(self) -> None:
        """The exact profiled objective is larger one part in a million away."""
        for kx, kz in ((0, 0), (30, -30), (-20, 35)):
            x, z, cov_z, cov_x = self._data(kx, kz)
            fit = gls_line(x, z, cov_z, cov_x).line
            slope = Fraction(fit.slope)
            centre = _profiled_objective(x, z, cov_z, cov_x, slope)
            step = Fraction(1, 10**6)
            with self.subTest(kx=kx, kz=kz):
                self.assertLessEqual(_rel(fit.objective, centre), 1e-9)
                for sign in (-1, 1):
                    moved = _profiled_objective(
                        x, z, cov_z, cov_x, slope * (1 + sign * step)
                    )
                    self.assertGreater(moved, centre)


class IntervalOffsetTest(unittest.TestCase):
    """The inverse interval moves with an offset of the references."""

    def test_limits_follow_the_exact_set(self) -> None:
        """Limits agree with the exact Fieller limits at every offset."""
        for off in OFFSETS:
            x = [v + off for v in BX]
            z0 = 9.0
            lower, upper = _exact_interval(x, BZ, z0)
            iv = calibration_inverse_interval(x, BZ, z0)
            with self.subTest(offset=off):
                self.assertTrue(iv.bounded)
                self.assertLessEqual(_rel(iv.lower, lower), TOLERANCE)
                self.assertLessEqual(_rel(iv.upper, upper), TOLERANCE)

    def test_set_width_does_not_depend_on_the_offset(self) -> None:
        """The Fieller bounds about the mean agree with the exact set.

        The limits themselves are rounded to the spacing of doubles at the
        offset; the bounds about the mean show the width of the set.
        """
        for off in (1e6, 1e9, 1e12):
            x = [v + off for v in BX]
            lower, upper = _exact_interval(x, BZ, 9.0)
            mean = sum(Fraction(v) for v in x) / len(x)
            with localcontext() as ctx:
                ctx.prec = 60
                mean_d = Decimal(mean.numerator) / Decimal(mean.denominator)
                bounds = (lower - mean_d, upper - mean_d)
            iv = calibration_inverse_interval(x, BZ, 9.0)
            assert iv.fieller is not None
            with self.subTest(offset=off):
                self.assertLessEqual(_rel(iv.fieller.bounds[0], bounds[0]), TOLERANCE)
                self.assertLessEqual(_rel(iv.fieller.bounds[1], bounds[1]), TOLERANCE)

    def test_bounds_about_the_mean_with_an_inexact_mean(self) -> None:
        """References whose mean is not a double still give the exact bounds.

        The mean of ``off + (0.1, 0.7, 1.3, 2.9, 4.1, 5.3)`` is rounded at
        ``off = 1e12``; the sum of squares must still come from deviations of
        the exact mean.
        """
        base = [0.1, 0.7, 1.3, 2.9, 4.1, 5.3]
        for off in (1e9, 1e12):
            x = [v + off for v in base]
            lower, upper = _exact_interval(x, BZ, 9.0)
            mean = sum(Fraction(v) for v in x) / len(x)
            with localcontext() as ctx:
                ctx.prec = 60
                mean_d = Decimal(mean.numerator) / Decimal(mean.denominator)
                bounds = (lower - mean_d, upper - mean_d)
            iv = calibration_inverse_interval(x, BZ, 9.0)
            assert iv.fieller is not None
            with self.subTest(offset=off):
                self.assertLessEqual(_rel(iv.fieller.bounds[0], bounds[0]), TOLERANCE)
                self.assertLessEqual(_rel(iv.fieller.bounds[1], bounds[1]), TOLERANCE)

    def test_bounds_about_the_mean_at_a_coarse_offset(self) -> None:
        """References at 1e15 still give the exact bounds about their mean.

        The spacing of doubles there is 0.125, so the rounded mean is far from
        the exact one; deviations must be taken from the exact mean for the sum
        of squares, and the bounds about the mean must still be exact.
        """
        base = [0.1, 0.7, 1.3, 2.9, 4.1, 5.3]
        x = [v + 1e15 for v in base]
        lower, upper = _exact_interval(x, BZ, 9.0)
        mean = sum(Fraction(v) for v in x) / len(x)
        with localcontext() as ctx:
            ctx.prec = 60
            mean_d = Decimal(mean.numerator) / Decimal(mean.denominator)
            bounds = (lower - mean_d, upper - mean_d)
        iv = calibration_inverse_interval(x, BZ, 9.0)
        assert iv.fieller is not None
        self.assertLessEqual(_rel(iv.fieller.bounds[0], bounds[0]), TOLERANCE)
        self.assertLessEqual(_rel(iv.fieller.bounds[1], bounds[1]), TOLERANCE)

    def test_multiple_use_offset(self) -> None:
        """The multiple-use limits shift by the offset."""
        base = calibration_inverse_interval(BX, BZ, 9.0, multiple_use=(0.9, 0.1))
        for off in (1e6, 1e9):
            iv = calibration_inverse_interval(
                [v + off for v in BX], BZ, 9.0, multiple_use=(0.9, 0.1)
            )
            with self.subTest(offset=off):
                self.assertEqual(iv.bounded, base.bounded)
                self.assertLessEqual(abs((iv.lower - off) - base.lower), 1e-6)
                self.assertLessEqual(abs((iv.upper - off) - base.upper), 1e-6)


class IntervalScaleTest(unittest.TestCase):
    """The inverse interval in x does not depend on the unit of z."""

    _POWERS = (-300, -250, -200, -150, -100, -50, -10, 10, 50, 100, 150, 200, 250, 300)

    def test_single_use_scale_invariance(self) -> None:
        """Interval at every scale equals the unit-scale interval, or is refused."""
        lower, upper = _exact_interval(BX, BZ, 9.0)
        for k in self._POWERS:
            sc = 10.0**k
            z = [v * sc for v in BZ]
            with self.subTest(scale=sc):
                try:
                    iv = calibration_inverse_interval(BX, z, 9.0 * sc)
                except ValueError as error:
                    self.assertIn("representable", str(error))
                    continue
                self.assertTrue(iv.bounded)
                self.assertLess(iv.lower, iv.upper)
                self.assertLessEqual(_rel(iv.lower, lower), 1e-12)
                self.assertLessEqual(_rel(iv.upper, upper), 1e-12)

    def test_leading_coefficient_is_reported_in_response_units(self) -> None:
        """The Fieller leading coefficient scales with the square of the unit of z."""
        base = calibration_inverse_interval(BX, BZ, 9.0).fieller
        assert base is not None
        for k in (-150, -100, 100, 150):
            sc = 10.0**k
            z = [v * sc for v in BZ]
            iv = calibration_inverse_interval(BX, z, 9.0 * sc)
            assert iv.fieller is not None
            with self.subTest(scale=sc):
                got = iv.fieller.leading_coefficient / (sc * sc)
                self.assertLessEqual(
                    abs(got - base.leading_coefficient),
                    1e-10 * abs(base.leading_coefficient),
                )

    def test_moderate_scales_are_not_refused(self) -> None:
        """Scales that keep every reported quantity representable succeed."""
        for k in (-150, -100, -50, 50, 100, 150):
            sc = 10.0**k
            z = [v * sc for v in BZ]
            with self.subTest(scale=sc):
                iv = calibration_inverse_interval(BX, z, 9.0 * sc)
                self.assertTrue(iv.bounded)

    def test_multiple_use_scale_invariance(self) -> None:
        """The multiple-use interval does not depend on the unit of z either."""
        base = calibration_inverse_interval(BX, BZ, 9.0, multiple_use=(0.9, 0.1))
        for k in (-200, -100, 100, 200):
            sc = 10.0**k
            z = [v * sc for v in BZ]
            with self.subTest(scale=sc):
                iv = calibration_inverse_interval(
                    BX, z, 9.0 * sc, multiple_use=(0.9, 0.1)
                )
                self.assertEqual(iv.bounded, base.bounded)
                self.assertLessEqual(abs(iv.lower - base.lower), 1e-9)
                self.assertLessEqual(abs(iv.upper - base.upper), 1e-9)


class PolynomialCentreTest(unittest.TestCase):
    """A fit about zero that is refused names the centre."""

    def test_rank_deficient_about_zero_names_center(self) -> None:
        """The refusal points to a fit about the mean when that one works."""
        x = [v + 1e12 for v in BX]
        with self.assertRaises(ValueError) as caught:
            polynomial_calibration(x, BZ, 1)
        self.assertIn("center", str(caught.exception))
        mean = sum(x) / len(x)
        fit = polynomial_calibration(x, BZ, 1, center=mean)
        ref = _exact_ols(x, BZ)
        self.assertLessEqual(_rel(fit.coefficients[1], ref["slope"]), 1e-12)

    def test_genuinely_deficient_design_keeps_plain_message(self) -> None:
        """Equal reference values are still refused without advice on the centre."""
        with self.assertRaises(ValueError) as caught:
            polynomial_calibration([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], 2)
        self.assertNotIn("about their mean", str(caught.exception))

    def test_default_centre_ordinary_fit(self) -> None:
        """An ordinary fit about zero is unchanged and exact."""
        fit = polynomial_calibration(BX, BZ, 1)
        ref = _exact_ols(BX, BZ)
        self.assertLessEqual(_rel(fit.coefficients[1], ref["slope"]), 1e-13)
        self.assertLessEqual(_rel(fit.coefficients[0], ref["intercept"]), 1e-13)


if __name__ == "__main__":
    unittest.main()
