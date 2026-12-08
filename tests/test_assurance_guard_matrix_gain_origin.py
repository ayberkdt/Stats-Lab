"""Origin and unit guards for ``matrix_gain_fit``.

The model is ``y = G x + b + e``. Adding a constant to ``x`` leaves ``G``,
the residuals and ``Sigma_e`` unchanged and moves the offset by ``-G c``;
adding a constant to ``y`` moves only the offset. The augmented design
``(x, 1)`` carries the position of ``x``, so ``(X'X)^-1`` and the
covariance of the stacked coefficients keep their gain block under a shift
of ``x`` and change in the entries that involve the offset; under a shift of
``y`` the whole covariance is unchanged.

Every expected value comes from exact rational arithmetic
(``fractions.Fraction``): a small helper solves the normal equations of the
data exactly as they are passed to the routine, so the oracle shares no code
with the library. The samples are multiples of ``1/1024`` below 4 in
magnitude, which stay exact doubles after an offset of up to ``2^40``.
Rescaling by a power of two is exact, so the expected value at a unit scale
is the exact value at unit scale multiplied by the matching power of two.

Tolerances: a result that is a rational function of the data is compared to
the exact value with a relative error of ``1e-11``. The fit performs a few
dozen floating-point operations on data centred first, each with a relative
error near ``1.1e-16``, on a design of condition number below ``1e3``, so the
bound is about three orders of magnitude above the rounding. The bound does
not grow with the offset, which is what the tests pin. At the extremes of
the double range an absolute slack of two units of the smallest subnormal is
added, because a subnormal result has fewer than 53 significant bits.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import matrix_gain_fit

RTOL = 1e-11
SUBNORMAL_SLACK = 2.0**-1073


def _dyadic(rng: random.Random, count: int) -> list[float]:
    """Return ``count`` multiples of 1/1024 with magnitude at most 4.

    Args:
        rng: Seeded generator.
        count: Number of values.

    Returns:
        The values.

    """
    return [rng.randrange(-4096, 4097) / 1024.0 for _ in range(count)]


def _invert(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse of a square rational matrix.

    Args:
        matrix: Invertible square matrix.

    Returns:
        The inverse, by Gauss-Jordan elimination with row swaps.

    """
    size = len(matrix)
    work = [
        list(row) + [Fraction(int(i == j)) for j in range(size)]
        for i, row in enumerate(matrix)
    ]
    for col in range(size):
        pivot = next(r for r in range(col, size) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(size):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[col], strict=True)
                ]
    return [row[size:] for row in work]


class Exact:
    """Exact least-squares solution of ``y = G x + b`` for rational data.

    Attributes:
        gain: ``p`` by ``q`` gain matrix.
        offset: ``p`` offsets.
        sigma: Residual covariance ``R'R / (n - q - 1)``.
        design_inverse: ``(X'X)^-1`` of the augmented design.

    """

    def __init__(self, xs: list[list[float]], ys: list[list[float]]) -> None:
        """Solve the normal equations of the data exactly.

        Args:
            xs: ``n`` reference vectors.
            ys: ``n`` readings.

        """
        n, q, p = len(xs), len(xs[0]), len(ys[0])
        rows = [[Fraction(v) for v in row] + [Fraction(1)] for row in xs]
        gram = [
            [sum(r[a] * r[b] for r in rows) for b in range(q + 1)] for a in range(q + 1)
        ]
        self.design_inverse = _invert(gram)
        coef = []
        for j in range(p):
            rhs = [
                sum(rows[i][a] * Fraction(ys[i][j]) for i in range(n))
                for a in range(q + 1)
            ]
            coef.append(
                [
                    sum(self.design_inverse[a][b] * rhs[b] for b in range(q + 1))
                    for a in range(q + 1)
                ]
            )
        self.gain = [c[:q] for c in coef]
        self.offset = [c[q] for c in coef]
        resid = [
            [
                Fraction(ys[i][j]) - sum(coef[j][a] * rows[i][a] for a in range(q + 1))
                for i in range(n)
            ]
            for j in range(p)
        ]
        dof = n - q - 1
        self.sigma = [
            [sum(resid[j][i] * resid[m][i] for i in range(n)) / dof for m in range(p)]
            for j in range(p)
        ]
        self.covariance = [
            [
                self.sigma[j][m] * self.design_inverse[k][s]
                for m in range(p)
                for s in range(q + 1)
            ]
            for j in range(p)
            for k in range(q + 1)
        ]


class MatrixGainOriginBase(unittest.TestCase):
    """Comparison helpers shared by the origin and unit tests."""

    def assertClose(
        self,
        got: float,
        want: Fraction | float,
        *,
        rtol: float = RTOL,
        scale: float | None = None,
    ) -> None:
        """Assert ``|got - want| <= rtol * scale + slack`` with a finite ``got``.

        Args:
            got: Computed value.
            want: Exact value.
            rtol: Relative tolerance.
            scale: Magnitude the tolerance refers to; ``|want|`` when omitted.

        """
        self.assertTrue(math.isfinite(got), f"non-finite result {got!r}")
        ref = float(want) if scale is None else scale
        self.assertLessEqual(
            abs(got - float(want)),
            rtol * abs(ref) + SUBNORMAL_SLACK,
            f"got {got!r}, want {float(want)!r}",
        )

    def assertMatrixClose(
        self,
        got: tuple[tuple[float, ...], ...],
        want: list[list[Fraction]],
        *,
        rtol: float = RTOL,
    ) -> None:
        """Assert entrywise closeness, each entry relative to the matrix diagonal.

        Off-diagonal entries of a covariance can be tiny by cancellation, so
        entry ``(i, j)`` is compared relative to ``sqrt(|d_i d_j|)``.

        Args:
            got: Computed matrix.
            want: Exact matrix.
            rtol: Relative tolerance.

        """
        for i, row in enumerate(want):
            for j, value in enumerate(row):
                ref = math.sqrt(abs(float(want[i][i]))) * math.sqrt(
                    abs(float(want[j][j]))
                )
                self.assertClose(
                    got[i][j], value, rtol=rtol, scale=max(ref, abs(float(value)))
                )


class ScalarLineOriginTests(MatrixGainOriginBase):
    """One input, one channel: a line with an offset term."""

    def setUp(self) -> None:
        """Draw twelve standards."""
        rng = random.Random(3)
        self.x = _dyadic(rng, 12)
        self.y = _dyadic(rng, 12)
        self.base = Exact([[v] for v in self.x], [[v] for v in self.y])

    def _fit(self, cx: float, cy: float, **kwargs: object):
        """Fit the data moved by ``cx`` in ``x`` and ``cy`` in ``y``.

        Args:
            cx: Offset added to every reference value.
            cy: Offset added to every reading.
            **kwargs: Extra arguments of the fit.

        Returns:
            The fit and the exact solution of the moved data.

        """
        xs = [v + cx for v in self.x]
        ys = [v + cy for v in self.y]
        return matrix_gain_fit(xs, ys, **kwargs), Exact(
            [[v] for v in xs], [[v] for v in ys]
        )

    def test_unshifted_matches_exact(self) -> None:
        """Without an offset every output agrees with the exact solution."""
        fit, exact = self._fit(0.0, 0.0)
        self.assertClose(fit.gain[0][0], exact.gain[0][0])
        self.assertClose(fit.offset[0], exact.offset[0])
        self.assertClose(fit.error_covariance[0][0], exact.sigma[0][0])
        self.assertMatrixClose(fit.covariance, exact.covariance)
        self.assertMatrixClose(fit.design_inverse, exact.design_inverse)

    def test_x_offset_keeps_gain_and_moves_offset(self) -> None:
        """A shift of ``x`` keeps ``G`` and ``Sigma_e`` and moves ``b`` by ``-G c``."""
        for sign in (1.0, -1.0):
            for power in (3, 10, 20, 26, 30, 40):
                with self.subTest(sign=sign, power=power):
                    c = sign * 2.0**power
                    fit, exact = self._fit(c, 0.0)
                    self.assertClose(fit.gain[0][0], self.base.gain[0][0])
                    self.assertClose(fit.error_covariance[0][0], self.base.sigma[0][0])
                    self.assertClose(fit.covariance[0][0], self.base.covariance[0][0])
                    self.assertClose(
                        fit.design_inverse[0][0], self.base.design_inverse[0][0]
                    )
                    self.assertClose(fit.offset[0], exact.offset[0])
                    self.assertClose(
                        fit.offset[0],
                        self.base.offset[0] - self.base.gain[0][0] * Fraction(c),
                    )
                    self.assertMatrixClose(fit.covariance, exact.covariance)
                    self.assertMatrixClose(fit.design_inverse, exact.design_inverse)

    def test_y_offset_moves_only_the_offset(self) -> None:
        """A shift of ``y`` changes ``b`` by ``c`` and nothing else."""
        for sign in (1.0, -1.0):
            for power in (3, 10, 20, 26, 30, 40):
                with self.subTest(sign=sign, power=power):
                    c = sign * 2.0**power
                    fit, _ = self._fit(0.0, c)
                    self.assertClose(fit.gain[0][0], self.base.gain[0][0])
                    self.assertClose(fit.error_covariance[0][0], self.base.sigma[0][0])
                    self.assertClose(fit.offset[0], self.base.offset[0] + Fraction(c))
                    self.assertMatrixClose(fit.covariance, self.base.covariance)
                    self.assertMatrixClose(fit.design_inverse, self.base.design_inverse)

    def test_common_offset(self) -> None:
        """The same constant added to both ``x`` and ``y`` follows the model."""
        for power in (3, 10, 20, 26, 30, 40):
            with self.subTest(power=power):
                c = 2.0**power
                fit, exact = self._fit(c, c)
                self.assertClose(fit.gain[0][0], self.base.gain[0][0])
                self.assertClose(fit.covariance[0][0], self.base.covariance[0][0])
                self.assertClose(fit.error_covariance[0][0], self.base.sigma[0][0])
                self.assertClose(fit.offset[0], exact.offset[0], scale=c)
                self.assertMatrixClose(fit.covariance, exact.covariance)

    def test_stated_error_covariance_is_not_touched(self) -> None:
        """A stated ``Sigma_e`` is used as given, with the exact design inverse."""
        sigma = 0.25
        for power in (0, 20, 40):
            with self.subTest(power=power):
                fit, exact = self._fit(
                    2.0**power, 2.0**power, error_covariance=[[sigma]]
                )
                self.assertEqual(fit.error_covariance, ((sigma,),))
                for k in range(2):
                    for s in range(2):
                        self.assertClose(
                            fit.covariance[k][s],
                            Fraction(sigma) * exact.design_inverse[k][s],
                            scale=math.sqrt(
                                abs(
                                    float(
                                        exact.design_inverse[k][k]
                                        * exact.design_inverse[s][s]
                                    )
                                )
                            )
                            * sigma,
                        )

    def test_constant_reference_values_still_refused(self) -> None:
        """Equal reference values at any offset leave the design singular."""
        for power in (0, 20, 40):
            with self.subTest(power=power):
                with self.assertRaisesRegex(ValueError, "do not span"):
                    matrix_gain_fit([2.0**power] * 12, self.y)

    def test_unit_scales(self) -> None:
        """Units 2^a for ``x`` and 2^b for ``y`` give the exact scaled solution."""
        pairs = [
            (-531, -531),
            (-500, -500),
            (-200, 200),
            (0, 0),
            (200, -200),
            (500, 500),
        ]
        for a, b in pairs:
            with self.subTest(a=a, b=b):
                fit = matrix_gain_fit(
                    [math.ldexp(v, a) for v in self.x],
                    [math.ldexp(v, b) for v in self.y],
                )
                gain = Fraction(2) ** (b - a) * self.base.gain[0][0]
                self.assertClose(fit.gain[0][0], gain)
                self.assertClose(fit.offset[0], Fraction(2) ** b * self.base.offset[0])
                self.assertClose(
                    fit.covariance[0][0],
                    Fraction(2) ** (2 * (b - a)) * self.base.covariance[0][0],
                )
                self.assertClose(
                    fit.covariance[1][1],
                    Fraction(2) ** (2 * b) * self.base.covariance[1][1],
                )
                self.assertClose(
                    fit.covariance[0][1],
                    Fraction(2) ** (2 * b - a) * self.base.covariance[0][1],
                )
                self.assertClose(
                    fit.error_covariance[0][0],
                    Fraction(2) ** (2 * b) * self.base.sigma[0][0],
                    rtol=1e-3 if b < -500 else RTOL,
                )

    def test_design_inverse_beyond_the_double_range_is_infinite(self) -> None:
        """A design-inverse entry beyond the double range is ``inf``, the rest exact."""
        a = -531
        fit = matrix_gain_fit(
            [math.ldexp(v, a) for v in self.x], [math.ldexp(v, a) for v in self.y]
        )
        self.assertEqual(fit.design_inverse[0][0], math.inf)
        self.assertClose(
            fit.design_inverse[0][1],
            Fraction(2) ** (-a) * self.base.design_inverse[0][1],
        )
        self.assertClose(fit.design_inverse[1][1], self.base.design_inverse[1][1])

    def test_unit_scale_beyond_the_double_range_is_refused(self) -> None:
        """A unit that puts the variance beyond the double range is refused."""
        for a, b in ((531, 531), (664, 664), (-500, 500)):
            with self.subTest(a=a, b=b):
                with self.assertRaisesRegex(ValueError, "representable"):
                    matrix_gain_fit(
                        [math.ldexp(v, a) for v in self.x],
                        [math.ldexp(v, b) for v in self.y],
                    )


class TwoChannelOriginTests(MatrixGainOriginBase):
    """Two inputs, two channels, a different offset in every column."""

    def setUp(self) -> None:
        """Draw twelve standards of two inputs and two readings."""
        rng = random.Random(11)
        self.x = [_dyadic(rng, 2) for _ in range(12)]
        self.y = [_dyadic(rng, 2) for _ in range(12)]
        self.base = Exact(self.x, self.y)

    def test_per_column_offsets(self) -> None:
        """Separate offsets in each input and each channel follow the exact solution."""
        cases = [
            ((2.0**20, -(2.0**30)), (0.0, 0.0)),
            ((0.0, 0.0), (2.0**25, -(2.0**40))),
            ((2.0**40, 2.0**12), (-(2.0**33), 2.0**5)),
        ]
        for cx, cy in cases:
            with self.subTest(cx=cx, cy=cy):
                xs = [[a + cx[0], b + cx[1]] for a, b in self.x]
                ys = [[a + cy[0], b + cy[1]] for a, b in self.y]
                fit = matrix_gain_fit(xs, ys)
                exact = Exact(xs, ys)
                for j in range(2):
                    for k in range(2):
                        self.assertClose(fit.gain[j][k], self.base.gain[j][k])
                    self.assertClose(fit.error_covariance[j][j], self.base.sigma[j][j])
                    self.assertClose(
                        fit.offset[j],
                        exact.offset[j],
                        scale=abs(float(exact.offset[j])) + abs(cy[j]) + 1.0,
                    )
                self.assertClose(
                    fit.error_covariance[0][1],
                    self.base.sigma[0][1],
                    scale=math.sqrt(
                        abs(float(self.base.sigma[0][0] * self.base.sigma[1][1]))
                    ),
                )
                self.assertMatrixClose(fit.covariance, exact.covariance)
                self.assertMatrixClose(fit.design_inverse, exact.design_inverse)

    def test_unit_scales_per_column(self) -> None:
        """Each input and channel unit scales its entries by its own power of two."""
        ex, ey = (-200, 150, 0), (100, -180)
        xs = [[math.ldexp(a, ex[0]), math.ldexp(b, ex[1])] for a, b in self.x]
        ys = [[math.ldexp(a, ey[0]), math.ldexp(b, ey[1])] for a, b in self.y]
        fit = matrix_gain_fit(xs, ys)
        for j in range(2):
            for k in range(2):
                self.assertClose(
                    fit.gain[j][k],
                    Fraction(2) ** (ey[j] - ex[k]) * self.base.gain[j][k],
                )
            self.assertClose(fit.offset[j], Fraction(2) ** ey[j] * self.base.offset[j])
        want = [
            [
                Fraction(2) ** (ey[j] + ey[m] - ex[k] - ex[s])
                * self.base.sigma[j][m]
                * self.base.design_inverse[k][s]
                for m in range(2)
                for s in range(3)
            ]
            for j in range(2)
            for k in range(3)
        ]
        self.assertMatrixClose(fit.covariance, want)


if __name__ == "__main__":
    unittest.main()
