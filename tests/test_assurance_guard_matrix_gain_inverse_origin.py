"""Origin and unit guards for ``matrix_gain_inverse_prediction``.

The inverse prediction ``x = G^-1 (y0 - b)`` of a calibration whose reference
values lie far from zero must not depend on where they lie. A shift ``c`` of
the reference values moves the estimate by ``c`` and leaves its first-order
covariance unchanged; a shift of the readings (and of the new reading by the
same amount) leaves both unchanged; a power-of-two unit multiplies the
estimate by the unit of ``x`` and the covariance by its square.

Expected values: an exact rational evaluation (``fractions.Fraction``) of the
documented first-order formula ``cov(x) = J cov(vec B) J' + M Sigma_0 M'`` for
the exact least-squares fit of the unshifted dyadic data (multiples of 1/1024
below 4, which stay exact doubles after a shift of up to ``2^40``). For
``p = q`` the weight does not matter and the residual ``r`` is zero, so the
columns of ``J`` are ``-G^-1_{.j} (x, 1)_k`` (``A^-1 G' = G^-1``). Nothing in
the oracle is shared with the library.

Tolerances: the covariance and the estimate relative to the shift are compared
with a relative ``1e-9``. The routine performs a few hundred floating-point
operations on quantities of order one and a design of condition number below
``1e3``, about three orders of magnitude of headroom over the rounding; the
bound does not grow with the offset, which is what the tests pin. The
estimate itself carries the rounding of its own value, so ``x - c`` is
compared with an absolute slack of ``2 ulp(c)``.

A fit built the old way (without the centre of the reference values) must keep
giving the value it gave before; the constants of that test are the hex
floats of the unmodified routine.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import (
    MatrixGainFit,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
)

RTOL = 1e-9


def _dyadic(rng: random.Random, count: int) -> list[float]:
    """Return ``count`` multiples of 1/1024 with magnitude at most 4.

    Args:
        rng: Seeded generator.
        count: Number of values.

    Returns:
        The values.

    """
    return [rng.randrange(-4096, 4097) / 1024.0 for _ in range(count)]


def _mat_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact product of two rational matrices.

    Args:
        a: Left factor.
        b: Right factor.

    Returns:
        ``a b``.

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def _transpose(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the transpose of a rational matrix.

    Args:
        a: Matrix.

    Returns:
        ``a'``.

    """
    return [list(r) for r in zip(*a, strict=True)]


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


class ExactInverse:
    """Exact first-order inverse prediction for ``p = q`` and rational data.

    Attributes:
        x: The estimate ``G^-1 (y0 - b)``.
        covariance: ``J cov(vec B) J' + M Sigma_0 M'``.

    """

    def __init__(
        self,
        xs: list[list[float]],
        ys: list[list[float]],
        y0: list[float],
        sigma0: list[list[float]],
    ) -> None:
        """Fit the data exactly and propagate to the new reading.

        Args:
            xs: ``n`` reference vectors of ``q`` values.
            ys: ``n`` readings of ``q`` values.
            y0: The new reading.
            sigma0: Its covariance.

        """
        n, q = len(xs), len(xs[0])
        rows = [[Fraction(v) for v in r] + [Fraction(1)] for r in xs]
        gram_inv = _invert(_mat_mul(_transpose(rows), rows))
        coef = []
        for j in range(q):
            rhs = [
                sum(rows[i][a] * Fraction(ys[i][j]) for i in range(n))
                for a in range(q + 1)
            ]
            coef.append(
                [
                    sum(gram_inv[a][b] * rhs[b] for b in range(q + 1))
                    for a in range(q + 1)
                ]
            )
        gain = [c[:q] for c in coef]
        offset = [c[q] for c in coef]
        resid = [
            [
                Fraction(ys[i][j]) - sum(coef[j][a] * rows[i][a] for a in range(q + 1))
                for i in range(n)
            ]
            for j in range(q)
        ]
        sigma = [
            [
                sum(resid[j][i] * resid[m][i] for i in range(n)) / (n - q - 1)
                for m in range(q)
            ]
            for j in range(q)
        ]
        cov_b = [
            [sigma[j][m] * gram_inv[k][s] for m in range(q) for s in range(q + 1)]
            for j in range(q)
            for k in range(q + 1)
        ]
        ginv = _invert(gain)
        s = [Fraction(y0[j]) - offset[j] for j in range(q)]
        x = [sum(ginv[i][j] * s[j] for j in range(q)) for i in range(q)]
        xt = x + [Fraction(1)]
        cols = []
        for j in range(q):
            for k in range(q + 1):
                cols.append([-ginv[a][j] * xt[k] for a in range(q)])
        jac = _transpose(cols)
        cov_theta = _mat_mul(_mat_mul(jac, cov_b), _transpose(jac))
        m = ginv
        cov_y = _mat_mul(
            _mat_mul(m, [[Fraction(v) for v in r] for r in sigma0]), _transpose(m)
        )
        self.x = x
        self.covariance = [
            [cov_theta[i][k] + cov_y[i][k] for k in range(q)] for i in range(q)
        ]


class InverseOriginBase(unittest.TestCase):
    """Comparison helpers."""

    def check(
        self,
        got_x: tuple[float, ...],
        got_cov: tuple[tuple[float, ...], ...],
        want: ExactInverse,
        *,
        shift: tuple[float, ...] = (),
        unit_x: int = 0,
    ) -> None:
        """Compare an estimate and its covariance with the exact ones.

        Args:
            got_x: Estimate returned by the routine.
            got_cov: Covariance returned by the routine.
            want: Exact result for the unshifted, unscaled data.
            shift: Offsets added to the reference values (default none).
            unit_x: Exponent of the unit of ``x``.

        """
        q = len(got_x)
        for i in range(q):
            c = shift[i] if shift else 0.0
            expected = float(want.x[i] * Fraction(2) ** unit_x)
            slack = 2.0 * math.ulp(abs(c) + abs(expected)) if shift else 0.0
            self.assertLessEqual(
                abs((got_x[i] - c) - expected), RTOL * abs(expected) + slack, f"x[{i}]"
            )
        for i in range(q):
            self.assertGreater(got_cov[i][i], 0.0)
            for k in range(q):
                self.assertEqual(got_cov[i][k], got_cov[k][i])
                ref = math.sqrt(abs(float(want.covariance[i][i]))) * math.sqrt(
                    abs(float(want.covariance[k][k]))
                )
                target = float(want.covariance[i][k] * Fraction(2) ** (2 * unit_x))
                ref = ref * 2.0 ** (2 * unit_x)
                self.assertLessEqual(
                    abs(got_cov[i][k] - target),
                    RTOL * max(ref, abs(target)),
                    f"cov[{i}][{k}]",
                )


class ScalarInverseTests(InverseOriginBase):
    """One input and one channel."""

    def setUp(self) -> None:
        """Draw twelve standards and a new reading."""
        rng = random.Random(3)
        self.x = _dyadic(rng, 12)
        self.y = [
            v / 2.0 + w / 4.0 for v, w in zip(self.x, _dyadic(rng, 12), strict=True)
        ]
        self.y0 = 0.75
        self.s0 = 1.0 / 64.0
        self.want = ExactInverse(
            [[v] for v in self.x], [[v] for v in self.y], [self.y0], [[self.s0]]
        )

    def run_case(self, cx: float, cy: float, *, a: int = 0, b: int = 0) -> None:
        """Fit moved and scaled data, predict, and compare.

        Args:
            cx: Offset added to the reference values.
            cy: Offset added to the readings and to the new reading.
            a: Exponent of the unit of ``x``.
            b: Exponent of the unit of ``y``.

        """
        xs = [math.ldexp(v + cx, a) for v in self.x]
        ys = [math.ldexp(v + cy, b) for v in self.y]
        fit = matrix_gain_fit(xs, ys)
        inv = matrix_gain_inverse_prediction(
            fit,
            [math.ldexp(self.y0 + cy, b)],
            [[math.ldexp(self.s0, 2 * b)]],
        )
        self.check(
            inv.x,
            inv.covariance,
            self.want,
            shift=(math.ldexp(cx, a),) if cx else (),
            unit_x=a,
        )

    def test_unshifted(self) -> None:
        """Without an offset the result is the exact first-order one."""
        self.run_case(0.0, 0.0)

    def test_offsets_of_x(self) -> None:
        """A shift of the reference values moves the estimate and nothing else."""
        for sign in (1.0, -1.0):
            for power in (3, 10, 20, 26, 30, 40):
                with self.subTest(sign=sign, power=power):
                    self.run_case(sign * 2.0**power, 0.0)

    def test_offsets_of_y(self) -> None:
        """A shift of the readings and the new reading changes nothing."""
        for sign in (1.0, -1.0):
            for power in (3, 10, 20, 30, 40):
                with self.subTest(sign=sign, power=power):
                    self.run_case(0.0, sign * 2.0**power)

    def test_both_offsets(self) -> None:
        """Offsets of both at once."""
        for power in (10, 30, 40):
            with self.subTest(power=power):
                self.run_case(2.0**power, -(2.0 ** (power - 3)))

    def test_units(self) -> None:
        """Units 2^a for x and 2^b for y scale the results accordingly."""
        for a, b in ((-500, -500), (-200, 200), (0, 0), (200, -200), (500, 500)):
            with self.subTest(a=a, b=b):
                self.run_case(0.0, 0.0, a=a, b=b)

    def test_fit_carries_its_centre(self) -> None:
        """The fit records its centre and the centred covariance."""
        fit = matrix_gain_fit([v + 2.0**30 for v in self.x], self.y)
        self.assertEqual(len(fit.centre), 1)
        self.assertLessEqual(abs(fit.centre[0] - 2.0**30 - sum(self.x) / 12.0), 1e-3)
        self.assertEqual(len(fit.centred_covariance), 2)
        self.assertEqual(fit.centred_covariance[0][0], fit.covariance[0][0])

    def test_old_style_fit_keeps_its_value(self) -> None:
        """A fit without a centre gives bit for bit the earlier value."""
        fit = MatrixGainFit(
            gain=((0.7,),),
            offset=(0.3,),
            covariance=((0.0123, -0.0041), (-0.0041, 0.0317)),
            error_covariance=((0.5,),),
            error_known=False,
            design_inverse=((0.125, -0.0625), (-0.0625, 0.25)),
            n=10,
            dof=8,
        )
        inv = matrix_gain_inverse_prediction(fit, [1.1], [[0.0625]])
        self.assertEqual(inv.x[0].hex(), OLD_X_HEX)
        self.assertEqual(inv.covariance[0][0].hex(), OLD_COV_HEX)


class TwoChannelInverseTests(InverseOriginBase):
    """Two inputs and two channels with a different offset in every column."""

    def setUp(self) -> None:
        """Draw twelve standards and a new reading."""
        rng = random.Random(11)
        self.x = [_dyadic(rng, 2) for _ in range(12)]
        noise = [_dyadic(rng, 2) for _ in range(12)]
        self.y = [
            [r[0] + r[1] / 2.0 + e[0] / 4.0, -r[0] / 4.0 + 1.5 * r[1] + e[1] / 4.0]
            for r, e in zip(self.x, noise, strict=True)
        ]
        self.y0 = [0.5, -1.0]
        self.s0 = [[1.0 / 64.0, 1.0 / 256.0], [1.0 / 256.0, 1.0 / 32.0]]
        self.want = ExactInverse(self.x, self.y, self.y0, self.s0)

    def test_per_column_offsets(self) -> None:
        """Separate offsets per input and channel keep the covariance."""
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
                inv = matrix_gain_inverse_prediction(
                    fit, [self.y0[0] + cy[0], self.y0[1] + cy[1]], self.s0
                )
                self.check(inv.x, inv.covariance, self.want, shift=cx)

    def test_units(self) -> None:
        """Different units per column scale each entry by its own power of two."""
        ex, ey = (-3, 2), (2, -2)
        xs = [[math.ldexp(a, ex[0]), math.ldexp(b, ex[1])] for a, b in self.x]
        ys = [[math.ldexp(a, ey[0]), math.ldexp(b, ey[1])] for a, b in self.y]
        s0 = [
            [math.ldexp(self.s0[i][k], ey[i] + ey[k]) for k in range(2)]
            for i in range(2)
        ]
        fit = matrix_gain_fit(xs, ys)
        inv = matrix_gain_inverse_prediction(
            fit, [math.ldexp(self.y0[j], ey[j]) for j in range(2)], s0
        )
        for i in range(2):
            self.assertLessEqual(
                abs(inv.x[i] - math.ldexp(float(self.want.x[i]), ex[i])),
                RTOL * abs(inv.x[i]),
            )
            for k in range(2):
                target = math.ldexp(float(self.want.covariance[i][k]), ex[i] + ex[k])
                scale = math.sqrt(
                    abs(math.ldexp(float(self.want.covariance[i][i]), 2 * ex[i]))
                ) * math.sqrt(
                    abs(math.ldexp(float(self.want.covariance[k][k]), 2 * ex[k]))
                )
                self.assertLessEqual(abs(inv.covariance[i][k] - target), RTOL * scale)
            self.assertGreater(inv.covariance[i][i], 0.0)


OLD_X_HEX = "0x1.2492492492492p+0"
OLD_COV_HEX = "0x1.a5b1fa655bff6p-3"

if __name__ == "__main__":
    unittest.main()
