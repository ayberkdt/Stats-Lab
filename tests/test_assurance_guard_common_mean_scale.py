"""The common-mean fit must not depend on the origin or the unit of the data.

The expected values come from exact rational arithmetic on rows that are
multiples of 1/1024: the mean, the covariance with divisor ``n``, its inverse
by Gauss-Jordan elimination on ``fractions.Fraction``, the common value
``c = 1'S^-1 x_bar / 1'S^-1 1``, the quadratic form ``q`` of the difference
``x_bar - c 1``, the restricted covariance ``S + (x_bar - c)(x_bar - c)'`` and
the two maximised log-likelihoods ``-(n/2)(p log 2 pi + log|S| + p)`` with
``log|S|`` or ``log|S| + log(1 + q)``. A unit ``s = 2**k`` multiplies the mean
and ``c`` by ``s``, the covariances by ``s**2``, leaves ``q`` and the
likelihood-ratio statistic unchanged and lowers both log-likelihoods by
``n p k log 2``.

References:
    [EQ-MEAS-QC-102]. The closed forms of the full and the restricted fit.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.inference.imputation_stacked_lr import fit_common_mean

ROWS = [
    [Fraction(k, 1024) for k in row]
    for row in (
        (1030, 2010, 3150),
        (2057, 2500, 2900),
        (3011, 3990, 4100),
        (4096, 3010, 5200),
        (5130, 5900, 4500),
        (6001, 5100, 6900),
        (7210, 7700, 6100),
        (8190, 6500, 8000),
        (2600, 4300, 3700),
    )
]


def inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse of a small matrix by Gauss-Jordan elimination.

    References:
        [EQ-MEAS-QC-102]. Exact linear algebra on rationals.

    """
    p = len(matrix)
    work = [
        list(matrix[i]) + [Fraction(int(i == j)) for j in range(p)] for i in range(p)
    ]
    for col in range(p):
        pivot = next(r for r in range(col, p) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        for r in range(p):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[col], strict=True)
                ]
    return [row[p:] for row in work]


def log_of(value: Fraction) -> float:
    """Return ``log(value)`` for a positive rational of any size."""
    return math.log(value.numerator) - math.log(value.denominator)


def determinant(matrix: list[list[Fraction]]) -> Fraction:
    """Return the exact determinant by elimination.

    References:
        [EQ-MEAS-QC-102]. Exact linear algebra on rationals.

    """
    p = len(matrix)
    work = [list(r) for r in matrix]
    det = Fraction(1)
    for col in range(p):
        pivot = next(r for r in range(col, p) if work[r][col] != 0)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            det = -det
        det *= work[col][col]
        for r in range(col + 1, p):
            factor = work[r][col] / work[col][col]
            work[r] = [a - factor * b for a, b in zip(work[r], work[col], strict=True)]
    return det


def reference(rows: list[list[Fraction]]) -> dict[str, object]:
    """Return the exact fit of the rows as floats and nested lists of floats.

    References:
        [EQ-MEAS-QC-102]. Closed forms of the full and the common-mean fit.

    """
    n, p = len(rows), len(rows[0])
    mean = [sum(r[j] for r in rows) / n for j in range(p)]
    cov = [
        [sum((r[i] - mean[i]) * (r[j] - mean[j]) for r in rows) / n for j in range(p)]
        for i in range(p)
    ]
    precision = inverse(cov)
    ones = [sum(precision[i]) for i in range(p)]
    c = sum(ones[i] * mean[i] for i in range(p)) / sum(ones)
    diff = [mean[i] - c for i in range(p)]
    q = sum(diff[i] * precision[i][j] * diff[j] for i in range(p) for j in range(p))
    null_cov = [[cov[i][j] + diff[i] * diff[j] for j in range(p)] for i in range(p)]
    log_det = log_of(determinant(cov))
    base = -0.5 * n * (p * math.log(2.0 * math.pi) + log_det + p)
    return {
        "mean": [float(v) for v in mean],
        "cov": [[float(v) for v in r] for r in cov],
        "c": float(c),
        "null_cov": [[float(v) for v in r] for r in null_cov],
        "lr": n * math.log1p(float(q)),
        "loglik": base,
    }


def moved(
    rows: list[list[Fraction]], offset: Fraction, scale: Fraction
) -> list[list[float]]:
    """Return the rows as doubles after ``scale * (x + offset)``."""
    return [[float(scale * (v + offset)) for v in row] for row in rows]


class CommonMeanScaleTest(unittest.TestCase):
    """The restricted and the full fit follow the unit and ignore the origin."""

    def close(self, got: float, want: float, rel: float, what: str) -> None:
        """Assert ``got`` equals ``want`` within the relative tolerance ``rel``."""
        self.assertLessEqual(abs(got - want), rel * abs(want), what)

    def check(
        self, exponent: int, offset: Fraction = Fraction(0), rel: float = 1e-11
    ) -> None:
        """Compare the fit of the moved and scaled rows with the exact one."""
        scale = Fraction(2) ** exponent
        data = moved(ROWS, offset, scale)
        got = fit_common_mean(data)
        unit = reference([[(v + offset) for v in row] for row in ROWS])
        n, p = len(ROWS), len(ROWS[0])
        s = float(scale)
        shift = -n * p * exponent * math.log(2.0)
        for j in range(p):
            self.close(got.mean[j], unit["mean"][j] * s, 2e-16, "mean")
            for k in range(p):
                self.close(
                    got.covariance[j][k], unit["cov"][j][k] * s * s, rel, "covariance"
                )
                self.close(
                    got.null_covariance[j][k],
                    unit["null_cov"][j][k] * s * s,
                    rel,
                    "null covariance",
                )
        self.close(got.null_mean, unit["c"] * s, 1e-15, "common mean")
        self.close(got.lr_statistic, unit["lr"], rel * 100, "statistic")
        self.close(got.loglik, unit["loglik"] + shift, rel * 100, "log-likelihood")
        self.close(
            got.null_loglik,
            unit["loglik"] + shift - 0.5 * unit["lr"],
            rel * 100,
            "restricted log-likelihood",
        )

    def test_ordinary_magnitude(self) -> None:
        """Rows of size one agree with the exact fit."""
        self.check(0)

    def test_offsets(self) -> None:
        """Offsets of 2**30 and 2**40, of either sign, change no spread-based number."""
        for exponent in (30, 40):
            for sign in (1, -1):
                with self.subTest(exponent=exponent, sign=sign):
                    self.check(0, offset=sign * Fraction(2) ** exponent)

    def test_large_units(self) -> None:
        """Rows near 1e100 and 1e150 give the scaled fit."""
        for exponent in (332, 500):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_small_units(self) -> None:
        """Rows near 1e-100 and 1e-150 give the scaled fit."""
        for exponent in (-332, -500):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_covariance_beyond_double_is_named(self) -> None:
        """A covariance that is not a finite double names the quantity."""
        data = moved(ROWS, Fraction(0), Fraction(2) ** 531)
        with self.assertRaisesRegex(ValueError, "covariance"):
            fit_common_mean(data)

    def test_singular_sample_still_refused_in_any_unit(self) -> None:
        """A sample with a repeated column is singular at every scale."""
        for exponent in (0, 332, -332):
            with self.subTest(exponent=exponent):
                s = 2.0**exponent
                rows = [
                    [v * s, v * s, w * s]
                    for v, w in zip(range(1, 8), (3, 1, 4, 1, 5, 9, 2), strict=True)
                ]
                with self.assertRaisesRegex(
                    ValueError, "singular|not positive definite"
                ):
                    fit_common_mean(rows)


if __name__ == "__main__":
    unittest.main()
