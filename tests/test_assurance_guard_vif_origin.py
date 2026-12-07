"""Variance inflation factors must not depend on the origin or the unit of a column.

``VIF_j = 1 / (1 - R_j^2)`` where ``R_j^2`` is the centred coefficient of
determination of column ``j`` on an intercept and the other columns. Adding a
constant to a column, or multiplying it by a positive constant, leaves it
unchanged. The expected values come from exact rational arithmetic: with
``S`` the matrix of centred cross-products of the columns, ``VIF_j`` is
``S_jj * (S^-1)_jj``, computed here with :class:`fractions.Fraction` on the
unshifted, unscaled data. Every shift and scale used below is a power of two
and every datum a multiple of ``1/1024`` of small magnitude, so the shifted
and scaled columns are exact doubles and the exact answer is the same for all
of them.

References:
    [REF-MONTGOMERY-PECK-VINING-2021, Chapter 9]. The exact VIF is the
    diagonal of the inverse correlation matrix.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.regression.linear_models import (
    fit_linear_model,
    variance_inflation_factors,
)


def dyadic_columns(rows: int, columns: int, seed: int) -> list[list[float]]:
    """Return ``columns`` columns of ``rows`` multiples of ``1/1024`` in ``[-4, 4]``.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapter 9]. Test data only.

    """
    rng = random.Random(seed)
    return [
        [rng.randrange(-4096, 4097) / 1024.0 for _ in range(rows)]
        for _ in range(columns)
    ]


def exact_vifs(columns: list[list[float]]) -> list[Fraction]:
    """Return the exact variance inflation factors of the columns.

    The centred cross-product matrix ``S`` is inverted by Gauss-Jordan
    elimination in rational arithmetic; ``VIF_j = S_jj (S^-1)_jj``.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapter 9]. Closed form.

    """
    size = len(columns)
    n = len(columns[0])
    exact = [[Fraction(v) for v in column] for column in columns]
    means = [sum(column) / n for column in exact]
    cross = [
        [
            sum(
                (a - means[i]) * (b - means[j])
                for a, b in zip(exact[i], exact[j], strict=True)
            )
            for j in range(size)
        ]
        for i in range(size)
    ]
    augmented = [
        row[:] + [Fraction(int(i == j)) for j in range(size)]
        for i, row in enumerate(cross)
    ]
    for col in range(size):
        pivot = next(r for r in range(col, size) if augmented[r][col] != 0)
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        scale = augmented[col][col]
        augmented[col] = [value / scale for value in augmented[col]]
        for r in range(size):
            if r != col and augmented[r][col] != 0:
                factor = augmented[r][col]
                augmented[r] = [
                    a - factor * b
                    for a, b in zip(augmented[r], augmented[col], strict=True)
                ]
    return [cross[j][j] * augmented[j][size + j] for j in range(size)]


def as_rows(columns: list[list[float]]) -> list[list[float]]:
    """Return the row-wise design for column-wise data.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapter 9]. Test data only.

    """
    return [list(row) for row in zip(*columns, strict=True)]


def moved(
    columns: list[list[float]], offsets: list[float], scales: list[float]
) -> list[list[float]]:
    """Return each column multiplied by its scale and then shifted by its offset.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapter 9]. Test data only.

    """
    return [
        [scale * v + offset for v in column]
        for column, offset, scale in zip(columns, offsets, scales, strict=True)
    ]


class VarianceInflationOriginTests(unittest.TestCase):
    """The factors of a design do not move with the origin or the unit of a column."""

    def assert_close_to_exact(
        self, columns: list[list[float]], offsets: list[float], scales: list[float]
    ) -> None:
        """Compare the factors of the moved columns with the exact ones.

        The tolerance is ``1e-11`` relative: the exact factors are about 1 to
        3 here (conditioning of order 1), so a backward-stable computation on
        centred data loses a few units of ``2.2e-16``, far less than ``1e-11``.
        """
        exact = exact_vifs(columns)
        design = as_rows(moved(columns, offsets, scales))
        result = variance_inflation_factors(design)
        for j, want in enumerate(exact):
            with self.subTest(column=j):
                got = result[f"x{j}"]
                self.assertTrue(math.isfinite(got), msg=repr(result))
                self.assertAlmostEqual(got / float(want), 1.0, delta=1e-11)

    def test_offsets_up_to_two_to_the_forty(self) -> None:
        """Two columns, each shifted by 0 and by +-2^k for k up to 40."""
        columns = dyadic_columns(12, 2, seed=3)
        for exponent in (0, 3, 20, 26, 30, 40):
            for sign in (1.0, -1.0):
                offset = sign * 2.0**exponent
                with self.subTest(offset=offset):
                    self.assert_close_to_exact(columns, [offset, offset], [1.0, 1.0])

    def test_different_offsets_per_column(self) -> None:
        """Each column carries its own offset, of either sign and size."""
        columns = dyadic_columns(12, 3, seed=5)
        for offsets in ([2.0**40, -(2.0**33), 7.0], [0.0, 2.0**40, 2.0**20]):
            with self.subTest(offsets=offsets):
                self.assert_close_to_exact(columns, offsets, [1.0, 1.0, 1.0])

    def test_scale_per_column(self) -> None:
        """Each column is multiplied by a power of two from 2^-500 to 2^500."""
        columns = dyadic_columns(12, 2, seed=7)
        for first in (-500, -64, 0, 64, 500, 1020):
            for second in (-500, 0, 500, 1020):
                with self.subTest(exponents=(first, second)):
                    self.assert_close_to_exact(
                        columns, [0.0, 0.0], [2.0**first, 2.0**second]
                    )

    def test_scale_and_offset_together(self) -> None:
        """A scaled column far from zero keeps its factor."""
        columns = dyadic_columns(12, 2, seed=9)
        for exponent in (-200, 0, 200):
            scale = 2.0**exponent
            with self.subTest(exponent=exponent):
                self.assert_close_to_exact(
                    columns, [2.0**40 * scale, -(2.0**30) * scale], [scale, scale]
                )

    def test_columns_near_the_largest_double(self) -> None:
        """Columns whose sums overflow keep their factors.

        Values ``2^1022 + 2^980 v`` are exact doubles (the spacing at ``2^1022``
        is ``2^970``), but twelve of them add up beyond the float range.
        """
        columns = dyadic_columns(12, 2, seed=15)
        self.assert_close_to_exact(
            columns, [2.0**1022, 2.0**1022], [2.0**980, 2.0**980]
        )

    def test_single_predictor_is_one(self) -> None:
        """One predictor, however far from zero, has factor 1 (R^2 = 0)."""
        column = dyadic_columns(10, 1, seed=11)[0]
        for offset in (0.0, 2.0**40):
            with self.subTest(offset=offset):
                design = [[offset + v] for v in column]
                self.assertEqual(variance_inflation_factors(design), {"x0": 1.0})

    def test_exact_dependence_is_infinite_at_every_origin(self) -> None:
        """A column equal to a combination of the others and a constant gives inf.

        ``x2 = 2 x0 - 3 x1 + 5`` is exact in binary fractions, so the three
        columns are dependent whatever their origins, and each factor is inf.
        """
        x0, x1 = dyadic_columns(12, 2, seed=13)
        x2 = [2.0 * a - 3.0 * b + 5.0 for a, b in zip(x0, x1, strict=True)]
        for offset in (0.0, 2.0**40):
            with self.subTest(offset=offset):
                design = as_rows([[v + offset for v in c] for c in (x0, x1, x2)])
                result = variance_inflation_factors(design)
                self.assertEqual(
                    result, {"x0": math.inf, "x1": math.inf, "x2": math.inf}
                )

    def test_independent_columns_far_from_zero_are_not_infinite(self) -> None:
        """Offset alone never makes a column look dependent on the constant."""
        columns = dyadic_columns(12, 2, seed=3)
        design = as_rows(moved(columns, [2.0**40, 2.0**40], [1.0, 1.0]))
        for name, value in variance_inflation_factors(design).items():
            with self.subTest(column=name):
                self.assertLess(value, 2.0)


def exact_least_squares(
    rows: list[list[float]], response: list[float]
) -> tuple[list[Fraction], list[Fraction], list[Fraction], list[list[Fraction]]]:
    """Return coefficients, residuals, leverages and ``(X'X)^-1`` in exact arithmetic.

    The normal equations are solved by Gauss-Jordan elimination on
    ``[X'X | I]`` with :class:`fractions.Fraction`; the leverage of row ``i``
    is ``x_i' (X'X)^-1 x_i``.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapters 3 and 6]. Closed forms.

    """
    p = len(rows[0])
    exact = [[Fraction(v) for v in row] for row in rows]
    target = [Fraction(v) for v in response]
    gram = [
        [sum(r[i] * r[j] for r in exact) for j in range(p)]
        + [Fraction(int(i == j)) for j in range(p)]
        for i in range(p)
    ]
    for col in range(p):
        pivot = next(r for r in range(col, p) if gram[r][col] != 0)
        gram[col], gram[pivot] = gram[pivot], gram[col]
        scale = gram[col][col]
        gram[col] = [value / scale for value in gram[col]]
        for r in range(p):
            if r != col and gram[r][col] != 0:
                factor = gram[r][col]
                gram[r] = [
                    a - factor * b for a, b in zip(gram[r], gram[col], strict=True)
                ]
    inverse = [row[p:] for row in gram]
    moment = [
        sum(r[i] * t for r, t in zip(exact, target, strict=True)) for i in range(p)
    ]
    beta = [sum(inverse[i][j] * moment[j] for j in range(p)) for i in range(p)]
    residuals = [
        t - sum(b * x for b, x in zip(beta, r, strict=True))
        for r, t in zip(exact, target, strict=True)
    ]
    leverages = [
        sum(r[i] * inverse[i][j] * r[j] for i in range(p) for j in range(p))
        for r in exact
    ]
    return beta, residuals, leverages, inverse


class InterceptFitOriginTests(unittest.TestCase):
    """A fit with an intercept does not lose digits to a predictor far from zero."""

    def check(self, offsets: tuple[float, float], constant: float) -> None:
        """Compare coefficients, residuals, leverages and errors with the exact fit.

        The reference is the exact least-squares fit of the same doubles. The
        problem is mildly conditioned once centred, so each quantity must agree
        to ``1e-11`` relative to its own size (residuals: relative to the
        largest residual), not to the offset.
        """
        a, b, y = dyadic_columns(12, 3, seed=21)
        rows = [
            [constant, offsets[0] + u, offsets[1] + v]
            for u, v in zip(a, b, strict=True)
        ]
        beta, residuals, leverages, inverse = exact_least_squares(rows, y)
        rss = sum(e * e for e in residuals)
        sigma2 = rss / (len(rows) - 3)
        fit = fit_linear_model(rows, y)
        for j in range(3):
            with self.subTest(quantity="coefficient", j=j):
                self.assertAlmostEqual(
                    fit.coefficients[j] / float(beta[j]), 1.0, delta=1e-11
                )
            with self.subTest(quantity="standard error", j=j):
                want = math.sqrt(float(sigma2 * inverse[j][j]))
                self.assertAlmostEqual(fit.standard_errors[j] / want, 1.0, delta=1e-11)
        peak = max(abs(float(e)) for e in residuals)
        for i, (got, want) in enumerate(zip(fit.residuals, residuals, strict=True)):
            with self.subTest(quantity="residual", i=i):
                self.assertLessEqual(abs(got - float(want)), 1e-11 * peak)
        for i, (got, want) in enumerate(zip(fit.leverage, leverages, strict=True)):
            with self.subTest(quantity="leverage", i=i):
                self.assertAlmostEqual(got / float(want), 1.0, delta=1e-11)
        for i, (got, e, h) in enumerate(
            zip(fit.standardized_residuals, residuals, leverages, strict=True)
        ):
            with self.subTest(quantity="standardized residual", i=i):
                want = float(e) / math.sqrt(float(sigma2 * (1 - h)))
                self.assertLessEqual(abs(got - want), 1e-11 * (1.0 + abs(want)))

    def test_offsets_of_both_signs_and_sizes(self) -> None:
        """Both predictors shifted by 2^k for k in 20, 30, 40 (either sign)."""
        for exponent in (20, 30, 40):
            for sign in (1.0, -1.0):
                offset = sign * 2.0**exponent
                with self.subTest(offset=offset):
                    self.check((offset, offset), 1.0)

    def test_different_offsets_and_a_constant_other_than_one(self) -> None:
        """The constant column holds 2; the predictors have different offsets."""
        self.check((2.0**40, -(2.0**27)), 2.0)

    def test_unshifted_data_still_fit_exactly(self) -> None:
        """Neighbouring case: offsets 0 and 8 keep their accuracy."""
        for offset in (0.0, 8.0):
            with self.subTest(offset=offset):
                self.check((offset, offset), 1.0)


if __name__ == "__main__":
    unittest.main()
