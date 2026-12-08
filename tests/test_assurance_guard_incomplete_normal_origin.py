"""The incomplete-data normal fit must not depend on the origin or unit of a variable.

The maximum-likelihood estimates of the mean and covariance, the inverse
observed information of the mean and its standard errors are equivariant under
``x -> a x + c`` per variable: the covariance scales by ``a_i a_j``, the
standard errors by ``a_i``, nothing else moves. The expected values come from

* exact rational arithmetic for complete data, where the estimate is the sample
  mean and the divisor-``n`` sample covariance
  (:class:`fractions.Fraction`) and the inverse information of the mean is
  exactly ``Sigma / n`` (the likelihood is quadratic in the mean and the
  mean-covariance cross information vanishes at the maximum);
* the closed-form change of the log-likelihood under a change of unit
  ``2^e`` of a variable: it falls by ``e ln 2`` for every observed entry
  (Jacobian of the scaling);
* the unshifted result for incomplete data, where no rational form exists,
  with the tolerances justified at each use.

All data are multiples of ``1/1024`` and all shifts and scales are powers of
two, so the moved data are exact doubles.

References:
    [REF-LITTLE-RUBIN-2019], [REF-DEMPSTER-LAIRD-RUBIN-1977]. Closed forms.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.multivariate.missing import (
    fit_incomplete_multivariate_normal,
    impute_multivariate_normal,
)

OFFSETS = (0.0, 2.0**20, 2.0**30, 2.0**40, -(2.0**40))


def sample_rows(n: int, seed: int, missing: bool) -> list[list[float | None]]:
    """Return ``n`` rows of two correlated variables, some entries missing.

    Entries are multiples of ``1/1024``; when ``missing`` is true about one
    value in five of either variable is ``None`` (never both in one row).

    References:
        [REF-LITTLE-RUBIN-2019]. Test data only.

    """
    rng = random.Random(seed)
    rows: list[list[float | None]] = []
    for i in range(n):
        a = rng.randrange(-4096, 4097) / 1024.0
        b = 0.5 * a + rng.randrange(-4096, 4097) / 2048.0
        row: list[float | None] = [a, b]
        if missing and i % 5 == 2:
            row[0] = None
        elif missing and i % 5 == 4:
            row[1] = None
        rows.append(row)
    return rows


def moved(
    rows: list[list[float | None]], offsets: tuple[float, float], exponent: int
) -> list[list[float | None]]:
    """Return the rows multiplied by ``2**exponent`` and shifted per variable.

    References:
        [REF-LITTLE-RUBIN-2019]. Test data only.

    """
    return [
        [
            None if v is None else math.ldexp(v, exponent) + offsets[j]
            for j, v in enumerate(row)
        ]
        for row in rows
    ]


def exact_complete_moments(
    rows: list[list[float | None]],
) -> tuple[list[Fraction], list[list[Fraction]]]:
    """Return the exact sample mean and divisor-``n`` covariance of complete rows.

    References:
        [REF-MARDIA-KENT-BIBBY-1979, Chapter 3]. Closed form.

    """
    n = len(rows)
    columns = [[Fraction(row[j]) for row in rows] for j in range(2)]  # type: ignore[arg-type]
    mean = [sum(c) / n for c in columns]
    cov = [
        [
            sum(
                (a - mean[i]) * (b - mean[j])
                for a, b in zip(columns[i], columns[j], strict=True)
            )
            / n
            for j in range(2)
        ]
        for i in range(2)
    ]
    return mean, cov


class IncompleteNormalOriginTests(unittest.TestCase):
    """Offsets of the variables change nothing but the mean."""

    def test_complete_data_match_the_exact_moments(self) -> None:
        """Mean, covariance, mean covariance and standard errors, complete data.

        With no missing values the estimate is the exact sample mean and
        divisor-``n`` covariance and the inverse information of the mean is
        ``Sigma / n``. Tolerances: the mean to two units in its last place;
        the covariance to ``1e-12`` relative to its largest entry; the mean
        covariance, a numerical Hessian of a quadratic in the mean, to
        ``1e-7`` relative to its largest entry.
        """
        rows = sample_rows(12, 91, missing=False)
        mean, cov = exact_complete_moments(rows)
        n = len(rows)
        for first in OFFSETS:
            for second in OFFSETS:
                with self.subTest(offsets=(first, second)):
                    fit = fit_incomplete_multivariate_normal(
                        moved(rows, (first, second), 0)
                    )
                    for j, shift in enumerate((first, second)):
                        want = float(mean[j]) + shift
                        self.assertLessEqual(
                            abs(fit.mean[j] - want), 2.0 * math.ulp(want) + 1e-12
                        )
                    peak = max(abs(float(v)) for row in cov for v in row)
                    for i in range(2):
                        for j in range(2):
                            self.assertLessEqual(
                                abs(fit.covariance[i][j] - float(cov[i][j])),
                                1e-12 * peak,
                            )
                    assert fit.mean_covariance is not None
                    assert fit.mean_standard_errors is not None
                    for i in range(2):
                        for j in range(2):
                            self.assertLessEqual(
                                abs(fit.mean_covariance[i][j] - float(cov[i][j]) / n),
                                1e-7 * peak / n,
                            )
                        self.assertAlmostEqual(
                            fit.mean_standard_errors[i]
                            / math.sqrt(float(cov[i][i]) / n),
                            1.0,
                            delta=1e-7,
                        )

    def test_incomplete_data_equal_the_unshifted_fit(self) -> None:
        """Estimates with missing values, shifted per variable, equal the base ones.

        The moments are compared with the unshifted fit: the mean up to the
        shift to two units in its last place plus ``1e-5``; the covariance,
        mean covariance, standard errors and log-likelihood to ``1e-5``
        relative. EM stops when the relative change of the log-likelihood is
        below ``1e-12``, which fixes the parameters only to about ``1e-6``
        because the likelihood is flat at its maximum, so ``1e-5`` is the
        reproducibility of any two EM runs; the offset effect this test
        guards against is ``1.6e-2`` at ``2^40``. The offset effect at ``2^30``
        (``6e-6``) is caught by the exact complete-data test.
        """
        rows = sample_rows(20, 92, missing=True)
        base = fit_incomplete_multivariate_normal(rows)
        assert base.mean_covariance is not None
        assert base.mean_standard_errors is not None
        for first in OFFSETS[1:]:
            for second in (0.0, 2.0**30, -(2.0**40)):
                with self.subTest(offsets=(first, second)):
                    fit = fit_incomplete_multivariate_normal(
                        moved(rows, (first, second), 0)
                    )
                    assert fit.mean_covariance is not None
                    assert fit.mean_standard_errors is not None
                    for j, shift in enumerate((first, second)):
                        want = base.mean[j] + shift
                        self.assertLessEqual(
                            abs(fit.mean[j] - want), 2.0 * math.ulp(want) + 1e-5
                        )
                    for i in range(2):
                        for j in range(2):
                            self.assertAlmostEqual(
                                fit.covariance[i][j] / base.covariance[i][j],
                                1.0,
                                delta=1e-7,
                            )
                            self.assertAlmostEqual(
                                fit.mean_covariance[i][j] / base.mean_covariance[i][j],
                                1.0,
                                delta=1e-5,
                            )
                        self.assertAlmostEqual(
                            fit.mean_standard_errors[i] / base.mean_standard_errors[i],
                            1.0,
                            delta=1e-5,
                        )
                    self.assertAlmostEqual(
                        fit.log_likelihood / base.log_likelihood, 1.0, delta=1e-8
                    )

    def test_start_values_follow_the_data(self) -> None:
        """A start ``(mu, Sigma)`` in the shifted coordinates gives the same fit."""
        rows = sample_rows(20, 93, missing=True)
        base = fit_incomplete_multivariate_normal(rows)
        shift = (2.0**30, -(2.0**20))
        fit = fit_incomplete_multivariate_normal(
            moved(rows, shift, 0),
            initial=(
                [base.mean[0] + shift[0], base.mean[1] + shift[1]],
                base.covariance,
            ),
        )
        for i in range(2):
            self.assertAlmostEqual(
                fit.covariance[i][i] / base.covariance[i][i], 1.0, delta=1e-5
            )

    def test_start_values_are_mapped_into_the_working_coordinates(self) -> None:
        """One EM step from the converged start stays at the converged fit.

        A start left in the original coordinates would sit ``2^30`` away from
        the centred data, and one step could not return to the optimum.
        """
        rows = sample_rows(20, 93, missing=True)
        base = fit_incomplete_multivariate_normal(rows)
        shift = (2.0**30, -(2.0**20))
        try:
            fit = fit_incomplete_multivariate_normal(
                moved(rows, shift, 0),
                initial=(
                    [base.mean[0] + shift[0], base.mean[1] + shift[1]],
                    base.covariance,
                ),
                max_iterations=1,
                standard_errors=False,
            )
        except ValueError:
            self.fail("a mapped start must not need more iterations")
        for i in range(2):
            self.assertAlmostEqual(
                fit.mean[i] - shift[i],
                base.mean[i],
                delta=1e-4 * abs(base.mean[i]) + 1e-4,
            )

    def test_imputation_does_not_see_the_offset(self) -> None:
        """Multiple imputation of shifted data equals the shifted unshifted imputation.

        Same seed, so the same draws; the imputed entries differ by the shift
        to the effect of the EM start (``1e-7`` relative) carried through the
        chain, compared to ``1e-4`` of the spread. Observed entries are
        unchanged exactly.
        """
        rows = sample_rows(20, 94, missing=True)
        base = impute_multivariate_normal(rows, imputations=2, burn_in=5, seed=3)
        shift = (2.0**30, -(2.0**20))
        data = moved(rows, shift, 0)
        got = impute_multivariate_normal(data, imputations=2, burn_in=5, seed=3)
        for k in range(2):
            for i, row in enumerate(data):
                for j, value in enumerate(row):
                    produced = got.datasets[k][i][j]
                    if value is not None:
                        self.assertEqual(produced, value)
                    else:
                        want = base.datasets[k][i][j] + shift[j]
                        self.assertLessEqual(abs(produced - want), 1e-4 * 8.0)


class IncompleteNormalScaleTests(unittest.TestCase):
    """The unit of a variable changes the estimates by exact powers of two."""

    def test_unit_scaling_of_every_estimate(self) -> None:
        """Data times ``2^e``: mean ``2^e``, covariance ``2^(2e)``, errors ``2^e``.

        The log-likelihood changes by ``-e ln 2`` per observed entry (closed
        form), to ``1e-5`` absolute. The estimates are compared to ``1e-5``
        relative (``1e-5`` of the spread for the mean, which may be near
        zero): the data are scaled to a different size inside the EM, and
        scaling shifts the log-likelihood by a constant, so the relative
        stopping rule (``1e-12``) ends the iteration at a different point,
        which fixes the parameters only to about ``1e-6``.
        """
        rows = sample_rows(20, 95, missing=True)
        observed = sum(v is not None for row in rows for v in row)
        base = fit_incomplete_multivariate_normal(rows)
        assert base.mean_covariance is not None
        assert base.mean_standard_errors is not None
        for exponent in (-400, -332, 332, 400):
            with self.subTest(exponent=exponent):
                fit = fit_incomplete_multivariate_normal(
                    moved(rows, (0.0, 0.0), exponent)
                )
                assert fit.mean_covariance is not None
                assert fit.mean_standard_errors is not None
                for j in range(2):
                    self.assertLessEqual(
                        abs(fit.mean[j] - math.ldexp(base.mean[j], exponent)),
                        1e-5 * math.ldexp(4.0, exponent),
                    )
                    self.assertAlmostEqual(
                        fit.mean_standard_errors[j]
                        / math.ldexp(base.mean_standard_errors[j], exponent),
                        1.0,
                        delta=1e-5,
                    )
                    for k in range(2):
                        self.assertAlmostEqual(
                            fit.covariance[j][k]
                            / math.ldexp(base.covariance[j][k], 2 * exponent),
                            1.0,
                            delta=1e-5,
                        )
                        self.assertAlmostEqual(
                            fit.mean_covariance[j][k]
                            / math.ldexp(base.mean_covariance[j][k], 2 * exponent),
                            1.0,
                            delta=1e-5,
                        )
                want = base.log_likelihood - observed * exponent * math.log(2.0)
                self.assertAlmostEqual(fit.log_likelihood, want, delta=1e-5)

    def test_tiny_unit_keeps_the_standard_errors(self) -> None:
        """At unit ``2^-531`` the standard errors keep their value.

        They were off by ``1.6e-3`` relative there (the information matrix
        was formed from squares that underflow). The covariance entries are
        subnormal doubles at this unit and are not compared digit for digit.
        """
        rows = sample_rows(20, 96, missing=True)
        base = fit_incomplete_multivariate_normal(rows)
        assert base.mean_standard_errors is not None
        fit = fit_incomplete_multivariate_normal(moved(rows, (0.0, 0.0), -531))
        assert fit.mean_standard_errors is not None
        for got, want in zip(
            fit.mean_standard_errors, base.mean_standard_errors, strict=True
        ):
            self.assertAlmostEqual(got / math.ldexp(want, -531), 1.0, delta=1e-5)

    def test_unrepresentable_estimates_are_refused_with_a_reason(self) -> None:
        """Variances beyond the float range are refused, not an OverflowError."""
        rows = sample_rows(20, 97, missing=True)
        for exponent in (531, 664, -664):
            with self.subTest(exponent=exponent):
                with self.assertRaisesRegex(ValueError, "representable"):
                    fit_incomplete_multivariate_normal(
                        moved(rows, (0.0, 0.0), exponent)
                    )

    def test_imputation_names_the_scale_instead_of_overflowing(self) -> None:
        """Data of unit ``2^531`` or ``2^-664`` are refused by the imputation."""
        rows = sample_rows(20, 98, missing=True)
        for exponent in (531, -664):
            with self.subTest(exponent=exponent):
                with self.assertRaisesRegex(ValueError, "magnitude"):
                    impute_multivariate_normal(
                        moved(rows, (0.0, 0.0), exponent), imputations=1, burn_in=2
                    )

    def test_constant_variable_is_still_refused_as_constant(self) -> None:
        """A really constant variable keeps the 'constant' reason at any unit."""
        for exponent in (-664, 0, 664):
            with self.subTest(exponent=exponent):
                rows = [[math.ldexp(1.0, exponent), float(i)] for i in range(6)]
                with self.assertRaisesRegex(ValueError, "constant"):
                    fit_incomplete_multivariate_normal(rows)


if __name__ == "__main__":
    unittest.main()
