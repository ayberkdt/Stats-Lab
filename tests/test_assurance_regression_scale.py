"""Linear regression at extreme response scale and with an offset response.

References are exact: normal equations solved in rational arithmetic on the
float inputs, with square roots taken by integer arithmetic.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.regression.glm import fit_glm
from uncertis.stats.inference.regression.least_squares import (
    fit_simple_linear_regression,
)
from uncertis.stats.inference.regression.linear_models import fit_linear_model


def _fraction_sqrt(value: Fraction) -> float:
    """Return the correctly scaled square root of a non-negative fraction."""
    if value == 0:
        return 0.0
    shift = 0
    scaled = value
    while scaled >= 4:
        scaled /= 4
        shift += 1
    while scaled < 1:
        scaled *= 4
        shift -= 1
    return math.ldexp(math.sqrt(float(scaled)), shift)


def _fraction_to_float(value: Fraction) -> float:
    """Round a fraction to a float without overflow or premature underflow."""
    if value == 0:
        return 0.0
    sign = -1.0 if value < 0 else 1.0
    magnitude = abs(value)
    shift = 0
    while magnitude >= 2:
        magnitude /= 2
        shift += 1
    while magnitude < 1:
        magnitude *= 2
        shift -= 1
    return sign * math.ldexp(float(magnitude), shift)


def _solve(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction]:
    """Solve a small linear system exactly by Gauss-Jordan elimination."""
    size = len(rhs)
    work = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if work[r][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        lead = work[col][col]
        work[col] = [v / lead for v in work[col]]
        for r in range(size):
            if r != col and work[r][col] != 0:
                factor = work[r][col]
                work[r] = [
                    a - factor * b for a, b in zip(work[r], work[col], strict=True)
                ]
    return [work[i][size] for i in range(size)]


def _exact_ols(rows: list[list[float]], y: list[float]) -> dict[str, object]:
    """Exact OLS summary of float inputs, as Fractions."""
    n, p = len(rows), len(rows[0])
    x = [[Fraction(v) for v in row] for row in rows]
    yy = [Fraction(v) for v in y]
    gram = [
        [sum(x[i][a] * x[i][b] for i in range(n)) for b in range(p)] for a in range(p)
    ]
    inverse = [
        _solve(gram, [Fraction(int(a == b)) for b in range(p)]) for a in range(p)
    ]
    beta = _solve(gram, [sum(x[i][a] * yy[i] for i in range(n)) for a in range(p)])
    resid = [yy[i] - sum(beta[a] * x[i][a] for a in range(p)) for i in range(n)]
    rss = sum(r * r for r in resid)
    mean = sum(yy) / n
    tss = sum((v - mean) ** 2 for v in yy)
    sigma2 = rss / (n - p)
    return {
        "beta": beta,
        "se": [_fraction_sqrt(sigma2 * inverse[j][j]) for j in range(p)],
        "rss": rss,
        "tss": tss,
        "r2": 1 - rss / tss,
        "leverage": [
            sum(x[i][a] * inverse[a][b] * x[i][b] for a in range(p) for b in range(p))
            for i in range(n)
        ],
    }


def _relative(value: float, reference: float) -> float:
    """Relative error of a float against an exact float reference."""
    if reference == 0.0:
        return abs(value)
    return abs(value - reference) / abs(reference)


def _data(seed: int = 8, n: int = 20) -> tuple[list[float], list[float]]:
    """Predictors and a unit-scale response ``1 + 2x + noise``."""
    rng = random.Random(seed)
    x = [rng.random() for _ in range(n)]
    base = [1.0 + 2.0 * a + rng.gauss(0.0, 0.1) for a in x]
    return x, base


class ResponseScaleLinearModelTest(unittest.TestCase):
    """Fits are equivariant in the response scale over the representable range."""

    def test_scaled_fit_matches_unit_scale_fit(self) -> None:
        """Coefficients and errors scale with s; t, p, R^2, F, leverage do not."""
        x, base = _data()
        rows = [[1.0, a] for a in x]
        unit = fit_linear_model(rows, base)
        for scale in (1e-150, 1e-120, 1e-100, 1e100, 1e120, 1e150):
            with self.subTest(scale=scale):
                y = [v * scale for v in base]
                fit = fit_linear_model(rows, y)
                exact = _exact_ols(rows, y)
                for j in range(2):
                    self.assertLess(
                        _relative(
                            fit.coefficients[j], _fraction_to_float(exact["beta"][j])
                        ),
                        1e-12,
                    )
                    self.assertLess(
                        _relative(fit.standard_errors[j], exact["se"][j]), 1e-12
                    )
                    self.assertLess(_relative(fit.t_values[j], unit.t_values[j]), 1e-9)
                self.assertLess(
                    _relative(
                        fit.residual_sum_squares, _fraction_to_float(exact["rss"])
                    ),
                    1e-12,
                )
                self.assertLess(_relative(fit.r_squared, unit.r_squared), 1e-12)
                self.assertLess(_relative(fit.f_statistic, unit.f_statistic), 1e-9)
                for a, b in zip(fit.leverage, unit.leverage, strict=True):
                    self.assertLess(abs(a - b), 1e-12)
                self.assertTrue(math.isfinite(fit.log_likelihood))

    def test_unrepresentable_scale_is_refused(self) -> None:
        """A residual sum of squares that doubles cannot hold is a ValueError."""
        x, base = _data()
        rows = [[1.0, a] for a in x]
        for scale in (1e-160, 1e-170, 1e-250, 1e-300, 1e160, 1e200, 1e300):
            with self.subTest(scale=scale):
                with self.assertRaises(ValueError) as caught:
                    fit_linear_model(rows, [v * scale for v in base])
                self.assertIn("rescale the response", str(caught.exception))

    def test_prediction_and_intervals_work_when_scaled(self) -> None:
        """Interval methods give the unit-scale answer times the scale."""
        x, base = _data()
        rows = [[1.0, a] for a in x]
        unit = fit_linear_model(rows, base)
        scale = 1e-130
        fit = fit_linear_model(rows, [v * scale for v in base])
        new = [[1.0, 0.5], [1.0, 0.1]]
        a = unit.interval(new, kind="prediction")
        b = fit.interval(new, kind="prediction")
        for u, v in zip(a.lower + a.upper, b.lower + b.upper, strict=True):
            self.assertLess(_relative(v, u * scale), 1e-12)
        for (lo, hi), (lo_u, hi_u) in zip(
            fit.coefficient_intervals(), unit.coefficient_intervals(), strict=True
        ):
            self.assertLess(_relative(lo, lo_u * scale), 1e-9)
            self.assertLess(_relative(hi, hi_u * scale), 1e-9)

    def test_simple_regression_scale(self) -> None:
        """The two-parameter fit is equivariant and refuses unrepresentable sums."""
        x, base = _data()
        unit = fit_simple_linear_regression(x, base)
        for scale in (1e-150, 1e-120, 1e120, 1e150):
            with self.subTest(scale=scale):
                y = [v * scale for v in base]
                fit = fit_simple_linear_regression(x, y)
                exact = _exact_ols([[1.0, a] for a in x], y)
                self.assertLess(
                    _relative(fit.slope, _fraction_to_float(exact["beta"][1])), 1e-12
                )
                self.assertLess(
                    _relative(
                        fit.residual_sum_squares, _fraction_to_float(exact["rss"])
                    ),
                    1e-12,
                )
                self.assertLess(_relative(fit.r_squared, unit.r_squared), 1e-12)
        for scale in (1e-170, 1e-300, 1e200):
            with self.subTest(refused=scale):
                with self.assertRaises(ValueError) as caught:
                    fit_simple_linear_regression(x, [v * scale for v in base])
                self.assertIn("rescale the response", str(caught.exception))

    def test_gaussian_glm_scale(self) -> None:
        """The Gaussian GLM is equivariant and refuses unrepresentable dispersion."""
        x, base = _data()
        rows = [[1.0, a] for a in x]
        unit = fit_glm(rows, base, family="gaussian")
        for scale in (1e-150, 1e-120, 1e120, 1e150):
            with self.subTest(scale=scale):
                y = [v * scale for v in base]
                fit = fit_glm(rows, y, family="gaussian")
                exact = _exact_ols(rows, y)
                self.assertTrue(fit.converged)
                for j in range(2):
                    self.assertLess(
                        _relative(
                            fit.coefficients[j], _fraction_to_float(exact["beta"][j])
                        ),
                        1e-12,
                    )
                    self.assertLess(
                        _relative(fit.standard_errors[j], exact["se"][j]), 1e-9
                    )
                    self.assertLess(
                        _relative(fit.statistics[j], unit.statistics[j]), 1e-9
                    )
        for scale in (1e-170, 1e-250, 1e200):
            with self.subTest(refused=scale):
                with self.assertRaises(ValueError) as caught:
                    fit_glm(rows, [v * scale for v in base], family="gaussian")
                self.assertIn("rescale the response", str(caught.exception))


class OffsetResponseTest(unittest.TestCase):
    """A response far from zero relative to its spread keeps full accuracy."""

    def _offset_data(self) -> tuple[list[float], list[float]]:
        rng = random.Random(3)
        x = [rng.random() * 10.0 for _ in range(30)]
        y = [1e12 + 2.0 * a + rng.gauss(0.0, 0.1) for a in x]
        return x, y

    def test_linear_model_with_offset(self) -> None:
        """Everything but the intercept matches the exact solution to 1e-10."""
        x, y = self._offset_data()
        rows = [[1.0, a] for a in x]
        fit = fit_linear_model(rows, y)
        exact = _exact_ols(rows, y)
        ulp = math.ulp(fit.coefficients[0])
        self.assertLessEqual(
            abs(fit.coefficients[0] - _fraction_to_float(exact["beta"][0])), 4 * ulp
        )
        self.assertLess(
            _relative(fit.coefficients[1], _fraction_to_float(exact["beta"][1])), 1e-10
        )
        for j in range(2):
            self.assertLess(_relative(fit.standard_errors[j], exact["se"][j]), 1e-10)
        self.assertLess(
            _relative(fit.residual_sum_squares, _fraction_to_float(exact["rss"])), 1e-10
        )
        self.assertLess(_relative(fit.r_squared, float(exact["r2"])), 1e-10)
        self.assertLess(
            _relative(fit.total_sum_squares, _fraction_to_float(exact["tss"])), 1e-10
        )
        self.assertTrue(fit.has_intercept)

    def test_constant_column_other_than_one(self) -> None:
        """A constant column of 4 shifts that coefficient by c / 4."""
        x, y = self._offset_data()
        rows = [[4.0, a] for a in x]
        fit = fit_linear_model(rows, y)
        exact = _exact_ols(rows, y)
        self.assertLessEqual(
            abs(fit.coefficients[0] - _fraction_to_float(exact["beta"][0])),
            4 * math.ulp(fit.coefficients[0]),
        )
        self.assertLess(
            _relative(fit.residual_sum_squares, _fraction_to_float(exact["rss"])), 1e-10
        )

    def test_weighted_offset(self) -> None:
        """Weights do not disturb the shift."""
        x, y = self._offset_data()
        weights = [1.0 + (i % 3) for i in range(len(x))]
        rows = [[1.0, a] for a in x]
        fit = fit_linear_model(rows, y, weights=weights)
        wf = [Fraction(w) for w in weights]
        xf = [[Fraction(1), Fraction(a)] for a in x]
        yf = [Fraction(v) for v in y]
        gram = [
            [sum(wf[i] * xf[i][a] * xf[i][b] for i in range(len(x))) for b in range(2)]
            for a in range(2)
        ]
        beta = _solve(
            gram,
            [sum(wf[i] * xf[i][a] * yf[i] for i in range(len(x))) for a in range(2)],
        )
        rss = sum(
            wf[i] * (yf[i] - beta[0] - beta[1] * xf[i][1]) ** 2 for i in range(len(x))
        )
        self.assertLess(
            _relative(fit.residual_sum_squares, _fraction_to_float(rss)), 1e-10
        )
        self.assertLess(
            _relative(fit.coefficients[1], _fraction_to_float(beta[1])), 1e-10
        )

    def test_simple_regression_with_offset(self) -> None:
        """The two-parameter fit keeps the residual sum of squares exact."""
        x, y = self._offset_data()
        fit = fit_simple_linear_regression(x, y)
        exact = _exact_ols([[1.0, a] for a in x], y)
        self.assertLess(
            _relative(fit.residual_sum_squares, _fraction_to_float(exact["rss"])), 1e-10
        )
        self.assertLess(
            _relative(fit.slope, _fraction_to_float(exact["beta"][1])), 1e-10
        )
        self.assertLessEqual(
            abs(fit.intercept - _fraction_to_float(exact["beta"][0])),
            4 * math.ulp(fit.intercept),
        )
        self.assertLess(_relative(fit.r_squared, float(exact["r2"])), 1e-10)

    def test_offset_with_extreme_scale(self) -> None:
        """Offset and extreme scale combine: the spread sets the scale."""
        rng = random.Random(5)
        x = [rng.random() for _ in range(25)]
        y = [1e120 * (1.0 + 1e-9 * (2.0 * a + rng.gauss(0.0, 0.1))) for a in x]
        fit = fit_linear_model([[1.0, a] for a in x], y)
        exact = _exact_ols([[1.0, a] for a in x], y)
        self.assertLess(
            _relative(fit.coefficients[1], _fraction_to_float(exact["beta"][1])), 1e-10
        )
        self.assertLess(_relative(fit.standard_errors[1], exact["se"][1]), 1e-10)


class IllConditionedGlmMessageTest(unittest.TestCase):
    """A failed step halving names an ill-conditioned design."""

    def test_message_names_conditioning(self) -> None:
        """Every halving failure on a near-collinear logistic design says so."""
        rng = random.Random(2)
        x = [rng.gauss(0.0, 1.0) for _ in range(40)]
        y = [
            1 if rng.random() < 1.0 / (1.0 + math.exp(-(0.3 + 1.2 * v))) else 0
            for v in x
        ]
        messages = []
        for _ in range(8):
            rows = [[1.0, v, 2.0 * v + 1e-9 * rng.random()] for v in x]
            try:
                fit_glm(rows, y, family="binomial")
            except ValueError as error:
                messages.append(str(error))
        self.assertTrue(messages)
        for message in messages:
            self.assertIn("step halving failed", message)
            self.assertIn("ill conditioned", message)


if __name__ == "__main__":
    unittest.main()
