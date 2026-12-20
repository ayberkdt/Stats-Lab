"""Least-squares and simple linear-regression estimators."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import coerce_finite_sample
from uncertis.stats.inference.regression.linear_models import (
    _offset_shift,
    _response_scale_exponent,
    _restore_scalar,
    _restore_vector,
    _scale_response,
)


@dataclass(frozen=True, slots=True)
class LinearRegressionResult:
    """Immutable diagnostics for an intercept-and-slope least-squares fit.

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapters 1-2].

    """

    intercept: float
    slope: float
    residuals: tuple[float, ...]
    residual_sum_squares: float
    total_sum_squares: float
    residual_variance: float
    r_squared: float

    @_equation("EQ-REG-LINE-001")
    @_source(
        "REF-MONTGOMERY-PECK-VINING-2021",
        where="Chapter 1",
        relation="background",
    )
    def predict(self, predictors: Iterable[object]) -> tuple[float, ...]:
        """Evaluate the fitted conditional-mean line at finite predictors.

        Args:
            predictors: Finite real predictor values.

        Returns:
            Fitted values in input order.

        Equation:
            [EQ-REG-LINE-001].

        References:
            [REF-MONTGOMERY-PECK-VINING-2021, Chapter 1].

        """
        checked = coerce_finite_sample(predictors, name="predictors")
        return tuple(self.intercept + self.slope * value for value in checked)


@_equation("EQ-REG-DIAG-001")
@_equation("EQ-REG-OLS-001")
@_source("REF-MONTGOMERY-PECK-VINING-2021", where="Chapters 1-2", relation="background")
@_scientific_method(
    "uncertis.fit_simple_linear_regression",
    operation="stats.regression.simple_linear_fit",
)
def fit_simple_linear_regression(
    predictors: Iterable[object], observations: Iterable[object]
) -> LinearRegressionResult:
    """Fit ``y = intercept + slope*x + error`` by ordinary least squares.

    Args:
        predictors: At least three finite real predictor values with variation.
        observations: Finite real responses paired with the predictors.

    A response far from zero relative to its spread is centred by a constant
    before the sums are formed, and a response of extreme magnitude is rescaled
    by a power of two; both are exact and leave ordinary fits untouched, so
    the sums of squares keep full relative accuracy.

    Returns:
        Coefficients, residuals, sums of squares, unbiased residual variance,
        and coefficient of determination.

    Raises:
        TypeError: If an item is not real.
        ValueError: If lengths differ, fewer than three pairs are supplied, all
            predictors are equal, or a sum of squares or variance is not
            representable in double precision at the response scale (rescale
            the response).

    Equation:
        [EQ-REG-OLS-001], [EQ-REG-DIAG-001].

    References:
        [REF-MONTGOMERY-PECK-VINING-2021, Chapters 1-2].

    """
    x_values = coerce_finite_sample(predictors, name="predictors")
    y_values = coerce_finite_sample(observations, name="observations")
    if len(x_values) != len(y_values):
        raise ValueError("predictors and observations must have equal length")
    if len(x_values) < 3:
        raise ValueError("linear regression requires at least three pairs")
    x_mean = math.fsum(x_values) / len(x_values)
    shift = _offset_shift(y_values)
    if shift != 0.0:
        y_values = tuple(value - shift for value in y_values)
    exponent = _response_scale_exponent(y_values)
    y_values = _scale_response(y_values, exponent)
    y_mean = math.fsum(y_values) / len(y_values)
    centered_sum = math.fsum((value - x_mean) ** 2 for value in x_values)
    if centered_sum == 0.0:
        raise ValueError("predictors must contain at least two distinct values")
    cross_sum = math.fsum(
        (x_value - x_mean) * (y_value - y_mean)
        for x_value, y_value in zip(x_values, y_values, strict=True)
    )
    slope = cross_sum / centered_sum
    intercept = y_mean - slope * x_mean
    residuals = tuple(
        y_value - (intercept + slope * x_value)
        for x_value, y_value in zip(x_values, y_values, strict=True)
    )
    residual_sum_squares = math.fsum(value * value for value in residuals)
    total_sum_squares = math.fsum((value - y_mean) ** 2 for value in y_values)
    r_squared = (
        1.0
        if total_sum_squares == 0.0
        else 1.0 - residual_sum_squares / total_sum_squares
    )
    variance = residual_sum_squares / (len(x_values) - 2)
    return LinearRegressionResult(
        intercept=_restore_vector((intercept,), exponent, "the intercept")[0] + shift,
        slope=_restore_vector((slope,), exponent, "the slope")[0],
        residuals=_restore_vector(residuals, exponent, "residuals"),
        residual_sum_squares=_restore_scalar(
            residual_sum_squares, 2 * exponent, "the residual sum of squares"
        ),
        total_sum_squares=_restore_scalar(
            total_sum_squares, 2 * exponent, "the total sum of squares"
        ),
        residual_variance=_restore_scalar(
            variance, 2 * exponent, "the residual variance"
        ),
        r_squared=r_squared,
    )
