"""Laws of Tracy and Widom: the largest eigenvalue of a large random matrix.

If data are pure noise, the largest eigenvalue of their covariance matrix is still far
above the others would suggest. Centred and scaled it follows one law, whatever the
number of variables is. This gives a test for the first principal component.

References:
    [REF-TRACY-WIDOM-1994], [REF-FERRARI-SPOHN-2005], [REF-BORNEMANN-2010],
    [REF-JOHNSTONE-2001], [REF-MA-2012].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, integer_at_least, positive_real
from uncertis.numerics.quadrature.gauss import power_gauss_rule
from uncertis.numerics.special.airy import airy, airy_step

_NODES = 56
_GRID = 0.25
_LOW, _HIGH = -13.0, 14.0
# Below the first number the probability is zero in double precision for ``beta = 1``,
# and above the second one the Airy function is.
_ENDS = (-12.0, 100.0)


@dataclass(frozen=True)
class TracyWidom:
    """The limit law of the largest eigenvalue of a random matrix.

    Args:
        beta: One for real, two for complex and four for quaternion matrices. For data
            with real numbers it is one.

    References:
        [EQ-MVA-TW-001], [REF-TRACY-WIDOM-1994], [REF-FERRARI-SPOHN-2005],
        [REF-BORNEMANN-2010]. No other equation is evaluated.

    """

    beta: int = 1

    @_equation("EQ-MVA-TW-001")
    def __post_init__(self) -> None:
        """Check the argument.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        if self.beta not in (1, 2, 4):
            raise ValueError("beta must be 1, 2 or 4")

    @_equation("EQ-MVA-TW-001")
    def cdf(self, x: float) -> float:
        """Return the probability of values up to ``x``, with an error near ``1e-14``.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return self._values(x)[0]

    @_equation("EQ-MVA-TW-001")
    def sf(self, x: float) -> float:
        """Return the probability of values above ``x``.

        The error is near ``1e-14``. For ``beta`` one and two the relative error is also
        small for large ``x``, so tiny p-values can be used.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return self._values(x)[1]

    @_equation("EQ-MVA-TW-001")
    def pdf(self, x: float) -> float:
        """Return the density.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return self._values(x)[2]

    @_equation("EQ-MVA-TW-001")
    def quantile(self, probability: float) -> float:
        """Return the number that is exceeded with one minus the probability.

        Raises:
            ValueError: If the probability is not between ``1e-12`` and one minus this.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        p = finite_real(probability, "probability")
        if not 1e-12 <= p <= 1.0 - 1e-12:
            raise ValueError("probability must be between 1e-12 and 1 - 1e-12")
        low, high = -10.0, 12.0
        x = self.mean
        for _ in range(100):
            below, above, slope = self._values(x)
            # The logarithm of the smaller probability is nearly a parabola.
            share = below / p if p < 0.5 else above / (1.0 - p)
            if (share > 1.0) == (p < 0.5):
                high = x
            else:
                low = x
            step = low
            if share > 0.0 and slope > 0.0:
                size = -below if p < 0.5 else above
                step = x + size * math.log(share) / slope
            fresh = step if low < step < high else 0.5 * (low + high)
            if abs(fresh - x) <= 1e-12 * (1.0 + abs(x)) or not low < fresh < high:
                return fresh
            x = fresh
        return x

    @property
    @_equation("EQ-MVA-TW-001")
    def mean(self) -> float:
        """Return the mean.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return _moments(self.beta)[0]

    @property
    @_equation("EQ-MVA-TW-001")
    def variance(self) -> float:
        """Return the variance.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return _moments(self.beta)[1]

    @property
    @_equation("EQ-MVA-TW-001")
    def skewness(self) -> float:
        """Return the skewness.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        return _moments(self.beta)[2]

    @_equation("EQ-MVA-TW-001")
    def _values(self, x: float) -> tuple[float, float, float]:
        """Return the distribution function, one minus it, and the density.

        References:
            [EQ-MVA-TW-001]. No other equation is evaluated.

        """
        scale = math.sqrt(2.0) if self.beta == 4 else 1.0
        z = finite_real(x, "x") * scale
        if z < _ENDS[0]:
            return 0.0, 1.0, 0.0
        if z > _ENDS[1]:
            return 1.0, 0.0, 0.0
        minus, first, both, second = _determinants(z)
        if self.beta == 1:
            return math.exp(minus), -math.expm1(minus), 0.5 * first * math.exp(minus)
        if self.beta == 2:
            return math.exp(both), -math.expm1(both), second * math.exp(both)
        # ``(det(1 - B) + det(1 + B))/2`` with the product of both known.
        low, high = math.exp(minus), math.exp(both - minus)
        value = 0.5 * (low + high)
        # The logarithm of ``det(1 + B)`` rises by the difference of the two slopes.
        slope = 0.5 * (0.5 * first * low + (second - 0.5 * first) * high)
        return min(value, 1.0), max(1.0 - value, 0.0), max(scale * slope, 0.0)


@dataclass(frozen=True)
class LargestEigenvalueTest:
    """The result of a test for the first principal component.

    Args:
        statistic: The largest eigenvalue, centred and scaled.
        p_value: Probability of a value at least as large if the data are pure noise.
        threshold: The largest eigenvalue with the p-value 0.05.

    References:
        [EQ-MVA-TW-002], [REF-JOHNSTONE-2001]. No other equation is evaluated.

    """

    statistic: float
    p_value: float
    threshold: float


@_equation("EQ-MVA-TW-002")
@_source("REF-JOHNSTONE-2001", where=None, relation="background")
@_source("REF-MA-2012", where=None, relation="background")
def largest_eigenvalue_test(
    eigenvalue: float, samples: int, variables: int, *, noise_variance: float
) -> LargestEigenvalueTest:
    """Compare the largest eigenvalue of a sample covariance with pure noise.

    Args:
        eigenvalue: Largest eigenvalue of ``1/n sum (x_i - m)(x_i - m)'`` with
            ``n = samples - 1``.
        samples: Number of observations; their mean was removed.
        variables: Number of variables.
        noise_variance: Variance of the independent normal noise in every variable.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-MVA-TW-002], [REF-JOHNSTONE-2001], [REF-MA-2012]. No other equation is
        evaluated.

    """
    n = integer_at_least(samples, "samples", minimum=3) - 1
    p = integer_at_least(variables, "variables", minimum=2)
    value = (
        finite_real(eigenvalue, "eigenvalue")
        * n
        / positive_real(noise_variance, "noise_variance")
    )
    if value < 0.0:
        raise ValueError("eigenvalue must not be negative")
    first, second = math.sqrt(n - 0.5), math.sqrt(p - 0.5)
    center = (first + second) ** 2
    spread = (first + second) * (1.0 / first + 1.0 / second) ** (1.0 / 3.0)
    law = TracyWidom(1)
    statistic = (value - center) / spread
    limit = (center + spread * law.quantile(0.95)) * noise_variance / n
    return LargestEigenvalueTest(statistic, law.sf(statistic), limit)


@lru_cache(maxsize=1)
@_equation("EQ-SPECIAL-AIRY-001")
def _table() -> tuple[tuple[float, float], ...]:
    """Return the Airy function and its derivative on a grid.

    References:
        [EQ-SPECIAL-AIRY-001]. No other equation is evaluated.

    """
    count = round((_HIGH + 1.0 - _LOW) / _GRID)
    return tuple(airy(_LOW + k * _GRID) for k in range(count + 1))


@_equation("EQ-SPECIAL-AIRY-001")
def _airy(z: float) -> float:
    """Return the Airy function with a power series from the nearest grid point.

    References:
        [EQ-SPECIAL-AIRY-001]. No other equation is evaluated.

    """
    if z > _HIGH:
        return airy(z)[0]
    k = round((z - _LOW) / _GRID)
    center = _LOW + k * _GRID
    y, slope = _table()[k]
    return y if z == center else airy_step(center, z - center, y, slope)[0]


@lru_cache(maxsize=512)
@_equation("EQ-MVA-TW-001")
def _determinants(x: float) -> tuple[float, float, float, float]:
    """Return ``log det(1 - B)`` and ``log det(1 - B^2)`` with their slopes.

    ``B(u, v) = Ai(u + v + x)`` on the positive numbers. ``B^2`` is the kernel of Airy,
    so the second determinant is the law for ``beta = 2``. With ``b(u) = Ai(u + x)`` the
    slopes are ``(Ai(x) + <b, (1 - B)^(-1) b>)/2`` and ``<b, (1 - B^2)^(-1) b>``.

    References:
        [EQ-MVA-TW-001]. No other equation is evaluated.

    """
    nodes, weights = power_gauss_rule(_NODES)
    # Where ``Ai(x + 2 u)`` is ``exp(-40)`` times ``Ai(x)``.
    top = max(x, 0.0)
    reach = max(13.0 - x, 0.5 * ((60.0 + top**1.5) ** (2.0 / 3.0) - top))
    places = [reach * r for r in nodes]
    roots = [math.sqrt(reach * w) for w in weights]
    n = len(places)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            value = roots[i] * roots[j] * _airy(x + places[i] + places[j])
            matrix[i][j] = matrix[j][i] = value
    load = [r * _airy(x + u) for r, u in zip(roots, places, strict=True)]
    square = [[sum(map(mul, row, line)) for line in matrix] for row in matrix]
    minus, first = _eliminated(matrix, load)
    both, second = _eliminated(square, load)
    return minus, _airy(x) + first, both, second


@_equation("EQ-MVA-TW-001")
def _eliminated(rows: list[list[float]], load: list[float]) -> tuple[float, float]:
    """Return ``log det(1 - A)`` and ``<b, (1 - A)^(-1) b>`` for ``-1 < A < 1``.

    Only ``A`` changes during the elimination, never ``1 - A``. A small ``A`` keeps its
    relative accuracy in this way.

    References:
        [EQ-MVA-TW-001]. No other equation is evaluated.

    """
    work, right = [list(row) for row in rows], list(load)
    logarithm = quadratic = 0.0
    for k in range(len(work)):
        line = work[k]
        pivot = 1.0 - line[k]
        if not pivot > 0.0:
            # The determinant is smaller than the rounding errors.
            return -math.inf, 0.0
        logarithm += math.log1p(-line[k])
        quadratic += right[k] ** 2 / pivot
        tail = line[k + 1 :]
        for i in range(k + 1, len(work)):
            share = work[i][k] / pivot
            if share:
                row = work[i]
                row[k + 1 :] = [
                    v + share * t for v, t in zip(row[k + 1 :], tail, strict=True)
                ]
                right[i] += share * right[k]
    return logarithm, quadratic


@lru_cache(maxsize=3)
@_equation("EQ-MVA-TW-001")
def _moments(beta: int) -> tuple[float, float, float]:
    """Return mean, variance and skewness by integrals of the density.

    References:
        [EQ-MVA-TW-001]. No other equation is evaluated.

    """
    law = TracyWidom(beta)
    low, high = -9.0, 12.5
    nodes, weights = power_gauss_rule(64)
    pairs = [
        (low + (high - low) * x, (high - low) * w)
        for x, w in zip(nodes, weights, strict=True)
    ]
    heights = [(x, w * law.pdf(x)) for x, w in pairs]
    total = math.fsum(h for _, h in heights)
    mean = math.fsum(x * h for x, h in heights) / total
    variance = math.fsum((x - mean) ** 2 * h for x, h in heights) / total
    third = math.fsum((x - mean) ** 3 * h for x, h in heights) / total
    return mean, variance, third / variance**1.5
