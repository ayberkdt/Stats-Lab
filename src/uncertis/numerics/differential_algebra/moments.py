"""Moments of a Gaussian displacement pushed through a polynomial map.

For a displacement ``dx ~ N(0, P)`` and a polynomial ``g(dx) = sum_alpha
c_alpha dx^alpha``, the expectation is ``sum_alpha c_alpha E[dx^alpha]``, and
the moments of Gaussian monomials follow from Stein's identity
``E[dx_i h(dx)] = sum_j P_ij E[d h / d dx_j]`` applied to a monomial
([EQ-DA-MOMENT-001]): a recursion on the total degree that is exact in
rational arithmetic and involves no sampling. The mean and the covariance of
a :class:`~uncertis.numerics.differential_algebra.TaylorMap` of order ``p``
need the monomial moments up to degree ``2 p`` ([EQ-DA-MOMENT-002]).

The result is exact for the polynomial. It says nothing about the function
the polynomial approximates: the difference between the moments of the map
and the moments of the function is the effect of the truncation, and it is
not bounded here. As an indication, :class:`PolynomialMoments` also carries
the mean and the covariance of each lower truncation of the same polynomial,
so the size of the contribution of the highest orders can be read off; a
contribution that does not decrease with the order is a sign that the
Gaussian is wide for the map.

Main entry points:
    ``gaussian_monomial_moments``: ``E[dx^alpha]`` for every exponent up to
        a total degree.
    ``gaussian_moments_of_map``: mean and covariance of the image of a
        centred Gaussian under a Taylor map.
    ``PolynomialMoments``: the result.

Assumptions:
    The displacement is Gaussian with mean zero around the centre of the
    map. The covariance is symmetric positive semidefinite; a singular
    covariance is admissible (a variable with zero variance is a constant).

Common pitfalls:
    - The covariance is that of all variables of the map, in their order.
      For a flow expansion with parameters these are the state variables
      followed by the parameters.
    - The moments are those of the polynomial. A Gaussian that reaches
      beyond the region where the polynomial is accurate gives exact moments
      of an inaccurate map.
    - The number of monomial moments is ``C(d + 2p, 2p)`` and the covariance
      costs a double sum over the coefficients of two components.

Experimental (unreleased; ADR-0561).

References:
    [EQ-DA-MOMENT-001], [EQ-DA-MOMENT-002], [REF-ISSERLIS-1918],
    [REF-STEIN-1981], [REF-PARK-SCHEERES-2006].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import cast

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.differential_algebra.maps import TaylorMap
from uncertis.numerics.differential_algebra.monomials import (
    DEFAULT_MAX_COEFFICIENTS,
    MultiIndex,
    SeriesSizeError,
    coefficient_count,
)
from uncertis.numerics.differential_algebra.series import (
    Coefficient,
    _to_coefficient,
)

__all__ = [
    "PolynomialMoments",
    "gaussian_moments_of_map",
    "gaussian_monomial_moments",
]

_Matrix = tuple[tuple[Coefficient, ...], ...]


@dataclass(frozen=True)
class PolynomialMoments:
    """Mean and covariance of a polynomial map of a centred Gaussian.

    Attributes:
        mean: ``E[g_i(dx)]``, one entry per component of the map.
        covariance: ``Cov(g_i(dx), g_j(dx))``, symmetric.
        mean_by_order: Entry ``k`` is the mean of the map truncated to total
            degree ``k``; the last entry equals ``mean``.
        covariance_by_order: Entry ``k`` is the covariance of the map
            truncated to total degree ``k``; the last entry equals
            ``covariance``.
        order: Truncation order ``p`` of the map.
        moment_degree: Highest degree of a monomial moment used, ``2 p``.
        exact: Whether the entries are rational numbers.

    Equation:
        [EQ-DA-MOMENT-002].

    References:
        [REF-ISSERLIS-1918], [REF-PARK-SCHEERES-2006].

    """

    mean: tuple[Coefficient, ...]
    covariance: _Matrix
    mean_by_order: tuple[tuple[Coefficient, ...], ...]
    covariance_by_order: tuple[_Matrix, ...]
    order: int
    moment_degree: int
    exact: bool


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _covariance_matrix(
    covariance: Sequence[Sequence[float | Fraction]], dimension: int, exact: bool
) -> list[list[Coefficient]]:
    """Validate a covariance matrix and return it in the requested kind.

    Symmetry is required exactly. Positive semidefiniteness is checked only
    through the diagonal and the Cauchy-Schwarz inequality of each pair,
    which every covariance satisfies; the full test is left to the caller.

    Raises:
        TypeError: If the matrix is not a sequence of sequences of real
            numbers.
        ValueError: If the shape is wrong, an entry is not finite, the
            matrix is not symmetric, a variance is negative or a covariance
            exceeds the bound of its two variances.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(covariance, str | bytes) or not isinstance(covariance, Sequence):
        raise TypeError("covariance must be a sequence of rows")
    if len(covariance) != dimension:
        raise ValueError(
            f"covariance must have {dimension} rows, got {len(covariance)}"
        )
    matrix: list[list[Coefficient]] = []
    for i, row in enumerate(covariance):
        if isinstance(row, str | bytes) or not isinstance(row, Sequence):
            raise TypeError(f"covariance[{i}] must be a sequence of real numbers")
        if len(row) != dimension:
            raise ValueError(
                f"covariance[{i}] must have {dimension} entries, got {len(row)}"
            )
        matrix.append(
            [
                _to_coefficient(value, exact, f"covariance[{i}][{j}]")
                for j, value in enumerate(row)
            ]
        )
    for i in range(dimension):
        if matrix[i][i] < 0:
            raise ValueError(f"covariance[{i}][{i}] is negative: {matrix[i][i]!r}")
        for j in range(i):
            if matrix[i][j] != matrix[j][i]:
                raise ValueError(
                    f"covariance is not symmetric: entry ({i}, {j}) is "
                    f"{matrix[i][j]!r} and entry ({j}, {i}) is {matrix[j][i]!r}"
                )
            product = matrix[i][i] * matrix[j][j]
            square = matrix[i][j] * matrix[i][j]
            slack = 0 if exact else 4.0 * math.ulp(cast(float, product))
            if square > product + slack:
                raise ValueError(
                    f"covariance[{i}][{j}] = {matrix[i][j]!r} exceeds the bound "
                    "sqrt(variance_i variance_j); the matrix is not positive "
                    "semidefinite"
                )
    return matrix


@_equation("EQ-DA-MOMENT-001")
@_source(
    "REF-ISSERLIS-1918",
    where="Eq. (6)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (archive.org).",
)
@_source("REF-STEIN-1981", where=None, relation="background")
def _monomial_moments(
    matrix: list[list[Coefficient]], degree: int, exact: bool
) -> dict[MultiIndex, Coefficient]:
    """Return ``E[dx^alpha]`` for every ``alpha`` of total degree up to ``degree``.

    The exponents are generated degree by degree; each moment of degree
    ``k`` is a combination of moments of degree ``k - 2`` by Stein's
    identity applied to the first variable with a positive exponent.

    References:
        [EQ-DA-MOMENT-001], [REF-STEIN-1981], [REF-ISSERLIS-1918, Eq. (6)].

    """
    dimension = len(matrix)
    zero: Coefficient = Fraction(0) if exact else 0.0
    one: Coefficient = Fraction(1) if exact else 1.0
    origin = (0,) * dimension
    moments: dict[MultiIndex, Coefficient] = {origin: one}
    layer: list[MultiIndex] = [origin]
    for total in range(1, degree + 1):
        seen: set[MultiIndex] = set()
        current: list[MultiIndex] = []
        for alpha in layer:
            for index in range(dimension):
                raised = alpha[:index] + (alpha[index] + 1,) + alpha[index + 1 :]
                if raised not in seen:
                    seen.add(raised)
                    current.append(raised)
        for alpha in current:
            if total % 2:
                moments[alpha] = zero
                continue
            first = next(i for i, power in enumerate(alpha) if power)
            lowered = alpha[:first] + (alpha[first] - 1,) + alpha[first + 1 :]
            terms: list[Coefficient] = []
            for j, power in enumerate(lowered):
                if not power or matrix[first][j] == 0:
                    continue
                inner = lowered[:j] + (power - 1,) + lowered[j + 1 :]
                terms.append(matrix[first][j] * power * moments[inner])
            if exact:
                moments[alpha] = sum(terms, Fraction(0))
            else:
                moments[alpha] = math.fsum(cast(list[float], terms))
        layer = current
    return moments


@_equation("EQ-DA-MOMENT-001")
@_source(
    "REF-ISSERLIS-1918",
    where="Eq. (6)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (archive.org).",
)
@_source("REF-STEIN-1981", where=None, relation="background")
@_scientific_method(
    "uncertis.gaussian_monomial_moments",
    operation="numerics.differential_algebra.gaussian_moments",
)
def gaussian_monomial_moments(
    covariance: Sequence[Sequence[float | Fraction]],
    degree: int,
    *,
    exact: bool = False,
    max_moments: int = DEFAULT_MAX_COEFFICIENTS,
) -> dict[MultiIndex, Coefficient]:
    """Return the moments ``E[dx^alpha]`` of a centred Gaussian vector.

    Args:
        covariance: Symmetric positive semidefinite matrix ``P`` of
            ``dx ~ N(0, P)``.
        degree: Largest total degree ``|alpha|``.
        exact: Use rational arithmetic (a float entry is taken as the
            rational number it stores).
        max_moments: Largest admissible number of moments.

    Returns:
        A dictionary from each exponent tuple of total degree at most
        ``degree`` to its moment. Moments of odd degree are zero.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If ``degree`` is negative or the covariance fails the
            checks of symmetry and of its diagonal.
        SeriesSizeError: If the number of moments would exceed
            ``max_moments``.

    Equation:
        [EQ-DA-MOMENT-001].

    References:
        [REF-ISSERLIS-1918, Eq. (6)], [REF-STEIN-1981].

    """
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise TypeError("degree must be an integer")
    if degree < 0:
        raise ValueError(f"degree must be nonnegative, got {degree}")
    if isinstance(covariance, str | bytes) or not isinstance(covariance, Sequence):
        raise TypeError("covariance must be a sequence of rows")
    dimension = len(covariance)
    if dimension == 0:
        raise ValueError("covariance must not be empty")
    count = coefficient_count(dimension, degree)
    if count > max_moments:
        raise SeriesSizeError(
            f"{count} monomial moments of degree up to {degree} in {dimension} "
            f"variables exceed the limit {max_moments}"
        )
    matrix = _covariance_matrix(covariance, dimension, bool(exact))
    return _monomial_moments(matrix, degree, bool(exact))


@_equation("EQ-DA-MOMENT-002")
@_source(
    "REF-ISSERLIS-1918",
    where="Eq. (6)",
    review="equation_read",
    relation="background",
    note="Locator read in the archived open-access copy (archive.org).",
)
@_source("REF-PARK-SCHEERES-2006", where=None, relation="background")
@_scientific_method(
    "uncertis.gaussian_moments_of_map",
    operation="numerics.differential_algebra.map_moments",
)
def gaussian_moments_of_map(
    taylor_map: TaylorMap,
    covariance: Sequence[Sequence[float | Fraction]],
    *,
    max_moments: int = 20 * DEFAULT_MAX_COEFFICIENTS,
) -> PolynomialMoments:
    """Return the mean and covariance of a Taylor map of a centred Gaussian.

    The displacement from the centre of the map is ``dx ~ N(0, P)``. The
    mean and covariance returned are those of the polynomials of the map,
    exactly (in rational arithmetic for an exact map and a rational
    covariance, to rounding otherwise).

    Args:
        taylor_map: The polynomial map.
        covariance: ``P``, of the size of the number of variables of the
            map.
        max_moments: Largest admissible number of monomial moments,
            ``C(d + 2p, 2p)``.

    Returns:
        The moments, with those of each lower truncation.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If the covariance has the wrong shape or fails the
            checks of symmetry and of its diagonal.
        SeriesSizeError: If the number of monomial moments would exceed
            ``max_moments``.

    Equation:
        [EQ-DA-MOMENT-002].

    References:
        [REF-ISSERLIS-1918, Eq. (6)], [REF-PARK-SCHEERES-2006].

    """
    integer_at_least(max_moments, "max_moments")
    if not isinstance(taylor_map, TaylorMap):
        raise TypeError("taylor_map must be a TaylorMap")
    exact = taylor_map.exact
    dimension = taylor_map.input_dimension
    order = taylor_map.order
    degree = 2 * order
    count = coefficient_count(dimension, degree)
    if count > max_moments:
        raise SeriesSizeError(
            f"the covariance of a map of order {order} in {dimension} variables "
            f"needs {count} monomial moments, above the limit {max_moments}"
        )
    matrix = _covariance_matrix(covariance, dimension, exact)
    moments = _monomial_moments(matrix, degree, exact)
    outputs = taylor_map.output_dimension
    by_degree: list[list[list[tuple[MultiIndex, Coefficient]]]] = []
    for part in taylor_map.components:
        groups: list[list[tuple[MultiIndex, Coefficient]]] = [
            [] for _ in range(order + 1)
        ]
        for alpha, value in part.coefficients().items():
            groups[sum(alpha)].append((alpha, value))
        by_degree.append(groups)

    def total(terms: list[Coefficient]) -> Coefficient:
        """Sum the terms exactly, or with a compensated sum in floating point.

        References:
            [REF-PYTHON-MATH]. No equation is evaluated.

        """
        if exact:
            return sum(terms, Fraction(0))
        return math.fsum(cast(list[float], terms))

    # first[i][a] = sum over |alpha| = a of c_alpha E[dx^alpha].
    first = [
        [
            total([value * moments[alpha] for alpha, value in groups[a]])
            for a in range(order + 1)
        ]
        for groups in by_degree
    ]
    # second[i][j][a][b] = sum over |alpha| = a, |beta| = b of
    # c_alpha c'_beta E[dx^(alpha + beta)], for j <= i.
    second: list[list[list[list[Coefficient]]]] = []
    for i in range(outputs):
        row: list[list[list[Coefficient]]] = []
        for j in range(i + 1):
            block: list[list[Coefficient]] = []
            for a in range(order + 1):
                line: list[Coefficient] = []
                for b in range(order + 1):
                    if (a + b) % 2:
                        line.append(Fraction(0) if exact else 0.0)
                        continue
                    terms: list[Coefficient] = []
                    for alpha, left in by_degree[i][a]:
                        for beta, right in by_degree[j][b]:
                            joint = tuple(
                                p + q for p, q in zip(alpha, beta, strict=True)
                            )
                            terms.append(left * right * moments[joint])
                    line.append(total(terms))
                block.append(line)
            row.append(block)
        second.append(row)
    means: list[tuple[Coefficient, ...]] = []
    covariances: list[_Matrix] = []
    for k in range(order + 1):
        mean_k = [total(first[i][: k + 1]) for i in range(outputs)]
        raw = [[mean_k[0]] * outputs for _ in range(outputs)]
        for i in range(outputs):
            for j in range(i + 1):
                product = total(
                    [second[i][j][a][b] for a in range(k + 1) for b in range(k + 1)]
                )
                entry = product - mean_k[i] * mean_k[j]
                raw[i][j] = entry
                raw[j][i] = entry
        means.append(tuple(mean_k))
        covariances.append(tuple(tuple(line) for line in raw))
    return PolynomialMoments(
        mean=means[-1],
        covariance=covariances[-1],
        mean_by_order=tuple(means),
        covariance_by_order=tuple(covariances),
        order=order,
        moment_degree=degree,
        exact=exact,
    )
