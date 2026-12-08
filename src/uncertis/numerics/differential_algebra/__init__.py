"""Differential algebra: truncated multivariate power series and local maps.

Experimental (unreleased; ADR-0560).

References:
    [EQ-DA-SERIES-001], [REF-BERZ-1999].

"""

from uncertis.numerics.differential_algebra.maps import TaylorMap, taylor_expand
from uncertis.numerics.differential_algebra.monomials import (
    DEFAULT_MAX_COEFFICIENTS,
    MonomialBasis,
    SeriesSizeError,
    coefficient_count,
    monomial_basis,
    product_term_count,
)
from uncertis.numerics.differential_algebra.series import (
    Coefficient,
    TruncatedSeries,
    series_variables,
)

__all__ = [
    "DEFAULT_MAX_COEFFICIENTS",
    "Coefficient",
    "MonomialBasis",
    "SeriesSizeError",
    "TaylorMap",
    "TruncatedSeries",
    "coefficient_count",
    "monomial_basis",
    "product_term_count",
    "series_variables",
    "taylor_expand",
]
