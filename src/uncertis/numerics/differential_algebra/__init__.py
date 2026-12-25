"""Differential algebra: truncated multivariate power series and local maps.

Experimental (unreleased; ADR-0560, ADR-0561).

References:
    [EQ-DA-SERIES-001], [EQ-DA-FLOW-001], [EQ-DA-MOMENT-002],
    [REF-BERZ-1999].

"""

from uncertis.numerics.differential_algebra.complex_series import (
    ComplexSeries,
    complex_expansion,
)
from uncertis.numerics.differential_algebra.flow import (
    FLOW_METHOD_ORDERS,
    FLOW_METHODS,
    FlowExpansion,
    FlowRefinement,
    flow_expansion,
    flow_step_halving,
)
from uncertis.numerics.differential_algebra.maps import TaylorMap, taylor_expand
from uncertis.numerics.differential_algebra.moments import (
    PolynomialMoments,
    gaussian_moments_of_map,
    gaussian_monomial_moments,
)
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
    "FLOW_METHODS",
    "FLOW_METHOD_ORDERS",
    "Coefficient",
    "ComplexSeries",
    "FlowExpansion",
    "FlowRefinement",
    "MonomialBasis",
    "PolynomialMoments",
    "SeriesSizeError",
    "TaylorMap",
    "TruncatedSeries",
    "coefficient_count",
    "complex_expansion",
    "flow_expansion",
    "flow_step_halving",
    "gaussian_moments_of_map",
    "gaussian_monomial_moments",
    "monomial_basis",
    "product_term_count",
    "series_variables",
    "taylor_expand",
]
