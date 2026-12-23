"""Functions as polynomials, and boundary value problems.

A smooth function is stored as a Chebyshev series that agrees with it to rounding.
Derivatives, integrals, all roots and the largest value are then exact operations on
coefficients. The same representation solves boundary value problems with a few
dozen unknowns per state.

Main entry points:
    ``approximate``, ``ChebyshevSeries``: calculus with functions of one variable.
    ``solve_boundary_value_problem``: nonlinear systems, also with unknown
        parameters such as frequencies.

Assumptions:
    Smooth functions on finite intervals.

Common pitfalls:
    - Kinks, poles and very thin layers are not resolved by one polynomial; both
      functions refuse them instead of returning a wrong result.
    - For problems in the plane, or with corners, see ``uncertis.numerics.pde``.

Guide: docs/foundations/approximation-and-pde.md

References:
    [EQ-APX-CHEB-001], [EQ-APX-CHEB-002], [EQ-APX-BVP-001],
    [REF-TREFETHEN-2019], [REF-TREFETHEN-2000].

"""

from uncertis.numerics.approximation.boundary_value import (
    BoundaryValueSolution,
    solve_boundary_value_problem,
)
from uncertis.numerics.approximation.chebyshev import (
    ApproximationError,
    ChebyshevSeries,
    approximate,
)

__all__ = [
    "ApproximationError",
    "BoundaryValueSolution",
    "ChebyshevSeries",
    "approximate",
    "solve_boundary_value_problem",
]
