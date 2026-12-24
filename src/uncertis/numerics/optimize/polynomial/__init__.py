"""Polynomial optimization: global minima and inequalities with exact proofs.

A polynomial problem can be answered completely. Semidefinite programs give lower
bounds that rise to the global minimum, and their multipliers can be turned into
a proof with rational numbers. The same machinery bounds probabilities from
moments alone and proves the stability of polynomial systems
(``uncertis.dynamics``).

Main entry points:
    ``minimize_polynomial``: global minimum over a set given by polynomials, with
        minimizers and a certificate.
    ``certify_nonnegative``: a proof of an inequality.
    ``bound_probability``: the best bound for an event from moments.
    ``bound_exceedance``: a bound from moments that are intervals.
    ``Polynomial``: exact arithmetic with polynomials.

Assumptions:
    The data are polynomials. Their coefficients are taken at their exact binary
    or rational value.

Common pitfalls:
    - The size of the programs grows quickly with the number of variables and the
      order. Up to about six variables of degree four are practical.
    - Convergence is guaranteed on bounded sets. Add a ball or a box to the
      inequalities when one is known.

Guide: docs/foundations/certified-optimization.md

References:
    [EQ-OPT-SOS-001], [EQ-OPT-MOM-001], [EQ-OPT-MOM-003], [REF-PARRILO-2003],
    [REF-LASSERRE-2001].

"""

from uncertis.numerics.optimize.polynomial.algebra import Polynomial, monomials
from uncertis.numerics.optimize.polynomial.minimum import (
    PolynomialMinimum,
    minimize_polynomial,
)
from uncertis.numerics.optimize.polynomial.probability_bounds import (
    ProbabilityBound,
    bound_exceedance,
    bound_probability,
)
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    NonnegativityCertificate,
    certify_nonnegative,
)

__all__ = [
    "CertificateError",
    "NonnegativityCertificate",
    "Polynomial",
    "PolynomialMinimum",
    "ProbabilityBound",
    "bound_exceedance",
    "bound_probability",
    "certify_nonnegative",
    "minimize_polynomial",
    "monomials",
]
