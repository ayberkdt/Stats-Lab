"""What a system keeps: conserved quantities, symmetries and exact models.

Differential equations of engineering are written with sums, products, roots and
trigonometric functions. In this form questions about their structure are algebra, and
algebra with fractions has no rounding errors: which quantities are conserved, and how
many are independent; which transformations map solutions to solutions, and which Lie
algebra they form; whether a finite set of functions of the state obeys a *linear*
equation, so that the operator of Koopman becomes a matrix without any error.

Main entry points:
    ``polynomial_system``: the exact polynomial form of ``dx = f dt + s dW``.
    ``conserved_quantities``: all of a degree, with their number.
    ``symmetries``, ``sign_symmetries``: continuous ones with their algebra, and changes
        of signs with or without reversal of time.
    ``closed_observables``: the largest exact linear model among polynomials, with
        solutions, mean values, covariances and eigenfunctions.
    ``canonical_bracket``, ``lie_poisson_bracket``, ``poisson_bracket``: Hamiltonian
        systems.
    ``conserved_algebra``: the hidden symmetry of a Hamiltonian system.

Assumptions:
    The equations do not depend on time and have an exact polynomial form. Parameters
    are numbers.

Common pitfalls:
    - A result is exact for the numbers in the program. A parameter that was rounded can
      destroy a conserved quantity.
    - "None up to degree 4" is a statement about polynomials of degree 4 in the
      variables of the system, not about all functions.

Guide: docs/foundations/conserved-quantities.md

References:
    [EQ-SYM-GEN-001], [EQ-SYM-OBS-001], [EQ-SYM-CON-001], [EQ-SYM-FIELD-001],
    [EQ-SYM-POIS-001], [REF-MARSDEN-RATIU-1999], [REF-KOOPMAN-1931].

"""

from uncertis.dynamics.symmetry.brackets import (
    PoissonBracket,
    canonical_bracket,
    conserved_algebra,
    lie_poisson_bracket,
    poisson_bracket,
)
from uncertis.dynamics.symmetry.conserved import (
    ConservedQuantities,
    ConservedQuantity,
    conserved_quantities,
)
from uncertis.dynamics.symmetry.fields import (
    SignSymmetry,
    SymmetryAlgebra,
    sign_symmetries,
    symmetries,
)
from uncertis.dynamics.symmetry.observables import (
    ClosedObservables,
    Eigenfunction,
    ExactValue,
    closed_observables,
    independent_start,
    normal_start,
)
from uncertis.dynamics.symmetry.systems import (
    Definition,
    PolynomialSystem,
    polynomial_system,
)

__all__ = [
    "ClosedObservables",
    "ConservedQuantities",
    "ConservedQuantity",
    "Definition",
    "Eigenfunction",
    "ExactValue",
    "PoissonBracket",
    "PolynomialSystem",
    "SignSymmetry",
    "SymmetryAlgebra",
    "canonical_bracket",
    "closed_observables",
    "conserved_algebra",
    "conserved_quantities",
    "independent_start",
    "lie_poisson_bracket",
    "normal_start",
    "poisson_bracket",
    "polynomial_system",
    "sign_symmetries",
    "symmetries",
]
