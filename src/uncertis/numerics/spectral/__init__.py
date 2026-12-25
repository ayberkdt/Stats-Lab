"""Functions and spectra of matrices that need not be normal.

Guide: docs/foundations/matrix-functions.md. The decisions are recorded in ADR-0643,
ADR-0644 and ADR-0645.

Main entry points:
    ``schur_form``, ``spectral_projector``: triangular form and invariant spaces.
    ``matrix_function``, ``matrix_function_with_error``, ``matrix_logarithm``,
        ``matrix_square_root``, ``matrix_power``, ``matrix_sign``: functions of a
        matrix.
    ``function_derivative``, ``function_condition``: how they react to changes.
    ``exponential_action``, ``phi_action``: ``exp(t A) v`` with a bound of the error.
    ``exponential_rosenbrock``: stiff equations without linear systems.
    ``pseudospectral_abscissa``, ``distance_to_instability``, ``transient_growth``,
        ``power_growth``, ``kreiss_constant``, ``h_infinity_norm``: suprema with a lower
        and an upper bound; ``resolvent_norm`` and ``numerical_range``.

Assumptions:
    Dense matrices with up to some dozens of rows, except for ``exponential_action``,
    which needs products only.

Common pitfalls:
    - A function of a matrix is not the function of its entries.
    - Eigenvalues alone do not tell how large ``exp(t A)`` becomes.

References:
    [EQ-SPEC-SCHUR-001], [EQ-SPEC-FUN-001], [EQ-SPEC-ACT-001],
    [EQ-SPEC-PSEUDO-002], [REF-HIGHAM-2008], [REF-TREFETHEN-EMBREE-2005].

"""

from uncertis.numerics.spectral.actions import (
    ExponentialAction,
    RosenbrockSolution,
    exponential_action,
    exponential_rosenbrock,
    growth_rate_bound,
    phi_action,
)
from uncertis.numerics.spectral.functions import (
    BranchCutError,
    FunctionCondition,
    function_condition,
    function_derivative,
    matrix_function,
    matrix_function_with_error,
    matrix_logarithm,
    matrix_power,
    matrix_sign,
    matrix_square_root,
)
from uncertis.numerics.spectral.pseudospectra import (
    NumericalRange,
    SpectralBounds,
    distance_to_instability,
    h_infinity_norm,
    kreiss_constant,
    numerical_range,
    power_growth,
    pseudospectral_abscissa,
    resolvent_norm,
    transient_growth,
)
from uncertis.numerics.spectral.schur import (
    SchurForm,
    schur_form,
    spectral_projector,
)

__all__ = [
    "BranchCutError",
    "ExponentialAction",
    "FunctionCondition",
    "NumericalRange",
    "RosenbrockSolution",
    "SchurForm",
    "SpectralBounds",
    "distance_to_instability",
    "exponential_action",
    "exponential_rosenbrock",
    "function_condition",
    "function_derivative",
    "growth_rate_bound",
    "h_infinity_norm",
    "kreiss_constant",
    "matrix_function",
    "matrix_function_with_error",
    "matrix_logarithm",
    "matrix_power",
    "matrix_sign",
    "matrix_square_root",
    "numerical_range",
    "phi_action",
    "power_growth",
    "pseudospectral_abscissa",
    "resolvent_norm",
    "schur_form",
    "spectral_projector",
    "transient_growth",
]
