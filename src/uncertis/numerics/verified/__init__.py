"""Verified numerics: results with a mathematical proof of their error.

Every other part of the library estimates its errors. The routines here prove
them: an interval result contains the exact value, all rounding errors
included. One and the same function, written with operators and
:class:`~uncertis.numerics.admath`, runs in all of the arithmetics.

Main entry points:
    ``Interval``: outward rounded arithmetic and elementary functions;
        ``evaluate_enclosure`` runs a function on a box.
    ``compiled_enclosure``: the same for many boxes, several times as fast.
    ``AffineForm``, ``Zonotope``: enclosures that keep linear dependence;
        ``linear_reachable_sets`` for linear systems with bounded inputs.
    ``TaylorModel``, ``taylor_model``: a polynomial with a proved error.
    ``verified_series``: a function of one variable as a Chebyshev series with a proved
        error.
    ``verified_solve``, ``verified_inverse``, ``verified_eigenpair``,
    ``smallest_eigenvalue_bound``: linear algebra.
    ``verify_zero``, ``find_all_zeros``: existence, uniqueness and completeness
        for nonlinear systems.
    ``certify_minimum``: proved bounds of a global minimum.
    ``verified_integral``: proved bounds of an integral.
    ``verified_flow``, ``verified_flow_map``, ``verified_crossing``:
        differential equations, their flow as polynomials in the initial state,
        and Poincare maps.
    ``verify_shooting``, ``verify_periodic_orbit``: computer-assisted proofs of
        existence for boundary-value problems and periodic orbits.

Assumptions:
    Numbers are taken as the stored doubles. Use ``Interval.parse("0.1")`` for a
    decimal number.

Common pitfalls:
    - A proof concerns the equations as written, not the model behind them.
    - A failed proof (:class:`VerificationError`) proves nothing.

Guide: docs/foundations/verified-numerics.md

References:
    [EQ-VER-INT-001], [EQ-VER-ZERO-001], [EQ-VER-ODE-001],
    [REF-MOORE-KEARFOTT-CLOUD-2009], [REF-RUMP-2010], [REF-TUCKER-2011].

"""

from uncertis.numerics.verified.affine import (
    AffineForm,
    Zonotope,
    linear_reachable_sets,
)
from uncertis.numerics.verified.chebyshev import (
    VerifiedSeries,
    smallest_value,
    verified_series,
)
from uncertis.numerics.verified.compiled import (
    CompiledEnclosure,
    compiled_enclosure,
)
from uncertis.numerics.verified.global_minimum import (
    CertifiedMinimum,
    certify_minimum,
)
from uncertis.numerics.verified.interval import (
    Interval,
    UndecidedComparisonError,
    evaluate_enclosure,
)
from uncertis.numerics.verified.matrix import (
    VerificationError,
    VerifiedEigenpair,
    smallest_eigenvalue_bound,
    verified_eigenpair,
    verified_inverse,
    verified_solve,
)
from uncertis.numerics.verified.ode import (
    FlowSegment,
    FlowSet,
    PeriodicOrbitCertificate,
    ShootingCertificate,
    VerifiedCrossing,
    VerifiedFlow,
    VerifiedFlowMap,
    verified_crossing,
    verified_flow,
    verified_flow_map,
    verify_periodic_orbit,
    verify_shooting,
)
from uncertis.numerics.verified.quadrature import VerifiedIntegral, verified_integral
from uncertis.numerics.verified.roots import (
    ZeroCertificate,
    ZeroSearch,
    find_all_zeros,
    verify_zero,
)
from uncertis.numerics.verified.taylor_model import (
    TaylorModel,
    taylor_model,
    taylor_model_variables,
)

__all__ = [
    "AffineForm",
    "CertifiedMinimum",
    "CompiledEnclosure",
    "FlowSegment",
    "FlowSet",
    "Interval",
    "PeriodicOrbitCertificate",
    "ShootingCertificate",
    "TaylorModel",
    "UndecidedComparisonError",
    "VerificationError",
    "VerifiedCrossing",
    "VerifiedEigenpair",
    "VerifiedFlow",
    "VerifiedFlowMap",
    "VerifiedIntegral",
    "VerifiedSeries",
    "ZeroCertificate",
    "ZeroSearch",
    "Zonotope",
    "certify_minimum",
    "compiled_enclosure",
    "evaluate_enclosure",
    "find_all_zeros",
    "linear_reachable_sets",
    "smallest_eigenvalue_bound",
    "smallest_value",
    "taylor_model",
    "taylor_model_variables",
    "verified_crossing",
    "verified_eigenpair",
    "verified_flow",
    "verified_flow_map",
    "verified_integral",
    "verified_inverse",
    "verified_series",
    "verified_solve",
    "verify_periodic_orbit",
    "verify_shooting",
    "verify_zero",
]
