"""Nonlinear dynamics: long-time behaviour, orbits, bifurcations, manifolds.

A differential equation is recorded once as a
:class:`~uncertis.numerics.TaylorFlow`; everything here works from that record.
Derivatives of any order come from the record as well, never from differences.

Main entry points:
    ``lyapunov_spectrum``, ``map_lyapunov_spectrum``: exponents with standard
        errors.
    ``find_equilibrium``, ``continue_equilibria``: branches of equilibria with
        folds, Hopf points, branch points and normal form coefficients.
    ``find_periodic_orbit``, ``orbit_from_hopf``, ``continue_periodic_orbits``:
        periodic orbits, their Floquet multipliers and bifurcations.
    ``find_symmetric_orbit``, ``continue_symmetric_orbits``: families in
        reversible systems.
    ``parameterize_manifold``, ``orbit_manifold_seeds``: stable and unstable
        manifolds.
    ``ftle_field``, ``PoincareMap``: transport barriers and return maps.
    ``find_lyapunov_function``, ``region_of_attraction``: stability of polynomial
        systems, proved in rational arithmetic.
    ``find_barrier``: a proof that a polynomial system never reaches some states, also
        with unknown inputs.
    ``bound_reach_probability``: a proved bound of the probability that a noisy
        polynomial system reaches some states.
    ``trace_curve``: continuation of any system with one free unknown.

Assumptions:
    Smooth equations, written with operators and
    :class:`~uncertis.numerics.admath`.

Common pitfalls:
    - Everything here but the stability and barrier functions is numerical evidence. A
      proof that an orbit exists is in ``uncertis.numerics.verified``.

Guide: docs/foundations/nonlinear-dynamics.md

References:
    [EQ-DYN-LYAP-001], [EQ-DYN-CONT-001], [EQ-DYN-ORB-001], [EQ-DYN-MAN-001],
    [EQ-DYN-STAB-001], [EQ-DYN-BARRIER-001],
    [REF-KUZNETSOV-2004], [REF-GUCKENHEIMER-HOLMES-1983].

"""

from uncertis.dynamics.barriers import (
    BarrierCertificate,
    ReachProbabilityBound,
    bound_reach_probability,
    find_barrier,
)
from uncertis.dynamics.continuation import (
    ContinuationError,
    Curve,
    CurveEvent,
    CurvePoint,
    trace_curve,
)
from uncertis.dynamics.equilibria import (
    Bifurcation,
    Equilibrium,
    EquilibriumBranch,
    continue_equilibria,
    find_equilibrium,
    fold_coefficient,
    hopf_coefficient,
)
from uncertis.dynamics.exponents import (
    LyapunovSpectrum,
    lyapunov_spectrum,
    map_lyapunov_spectrum,
)
from uncertis.dynamics.manifolds import (
    ManifoldChart,
    orbit_manifold_seeds,
    parameterize_manifold,
)
from uncertis.dynamics.orbits import (
    OrbitBifurcation,
    OrbitFamily,
    PeriodicOrbit,
    continue_periodic_orbits,
    continue_symmetric_orbits,
    find_periodic_orbit,
    find_symmetric_orbit,
    orbit_from_hopf,
)
from uncertis.dynamics.stability import (
    AttractionRegion,
    LyapunovCertificate,
    find_lyapunov_function,
    region_of_attraction,
)
from uncertis.dynamics.transport import FtleField, PoincareMap, ftle_field

__all__ = [
    "AttractionRegion",
    "BarrierCertificate",
    "Bifurcation",
    "ContinuationError",
    "Curve",
    "CurveEvent",
    "CurvePoint",
    "Equilibrium",
    "EquilibriumBranch",
    "FtleField",
    "LyapunovCertificate",
    "LyapunovSpectrum",
    "ManifoldChart",
    "OrbitBifurcation",
    "OrbitFamily",
    "PeriodicOrbit",
    "PoincareMap",
    "ReachProbabilityBound",
    "bound_reach_probability",
    "continue_equilibria",
    "continue_periodic_orbits",
    "continue_symmetric_orbits",
    "find_barrier",
    "find_equilibrium",
    "find_lyapunov_function",
    "find_periodic_orbit",
    "find_symmetric_orbit",
    "fold_coefficient",
    "ftle_field",
    "hopf_coefficient",
    "lyapunov_spectrum",
    "map_lyapunov_spectrum",
    "orbit_from_hopf",
    "orbit_manifold_seeds",
    "parameterize_manifold",
    "region_of_attraction",
    "trace_curve",
]
