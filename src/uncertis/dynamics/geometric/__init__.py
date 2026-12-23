"""Geometric integration: methods that keep the structure of a mechanical system.

A general method follows a mechanical system for a while and then gains or loses
energy. The methods here keep the symplectic form, the symmetries or the group in
which the solution lives, so that the error stays of the same kind for a very
long time. The remaining error can be analysed: the modified Hamiltonian says
which system the method really follows, and the Birkhoff normal form gives the
frequencies near an equilibrium without integration.

Main entry points:
    ``HamiltonianSystem``: energy, gradient and separability of ``H(q, p)``.
    ``integrate_symplectic``: explicit compositions of orders 2 to 8.
    ``integrate_gauss``: Gauss methods for every Hamiltonian system.
    ``VariationalIntegrator``: methods from a Lagrangian, with constraints and
        forces.
    ``RigidBody``, ``integrate_on_group``, ``magnus_propagator``: rotations,
        matrix groups and linear equations.
    ``symplectic_map``, ``symplectic_defect``: the motion of a cloud of states as a
        polynomial that keeps the symplectic form.
    ``modified_hamiltonian``: backward error analysis.
    ``birkhoff_normal_form``: nonlinear frequencies and approximate integrals.

Assumptions:
    Smooth functions written with operators and
    :class:`~uncertis.numerics.admath`, and a constant step.

Common pitfalls:
    - For a short, accurate integration ``uncertis.numerics.TaylorFlow`` needs far
      fewer operations. These methods pay for long times.
    - A small energy error is no proof of an accurate orbit.

Guide: docs/foundations/geometric-integration.md

References:
    [EQ-GEO-SYM-001], [EQ-GEO-SYM-003], [EQ-GEO-VAR-001], [EQ-GEO-LIE-001],
    [EQ-GEO-BEA-001], [EQ-GEO-NF-001], [REF-HAIRER-LUBICH-WANNER-2006].

"""

from uncertis.dynamics.geometric.backward_error import modified_hamiltonian
from uncertis.dynamics.geometric.hamiltonian import (
    SYMPLECTIC_METHODS,
    HamiltonianSystem,
    PhaseTrajectory,
    integrate_gauss,
    integrate_symplectic,
)
from uncertis.dynamics.geometric.lie_groups import (
    RigidBody,
    RigidBodyTrajectory,
    integrate_on_group,
    magnus_propagator,
    rotation_exponential,
    rotation_logarithm,
)
from uncertis.dynamics.geometric.normal_form import (
    BirkhoffNormalForm,
    birkhoff_normal_form,
)
from uncertis.dynamics.geometric.taylor_map import symplectic_defect, symplectic_map
from uncertis.dynamics.geometric.variational import (
    VariationalIntegrator,
    VariationalTrajectory,
)

__all__ = [
    "SYMPLECTIC_METHODS",
    "BirkhoffNormalForm",
    "HamiltonianSystem",
    "PhaseTrajectory",
    "RigidBody",
    "RigidBodyTrajectory",
    "VariationalIntegrator",
    "VariationalTrajectory",
    "birkhoff_normal_form",
    "integrate_gauss",
    "integrate_on_group",
    "integrate_symplectic",
    "magnus_propagator",
    "modified_hamiltonian",
    "rotation_exponential",
    "rotation_logarithm",
    "symplectic_defect",
    "symplectic_map",
]
