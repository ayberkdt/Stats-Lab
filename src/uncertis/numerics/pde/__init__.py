"""Partial differential equations for one number, with its error and derivatives.

This is not a package for flow simulation. It answers one kind of question: what is
a given number of the solution of an elliptic equation, how large is its
discretization error, and how does it depend on the parameters? The equation is
written as it stands on paper; the linearization, the adjoint problem and all
derivatives follow from the recording. The mesh is refined only where the number
needs it.

Main entry points:
    ``interval_mesh``, ``rectangle_mesh``, ``SimplexMesh``: meshes with named
        boundaries.
    ``WeakForm``: flux, source and boundary conditions, for one or more unknown
        functions.
    ``solve_weak_form``: the solution on a mesh with linear or quadratic elements.
    ``Goal``, ``solve_for_goal``: one number with error estimate and gradient.
    ``evaluate_goal``: the number for a given solution.

Assumptions:
    Elliptic problems in one or two dimensions, up to some ten thousand unknowns.

Common pitfalls:
    - The gradient belongs to the last mesh. For an optimization keep the mesh of the
      first call.

Guide: docs/foundations/approximation-and-pde.md

References:
    [EQ-PDE-MESH-001], [EQ-PDE-FEM-001], [EQ-PDE-GOAL-001], [EQ-PDE-DWR-001],
    [REF-BECKER-RANNACHER-2001], [REF-BRENNER-SCOTT-2008].

"""

from uncertis.numerics.pde.goal import (
    GoalResult,
    GoalStep,
    evaluate_goal,
    solve_for_goal,
)
from uncertis.numerics.pde.mesh import SimplexMesh, interval_mesh, rectangle_mesh
from uncertis.numerics.pde.weak_form import (
    FiniteElementSolution,
    Goal,
    WeakForm,
    solve_weak_form,
)

__all__ = [
    "FiniteElementSolution",
    "Goal",
    "GoalResult",
    "GoalStep",
    "SimplexMesh",
    "WeakForm",
    "evaluate_goal",
    "interval_mesh",
    "rectangle_mesh",
    "solve_for_goal",
    "solve_weak_form",
]
