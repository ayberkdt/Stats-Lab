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
    ``BoxProblem``, ``solve_box_problem``: equations with many variables or parameters
        on a box, with a bound of the error.
    ``effective_property``: conductivity, stiffness or diffusion of a periodic medium as
        seen from far, between an upper and a lower bound.

Assumptions:
    Elliptic problems. Meshes have one or two dimensions and up to some ten thousand
    unknowns. Boxes can have many dimensions if the data are sums of few products.

Common pitfalls:
    - The gradient belongs to the last mesh. For an optimization keep the mesh of the
      first call.

Guide: docs/foundations/approximation-and-pde.md

References:
    [EQ-PDE-MESH-001], [EQ-PDE-FEM-001], [EQ-PDE-GOAL-001], [EQ-PDE-DWR-001],
    [EQ-PDE-SEP-001], [EQ-PDE-SEP-002], [EQ-PDE-SEP-003],
    [REF-BECKER-RANNACHER-2001], [REF-BRENNER-SCOTT-2008].

"""

from uncertis.numerics.pde.goal import (
    GoalResult,
    GoalStep,
    evaluate_goal,
    solve_for_goal,
)
from uncertis.numerics.pde.mesh import SimplexMesh, interval_mesh, rectangle_mesh
from uncertis.numerics.pde.periodic import EffectiveProperty, effective_property
from uncertis.numerics.pde.separable import (
    BoxProblem,
    BoxSolution,
    GoalEnclosure,
    ParametricQuantity,
    solve_box_problem,
)
from uncertis.numerics.pde.weak_form import (
    FiniteElementSolution,
    Goal,
    WeakForm,
    solve_weak_form,
)

__all__ = [
    "BoxProblem",
    "EffectiveProperty",
    "effective_property",
    "BoxSolution",
    "FiniteElementSolution",
    "Goal",
    "GoalEnclosure",
    "GoalResult",
    "GoalStep",
    "ParametricQuantity",
    "SimplexMesh",
    "WeakForm",
    "evaluate_goal",
    "interval_mesh",
    "rectangle_mesh",
    "solve_box_problem",
    "solve_for_goal",
    "solve_weak_form",
]
