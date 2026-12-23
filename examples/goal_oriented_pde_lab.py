"""Goal-oriented laboratory: one number from a differential equation, with its error.

The heat flow through the corner of a wall is wanted. A mesh that is fine everywhere is
wasteful, because only the corner is difficult, and no field plot tells how accurate
the number is. The dual solution answers both questions. The same solution gives the
derivatives by all parameters, so that the numerical error can stand beside the
uncertainty of the material in one budget.

Definitions:
    ``u``: temperature, one on the inner and zero on the outer side of the wall.
    ``J(u)``: the goal, the heat flow through the inner side per unit of conductivity.
    ``dual solution``: the influence of a heat source at every place on ``J``.
    ``estimate``: the residual of ``u`` weighted with the dual solution, an estimate of
        the true value minus the calculated one.
    ``corrected value``: the calculated value plus the estimate.

Assumptions:
    - Steady conduction in the plane; the two ends of the wall are insulated.
    - The conductivity depends linearly on the temperature in the second part.
    - The reference value is the corrected value of a much finer calculation.

Equations:
    EQ-PDE-FEM-001: weak form with linear elements and its linearization.
    EQ-PDE-GOAL-001: the goal and its derivatives by the parameters.
    EQ-PDE-DWR-001: error of the goal by the dual weighted residual.
    EQ-PDE-MESH-001: refinement by bisection at the newest point.

Diagnostics:
    - The ratio of estimate and true error approaches one.
    - The corrected value converges faster than the plain one.
    - The adjoint derivatives agree with differences of complete calculations.

Cost and error:
    - Some thousand unknowns, a few seconds in plain Python.
    - The estimate is asymptotically right, not a bound.
    - Conduction through real corners has further effects, such as air films, that are
      not part of the model.

References:
    REF-BECKER-RANNACHER-2001: dual weighted residuals.
    REF-DORFLER-1996: choice of the cells to refine.
    REF-HINZE-ETAL-2009: adjoint derivatives.

"""

from __future__ import annotations

import math
import random
from pathlib import Path

from uncertis.numerics.pde import (
    Goal,
    SimplexMesh,
    WeakForm,
    evaluate_goal,
    rectangle_mesh,
    solve_for_goal,
    solve_weak_form,
)
from uncertis.visualization import save_figure
from uncertis.visualization.theme import (
    active_palette,
    axis_labels,
    direct_labels,
    line,
    new_axes,
    themed,
    title_block,
)

# Seed of the direction in which the derivatives are checked.
SEED = 2026
FLOW = Goal(through={"cut": 1.0})


def wall(cells: int = 6) -> SimplexMesh:
    """Return the corner of a wall with the thickness one and the inner length two.

    References:
        [EQ-PDE-MESH-001]. Each rectangle is cut into two triangles.

    """
    square = rectangle_mesh((0.0, 0.0), (3.0, 3.0), (cells, cells))
    return square.without(lambda x: x[0] > 1.0 and x[1] > 1.0)


@themed
def convergence_figures(output: Path) -> None:
    """Compare uniform and goal-oriented meshes and draw the last one.

    References:
        [EQ-PDE-DWR-001], [EQ-PDE-MESH-001], [REF-BECKER-RANNACHER-2001],
        [REF-MATPLOTLIB].

    """
    form = WeakForm(lambda x, u, g: g, fixed={"left": 0.0, "bottom": 0.0, "cut": 1.0})
    fine = solve_for_goal(form, wall(), FLOW, 5e-4, max_unknowns=6000)
    reference = fine.value
    print(f"heat flow {reference:.5f}; two straight walls without a corner: 4")
    history = [h for h in fine.history if h.unknowns < 0.4 * fine.history[-1].unknowns]
    for step in history[::3]:
        ratio = step.estimate / (reference - step.value)
        print(
            f"{step.unknowns:5d} unknowns: {step.value:.4f}, estimated error "
            f"{step.estimate:+.4f}, estimate / error {ratio:.3f}"
        )
    sizes, errors = [], []
    mesh = wall()
    for _ in range(4):
        found = solve_weak_form(form, mesh)
        sizes.append(float(len(found.values)))
        errors.append(abs(evaluate_goal(found, form, FLOW) - reference))
        mesh = mesh.refined()
    palette = active_palette()
    axes = new_axes(figsize=(7.2, 4.4))
    count = [float(h.unknowns) for h in history]
    plain = [abs(h.value - reference) for h in history]
    corrected = [abs(h.value + h.estimate - reference) for h in history]
    line(axes, sizes, errors, color=palette.series[1])
    line(axes, count, plain, color=palette.series[2])
    line(axes, count, corrected, color=palette.series[0])
    axes.set_xscale("log")
    axes.set_yscale("log")
    axis_labels(axes, "Unknowns", "Error of the heat flow")
    title_block(
        axes,
        "The dual solution finds the error and removes most of it",
        "Difference from a calculation with several thousand unknowns",
    )
    direct_labels(
        axes,
        [
            (sizes[-1], errors[-1], "uniform mesh", palette.series[1]),
            (count[-1], plain[-1], "goal-oriented mesh", palette.series[2]),
            (count[-1], corrected[-1], "with correction", palette.series[0]),
        ],
    )
    save_figure(axes.figure, output / "goal-oriented-convergence.png")
    axes.figure.clear()

    middle = solve_for_goal(form, wall(), FLOW, 6e-3).solution.mesh
    axes = new_axes(figsize=(5.6, 5.4))
    axes.triplot(
        [x[0] for x in middle.points],
        [x[1] for x in middle.points],
        middle.cells,
        color=palette.series[0],
        linewidth=0.7,
    )
    axes.set_aspect("equal")
    axes.set_ylim(-0.4, 3.1)
    axes.grid(visible=False)
    axes.text(2.0, 1.1, "inner side", ha="center", color=palette.ink)
    axes.text(1.5, -0.2, "outer side", ha="center", color=palette.ink)
    axis_labels(axes, "x", "y")
    title_block(
        axes,
        "The mesh is fine only at the inner corner",
        f"{len(middle.points)} points for an error of 0.1 per cent",
    )
    save_figure(axes.figure, output / "goal-oriented-mesh.png")
    axes.figure.clear()


def budget() -> None:
    """Put the numerical error beside the uncertainty of the material.

    References:
        [EQ-PDE-GOAL-001], [REF-HINZE-ETAL-2009].

    """
    form = WeakForm(
        lambda x, u, g, p: [(p[0] + p[1] * u) * v for v in g],
        fixed={"left": 0.0, "bottom": 0.0, "cut": lambda x, p: p[2]},
        parameters=3,
    )
    names = ("conductivity", "its slope", "inner temperature")
    values, standard = [1.0, 0.15, 1.0], [0.04, 0.03, 0.02]
    found = solve_for_goal(form, wall(), FLOW, 1e-2, parameters=values)
    print(f"flow with these values {found.value:.4f}")
    parts = [abs(g * s) for g, s in zip(found.gradient, standard, strict=True)]
    for name, part in zip(names, parts, strict=True):
        print(f"  from {name}: {part:.4f}")
    print(f"  from the mesh: {found.error:.4f}")
    # A direction in the space of the parameters, once by the adjoint solution and
    # once by two complete calculations on the same mesh.
    stream = random.Random(SEED)
    way = [stream.gauss(0.0, 1.0) for _ in values]
    mesh = found.solution.mesh
    ends = []
    for sign in (1.0, -1.0):
        moved = [v + sign * 1e-5 * w for v, w in zip(values, way, strict=True)]
        ends.append(
            evaluate_goal(solve_weak_form(form, mesh, parameters=moved), form, FLOW)
        )
    adjoint = math.fsum(g * w for g, w in zip(found.gradient, way, strict=True))
    print(f"adjoint {adjoint:.6f}, differences {(ends[0] - ends[1]) / 2e-5:.6f}")


def main() -> None:
    """Run both parts and write the figures.

    References:
        [EQ-PDE-FEM-001], [REF-BECKER-RANNACHER-2001], [REF-DORFLER-1996].

    """
    convergence_figures(Path(__file__).parent / "generated")
    budget()


if __name__ == "__main__":
    main()
