"""One number to a given accuracy: goal-oriented adaptive finite elements.

A calculation is usually about one number: a heat flow, a mean temperature, a
displacement at a load. The dual problem says how strongly an error at any place
changes this number. The residual of the solution, weighted with the dual solution,
is therefore an estimate of the error of the number, with its sign, and its parts
show where the mesh must be finer ([EQ-PDE-DWR-001]). The same dual solution gives
the derivatives of the number by all parameters of the equation at once
([EQ-PDE-GOAL-001]).

Main entry points:
    ``solve_for_goal``: value, error estimate, derivatives and mesh.

Assumptions:
    A goal that depends smoothly on the solution.

Common pitfalls:
    - The estimate is not a bound. It becomes accurate on fine meshes; on a coarse
      one it can miss a feature that the mesh does not show at all.
    - A value at a single point is not a smooth goal in two dimensions. Take the mean
      over a small region.
    - The error of a polygon in place of a curved boundary is not part of the
      estimate. Refine the curved part first.

References:
    [EQ-PDE-DWR-001], [EQ-PDE-GOAL-001], [REF-BECKER-RANNACHER-2001],
    [REF-DORFLER-1996], [REF-HINZE-ETAL-2009], [REF-RICHTER-WICK-2015].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.autodiff.graph import Program, trace_program
from uncertis.numerics.pde.mesh import SimplexMesh
from uncertis.numerics.pde.weak_form import (
    Factor,
    FiniteElementSolution,
    Goal,
    Place,
    Rows,
    Space,
    WeakForm,
    assemble,
    cell_inputs,
    checked_parameters,
    edge_inputs,
    newton,
    place_inputs,
)

__all__ = ["GoalResult", "GoalStep", "evaluate_goal", "solve_for_goal"]

Vector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class GoalStep:
    """One mesh of the adaptive calculation.

    Attributes:
        unknowns: Number of nodes times the number of unknown functions.
        value: The goal from the solution on this mesh.
        estimate: The estimated error, the true value minus ``value``.

    References:
        [EQ-PDE-DWR-001].

    """

    unknowns: int
    value: float
    estimate: float


@dataclass(frozen=True, slots=True)
class GoalResult:
    """A number that was calculated for its own sake.

    Attributes:
        value: The goal on the last mesh with the estimated error added.
        error: Size of the estimated error on the last mesh before the correction.
            The corrected value is more accurate as long as the estimate is.
        converged: Whether ``error`` is below the tolerance.
        gradient: Derivatives of the goal by the parameters, exact for the last mesh.
        solution: The solution on the last mesh.
        history: All meshes.

    References:
        [EQ-PDE-DWR-001], [REF-BECKER-RANNACHER-2001].

    """

    value: float
    error: float
    converged: bool
    gradient: Vector
    solution: FiniteElementSolution = field(repr=False)
    history: tuple[GoalStep, ...] = field(repr=False)


class _GoalPrograms:
    """The recorded parts of a goal for one equation.

    References:
        [EQ-PDE-GOAL-001].

    """

    __slots__ = ("edges", "goal", "inside", "weights")

    @_equation("EQ-PDE-GOAL-001")
    def __init__(self, form: WeakForm, goal: Goal, mesh: SimplexMesh) -> None:
        """Record the functions with their derivatives.

        Raises:
            ValueError: If the goal is empty, a name is not on the boundary, or a
                flow is asked for that the problem prescribes.

        References:
            [EQ-PDE-GOAL-001]. Derivatives by the unknowns and the parameters.

        """
        d, m, q = mesh.dimension, form.states, form.parameters
        names = set(mesh.labels.values())
        for label in [*goal.boundary, *goal.through]:
            if label not in names:
                raise ValueError(f"no part of the boundary is called {label!r}")
        if goal.volume is None and not goal.boundary and not goal.through:
            raise ValueError("the goal is empty")
        self.goal = goal
        self.inside: Program | None = None
        if goal.volume is not None:
            volume = goal.volume
            self.inside = _joint(
                lambda z: volume(*form._arguments(z, d)), d + m + m * d + q, d
            )
        self.edges: dict[str, Program] = {}
        for label, function in goal.boundary.items():

            @_equation("EQ-PDE-GOAL-001")
            def entry(z: Sequence[Any], function: Callable[..., Any] = function) -> Any:
                """Return the integrand on one part of the boundary.

                References:
                    [EQ-PDE-GOAL-001]. The function of the user is called.

                """
                u: Any = z[d] if m == 1 else z[d : d + m]
                return function(z[:d], u, *((z[d + m :],) if q else ()))

            self.edges[label] = _joint(entry, d + m + q, d)
        self.weights: dict[str, list[float]] = {}
        for label, factor in goal.through.items():
            entries = (
                [factor] * m if isinstance(factor, (int, float)) and m == 1 else factor
            )
            if isinstance(entries, (int, float)) or len(entries) != m:
                raise ValueError("through needs one factor for every unknown function")
            self.weights[label] = [float(v) for v in entries]
            held = form.held(Space(mesh, 1), label)
            if any(v and i not in held for i, v in enumerate(self.weights[label])):
                raise ValueError(
                    f"no values are fixed on {label!r}, so the problem prescribes "
                    "the flow through it"
                )


@_equation("EQ-PDE-GOAL-001")
def _joint(function: Callable[[Sequence[Any]], Any], size: int, d: int) -> Program:
    """Return a program of a number with its derivatives by all but coordinates.

    References:
        [EQ-PDE-GOAL-001]. The chain rule on the recording.

    """
    plain = trace_program(function, size)
    slope = plain.jacobian(range(d, size))
    return trace_program(lambda z: (*plain.evaluate(z), *slope.evaluate(z)), size)


@_equation("EQ-PDE-GOAL-001")
def _goal_terms(
    programs: _GoalPrograms,
    form: WeakForm,
    space: Space,
    u: Sequence[float],
    p: Sequence[float],
    points: Sequence[tuple[Place, list[float]]] | None = None,
) -> tuple[float, list[float], list[float]]:
    """Return the integrals of the goal with derivatives by nodes and parameters.

    The part ``through`` is not included.

    References:
        [EQ-PDE-GOAL-001]. The quadrature is the one of the equation.

    """
    m, d, q = form.states, space.mesh.dimension, form.parameters
    values: list[float] = []
    slope = [0.0] * (m * len(space.nodes))
    turned = [0.0] * q
    states = [(i, 0) for i in range(m)]
    batches = []
    if programs.inside is not None:
        sides = states + [(i, 1 + c) for i in range(m) for c in range(d)]
        batches.append((programs.inside, sides, points or cell_inputs(space, u, m, p)))
    for label, program in programs.edges.items():
        batches.append((program, states, edge_inputs(space, u, m, p, label)))
    for program, sides, places in batches:
        for at, inputs in places:
            found = program.evaluate(inputs)
            values.append(at.weight * found[0])
            for (i, c), v in zip(sides, found[1:], strict=False):
                v *= at.weight
                if v:
                    for k, s in zip(at.nodes, at.shapes[c], strict=True):
                        slope[m * k + i] += v * s
            for r in range(q):
                turned[r] += at.weight * found[1 + len(sides) + r]
    return math.fsum(values), slope, turned


@_equation("EQ-PDE-GOAL-001")
def _weights(programs: _GoalPrograms, space: Space, m: int) -> list[float]:
    """Return the test function whose residual is the flow through the boundary.

    References:
        [EQ-PDE-GOAL-001]. It is one at the points of the boundary part and falls to
        zero within one cell.

    """
    corner = [0.0] * (m * len(space.mesh.points))
    for label, factors in programs.weights.items():
        for k in space.nodes_on(label):
            if k < len(space.mesh.points):
                for i in range(m):
                    corner[m * k + i] = factors[i]
    return space.raised(corner, m) if space.degree == 2 else corner


@_equation("EQ-PDE-GOAL-001")
def _spilled(
    programs: _GoalPrograms,
    form: WeakForm,
    space: Space,
    u: Sequence[float],
    p: Sequence[float],
) -> tuple[float, list[float], list[float]]:
    """Return what the test function wrongly counts at corners, times minus one.

    Where two parts with fixed values meet, the test function of the one falls to
    zero along the first edge of the other. The flow through that edge, weighted with
    it, does not belong to the goal.

    Returns:
        The value and its derivatives by the nodal values and by the parameters.

    References:
        [EQ-PDE-GOAL-001]. ``-int (w - c) F . n ds`` over the edges with fixed values,
        where ``c`` is the factor of the part to which the edge belongs.

    """
    mesh, m, q = space.mesh, form.states, form.parameters
    slope, turned = [0.0] * (m * len(space.nodes)), [0.0] * q
    if mesh.dimension == 1 or not programs.weights:
        return 0.0, slope, turned
    d, corner = 2, _weights(programs, space, m)
    held = {name: form.held(space, name) for name in set(mesh.labels.values())}
    gaps: dict[tuple[int, ...], list[tuple[int, list[float]]]] = {}
    for facet, name in mesh.labels.items():
        factors = programs.weights.get(name, [0.0] * m)
        for i in held[name]:
            line = [corner[m * k + i] - factors[i] for k in facet]
            if any(line):
                gaps.setdefault(facet, []).append((i, line))
    sides = [(j, 0) for j in range(m)] + [
        (j, 1 + c) for j in range(m) for c in range(d)
    ]
    _, joint, by_p = form.inner(d)
    first = m * d + m
    values: list[float] = []
    beside = space.beside(gaps)
    inputs = place_inputs([at for _, at, _ in beside], u, m, p)
    for (facet, at, normal), (_, z) in zip(beside, inputs, strict=True):
        found = joint.evaluate(z)
        by_parameter = by_p.evaluate(z) if by_p is not None else ()
        shares = [at.barycentric[at.corners.index(k)] for k in facet]
        for i, line in gaps[facet]:
            weight = -at.weight * sum(map(mul, shares, line))
            for c, along in enumerate(normal):
                output, factor = d * i + c, weight * along
                values.append(factor * found[output])
                for t, (j, r) in enumerate(sides):
                    v = factor * found[first + output * len(sides) + t]
                    for k, shape in zip(at.nodes, at.shapes[r], strict=True):
                        slope[m * k + j] += v * shape
                for r in range(q):
                    turned[r] += factor * by_parameter[q * output + r]
    return math.fsum(values), slope, turned


@_equation("EQ-PDE-GOAL-001")
def evaluate_goal(solution: FiniteElementSolution, form: WeakForm, goal: Goal) -> float:
    """Return a goal for a given solution.

    Args:
        solution: The solution.
        form: The equation that was solved.
        goal: The goal.

    Equation:
        [EQ-PDE-GOAL-001].

    References:
        [EQ-PDE-GOAL-001].

    """
    space, u, p = solution.space, solution.values, solution.parameters
    programs = _GoalPrograms(form, goal, space.mesh)
    value, _, _ = _goal_terms(programs, form, space, u, p)
    if programs.weights:
        residual, _ = assemble(form, space, u, p, False)
        weights = _weights(programs, space, form.states)
        value += math.fsum(w * r for w, r in zip(weights, residual, strict=True))
        value += _spilled(programs, form, space, u, p)[0]
    return value


@_equation("EQ-PDE-DWR-001")
@_equation("EQ-PDE-GOAL-001")
@_source("REF-BECKER-RANNACHER-2001", where=None, relation="background")
@_source("REF-DORFLER-1996", where=None, relation="background")
@_source("REF-HINZE-ETAL-2009", where=None, relation="background")
def solve_for_goal(
    form: WeakForm,
    mesh: SimplexMesh,
    goal: Goal,
    tolerance: float,
    *,
    parameters: Sequence[float] = (),
    max_unknowns: int = 3000,
    fraction: float = 0.6,
    guess: Callable[[tuple[float, ...]], Any] | None = None,
) -> GoalResult:
    """Calculate one number of the solution of an equation to a given accuracy.

    Linear elements give the solution, quadratic ones the dual solution. Cells with
    the largest share of the error are cut until the estimate is below the
    tolerance.

    Args:
        form: The equation.
        mesh: The first mesh.
        goal: The number.
        tolerance: Largest estimated error.
        parameters: Values of the parameters.
        max_unknowns: The calculation stops at the first mesh with more unknowns.
        fraction: Share of the error whose cells are cut in one round.
        guess: First guess for a nonlinear equation.

    Returns:
        Corrected value, error estimate, derivatives and the history.

    Raises:
        ArithmeticError: If an equation cannot be solved.
        ValueError: If an argument does not fit.

    Equation:
        [EQ-PDE-DWR-001], [EQ-PDE-GOAL-001].

    References:
        [EQ-PDE-DWR-001], [EQ-PDE-GOAL-001], [REF-BECKER-RANNACHER-2001],
        [REF-DORFLER-1996], [REF-HINZE-ETAL-2009].

    """
    limit = positive_real(tolerance, "tolerance")
    integer_at_least(max_unknowns, "max_unknowns")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must lie in (0, 1]")
    p, m = checked_parameters(form, parameters), form.states
    programs = _GoalPrograms(form, goal, mesh)
    coarse = Space(mesh, 1)
    u = [0.0] * (m * len(coarse.nodes))
    if guess is not None:
        for k, x in enumerate(coarse.nodes):
            given = guess(x)
            entries = given if isinstance(given, (list, tuple)) else [given]
            for i, v in enumerate(entries):
                u[m * k + i] = float(v)
    history: list[GoalStep] = []
    while True:
        u, count, factor = newton(form, coarse, u, p, 1e-10)
        value, shares = _estimated(programs, form, coarse, u, p)
        estimate = math.fsum(shares)
        history.append(GoalStep(len(u), value, estimate))
        done = abs(estimate) <= limit
        if done or len(u) >= max_unknowns:
            break
        marked = _marked(coarse.mesh, shares, fraction)
        finer = coarse.mesh.refined(marked)
        u = _carried(finer, u, m)
        coarse = Space(finer, 1)
    solution = FiniteElementSolution(coarse, tuple(u), m, p, count)
    return GoalResult(
        value=value + estimate,
        error=abs(estimate),
        converged=done,
        gradient=_gradient(programs, form, coarse, u, p, factor),
        solution=solution,
        history=tuple(history),
    )


@_equation("EQ-PDE-DWR-001")
@_source("REF-BECKER-RANNACHER-2001", where=None, relation="background")
def _estimated(
    programs: _GoalPrograms,
    form: WeakForm,
    coarse: Space,
    u: Sequence[float],
    p: Sequence[float],
) -> tuple[float, list[float]]:
    """Return the goal and the share of its error at every point of the mesh.

    References:
        [EQ-PDE-DWR-001], [REF-BECKER-RANNACHER-2001]. The weight is the dual solution
        minus its linear interpolant; hat functions divide it among the points. The
        interpolation error of the fixed values is weighted with the reaction.

    """
    m, mesh = form.states, coarse.mesh
    fine = Space(mesh, 2)
    raised = fine.raised(u, m)
    points = cell_inputs(fine, raised, m, p)
    residual, rows = assemble(form, fine, raised, p, True, points=points)
    value, slope, _ = _goal_terms(programs, form, fine, raised, p, points)
    if programs.weights:
        weights = _weights(programs, fine, m)
        value += math.fsum(w * r for w, r in zip(weights, residual, strict=True))
        slope = _plus_transposed(slope, rows, weights)
        spilled, extra, _ = _spilled(programs, form, fine, raised, p)
        value += spilled
        slope = [a + b for a, b in zip(slope, extra, strict=True)]
    fixed, _ = form.closed_values(fine, p)
    dual = Factor(rows, fixed).solve(slope, transposed=True)
    smooth = fine.raised(dual[: m * len(mesh.points)], m)
    rest = [a - b for a, b in zip(dual, smooth, strict=True)]
    shares = _shared(form, fine, raised, p, rest, points)
    # Fixed values that are not linear along an edge are an error of their own.
    left = _plus_transposed(slope, rows, [-z for z in dual])
    for (a, b), k in fine.edges.items():
        for i in range(m):
            if m * k + i in fixed:
                missing = fixed[m * k + i] - raised[m * k + i]
                shares[a] += 0.5 * left[m * k + i] * missing
                shares[b] += 0.5 * left[m * k + i] * missing
    return value, shares


@_equation("EQ-PDE-GOAL-001")
def _plus_transposed(
    slope: Sequence[float], rows: Rows, weights: Sequence[float]
) -> list[float]:
    """Return ``slope + K' w``.

    References:
        [EQ-PDE-GOAL-001]. The derivative of ``w . R(u)``.

    """
    out = list(slope)
    for w, row in zip(weights, rows, strict=True):
        if w:
            for j, v in row.items():
                out[j] += w * v
    return out


@_equation("EQ-PDE-DWR-001")
@_source("REF-RICHTER-WICK-2015", where=None, relation="background")
def _shared(
    form: WeakForm,
    space: Space,
    u: Sequence[float],
    p: Sequence[float],
    weight: Sequence[float],
    points: Sequence[tuple[Place, list[float]]],
) -> list[float]:
    """Return ``-R(u)(w h_k)`` for the hat function ``h_k`` of every point.

    References:
        [EQ-PDE-DWR-001], [REF-RICHTER-WICK-2015]. The hat functions add to one, so
        that the shares add to the whole estimate.

    """
    m, d = form.states, space.mesh.dimension
    shares = [0.0] * len(space.mesh.points)
    plain, _, _ = form.inner(d)
    for at, inputs in points:
        found = plain.evaluate(inputs)
        for i in range(m):
            local = [weight[m * k + i] for k in at.nodes]
            here = sum(map(mul, at.shapes[0], local))
            flux = found[d * i : d * (i + 1)]
            even = here * found[m * d + i] + sum(
                f * sum(map(mul, line, local))
                for f, line in zip(flux, at.shapes[1:], strict=True)
            )
            for corner, hat, lean in zip(
                at.corners, at.barycentric, at.tilts, strict=True
            ):
                total = hat * even + here * sum(map(mul, flux, lean))
                shares[corner] -= at.weight * total
    for label in form.inflows:
        plain, _, _ = form.outer(d, label)
        for at, inputs in edge_inputs(space, u, m, p, label):
            found = plain.evaluate(inputs)
            for i in range(m):
                here = sum(
                    v * weight[m * k + i]
                    for v, k in zip(at.shapes[0], at.nodes, strict=True)
                )
                for corner, hat in zip(at.corners, at.barycentric, strict=True):
                    shares[corner] -= at.weight * hat * here * found[i]
    return shares


@_equation("EQ-PDE-DWR-001")
@_source("REF-DORFLER-1996", where=None, relation="background")
def _marked(mesh: SimplexMesh, shares: Sequence[float], fraction: float) -> list[int]:
    """Return the cells that carry a given fraction of the error.

    References:
        [EQ-PDE-DWR-001], [REF-DORFLER-1996]. The share of a point is divided among
        its cells; the largest cells are taken first.

    """
    around = [0] * len(shares)
    for cell in mesh.cells:
        for i in cell:
            around[i] += 1
    size = [sum(abs(shares[i]) / around[i] for i in cell) for cell in mesh.cells]
    order = sorted(range(len(size)), key=lambda k: -size[k])
    goal, total, marked = fraction * math.fsum(size), 0.0, []
    for k in order:
        marked.append(k)
        total += size[k]
        if total >= goal:
            break
    return marked


@_equation("EQ-PDE-DWR-001")
def _carried(finer: SimplexMesh, u: Sequence[float], m: int) -> list[float]:
    """Return values on a finer mesh as the first guess there.

    References:
        [EQ-PDE-DWR-001]. New points take the mean of the ends of their edge.

    """
    return list(u) + [
        0.5 * (u[m * a + i] + u[m * b + i]) for a, b in finer.parents for i in range(m)
    ]


@_equation("EQ-PDE-GOAL-001")
@_source("REF-HINZE-ETAL-2009", where=None, relation="background")
def _gradient(
    programs: _GoalPrograms,
    form: WeakForm,
    space: Space,
    u: Sequence[float],
    p: Sequence[float],
    factor: Factor,
) -> Vector:
    """Return the derivatives of the goal by the parameters.

    References:
        [EQ-PDE-GOAL-001], [REF-HINZE-ETAL-2009]. One adjoint solution serves all
        parameters. Fixed values that depend on the parameters enter through the
        reaction at their nodes.

    """
    q, m, d = form.parameters, form.states, space.mesh.dimension
    if not q:
        return ()
    _, rows = assemble(form, space, u, p, True)
    _, slope, turned = _goal_terms(programs, form, space, u, p)
    weights = [0.0] * len(u)
    if programs.weights:
        weights = _weights(programs, space, m)
        slope = _plus_transposed(slope, rows, weights)
        _, extra, moved_goal = _spilled(programs, form, space, u, p)
        slope = [a + b for a, b in zip(slope, extra, strict=True)]
        turned = [a + b for a, b in zip(turned, moved_goal, strict=True)]
    dual = factor.solve(slope, transposed=True)
    test = [w - z for w, z in zip(weights, dual, strict=True)]
    left = _plus_transposed(slope, rows, [-z for z in dual])
    _, moved = form.closed_values(space, p)
    for i, line in moved.items():
        for r in range(q):
            turned[r] += left[i] * line[r]
    parts = [(i, 1 + c) for i in range(m) for c in range(d)] + [
        (i, 0) for i in range(m)
    ]
    batches = [(form.inner(d)[2], parts, cell_inputs(space, u, m, p))]
    for label in form.inflows:
        single = [(i, 0) for i in range(m)]
        batches.append(
            (form.outer(d, label)[2], single, edge_inputs(space, u, m, p, label))
        )
    for by_p, tests, places in batches:
        if by_p is None:
            continue
        for at, inputs in places:
            found = by_p.evaluate(inputs)
            for place, (i, c) in enumerate(tests):
                v = at.weight * sum(
                    s * test[m * k + i]
                    for s, k in zip(at.shapes[c], at.nodes, strict=True)
                )
                for r in range(q):
                    turned[r] += v * found[q * place + r]
    return tuple(turned)
