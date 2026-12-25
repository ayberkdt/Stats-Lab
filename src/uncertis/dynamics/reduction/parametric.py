"""Small models for all values of parameters.

A reduced model belongs to one set of parameters. For new ones there are two ways.

The first keeps one space that holds the important motions for all parameters. It is
collected at a few values, always where the bound of the error is largest, until the
bound is small everywhere ([EQ-REDUCE-PARAM-002]). Each new model comes with its own
bound.

The second one interpolates. The entries of two bases cannot be averaged, because the
same space has many bases. The spaces themselves are points of a manifold, and there
they can be interpolated ([EQ-REDUCE-PARAM-001]). The models are as small as those at
the given parameters, but nothing is proved about them.

Main entry points:
    ``reduce_family``, ``ModelFamily``: one space for all parameters, with bounds.
    ``SpaceFamily``: spaces at given parameters and between them, and the models that
        belong to them.

Assumptions:
    Stable linear systems whose matrices depend continuously on the parameters.

Common pitfalls:
    - The bound of a family was tested at the candidates. For any other parameters
      ``ModelFamily.at`` computes a new one; use that.
    - Interpolation needs given parameters that are dense enough. If a detail moves by
      more than its own width between two of them, the space between is good for
      neither, and a model with separate ``tests`` can even be unstable. That is
      refused, but a poor model is not noticed. Leave out some of the given parameters
      and compare.

References:
    [EQ-REDUCE-PARAM-001], [EQ-REDUCE-PARAM-002], [EQ-OPT-GRASS-002],
    [REF-AMSALLEM-FARHAT-2008], [REF-HAASDONK-OHLBERGER-2011].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, positive_real
from uncertis.dynamics.reduction.affine import FamilyTables, SystemFamily
from uncertis.dynamics.reduction.balancing import (
    ReducedModel,
    balanced_truncation,
    truncated_projection,
)
from uncertis.dynamics.reduction.projection import project
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import Vector, singular_value_decomposition
from uncertis.numerics.matrix_equations import ShiftedSystem, StableForm
from uncertis.numerics.matrix_equations.columns import (
    gram,
    size,
    small_solution,
)
from uncertis.numerics.optimize.manifold.grassmann import Grassmann

__all__ = ["ModelFamily", "SpaceFamily", "reduce_family"]

# Least singular value of ``W' M V`` relative to ``M V``; rounding is divided by it.
_LEAST = 1e-8

Block = Sequence[Sequence[float]]
Parameters = float | Sequence[float]


class SpaceFamily:
    """Spaces that depend on parameters, known at a few values.

    Attributes:
        parameters: The given parameters as tuples.
        manifold: The manifold of the spaces.
        angles: For every given parameter the largest angle to the space at the
            nearest other one, or to its tests.

    References:
        [EQ-REDUCE-PARAM-001], [REF-AMSALLEM-FARHAT-2008].

    """

    __slots__ = (
        "_center",
        "_points",
        "_scales",
        "_steps",
        "_tests",
        "angles",
        "manifold",
        "parameters",
    )
    angles: tuple[float, ...]

    @_equation("EQ-REDUCE-PARAM-001")
    @_source("REF-AMSALLEM-FARHAT-2008", where=None, relation="background")
    def __init__(
        self,
        parameters: Sequence[Parameters],
        spaces: Sequence[Block],
        tests: Sequence[Block] | None = None,
    ) -> None:
        """Move all spaces to the tangent space of the one in the middle.

        Args:
            parameters: At least two different sets of parameters.
            spaces: For each the columns that span the space, for example the ``lift``
                of a reduced model. Any basis is possible.
            tests: For each the columns that weigh the equations, for example its
                ``restriction``. Without them the space is used for both.

        Raises:
            ValueError: If shapes do not fit, or two spaces have an angle of 90 degrees.

        References:
            [EQ-REDUCE-PARAM-001], [REF-AMSALLEM-FARHAT-2008]. Logarithms at a space
            whose parameters lie in the middle.

        """
        given = [
            tuple(map(float, p)) if isinstance(p, Sequence) else (float(p),)
            for p in parameters
        ]
        if len(given) < 2 or len(set(given)) != len(given) or len(spaces) != len(given):
            raise ValueError("two or more different parameters need one space each")
        if len({len(p) for p in given}) != 1:
            raise ValueError("all parameters need the same number of entries")
        if len({(len(s), len(s[0])) for s in spaces}) != 1:
            raise ValueError("all spaces need the same dimensions")
        self.parameters = tuple(given)
        self.manifold = Grassmann(len(spaces[0][0]), len(spaces[0]))
        self._points = [self.manifold.spanned(s) for s in spaces]
        self._scales = [
            max(p[j] for p in given) - min(p[j] for p in given) or 1.0
            for j in range(len(given[0]))
        ]
        far = [max(self._far(p, q) for q in given) for p in given]
        self._center = far.index(min(far))
        base = self._points[self._center]
        self._steps = [self.manifold.logarithm(base, y) for y in self._points]
        angles = [
            max(self.manifold.principal_angles(y, self._points[self._next(k)]))
            for k, y in enumerate(self._points)
        ]
        self._tests = None if tests is None else SpaceFamily(parameters, tests)
        if self._tests is not None:
            if self._tests.manifold.shape != self.manifold.shape:
                raise ValueError("tests need the same dimensions as the spaces")
            angles = [*map(max, angles, self._tests.angles)]
        self.angles = tuple(angles)

    @_equation("EQ-REDUCE-PARAM-001")
    def _far(self, p: Sequence[float], q: Sequence[float]) -> float:
        """Return the distance of two sets of parameters relative to their spread.

        References:
            [EQ-REDUCE-PARAM-001]. Every parameter is divided by its range.

        """
        return math.hypot(
            *((a - b) / s for a, b, s in zip(p, q, self._scales, strict=True))
        )

    @_equation("EQ-REDUCE-PARAM-001")
    def _next(self, k: int) -> int:
        """Return the number of the nearest other parameters.

        References:
            [EQ-REDUCE-PARAM-001]. No other equation is evaluated.

        """
        others = [j for j in range(len(self.parameters)) if j != k]
        return min(
            others, key=lambda j: self._far(self.parameters[j], self.parameters[k])
        )

    @_equation("EQ-REDUCE-PARAM-001")
    def weights(self, parameters: Parameters) -> Vector:
        """Return the share of every given space for new parameters.

        The shares add up to one. For one parameter they are those of the natural cubic
        spline through the given values.

        Raises:
            ValueError: If the number of parameters is wrong.

        References:
            [EQ-REDUCE-PARAM-001]. Cubes of distances and a linear function.

        """
        at = (
            tuple(map(float, parameters))
            if isinstance(parameters, Sequence)
            else (float(parameters),)
        )
        if len(at) != len(self._scales):
            raise ValueError("the number of parameters is wrong")
        n, d = len(self.parameters), len(at)
        lines = [
            [1.0, *(v / s for v, s in zip(p, self._scales, strict=True))]
            for p in self.parameters
        ]
        # Without enough values for a linear function only the constant is kept.
        terms = d + 1 if _spread(lines) else 1
        rows = [
            [self._far(p, q) ** 3 for q in self.parameters] + lines[i][:terms]
            for i, p in enumerate(self.parameters)
        ]
        rows += [[line[j] for line in lines] + [0.0] * terms for j in range(terms)]
        here = [self._far(at, q) ** 3 for q in self.parameters]
        here += [1.0, *(v / s for v, s in zip(at, self._scales, strict=True))][:terms]
        return tuple(small_solution(rows, here)[:n])

    @_equation("EQ-REDUCE-PARAM-001")
    @_source("REF-AMSALLEM-FARHAT-2008", where=None, relation="background")
    def space(self, parameters: Parameters) -> tuple[tuple[float, ...], ...]:
        """Return orthonormal columns that span the space for new parameters.

        References:
            [EQ-REDUCE-PARAM-001], [REF-AMSALLEM-FARHAT-2008]. The end of the way whose
            velocity is the weighted sum of the logarithms.

        """
        shares = self.weights(parameters)
        step = tuple(
            math.fsum(w * v for w, v in zip(shares, entries, strict=True))
            for entries in zip(*self._steps, strict=True)
        )
        point = self.manifold.exponential(self._points[self._center], step)
        return tuple(zip(*self.manifold.as_matrix(point), strict=True))

    @_equation("EQ-REDUCE-PARAM-001")
    @_source("REF-AMSALLEM-FARHAT-2008", where=None, relation="background")
    def model(self, system: LinearSystem, parameters: Parameters) -> LinearSystem:
        """Return the small model of a system in the space for its parameters.

        Nothing is proved about its error. ``reduce_family`` gives models with a bound.

        Args:
            system: The large system for these parameters.
            parameters: The parameters.

        Raises:
            ValueError: If the space and its tests do not fit to each other, so that the
                model is not stable, or if the dimensions are wrong.

        References:
            [EQ-REDUCE-PARAM-001], [REF-AMSALLEM-FARHAT-2008]. The matrices
            ``(W' M V)^-1 W' A V``, ``(W' M V)^-1 W' B`` and ``C V``.

        """
        if system.size != self.manifold.shape[0]:
            raise ValueError("the spaces belong to a system of another size")
        lift = [[*column] for column in self.space(parameters)]
        tests = lift if self._tests is None else self._tests.space(parameters)
        solver = ShiftedSystem(system.state, system.mass)
        heavy = solver.weighted(lift)
        pairing = gram(tests, heavy)
        sizes = singular_value_decomposition(tuple(map(tuple, pairing))).singular_values
        if min(sizes) > _LEAST * size(heavy):
            state = _tested(pairing, tests, solver.image(lift))
            if _stable(state):
                return LinearSystem(
                    state,
                    _tested(pairing, tests, [*zip(*system.inputs, strict=True)]),
                    gram(system.outputs, lift),
                    system.feedthrough,
                )
        raise ValueError(
            "the space and its tests do not fit to each other at these parameters; "
            "more given parameters are needed"
        )

    @_equation("EQ-REDUCE-PARAM-001")
    def nearest(self, parameters: Parameters) -> tuple[tuple[float, ...], ...]:
        """Return the given space whose parameters are nearest, for a comparison.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-REDUCE-PARAM-001]. No other equation is evaluated.

        """
        at = (
            tuple(map(float, parameters))
            if isinstance(parameters, Sequence)
            else (float(parameters),)
        )
        finite_entries(at, "parameters")
        k = min(
            range(len(self.parameters)),
            key=lambda j: self._far(at, self.parameters[j]),
        )
        return tuple(zip(*self.manifold.as_matrix(self._points[k]), strict=True))


@_equation("EQ-REDUCE-PARAM-001")
def _tested(pairing: Block, tests: Block, columns: Block) -> list[tuple[float, ...]]:
    """Return the rows of ``(W' M V)^-1 W' Z`` for the columns of ``Z``.

    References:
        [EQ-REDUCE-PARAM-001]. No other equation is evaluated.

    """
    seen = zip(*gram(tests, columns), strict=True)
    return [*zip(*(small_solution(pairing, c) for c in seen), strict=True)]


@_equation("EQ-REDUCE-PARAM-001")
def _stable(state: Block) -> bool:
    """Return whether all eigenvalues of a small matrix have negative real parts.

    References:
        [EQ-REDUCE-PARAM-001]. No other equation is evaluated.

    """
    try:
        StableForm(state)
    except ValueError:
        return False
    return True


@_equation("EQ-REDUCE-PARAM-001")
def _spread(lines: Sequence[Sequence[float]]) -> bool:
    """Return whether the parameters determine a linear function.

    References:
        [EQ-REDUCE-PARAM-001]. The rank of the rows ``(1, p)``.

    """
    rest = [list(row) for row in lines]
    width = len(rest[0])
    for j in range(width):
        pivot = max(range(len(rest)), key=lambda i: abs(rest[i][j]), default=-1)
        if pivot < 0 or abs(rest[pivot][j]) <= 1e-9:
            return False
        head = rest.pop(pivot)
        rest = [
            [v - row[j] / head[j] * h for v, h in zip(row, head, strict=True)]
            for row in rest
        ]
    return True


@dataclass(frozen=True)
class ModelFamily:
    """Small models with a bound of their error for all values of parameters.

    Attributes:
        space: Columns of the space that is used for all parameters.
        chosen: The parameters at which the space was collected.
        bound: Largest bound of the error of the space over the candidates.
        converged: Whether ``bound`` is below the tolerance.

    References:
        [EQ-REDUCE-PARAM-002].

    """

    space: tuple[tuple[float, ...], ...] = field(repr=False)
    chosen: tuple[Parameters, ...]
    bound: float
    converged: bool
    _build: Callable[[Parameters], LinearSystem] = field(repr=False, compare=False)
    _tables: FamilyTables | None = field(default=None, repr=False, compare=False)

    @_equation("EQ-REDUCE-PARAM-002")
    @_source("REF-HAASDONK-OHLBERGER-2011", where=None, relation="background")
    def at(
        self,
        parameters: Parameters,
        *,
        order: int | None = None,
        tolerance: float | None = None,
        columns: bool = True,
    ) -> ReducedModel:
        """Return the small model for a set of parameters, with a bound of its error.

        For a ``SystemFamily`` everything that depends on the size of the systems was
        computed once, and a call costs the same for all sizes.

        Args:
            parameters: The parameters.
            order: Number of states.
            tolerance: Alternatively the largest error of the transfer function.
            columns: Whether to compute ``lift`` and ``restriction``, the only part
                whose cost depends on the size.

        Raises:
            ValueError: If the energy of the system can grow at these parameters, or the
                tolerance cannot be reached.

        References:
            [EQ-REDUCE-PARAM-002], [REF-HAASDONK-OHLBERGER-2011]. The errors of the
            projection and of the balanced truncation of the projected system add up.

        """
        if self._tables is not None:
            found = self._tables.project(parameters)
        else:
            found = project(self._build(parameters), self.space)
        lost = found.gain_error
        if lost is None:
            raise ValueError("no bound, because the energy of the system can grow")
        if tolerance is not None and lost >= positive_real(tolerance, "tolerance"):
            raise ValueError(
                f"the space of the family has an error of {lost:.1e} here; collect "
                "it with a smaller tolerance"
            )
        return truncated_projection(
            found, order=order, tolerance=tolerance, columns=columns
        )


@_equation("EQ-REDUCE-PARAM-002")
@_source("REF-HAASDONK-OHLBERGER-2011", where=None, relation="background")
def reduce_family(
    build: Callable[[Parameters], LinearSystem],
    candidates: Sequence[Parameters],
    tolerance: float,
    *,
    directions: int = 8,
    largest: int = 10,
) -> ModelFamily:
    """Return one small space for all parameters, with a bound of the error.

    Args:
        build: Returns the large system for a set of parameters. If the matrix is a sum
            of fixed parts, give a ``SystemFamily``; new models are then cheap.
        candidates: Parameters that cover the range of interest. The space is collected
            at some of them, and its bound is evaluated at all.
        tolerance: Wanted bound of the error of the transfer function.
        directions: Largest number of balanced states that are taken from one system;
            each gives two columns.
        largest: Largest number of systems from which the space is collected.

    Returns:
        The family. Look at ``converged``.

    Raises:
        ValueError: If there are no candidates, or there is no bound because the energy
            of a system can grow.

    Equation:
        [EQ-REDUCE-PARAM-002].

    References:
        [EQ-REDUCE-PARAM-002], [REF-HAASDONK-OHLBERGER-2011].

    """
    if not candidates:
        raise ValueError("at least one set of parameters is needed")
    goal = positive_real(tolerance, "tolerance")
    systems = [build(p) for p in candidates]
    waiting = list(range(len(systems)))
    here = waiting[len(waiting) // 2]
    chosen: list[int] = []
    space: list[list[float]] = []
    bound = math.inf
    for _ in range(integer_at_least(largest, "largest")):
        chosen.append(here)
        waiting.remove(here)
        space += _columns(systems[here], integer_at_least(directions, "directions"))
        space = _independent(space)
        bounds = {}
        for k in [*chosen, *waiting]:
            error = project(systems[k], space).gain_error
            if error is None:
                raise ValueError(
                    "there is no bound, because the energy of a system can grow"
                )
            bounds[k] = error
        bound = max(bounds.values())
        if bound <= goal or not waiting:
            break
        here = max(waiting, key=lambda k: bounds[k])
    places = tuple(candidates[k] for k in chosen)
    tables = None
    if isinstance(build, SystemFamily):
        tables = FamilyTables(build, space, places)
    return ModelFamily(
        tuple(map(tuple, space)), places, bound, bound <= goal, build, tables
    )


@_equation("EQ-REDUCE-PARAM-002")
def _columns(system: LinearSystem, count: int) -> list[list[float]]:
    """Return the balanced states of a system, for inputs and for outputs.

    References:
        [EQ-REDUCE-PARAM-002]. As many as matter, at most ``count``.

    """
    while True:
        try:
            found = balanced_truncation(system, order=count)
        except ValueError:
            if count == 1:
                raise
            count -= 1
            continue
        return [list(c) for c in (*found.lift, *found.restriction)]


@_equation("EQ-REDUCE-PARAM-002")
def _independent(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return orthonormal columns without directions that are nearly contained.

    References:
        [EQ-REDUCE-PARAM-002]. Gram and Schmidt, twice.

    """
    found: list[list[float]] = []
    for column in columns:
        length = math.hypot(*column)
        rest = [v / length for v in column]
        for _ in range(2):
            for q in found:
                share = math.fsum(a * b for a, b in zip(q, rest, strict=True))
                rest = [a - share * b for a, b in zip(rest, q, strict=True)]
        length = math.hypot(*rest)
        if length > 1e-8:
            found.append([v / length for v in rest])
    return found
