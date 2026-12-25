"""What a nonlinear system can reach, what its outputs show, and how to make it linear.

A system ``x' = f(x) + u_1 g_1(x) + ... + u_m g_m(x)`` can move in directions that no
input has: by driving forward and back while turning, a car moves sideways. These
directions are brackets of the fields ``f`` and ``g_i``. Brackets, and derivatives of
the outputs along the fields, decide four questions near a point:

- Which states can be reached at all, and from an equilibrium also in any short time?
- Can the state be found from the outputs?
- After how many derivatives does an input appear in an output?
- Can a feedback make the system linear?

The fields are expanded in power series. If the point and the series have rational
numbers, all ranks are exact and the answers are theorems. Otherwise ranks are decided
with a tolerance, and ``exact`` is false.

Main entry points:
    ``ControlAffineSystem``: fields of the drift and of the inputs, and the outputs.
    ``accessibility``: rank of all brackets up to a depth, and the growth of the rank.
    ``small_time_controllability``: the condition of Sussmann, and a necessary one.
    ``observability``: rank of the derivatives of the outputs, unobservable directions.
    ``relative_degree``, ``LinearizingFeedback``: inputs and outputs made linear.
    ``feedback_linearizability``: whether the whole state can be made linear.

Assumptions:
    Analytic fields, written with operators and ``admath``. Inputs may have both signs.

Common pitfalls:
    - A rank below the dimension at some depth is not a proof that states cannot be
      reached. Longer brackets could add directions.
    - Special points can have a smaller rank than their neighbours. Look at a second
      point as well.
    - Everything here is local. The inputs that reach a state can be large.

Guide: docs/foundations/nonlinear-control-structure.md. The decisions are recorded in
ADR-0642.

References:
    [EQ-CTRL-LIE-001], [EQ-CTRL-LIE-002], [EQ-CTRL-LIE-003], [EQ-CTRL-LIE-004],
    [EQ-CTRL-LIE-005], [REF-SUSSMANN-1987], [REF-HERMANN-KRENER-1977],
    [REF-ISIDORI-1995].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.differential_algebra import TruncatedSeries, taylor_expand

__all__ = [
    "Accessibility",
    "ControlAffineSystem",
    "FeedbackLinearizability",
    "LinearizingFeedback",
    "LocalControllability",
    "Observability",
    "RelativeDegree",
    "accessibility",
    "feedback_linearizability",
    "observability",
    "relative_degree",
    "small_time_controllability",
]

Number = Any
Field = tuple[TruncatedSeries, ...]
Tree = int | tuple["Tree", "Tree"]

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ControlAffineSystem:
    """The system ``x' = f(x) + sum_i u_i g_i(x)`` with the outputs ``y = h(x)``.

    Args:
        dimension: Number of coordinates of the state.
        inputs: The fields ``g_i``, functions of the state that return a sequence.
        drift: The field ``f``; none for systems that stand still without input.
        outputs: The function ``h``.
        input_names: Names of the inputs in the results.

    References:
        [EQ-CTRL-LIE-001], [REF-ISIDORI-1995].

    """

    dimension: int
    inputs: tuple[Callable[[Sequence[Number]], Sequence[Number]], ...]
    drift: Callable[[Sequence[Number]], Sequence[Number]] | None = None
    outputs: Callable[[Sequence[Number]], Sequence[Number]] | None = None
    input_names: tuple[str, ...] = ()

    @_equation("EQ-CTRL-LIE-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if self.dimension < 1:
            raise ValueError("dimension must be positive")
        if not self.inputs and self.drift is None:
            raise ValueError("a system needs a drift or an input")
        names = self.input_names or tuple(f"g{i + 1}" for i in range(len(self.inputs)))
        if len(names) != len(self.inputs):
            raise ValueError("one name is needed for each input")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "input_names", tuple(names))


@dataclass(frozen=True)
class Accessibility:
    """Directions that brackets of a certain length give at a point.

    Args:
        dimension: Number of coordinates.
        rank: Number of independent directions from all brackets.
        strong_rank: The same for brackets with at least one input.
        growth: Rank with brackets of at most 1, 2, ... fields.
        brackets: Independent brackets, the shortest first.
        directions: Their values at the point.
        unreached: Independent linear functions of the velocity that vanish for all
            brackets. If the rank stays below the dimension everywhere, they are the
            gradients of quantities that no input can change.
        depth: Largest number of fields in a bracket that was looked at.
        exact: Whether all numbers are rational, so that the ranks are proved.

    References:
        [EQ-CTRL-LIE-001], [REF-HERMANN-KRENER-1977].

    """

    dimension: int
    rank: int
    strong_rank: int
    growth: tuple[int, ...]
    brackets: tuple[str, ...]
    directions: tuple[tuple[Number, ...], ...]
    unreached: tuple[tuple[Number, ...], ...]
    depth: int
    exact: bool

    @property
    @_equation("EQ-CTRL-LIE-001")
    def is_accessible(self) -> bool:
        """Return whether the states that can be reached fill an open set.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return self.rank == self.dimension

    @property
    @_equation("EQ-CTRL-LIE-001")
    def is_strongly_accessible(self) -> bool:
        """Return whether this holds for the states at every fixed short time.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return self.strong_rank == self.dimension


@dataclass(frozen=True)
class LocalControllability:
    """Whether all states near an equilibrium can be reached in any short time.

    Args:
        verdict: ``"controllable"`` if the sufficient condition holds,
            ``"not controllable"`` if a necessary one fails, otherwise ``"undecided"``.
        reason: A sentence that says why.
        weight: The weight of the drift with which the condition holds, zero if the
            linear part is controllable, or ``None``.
        obstructions: Brackets that are not balanced by shorter ones.
        exact: Whether all numbers are rational, so that the verdict is proved.

    References:
        [EQ-CTRL-LIE-002], [REF-SUSSMANN-1987], [REF-SUSSMANN-1983].

    """

    verdict: str
    reason: str
    weight: Fraction | None
    obstructions: tuple[str, ...]
    exact: bool


@dataclass(frozen=True)
class Observability:
    """What the outputs and their derivatives say about the state.

    Args:
        dimension: Number of coordinates.
        rank: Number of independent differentials.
        functions: Independent derivatives of the outputs.
        unobservable: Directions in which none of the functions changes.
        depth: Largest number of derivatives that was looked at.
        exact: Whether all numbers are rational, so that the rank is proved.

    References:
        [EQ-CTRL-LIE-003], [REF-HERMANN-KRENER-1977].

    """

    dimension: int
    rank: int
    functions: tuple[str, ...]
    unobservable: tuple[tuple[Number, ...], ...]
    depth: int
    exact: bool

    @property
    @_equation("EQ-CTRL-LIE-003")
    def is_locally_observable(self) -> bool:
        """Return whether states near each other can be told apart by the outputs.

        References:
            [EQ-CTRL-LIE-003]. No other equation is evaluated.

        """
        return self.rank == self.dimension


@dataclass(frozen=True)
class RelativeDegree:
    """How many derivatives an output needs until an input appears.

    Args:
        degrees: One number for each output, ``None`` where it is not defined.
        decoupling: The matrix with the factors of the inputs in the derivatives of the
            orders ``degrees``.
        is_defined: Whether all degrees exist and the matrix has full rank.
        internal: Number of coordinates that the outputs do not show.
        exact: Whether all numbers are rational.

    References:
        [EQ-CTRL-LIE-004], [REF-ISIDORI-1995].

    """

    degrees: tuple[int | None, ...]
    decoupling: tuple[tuple[Number, ...], ...]
    is_defined: bool
    internal: int
    exact: bool


@dataclass(frozen=True)
class FeedbackLinearizability:
    """Whether coordinates and a feedback exist that make the whole system linear.

    Args:
        holds: Whether the conditions hold near the point.
        ranks: Ranks of the spaces ``G_0, G_1, ...``.
        reason: The condition that fails, or an empty text.
        order: Order of the power series with which the conditions were compared.
        exact: Whether all numbers are rational. A failure is then proved.

    References:
        [EQ-CTRL-LIE-005], [REF-ISIDORI-1995].

    """

    holds: bool
    ranks: tuple[int, ...]
    reason: str
    order: int
    exact: bool


@_equation("EQ-CTRL-LIE-001")
@_source("REF-SUSSMANN-JURDJEVIC-1972", where=None, relation="background")
@_source("REF-HERMANN-KRENER-1977", where=None, relation="background")
def accessibility(
    system: ControlAffineSystem, point: Sequence[Number], *, depth: int = 5
) -> Accessibility:
    """Return the directions that brackets of the fields give at a point.

    If the rank is the dimension, the states that can be reached from the point fill an
    open set. If all fields are inputs without drift, they are then a neighbourhood of
    the point.

    Args:
        system: The system.
        point: The state. Rational numbers give exact ranks.
        depth: Largest number of fields in a bracket.

    References:
        [EQ-CTRL-LIE-001], [REF-SUSSMANN-JURDJEVIC-1972], [REF-HERMANN-KRENER-1977].

    """
    if depth < 1:
        raise ValueError("depth must be positive")
    fields = _Fields(system, point, depth)
    whole, strong = _Span(fields.exact), _Span(fields.exact)
    growth, names, directions = [], [], []
    for length in range(1, depth + 1):
        for word in _words(fields.letters, length):
            value = fields.at_point(_bracketing(word))
            if whole.add(value):
                names.append(fields.name(_bracketing(word)))
                directions.append(value)
            if any(word):
                strong.add(value)
        growth.append(whole.rank)
        if strong.rank == system.dimension:
            break
    return Accessibility(
        system.dimension,
        whole.rank,
        strong.rank,
        tuple(growth),
        tuple(names),
        tuple(directions),
        whole.annihilated(system.dimension),
        len(growth),
        fields.exact,
    )


@_equation("EQ-CTRL-LIE-002")
@_source("REF-SUSSMANN-1987", where=None, relation="background")
@_source("REF-SUSSMANN-1983", where=None, relation="background")
def small_time_controllability(
    system: ControlAffineSystem, point: Sequence[Number], *, depth: int = 5
) -> LocalControllability:
    """Decide whether all states near an equilibrium can be reached in any short time.

    Brackets with an odd number of drifts and an even number of each input push the
    state in one direction for every input. The sufficient condition says that each of
    them, after an average over all exchanges of the inputs, is a combination of
    brackets of a smaller weight. The weight of the drift is tried with
    ``1, 1/2, 1/3, 1/4``.

    Args:
        system: The system.
        point: An equilibrium of the drift.
        depth: Largest number of fields in a bracket.

    Raises:
        ValueError: If the drift is not zero at the point.

    References:
        [EQ-CTRL-LIE-002], [REF-SUSSMANN-1987], [REF-SUSSMANN-1983].

    """
    fields = _Fields(system, point, depth)
    n = system.dimension
    if system.drift is None:
        found = accessibility(system, point, depth=depth)
        full = found.is_accessible
        return LocalControllability(
            "controllable" if full else "undecided",
            "without drift the brackets span all directions"
            if full
            else f"brackets of {depth} fields span {found.rank} of {n} directions",
            Fraction(1) if full else None,
            (),
            found.exact,
        )
    if any(abs(v) > (0 if fields.exact else 1e-12) for v in fields.at_point(0)):
        raise ValueError("the drift must be zero at the point")
    linear = _Span(fields.exact)
    for k in range(len(system.inputs)):
        for steps in range(n):
            linear.add(fields.linear_motion(k + 1, steps))
    if linear.rank == n:
        return LocalControllability(
            "controllable",
            "the linear part of the system is controllable",
            Fraction(0),
            (),
            fields.exact,
        )
    words = [w for k in range(1, depth + 1) for w in _words(fields.letters, k)]
    values = {w: fields.at_point(_bracketing(w)) for w in words}
    whole = _Span(fields.exact)
    for w in words:
        whole.add(values[w])
    open_brackets: tuple[str, ...] = ()
    for denominator in range(1, 5):
        theta = Fraction(1, denominator)
        left = _unbalanced(fields, words, values, theta, depth)
        if left is None:
            continue
        if not left:
            return LocalControllability(
                "controllable",
                "every bracket that pushes in one direction is balanced by a lighter "
                "one",
                theta,
                (),
                fields.exact,
            )
        open_brackets = open_brackets or left
    if len(system.inputs) == 1 and depth >= 3:
        push = fields.at_point((1, (1, 0)))
        if not linear.contains(push):
            return LocalControllability(
                "not controllable",
                "the bracket [g, [g, f]] pushes in a direction that no linear motion "
                "has",
                None,
                (fields.name((1, (1, 0))),),
                fields.exact,
            )
    if whole.rank < n:
        reason = f"brackets of {depth} fields span {whole.rank} of {n} directions"
    else:
        reason = "some brackets push in one direction and are not balanced"
    return LocalControllability("undecided", reason, None, open_brackets, fields.exact)


@_equation("EQ-CTRL-LIE-003")
@_source("REF-HERMANN-KRENER-1977", where=None, relation="background")
def observability(
    system: ControlAffineSystem, point: Sequence[Number], *, depth: int | None = None
) -> Observability:
    """Return the rank of the differentials of the outputs and their derivatives.

    Args:
        system: The system with its outputs.
        point: The state.
        depth: Largest number of derivatives; the dimension minus one by default.

    Raises:
        ValueError: If the system has no outputs.

    References:
        [EQ-CTRL-LIE-003], [REF-HERMANN-KRENER-1977].

    """
    if system.outputs is None:
        raise ValueError("the system has no outputs")
    deepest = system.dimension - 1 if depth is None else depth
    if deepest < 0:
        raise ValueError("depth must not be negative")
    fields = _Fields(system, point, deepest + 2, outputs=True)
    span = _Span(fields.exact)
    level = [(f"h{j + 1}", h) for j, h in enumerate(fields.outputs)]
    names = []
    used = 0
    for step in range(deepest + 1):
        used = step
        for name, function in level:
            if span.add(fields.differential(function)):
                names.append(name)
        if span.rank == system.dimension or step == deepest:
            break
        level = [
            (f"L_{fields.letter_name(k)} {name}", fields.derivative(k, function))
            for name, function in level
            for k in fields.letters
        ]
    return Observability(
        system.dimension,
        span.rank,
        tuple(names),
        span.annihilated(system.dimension),
        used,
        fields.exact,
    )


@_equation("EQ-CTRL-LIE-004")
@_source("REF-ISIDORI-1995", where=None, relation="background")
def relative_degree(
    system: ControlAffineSystem, point: Sequence[Number]
) -> RelativeDegree:
    """Return the number of derivatives after which an input appears in each output.

    Args:
        system: The system with its outputs.
        point: The state.

    Raises:
        ValueError: If the system has no outputs or no inputs.

    References:
        [EQ-CTRL-LIE-004], [REF-ISIDORI-1995].

    """
    if system.outputs is None or not system.inputs:
        raise ValueError("inputs and outputs are needed")
    n = system.dimension
    fields = _Fields(system, point, n + 2, outputs=True)
    degrees: list[int | None] = []
    rows = []
    for h in fields.outputs:
        function, degree, row = h, None, (0,) * len(system.inputs)
        for r in range(1, n + 1):
            factors = [
                fields.derivative(k + 1, function) for k in range(len(system.inputs))
            ]
            values = tuple(fields.constant(v) for v in factors)
            if any(not fields.is_zero(v) for v in values):
                degree, row = r, values
                break
            # The factor is zero here but not near here: the degree is not defined.
            if any(fields.has_terms(v, n + 1 - r) for v in factors):
                break
            if system.drift is None:
                break
            function = fields.derivative(0, function)
        degrees.append(degree)
        rows.append(row)
    span = _Span(fields.exact)
    defined = all(d is not None for d in degrees)
    if defined:
        for row in rows:
            defined = span.add(tuple(row)) and defined
    total = sum(d for d in degrees if d is not None)
    return RelativeDegree(
        tuple(degrees),
        tuple(tuple(row) for row in rows),
        defined,
        n - total if defined else n,
        fields.exact,
    )


@_equation("EQ-CTRL-LIE-005")
@_source("REF-ISIDORI-1995", where=None, relation="background")
def feedback_linearizability(
    system: ControlAffineSystem, point: Sequence[Number], *, order: int = 4
) -> FeedbackLinearizability:
    """Decide whether a feedback and new coordinates make the system linear.

    With ``G_i`` the span of ``ad_f^k g_j`` for ``k <= i``, the conditions are: constant
    ranks, ``G_(n-1)`` of rank ``n``, and brackets of fields of ``G_i`` in ``G_i`` for
    ``i <= n - 2``. Identities between fields are compared up to a finite order of their
    power series.

    Args:
        system: The system.
        point: The state.
        order: Order of the comparison.

    References:
        [EQ-CTRL-LIE-005], [REF-ISIDORI-1995].

    """
    if system.drift is None or not system.inputs:
        raise ValueError("a drift and at least one input are needed")
    if order < 0:
        raise ValueError("order must not be negative")
    n = system.dimension
    fields = _Fields(system, point, n + 1 + order)
    level = [fields.field(k + 1) for k in range(len(system.inputs))]
    basis: list[Field] = []
    span = _Span(fields.exact)
    ranks = []
    reason = ""
    for i in range(n):
        for field in level:
            if span.add(fields.values(field)):
                basis.append(field)
        ranks.append(span.rank)
        valid = n + order - 1 - i
        for field in level:
            if not fields.inside(field, basis, min(order, valid)):
                reason = f"the rank of G_{i} is not constant near the point"
        if i <= n - 2 and not reason:
            for a in range(len(basis)):
                for b in range(a):
                    bracket = fields.bracket(basis[a], basis[b])
                    if not fields.inside(bracket, basis, min(order, valid - 1)):
                        reason = f"brackets of G_{i} leave G_{i}"
        if reason:
            break
        level = [fields.bracket(fields.field(0), g) for g in level]
    if not reason and span.rank < n:
        reason = f"the brackets of the drift with the inputs span {span.rank} of {n}"
    return FeedbackLinearizability(
        not reason, tuple(ranks), reason, order, fields.exact
    )


class LinearizingFeedback:
    """The feedback that turns the outputs into chains of integrators.

    With the relative degrees ``r_j`` the new inputs ``v_j`` are the derivatives of the
    orders ``r_j`` of the outputs: ``u = A(x)^(-1) (v - b(x))``.

    Args:
        system: The system with as many inputs as outputs.
        point: A state at which the relative degree is defined.

    Raises:
        ValueError: If the relative degree is not defined there.

    References:
        [EQ-CTRL-LIE-004], [REF-ISIDORI-1995].

    """

    @_equation("EQ-CTRL-LIE-004")
    def __init__(self, system: ControlAffineSystem, point: Sequence[Number]) -> None:
        """Find the relative degrees.

        References:
            [EQ-CTRL-LIE-004]. No other equation is evaluated.

        """
        found = relative_degree(system, point)
        if not found.is_defined or len(found.degrees) != len(system.inputs):
            raise ValueError(
                "the relative degree is not defined at this point for as many outputs "
                "as inputs"
            )
        self.system = system
        self.degrees = tuple(int(d) for d in found.degrees if d is not None)
        self.internal = found.internal

    @_equation("EQ-CTRL-LIE-004")
    def _parts(
        self, state: Sequence[float]
    ) -> tuple[list[list[float]], list[list[float]], list[float]]:
        """Return the derivatives of the outputs, the matrix ``A`` and the vector ``b``.

        References:
            [EQ-CTRL-LIE-004]. No other equation is evaluated.

        """
        fields = _Fields(
            self.system,
            [float(v) for v in state],
            max(self.degrees) + 1,
            outputs=True,
        )
        chains, matrix, rest = [], [], []
        for h, degree in zip(fields.outputs, self.degrees, strict=True):
            function = h
            chain = [float(fields.constant(function))]
            for _ in range(degree - 1):
                function = fields.derivative(0, function)
                chain.append(float(fields.constant(function)))
            chains.append(chain)
            matrix.append(
                [
                    float(fields.constant(fields.derivative(k + 1, function)))
                    for k in range(len(self.system.inputs))
                ]
            )
            rest.append(float(fields.constant(fields.derivative(0, function))))
        return chains, matrix, rest

    @_equation("EQ-CTRL-LIE-004")
    def coordinates(self, state: Sequence[float]) -> tuple[tuple[float, ...], ...]:
        """Return each output with its derivatives below the relative degree.

        References:
            [EQ-CTRL-LIE-004]. No other equation is evaluated.

        """
        return tuple(tuple(chain) for chain in self._parts(state)[0])

    @_equation("EQ-CTRL-LIE-004")
    def control(
        self, state: Sequence[float], wanted: Sequence[float]
    ) -> tuple[float, ...]:
        """Return the inputs that give the outputs the wanted highest derivatives.

        Args:
            state: The present state.
            wanted: The derivatives of the orders ``degrees``.

        Raises:
            ZeroDivisionError: If the matrix of the inputs is singular at this state.

        References:
            [EQ-CTRL-LIE-004]. No other equation is evaluated.

        """
        if len(wanted) != len(self.degrees):
            raise ValueError("one number is needed for each output")
        _, matrix, rest = self._parts(state)
        rows = [[*row, v - b] for row, v, b in zip(matrix, wanted, rest, strict=True)]
        return tuple(_solved(rows))


# --------------------------------------------------------------------------
# Fields as power series.


class _Fields:
    """The fields of a system as power series around a point.

    Letter ``0`` is the drift, letters ``1, 2, ...`` are the inputs.

    References:
        [EQ-CTRL-LIE-001]. No other equation is evaluated.

    """

    @_equation("EQ-CTRL-LIE-001")
    def __init__(
        self,
        system: ControlAffineSystem,
        point: Sequence[Number],
        depth: int,
        *,
        outputs: bool = False,
    ) -> None:
        """Expand all fields up to the order that brackets of this depth need.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if len(point) != system.dimension:
            raise ValueError("the point has another number of coordinates")
        self.system = system
        self.order = max(depth - 1, 1)
        rational = all(isinstance(v, int | Fraction) for v in point)
        self.exact = rational
        functions = [system.drift, *system.inputs]
        if outputs:
            functions.append(system.outputs)
        try:
            found = [self._expanded(f, point) for f in functions]
        except TypeError:
            if not rational:
                raise
            # A function without rational coefficients at this point.
            self.exact = False
            found = [self._expanded(f, point) for f in functions]
        self.outputs = found.pop() if outputs else ()
        self._fields = found
        n = system.dimension
        if any(f and len(f) != n for f in found):
            raise ValueError("a field has another number of components")
        self.letters = tuple(k for k, f in enumerate(found) if f)
        self._known: dict[Tree, Field] = {k: f for k, f in enumerate(found) if f}

    @_equation("EQ-CTRL-LIE-001")
    def _expanded(self, function: Any, point: Sequence[Number]) -> Field:
        """Return the power series of a function, or nothing without a function.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if function is None:
            return ()
        center = [Fraction(v) if self.exact else float(v) for v in point]
        return tuple(
            taylor_expand(
                lambda x: tuple(function(x)), center, self.order, exact=self.exact
            ).components
        )

    @_equation("EQ-CTRL-LIE-001")
    def field(self, tree: Tree) -> Field:
        """Return the field of a bracket, computed once.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if tree not in self._known:
            assert isinstance(tree, tuple)
            self._known[tree] = self.bracket(self.field(tree[0]), self.field(tree[1]))
        return self._known[tree]

    @_equation("EQ-CTRL-LIE-001")
    def bracket(self, a: Field, b: Field) -> Field:
        """Return ``[a, b] = (Db) a - (Da) b``.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return tuple(
            self._along(a, q) - self._along(b, p) for p, q in zip(a, b, strict=True)
        )

    @_equation("EQ-CTRL-LIE-001")
    def _along(self, field: Field, function: TruncatedSeries) -> TruncatedSeries:
        """Return the derivative of a function along a field.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        total: TruncatedSeries = function * 0
        for i, v in enumerate(field):
            if v.stored_terms:
                slope = function.differentiate(i)
                if slope.stored_terms:
                    total = total + slope * v
        return total

    @_equation("EQ-CTRL-LIE-003")
    def derivative(self, letter: int, function: TruncatedSeries) -> TruncatedSeries:
        """Return the derivative of a function along the field of a letter.

        References:
            [EQ-CTRL-LIE-003]. No other equation is evaluated.

        """
        if letter not in self._known:
            return function * 0
        return self._along(self._known[letter], function)

    @_equation("EQ-CTRL-LIE-001")
    def constant(self, function: TruncatedSeries) -> Number:
        """Return the value at the point.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        zero = (0,) * self.system.dimension
        value = function.coefficients().get(zero, 0)
        return Fraction(value) if self.exact else float(value)

    @_equation("EQ-CTRL-LIE-001")
    def values(self, field: Field) -> tuple[Number, ...]:
        """Return the values of a field at the point.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return tuple(self.constant(v) for v in field)

    @_equation("EQ-CTRL-LIE-001")
    def at_point(self, tree: Tree) -> tuple[Number, ...]:
        """Return the value of a bracket at the point.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return self.values(self.field(tree))

    @_equation("EQ-CTRL-LIE-002")
    def linear_motion(self, letter: int, steps: int) -> tuple[Number, ...]:
        """Return ``A^k b`` for an input at an equilibrium.

        ``A`` is the matrix of the linear part of the drift. Up to the sign this is the
        bracket ``ad_f^k g`` at the point, for every ``k``.

        References:
            [EQ-CTRL-LIE-002]. No other equation is evaluated.

        """
        value = list(self.at_point(letter))
        n = self.system.dimension
        rows = [self.differential(v) for v in self.field(0)]
        for _ in range(steps):
            value = [sum(rows[i][j] * value[j] for j in range(n)) for i in range(n)]
        return tuple(value)

    @_equation("EQ-CTRL-LIE-003")
    def differential(self, function: TruncatedSeries) -> tuple[Number, ...]:
        """Return the first derivatives at the point.

        References:
            [EQ-CTRL-LIE-003]. No other equation is evaluated.

        """
        n = self.system.dimension
        terms = function.coefficients()
        return tuple(
            Fraction(v) if self.exact else float(v)
            for v in (
                terms.get(tuple(1 if i == j else 0 for j in range(n)), 0)
                for i in range(n)
            )
        )

    @_equation("EQ-CTRL-LIE-001")
    def is_zero(self, value: Number) -> bool:
        """Return whether a number counts as zero.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return bool(value == 0) if self.exact else abs(value) <= _TOLERANCE

    @_equation("EQ-CTRL-LIE-001")
    def has_terms(self, function: TruncatedSeries, order: int) -> bool:
        """Return whether a series has terms up to an order.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return any(
            not self.is_zero(v)
            for k, v in function.coefficients().items()
            if sum(k) <= order
        )

    @_equation("EQ-CTRL-LIE-005")
    def inside(self, field: Field, basis: Sequence[Field], order: int) -> bool:
        """Return whether a field is a combination of others with functions as factors.

        The others are independent at the point. Rows in which they are independent give
        the factors as power series, and the remaining rows have to agree.

        References:
            [EQ-CTRL-LIE-005]. No other equation is evaluated.

        """
        rows = self._rows(basis)
        factors = self._factors(field, basis, rows)
        for i, v in enumerate(field):
            if i in rows:
                continue
            rest = v
            for c, b in zip(factors, basis, strict=True):
                rest = rest - c * b[i]
            if self.has_terms(rest, order):
                return False
        return True

    @_equation("EQ-CTRL-LIE-005")
    def _rows(self, basis: Sequence[Field]) -> list[int]:
        """Return rows in which fields are independent at the point.

        References:
            [EQ-CTRL-LIE-005]. No other equation is evaluated.

        """
        span = _Span(self.exact)
        found = []
        for i in range(self.system.dimension):
            if span.add(tuple(self.constant(b[i]) for b in basis)):
                found.append(i)
        return found

    @_equation("EQ-CTRL-LIE-005")
    def _factors(
        self, field: Field, basis: Sequence[Field], rows: Sequence[int]
    ) -> list[TruncatedSeries]:
        """Return the factors that reproduce a field in some rows.

        References:
            [EQ-CTRL-LIE-005]. No other equation is evaluated.

        """
        table = [[*(b[i] for b in basis), field[i]] for i in rows]
        size = len(rows)
        for k in range(size):
            pivot = max(
                range(k, size), key=lambda r: abs(float(self.constant(table[r][k])))
            )
            table[k], table[pivot] = table[pivot], table[k]
            head = table[k]
            for r in range(size):
                if r != k and table[r][k].stored_terms:
                    share = table[r][k] / head[k]
                    table[r] = [
                        a - share * b for a, b in zip(table[r], head, strict=True)
                    ]
        return [row[size] / row[k] for k, row in enumerate(table)]

    @_equation("EQ-CTRL-LIE-001")
    def letter_name(self, letter: int) -> str:
        """Return the name of a field.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return "f" if letter == 0 else self.system.input_names[letter - 1]

    @_equation("EQ-CTRL-LIE-001")
    def name(self, tree: Tree) -> str:
        """Return a bracket as text.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if isinstance(tree, tuple):
            return f"[{self.name(tree[0])}, {self.name(tree[1])}]"
        return self.letter_name(tree)


class _Span:
    """The space of some vectors, exact or with a tolerance.

    References:
        [EQ-CTRL-LIE-001]. No other equation is evaluated.

    """

    @_equation("EQ-CTRL-LIE-001")
    def __init__(self, exact: bool) -> None:
        """Start with no vectors.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        self.exact = exact
        self.rows: list[tuple[int, list[Number]]] = []

    @property
    @_equation("EQ-CTRL-LIE-001")
    def rank(self) -> int:
        """Return the dimension of the space.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        return len(self.rows)

    @_equation("EQ-CTRL-LIE-001")
    def _rest(self, vector: Sequence[Number]) -> list[Number]:
        """Return a vector without its part in the space.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        rest = list(vector)
        if self.exact:
            for pivot, row in self.rows:
                share = rest[pivot]
                if share:
                    rest = [a - share * b for a, b in zip(rest, row, strict=True)]
            return rest
        for _ in range(2):
            for _, row in self.rows:
                share = math.fsum(a * b for a, b in zip(rest, row, strict=True))
                rest = [a - share * b for a, b in zip(rest, row, strict=True)]
        return rest

    @_equation("EQ-CTRL-LIE-001")
    def add(self, vector: Sequence[Number]) -> bool:
        """Add a vector; return whether the space became larger.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        rest = self._rest(vector)
        if self.exact:
            pivot = next((i for i, v in enumerate(rest) if v), None)
            if pivot is None:
                return False
            head = rest[pivot]
            row = [v / head for v in rest]
            self.rows = [
                (p, [a - r[pivot] * b for a, b in zip(r, row, strict=True)])
                for p, r in self.rows
            ]
            self.rows.append((pivot, row))
            return True
        size = math.hypot(*rest)
        if size <= _TOLERANCE * max(1.0, math.hypot(*vector)):
            return False
        self.rows.append((0, [v / size for v in rest]))
        return True

    @_equation("EQ-CTRL-LIE-001")
    def contains(self, vector: Sequence[Number]) -> bool:
        """Return whether a vector is in the space.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        rest = self._rest(vector)
        if self.exact:
            return not any(rest)
        return math.hypot(*rest) <= _TOLERANCE * max(1.0, math.hypot(*vector))

    @_equation("EQ-CTRL-LIE-001")
    def annihilated(self, dimension: int) -> tuple[tuple[Number, ...], ...]:
        """Return independent vectors on which all vectors of the space vanish.

        References:
            [EQ-CTRL-LIE-001]. No other equation is evaluated.

        """
        if self.exact:
            pivots = {p: row for p, row in self.rows}
            found = []
            for free in range(dimension):
                if free not in pivots:
                    found.append(
                        tuple(
                            Fraction(1)
                            if i == free
                            else -pivots[i][free]
                            if i in pivots
                            else Fraction(0)
                            for i in range(dimension)
                        )
                    )
            return tuple(found)
        other = _Span(False)
        other.rows = list(self.rows)
        result = []
        for i in range(dimension):
            unit = [1.0 if i == j else 0.0 for j in range(dimension)]
            if other.add(unit):
                result.append(tuple(other.rows[-1][1]))
        return tuple(result)


@_equation("EQ-CTRL-LIE-001")
def _words(letters: Sequence[int], length: int) -> Iterator[tuple[int, ...]]:
    """Return the words of Lyndon with a given length, which number a basis.

    A word is one of them if it is smaller than all its proper ends.

    References:
        [EQ-CTRL-LIE-001]. No other equation is evaluated.

    """
    if not letters:
        return
    word = [-1]
    last = len(letters) - 1
    while word:
        word[-1] += 1
        size = len(word)
        if size == length:
            yield tuple(letters[k] for k in word)
        while len(word) < length:
            word.append(word[len(word) - size])
        while word and word[-1] == last:
            word.pop()


@_equation("EQ-CTRL-LIE-001")
def _bracketing(word: tuple[int, ...]) -> Tree:
    """Return the bracket of a word: cut before its longest end that is one as well.

    References:
        [EQ-CTRL-LIE-001]. No other equation is evaluated.

    """
    if len(word) == 1:
        return word[0]
    for cut in range(1, len(word)):
        end = word[cut:]
        if all(end < end[k:] for k in range(1, len(end))):
            return (_bracketing(word[:cut]), _bracketing(end))
    raise AssertionError("not a word of Lyndon")


@_equation("EQ-CTRL-LIE-002")
def _exchanged(tree: Tree, change: Sequence[int]) -> Tree:
    """Return a bracket after an exchange of its letters.

    References:
        [EQ-CTRL-LIE-002]. No other equation is evaluated.

    """
    if isinstance(tree, tuple):
        return (_exchanged(tree[0], change), _exchanged(tree[1], change))
    return change[tree]


@_equation("EQ-CTRL-LIE-002")
def _unbalanced(
    fields: _Fields,
    words: Sequence[tuple[int, ...]],
    values: dict[tuple[int, ...], tuple[Number, ...]],
    theta: Fraction,
    depth: int,
) -> tuple[str, ...] | None:
    """Return the brackets that violate the condition of Sussmann for a weight.

    ``None`` means that the brackets known so far cannot decide: those with a weight of
    at most ``theta depth`` are complete, and they do not span all directions.

    References:
        [EQ-CTRL-LIE-002]. No other equation is evaluated.

    """
    n = fields.system.dimension
    inputs = len(fields.system.inputs)

    @_equation("EQ-CTRL-LIE-002")
    def weight(word: tuple[int, ...]) -> Fraction:
        """Return the number of inputs plus the weighted number of drifts.

        References:
            [EQ-CTRL-LIE-002]. No other equation is evaluated.

        """
        drifts = word.count(0)
        return theta * drifts + (len(word) - drifts)

    ordered = sorted(words, key=weight)
    lighter = _Span(fields.exact)
    left = []
    start = 0
    while start < len(ordered):
        here = weight(ordered[start])
        if here > theta * depth:
            return None
        stop = start
        while stop < len(ordered) and weight(ordered[stop]) == here:
            stop += 1
        group = ordered[start:stop]
        for word in group:
            counts = [word.count(k) for k in range(inputs + 1)]
            if counts[0] % 2 == 0 or any(c % 2 for c in counts[1:]):
                continue
            tree = _bracketing(word)
            total: list[Number] = [0] * n
            for order in permutations(range(1, inputs + 1)):
                value = fields.at_point(_exchanged(tree, (0, *order)))
                total = [a + b for a, b in zip(total, value, strict=True)]
            if not lighter.contains(total):
                left.append(fields.name(tree))
        for word in group:
            lighter.add(values[word])
        if lighter.rank == n:
            return tuple(left)
        start = stop
    return None


@_equation("EQ-CTRL-LIE-004")
def _solved(rows: list[list[float]]) -> list[float]:
    """Return the solution of a small system by elimination with pivots.

    References:
        [EQ-CTRL-LIE-004]. No other equation is evaluated.

    """
    n = len(rows)
    for k in range(n):
        pivot = max(range(k, n), key=lambda r: abs(rows[r][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        if abs(rows[k][k]) <= 1e-14 * max(1.0, *(abs(v) for v in rows[k][:n])):
            raise ZeroDivisionError("the inputs do not act on all outputs here")
        for r in range(k + 1, n):
            share = rows[r][k] / rows[k][k]
            rows[r] = [a - share * b for a, b in zip(rows[r], rows[k], strict=True)]
    found = [0.0] * n
    for k in reversed(range(n)):
        rest = rows[k][n] - math.fsum(rows[k][j] * found[j] for j in range(k + 1, n))
        found[k] = rest / rows[k][k]
    return found
