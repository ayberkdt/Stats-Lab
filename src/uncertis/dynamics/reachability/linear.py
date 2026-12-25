"""Linear systems in discrete time: what can be reached, and from where a target can.

References:
    [REF-SCOTT-ETAL-2016], [REF-GIRARD-2005].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.sets import ConstrainedZonotope

Matrix = Sequence[Sequence[float]]


@_equation("EQ-REACH-LIN-001")
def forward_sets(
    matrix: Matrix,
    initial: ConstrainedZonotope,
    steps: int,
    *,
    disturbance: ConstrainedZonotope | None = None,
    limits: ConstrainedZonotope | None = None,
    generators: int | None = None,
    conditions: int | None = None,
) -> tuple[ConstrainedZonotope, ...]:
    """Return the sets of states of ``x+ = A x + w`` after each step.

    Args:
        matrix: The matrix ``A``.
        initial: The set of initial states.
        steps: Number of steps.
        disturbance: The set of all ``w``, which may change in every step.
        limits: States outside of this set are discarded in every step, for example
            because a measurement excludes them.
        generators: If a set has more generators than this number, it is replaced by a
            simpler one around it. Its relation is then ``OUTER``.
        conditions: The same for the number of conditions.

    Returns:
        One set per step, the initial one first.

    Raises:
        TypeError: If an integer is expected and something else is given.

    References:
        [EQ-REACH-LIN-001]. No other equation is evaluated.

    """
    for limit in (generators, conditions):
        if limit is not None:
            integer_at_least(limit, "generators and conditions", 0)
    found = [initial]
    for _ in range(integer_at_least(steps, "steps")):
        fresh = found[-1].linear_map(matrix)
        if disturbance is not None:
            fresh = fresh.plus(disturbance)
        if limits is not None:
            fresh = fresh.meet(limits)
        many = generators is not None and len(fresh.generators) > generators
        if many or (conditions is not None and len(fresh.levels) > conditions):
            fresh = fresh.reduced(
                len(fresh.generators) if generators is None else generators, conditions
            )
        found.append(fresh)
    return tuple(found)


@dataclass(frozen=True)
class ControllableSets:
    """From where a target can be reached in a number of steps.

    Args:
        sets: ``sets[k]`` holds the states from which ``k`` steps lead into the target.
            The first one is the target.

    References:
        [EQ-REACH-LIN-002]. No other equation is evaluated.

    """

    sets: tuple[ConstrainedZonotope, ...]
    _matrix: tuple[tuple[float, ...], ...] = field(repr=False)
    _effect: tuple[tuple[float, ...], ...] = field(repr=False)
    _controls: ConstrainedZonotope = field(repr=False)

    @_equation("EQ-REACH-LIN-002")
    def control(self, state: Sequence[float], steps: int) -> tuple[float, ...]:
        """Return an input that leads into the set for one step less.

        Raises:
            ValueError: If the target cannot be reached from the state in this number of
                steps, or this cannot be decided.

        References:
            [EQ-REACH-LIN-002]. No other equation is evaluated.

        """
        if not 1 <= steps < len(self.sets):
            raise ValueError(
                "steps must be positive and at most the number of the sets"
            )
        here = tuple(float(v) for v in state)
        # All inputs ``u`` with ``A x + B u`` in the next set.
        start = [
            sum(a * v for a, v in zip(row, here, strict=True)) for row in self._matrix
        ]
        n, nearer = len(start), self.sets[steps - 1]
        unit = [[float(i == j) for j in range(n)] for i in range(n)]
        moved = nearer.linear_map(unit, [-v for v in start])
        found = self._controls.meet(moved, self._effect).some_point()
        if found is not None:
            after = [
                v + sum(b * u for b, u in zip(row, found, strict=True))
                for v, row in zip(start, self._effect, strict=True)
            ]
            if nearer.contains(after):
                return found
        raise ValueError("no input was found that leads from this state to the target")


@_equation("EQ-REACH-LIN-002")
@_source("REF-SCOTT-ETAL-2016", where=None, relation="background")
def controllable_sets(
    matrix: Matrix,
    effect: Matrix,
    controls: ConstrainedZonotope,
    target: ConstrainedZonotope,
    steps: int,
    limits: ConstrainedZonotope,
) -> ControllableSets:
    """Return the states of ``x+ = A x + B u`` from which a target can be reached.

    Args:
        matrix: The matrix ``A``.
        effect: The matrix ``B``.
        controls: The set of all inputs.
        target: The set of states to reach.
        steps: Number of steps.
        limits: The set in which the states have to stay before the target is reached.

    Returns:
        The sets for zero to ``steps`` steps, each exact. The number of generators grows
        with every step.

    References:
        [EQ-REACH-LIN-002], [REF-SCOTT-ETAL-2016]. No other equation is evaluated.

    """
    rows = tuple(tuple(map(float, row)) for row in matrix)
    columns = tuple(tuple(map(float, row)) for row in effect)
    if len(rows) != len(columns):
        raise ValueError("both matrices need one row per state")
    n, m = len(rows), controls.dimension
    joined = [[*a, *b] for a, b in zip(rows, columns, strict=True)]
    states = [[float(i == j) for j in range(n + m)] for i in range(n)]
    pairs = limits.times(controls)
    found = [target]
    for _ in range(integer_at_least(steps, "steps")):
        found.append(pairs.meet(found[-1], joined).linear_map(states))
    return ControllableSets(tuple(found), rows, columns, controls)
