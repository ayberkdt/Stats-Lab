"""Hamiltonian systems and integrators that keep their structure.

The exact flow of a Hamiltonian system preserves the symplectic form. An
integrator with the same property follows, up to a very small error, the exact
solution of a *nearby* Hamiltonian system. Its energy error therefore stays
bounded over very long times, where that of a general method grows steadily
([EQ-GEO-SYM-001]).

For ``H(q, p) = T(p) + V(q)`` explicit compositions of kicks and drifts are used,
of orders 2 to 8. For any other Hamiltonian the implicit Gauss methods of orders
2, 4 and 6 are symplectic too and keep every quadratic invariant
([EQ-GEO-SYM-002]). Whether a Hamiltonian separates is read from its recorded
program.

Main entry points:
    ``HamiltonianSystem``: energy, gradients, separability.
    ``integrate_symplectic``: trajectory with a constant step.
    ``integrate_gauss``: Gauss methods for any differential equation.

Assumptions:
    A constant step. Changing it from step to step destroys the bounded energy
    error.

Common pitfalls:
    - A bounded energy error does not mean an accurate position. The phase error
      grows linearly in time.
    - Explicit symplectic methods are unstable for steps above about ``2 / w``
      with the highest frequency ``w``.

References:
    [EQ-GEO-SYM-001], [EQ-GEO-SYM-002], [REF-HAIRER-LUBICH-WANNER-2006],
    [REF-YOSHIDA-1990].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import field as _field
from operator import mul
from typing import Any, Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least, known_number
from uncertis.numerics.autodiff.graph import Program, trace_program

__all__ = [
    "SYMPLECTIC_METHODS",
    "HamiltonianSystem",
    "PhaseTrajectory",
    "integrate_gauss",
    "integrate_symplectic",
]

Vector = tuple[float, ...]


class HamiltonianSystem:
    """A Hamiltonian ``H(q, p)`` with its exact gradient.

    Args:
        hamiltonian: Function of the coordinates and the momenta, written with
            operators and :class:`~uncertis.numerics.admath`.
        degrees: Number of coordinates.

    References:
        [EQ-GEO-SYM-001], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    __slots__ = ("degrees", "gradient", "program", "separable")

    @_equation("EQ-GEO-SYM-001")
    def __init__(
        self,
        hamiltonian: Callable[[Sequence[Any], Sequence[Any]], Any],
        degrees: int,
    ) -> None:
        """Record the Hamiltonian and its gradient.

        References:
            [EQ-GEO-SYM-001]. The gradient is formed by the chain rule.

        """
        d = self.degrees = integer_at_least(degrees, "degrees")
        self.program: Program = trace_program(
            lambda z: hamiltonian(z[:d], z[d:]), 2 * d
        )
        self.gradient: Program = self.program.gradient()
        self.separable: bool = all(
            position < d
            for node in self.gradient.outputs[:d]
            for position in _inputs(self.gradient, node)
        ) and all(
            position >= d
            for node in self.gradient.outputs[d:]
            for position in _inputs(self.gradient, node)
        )

    @_equation("EQ-GEO-SYM-001")
    def energy(self, q: Sequence[float], p: Sequence[float]) -> float:
        """Return ``H(q, p)``.

        References:
            [EQ-GEO-SYM-001]. The recorded program is evaluated.

        """
        return float(self.program.evaluate([*q, *p])[0])

    @_equation("EQ-GEO-SYM-001")
    def field(self, state: Sequence[Any]) -> list[Any]:
        """Return ``(dH/dp, -dH/dq)`` for the state ``(q, p)``.

        The components may be of any arithmetic, so that ``lambda t, z:
        system.field(z)`` serves :class:`~uncertis.numerics.TaylorFlow` as well.

        References:
            [EQ-GEO-SYM-001]. The canonical equations are evaluated.

        """
        d = self.degrees
        slopes = self.gradient.evaluate(state)
        return [*slopes[d:], *(-v for v in slopes[:d])]

    @_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
    def part(self, momenta: bool) -> Program:
        """Return the program of the velocities or of the forces' negatives.

        References:
            [REF-HAIRER-LUBICH-WANNER-2006]. No equation is evaluated.

        """
        d = self.degrees
        chosen = self.gradient.outputs[d:] if momenta else self.gradient.outputs[:d]
        return Program(self.gradient.graph, 2 * d, chosen, False)


@_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
def _inputs(program: Program, node: int) -> list[int]:
    """Return the positions of the inputs on which a node depends.

    References:
        [REF-HAIRER-LUBICH-WANNER-2006]. No equation is evaluated.

    """
    graph = program.graph
    return [graph.data[k] for k in graph.live([node]) if graph.names[k] == "input"]


@_equation("EQ-GEO-SYM-001")
@_source("REF-YOSHIDA-1990", where=None, relation="background")
def _triple(weights: Sequence[float], order: int) -> tuple[float, ...]:
    """Return a method of order ``order + 2`` from one of even order.

    Equation:
        [EQ-GEO-SYM-001].

    References:
        [EQ-GEO-SYM-001], [REF-YOSHIDA-1990].

    """
    root = 2.0 ** (1.0 / (order + 1))
    outer = 1.0 / (2.0 - root)
    inner = -root * outer
    return (
        *(outer * w for w in weights),
        *(inner * w for w in weights),
        *(outer * w for w in weights),
    )


_SUZUKI: Final = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
_SIX: Final = (
    0.78451361047755726382,
    0.23557321335935813368,
    -1.17767998417887100695,
)
_EIGHT: Final = (
    0.74167036435061295345,
    -0.40910082580003159400,
    0.19075471029623837995,
    -0.57386247111608226666,
    0.29906418130365592384,
    0.33462491824529818378,
    0.31529309239676659663,
)


@_equation("EQ-GEO-SYM-001")
def _symmetric(half: Sequence[float]) -> tuple[float, ...]:
    """Return a symmetric list of weights with the sum one.

    References:
        [EQ-GEO-SYM-001]. The middle weight closes the sum.

    """
    return (*half, 1.0 - 2.0 * math.fsum(half), *reversed(half))


#: Weights of the Verlet steps of each composition, with the order.
SYMPLECTIC_METHODS: Final[dict[str, tuple[int, tuple[float, ...]]]] = {
    "verlet": (2, (1.0,)),
    "yoshida4": (4, _triple((1.0,), 2)),
    "suzuki4": (4, _symmetric((_SUZUKI, _SUZUKI))),
    "yoshida6": (6, _symmetric(_SIX)),
    "yoshida8": (8, _symmetric(_EIGHT)),
}


@dataclass(frozen=True, slots=True)
class PhaseTrajectory:
    """Recorded states of a structure-preserving integration.

    Attributes:
        times: The times of the records.
        coordinates: The coordinates ``q`` at the records.
        momenta: The momenta ``p`` at the records.
        energies: The Hamiltonian at the records.

    References:
        [EQ-GEO-SYM-001], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    times: tuple[float, ...]
    coordinates: tuple[Vector, ...] = _field(repr=False)
    momenta: tuple[Vector, ...] = _field(repr=False)
    energies: tuple[float, ...] = _field(repr=False)

    @property
    @_equation("EQ-GEO-SYM-001")
    def energy_drift(self) -> float:
        """Return the slope of the energy error over time by least squares.

        References:
            [EQ-GEO-SYM-001]. A straight line is fitted to the records.

        """
        n = len(self.times)
        if n < 2:
            return 0.0
        middle = math.fsum(self.times) / n
        mean = math.fsum(self.energies) / n
        above = math.fsum(
            (t - middle) * (e - mean)
            for t, e in zip(self.times, self.energies, strict=True)
        )
        return above / math.fsum((t - middle) ** 2 for t in self.times)

    @property
    @_equation("EQ-GEO-SYM-001")
    def energy_error(self) -> float:
        """Return the largest deviation from the initial energy.

        References:
            [EQ-GEO-SYM-001]. The records are compared with the first one.

        """
        return max(abs(e - self.energies[0]) for e in self.energies)


class _Sum:
    """A vector with compensated additions.

    References:
        [REF-HAIRER-LUBICH-WANNER-2006].

    """

    __slots__ = ("carry", "value")

    @_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
    def __init__(self, value: Sequence[float]) -> None:
        """Start from a value.

        References:
            [REF-HAIRER-LUBICH-WANNER-2006]. No equation is evaluated.

        """
        self.value = [float(v) for v in value]
        self.carry = [0.0] * len(self.value)

    @_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
    def add(self, factor: float, move: Sequence[float]) -> None:
        """Add ``factor * move``.

        References:
            [REF-HAIRER-LUBICH-WANNER-2006]. No equation is evaluated.

        """
        value, carry = self.value, self.carry
        for i, m in enumerate(move):
            gain = factor * m - carry[i]
            total = value[i] + gain
            carry[i] = (total - value[i]) - gain
            value[i] = total


@_equation("EQ-GEO-SYM-001")
def splitting_weights(
    system: HamiltonianSystem,
    coordinates: Sequence[float],
    momenta: Sequence[float],
    step: float,
    method: str,
) -> tuple[float, ...]:
    """Check the problem and return the weights of a composition.

    Raises:
        ValueError: If the Hamiltonian does not separate, or an argument is out of
            range.

    References:
        [EQ-GEO-SYM-001]. The weights are looked up.

    """
    if not system.separable:
        raise ValueError(
            "the Hamiltonian is not of the form T(p) + V(q); use integrate_gauss"
        )
    if method not in SYMPLECTIC_METHODS:
        raise ValueError(f"method must be one of {sorted(SYMPLECTIC_METHODS)}")
    if step == 0.0 or not math.isfinite(step):
        raise ValueError("step must be finite and not zero")
    if len(coordinates) != system.degrees or len(momenta) != system.degrees:
        raise ValueError("coordinates and momenta have the wrong length")
    return SYMPLECTIC_METHODS[method][1]


@_equation("EQ-GEO-SYM-001")
def joined_kicks(weights: Sequence[float]) -> list[float]:
    """Return the weights of the kicks with neighbouring half kicks joined.

    References:
        [EQ-GEO-SYM-001]. Sums of neighbouring weights are formed.

    """
    inner = [0.5 * (a + b) for a, b in zip(weights, weights[1:], strict=False)]
    return [0.5 * weights[0], *inner, 0.5 * weights[-1]]


@_equation("EQ-GEO-SYM-001")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where="Section V.3", relation="background")
@_source("REF-YOSHIDA-1990", where=None, relation="background")
def integrate_symplectic(
    system: HamiltonianSystem,
    coordinates: Sequence[float],
    momenta: Sequence[float],
    *,
    step: float,
    count: int,
    method: str = "suzuki4",
    every: int = 1,
) -> PhaseTrajectory:
    """Integrate a separable Hamiltonian system with explicit steps.

    Args:
        system: A system with ``H = T(p) + V(q)``.
        coordinates: Initial ``q``.
        momenta: Initial ``p``.
        step: The constant step; negative for backward time.
        count: Number of steps.
        method: ``"verlet"``, ``"yoshida4"``, ``"suzuki4"``, ``"yoshida6"`` or
            ``"yoshida8"``.
        every: Record every so many steps.

    Returns:
        The recorded states.

    Raises:
        ValueError: If the Hamiltonian does not separate, or an argument is out
            of range.

    Equation:
        [EQ-GEO-SYM-001].

    References:
        [EQ-GEO-SYM-001], [REF-HAIRER-LUBICH-WANNER-2006, Section V.3],
        [REF-YOSHIDA-1990].

    """
    weights = splitting_weights(system, coordinates, momenta, step, method)
    kicks = joined_kicks(weights)
    velocity, slope = system.part(True), system.part(False)
    q, p = _Sum(coordinates), _Sum(momenta)
    blank = [0.0] * system.degrees
    gap = integer_at_least(every, "every")
    records = [(0.0, tuple(q.value), tuple(p.value))]
    force = [float(v) for v in slope.evaluate([*q.value, *blank])]
    for k in range(1, integer_at_least(count, "count") + 1):
        for kick, drift in zip(kicks, weights, strict=False):
            p.add(-step * kick, force)
            speed = [float(v) for v in velocity.evaluate([*blank, *p.value])]
            q.add(step * drift, speed)
            force = [float(v) for v in slope.evaluate([*q.value, *blank])]
        p.add(-step * kicks[-1], force)
        if k % gap == 0:
            records.append((k * step, tuple(q.value), tuple(p.value)))
    if not all(map(math.isfinite, (*q.value, *p.value))):
        raise ArithmeticError("the integration diverged; the step is too large")
    return _collected(system, records)


@_equation("EQ-GEO-SYM-001")
def _collected(
    system: HamiltonianSystem, records: Sequence[tuple[float, Vector, Vector]]
) -> PhaseTrajectory:
    """Return the records as a trajectory with energies.

    References:
        [EQ-GEO-SYM-001]. The Hamiltonian is evaluated at the records.

    """
    return PhaseTrajectory(
        times=tuple(t for t, _, _ in records),
        coordinates=tuple(q for _, q, _ in records),
        momenta=tuple(p for _, _, p in records),
        energies=tuple(system.energy(q, p) for _, q, p in records),
    )


@_equation("EQ-GEO-SYM-002")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where="Section II.1", relation="background")
def _gauss_tableau(
    stages: int,
) -> tuple[list[float], list[list[float]], list[float]]:
    """Return nodes, matrix and weights of the Gauss method with 1 to 3 stages.

    Equation:
        [EQ-GEO-SYM-002].

    References:
        [EQ-GEO-SYM-002], [REF-HAIRER-LUBICH-WANNER-2006, Section II.1].

    """
    if stages == 1:
        return [0.5], [[0.5]], [1.0]
    if stages == 2:
        r = math.sqrt(3.0) / 6.0
        return [0.5 - r, 0.5 + r], [[0.25, 0.25 - r], [0.25 + r, 0.25]], [0.5, 0.5]
    if stages == 3:
        r = math.sqrt(15.0)
        a, b = 5.0 / 36.0, 2.0 / 9.0
        return (
            [0.5 - r / 10.0, 0.5, 0.5 + r / 10.0],
            [
                [a, b - r / 15.0, a - r / 30.0],
                [a + r / 24.0, b, a - r / 24.0],
                [a + r / 30.0, b + r / 15.0, a],
            ],
            [5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0],
        )
    raise ValueError("stages must be 1, 2 or 3")


@_equation("EQ-GEO-SYM-002")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where="Section VIII.6", relation="background")
def integrate_gauss(
    rhs: Callable[[float, Sequence[float]], Sequence[float]],
    initial: Sequence[float],
    *,
    step: float,
    count: int,
    stages: int = 3,
    start: float = 0.0,
    every: int = 1,
    tolerance: float = 1e-15,
    max_iterations: int = 100,
) -> tuple[tuple[float, ...], tuple[Vector, ...]]:
    """Integrate a differential equation with a Gauss method.

    The method has the order ``2 stages``, is symmetric in time, symplectic for a
    Hamiltonian system and keeps every quadratic invariant.

    Args:
        rhs: ``f(t, y)``; for a Hamiltonian system ``lambda t, y:
            system.field(y)``.
        initial: Initial state.
        step: The constant step.
        count: Number of steps.
        stages: Number of stages, one to three.
        start: Initial time.
        every: Record every so many steps.
        tolerance: The fixed-point iteration for the stages ends when the change of
            every state is below this fraction of its largest value so far.
        max_iterations: Largest number of iterations of a step.

    Returns:
        The times and the states of the records.

    Raises:
        ArithmeticError: If the iteration does not converge, because the step is too
            large for it, or if the right-hand side is not finite.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-GEO-SYM-002].

    References:
        [EQ-GEO-SYM-002], [REF-HAIRER-LUBICH-WANNER-2006, Section VIII.6].

    """
    known_number(tolerance, "tolerance")
    nodes, matrix, weights = _gauss_tableau(stages)
    if step == 0.0 or not math.isfinite(step):
        raise ValueError("step must be finite and not zero")
    finite_entries(initial, "initial")
    y = _Sum(initial)
    n = len(y.value)
    gap = integer_at_least(every, "every")
    times, states = [start], [tuple(y.value)]
    slopes = [list(map(float, rhs(start, y.value))) for _ in range(stages)]
    peaks = [0.0] * n
    for k in range(1, integer_at_least(count, "count") + 1):
        time = start + (k - 1) * step
        peaks = [max(a, abs(v)) for a, v in zip(peaks, y.value, strict=True)]
        size = max(peaks)
        previous = beginning = math.inf
        for _ in range(max_iterations):
            columns = list(zip(*slopes, strict=True))
            fresh = []
            for row, node in zip(matrix, nodes, strict=True):
                stage = [
                    v + step * math.fsum(map(mul, row, column))
                    for v, column in zip(y.value, columns, strict=True)
                ]
                slope = list(map(float, rhs(time + node * step, stage)))
                fresh.append(slope)
            # Every state is measured by its largest value or by its motion in the step.
            change = largest = 0.0
            for i, peak in enumerate(peaks):
                pairs = zip(slopes, fresh, strict=True)
                moved = max(abs(step * (a[i] - b[i])) for a, b in pairs)
                if moved != 0.0:
                    motion = max(abs(step * b[i]) for b in fresh)
                    change = max(change, moved / max(peak, motion, 1e-300))
                    largest = max(largest, moved)
            slopes = fresh
            # The iteration ends at the tolerance or when rounding stops it.
            if change <= tolerance:
                break
            if change >= previous and largest <= 1e-12 * size:
                break
            beginning = min(beginning, max(size, largest))
            if not largest <= 1e6 * beginning < math.inf:
                raise ArithmeticError("the stages do not converge; reduce the step")
            previous = change
        else:
            raise ArithmeticError("the stages do not converge; reduce the step")
        move = [
            math.fsum(w * slope[i] for w, slope in zip(weights, slopes, strict=True))
            for i in range(n)
        ]
        y.add(step, move)
        if k % gap == 0:
            times.append(start + k * step)
            states.append(tuple(y.value))
    if not all(map(math.isfinite, y.value)):
        raise ArithmeticError("the right-hand side was not finite on the way")
    return tuple(times), tuple(states)
