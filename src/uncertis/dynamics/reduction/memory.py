"""Memory as a few ordinary states.

A material with memory or a slow diffusion answers with an integral of a fractional
order. Its kernel ``t^(b - 1)`` is a mixture of exponentials with all rates, and each
exponential is one ordinary state. An even sum over the logarithm of the rate converges
so fast that some dozens of states are enough for many decades of frequency, and its
error has a formula ([EQ-REDUCE-MEM-001]). So everything that this library does with
linear systems also works for systems with memory: smaller models, noise, control.

Main entry points:
    ``memory_states``: rates and weights with a bound of the error in a band.
    ``with_memory``: a linear system to which such a memory is attached.

Assumptions:
    The memory is empty at the start. Outside of the band the states answer like an
    ordinary system, with one constant for slow signals and another for fast ones.

Common pitfalls:
    - The bound belongs to the integral itself. In a system with little damping the
      error of the answer can be larger by the height of the resonance.
    - A band that is too narrow gives a wrong start. Include ten times the inverse of
      the shortest time of interest.

References:
    [EQ-REDUCE-MEM-001], [EQ-REDUCE-MEM-002], [REF-BEYLKIN-MONZON-2005],
    [REF-DIETHELM-2010].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_real, positive_real
from uncertis.dynamics.reduction.systems import LinearSystem
from uncertis.numerics.linalg import CSCMatrix, CSRMatrix

__all__ = ["MemoryStates", "memory_states", "with_memory"]

Rows = Sequence[Sequence[float]]


@dataclass(frozen=True)
class MemoryStates:
    """Ordinary states that answer like an integral of a fractional order.

    The answer to ``u`` is ``y = d u + sum_j w_j z_j`` with ``z_j' = u - r_j z_j``.

    Attributes:
        order: The order ``b`` of the integral.
        rates: The numbers ``r_j``.
        weights: The numbers ``w_j``; all are positive.
        direct: The number ``d`` for signals that are faster than the band.
        band: The lowest and the highest frequency, in radians per unit of time.
        error: Bound of ``|G(i w)/(i w)^(-b) - 1|`` for all frequencies ``w`` of the
            band.

    References:
        [EQ-REDUCE-MEM-001].

    """

    order: float
    rates: tuple[float, ...]
    weights: tuple[float, ...]
    direct: float
    band: tuple[float, float]
    error: float

    @_equation("EQ-REDUCE-MEM-001")
    def transfer(self, value: complex) -> complex:
        """Return the transfer function ``d + sum_j w_j / (s + r_j)``.

        References:
            [EQ-REDUCE-MEM-001].

        """
        return self.direct + sum(
            w / (value + r) for w, r in zip(self.weights, self.rates, strict=True)
        )


@_equation("EQ-REDUCE-MEM-001")
@_source("REF-BEYLKIN-MONZON-2005", where=None, relation="background")
def memory_states(
    order: float, band: tuple[float, float], accuracy: float = 1e-4
) -> MemoryStates:
    """Return ordinary states for the integral of order ``b`` with ``0 < b < 1``.

    A derivative of order ``a`` between zero and one is the integral of order ``1 - a``
    of the ordinary derivative.

    Args:
        order: The number ``b``.
        band: The lowest and the highest frequency at which the bound shall hold.
        accuracy: Largest relative error in the band.

    Raises:
        ValueError: If an argument is out of range.

    References:
        [EQ-REDUCE-MEM-001], [REF-BEYLKIN-MONZON-2005]. The error of the sum over an
        even grid follows from the formula of Poisson. The rates outside of the grid
        form geometric series; two states with the same first moments take their place.

    """
    b = finite_real(order, "order")
    if not 0.0 < b < 1.0:
        raise ValueError("order must lie between zero and one")
    slow, fast = (positive_real(v, "band") for v in band)
    if not slow < fast:
        raise ValueError("band must have two increasing ends")
    goal = positive_real(accuracy, "accuracy")
    if not 1e-10 <= goal <= 0.1:
        raise ValueError("accuracy must lie between 1e-10 and 0.1")
    # The grid, both ends and rounding share the error.
    step = _step(b, 0.75 * goal)
    g, scale = 1.0 - b, math.sin(math.pi * b) / math.pi * step

    @_equation("EQ-REDUCE-MEM-001")
    def moment(place: float, power: float) -> float:
        """Return the sum of ``w r^p`` beyond a grid point, on the side where it exists.

        References:
            [EQ-REDUCE-MEM-001]. A geometric series.

        """
        rate = g + power
        return scale * math.exp(rate * place) / math.expm1(abs(rate) * step)

    @_equation("EQ-REDUCE-MEM-001")
    def below(place: float) -> tuple[list[float], list[float], float]:
        """Return rates and weights of two states for all slower rates, and the error.

        References:
            [EQ-REDUCE-MEM-001]. The first four moments agree.

        """
        m = [moment(place, p) for p in (0.0, 1.0, 2.0, 3.0, 4.0)]
        rates, weights = _pair(m)
        rest = m[4] + math.fsum(w * r**4 for r, w in zip(rates, weights, strict=True))
        return rates, weights, rest * slow ** (b - 5.0)

    @_equation("EQ-REDUCE-MEM-001")
    def above(place: float) -> tuple[list[float], list[float], float, float]:
        """Return rates, weights, direct part for all faster rates, and the error.

        References:
            [EQ-REDUCE-MEM-001]. The first five moments of the inverse rates agree.

        """
        m = [moment(place, -p) for p in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)]
        times, shares = _pair(m[1:])
        rates = [1.0 / q for q in times]
        weights = [v * r * r for v, r in zip(shares, rates, strict=True)]
        rest = m[5] + math.fsum(v * q**4 for v, q in zip(shares, times, strict=True))
        constant = m[0] - math.fsum(v * r for v, r in zip(shares, rates, strict=True))
        return rates, weights, max(constant, 0.0), rest * fast ** (5.0 + b)

    low, high = math.log(slow), math.log(fast)
    while below(low)[2] > 0.1 * goal:
        low -= 0.125 * step
    while above(high)[3] > 0.1 * goal:
        high += 0.125 * step
    count = math.ceil((high - low) / step)
    grid = [low + k * step for k in range(count + 1)]
    first, last = below(low), above(grid[-1])
    rates = [*first[0], *map(math.exp, grid), *last[0]]
    weights = [*first[1], *(scale * math.exp(g * y) for y in grid), *last[1]]
    error = _folded(b, step) + first[2] + last[3]
    # The terms are positive and lie in one quarter of the plane, so rounding is small.
    return MemoryStates(
        b,
        tuple(rates),
        tuple(weights),
        last[2],
        (slow, fast),
        error * (1.0 + 1e-9) + 64.0 * len(rates) * 2.0**-53,
    )


@_equation("EQ-REDUCE-MEM-001")
@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _pair(moments: Sequence[float]) -> tuple[list[float], list[float]]:
    """Return two places and weights with the first four moments of a measure.

    References:
        [EQ-REDUCE-MEM-001], [REF-GOLUB-VANLOAN-2013]. The Gauss rule with two nodes:
        the places are the zeros of ``x^2 - p x + q``, which is orthogonal to ``1, x``.

    """
    unit = moments[1] / moments[0]
    a, c = (moments[k] / moments[0] / unit**k for k in (2, 3))
    # In this unit the first two moments are one: ``a = p - q`` and ``c = p a - q``.
    p = (c - a) / (a - 1.0)
    q = p - a
    top = 0.5 * p + math.sqrt(0.25 * p * p - q)
    low = q / top
    share = (top - 1.0) / (top - low)
    return (
        [low * unit, top * unit],
        [share * moments[0], (1.0 - share) * moments[0]],
    )


@_equation("EQ-REDUCE-MEM-001")
def _folded(b: float, step: float) -> float:
    """Return the relative error of an infinite even sum in place of the integral.

    References:
        [EQ-REDUCE-MEM-001]. The sum over ``x = 2 pi k/h`` of
        ``2 sin(pi b) cosh(pi x/2) / |sin(pi (1 - b + i x))|``.

    """
    sine = math.sin(math.pi * b)
    total, k = 0.0, 1
    while True:
        x = 2.0 * math.pi**2 * k / step
        # Numerator and denominator are divided by ``exp(x)/2``.
        top = 2.0 * sine * math.exp(-0.5 * x) * (1.0 + math.exp(-x))
        down = -0.5 * math.expm1(-2.0 * x)
        part = 0.5 * top / math.hypot(down, sine * math.exp(-x)) if down else math.inf
        total += part
        if part <= 1e-12 * total:
            return total * (1.0 + 1e-11)
        k += 1


@_equation("EQ-REDUCE-MEM-001")
def _step(b: float, goal: float) -> float:
    """Return the largest step whose error is small enough.

    References:
        [EQ-REDUCE-MEM-001]. By bisection; the error grows with the step.

    """
    low, high = 0.05, 20.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if _folded(b, middle) <= goal:
            low = middle
        else:
            high = middle
    return low


@_equation("EQ-REDUCE-MEM-002")
def with_memory(
    system: LinearSystem, memory: MemoryStates, into: Rows, seen: Rows
) -> LinearSystem:
    """Return ``M x' = A x + E y + B u``, where ``y`` is the memory of ``F x``.

    A spring with memory adds the force ``-c D^a x``. The derivative of order ``a`` is
    the integral of order ``1 - a`` of the velocity, so ``F`` picks the velocity, ``E``
    puts ``-c`` into the equation of the force, and the order of ``memory`` is
    ``1 - a``.

    Args:
        system: The system without memory.
        memory: The states of the memory.
        into: The matrix ``E``, one row per state of the system and one column per
            signal that is remembered.
        seen: The matrix ``F``, one row per signal and one column per state.

    Returns:
        A system with the states of ``system`` first. Its outputs are the same.

    Raises:
        ValueError: If the shapes do not fit or the matrices are sparse.

    References:
        [EQ-REDUCE-MEM-002]. Every signal gets its own copy of the states.

    """
    n, entry = system.size, [[float(v) for v in row] for row in into]
    pick = [[float(v) for v in row] for row in seen]
    m = len(pick)
    if (
        not pick
        or len(entry) != n
        or any(len(row) != m for row in entry)
        or any(len(row) != n for row in pick)
    ):
        raise ValueError("into and seen do not fit to the system")
    if isinstance(system.state, CSRMatrix | CSCMatrix) or isinstance(
        system.mass, CSRMatrix | CSCMatrix
    ):
        raise ValueError("a system with memory needs plain matrices")
    width = len(memory.rates)
    state = [
        [
            *(
                v
                + memory.direct * sum(e * f[j] for e, f in zip(row, pick, strict=True))
                for j, v in enumerate(known)
            ),
            *(e * w for e in row for w in memory.weights),
        ]
        for known, row in zip(system.state, entry, strict=True)
    ]
    for k, row in enumerate(pick):
        for j, rate in enumerate(memory.rates):
            state.append(
                [*row, *(-rate * (i == k * width + j) for i in range(m * width))]
            )
    more = m * width
    mass = None
    if system.mass is not None:
        mass = [[*row, *[0.0] * more] for row in system.mass]
        mass += [[float(i == n + j) for i in range(n + more)] for j in range(more)]
    return LinearSystem(
        state,
        [*system.inputs, *([0.0] * len(system.inputs[0]) for _ in range(more))],
        [[*row, *[0.0] * more] for row in system.outputs],
        system.feedthrough,
        mass,
    )
