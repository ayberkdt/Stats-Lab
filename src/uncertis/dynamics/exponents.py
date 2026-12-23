"""Lyapunov exponents: how fast neighbouring solutions separate.

The exponents are the mean logarithmic growth rates of the axes of a small
ball of initial states. The derivative of the flow is applied to an orthogonal
frame, and the frame is orthogonalized again after every step; the logarithms
of the diagonal of the triangular factor add up to the growth
([EQ-DYN-LYAP-001]). Their averages over blocks of time give a standard error,
which an average over one run does not have by itself.

Main entry points:
    ``lyapunov_spectrum``: exponents of a flow.
    ``map_lyapunov_spectrum``: exponents of an iterated map.
    ``LyapunovSpectrum``: exponents, standard errors and the dimension of
        Kaplan and Yorke.

Assumptions:
    The initial state lies near the attractor after the transient, and the
    averages converge. The standard error assumes that blocks are nearly
    uncorrelated.

Common pitfalls:
    - One exponent of a bounded solution of an autonomous equation is zero. Its
      estimate goes to zero only like one over the time.
    - A positive estimate from a short run can be a transient. Look at the
      standard error and double the time.

References:
    [EQ-DYN-LYAP-001], [EQ-DYN-LYAP-002], [REF-BENETTIN-ETAL-1980],
    [REF-KAPLAN-YORKE-1979].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import (
    integer_at_least,
    non_negative_real,
    positive_real,
)
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg.nonsymmetric import typical_sizes
from uncertis.numerics.ode.taylor_series import TaylorFlow

__all__ = ["LyapunovSpectrum", "lyapunov_spectrum", "map_lyapunov_spectrum"]


@dataclass(frozen=True, slots=True)
class LyapunovSpectrum:
    """Lyapunov exponents in decreasing order.

    Attributes:
        exponents: The estimates, per unit of time or per iteration.
        standard_errors: From the scatter of the block averages.
        duration: Time of the average.
        final: Last state, from which a run can be continued.

    References:
        [EQ-DYN-LYAP-001], [REF-BENETTIN-ETAL-1980].

    """

    exponents: tuple[float, ...]
    standard_errors: tuple[float, ...]
    duration: float
    final: tuple[float, ...]

    @property
    @_equation("EQ-DYN-LYAP-002")
    @_source("REF-KAPLAN-YORKE-1979", where=None, relation="background")
    def kaplan_yorke_dimension(self) -> float:
        """Return ``j + (l_1 + ... + l_j) / |l_(j+1)|``.

        ``j`` is the largest number of exponents with a sum that is not
        negative. If all sums are not negative, the number of exponents is
        returned.

        Equation:
            [EQ-DYN-LYAP-002].

        References:
            [EQ-DYN-LYAP-002], [REF-KAPLAN-YORKE-1979].

        """
        total = 0.0
        for j, value in enumerate(self.exponents):
            if total + value < 0.0:
                return j + total / abs(value)
            total += value
        return float(len(self.exponents))


@_equation("EQ-DYN-LYAP-001")
def _orthogonalize(vectors: list[list[float]]) -> list[float]:
    """Make vectors orthonormal in place and return the logs of their lengths.

    The projections are removed twice, which keeps the frame orthogonal to the
    rounding level.

    References:
        [EQ-DYN-LYAP-001]. The triangular factor is formed.

    """
    logs = []
    for j, v in enumerate(vectors):
        for _ in range(2):
            for u in vectors[:j]:
                along = sum(map(mul, u, v))
                v = [a - along * b for a, b in zip(v, u, strict=True)]
        size = math.sqrt(sum(map(mul, v, v)))
        if not 0.0 < size < math.inf:
            raise ArithmeticError("the tangent vectors became dependent or infinite")
        vectors[j] = [a / size for a in v]
        logs.append(math.log(size))
    return logs


@_equation("EQ-DYN-LYAP-001")
def _summary(
    blocks: list[list[float]], lengths: list[float], final: Sequence[float]
) -> LyapunovSpectrum:
    """Return averages and standard errors from sums over blocks.

    References:
        [EQ-DYN-LYAP-001]. Weighted means over the blocks are evaluated.

    """
    total = math.fsum(lengths)
    count = len(blocks[0])
    means = [math.fsum(b[j] for b in blocks) / total for j in range(count)]
    errors = []
    for j in range(count):
        spread = math.fsum(
            w * (b[j] / w - means[j]) ** 2 for b, w in zip(blocks, lengths, strict=True)
        )
        freedom = len(blocks) - 1
        errors.append(math.sqrt(spread / total / freedom) if freedom else math.inf)
    order = sorted(range(count), key=lambda j: -means[j])
    return LyapunovSpectrum(
        exponents=tuple(means[j] for j in order),
        standard_errors=tuple(errors[j] for j in order),
        duration=total,
        final=tuple(final),
    )


@_equation("EQ-DYN-LYAP-001")
@_source("REF-BENETTIN-ETAL-1980", where=None, relation="background")
def lyapunov_spectrum(
    flow: TaylorFlow,
    initial: Sequence[float],
    duration: float,
    *,
    transient: float = 0.0,
    count: int | None = None,
    blocks: int = 20,
    start: float = 0.0,
    parameters: Sequence[float] = (),
) -> LyapunovSpectrum:
    """Estimate the Lyapunov exponents of a flow along one solution.

    The exponents do not depend on the units of the states, but an estimate from a
    finite time does. If the largest values of the states differ by more than a
    factor of one hundred, lengths are measured relative to them.

    Args:
        flow: The recorded system.
        initial: Initial state.
        duration: Time of the average, after the transient.
        transient: Time that is integrated first and not used. The state reaches the
            attractor in it, and the frame of the tangents its final directions.
        count: Number of exponents, the largest first; all by default.
        blocks: Number of blocks for the standard errors.
        start: Initial time.
        parameters: Values of the parameters.

    Returns:
        The exponents with their standard errors.

    Raises:
        ArithmeticError: If the solution ends.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-LYAP-001].

    References:
        [EQ-DYN-LYAP-001], [REF-BENETTIN-ETAL-1980].

    """
    n = flow.dimension
    k = n if count is None else integer_at_least(count, "count")
    if k > n:
        raise ValueError("there are no more exponents than states")
    pieces = integer_at_least(blocks, "blocks", 2)
    time = positive_real(duration, "duration")
    settle = non_negative_real(transient, "transient")
    state = [float(v) for v in initial]
    run = flow.integrate(
        state, settle or time / pieces, start=start, parameters=parameters
    )
    seen = [*(tuple(c[0] for c in piece) for piece in run.coefficients), run.final]
    units = typical_sizes(
        [max(map(abs, values)) for values in zip(*seen, strict=True)],
        flow.jacobian(start, state, parameters),
    )
    if max(units) <= 100.0 * min(units):
        units = [1.0] * n
    vectors = [[float(i == j) for i in range(n)] for j in range(k)]

    @_equation("EQ-DYN-LYAP-001")
    def advance(begin: float, span: float) -> list[float]:
        """Move the state and the frame on and return the growth of the vectors.

        References:
            [EQ-DYN-LYAP-001]. The frame is made orthonormal after every step.

        """
        logs = [0.0] * k
        for step in flow.steps(
            state,
            span,
            start=begin,
            parameters=parameters,
            tangents=[[v[i] * units[i] for v in vectors] for i in range(n)],
        ):
            values = step.at(step.length)
            state[:] = values[:n]
            vectors[:] = [
                [v / a for v, a in zip(values[n + j :: k], units, strict=True)]
                for j in range(k)
            ]
            growth = _orthogonalize(vectors)
            logs = [a + g for a, g in zip(logs, growth, strict=True)]
            step.restart = [
                *state,
                *(v[i] * unit for i, unit in enumerate(units) for v in vectors),
            ]
        return logs

    if settle:
        advance(start, settle)
    sums = [
        advance(start + settle + time * b / pieces, time / pieces)
        for b in range(pieces)
    ]
    lengths = [time / pieces] * pieces
    return _summary(sums, lengths, state)


@_equation("EQ-DYN-LYAP-001")
@_source("REF-BENETTIN-ETAL-1980", where=None, relation="background")
def map_lyapunov_spectrum(
    function: Callable[[tuple[Any, ...]], Sequence[Any]],
    initial: Sequence[float],
    iterations: int,
    *,
    transient: int = 0,
    count: int | None = None,
    blocks: int = 20,
) -> LyapunovSpectrum:
    """Estimate the Lyapunov exponents of an iterated map.

    Args:
        function: The map, written with operators and
            :class:`~uncertis.numerics.admath`.
        initial: Initial state.
        iterations: Number of iterations of the average.
        transient: Iterations that are made first and not used.
        count: Number of exponents, the largest first; all by default.
        blocks: Number of blocks for the standard errors.

    Returns:
        The exponents per iteration with their standard errors.

    Raises:
        ArithmeticError: If the iteration diverges.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-DYN-LYAP-001].

    References:
        [EQ-DYN-LYAP-001], [REF-BENETTIN-ETAL-1980].

    """
    n = len(initial)
    k = n if count is None else integer_at_least(count, "count")
    if k > n:
        raise ValueError("there are no more exponents than states")
    pieces = integer_at_least(blocks, "blocks", 2)
    total = integer_at_least(iterations, "iterations", pieces)
    program = trace_program(lambda x: tuple(function(x)), n)
    if len(program.outputs) != n:
        raise ValueError("the map must return one value per state")
    tangent = program.variational(range(n), k)
    state = [float(v) for v in initial]
    for _ in range(integer_at_least(transient, "transient", 0)):
        state = [float(v) for v in program.evaluate(state)]
    vectors = [[float(i == j) for i in range(n)] for j in range(k)]
    sums, lengths = [], []
    for b in range(pieces):
        steps = total * (b + 1) // pieces - total * b // pieces
        logs = [0.0] * k
        for _ in range(steps):
            flat = [v[i] for i in range(n) for v in vectors]
            values = [float(v) for v in tangent.evaluate([*state, *flat])]
            state = values[:n]
            if not all(map(math.isfinite, state)):
                raise ArithmeticError("the iteration diverges")
            vectors = [values[n + j :: k] for j in range(k)]
            growth = _orthogonalize(vectors)
            logs = [a + g for a, g in zip(logs, growth, strict=True)]
        sums.append(logs)
        lengths.append(float(steps))
    return _summary(sums, lengths, state)
