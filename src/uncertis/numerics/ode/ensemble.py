"""Many trajectories of one system at once, with the optional NumPy extra.

The Taylor recurrences of :class:`~uncertis.numerics.ode.taylor_series.TaylorFlow`
work with any operands that have the arithmetic operators. Here the operands
are arrays with one entry per trajectory. Every trajectory keeps its own time
and its own step ([EQ-ODE-TAYLOR-001]), so the result does not depend on which
others run beside it. Trajectories that have arrived are taken out of the
arrays.

Main entry points:
    ``integrate_ensemble``: final states, and derivatives on request, for many
        initial states or parameters.

Assumptions:
    NumPy is installed (``pip install uncertis[numerics]``). The right-hand
    side has no ``abs`` or branch whose side differs between trajectories.

Common pitfalls:
    - The gain begins at some ten trajectories. A single one is faster with
      ``TaylorFlow.integrate``.
    - A trajectory that ends in a singularity gives ``nan`` and does not stop the
      others; look at ``completed``.

References:
    [EQ-ODE-TAYLOR-001], [EQ-AD-TAYLOR-001], [REF-JORBA-ZOU-2005].

"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, known_number
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError, _TapeOperand
from uncertis.numerics.autodiff.graph import Program
from uncertis.numerics.ode.taylor_series import TaylorFlow

__all__ = ["EnsembleSolution", "evaluate_arrays", "integrate_ensemble"]

_NAMES = {
    "asin": "arcsin",
    "acos": "arccos",
    "atan": "arctan",
    "fabs": "abs",
}
_DIRECT = (
    "exp",
    "expm1",
    "log",
    "log1p",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
)


@_source("REF-JORBA-ZOU-2005", where=None, relation="background")
def _numpy() -> Any:
    """Return NumPy.

    Raises:
        ImportError: If it is not installed.

    References:
        [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

    """
    try:
        return importlib.import_module("numpy")
    except ImportError as error:
        raise ImportError(
            "ensembles need NumPy; install it with "
            "'pip install uncertis[numerics]'"
        ) from error


class _Lane(_TapeOperand):
    """One number per trajectory.

    References:
        [EQ-AD-TAYLOR-001].

    """

    __slots__ = ("a",)

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def __init__(self, a: Any) -> None:
        """Store the array.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        self.a = a

    @_equation("EQ-AD-TAYLOR-001")
    def __add__(self, other: Any) -> _Lane:
        """Return the sums.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(self.a + (other.a if isinstance(other, _Lane) else other))

    __radd__ = __add__

    @_equation("EQ-AD-TAYLOR-001")
    def __sub__(self, other: Any) -> _Lane:
        """Return the differences.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(self.a - (other.a if isinstance(other, _Lane) else other))

    @_equation("EQ-AD-TAYLOR-001")
    def __rsub__(self, other: Any) -> _Lane:
        """Return ``other - self``.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(other - self.a)

    @_equation("EQ-AD-TAYLOR-001")
    def __mul__(self, other: Any) -> _Lane:
        """Return the products.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(self.a * (other.a if isinstance(other, _Lane) else other))

    __rmul__ = __mul__

    @_equation("EQ-AD-TAYLOR-001")
    def __truediv__(self, other: Any) -> _Lane:
        """Return the quotients.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(self.a / (other.a if isinstance(other, _Lane) else other))

    @_equation("EQ-AD-TAYLOR-001")
    def __rtruediv__(self, other: Any) -> _Lane:
        """Return ``other / self``.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(other / self.a)

    @_equation("EQ-AD-TAYLOR-001")
    def __neg__(self) -> _Lane:
        """Return the negatives.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(-self.a)

    @_equation("EQ-AD-TAYLOR-001")
    def __pow__(self, exponent: Any) -> _Lane:
        """Return the powers.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(self.a**exponent)

    @_equation("EQ-AD-TAYLOR-001")
    def __abs__(self) -> _Lane:
        """Return the absolute values.

        References:
            [EQ-AD-TAYLOR-001]. One operation per trajectory.

        """
        return _Lane(abs(self.a))

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def _sides(self, positive: bool) -> bool:
        """Return whether all entries have one sign; refuse mixed signs.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        side = self.a > 0.0 if positive else self.a < 0.0
        if bool(side.all()):
            return True
        if side.any():
            raise AutodiffUnsupportedError(
                "the trajectories take different branches; integrate them separately"
            )
        return False

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def __gt__(self, other: Any) -> bool:
        """Return whether all entries are larger.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        return bool((self - other)._sides(True))

    @_source("REF-JORBA-ZOU-2005", where=None, relation="background")
    def __lt__(self, other: Any) -> bool:
        """Return whether all entries are smaller.

        References:
            [REF-JORBA-ZOU-2005]. No mathematical equation is evaluated.

        """
        return bool((self - other)._sides(False))

    @_equation("EQ-AD-TAYLOR-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Evaluate ``admath.<name>`` for every trajectory.

        Raises:
            AutodiffUnsupportedError: For a function without an array version.

        References:
            [EQ-AD-TAYLOR-001]. The function is applied to the arrays.

        """
        numpy = _numpy()
        arrays: list[Any] = [v.a if isinstance(v, _Lane) else v for v in arguments]
        if name in _DIRECT:
            return _Lane(getattr(numpy, name)(arrays[0]))
        if name in _NAMES:
            return _Lane(getattr(numpy, _NAMES[name])(arrays[0]))
        if name == "atan2":
            return _Lane(numpy.arctan2(*arrays))
        if name == "hypot":
            return _Lane(numpy.sqrt(sum(v * v for v in arrays)))
        if name == "fsum":
            return _Lane(sum(arrays))
        if name in ("erf", "erfc"):
            each = numpy.vectorize(getattr(math, name), otypes=[float])
            return _Lane(each(arrays[0]))
        raise AutodiffUnsupportedError(f"admath.{name} has no array version here")


@_equation("EQ-AD-GRAPH-001")
def evaluate_arrays(program: Program, point: Sequence[Any], count: int) -> list[Any]:
    """Run a recorded program on many points at once.

    Args:
        program: The program.
        point: For every input a number or an array with ``count`` entries.
        count: Number of points.

    Returns:
        One array per output.

    Raises:
        ImportError: If NumPy is not installed.

    References:
        [EQ-AD-GRAPH-001]. Every operation is performed on whole arrays.

    """
    np = _numpy()
    lanes = [_Lane(v) if getattr(v, "ndim", 0) else v for v in point]
    found = []
    for value in program.evaluate(lanes):
        entry = value.a if isinstance(value, _Lane) else value
        found.append(np.broadcast_to(np.asarray(entry, dtype=float), (count,)))
    return found


@dataclass(frozen=True, slots=True)
class EnsembleSolution:
    """The final states of many trajectories.

    Attributes:
        final: Array of shape ``(trajectories, states)``.
        derivative: Array of shape ``(trajectories, states, columns)`` with the
            derivatives in the initial state, or ``None``.
        steps: Number of steps of each trajectory.
        completed: Whether each trajectory reached the final time.

    References:
        [EQ-ODE-TAYLOR-001].

    """

    final: Any
    derivative: Any
    steps: Any
    completed: Any


@_equation("EQ-ODE-TAYLOR-001")
@_source("REF-JORBA-ZOU-2005", where=None, relation="background")
def integrate_ensemble(
    flow: TaylorFlow,
    initial: Any,
    duration: float | Sequence[float],
    *,
    start: float = 0.0,
    parameters: Any = None,
    derivative: bool = False,
    tangents: Any = None,
    max_steps: int = 100_000,
) -> EnsembleSolution:
    """Integrate many trajectories of one system.

    Args:
        flow: The recorded system.
        initial: Array of shape ``(trajectories, states)``.
        duration: Length of the time span, one number or one per trajectory;
            negative for backward time.
        start: Initial time.
        parameters: One row of parameters, or one row per trajectory.
        derivative: Also return the derivatives of the final states with respect
            to the initial states.
        tangents: Return only their products with this array of shape ``(states,
            columns)`` or ``(trajectories, states, columns)``.
        max_steps: Largest number of steps of a trajectory.

    Returns:
        Final states and derivatives as arrays.

    Raises:
        ImportError: If NumPy is not installed.
        ValueError: If the shapes do not agree.

    Equation:
        [EQ-ODE-TAYLOR-001].

    References:
        [EQ-ODE-TAYLOR-001], [REF-JORBA-ZOU-2005].

    """
    known_number(start, "start")
    numpy = _numpy()
    n, m, order = flow.dimension, flow.parameters, flow.order
    states = numpy.array(initial, dtype=float)
    if states.ndim != 2 or states.shape[1] != n:
        raise ValueError(f"initial must have the shape (trajectories, {n})")
    count = states.shape[0]
    constants = numpy.zeros((count, m))
    if m:
        if parameters is None:
            raise ValueError(f"the system needs {m} parameters")
        constants = numpy.broadcast_to(
            numpy.asarray(parameters, dtype=float), (count, m)
        ).copy()
    span = numpy.broadcast_to(numpy.asarray(duration, dtype=float), (count,)).copy()
    finite_entries((states, constants, span), "initial, parameters and duration")
    sign = numpy.where(span < 0.0, -1.0, 1.0)
    span = abs(span)
    seeds = numpy.eye(n) if derivative and tangents is None else tangents
    width = 0
    series = flow._plain
    values = states
    if seeds is not None:
        seeds = numpy.asarray(seeds, dtype=float)
        width = seeds.shape[-1]
        seeds = numpy.broadcast_to(seeds, (count, n, width)).reshape(count, -1)
        series = flow._with_tangents(width)
        values = numpy.concatenate([states, seeds], axis=1)
    result = numpy.full_like(values, numpy.nan)
    steps = numpy.zeros(count, dtype=int)
    completed = numpy.zeros(count, dtype=bool)
    active = numpy.arange(count)
    elapsed = numpy.zeros(count)
    arrived = span == 0.0
    result[arrived], completed[arrived] = values[arrived], True
    active = active[~arrived]
    values, elapsed = values[~arrived], elapsed[~arrived]
    peaks = abs(values)
    with numpy.errstate(all="ignore"):
        for _ in range(max_steps):
            if active.size == 0:
                break
            time = start + sign[active] * elapsed
            inputs: list[Any] = [
                _Lane(time),
                *(_Lane(values[:, i]) for i in range(n)),
                *(_Lane(constants[active, i]) for i in range(m)),
            ]
            if width:
                inputs += [_Lane(values[:, n + k]) for k in range(n * width)]
                inputs += [0.0] * (m * width)
            table = series.expand(inputs, order)
            zero = numpy.zeros(active.size)
            coefficients = numpy.array(
                [
                    [c.a if isinstance(c, _Lane) else zero + c for c in column]
                    for column in table
                ]
            )
            length = _lengths(numpy, coefficients, peaks.T, n, order, flow.tolerance)
            left = span[active] - elapsed
            last = length >= left
            length = numpy.where(last, left, length)
            broken = ~(length > 0.0) | (elapsed + length == elapsed)
            h = sign[active] * length
            total = coefficients[:, -1]
            for k in range(order - 1, -1, -1):
                total = total * h + coefficients[:, k]
            values = total.T
            elapsed = elapsed + length
            steps[active] += 1
            broken |= ~numpy.isfinite(values).all(axis=1)
            done = last & ~broken
            result[active[done]] = values[done]
            completed[active[done]] = True
            keep = ~(done | broken)
            active, values, elapsed = active[keep], values[keep], elapsed[keep]
            peaks = numpy.maximum(peaks[keep], abs(values))
    return EnsembleSolution(
        final=result[:, :n],
        derivative=result[:, n:].reshape(count, n, width) if width else None,
        steps=steps,
        completed=completed,
    )


@_equation("EQ-ODE-TAYLOR-001")
def _lengths(
    numpy: Any,
    coefficients: Any,
    peaks: Any,
    n: int,
    order: int,
    tolerance: float,
) -> Any:
    """Return the step of every trajectory from its last two coefficients.

    References:
        [EQ-ODE-TAYLOR-001]. The rule of ``taylor_series.proposed_step`` is applied
        to all trajectories at once.

    """
    best = numpy.full(coefficients.shape[2], numpy.inf)
    for group in (coefficients[:n], coefficients[n:]):
        if group.shape[0] == 0:
            continue
        size = abs(group[:, 0]).max(axis=0)
        size = numpy.where(size > 0.0, size, abs(group).max(axis=(0, 1)))
        for k in (order - 1, order):
            top = abs(group[:, k]).max(axis=0)
            step = numpy.where(
                top > 0.0, (size * tolerance / top) ** (1.0 / k), numpy.inf
            )
            best = numpy.fmin(best, step)
            best = numpy.where(numpy.isnan(top), numpy.nan, best)
    sizes = [peaks, *(abs(coefficients[:, j]) for j in (1, 2))]
    for k in (order - 1, order):
        last = abs(coefficients[:, k])
        allowed = numpy.zeros_like(last)
        for j, size in enumerate(sizes[: min(3, k)]):
            allowed = numpy.fmax(allowed, (size * tolerance / last) ** (1.0 / (k - j)))
        best = numpy.minimum(
            best, numpy.where(allowed > 0.0, allowed, numpy.inf).min(axis=0)
        )
    return best
