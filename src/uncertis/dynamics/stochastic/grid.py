"""Densities, exit times and transition paths of a diffusion on a grid.

A diffusion is described by one operator, its generator ``L``. The density of the
process follows the equation of Fokker and Planck with the adjoint of ``L``; mean
exit times, exit probabilities and mean values follow the backward equation with
``L`` itself. Here ``L`` is replaced by the matrix of a Markov chain between cells
([EQ-SDE-GRID-001]). The jump rates are those of an exponential fit between
neighbouring cells. As a result densities stay positive, no probability is lost,
and a system in equilibrium has exactly the right equilibrium distribution, for
any size of the cells.

Main entry points:
    ``DiffusionGrid``: the matrix with all questions that it answers:
        ``stationary``, ``evolve``, ``expectation``, ``mean_exit_time``,
        ``committor``, ``relaxation_rate``.

Assumptions:
    One or two states, coefficients without explicit time, and noise that acts on
    each state separately.

Common pitfalls:
    - The grid is the world of the process. With reflecting edges it cannot leave,
      which is right only if it hardly ever wants to.
    - A set is a set of cells. Exit from the whole grid is more accurate with
      ``edges="absorbing"``, because the edge is then placed exactly.

References:
    [EQ-SDE-GRID-001], [EQ-SDE-GRID-002], [EQ-SDE-GRID-003],
    [REF-SCHARFETTER-GUMMEL-1969], [REF-CHANG-COOPER-1970],
    [REF-RISKEN-1996], [REF-E-VANDEN-EIJNDEN-2010].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics.stochastic.process import DiffusionProcess
from uncertis.numerics.autodiff.graph import trace_program
from uncertis.numerics.linalg import DominantFactor

__all__ = ["DiffusionGrid"]

Vector = tuple[float, ...]
Axis = tuple[float, float, int]
Region = Callable[[Vector], bool]

_EDGES = ("reflecting", "absorbing", "periodic")


@_equation("EQ-SDE-GRID-001")
@_source("REF-SCHARFETTER-GUMMEL-1969", where=None, relation="background")
def _bernoulli(w: float) -> float:
    """Return ``w / (exp(w) - 1)``.

    References:
        [EQ-SDE-GRID-001], [REF-SCHARFETTER-GUMMEL-1969]. A series is used near
        zero.

    """
    if abs(w) < 1e-3:
        return 1.0 - 0.5 * w + w * w / 12.0
    if w > 700.0:
        return 0.0
    return w / math.expm1(w)


class DiffusionGrid:
    """The generator of a diffusion as the rates of a Markov chain between cells.

    Args:
        process: The process.
        axes: ``(low, high, cells)`` for one or two states.
        edges: ``"reflecting"``, ``"absorbing"`` or ``"periodic"``, for all axes or
            one per axis.

    References:
        [EQ-SDE-GRID-001], [REF-SCHARFETTER-GUMMEL-1969],
        [REF-CHANG-COOPER-1970].

    """

    __slots__ = ("axes", "cells", "centers", "lost", "rates", "volume")

    @_equation("EQ-SDE-GRID-001")
    @_source("REF-SCHARFETTER-GUMMEL-1969", where=None, relation="background")
    @_source("REF-CHANG-COOPER-1970", where=None, relation="background")
    def __init__(
        self,
        process: DiffusionProcess,
        axes: Sequence[Axis],
        *,
        edges: str | Sequence[str] = "reflecting",
    ) -> None:
        """Compute the jump rates between neighbouring cells.

        Raises:
            ValueError: If the grid does not fit the process or the noise couples
                the states.

        Equation:
            [EQ-SDE-GRID-001].

        References:
            [EQ-SDE-GRID-001], [REF-SCHARFETTER-GUMMEL-1969],
            [REF-CHANG-COOPER-1970].

        """
        d = process.dimension
        kinds = [edges] * d if isinstance(edges, str) else list(edges)
        if not 1 <= d <= 2 or len(axes) != d or len(kinds) != d:
            raise ValueError("the grid needs one axis and one kind of edge per state")
        if any(kind not in _EDGES for kind in kinds):
            raise ValueError(f"edges must be among {_EDGES}")
        self.axes = tuple(
            (float(a), float(b), integer_at_least(n, "cells", minimum=3))
            for a, b, n in axes
        )
        if any(not a < b for a, b, _ in self.axes):
            raise ValueError("an axis is empty")
        steps = [(b - a) / n for a, b, n in self.axes]
        self.volume = math.prod(steps)
        shape = [n for _, _, n in self.axes]
        strides = [math.prod(shape[k + 1 :]) for k in range(d)]
        self.cells = math.prod(shape)
        lines = [
            [a + (i + 0.5) * h for i in range(n)]
            for (a, _, n), h in zip(self.axes, steps, strict=True)
        ]
        self.centers: tuple[Vector, ...] = tuple(itertools.product(*lines))
        fields = _axis_fields(process)
        self.rates: list[dict[int, float]] = [{} for _ in range(self.cells)]
        self.lost = [0.0] * self.cells
        for index, center in enumerate(self.centers):
            if d > 1 and _coupled(process, center):
                raise ValueError("the noise couples the states")
            for k in range(d):
                place = (index // strides[k]) % shape[k]
                h = steps[k]
                for to in (1, -1):
                    away = place + to
                    if 0 <= away < shape[k] or kinds[k] == "periodic":
                        other = index + (away % shape[k] - place) * strides[k]
                        rate = _jump(fields[k], center, k, to * h, h)
                        self.rates[index][other] = (
                            self.rates[index].get(other, 0.0) + rate
                        )
                    elif kinds[k] == "absorbing":
                        self.lost[index] += _jump(fields[k], center, k, to * h / 2, h)

    @_equation("EQ-SDE-GRID-001")
    def _factor(
        self, factor: float, shift: float, fixed: Sequence[bool]
    ) -> DominantFactor:
        """Return the factors of ``shift I - factor L`` with unit rows for fixed cells.

        Raises:
            ArithmeticError: If the matrix is singular.

        References:
            [EQ-SDE-GRID-001]. Rows of the generator add to minus the loss. This sum
            is given separately, because it is the rate of a rare event.

        """
        rows: list[dict[int, float]] = []
        sums = []
        for i, line in enumerate(self.rates):
            if fixed[i]:
                rows.append({})
                sums.append(1.0)
            else:
                rows.append({j: -factor * v for j, v in line.items() if v})
                sums.append(shift + factor * self.lost[i])
        return DominantFactor(rows, sums)

    @_equation("EQ-SDE-GRID-001")
    def _marked(self, region: Region | None) -> list[bool]:
        """Return which cells have their center in a region.

        References:
            [EQ-SDE-GRID-001]. No equation is evaluated.

        """
        if region is None:
            return [False] * self.cells
        return [bool(region(center)) for center in self.centers]

    @_equation("EQ-SDE-GRID-001")
    def _values(
        self, given: Callable[[Vector], float] | Sequence[float]
    ) -> list[float]:
        """Return one number per cell from a function or a sequence.

        Raises:
            ValueError: If the length does not fit.

        References:
            [EQ-SDE-GRID-001]. No equation is evaluated.

        """
        if callable(given):
            return [float(given(center)) for center in self.centers]
        if len(given) != self.cells:
            raise ValueError(f"one value for each of the {self.cells} cells is needed")
        return [float(v) for v in given]

    @_equation("EQ-SDE-GRID-002")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def stationary(self) -> Vector:
        """Return the density of the equilibrium at the centers of the cells.

        Raises:
            ArithmeticError: If the grid has absorbing edges or separate parts.

        Equation:
            [EQ-SDE-GRID-002].

        References:
            [EQ-SDE-GRID-002], [REF-RISKEN-1996].

        """
        if any(self.lost):
            raise ArithmeticError("a process that is absorbed has no equilibrium")
        root = self.cells // 2
        rows = self._ratios(root)
        for _ in range(20):
            # Beside a well with a weight above 1e308 its ratios overflow.
            heavy = [i for i, v in enumerate(rows) if not math.isfinite(v)]
            if not heavy:
                break
            root = heavy[len(heavy) // 2]
            rows = self._ratios(root)
        total = math.fsum(rows) * self.volume if all(map(math.isfinite, rows)) else 0.0
        if not all(v >= 0.0 for v in rows) or not 0.0 < total < math.inf:
            raise ArithmeticError("the grid falls into separate parts")
        return tuple(v / total for v in rows)

    @_equation("EQ-SDE-GRID-002")
    def _ratios(self, root: int) -> list[float]:
        """Return the density of the equilibrium relative to that of one cell.

        Raises:
            ArithmeticError: If some cell never reaches the chosen one, or only with
                a rate below the smallest double.

        References:
            [EQ-SDE-GRID-002]. The balance of all other cells determines it.

        """
        fixed = [i == root for i in range(self.cells)]
        try:
            factor = self._factor(1.0, 0.0, fixed)
        except ArithmeticError:
            raise ArithmeticError("the grid falls into separate parts") from None
        side = [
            0.0 if i == root else self.rates[root].get(i, 0.0)
            for i in range(self.cells)
        ]
        side[root] = 1.0
        rows = factor.solve_transposed(side)
        rows[root] = 1.0
        return rows

    @_equation("EQ-SDE-GRID-002")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    @_source("REF-CHANG-COOPER-1970", where=None, relation="background")
    def evolve(
        self,
        density: Callable[[Vector], float] | Sequence[float],
        duration: float,
        *,
        steps: int = 200,
        second_order: bool = False,
    ) -> Vector:
        """Return the density after some time.

        Args:
            density: The density at the start, as a function or as values at the
                centers. It is scaled to a total of one.
            duration: Length of the time span.
            steps: Number of implicit steps.
            second_order: Use the trapezoidal rule after four implicit steps. It is
                more accurate, but it does not guarantee positive values.

        Raises:
            ValueError: If the density is negative or zero.

        Equation:
            [EQ-SDE-GRID-002].

        References:
            [EQ-SDE-GRID-002], [REF-RISKEN-1996], [REF-CHANG-COOPER-1970].

        """
        p = self._values(density)
        total = math.fsum(p) * self.volume
        if min(p) < 0.0 or not total > 0.0:
            raise ValueError("the density must not be negative and not be zero")
        p = [v / total for v in p]
        return tuple(self._stepped(p, duration, steps, second_order, True))

    @_equation("EQ-SDE-GRID-002")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def expectation(
        self,
        function: Callable[[Vector], float] | Sequence[float],
        duration: float,
        *,
        steps: int = 200,
        second_order: bool = False,
    ) -> Vector:
        """Return ``E[g(X_t) | X_0 = x]`` for the center ``x`` of every cell.

        Absorbed paths count with the value zero.

        Args:
            function: ``g``.
            duration: ``t``.
            steps: Number of implicit steps.
            second_order: Use the trapezoidal rule after four implicit steps.

        Equation:
            [EQ-SDE-GRID-002].

        References:
            [EQ-SDE-GRID-002], [REF-RISKEN-1996]. The backward equation.

        """
        values = self._values(function)
        return tuple(self._stepped(values, duration, steps, second_order, False))

    @_equation("EQ-SDE-GRID-002")
    def _stepped(
        self,
        values: list[float],
        duration: float,
        steps: int,
        second_order: bool,
        forward: bool,
    ) -> list[float]:
        """Advance the forward or the backward equation in time.

        References:
            [EQ-SDE-GRID-002]. ``(1 - h L) u_new = u``, or half of ``L`` on each
            side.

        """
        count = integer_at_least(steps, "steps")
        h = positive_real(duration, "duration") / count
        free = [False] * self.cells
        whole = self._factor(h, 1.0, free)
        half = self._factor(0.5 * h, 1.0, free) if second_order else None
        for k in range(count):
            if half is None:
                values = (
                    whole.solve_transposed(values) if forward else whole.solve(values)
                )
            elif k < 2:
                # Two halves of an implicit step damp a rough start.
                for _ in range(2):
                    values = (
                        half.solve_transposed(values) if forward else half.solve(values)
                    )
            else:
                right = self._applied(values, 0.5 * h, forward)
                values = half.solve_transposed(right) if forward else half.solve(right)
        return values

    @_equation("EQ-SDE-GRID-001")
    def _applied(self, u: Sequence[float], factor: float, forward: bool) -> list[float]:
        """Return ``u + factor L u``, or the same with the transposed matrix.

        References:
            [EQ-SDE-GRID-001]. Gains and losses of every cell are added.

        """
        out = list(u)
        for i, line in enumerate(self.rates):
            leave = math.fsum(line.values()) + self.lost[i]
            out[i] -= factor * leave * u[i]
            for j, v in line.items():
                if forward:
                    out[j] += factor * v * u[i]
                else:
                    out[i] += factor * v * u[j]
        return out

    @_equation("EQ-SDE-GRID-003")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def mean_exit_time(self, target: Region | None = None) -> Vector:
        """Return the mean time to reach a set or to leave the grid.

        Args:
            target: The set; ``None`` for the exit through absorbing edges.

        Returns:
            The mean time from the center of every cell, zero inside the set.

        Raises:
            ArithmeticError: If the process never arrives.

        Equation:
            [EQ-SDE-GRID-003].

        References:
            [EQ-SDE-GRID-003], [REF-RISKEN-1996].

        """
        marked = self._marked(target)
        if not any(marked) and not any(self.lost):
            raise ArithmeticError("the target contains no cell and no edge absorbs")
        try:
            factor = self._factor(1.0, 0.0, marked)
        except ArithmeticError:
            raise ArithmeticError("the process never arrives from some cell") from None
        return tuple(factor.solve([0.0 if m else 1.0 for m in marked]))

    @_equation("EQ-SDE-GRID-003")
    @_source("REF-E-VANDEN-EIJNDEN-2010", where=None, relation="background")
    def committor(self, source: Region, target: Region) -> Vector:
        """Return the probability to reach one set before another.

        Args:
            source: The set ``A``.
            target: The set ``B``.

        Returns:
            The probability of ``B`` before ``A`` from the center of every cell.

        Raises:
            ValueError: If a set is empty or both overlap.

        Equation:
            [EQ-SDE-GRID-003].

        References:
            [EQ-SDE-GRID-003], [REF-E-VANDEN-EIJNDEN-2010].

        """
        first, second = self._marked(source), self._marked(target)
        if not any(first) or not any(second):
            raise ValueError("both sets must contain the center of a cell")
        if any(a and b for a, b in zip(first, second, strict=True)):
            raise ValueError("the sets overlap")
        fixed = [a or b for a, b in zip(first, second, strict=True)]
        factor = self._factor(1.0, 0.0, fixed)
        return tuple(factor.solve([float(b) for b in second]))

    @_equation("EQ-SDE-GRID-003")
    @_source("REF-E-VANDEN-EIJNDEN-2010", where=None, relation="background")
    def transition_rate(self, source: Region, target: Region) -> float:
        """Return the number of transitions from one set to another per time.

        Args:
            source: The set ``A``.
            target: The set ``B``.

        Returns:
            The mean number of passages from ``A`` to ``B`` in equilibrium.

        Equation:
            [EQ-SDE-GRID-003].

        References:
            [EQ-SDE-GRID-003], [REF-E-VANDEN-EIJNDEN-2010]. The flow into ``B`` of
            the paths that come from ``A``.

        """
        density = self.stationary()
        forward = self.committor(source, target)
        backward = self._backward_committor(source, target, density)
        marked = self._marked(target)
        flow = [
            density[i] * backward[i] * v * forward[j]
            for i, line in enumerate(self.rates)
            if not marked[i]
            for j, v in line.items()
            if marked[j]
        ]
        return math.fsum(flow) * self.volume

    @_equation("EQ-SDE-GRID-003")
    def _backward_committor(
        self, source: Region, target: Region, density: Sequence[float]
    ) -> list[float]:
        """Return the probability to have come from one set and not the other.

        References:
            [EQ-SDE-GRID-003]. The committor of the process that runs backwards in
            time.

        """
        first, second = self._marked(source), self._marked(target)
        turned: list[dict[int, float]] = [{} for _ in range(self.cells)]
        for i, line in enumerate(self.rates):
            for j, v in line.items():
                if density[j] > 0.0:
                    turned[j][i] = v * density[i] / density[j]
        fixed = [a or b for a, b in zip(first, second, strict=True)]
        rows = [
            {} if done else {j: -v for j, v in line.items() if v}
            for done, line in zip(fixed, turned, strict=True)
        ]
        factor = DominantFactor(rows, [float(done) for done in fixed])
        return factor.solve([float(a) for a in first])

    @_equation("EQ-SDE-GRID-002")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def relaxation_rate(self, *, tolerance: float = 1e-10) -> float:
        """Return the rate with which the slowest deviation from equilibrium decays.

        Raises:
            ArithmeticError: If the iteration does not converge, for example
                because the slowest deviation oscillates.

        Equation:
            [EQ-SDE-GRID-002].

        References:
            [EQ-SDE-GRID-002], [REF-RISKEN-1996]. Inverse iteration for the
            smallest eigenvalue of ``-L`` next to zero.

        """
        density = self.stationary()
        free = [False] * self.cells
        small = 1e-9 * max(math.fsum(line.values()) for line in self.rates)
        factor = self._factor(1.0, small, free)
        weights = [p * self.volume for p in density]
        u = [math.cos(1.0 + 0.7 * i) + i / self.cells for i in range(self.cells)]
        rate = previous = 0.0
        for _ in range(500):
            mean = math.fsum(w * v for w, v in zip(weights, u, strict=True))
            u = [v - mean for v in u]
            size = math.sqrt(
                math.fsum(w * v * v for w, v in zip(weights, u, strict=True))
            )
            u = [v / size for v in u]
            fresh = factor.solve(u)
            gain = math.fsum(
                w * a * b for w, a, b in zip(weights, u, fresh, strict=True)
            )
            rate = 1.0 / gain - small
            u = fresh
            if rate < 1e-3 * small:
                # A rare exchange between two parts is slower than the shift.
                small = max(1e2 * rate, 1e-6 * small, 1e-290)
                factor = self._factor(1.0, small, free)
                continue
            if abs(rate - previous) <= tolerance * abs(rate):
                return rate
            previous = rate
        raise ArithmeticError("the slowest rate was not found")


@_equation("EQ-SDE-GRID-001")
def _axis_fields(
    process: DiffusionProcess,
) -> list[Callable[[Vector], tuple[float, float]]]:
    """Return, for every axis, ``(b - D_x, D)`` as a function of the state.

    References:
        [EQ-SDE-GRID-001]. ``D`` is half of the squared noise; its derivative
        follows from the recording.

    """
    n, m = process.dimension, process.noises
    fields: list[Callable[[Vector], tuple[float, float]]] = []
    for k in range(n):
        spread = trace_program(
            lambda z, k=k: (
                0.5  # type: ignore[misc]
                * sum(
                    v * v
                    for v in process.coefficients.evaluate([0.0, *z])[
                        n + m * k : n + m * (k + 1)
                    ]
                )
            ),
            n,
        )
        slope = spread.jacobian([k])

        @_equation("EQ-SDE-GRID-001")
        def pair(
            x: Vector, k: int = k, spread: Any = spread, slope: Any = slope
        ) -> tuple[float, float]:
            """Return the effective drift and the diffusion along one axis.

            References:
                [EQ-SDE-GRID-001]. The recorded functions are evaluated.

            """
            drift = float(process.coefficients.evaluate([0.0, *x])[k])
            return drift - float(slope.evaluate(x)[0]), float(spread.evaluate(x)[0])

        fields.append(pair)
    return fields


@_equation("EQ-SDE-GRID-001")
def _coupled(process: DiffusionProcess, x: Vector) -> bool:
    """Return whether the noises of the two states are correlated.

    References:
        [EQ-SDE-GRID-001]. The entry of ``b b'`` off the diagonal.

    """
    a, b = process.noise(0.0, x)
    mixed = math.fsum(p * q for p, q in zip(a, b, strict=True))
    return abs(mixed) > 1e-12 * (
        math.fsum(p * p for p in a) + math.fsum(q * q for q in b)
    )


@_equation("EQ-SDE-GRID-001")
@_source("REF-SCHARFETTER-GUMMEL-1969", where=None, relation="background")
def _jump(
    field: Callable[[Vector], tuple[float, float]],
    center: Vector,
    axis: int,
    move: float,
    cell: float,
) -> float:
    """Return the rate of a jump along one axis.

    Args:
        field: Effective drift and diffusion.
        center: The center of the cell.
        axis: The axis.
        move: Signed distance to the next center or to the edge.
        cell: Size of the cell.

    Equation:
        [EQ-SDE-GRID-001].

    References:
        [EQ-SDE-GRID-001], [REF-SCHARFETTER-GUMMEL-1969]. The exponent and the
        resistance ``1/D`` are integrated by Simpson's rule.

    """
    points = [
        tuple(v + s * move if k == axis else v for k, v in enumerate(center))
        for s in (0.0, 0.5, 1.0)
    ]
    values = [field(x) for x in points]
    size = abs(move)
    if min(d - 1e-14 * abs(b) * size for b, d in values) <= 0.0:
        # Where the noise vanishes, the process follows the drift.
        drift, spread = values[1]
        toward = drift if move > 0.0 else -drift
        return max(toward, 0.0) / cell + spread / (cell * size)
    first, middle, last = values
    w = first[0] / first[1] + 4.0 * middle[0] / middle[1] + last[0] / last[1]
    resistance = (1.0 / first[1] + 4.0 / middle[1] + 1.0 / last[1]) / 6.0
    return _bernoulli(-move * w / 6.0) / (resistance * cell * size)
