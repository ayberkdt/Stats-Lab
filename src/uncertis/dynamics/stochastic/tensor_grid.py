"""Densities and exit times of diffusions with many states.

The generator of a diffusion on a grid is the same as in ``DiffusionGrid``: rates of
jumps between neighbouring cells. Here it is a matrix in train form, so that the number
of states is not limited to two ([EQ-SDE-TEN-001]). Every state couples in its drift to
few others in most models, and then the matrix has small ranks. No probability is lost,
because the entries of every column add to zero before any table is approximated.

Main entry points:
    ``TensorDiffusionGrid``: the matrix with the questions that it answers:
        ``evolve``, ``stationary``, ``expectation``, ``mean_exit_time``, ``committor``,
        ``transition_rate``.
    ``decorrelated``: new coordinates in which constant noise acts on every state
        separately.

Assumptions:
    Coefficients without explicit time, noise that acts on each state separately, and
    densities with moderate ranks for the given order of the states.

Common pitfalls:
    - The errors that are reported refer to the grid. The error of the cells themselves
      falls with the square of their size, for noise that vanishes only with the size.
    - The exact density on the grid is not negative. Its approximation can have small
      negative values, not larger than the error.

References:
    [EQ-SDE-GRID-001], [EQ-SDE-TEN-001], [EQ-SDE-TEN-002], [EQ-SDE-TEN-003],
    [REF-DOLGOV-KHOROMSKIJ-OSELEDETS-2012], [REF-RISKEN-1996],
    [REF-SCHARFETTER-GUMMEL-1969].

"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.stochastic.grid import _axis_fields, _jump
from uncertis.dynamics.stochastic.process import DiffusionProcess
from uncertis.numerics.linalg import cholesky, lu_solve
from uncertis.numerics.tensor import (
    PiecewiseGrid,
    TensorDensity,
    TensorMatrix,
    TensorTrain,
    evolve_linear_train,
    interpolate_tensor,
    solve_tensor_system,
)

__all__ = ["GridDensity", "TensorDiffusionGrid", "decorrelated"]

Vector = tuple[float, ...]
Axis = tuple[float, float, int]
Matrix = tuple[tuple[float, ...], ...]
Region = Sequence[Callable[[float], bool] | None]
Shape = Callable[[Vector], float] | Sequence[Callable[[float], float]] | TensorTrain

_EDGES = ("reflecting", "absorbing", "periodic")
# Tables with at most this number of entries are computed completely.
_COMPLETE = 40_000


@dataclass(frozen=True, slots=True)
class GridDensity:
    """A function on the cells of a grid, with its error.

    Attributes:
        values: The values at the centers of the cells as a train.
        error: Bound or estimate of the error of ``values`` in the Euclidean norm of the
            cells, relative to the solution on the same grid.
        bounded: Whether ``error`` is a bound, up to rounding, and not an estimate.
        converged: Whether the tolerance was reached.
        reason: Why not, or an empty text.

    References:
        [EQ-SDE-TEN-002], [EQ-SDE-TEN-003].

    """

    values: TensorTrain = field(repr=False)
    error: float
    bounded: bool
    converged: bool
    reason: str = ""


@dataclass(frozen=True, slots=True)
class _Term:
    """The jumps along one axis in one direction, or the losses at one edge.

    References:
        [EQ-SDE-TEN-001].

    """

    first: int
    cores: tuple[Any, ...]
    axis: int
    move: int


class TensorDiffusionGrid:
    """The generator of a diffusion on a grid as a matrix in train form.

    Args:
        process: The diffusion.
        axes: For every state the low end, the high end and the number of cells.
        edges: ``"reflecting"``, ``"absorbing"`` or ``"periodic"``, for all states or
            one word per state.
        tolerance: Largest error of the tables of the rates relative to the largest
            rate.

    Attributes:
        generator: The matrix ``L`` of the backward equation.
        forward: Its transposed matrix, for densities.
        growth: Upper bound of the growth of densities in the Euclidean norm.
        bounded: Whether ``growth`` is a bound. It is an estimate from random cells if
            the coefficients of one state depend on too many others for a complete
            table.

    References:
        [EQ-SDE-TEN-001], [EQ-SDE-GRID-001].

    """

    @_equation("EQ-SDE-TEN-001")
    @_source("REF-SCHARFETTER-GUMMEL-1969", where=None, relation="background")
    def __init__(
        self,
        process: DiffusionProcess,
        axes: Sequence[Axis],
        *,
        edges: str | Sequence[str] = "reflecting",
        tolerance: float = 1e-10,
    ) -> None:
        """Compute the rates and put them into a matrix.

        Raises:
            ValueError: If the grid does not fit the process, the noise couples the
                states, the coefficients depend on time, or the rates have too large
                ranks.

        Equation:
            [EQ-SDE-TEN-001].

        References:
            [EQ-SDE-TEN-001], [REF-SCHARFETTER-GUMMEL-1969].

        """
        d = process.dimension
        kinds = [edges] * d if isinstance(edges, str) else list(edges)
        if len(axes) != d or len(kinds) != d:
            raise ValueError("the grid needs one axis and one kind of edge per state")
        if any(kind not in _EDGES for kind in kinds):
            raise ValueError(f"edges must be among {_EDGES}")
        self.axes = tuple(
            (float(a), float(b), integer_at_least(n, "cells", minimum=3))
            for a, b, n in axes
        )
        if any(not a < b for a, b, _ in self.axes):
            raise ValueError("an axis is empty")
        self.edges = tuple(kinds)
        self.steps = tuple((b - a) / n for a, b, n in self.axes)
        self.volume = math.prod(self.steps)
        self.shape = tuple(n for _, _, n in self.axes)
        self.lines = tuple(
            tuple(a + (i + 0.5) * h for i in range(n))
            for (a, _, n), h in zip(self.axes, self.steps, strict=True)
        )
        self._check_noise(process)
        self._fields = _axis_fields(process)
        self._tolerance = tolerance
        self.growth = 0.0
        self.bounded = True
        terms = [term for k in range(d) for term in self._terms(k, _active(process, k))]
        # The rounding is far below the tolerance; totals are kept by every method.
        self.generator = _assembled(terms, self.shape).round(1e-14)
        self.forward = self.generator.transposed()
        self.ones = TensorTrain.from_vectors([[1.0] * n for n in self.shape])

    @property
    @_equation("EQ-SDE-TEN-001")
    def closed(self) -> bool:
        """Return whether no probability can leave the grid.

        References:
            [EQ-SDE-TEN-001]. No equation is evaluated.

        """
        return "absorbing" not in self.edges

    @_equation("EQ-SDE-TEN-001")
    def _check_noise(self, process: DiffusionProcess) -> None:
        """Refuse noise that couples the states.

        References:
            [EQ-SDE-TEN-001]. Random cells are tried.

        """
        rng = random.Random(0)
        for _ in range(20):
            x = tuple(rng.choice(line) for line in self.lines)
            if process.dimension > 1 and _coupled_pairs(process, x):
                raise ValueError(
                    "the noise couples the states; see decorrelated for constant noise"
                )

    @_equation("EQ-SDE-TEN-001")
    @_equation("EQ-SDE-TEN-002")
    def _terms(self, k: int, active: Sequence[int]) -> list[_Term]:
        """Return the jumps along an axis and add its part to the growth.

        References:
            [EQ-SDE-TEN-001], [EQ-SDE-TEN-002].

        """
        h, n = self.steps[k], self.shape[k]
        middle = [0.5 * (a + b) for a, b, _ in self.axes]
        shape = [self.shape[j] for j in active]
        place = list(active).index(k)

        @_equation("EQ-SDE-TEN-001")
        def rate(index: Sequence[int], to: int) -> float:
            """Return the rate of a jump, zero if there is no cell.

            References:
                [EQ-SDE-TEN-001].

            """
            away = index[place] + to
            if not 0 <= away < n and self.edges[k] == "reflecting":
                return 0.0
            x = list(middle)
            for j, i in zip(active, index, strict=True):
                x[j] = self.lines[j][i]
            if not 0 <= away < n and self.edges[k] == "absorbing":
                return _jump(self._fields[k], tuple(x), k, to * h / 2, h)
            return _jump(self._fields[k], tuple(x), k, to * h, h)

        trains, known, changed = [], [], 0.0
        for to in (1, -1):
            if math.prod(shape) <= _COMPLETE:
                table = {
                    index: rate(index, to)
                    for index in itertools.product(*map(range, shape))
                }
                known.append(table)
                cut = _from_entries(table, shape).truncated(self._tolerance)
                # Every entry changes by at most this number.
                changed += cut.error
                trains.append(cut.train)
                continue
            found = interpolate_tensor(
                partial(rate, to=to), shape, tolerance=self._tolerance
            )
            if not found.converged:
                raise ValueError("the rates have too large ranks for a train")
            trains.append(found.train)
        if known:
            up, down = known
            largest = max(self._balance(index, place, up, down, n, k) for index in up)
            self.growth += 0.5 * largest + 2.0 * changed
        else:
            self.growth += 0.5 * self._sampled_balance(rate, shape, place, k)
            self.bounded = False
        return [
            _Term(active[0], self._cores(train, active, k, to), k, to)
            for train, to in zip(trains, (1, -1), strict=True)
        ]

    @_equation("EQ-SDE-TEN-002")
    def _sampled_balance(
        self,
        rate: Callable[[Sequence[int], int], float],
        shape: Sequence[int],
        place: int,
        k: int,
    ) -> float:
        """Return the largest balance of a cell over random cells and the corners.

        References:
            [EQ-SDE-TEN-002]. An estimate for tables that are not known completely.

        """
        rng = random.Random(k)
        cells = [tuple(rng.randrange(n) for n in shape) for _ in range(400)]
        cells += list(itertools.product(*((0, n // 2, n - 1) for n in shape)))
        largest, n = -math.inf, shape[place]
        for index in cells:
            total = -rate(index, 1) - rate(index, -1)
            for to in (1, -1):
                i = index[place] - to
                if 0 <= i < n or self.edges[k] == "periodic":
                    other = (*index[:place], i % n, *index[place + 1 :])
                    total += rate(other, to)
            largest = max(largest, total)
        return largest

    @_equation("EQ-SDE-TEN-002")
    def _balance(
        self,
        index: tuple[int, ...],
        place: int,
        up: dict[tuple[int, ...], float],
        down: dict[tuple[int, ...], float],
        n: int,
        k: int,
    ) -> float:
        """Return the rates into a cell minus those out of it, along one axis.

        References:
            [EQ-SDE-TEN-002].

        """
        total = -up[index] - down[index]
        for table, to in ((up, 1), (down, -1)):
            i = index[place] - to
            if 0 <= i < n or self.edges[k] == "periodic":
                total += table[(*index[:place], i % n, *index[place + 1 :])]
        return total

    @_equation("EQ-SDE-TEN-001")
    def _cores(
        self, train: TensorTrain, active: Sequence[int], k: int, to: int
    ) -> tuple[Any, ...]:
        """Return the jumps in one direction as the cores of a matrix.

        A core is a list of the entries ``(row, column, block)``.

        References:
            [EQ-SDE-TEN-001]. Every row adds to zero, or to minus the loss at an edge.

        """
        found: list[list[tuple[int, int, Any]]] = []
        own = iter(train.cores)
        size = 1
        for j in range(active[0], active[-1] + 1):
            if j not in active:
                unit = [[float(a == b) for b in range(size)] for a in range(size)]
                found.append([(i, i, unit) for i in range(self.shape[j])])
                continue
            core = next(own)
            size = len(core[0][0])
            if j != k:
                found.append([(i, i, block) for i, block in enumerate(core)])
                continue
            entries: list[tuple[int, int, Any]] = []
            n = self.shape[k]
            for i, block in enumerate(core):
                entries.append((i, i, [[-v for v in row] for row in block]))
                away = i + to
                if 0 <= away < n or self.edges[k] == "periodic":
                    entries.append((i, away % n, block))
            found.append(entries)
        return tuple(found)

    @_equation("EQ-SDE-TEN-002")
    def density(self, shape: Shape) -> TensorTrain:
        """Return a density on the cells whose total is one.

        Args:
            shape: A function of all states, one function per state for a product, or
                a train of values at the centers.

        Raises:
            ValueError: If the shape does not fit, the total is not positive or the
                function has too large ranks.

        References:
            [EQ-SDE-TEN-002]. The values are scaled.

        """
        table = self._table(shape)
        total = self.ones.inner(table) * self.volume
        if not (total > 0.0 and math.isfinite(total)):
            raise ValueError("the total of a density must be positive")
        return table.scaled(1.0 / total)

    @_equation("EQ-SDE-TEN-002")
    def _table(self, shape: Shape) -> TensorTrain:
        """Return a function on the cells as a train.

        References:
            [EQ-SDE-TEN-002]. No equation of its own is evaluated.

        """
        if isinstance(shape, TensorTrain):
            if shape.shape != self.shape:
                raise ValueError("the train does not fit the grid")
            return shape
        if callable(shape):
            function = shape
            found = interpolate_tensor(
                lambda index: function(
                    tuple(x[i] for x, i in zip(self.lines, index, strict=True))
                ),
                self.shape,
                tolerance=self._tolerance,
                starts=[tuple(n // 2 for n in self.shape)],
            )
            if not found.converged:
                raise ValueError("the function has too large ranks for a train")
            return found.train
        parts = list(shape)
        if len(parts) != len(self.shape):
            raise ValueError("one function per state is needed")
        return TensorTrain.from_vectors(
            [
                [float(f(x)) for x in line]
                for f, line in zip(parts, self.lines, strict=True)
            ]
        )

    @_equation("EQ-SDE-TEN-002")
    def total(self, density: TensorTrain) -> float:
        """Return the probability on the grid.

        References:
            [EQ-SDE-TEN-002].

        """
        return self.ones.inner(density) * self.volume

    @_equation("EQ-SDE-TEN-002")
    def moments(self, density: TensorTrain) -> tuple[Vector, Matrix]:
        """Return the mean values and the covariance matrix of a density.

        Equation:
            [EQ-SDE-TEN-002].

        References:
            [EQ-SDE-TEN-002]. Sums over the centers of the cells.

        """
        d, whole = len(self.shape), self.total(density)

        @_equation("EQ-SDE-TEN-002")
        def average(weights: dict[int, Vector]) -> float:
            """Return a mean value of a product of functions of single states.

            References:
                [EQ-SDE-TEN-002].

            """
            vectors = [weights.get(k, (1.0,) * n) for k, n in enumerate(self.shape)]
            return density.contracted(vectors) * self.volume / whole

        means = tuple(average({k: self.lines[k]}) for k in range(d))
        centred = [
            tuple(x - m for x in line)
            for line, m in zip(self.lines, means, strict=True)
        ]
        rows = []
        for i in range(d):
            row = []
            for j in range(d):
                if i == j:
                    row.append(average({i: tuple(v * v for v in centred[i])}))
                else:
                    row.append(average({i: centred[i], j: centred[j]}))
            rows.append(tuple(row))
        return means, tuple(rows)

    @_equation("EQ-SDE-TEN-002")
    @_equation("EQ-TEN-DYN-001")
    @_source("REF-DOLGOV-KHOROMSKIJ-OSELEDETS-2012", where=None, relation="background")
    def evolve(
        self,
        density: Shape,
        times: Sequence[float],
        *,
        tolerance: float = 1e-6,
        max_rank: int | None = None,
    ) -> tuple[GridDensity, ...]:
        """Return the density at increasing times.

        Args:
            density: The density at the first time, scaled to the total one.
            times: Increasing times.
            tolerance: Largest error relative to the norm of the start, before the
                growth.
            max_rank: Largest rank, or ``None``.

        Returns:
            One density for every time that was reached, the start included. If the
            tolerance cannot be kept the last one has ``converged=False``.

        Raises:
            ValueError: If the times do not increase or the density does not fit.

        Equation:
            [EQ-SDE-TEN-002].

        References:
            [EQ-SDE-TEN-002], [EQ-TEN-DYN-001],
            [REF-DOLGOV-KHOROMSKIJ-OSELEDETS-2012].

        """
        found = evolve_linear_train(
            self.forward,
            self.density(density),
            times,
            growth=self.growth,
            tolerance=tolerance,
            max_rank=max_rank,
            conserved=(self.ones,) if self.closed else (),
        )
        return tuple(
            GridDensity(
                values=state,
                error=error,
                bounded=self.bounded,
                converged=found.completed or k < len(found.states) - 1,
                reason="" if k < len(found.states) - 1 else found.reason,
            )
            for k, (state, error) in enumerate(
                zip(found.states, found.errors, strict=True)
            )
        )

    @_equation("EQ-SDE-TEN-002")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def expectation(
        self,
        function: Shape,
        duration: float,
        *,
        tolerance: float = 1e-6,
        max_rank: int | None = None,
    ) -> GridDensity:
        """Return ``E[g(X_t) | X_0 = x]`` for the center ``x`` of every cell.

        Args:
            function: ``g``. Absorbed paths count with the value zero.
            duration: ``t``.
            tolerance: Largest error relative to the norm of ``g``, before the growth.
            max_rank: Largest rank, or ``None``.

        Equation:
            [EQ-SDE-TEN-002].

        References:
            [EQ-SDE-TEN-002], [REF-RISKEN-1996]. The backward equation.

        """
        found = evolve_linear_train(
            self.generator,
            self._table(function),
            (0.0, duration),
            growth=self.growth,
            tolerance=tolerance,
            max_rank=max_rank,
        )
        return GridDensity(
            values=found.states[-1],
            error=found.errors[-1],
            bounded=self.bounded,
            converged=found.completed,
            reason=found.reason,
        )

    @_equation("EQ-SDE-TEN-003")
    @_source("REF-RISKEN-1996", where=None, relation="background")
    def stationary(
        self,
        start: Shape | None = None,
        *,
        tolerance: float = 1e-7,
        max_rank: int | None = None,
        max_steps: int = 30,
    ) -> GridDensity:
        """Return the density that does not change with time.

        Args:
            start: A first guess. The default is a product of bells in the middle.
            tolerance: Largest norm of ``L'p`` relative to the largest rate times ``p``.
            max_rank: Largest rank, or ``None``.
            max_steps: Largest number of steps.

        Returns:
            The density. ``error`` is the relative norm of ``L'p``, which is not an
            error of ``p``: that one is larger by the ratio of the largest and the
            smallest rate of relaxation.

        Raises:
            ValueError: If probability can leave the grid.

        Equation:
            [EQ-SDE-TEN-003].

        References:
            [EQ-SDE-TEN-003], [REF-RISKEN-1996]. Implicit steps of growing size.

        """
        if not self.closed:
            raise ValueError("with absorbing edges nothing stays on the grid")
        if start is None:
            start = [
                lambda x, a=a, b=b: math.exp(
                    -0.5 * ((2 * x - a - b) / (0.5 * (b - a))) ** 2
                )
                for a, b, _ in self.axes
            ]
        state = self.density(start)
        size = self.forward.norm_bounds(0)[1]
        unit = TensorMatrix.identity(self.shape)
        h, reason, left = 10.0 / size, "", math.inf
        for _ in range(max_steps):
            left = self.forward.apply(state, 1e-3).norm / (size * state.norm)
            if left <= tolerance:
                break
            found = solve_tensor_system(
                unit - self.forward.scaled(h),
                state,
                tolerance=max(1e-13, 0.1 * tolerance),
                structure="coercive",
                start=state,
                max_rank=max_rank,
            )
            fresh = self.density(found.solution.round(0.01 * tolerance))
            after = self.forward.apply(fresh, 1e-3).norm / (size * fresh.norm)
            if after >= left:
                reason = f"the steps do not help any more: {found.reason}"
                break
            state, h = fresh, min(10.0 * h, 1e5 / size)
        else:
            reason = "the number of steps is at its limit"
        return GridDensity(
            values=state,
            error=left,
            bounded=False,
            converged=left <= tolerance,
            reason="" if left <= tolerance else reason,
        )

    @_equation("EQ-SDE-TEN-003")
    def _indicator(self, region: Region) -> TensorTrain:
        """Return the table that is one in a product of sets and zero elsewhere.

        Raises:
            ValueError: If the set is empty or has the wrong number of parts.

        References:
            [EQ-SDE-TEN-003]. No equation of its own is evaluated.

        """
        parts = list(region)
        if len(parts) != len(self.shape):
            raise ValueError("a region needs one condition or None per state")
        vectors = [
            [1.0 if part is None or part(x) else 0.0 for x in line]
            for part, line in zip(parts, self.lines, strict=True)
        ]
        if any(max(v) == 0.0 for v in vectors):
            raise ValueError("a region contains no cell")
        return TensorTrain.from_vectors(vectors)

    @_equation("EQ-SDE-TEN-003")
    def _outside(self, chosen: TensorTrain) -> tuple[TensorMatrix, TensorTrain]:
        """Return ``L`` with fixed values on a set, and the table of the other cells.

        References:
            [EQ-SDE-TEN-003]. ``(1 - P) L (1 - P) - P`` with the projection ``P``.

        """
        others = self.ones - chosen
        away = TensorMatrix.diagonal(others)
        inner = (away @ (self.generator @ away)).round(1e-14)
        return inner - TensorMatrix.diagonal(chosen), others

    @_equation("EQ-SDE-TEN-003")
    @_equation("EQ-SDE-GRID-003")
    def mean_exit_time(
        self,
        target: Region | None = None,
        *,
        tolerance: float = 1e-6,
        max_rank: int | None = None,
    ) -> GridDensity:
        """Return the mean time until a target is reached, for every cell as start.

        Args:
            target: A product of sets of single states, one condition or ``None`` per
                state. Without it the target is the outside of the grid.
            tolerance: Tolerance of the linear system.
            max_rank: Largest rank, or ``None``.

        Raises:
            ValueError: If there is no way out, or the target does not fit.

        Equation:
            [EQ-SDE-TEN-003].

        References:
            [EQ-SDE-TEN-003], [EQ-SDE-GRID-003]. ``L T = -1`` outside of the target.

        """
        if target is None:
            if self.closed:
                raise ValueError("without a target one edge must be absorbing")
            matrix, right = self.generator, self.ones
        else:
            matrix, right = self._outside(self._indicator(target))
        return self._solved(matrix.scaled(-1.0), right, tolerance, max_rank)

    @_equation("EQ-SDE-TEN-003")
    @_source("REF-E-VANDEN-EIJNDEN-2010", where=None, relation="background")
    def committor(
        self,
        source: Region,
        target: Region,
        *,
        tolerance: float = 1e-6,
        max_rank: int | None = None,
    ) -> GridDensity:
        """Return the probability to reach the target before the source.

        Args:
            source: A product of sets of single states.
            target: Another one without common cells.
            tolerance: Tolerance of the linear system.
            max_rank: Largest rank, or ``None``.

        Raises:
            ValueError: If the sets overlap or do not fit.

        Equation:
            [EQ-SDE-TEN-003].

        References:
            [EQ-SDE-TEN-003], [REF-E-VANDEN-EIJNDEN-2010]. ``L q = 0`` between the sets.

        """
        a, b = self._indicator(source), self._indicator(target)
        if a.product(b).norm > 0.0:
            raise ValueError("the source and the target overlap")
        matrix, others = self._outside((a + b).round(1e-15))
        drive = others.product(self.generator.apply(b, 1e-15).train).round(1e-15)
        found = self._solved(matrix.scaled(-1.0), drive, tolerance, max_rank)
        return GridDensity(
            values=(found.values + b).round(1e-14),
            error=found.error,
            bounded=False,
            converged=found.converged,
            reason=found.reason,
        )

    @_equation("EQ-SDE-TEN-003")
    @_source("REF-E-VANDEN-EIJNDEN-2010", where=None, relation="background")
    def transition_rate(
        self, stationary: TensorTrain, committor: TensorTrain, source: Region
    ) -> float:
        """Return how often per unit of time the process goes from source to target.

        Args:
            stationary: The stationary density.
            committor: The result of :meth:`committor` for the source and the target.
            source: The source.

        Equation:
            [EQ-SDE-TEN-003].

        References:
            [EQ-SDE-TEN-003], [REF-E-VANDEN-EIJNDEN-2010]. The flux of paths out of the
            source that reach the target before they return.

        """
        start = self._indicator(source).product(stationary)
        moved = self.generator.apply(committor, 1e-15).train
        return start.inner(moved) * self.volume

    @_equation("EQ-SDE-TEN-003")
    def _solved(
        self,
        matrix: TensorMatrix,
        right: TensorTrain,
        tolerance: float,
        max_rank: int | None,
    ) -> GridDensity:
        """Return the solution of a system with the backward matrix.

        References:
            [EQ-SDE-TEN-003]. If the first method stops, the normal equations are used
            for the small systems.

        """
        found = solve_tensor_system(
            matrix, right, tolerance=tolerance, structure="coercive", max_rank=max_rank
        )
        if not found.converged and max(matrix.ranks, default=1) <= 20:
            fresh = solve_tensor_system(
                matrix,
                right,
                tolerance=tolerance,
                structure="general",
                start=found.solution,
                max_rank=max_rank,
            )
            found = min(found, fresh, key=lambda result: result.residual)
        return GridDensity(
            values=found.solution,
            error=found.residual,
            bounded=False,
            converged=found.converged,
            reason=found.reason,
        )

    @_equation("EQ-SDE-TEN-001")
    def value(self, table: TensorTrain, x: Sequence[float]) -> float:
        """Return the value of the cell that contains a point.

        Raises:
            ValueError: If the point is outside of the grid.

        References:
            [EQ-SDE-TEN-001]. No equation is evaluated.

        """
        index = []
        for v, (a, b, n), h in zip(x, self.axes, self.steps, strict=True):
            if not a <= v <= b:
                raise ValueError(f"{v} is outside of the grid")
            index.append(min(n - 1, int((v - a) / h)))
        return table[tuple(index)]

    @_equation("EQ-TEN-PDF-003")
    def as_density(
        self, density: TensorTrain, *, tolerance: float = 1e-6
    ) -> TensorDensity:
        """Return a density with exact margins and samples, constant on every cell.

        Args:
            density: Values at the centers. Negative ones are replaced by zero.
            tolerance: Largest error of the root relative to its largest value.

        Raises:
            ValueError: If the root has too large ranks.

        References:
            [EQ-TEN-PDF-003]. The root of the values is interpolated.

        """
        found = interpolate_tensor(
            lambda index: math.sqrt(max(0.0, density[index])),
            self.shape,
            tolerance=tolerance,
            starts=[tuple(n // 2 for n in self.shape)],
        )
        if not found.converged:
            raise ValueError("the root of the density has too large ranks")
        grids = [PiecewiseGrid.uniform(a, b, n, 1) for a, b, n in self.axes]
        return TensorDensity(found.train, grids)


@_equation("EQ-SDE-TEN-001")
def _active(process: DiffusionProcess, k: int) -> list[int]:
    """Return the states that the coefficients of one state depend on, and itself.

    Raises:
        ValueError: If the coefficients depend on time.

    References:
        [EQ-SDE-TEN-001]. Read from the recording.

    """
    n, m = process.dimension, process.noises
    program = process.coefficients
    chosen = [program.outputs[k], *program.outputs[n + m * k : n + m * (k + 1)]]
    graph = program.graph
    places = {
        int(graph.data[node])
        for node in graph.live(chosen)
        if graph.names[node] == "input"
    }
    if 0 in places:
        raise ValueError("the coefficients must not depend on time")
    return sorted({k, *(p - 1 for p in places)})


@_equation("EQ-SDE-TEN-001")
def _coupled_pairs(process: DiffusionProcess, x: Vector) -> bool:
    """Return whether any two states have correlated noise.

    References:
        [EQ-SDE-TEN-001]. The entries of ``b b'`` off the diagonal.

    """
    rows = process.noise(0.0, x)
    sizes = [math.fsum(v * v for v in row) for row in rows]
    for i, j in itertools.combinations(range(len(rows)), 2):
        mixed = math.fsum(p * q for p, q in zip(rows[i], rows[j], strict=True))
        if abs(mixed) > 1e-12 * (sizes[i] + sizes[j]):
            return True
    return False


@_equation("EQ-TEN-TT-001")
def _from_entries(
    known: dict[tuple[int, ...], float], shape: Sequence[int]
) -> TensorTrain:
    """Return a complete table as a train.

    References:
        [EQ-TEN-TT-001].

    """

    @_equation("EQ-TEN-TT-001")
    def nested(front: tuple[int, ...]) -> Any:
        """Return the part of the table behind some indices.

        References:
            [EQ-TEN-TT-001]. No equation is evaluated.

        """
        if len(front) == len(shape):
            return known[front]
        return [nested((*front, i)) for i in range(shape[len(front)])]

    return TensorTrain.from_array(nested(()), tolerance=1e-15)


@_equation("EQ-SDE-TEN-001")
@_equation("EQ-TEN-MPO-001")
def _assembled(terms: Sequence[_Term], shape: Sequence[int]) -> TensorMatrix:
    """Return the sum of matrices that act on few neighbouring indices each.

    At every bond there is one row for the terms that have not started, one for those
    that are complete, and the rows of the terms in between.

    References:
        [EQ-SDE-TEN-001], [EQ-TEN-MPO-001].

    """
    d = len(shape)
    # Positions of the open terms at the bond behind every index.
    places: list[dict[int, int]] = []
    sizes = []
    for bond in range(d - 1):
        position, size = {}, 1
        for t, term in enumerate(terms):
            if term.first <= bond < term.first + len(term.cores) - 1:
                position[t] = size
                size += len(term.cores[bond - term.first][0][2][0])
        places.append(position)
        sizes.append(size + 1)
    cores = []
    for j, n in enumerate(shape):
        rows = 1 if j == 0 else sizes[j - 1]
        columns = 1 if j == d - 1 else sizes[j]
        core = [
            [[[0.0] * columns for _ in range(rows)] for _ in range(n)] for _ in range(n)
        ]
        # Row or column zero: complete; the last one: not started.
        for i in range(n):
            if j > 0:
                core[i][i][0][0] += 1.0
            if j < d - 1:
                core[i][i][rows - 1][columns - 1] += 1.0
        for t, term in enumerate(terms):
            k = j - term.first
            if not 0 <= k < len(term.cores):
                continue
            top = rows - 1 if k == 0 else places[j - 1][t]
            left = 0 if k == len(term.cores) - 1 else places[j][t]
            for i, to, block in term.cores[k]:
                for a, row in enumerate(block):
                    for b, v in enumerate(row):
                        core[i][to][top + a][left + b] += v
        cores.append(core)
    return TensorMatrix(cores)


@_equation("EQ-SDE-TEN-001")
def decorrelated(process: DiffusionProcess) -> tuple[DiffusionProcess, Matrix]:
    """Return a process in coordinates with independent unit noise, for constant noise.

    Args:
        process: A diffusion whose noise does not depend on the state.

    Returns:
        The process ``Y`` with ``X = S Y`` and the matrix ``S``. A density of ``Y``
        divided by the determinant of ``S`` is that of ``X`` at ``S y``.

    Raises:
        ValueError: If the noise depends on the state or acts in too few directions.

    Equation:
        [EQ-SDE-TEN-001].

    References:
        [EQ-SDE-TEN-001]. ``S S' = b b'`` by the factorization of Cholesky.

    """
    n, m = process.dimension, process.noises
    program = process.coefficients
    if any(
        program.graph.names[node] == "input"
        for node in program.graph.live(program.outputs[n:])
    ):
        raise ValueError("the noise must be constant")
    noise = process.noise(0.0, [0.0] * n)
    square = tuple(
        tuple(math.fsum(p * q for p, q in zip(a, b, strict=True)) for b in noise)
        for a in noise
    )
    factor = cholesky(square)
    columns = [
        lu_solve(factor, tuple(float(i == j) for i in range(n))) for j in range(n)
    ]
    inverse = [[columns[j][i] for j in range(n)] for i in range(n)]
    fresh = [
        [math.fsum(inverse[i][k] * noise[k][j] for k in range(n)) for j in range(m)]
        for i in range(n)
    ]

    @_equation("EQ-SDE-TEN-001")
    def drift(t: Any, y: Sequence[Any]) -> list[Any]:
        """Return the drift in the new coordinates.

        References:
            [EQ-SDE-TEN-001]. ``S^(-1) a(S y)``.

        """
        x = [sum(factor[i][k] * y[k] for k in range(i + 1)) for i in range(n)]
        a = program.evaluate([t, *x])[:n]
        return [sum(inverse[i][k] * a[k] for k in range(i + 1)) for i in range(n)]

    return DiffusionProcess(drift, lambda t, y: fresh, n), factor
