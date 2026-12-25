"""Probability densities with many variables as squares of function trains.

An approximation of a density need not be a density: it can be negative, and its
integral need not be one. The square of an approximation of the root is never negative,
and with orthonormal cores its integral over any variables behind a given one is known
without any quadrature ([EQ-TEN-PDF-003]). A small constant part is added, so that no
place is left without probability. The result has exact margins, exact conditional laws
and independent samples ([EQ-TEN-PDF-004]).

Main entry points:
    ``TensorDensity``: density, margins, conditional laws, moments and samples.

Assumptions:
    The variables lie in a box.

Common pitfalls:
    - The order of the variables decides about the ranks. Neighbours should be the
      variables that depend on each other most.

References:
    [EQ-TEN-PDF-003], [EQ-TEN-PDF-004], [EQ-TEN-PDF-006], [REF-DOLGOV-ETAL-2020],
    [REF-CUI-DOLGOV-2022].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number, seeded_generator
from uncertis.numerics.linalg import householder_qr
from uncertis.numerics.tensor._kernels import NumPyKernels, active_kernels
from uncertis.numerics.tensor._sweeps import Working
from uncertis.numerics.tensor.piecewise import (
    PiecewiseGrid,
    PiecewiseLaw,
    choose_part,
    local_rule,
    primitive,
    solve_primitive,
)
from uncertis.numerics.tensor.train import TensorTrain

__all__ = ["TensorDensity"]

Vector = tuple[float, ...]
Rows = list[list[float]]


class _Core:
    """The values of a core at the points of a grid, one line for every left index.

    A line holds the numbers for (point, summed index, right index).

    References:
        [EQ-TEN-PDF-003].

    """

    __slots__ = ("after", "hidden", "lines", "points")

    @_equation("EQ-TEN-PDF-003")
    def __init__(self, lines: Rows, points: int, hidden: int, after: int) -> None:
        """Store the numbers.

        References:
            [EQ-TEN-PDF-003]. No equation is evaluated.

        """
        self.lines, self.points = lines, points
        self.hidden, self.after = hidden, after


class TensorDensity:
    """A probability density on a box: a square of a train plus a constant.

    Attributes:
        grids: The parts and points of every variable.
        floor: The share of the uniform law.
        log_mass: The logarithm of the integral of the square before it was
            normalized, relative to the volume of the box.

    References:
        [EQ-TEN-PDF-003], [EQ-TEN-PDF-004].

    """

    __slots__ = ("_cores", "_log_volume", "floor", "grids", "log_mass")

    @_equation("EQ-TEN-PDF-003")
    @_source("REF-CUI-DOLGOV-2022", where=None, relation="background")
    def __init__(
        self,
        root: TensorTrain,
        grids: Sequence[PiecewiseGrid],
        *,
        floor: float = 0.0,
        summed: Sequence[int] | None = None,
    ) -> None:
        """Normalize the square of a function given at the points of the grids.

        Args:
            root: The function ``g``. The density is proportional to ``g^2``.
            grids: One grid per variable.
            floor: Share of the uniform law on the box, from zero to below one.
            summed: For every variable the length of an additional index. The index
                of the train is then ``point * length + additional``, and the squares
                are summed over the additional ones.

        Raises:
            ValueError: If the shapes do not fit, ``floor`` is out of range, or the
                function is zero.

        Equation:
            [EQ-TEN-PDF-003].

        References:
            [EQ-TEN-PDF-003], [REF-CUI-DOLGOV-2022].

        """
        lengths = list(summed) if summed is not None else [1] * len(grids)
        shape = tuple(len(g.nodes) * h for g, h in zip(grids, lengths, strict=False))
        if len(lengths) != len(grids) or root.shape != shape:
            raise ValueError("the train does not fit the grids")
        if not 0.0 <= floor < 1.0:
            raise ValueError("floor must be at least 0 and below 1")
        kernels = active_kernels()
        work = Working.of(kernels, root.cores)
        roots = [[math.sqrt(w) for w in g.weights] for g in grids]
        for k, (own, h) in enumerate(zip(roots, lengths, strict=True)):
            factors = [r for r in own for _ in range(h * work.ranks[k + 1])]
            work.cores[k] = kernels.times_columns(work.cores[k], factors)
        work.orthogonal_rows()
        size = kernels.norm(work.cores[0])
        if not (size > 0.0 and math.isfinite(size)):
            raise ValueError("the square of the function has no positive integral")
        work.cores[0] = kernels.scaled(work.cores[0], 1.0 / size)
        cores = []
        for k, (own, h) in enumerate(zip(roots, lengths, strict=True)):
            before, after = work.ranks[k], work.ranks[k + 1]
            factors = [1.0 / r for r in own for _ in range(h * after)]
            numbers = kernels.numbers(
                kernels.times_columns(kernels.folded(work.cores[k], before), factors)
            )
            width = len(factors)
            lines = [numbers[a * width : (a + 1) * width] for a in range(before)]
            cores.append(_Core(lines, len(own), h, after))
        self._cores = tuple(cores)
        self.grids = tuple(grids)
        self.floor = float(floor)
        self.log_mass = 2.0 * (math.log(size) + work.exponent * math.log(2.0))
        self._log_volume = math.fsum(
            math.log(g.breaks[-1] - g.breaks[0]) for g in self.grids
        )

    @property
    @_equation("EQ-TEN-PDF-003")
    def dimension(self) -> int:
        """Return the number of variables.

        References:
            [EQ-TEN-PDF-003]. No equation is evaluated.

        """
        return len(self.grids)

    @property
    @_equation("EQ-TEN-PDF-003")
    def ranks(self) -> tuple[int, ...]:
        """Return the ranks of the root.

        References:
            [EQ-TEN-PDF-003]. No equation is evaluated.

        """
        return tuple(core.after for core in self._cores[:-1])

    @property
    @_equation("EQ-TEN-PDF-003")
    def ranges(self) -> tuple[tuple[float, float], ...]:
        """Return the box.

        References:
            [EQ-TEN-PDF-003]. No equation is evaluated.

        """
        return tuple((g.breaks[0], g.breaks[-1]) for g in self.grids)

    @_equation("EQ-TEN-PDF-004")
    def _table(self, k: int, state: Rows) -> Rows:
        """Return ``state G_k`` at all points of a variable.

        References:
            [EQ-TEN-PDF-004]. One line for every line of the state.

        """
        lines = self._cores[k].lines
        found = []
        for row in state:
            total = [0.0] * len(lines[0])
            for value, line in zip(row, lines, strict=True):
                if value != 0.0:
                    total = [t + value * v for t, v in zip(total, line, strict=True)]
            found.append(total)
        return found

    @_equation("EQ-TEN-PDF-003")
    def _moved(self, k: int, state: Rows, x: float) -> Rows:
        """Return ``state G_k(x)``.

        References:
            [EQ-TEN-PDF-003]. The polynomial through the points of one part.

        """
        core, grid = self._cores[k], self.grids[k]
        part, position = grid.place(x)
        basis = local_rule(grid.order).basis(position)
        width = core.hidden * core.after
        begin = part * grid.order * width
        mixed = []
        for line in core.lines:
            total = [0.0] * width
            for j, weight in enumerate(basis):
                if weight != 0.0:
                    own = line[begin + j * width : begin + (j + 1) * width]
                    total = [t + weight * v for t, v in zip(total, own, strict=True)]
            mixed.append(total)
        found = []
        for row in state:
            total = [0.0] * width
            for value, line in zip(row, mixed, strict=True):
                total = [t + value * v for t, v in zip(total, line, strict=True)]
            found.append(total)
        return _shortened(_split(found, core.after), core.after)

    @_equation("EQ-TEN-PDF-003")
    def log_density(self, x: Sequence[float]) -> float:
        """Return the logarithm of the density.

        Args:
            x: One value per variable.

        Returns:
            The logarithm; minus infinity outside of the box.

        Raises:
            ValueError: If the number of values is wrong.

        Equation:
            [EQ-TEN-PDF-003].

        References:
            [EQ-TEN-PDF-003].

        """
        if len(x) != self.dimension:
            raise ValueError(f"a point needs {self.dimension} values")
        for given in x:
            known_number(given, "x")
        if any(
            not low <= v <= high for v, (low, high) in zip(x, self.ranges, strict=True)
        ):
            return -math.inf
        state = [[1.0]]
        for k, value in enumerate(x):
            state = self._moved(k, state, value)
        square = math.fsum(v * v for row in state for v in row)
        value = (1.0 - self.floor) * square + self.floor
        return (math.log(value) if value > 0.0 else -math.inf) - self._log_volume

    @_equation("EQ-TEN-PDF-003")
    def density(self, x: Sequence[float]) -> float:
        """Return the density.

        References:
            [EQ-TEN-PDF-003].

        """
        return math.exp(self.log_density(x))

    @_equation("EQ-TEN-PDF-004")
    def _masses(self, k: int, table: Rows) -> list[float]:
        """Return the mass of every part of a variable.

        References:
            [EQ-TEN-PDF-004]. The Gauss rule is exact for the square.

        """
        grid, width = self.grids[k], len(table[0]) // self._cores[k].points
        found, i = [], 0
        for _ in range(grid.parts):
            terms = []
            for _ in range(grid.order):
                square = 0.0
                for row in table:
                    square += sum(v * v for v in row[i * width : (i + 1) * width])
                level = (1.0 - self.floor) * square + self.floor
                terms.append(grid.weights[i] * level)
                i += 1
            found.append(math.fsum(terms))
        return found

    @_equation("EQ-TEN-PDF-002")
    @_equation("EQ-TEN-PDF-004")
    def _profile(self, k: int, table: Rows, part: int) -> list[float]:
        """Return the values of a conditional density at the fine points of a part.

        References:
            [EQ-TEN-PDF-002], [EQ-TEN-PDF-004].

        """
        grid, width = self.grids[k], len(table[0]) // self._cores[k].points
        begin = part * grid.order * width
        columns = [
            [row[begin + j * width + s] for j in range(grid.order)]
            for row in table
            for s in range(width)
        ]
        found = []
        for weights in local_rule(grid.order).expand:
            square = 0.0
            for own in columns:
                square += sum(w * v for w, v in zip(weights, own, strict=True)) ** 2
            found.append((1.0 - self.floor) * square + self.floor)
        return found

    @_equation("EQ-TEN-PDF-004")
    @_source("REF-DOLGOV-ETAL-2020", where=None, relation="background")
    def from_unit(self, u: Sequence[float]) -> Vector:
        """Return the point that belongs to independent uniform numbers.

        The first variable follows its margin, every other one its law given the
        variables before it.

        Args:
            u: One number from zero to one per variable.

        Returns:
            The point.

        Raises:
            ValueError: If a number is out of range.

        Equation:
            [EQ-TEN-PDF-004].

        References:
            [EQ-TEN-PDF-004], [REF-DOLGOV-ETAL-2020].

        """
        if len(u) != self.dimension or any(not 0.0 <= v <= 1.0 for v in u):
            raise ValueError(f"{self.dimension} numbers between 0 and 1 are needed")
        state, found = [[1.0]], []
        for k, target in enumerate(u):
            table = self._table(k, state)
            part, share = choose_part(self._masses(k, table), target)
            rule = local_rule(self.grids[k].order)
            coefficients = rule.coefficients(self._profile(k, table, part))
            place = solve_primitive(coefficients, share * coefficients[0])
            x = self.grids[k].point(part, place)
            found.append(x)
            state = self._moved(k, state, x)
        return tuple(found)

    @_equation("EQ-TEN-PDF-004")
    @_source("REF-ROSENBLATT-1952", where=None, relation="background")
    def to_unit(self, x: Sequence[float]) -> Vector:
        """Return the uniform numbers that belong to a point.

        Raises:
            ValueError: If the point is outside of the box or in a place without
                probability.

        Equation:
            [EQ-TEN-PDF-004].

        References:
            [EQ-TEN-PDF-004], [REF-ROSENBLATT-1952].

        """
        if len(x) != self.dimension:
            raise ValueError(f"a point needs {self.dimension} values")
        state, found = [[1.0]], []
        for k, value in enumerate(x):
            part, position = self.grids[k].place(value)
            table = self._table(k, state)
            masses = self._masses(k, table)
            total = math.fsum(masses)
            if total <= 0.0:
                raise ValueError("the density is zero at this point")
            rule = local_rule(self.grids[k].order)
            coefficients = rule.coefficients(self._profile(k, table, part))
            area, _ = primitive(coefficients, position)
            inside = area / coefficients[0] if coefficients[0] > 0.0 else 0.0
            below = math.fsum(masses[:part]) + masses[part] * inside
            found.append(min(1.0, max(0.0, below / total)))
            state = self._moved(k, state, value)
        return tuple(found)

    @_equation("EQ-TEN-PDF-004")
    def mapped(
        self, points: Sequence[Sequence[float]]
    ) -> tuple[tuple[Vector, ...], Vector]:
        """Return the points for many sets of uniform numbers with their densities.

        Args:
            points: Sets of uniform numbers, for example a design with low
                discrepancy.

        Returns:
            The points and the logarithms of the density there.

        References:
            [EQ-TEN-PDF-004]. With the NumPy backend all points are computed
            together.

        """
        kernels = active_kernels()
        if isinstance(kernels, NumPyKernels) and all(
            core.hidden == 1 for core in self._cores
        ):
            return self._mapped_together(kernels.module, points)
        found = tuple(self.from_unit(u) for u in points)
        return found, tuple(self.log_density(x) for x in found)

    @_equation("EQ-TEN-PDF-004")
    def _mapped_together(
        self, np: Any, points: Sequence[Sequence[float]]
    ) -> tuple[tuple[Vector, ...], Vector]:
        """Return the result of :meth:`mapped` with array operations.

        References:
            [EQ-TEN-PDF-004]. The steps are those of :meth:`from_unit`.

        """
        u = np.asarray(points, dtype=float).reshape(-1, self.dimension)
        if not ((u >= 0.0) & (u <= 1.0)).all():
            raise ValueError("numbers between 0 and 1 are needed")
        count = len(u)
        rows, state = np.arange(count), np.ones((count, 1))
        found = np.empty_like(u)
        for k, (core, grid) in enumerate(zip(self._cores, self.grids, strict=True)):
            rule = local_rule(grid.order)
            table = state @ np.asarray(core.lines)
            table = table.reshape(count, grid.parts, grid.order, core.after)
            level = (1.0 - self.floor) * (table**2).sum(axis=3) + self.floor
            weights = np.asarray(grid.weights).reshape(grid.parts, grid.order)
            masses = (level * weights).sum(axis=2)
            ends = np.cumsum(masses, axis=1)
            target = u[:, k] * ends[:, -1]
            part = np.minimum((ends < target[:, None]).sum(axis=1), grid.parts - 1)
            own = masses[rows, part]
            share = (target - ends[rows, part] + own) / np.where(own > 0.0, own, 1.0)
            values = table[rows, part]
            fine = np.einsum("fj,njr->nfr", np.asarray(rule.expand), values)
            fine = (1.0 - self.floor) * (fine**2).sum(axis=2) + self.floor
            coefficients = fine @ np.asarray(rule.project).T
            place = _solved_together(np, coefficients, np.clip(share, 0.0, 1.0))
            ends_of_parts = np.asarray(grid.breaks)
            low, high = ends_of_parts[part], ends_of_parts[part + 1]
            found[:, k] = np.clip(low + 0.5 * (high - low) * (1.0 + place), low, high)
            basis = np.ones((count, grid.order))
            for j in range(grid.order):
                for i in range(grid.order):
                    if i != j:
                        basis[:, j] *= place - rule.nodes[i]
                basis[:, j] *= rule.factors[j]
            state = np.einsum("nj,njr->nr", basis, values)
        square = (1.0 - self.floor) * (state**2).sum(axis=1) + self.floor
        with np.errstate(divide="ignore"):
            logs = np.log(square) - self._log_volume
        return tuple(map(tuple, found.tolist())), tuple(logs.tolist())

    @_equation("EQ-TEN-PDF-004")
    def sample(self, count: int, *, seed: int = 0) -> tuple[Vector, ...]:
        """Return independent points of the density.

        Args:
            count: Number of points.
            seed: Seed of the random numbers.

        Raises:
            ValueError: If ``count`` is not positive.

        References:
            [EQ-TEN-PDF-004].

        """
        return self.mapped(uniform_points(count, self.dimension, seed))[0]

    @_equation("EQ-TEN-PDF-004")
    @_equation("EQ-TEN-PDF-002")
    def margin(self, k: int) -> PiecewiseLaw:
        """Return the law of one variable.

        Raises:
            ValueError: If the position is out of range.

        Equation:
            [EQ-TEN-PDF-004].

        References:
            [EQ-TEN-PDF-002], [EQ-TEN-PDF-004]. The variables in front are summed at
            their points, those behind cost nothing.

        """
        if not 0 <= k < self.dimension:
            raise ValueError("the position is out of range")
        table = self._table(k, self._in_front(k))
        return PiecewiseLaw(
            self.grids[k],
            [self._profile(k, table, part) for part in range(self.grids[k].parts)],
        )

    @_equation("EQ-TEN-PDF-004")
    def _in_front(self, k: int) -> Rows:
        """Return a state for the sum over all variables in front of one.

        References:
            [EQ-TEN-PDF-004]. ``S`` with ``S'S = integral G' .. G``.

        """
        state = [[1.0]]
        for j in range(k):
            table = self._scaled(j, self._table(j, state))
            after = self._cores[j].after
            state = _shortened(_split(table, after), after)
        return state

    @_equation("EQ-TEN-PDF-003")
    def _scaled(self, k: int, lines: Rows) -> Rows:
        """Return lines of a core multiplied by the roots of the weights.

        References:
            [EQ-TEN-PDF-003].

        """
        core = self._cores[k]
        width = core.hidden * core.after
        roots = [r for w in self.grids[k].weights for r in [math.sqrt(w)] * width]
        return [[a * b for a, b in zip(line, roots, strict=True)] for line in lines]

    @_equation("EQ-TEN-PDF-004")
    def marginal(self, variables: Sequence[int]) -> TensorDensity:
        """Return the density of some variables.

        Args:
            variables: Their positions in ascending order.

        Returns:
            The density of these variables alone. It is exact.

        Raises:
            ValueError: If the positions are not ascending or out of range.

        Equation:
            [EQ-TEN-PDF-004].

        References:
            [EQ-TEN-PDF-004]. The other indices are summed after squaring.

        """
        kept = list(variables)
        if not kept or kept != sorted(set(kept)) or kept[0] < 0:
            raise ValueError("ascending positions are needed")
        if kept[-1] >= self.dimension:
            raise ValueError("a position is out of range")
        return self._reduced(
            kept,
            lambda j: _split_blocks(
                self._scaled(j, self._cores[j].lines), self._cores[j].after
            ),
        )[0]

    @_equation("EQ-TEN-PDF-004")
    def conditioned(self, values: Mapping[int, float]) -> TensorDensity:
        """Return the density of the other variables for given values of some.

        Args:
            values: The value for every position that is given.

        Returns:
            The density of the variables that are left, in their order.

        Raises:
            ValueError: If a position or a value is out of range, no variable is
                left, or the values have no probability.

        Equation:
            [EQ-TEN-PDF-004].

        References:
            [EQ-TEN-PDF-004]. The cores of the given variables become matrices.

        """
        if any(not 0 <= k < self.dimension for k in values):
            raise ValueError("a position is out of range")
        kept = [k for k in range(self.dimension) if k not in values]
        if not kept:
            raise ValueError("at least one variable must be left")

        @_equation("EQ-TEN-PDF-004")
        def fixed(j: int) -> list[Rows]:
            """Return the core of a given variable as matrices.

            References:
                [EQ-TEN-PDF-004].

            """
            core = self._cores[j]
            unit = [
                [float(a == b) for b in range(len(core.lines))]
                for a in range(len(core.lines))
            ]
            lines = []
            for row in unit:
                lines.append(self._line(j, row, values[j]))
            return _split_blocks(lines, core.after)

        found, share = self._reduced(kept, fixed, given=True)
        if self.floor > 0.0:
            whole = (1.0 - self.floor) * share + self.floor
            found.floor = self.floor / whole
        return found

    @_equation("EQ-TEN-PDF-003")
    def _line(self, k: int, row: Sequence[float], x: float) -> list[float]:
        """Return ``row G_k(x)`` for all summed and right indices.

        References:
            [EQ-TEN-PDF-003].

        """
        core, grid = self._cores[k], self.grids[k]
        part, position = grid.place(x)
        basis = local_rule(grid.order).basis(position)
        width = core.hidden * core.after
        begin = part * grid.order * width
        total = [0.0] * width
        for value, line in zip(row, core.lines, strict=True):
            for j, weight in enumerate(basis):
                factor = value * weight
                if factor != 0.0:
                    own = line[begin + j * width : begin + (j + 1) * width]
                    total = [t + factor * v for t, v in zip(total, own, strict=True)]
        return total

    @_equation("EQ-TEN-PDF-004")
    def _reduced(
        self,
        kept: Sequence[int],
        blocks: Callable[[int], list[Rows]],
        given: bool = False,
    ) -> tuple[TensorDensity, float]:
        """Return the density of some variables and the mean of its square before.

        Args:
            kept: The variables that stay.
            blocks: Returns the matrices of a variable that disappears.
            given: Whether variables behind the last one that stays disappear by a
                value and not by a sum.

        References:
            [EQ-TEN-PDF-004].

        """
        waiting: list[Rows] = [[[1.0]]]
        cores: list[_Core] = []
        last = self.dimension if given else kept[-1] + 1
        for j in range(last):
            core = self._cores[j]
            if j not in kept:
                waiting = _multiplied(waiting, blocks(j))
                continue
            lines: Rows = [[] for _ in waiting[0]]
            width = core.hidden * core.after
            products = [_product(block, core.lines) for block in waiting]
            for i in range(core.points):
                for a, line in enumerate(lines):
                    for product in products:
                        line.extend(product[a][i * width : (i + 1) * width])
            cores.append(
                _Core(lines, core.points, len(waiting) * core.hidden, core.after)
            )
            size = core.after
            waiting = [[[float(a == b) for b in range(size)] for a in range(size)]]
        end = cores[-1]
        if given:
            # Matrices behind the last variable become part of its summed index.
            lines = [[] for _ in end.lines]
            for a, line in enumerate(end.lines):
                for begin in range(0, len(line), end.after):
                    row = line[begin : begin + end.after]
                    lines[a].extend(
                        math.fsum(v * own[0] for v, own in zip(row, block, strict=True))
                        for block in waiting
                    )
            cores[-1] = _Core(lines, end.points, end.hidden * len(waiting), 1)
        else:
            cores[-1] = _Core(end.lines, end.points, end.hidden * end.after, 1)
        train = TensorTrain(
            [
                [
                    [line[i * core.after : (i + 1) * core.after] for line in core.lines]
                    for i in range(core.points * core.hidden)
                ]
                for core in cores
            ]
        )
        found = TensorDensity(
            train,
            [self.grids[k] for k in kept],
            floor=self.floor,
            summed=[core.hidden for core in cores],
        )
        return found, math.exp(found.log_mass)

    @property
    @_equation("EQ-TEN-PDF-002")
    def mean(self) -> Vector:
        """Return the mean values.

        References:
            [EQ-TEN-PDF-002]. From the margins.

        """
        return tuple(self.margin(k).mean for k in range(self.dimension))

    @_equation("EQ-TEN-PDF-006")
    def covariance(self) -> tuple[Vector, ...]:
        """Return the covariance matrix.

        Equation:
            [EQ-TEN-PDF-006].

        References:
            [EQ-TEN-PDF-006]. The sums over the points are exact.

        """
        d, kernels = self.dimension, active_kernels()
        margins = [self.margin(k) for k in range(d)]
        centres = [law.mean for law in margins]
        blocks = [
            kernels.matrix(
                [v for line in self._scaled(k, core.lines) for v in line],
                len(core.lines),
            )
            for k, core in enumerate(self._cores)
        ]
        shifts = [
            [x - centre for x in grid.nodes for _ in range(core.hidden * core.after)]
            for grid, centre, core in zip(self.grids, centres, self._cores, strict=True)
        ]

        @_equation("EQ-TEN-PDF-006")
        def moved(state: Any, k: int, shifted: bool) -> Any:
            """Return ``sum_i w_i (x_i - c) G_i' S G_i``.

            References:
                [EQ-TEN-PDF-006].

            """
            core = self._cores[k]
            rows = len(core.lines) * core.points * core.hidden
            part = kernels.product(state, blocks[k])
            if shifted:
                part = kernels.times_columns(part, shifts[k])
            return kernels.product(
                kernels.turned(kernels.folded(blocks[k], rows)),
                kernels.folded(part, rows),
            )

        found = [[0.0] * d for _ in range(d)]
        front = kernels.matrix((1.0,), 1)
        for i in range(d):
            found[i][i] = margins[i].variance
            state = moved(front, i, True)
            for j in range(i + 1, d):
                both = moved(state, j, True)
                size = self._cores[j].after
                numbers = kernels.numbers(both)
                trace = math.fsum(numbers[a * (size + 1)] for a in range(size))
                flat = math.prod(
                    0.5 * (self.grids[k].breaks[0] + self.grids[k].breaks[-1])
                    - centres[k]
                    for k in (i, j)
                )
                value = (1.0 - self.floor) * trace + self.floor * flat
                found[i][j] = found[j][i] = value
                state = moved(state, j, False)
            front = moved(front, i, False)
        return tuple(map(tuple, found))

    @_equation("EQ-TEN-PDF-006")
    def entropy(self, count: int = 2000, *, seed: int = 0) -> tuple[float, float]:
        """Return an estimate of the entropy and its standard error.

        Args:
            count: Number of independent points.
            seed: Seed of the random numbers.

        References:
            [EQ-TEN-PDF-006]. The mean of ``-log p`` over points of ``p``.

        """
        _, logs = self.mapped(uniform_points(count, self.dimension, seed))
        return mean_and_error([-v for v in logs])


@_equation("EQ-TEN-PDF-004")
def uniform_points(count: int, dimension: int, seed: int) -> list[list[float]]:
    """Return rows of independent uniform numbers.

    References:
        [EQ-TEN-PDF-004]. No equation is evaluated.

    """
    if count < 1:
        raise ValueError("count must be positive")
    rng = seeded_generator(seed)
    return [[rng.random() for _ in range(dimension)] for _ in range(count)]


@_equation("EQ-TEN-PDF-006")
def mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    """Return a mean and its standard error.

    References:
        [EQ-TEN-PDF-006].

    """
    count = len(values)
    mean = math.fsum(values) / count
    if count < 2:
        return mean, math.inf
    square = math.fsum((v - mean) ** 2 for v in values) / (count - 1)
    return mean, math.sqrt(square / count)


@_equation("EQ-TEN-PDF-004")
def _split(rows: Rows, width: int) -> Rows:
    """Return rows cut into pieces of equal length.

    References:
        [EQ-TEN-PDF-004]. No equation is evaluated.

    """
    return [row[i : i + width] for row in rows for i in range(0, len(row), width)]


@_equation("EQ-TEN-PDF-004")
def _split_blocks(lines: Rows, after: int) -> list[Rows]:
    """Return a core as one matrix for every value of its index.

    References:
        [EQ-TEN-PDF-004]. No equation is evaluated.

    """
    return [
        [line[i : i + after] for line in lines] for i in range(0, len(lines[0]), after)
    ]


@_equation("EQ-TEN-PDF-004")
def _product(a: Rows, b: Rows) -> Rows:
    """Return the product of two matrices.

    References:
        [EQ-TEN-PDF-004]. No equation of its own is evaluated.

    """
    found = []
    for row in a:
        total = [0.0] * len(b[0])
        for value, line in zip(row, b, strict=True):
            if value != 0.0:
                total = [t + value * v for t, v in zip(total, line, strict=True)]
        found.append(total)
    return found


@_equation("EQ-TEN-PDF-004")
def _shortened(rows: Rows, width: int) -> Rows:
    """Return at most ``width`` rows ``R`` with the same ``R'R``.

    References:
        [EQ-TEN-PDF-004]. The triangular factor of a QR factorization.

    """
    if len(rows) <= width:
        return rows
    triangle = householder_qr(tuple(map(tuple, rows))).r
    return [list(row) for row in triangle[:width]]


@_equation("EQ-TEN-PDF-004")
def _multiplied(first: list[Rows], second: list[Rows]) -> list[Rows]:
    """Return all products of two sets of matrices, combined to few.

    References:
        [EQ-TEN-PDF-004]. ``sum_s (A_s v)^2`` does not change if the set of matrices
        is multiplied by an orthogonal matrix in ``s``.

    """
    found = [_product(a, b) for a in first for b in second]
    rows, columns = len(found[0]), len(found[0][0])
    if len(found) <= rows * columns:
        return found
    flat = _shortened(
        [[v for row in block for v in row] for block in found], rows * columns
    )
    return [_split([row], columns) for row in flat]


@_equation("EQ-TEN-PDF-002")
def _solved_together(np: Any, coefficients: Any, share: Any) -> Any:
    """Return the points of :func:`solve_primitive` for many polynomials.

    References:
        [EQ-TEN-PDF-002]. The same Newton steps inside of brackets.

    """
    count = coefficients.shape[1]
    whole = coefficients[:, 0]
    target = share * whole
    low, high = -np.ones_like(whole), np.ones_like(whole)
    x = np.clip(2.0 * share - 1.0, -1.0, 1.0)
    for _ in range(60):
        values = [np.ones_like(x), x]
        for n in range(1, count):
            values.append(((2 * n + 1) * x * values[n] - n * values[n - 1]) / (n + 1))
        area = 0.5 * whole * (x + 1.0)
        slope = coefficients[:, 0].copy()
        for n in range(1, count):
            area += (
                0.5 * coefficients[:, n] * (values[n + 1] - values[n - 1]) / (2 * n + 1)
            )
            slope += coefficients[:, n] * values[n]
        gap = area - target
        high = np.where(gap > 0.0, x, high)
        low = np.where(gap > 0.0, low, x)
        with np.errstate(divide="ignore", invalid="ignore"):
            fresh = x - 2.0 * gap / slope
        fresh = np.where((low < fresh) & (fresh < high), fresh, 0.5 * (low + high))
        exact = np.abs(gap) <= 2.0**-53 * whole
        done = exact | (np.abs(fresh - x) <= 2.0**-51)
        x = np.where(exact, x, fresh)
        if done.all():
            break
    return x
