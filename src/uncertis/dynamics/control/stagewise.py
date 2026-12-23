"""Newton systems of a collocated control problem, eliminated stage by stage.

The Newton system of an interior-point iteration for a collocation problem is a
quadratic problem with linear dynamics. It is solved here by the backward
recursion of dynamic programming instead of a general factorization
([EQ-CTL-KKT-001]). The recursion needs positive curvature only for the controls
that are free in a stage. That is exactly the condition for a minimum, so a
problem that is not convex needs no artificial shift near its solution, and the
effort grows linearly with the number of intervals.

Main entry points:
    ``stage_solver``: a factorization for ``minimize_interior_point_sparse``.

Assumptions:
    The order of variables and equations of ``solve_by_collocation``.

Common pitfalls:
    - The function returns ``None`` when the curvature is not positive. The
      caller adds a shift and tries again.

References:
    [EQ-CTL-KKT-001], [REF-BRYSON-HO-1975].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.control.riccati import divided, largest, times, transposed
from uncertis.dynamics.control.trajectory import _cholesky, _solved
from uncertis.numerics.linalg import CSRMatrix

__all__ = ["StageFactorization", "stage_solver"]

Rows = Sequence[Sequence[float]]
Places = list[int | None]


@_equation("EQ-CTL-KKT-001")
def _applied(a: Rows, x: Sequence[float]) -> list[float]:
    """Return the product of a matrix and a vector.

    References:
        [EQ-CTL-KKT-001]. No equation of its own is evaluated.

    """
    return [sum(map(mul, row, x)) for row in a]


@_equation("EQ-CTL-KKT-001")
def _added(*parts: Sequence[float]) -> list[float]:
    """Return the sum of vectors.

    References:
        [EQ-CTL-KKT-001]. No equation of its own is evaluated.

    """
    return [sum(v) for v in zip(*parts, strict=True)]


class _Stage:
    """One eliminated interval.

    References:
        [EQ-CTL-KKT-001].

    """

    __slots__ = (
        "across",
        "factor",
        "follow",
        "gain",
        "inner",
        "inverse",
        "others",
        "rest",
        "slope",
    )

    inverse: Rows
    follow: Rows
    slope: Rows
    inner: Rows
    across: Rows
    gain: Rows
    factor: list[list[float]]
    others: Places
    rest: Places


class StageFactorization:
    """The factorized Newton system of one iteration.

    References:
        [EQ-CTL-KKT-001], [REF-BRYSON-HO-1975].

    """

    @_equation("EQ-CTL-KKT-001")
    @_source("REF-BRYSON-HO-1975", where=None, relation="background")
    def __init__(
        self,
        matrix: CSRMatrix,
        states: int,
        controls: int,
        intervals: int,
        free: bool,
        held: int,
        penalty: float,
    ) -> None:
        """Eliminate the intervals from the last to the first.

        Args:
            matrix: ``[H, J'; J, 0]``.
            states: Number of states.
            controls: Number of controls.
            intervals: Number of intervals.
            free: Whether the last variable is a free duration.
            held: Number of terminal constraints.
            penalty: Factor of ``G'G``, which is added to ``H`` for the terminal
                constraints; it does not change the solution.

        Raises:
            ArithmeticError: If the curvature is not positive.

        Equation:
            [EQ-CTL-KKT-001].

        References:
            [EQ-CTL-KKT-001], [REF-BRYSON-HO-1975].

        """
        n, m = states, controls
        self.n, self.m, self.count = n, m, intervals
        self.size = m + intervals * (n + 2 * m) + int(free)
        self.held = held
        self.penalty = penalty
        size = self.size
        self.end = size - 1 if free else None
        table: list[dict[int, float]] = []
        for i in range(len(matrix.indptr) - 1):
            span = slice(matrix.indptr[i], matrix.indptr[i + 1])
            table.append(
                dict(zip(matrix.indices[span], matrix.data[span], strict=True))
            )
        self.base = size
        self.last: list[dict[int, float]] = [
            {j: v for j, v in table[size + intervals * n + i].items() if j < size}
            for i in range(held)
        ]
        if penalty:
            table = [dict(row) for row in table]
            for row in self.last:
                for i, a in row.items():
                    for j, b in row.items():
                        table[i][j] = table[i].get(j, 0.0) + penalty * a * b
        self.stages: list[_Stage] = []
        self._eliminate(table)
        # The terminal constraints are eliminated last, by their Schur complement.
        self.sides: list[tuple[list[float], list[float]]] = []
        for row in self.last:
            side = [0.0] * size
            for j, v in row.items():
                side[j] = v
            self.sides.append(self._sweep(side, [0.0] * (intervals * n)))
        self.schur: list[list[float]] = []
        if held:
            block = [
                [sum(v * z[j] for j, v in row.items()) for z, _ in self.sides]
                for row in self.last
            ]
            factor = _cholesky(
                [
                    [0.5 * (block[i][j] + block[j][i]) for j in range(held)]
                    for i in range(held)
                ]
            )
            if factor is None:
                raise ArithmeticError("the terminal constraints are dependent")
            self.schur = factor

    @_equation("EQ-CTL-KKT-001")
    def _node(self, k: int) -> Places:
        """Return the places of state and control at grid point ``k``.

        References:
            [EQ-CTL-KKT-001]. No equation is evaluated.

        """
        n, m = self.n, self.m
        if k == 0:
            return [*([None] * n), *range(m)]
        first = m + (k - 1) * (n + 2 * m) + m
        return list(range(first, first + n + m))

    @_equation("EQ-CTL-KKT-001")
    def _eliminate(self, table: Sequence[dict[int, float]]) -> None:
        """Run the backward recursion of the quadratic cost-to-go.

        Raises:
            ArithmeticError: If the curvature of a stage is not positive.

        References:
            [EQ-CTL-KKT-001]. The next state is replaced by the linearized
            collocation condition, then the controls are eliminated.

        """
        n, m, size = self.n, self.m, self.size

        @_equation("EQ-CTL-KKT-001")
        def block(rows: Places, columns: Places) -> list[list[float]]:
            """Return a block of the Hessian matrix.

            References:
                [EQ-CTL-KKT-001]. Entries are gathered.

            """
            return [
                [
                    0.0 if i is None or j is None else table[i].get(j, 0.0)
                    for j in columns
                ]
                for i in rows
            ]

        # Cost-to-go of (x, u, T) at the last grid point.
        sigma: Places = [*self._node(self.count), self.end]
        value = block(sigma, sigma)
        for k in reversed(range(self.count)):
            here: Places = [*self._node(k), self.end]
            after = self._node(k + 1)
            first = after[0] or 0
            middle: Places = list(range(first - m, first))
            state, control = after[:n], after[n:]
            others: Places = [*here, *middle, *control]
            c = n + m + 1  # length of the state of the chain
            width = c + 2 * m
            # Everything but the new state, then the coupling, then the new state.
            outer = [[0.0] * width for _ in range(width)]
            cross = [[0.0] * width for _ in range(n)]
            for i in range(n):
                cross[i][c - 1] = value[i][c - 1]
                for j in range(m):
                    cross[i][c + m + j] = value[i][n + j]
            corner = [row[:n] for row in value[:n]]
            outer[c - 1][c - 1] = value[c - 1][c - 1]
            for i in range(m):
                outer[c + m + i][c - 1] = outer[c - 1][c + m + i] = value[n + i][c - 1]
                for j in range(m):
                    outer[c + m + i][c + m + j] = value[n + i][n + j]
            # Couplings inside the interval.
            for i, a in enumerate(middle):
                row = table[a]  # type: ignore[index]
                for j, b in enumerate(others):
                    if b is not None:
                        v = row.get(b, 0.0)
                        outer[c + i][j] = v
                        outer[j][c + i] = v
            for i, a in enumerate(here[:-1]):
                if a is None:
                    continue
                row = table[a]
                for j, b in enumerate(control):
                    v = row.get(b, 0.0)  # type: ignore[arg-type]
                    outer[i][c + m + j] += v
                    outer[c + m + j][i] += v
            for i, a in enumerate(state):
                row = table[a]  # type: ignore[index]
                for j, b in enumerate([*here[:-1], *middle]):
                    if b is not None:
                        place = j if j < c - 1 else j + 1
                        cross[i][place] += row.get(b, 0.0)
            # The collocation condition gives the new state.
            lines = [size + k * n + i for i in range(n)]
            forward = [[table[i].get(j, 0.0) for j in state] for i in lines]  # type: ignore[arg-type]
            back = [
                [0.0 if j is None else -table[i].get(j, 0.0) for j in others]
                for i in lines
            ]
            unit = [[float(i == j) for j in range(n)] for i in range(n)]
            inverse = divided(forward, unit)
            follow = times(inverse, back)
            pulled = times(corner, follow)
            half = [
                [a + 0.5 * b for a, b in zip(row, other, strict=True)]
                for row, other in zip(cross, pulled, strict=True)
            ]
            turned = times(transposed(follow), half)
            full = [
                [outer[i][j] + turned[i][j] + turned[j][i] for j in range(width)]
                for i in range(width)
            ]
            factor = _cholesky([row[c:] for row in full[c:]])
            if factor is None:
                raise ArithmeticError("the curvature of a stage is not positive")
            mixed = [row[:c] for row in full[c:]]
            columns = [
                _solved(factor, [-mixed[i][j] for i in range(2 * m)]) for j in range(c)
            ]
            gain = [list(row) for row in zip(*columns, strict=True)]
            carried = times([row[c:] for row in full[:c]], gain)
            own = block(here, here)
            own[c - 1][c - 1] = 0.0  # counted at the last grid point
            value = [
                [
                    0.5 * (full[i][j] + full[j][i] + carried[i][j] + carried[j][i])
                    + own[i][j]
                    for j in range(c)
                ]
                for i in range(c)
            ]
            stage = _Stage()
            stage.inverse, stage.follow = inverse, follow
            stage.inner, stage.across = corner, cross
            stage.slope = mixed
            stage.gain, stage.factor = gain, factor
            stage.others, stage.rest = others, state
            self.stages.append(stage)
        self.stages.reverse()
        # The first control and the duration are left.
        self.root = [
            i for i in range(n, n + m + 1) if i < n + m or self.end is not None
        ]
        factor = _cholesky([[value[i][j] for j in self.root] for i in self.root])
        if factor is None:
            raise ArithmeticError("the curvature of the first stage is not positive")
        self.root_factor = factor

    @_equation("EQ-CTL-KKT-001")
    def _sweep(
        self, side: Sequence[float], defects: Sequence[float]
    ) -> tuple[list[float], list[float]]:
        """Solve the system without the terminal constraints.

        References:
            [EQ-CTL-KKT-001]. Linear terms are carried backwards, variables and
            multipliers follow forwards.

        """
        n, m = self.n, self.m
        c = n + m + 1
        end = 0.0 if self.end is None else -side[self.end]
        linear = [*(-side[i] for i in self._node(self.count)), end]  # type: ignore[index]
        kept = []
        for k in reversed(range(self.count)):
            stage = self.stages[k]
            moved = _applied(stage.inverse, defects[k * n : (k + 1) * n])
            pull = _added(_applied(stage.inner, moved), linear[:n])
            others = [0.0] * (c + 2 * m)
            others[c - 1] = linear[c - 1]
            for i in range(m):
                others[c + i] = -side[stage.others[c + i]]  # type: ignore[index]
                others[c + m + i] = linear[n + i]
            for i, v in enumerate(moved):
                if v:
                    for j, w in enumerate(stage.across[i]):
                        others[j] += v * w
            for i, v in enumerate(pull):
                if v:
                    for j, w in enumerate(stage.follow[i]):
                        others[j] += v * w
            free = others[c:]
            step = _solved(stage.factor, [-v for v in free])
            kept.append((moved, step, list(linear[:n])))
            linear = others[:c]
            for v, row in zip(free, stage.gain, strict=True):
                if v:
                    for j, w in enumerate(row):
                        linear[j] += v * w
            for j, place in enumerate(stage.others[: c - 1]):
                if place is not None:
                    linear[j] -= side[place]
        kept.reverse()
        start = [0.0] * c
        found = _solved(self.root_factor, [-linear[i] for i in self.root])
        for i, v in zip(self.root, found, strict=True):
            start[i] = v
        z = [0.0] * self.size
        z[:m] = start[n : n + m]
        if self.end is not None:
            z[self.end] = start[-1]
        multipliers: list[float] = []
        for stage, (moved, step, pull) in zip(self.stages, kept, strict=True):
            free = _added(_applied(stage.gain, start), step)
            others = [*start, *free]
            state = _added(_applied(stage.follow, others), moved)
            force = _added(
                _applied(stage.across, others), _applied(stage.inner, state), pull
            )
            multipliers += [
                -sum(stage.inverse[i][j] * force[i] for i in range(n)) for j in range(n)
            ]
            for place, v in zip(stage.others[c:], free, strict=True):
                z[place] = v  # type: ignore[index]
            for place, v in zip(stage.rest, state, strict=True):
                z[place] = v  # type: ignore[index]
            start = [*state, *free[m:], start[-1]]
        return z, multipliers

    @_equation("EQ-CTL-KKT-001")
    def solve(self, rhs: Sequence[float]) -> list[float]:
        """Return the solution for a right-hand side.

        References:
            [EQ-CTL-KKT-001]. The terminal multipliers come from their Schur
            complement.

        """
        size, count = self.size, self.count * self.n
        z, multipliers = self._sweep(rhs[:size], rhs[size : size + count])
        if not self.held:
            return [*z, *multipliers]
        wanted = rhs[size + count :]
        gap = [
            sum(v * z[j] for j, v in row.items()) - b
            for row, b in zip(self.last, wanted, strict=True)
        ]
        forces = _solved(self.schur, gap)
        for force, (move, other) in zip(forces, self.sides, strict=True):
            z = [a - force * b for a, b in zip(z, move, strict=True)]
            multipliers = [
                a - force * b for a, b in zip(multipliers, other, strict=True)
            ]
        return [
            *z,
            *multipliers,
            *(f + self.penalty * b for f, b in zip(forces, wanted, strict=True)),
        ]


@_equation("EQ-CTL-KKT-001")
def stage_solver(
    states: int, controls: int, intervals: int, free: bool, held: int
) -> Callable[[CSRMatrix, int], StageFactorization | None]:
    """Return a factorization of Newton systems for one grid.

    Args:
        states: Number of states.
        controls: Number of controls.
        intervals: Number of intervals.
        free: Whether the duration is free.
        held: Number of terminal constraints.

    Returns:
        A function of the matrix and the number of variables. It returns ``None``
        when the reduced Hessian is not positive definite.

    References:
        [EQ-CTL-KKT-001]. Without success the terminal constraints get a penalty,
        which restores positive curvature if they are what makes the solution a
        minimum.

    """

    @_equation("EQ-CTL-KKT-001")
    def factorize(matrix: CSRMatrix, size: int) -> StageFactorization | None:
        """Return the factorization or ``None``.

        References:
            [EQ-CTL-KKT-001]. Up to three penalties are tried.

        """
        penalties = [0.0]
        if held:
            top = max(map(abs, matrix.data[: matrix.indptr[size]]), default=1.0)
            rows = matrix.data[matrix.indptr[size + intervals * states] :]
            slope = largest([rows]) or 1.0
            penalties += [10.0 * top / slope**2, 1e4 * top / slope**2]
        for penalty in penalties:
            try:
                found = StageFactorization(
                    matrix, states, controls, intervals, free, held, penalty
                )
            except ArithmeticError:
                continue
            if math.isfinite(found.root_factor[-1][-1]):
                return found
        return None

    return factorize
