"""Linear programs over a box with a few equations.

``max r'z`` subject to ``A z = b`` and ``|z_j| <= w_j``. For any numbers ``y`` the value
is at most ``b'y + sum_j w_j |r_j - (A'y)_j|``. The solver only has to find a good
``y``; the bound is computed with all rounding errors afterwards and holds for a poor
``y`` as well.

References:
    [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source

Column = Sequence[float]
Step = tuple[list[float], list[float], list[float], list[float]]


@_equation("EQ-SETS-LP-001")
@_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
def box_program(
    columns: Sequence[Column],
    right: Sequence[float],
    gain: Sequence[float] | None,
    widths: Sequence[float],
) -> tuple[list[float], list[float]]:
    """Return an approximate solution ``z`` and multipliers ``y``.

    An interior point method that keeps ``|z_j| < w_j`` and moves towards the equations.
    If there is no solution, ``y`` is a direction that proves it.

    Args:
        columns: The columns of ``A``.
        right: The numbers ``b``.
        gain: The numbers ``r``. Without them a point in the middle is returned, for
            which the product of all distances ``w_j^2 - z_j^2`` is as large as
            possible.
        widths: The numbers ``w``, not negative.

    References:
        [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is evaluated.

    """
    m, central = len(right), gain is None
    wanted = [0.0] * len(widths) if gain is None else gain
    if not m:
        return [
            0.0 if central else math.copysign(w, r)
            for w, r in zip(widths, wanted, strict=True)
        ], []
    used = [j for j, w in enumerate(widths) if w > 0.0]
    # Rows and columns of the size one keep the numbers comparable.
    rows = [
        max((abs(columns[j][i]) * widths[j] for j in used), default=0.0)
        for i in range(m)
    ]
    rows = [1.0 / v if v > 0.0 else 1.0 for v in rows]
    top = max((abs(wanted[j]) * widths[j] for j in used), default=0.0) or 1.0
    state = _Iterate(
        [[columns[j][i] * widths[j] * rows[i] for i in range(m)] for j in used],
        [v * s for v, s in zip(right, rows, strict=True)],
        [wanted[j] * widths[j] / top for j in used],
    )
    for _ in range(60):
        if state.finished(central) or not state.advance(central):
            break
    found = [0.0] * len(widths)
    for j, v in zip(used, state.z, strict=True):
        found[j] = v * widths[j]
    return found, [v * s * top for v, s in zip(state.y, rows, strict=True)]


class _Iterate:
    """A point of the method: ``z``, ``y`` and the multipliers of both bounds of ``z``.

    References:
        [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is evaluated.

    """

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def __init__(self, a: list[list[float]], b: list[float], r: list[float]) -> None:
        """Start in the middle of the box.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        self.a, self.b, self.r = a, b, r
        self.z, self.y = [0.0] * len(a), [0.0] * len(b)
        self.up, self.low = [1.0] * len(a), [1.0] * len(a)
        self._measure()

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def _measure(self) -> None:
        """Compute what is missing in the equations and the products with the bounds.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        self.miss = [
            v - math.fsum(col[i] * x for col, x in zip(self.a, self.z, strict=True))
            for i, v in enumerate(self.b)
        ]
        self.slope = [
            r - sum(map(mul, col, self.y)) - u + v
            for r, col, u, v in zip(self.r, self.a, self.up, self.low, strict=True)
        ]
        self.above = [1.0 - v for v in self.z]
        self.below = [1.0 + v for v in self.z]
        products = [*map(mul, self.up, self.above), *map(mul, self.low, self.below)]
        self.gap = math.fsum(products) / max(len(products), 1)
        self.uneven = max((abs(v - 1.0) for v in products), default=0.0)

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def finished(self, central: bool) -> bool:
        """Return whether the equations hold and the goal is reached.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        return (
            (self.uneven < 1e-3 if central else self.gap < 1e-12)
            and max(map(abs, self.miss)) < 1e-10
            and max(map(abs, self.slope), default=0.0) < 1e-10
        ) or max(map(abs, self.y)) > 1e12

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def advance(self, central: bool) -> bool:
        """Make a step; return whether the method should go on.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        self.weight = [
            1.0 / (u / p + v / q)
            for u, p, v, q in zip(
                self.up, self.above, self.low, self.below, strict=True
            )
        ]
        m = len(self.b)
        matrix = [[0.0] * m for _ in range(m)]
        for w, col in zip(self.weight, self.a, strict=True):
            for i, v in enumerate(col):
                if v:
                    share, line = w * v, matrix[i]
                    for k in range(i + 1):
                        line[k] += share * col[k]
        self.factor = _factor(matrix)
        zero = [0.0] * len(self.z)
        step = self._direction(float(central), zero, zero)
        if not central:
            size = self._length(step)
            dz, _, du, dl = step
            ahead = [
                (u + size * p) * (s - size * d) + (v + size * q) * (t + size * d)
                for u, p, s, v, q, t, d in zip(
                    self.up, du, self.above, self.low, dl, self.below, dz, strict=True
                )
            ]
            after = math.fsum(ahead) / max(2 * len(ahead), 1)
            step = self._direction(
                self.gap * (after / self.gap) ** 3,
                [-p * d for p, d in zip(du, dz, strict=True)],
                [q * d for q, d in zip(dl, dz, strict=True)],
            )
        size = min(1.0, 0.995 * self._length(step))
        if size < 0.5:
            # Slow progress. If the bound falls without end in some direction, there is
            # no solution, and this direction is the proof.
            largest = max(map(abs, step[1])) or 1.0
            ray = [v / largest for v in step[1]]
            fall = math.fsum(map(mul, self.b, ray))
            fall += math.fsum(abs(sum(map(mul, col, ray))) for col in self.a)
            if fall < -1e-13:
                self.y = ray
                return False
        edge = 1.0 - 1e-15
        self.z = [min(max(v, -edge), edge) for v in _moved(self.z, step[0], size)]
        self.y = _moved(self.y, step[1], size)
        self.up = _moved(self.up, step[2], size)
        self.low = _moved(self.low, step[3], size)
        self._measure()
        return True

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def _direction(
        self, goal: float, push: Sequence[float], pull: Sequence[float]
    ) -> Step:
        """Return a Newton step for a goal of the products and second-order terms.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        first = [
            (goal - p) / s - u
            for p, s, u in zip(push, self.above, self.up, strict=True)
        ]
        second = [
            (goal - p) / s - v
            for p, s, v in zip(pull, self.below, self.low, strict=True)
        ]
        load = [s - p + q for s, p, q in zip(self.slope, first, second, strict=True)]
        pulled = [w * v for w, v in zip(self.weight, load, strict=True)]
        head = [
            math.fsum(col[i] * v for col, v in zip(self.a, pulled, strict=True)) - miss
            for i, miss in enumerate(self.miss)
        ]
        dy = _solved(self.factor, head)
        dz = [
            v - w * sum(map(mul, col, dy))
            for v, w, col in zip(pulled, self.weight, self.a, strict=True)
        ]
        du = [
            p + u / s * d
            for p, u, s, d in zip(first, self.up, self.above, dz, strict=True)
        ]
        dl = [
            q - v / s * d
            for q, v, s, d in zip(second, self.low, self.below, dz, strict=True)
        ]
        return dz, dy, du, dl

    @_equation("EQ-SETS-LP-001")
    @_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
    def _length(self, step: Step) -> float:
        """Return the largest step for which nothing changes its sign.

        References:
            [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is
            evaluated.

        """
        size = 1e10
        dz, _, du, dl = step
        for distance, change in (
            (self.above, [-d for d in dz]),
            (self.below, dz),
            (self.up, du),
            (self.low, dl),
        ):
            for v, d in zip(distance, change, strict=True):
                if d < 0.0:
                    size = min(size, -v / d)
        return size


@_equation("EQ-SETS-LP-001")
@_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
def _moved(x: Sequence[float], change: Sequence[float], size: float) -> list[float]:
    """Return a vector after a step.

    References:
        [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is evaluated.

    """
    return [v + size * d for v, d in zip(x, change, strict=True)]


@_equation("EQ-SETS-LP-001")
@_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
def _factor(matrix: list[list[float]]) -> list[list[float]]:
    """Return a triangular factor of a matrix that may be nearly singular.

    References:
        [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is evaluated.

    """
    floor = 1e-14 * max(row[i] for i, row in enumerate(matrix)) + 1e-300
    factor: list[list[float]] = []
    for i, line in enumerate(matrix):
        row = line[: i + 1]
        for k in range(i):
            row[k] = (row[k] - sum(map(mul, row[:k], factor[k]))) / factor[k][k]
        rest = row[i] - sum(v * v for v in row[:i])
        # A row that depends on the others gets no share of the step.
        row[i] = math.sqrt(rest) if rest > floor else 1e64
        factor.append(row)
    return factor


@_equation("EQ-SETS-LP-001")
@_source("REF-BOYD-VANDENBERGHE-2004", where=None, relation="background")
def _solved(factor: list[list[float]], right: Sequence[float]) -> list[float]:
    """Return the solution of a system with the matrix ``L L'``.

    References:
        [EQ-SETS-LP-001], [REF-BOYD-VANDENBERGHE-2004]. No other equation is evaluated.

    """
    x: list[float] = []
    for row, v in zip(factor, right, strict=True):
        x.append((v - sum(map(mul, row, x))) / row[len(x)])
    for i in range(len(x) - 1, -1, -1):
        x[i] /= factor[i][i]
        for k in range(i):
            x[k] -= factor[i][k] * x[i]
    return x
