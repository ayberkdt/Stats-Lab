"""Attitudes and poses from relative measurements, with a proof that they are the best.

A camera, a robot or a group of satellites measures poses of some nodes relative to
others. The absolute poses that fit all measurements best are the minimum of a function
with many local minima, and an iteration can end in a wrong one without any sign. With
noise that is the same in all directions, the function is a quadratic form in the
rotation matrices, and it has a lower bound from a dual problem. If the bound meets the
value that was found, the solution is the best one ([EQ-POSE-SYNC-002]).

The bound is evaluated with intervals. It is a theorem about the given numbers, not an
estimate: no poses have a lower cost than ``lower_bound``.

Main entry points:
    ``RelativePose``: one measurement.
    ``synchronize``: the best poses, the proved lower bound and a proved radius that
        contains all other solutions which are as good.

Assumptions:
    The errors of a measurement have the same size in all directions: one standard
    deviation for the angles and one for the positions. For other covariances use
    ``adjust_poses``, which starts from these poses.

Common pitfalls:
    - ``gap`` large does not mean that the poses are wrong. It means that nothing was
      proved. This happens when the errors of the angles are very large.
    - Only relative poses are determined. The first node is the identity.

References:
    [EQ-POSE-SYNC-001], [EQ-POSE-SYNC-002], [EQ-POSE-SYNC-003], [REF-ROSEN-ETAL-2019],
    [REF-ERIKSSON-ETAL-2018].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core.random_streams import RandomStream, resolve_stream
from uncertis.numerics.lie import SE3, SO3, GroupElement
from uncertis.numerics.linalg import (
    Matrix,
    Vector,
    cholesky,
    from_triplets,
    solve_lower,
    solve_upper,
    sparse_cholesky,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.verified import Interval, smallest_eigenvalue_bound
from uncertis.stats.directional import MatrixFisher
from uncertis.stats.distributions import ChiSquare

__all__ = ["RelativePose", "SynchronizedPoses", "synchronize"]

Rows = list[list[float]]

_UNIT = 2.0**-53


@dataclass(frozen=True)
class RelativePose:
    """The pose or attitude of one node as measured from another one.

    Args:
        first: Number of the node that measures.
        second: Number of the node that is seen.
        measured: ``X_first^(-1) X_second``, an element of ``SO3`` or ``SE3``.
        angle_deviation: Standard deviation of the error of the angle about each axis,
            in radian.
        position_deviation: Standard deviation of each coordinate of the position;
            infinite if the position was not measured.

    References:
        [EQ-POSE-SYNC-001], [REF-ROSEN-ETAL-2019].

    """

    first: int
    second: int
    measured: GroupElement
    angle_deviation: float
    position_deviation: float = math.inf

    @_equation("EQ-POSE-SYNC-001")
    def __post_init__(self) -> None:
        """Check the arguments.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        if self.first == self.second or min(self.first, self.second) < 0:
            raise ValueError("a measurement needs two different nodes")
        if self.measured.group not in (SO3, SE3):
            raise ValueError("a measurement must be a rotation or a pose")
        if not 0.0 < self.angle_deviation < math.inf:
            raise ValueError("the deviation of the angle must be positive")
        if not self.position_deviation > 0.0:
            raise ValueError("the deviation of the position must be positive")
        if self.measured.group == SO3 and self.position_deviation < math.inf:
            raise ValueError("a rotation has no position")


@dataclass(frozen=True)
class SynchronizedPoses:
    """The poses that fit relative measurements best.

    Args:
        elements: Rotations, or poses if positions were measured. The first one is the
            identity.
        cost: Proved upper bound of the cost of these poses, the sum of the squared
            errors in units of their variances.
        lower_bound: Proved lower bound of the cost of every choice of poses.
        radius: Proved bound of the angle, in radian, between the attitude of a node
            here and in any other solution of the lowest cost, after a common turn.
            Infinite if nothing was proved.
        degrees_of_freedom: Number of measured coordinates minus the unknown ones.
        dimension: Rank of the largest relaxation that was needed; ``3`` if none was.
        iterations: Number of steps of Newton's method.

    References:
        [EQ-POSE-SYNC-001], [EQ-POSE-SYNC-002], [REF-ROSEN-ETAL-2019].

    """

    elements: tuple[GroupElement, ...]
    cost: float
    lower_bound: float
    radius: float
    degrees_of_freedom: int
    dimension: int
    iterations: int

    @property
    @_equation("EQ-POSE-SYNC-001")
    def gap(self) -> float:
        """Return how much lower the cost of the best poses can be.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        return self.cost - self.lower_bound

    @_equation("EQ-POSE-SYNC-002")
    def is_optimal(self, tolerance: float = 0.01) -> bool:
        """Return whether the gap is proved to be small.

        Args:
            tolerance: Largest gap. A gap of 0.01 means that no other poses are more
                than 0.5 percent more likely.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        return self.gap <= tolerance

    @property
    @_equation("EQ-POSE-SYNC-001")
    def p_value(self) -> float:
        """Return the probability of a higher cost if the deviations are right.

        For small errors the cost has a chi-square law.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        if self.degrees_of_freedom <= 0:
            return 1.0
        return 1.0 - ChiSquare(self.degrees_of_freedom).cdf(self.cost)


@_equation("EQ-POSE-SYNC-001")
@_equation("EQ-POSE-SYNC-002")
@_equation("EQ-POSE-SYNC-003")
@_source("REF-ROSEN-ETAL-2019", where=None, relation="background")
@_source("REF-ERIKSSON-ETAL-2018", where=None, relation="background")
def synchronize(
    measurements: Sequence[RelativePose],
    *,
    max_iterations: int = 200,
    seed: int | RandomStream = 0,
) -> SynchronizedPoses:
    """Return the most likely attitudes or poses with a proof of how good they are.

    The start comes from the smallest eigenvectors of the matrix of the problem.
    Newton's method leads to a minimum, and the bound is evaluated there. If it does not
    meet the cost, the problem is solved with one and two more dimensions, where wrong
    minima disappear, and the result is brought back. The matrices are dense: 100 nodes
    take some seconds, and the time grows with the third power of their number.

    Args:
        measurements: Relative poses that connect all nodes ``0, 1, ...``. If at least
            one position was measured, the measured positions must connect them as well.
        max_iterations: Largest number of steps of Newton's method.
        seed: Seed for the direction in which a saddle point is left.

    Raises:
        ValueError: If the nodes are not connected.

    References:
        [EQ-POSE-SYNC-001], [EQ-POSE-SYNC-002], [EQ-POSE-SYNC-003],
        [REF-ROSEN-ETAL-2019], [REF-ERIKSSON-ETAL-2018].

    """
    problem = _Problem(measurements)
    generator = resolve_stream(seed).generator()
    best = [_rows_of(x) for x in spectral_guess(measurements)]
    steps = 0
    best, count = problem.minimized(best, max_iterations)
    steps += count
    bound, multipliers = problem.lower_bound(best)
    cost = problem.upper_bound(best)
    dimension = 3
    for rank in (4, 5):
        if cost - bound <= 1e-3 + 1e-6 * cost:
            break
        lifted = [[[*(row[k] for row in block)] for k in range(3)] for block in best]
        # Columns with some more coordinates, moved a little out of the space.
        wide = [
            [
                [*column, *(generator.gauss(0.0, 0.1) for _ in range(rank - 3))]
                for column in block
            ]
            for block in lifted
        ]
        relaxed = problem.relaxed(wide)
        dimension = rank
        trial, count = problem.minimized(problem.rounded(relaxed), max_iterations)
        steps += count
        value = problem.upper_bound(trial)
        if value < cost:
            best, cost = trial, value
        for candidate in (relaxed, _columns(best)):
            found, factors = problem.lower_bound_of(candidate)
            if found > bound:
                bound, multipliers = found, factors
    bound = max(0.0, bound)
    return SynchronizedPoses(
        problem.elements(best),
        cost,
        min(bound, cost),
        problem.radius(best, multipliers, cost),
        problem.freedom,
        dimension,
        steps,
    )


# --------------------------------------------------------------------------


class _Problem:
    """The quadratic form of the measurements.

    The unknown matrix ``[t_1 ... t_(n-1) R_0 ... R_(n-1)]`` has three rows. The
    position of the first node is zero.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """

    @_equation("EQ-POSE-SYNC-001")
    def __init__(self, measurements: Sequence[RelativePose]) -> None:
        """Check the measurements and set up the matrix.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        if not measurements:
            raise ValueError("at least one measurement is needed")
        self.measurements = tuple(measurements)
        n = 1 + max(max(m.first, m.second) for m in measurements)
        self.count = n
        seen = [m for m in measurements if m.position_deviation < math.inf]
        self.with_positions = bool(seen)
        if not _connected(n, [(m.first, m.second) for m in measurements]):
            raise ValueError("the measured attitudes do not connect all nodes")
        if seen and not _connected(n, [(m.first, m.second) for m in seen]):
            raise ValueError("the measured positions do not connect all nodes")
        self.shift = n - 1 if seen else 0
        self.size = self.shift + 3 * n
        self.freedom = 3 * (len(measurements) - n + 1)
        if seen:
            self.freedom += 3 * (len(seen) - n + 1)
        angles = [0.5 / m.angle_deviation**2 for m in measurements]
        self.unit = 1.0
        if seen:
            places = [m.position_deviation**-2 for m in seen]
            mean = math.fsum(angles) / len(angles)
            self.unit = math.sqrt(mean * len(places) / math.fsum(places))
        self.exact = self._matrix()
        self.matrix: Rows = [[v.midpoint for v in row] for row in self.exact]
        self.reduced = self._without_positions()
        self.scale = max(self.reduced[i][i] for i in range(3 * n))

    @_equation("EQ-POSE-SYNC-001")
    def _matrix(self) -> list[list[Interval]]:
        """Return the matrix of the quadratic form, with positions in ``unit``.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        zero = Interval(0.0)
        rows = [[zero] * self.size for _ in range(self.size)]
        base = self.shift
        for m in self.measurements:
            i, j = base + 3 * m.first, base + 3 * m.second
            weight = 0.5 / (Interval(m.angle_deviation) * m.angle_deviation)
            turn = _exact_rotation(m.measured)
            for a in range(3):
                rows[i + a][i + a] = rows[i + a][i + a] + weight
                rows[j + a][j + a] = rows[j + a][j + a] + weight
                for b in range(3):
                    v = weight * turn[a][b]
                    rows[i + a][j + b] = rows[i + a][j + b] - v
                    rows[j + b][i + a] = rows[j + b][i + a] - v
            if m.position_deviation == math.inf:
                continue
            weight = 1.0 / (Interval(m.position_deviation) * m.position_deviation)
            entries = [(i + a, -Interval(v)) for a, v in enumerate(m.measured.data[4:])]
            if m.second:
                entries.append((m.second - 1, Interval(self.unit)))
            if m.first:
                entries.append((m.first - 1, Interval(-self.unit)))
            for p, x in entries:
                for q, y in entries:
                    rows[p][q] = rows[p][q] + weight * x * y
        return rows

    @_equation("EQ-POSE-SYNC-001")
    def _without_positions(self) -> Rows:
        """Return the matrix for the rotations when the positions are the best ones.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        k = self.shift
        corner = [row[k:] for row in self.matrix[k:]]
        if not k:
            return corner
        lower = cholesky(tuple(tuple(row[:k]) for row in self.matrix[:k]))
        self._lower = lower
        columns = [
            solve_lower(lower, tuple(self.matrix[i][k + a] for i in range(k)))
            for a in range(3 * self.count)
        ]
        for a, row in enumerate(corner):
            for b in range(a + 1):
                v = corner[a][b] - _dot(columns[a], columns[b])
                row[b] = v
                corner[b][a] = v
        return corner

    # -- Points of the problem. A point is a list of three rows for each node.

    @_equation("EQ-POSE-SYNC-001")
    def value(self, point: Sequence[Rows]) -> float:
        """Return the cost of rotations with the best positions.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        rows = _joined_rows(point)
        images = [[_dot(c, row) for c in self.reduced] for row in rows]
        return math.fsum(_dot(a, b) for a, b in zip(images, rows, strict=True))

    @_equation("EQ-POSE-SYNC-003")
    def minimized(
        self, point: list[Rows], max_iterations: int
    ) -> tuple[list[Rows], int]:
        """Return a local minimum from Newton's method with a bounded step.

        References:
            [EQ-POSE-SYNC-003]. No other equation is evaluated.

        """
        n = self.count
        value = self.value(point)
        damping = 0.0
        for step in range(1, max_iterations + 1):
            gradient, hessian = self._slopes(point)
            size = max(map(abs, gradient))
            if size <= 1e-13 * self.scale:
                return point, step
            while True:
                rows = [
                    [v + damping if i == j else v for j, v in enumerate(row[3:])]
                    for i, row in enumerate(hessian[3:])
                ]
                move = _solved(rows, [-g for g in gradient[3:]])
                if move is not None:
                    trial = [point[0]] + [
                        _turned(point[i], move[3 * i - 3 : 3 * i]) for i in range(1, n)
                    ]
                    found = self.value(trial)
                    if found <= value + 1e-13 * (1.0 + abs(value)):
                        break
                damping = max(4.0 * damping, 1e-3 * self.scale)
                if damping > 1e12 * self.scale:
                    return point, step
            settled = max(map(abs, move)) <= 1e-12
            point, value = trial, found
            damping = 0.0 if damping < 1e-2 * self.scale else 0.25 * damping
            if settled:
                return point, step
        return point, max_iterations

    @_equation("EQ-POSE-SYNC-003")
    def _slopes(self, point: Sequence[Rows]) -> tuple[list[float], Rows]:
        """Return gradient and second derivatives for ``R_i exp(w_i)``.

        With ``E = R_j' R_i`` and the block ``C`` of the matrix, ``-tr(E [a] C [b])`` is
        ``-a' W b``, ``W = (<E, C> - tr E tr C) I - E C' + tr(E) C' + tr(C) E - C' E``.

        References:
            [EQ-POSE-SYNC-003]. No other equation is evaluated.

        """
        n = self.count
        rows = _joined_rows(point)
        images = [[_dot(c, row) for c in self.reduced] for row in rows]
        gradient: list[float] = []
        hessian = [[0.0] * (3 * n) for _ in range(3 * n)]
        for i in range(n):
            own = point[i]
            block = [row[3 * i : 3 * i + 3] for row in images]
            b = [
                [math.fsum(own[k][p] * block[k][q] for k in range(3)) for q in range(3)]
                for p in range(3)
            ]
            gradient += [
                2.0 * (b[2][1] - b[1][2]),
                2.0 * (b[0][2] - b[2][0]),
                2.0 * (b[1][0] - b[0][1]),
            ]
            trace = b[0][0] + b[1][1] + b[2][2]
            for p in range(3):
                for q in range(3):
                    v = b[p][q] + b[q][p] - (2.0 * trace if p == q else 0.0)
                    hessian[3 * i + p][3 * i + q] += v
            for j in range(i + 1):
                c = [row[3 * j : 3 * j + 3] for row in self.reduced[3 * i : 3 * i + 3]]
                other = point[j]
                e = [
                    [
                        math.fsum(other[k][p] * own[k][q] for k in range(3))
                        for q in range(3)
                    ]
                    for p in range(3)
                ]
                te = e[0][0] + e[1][1] + e[2][2]
                tc = c[0][0] + c[1][1] + c[2][2]
                both = math.fsum(e[p][q] * c[p][q] for p in range(3) for q in range(3))
                for p in range(3):
                    for q in range(3):
                        v = te * c[q][p] + tc * e[p][q]
                        for k in range(3):
                            v -= e[p][k] * c[q][k] + c[k][p] * e[k][q]
                        if p == q:
                            v += both - te * tc
                        hessian[3 * i + p][3 * j + q] -= 2.0 * v
                        if j < i:
                            hessian[3 * j + q][3 * i + p] -= 2.0 * v
        return gradient, hessian

    @_equation("EQ-POSE-SYNC-003")
    def relaxed(self, point: list[Rows]) -> list[Rows]:
        """Return a minimum with more than three rows from moves of one node at a time.

        Points are lists of three columns for each node here.

        References:
            [EQ-POSE-SYNC-003]. No other equation is evaluated.

        """
        n = self.count
        rank = len(point[0][0])
        point = [_orthonormal_columns(b) for b in point]
        rows = [[c[r] for b in point for c in b] for r in range(rank)]
        value = math.inf
        for sweep in range(4000):
            total = 0.0
            for i in range(n):
                here = slice(3 * i, 3 * i + 3)
                for row in rows:
                    row[here] = (0.0, 0.0, 0.0)
                pull = [
                    [-_dot(line, row) for row in rows] for line in self.reduced[here]
                ]
                columns, size = _polar_columns(pull)
                total -= size
                for r, row in enumerate(rows):
                    row[here] = [c[r] for c in columns]
            if sweep and abs(value - total) <= 1e-13 * (1.0 + abs(total)):
                break
            value = total
        return [[[row[3 * i + k] for row in rows] for k in range(3)] for i in range(n)]

    @_equation("EQ-POSE-SYNC-003")
    def rounded(self, point: Sequence[Rows]) -> list[Rows]:
        """Return rotations near a point with more than three rows.

        References:
            [EQ-POSE-SYNC-003]. No other equation is evaluated.

        """
        columns = [c for b in point for c in b]
        rank = len(columns[0])
        square = tuple(
            tuple(math.fsum(c[p] * c[q] for c in columns) for q in range(rank))
            for p in range(rank)
        )
        values, vectors = symmetric_eigen(_even(square))
        order = sorted(range(rank), key=lambda i: -values[i])[:3]
        rows = [
            [math.fsum(vectors[p][k] * c[p] for p in range(rank)) for c in columns]
            for k in order
        ]
        return [_rows_of(x) for x in _nearest_rotations(rows)]

    # -- Proofs.

    @_equation("EQ-POSE-SYNC-001")
    def positions(self, point: Sequence[Rows]) -> list[list[float]]:
        """Return the best positions of the nodes after the first one, in ``unit``.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        k = self.shift
        found = []
        for row in _joined_rows(point):
            force = tuple(-_dot(self.matrix[i][k:], row) for i in range(k))
            found.append(list(_solution(self._lower, force)))
        return found

    @_equation("EQ-POSE-SYNC-002")
    def upper_bound(self, point: Sequence[Rows]) -> float:
        """Return a proved upper bound of the cost of the elements that are returned.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        elements = self.elements(point)
        total = Interval(0.0)
        turns = [_exact_rotation(x) for x in elements]
        for m in self.measurements:
            q = _exact_rotation(m.measured)
            a, b = turns[m.first], turns[m.second]
            part = Interval(0.0)
            for p in range(3):
                for c in range(3):
                    rest = b[p][c]
                    for k in range(3):
                        rest = rest - a[p][k] * q[k][c]
                    part = part + rest * rest
            total = total + 0.5 * part / (Interval(m.angle_deviation) ** 2)
            if m.position_deviation < math.inf:
                part = Interval(0.0)
                for p in range(3):
                    rest = Interval(elements[m.second].data[4 + p])
                    rest = rest - elements[m.first].data[4 + p]
                    for k in range(3):
                        rest = rest - a[p][k] * m.measured.data[4 + k]
                    part = part + rest * rest
                total = total + part / (Interval(m.position_deviation) ** 2)
        return total.hi

    @_equation("EQ-POSE-SYNC-002")
    def lower_bound(self, point: Sequence[Rows]) -> tuple[float, Rows]:
        """Return a proved lower bound from the multipliers of rotations.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        return self.lower_bound_of(_columns(point))

    @_equation("EQ-POSE-SYNC-002")
    def lower_bound_of(self, columns: Sequence[Rows]) -> tuple[float, Rows]:
        """Return a proved lower bound of the cost and the multipliers behind it.

        ``F >= sum_i tr(L_i) - 3 n e`` if ``M - diag(0, L) + e diag(0, I)`` has no
        negative eigenvalue.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        flat = [c for b in columns for c in b]
        rank = len(flat[0])
        multipliers = [[0.0] * 3 for _ in range(3 * self.count)]
        for i in range(self.count):
            force = [
                [
                    _dot(self.reduced[3 * i + a], [c[r] for c in flat])
                    for r in range(rank)
                ]
                for a in range(3)
            ]
            for a in range(3):
                for b in range(a + 1):
                    v = 0.5 * (
                        _dot(force[a], flat[3 * i + b])
                        + _dot(force[b], flat[3 * i + a])
                    )
                    multipliers[3 * i + a][b] = v
                    multipliers[3 * i + b][a] = v
        trace = Interval(0.0)
        for i, row in enumerate(multipliers):
            trace = trace + row[i % 3]
        slack = self._smallest(multipliers)
        for _ in range(40):
            if self._holds(self._shifted(multipliers, slack)):
                bound = trace - 3.0 * Interval(slack) * self.count
                return bound.lo, multipliers
            slack *= 2.0
        return -math.inf, multipliers

    @_equation("EQ-POSE-SYNC-002")
    def _shifted(self, multipliers: Rows, slack: float) -> list[list[Interval]]:
        """Return ``M - diag(0, L) + slack diag(0, I)``.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        rows = [list(row) for row in self.exact]
        for i, row in enumerate(multipliers):
            for b, v in enumerate(row):
                j = i - i % 3 + b
                p, q = self.shift + i, self.shift + j
                rows[p][q] = rows[p][q] - v
            p = self.shift + i
            rows[p][p] = rows[p][p] + slack
        return rows

    @_equation("EQ-POSE-SYNC-002")
    def _holds(self, rows: list[list[Interval]]) -> bool:
        """Prove that a matrix has no negative eigenvalue.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        middle = [[v.midpoint for v in row] for row in rows]
        # The rounding errors of the proof are below this number.
        trace = math.fsum(abs(row[i]) for i, row in enumerate(middle))
        least = 40.0 * (len(rows) + 4) * _UNIT * trace
        if _factor(middle, -least) is None:
            return False
        return smallest_eigenvalue_bound(rows, least) >= 0.0

    @_equation("EQ-POSE-SYNC-002")
    def _smallest(self, multipliers: Rows) -> float:
        """Return a guess of the slack that the proof needs.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        rows = [list(row) for row in self.reduced]
        for i, row in enumerate(multipliers):
            for b, v in enumerate(row):
                rows[i][i - i % 3 + b] -= v
        n = len(rows)
        least = 4e-16 * n * n * self.scale
        if _factor(rows, least) is not None:
            return least
        low, high = least, 4.0 * self.scale
        while _factor(rows, high) is None:
            high *= 4.0
        while high > 1.05 * low:
            middle = math.sqrt(low * high)
            if _factor(rows, middle) is None:
                low = middle
            else:
                high = middle
        return 1.01 * high

    @_equation("EQ-POSE-SYNC-002")
    def radius(self, point: Sequence[Rows], multipliers: Rows, cost: float) -> float:
        """Return a proved bound of the angles to all other best solutions.

        If ``S + (w/n) diag(0, V'V) - r diag(0, I)`` has no negative eigenvalue, then
        every best solution ``U`` satisfies ``|U V'|^2 >= n (3 n r - d)/w`` with
        ``d = F(V) - tr L``.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        n = self.count
        rows = _joined_rows(point)
        trace = Interval(0.0)
        for i, row in enumerate(multipliers):
            trace = trace + row[i % 3]
        rest = max(0.0, (Interval(cost) - trace).hi)
        square = [
            [math.fsum(row[p] * row[q] for row in rows) / n for q in range(3 * n)]
            for p in range(3 * n)
        ]
        middle = [list(row) for row in self.reduced]
        for i, row in enumerate(multipliers):
            for b, v in enumerate(row):
                middle[i][i - i % 3 + b] -= v
        weight = self.scale
        margin = max(1e-9, 1e4 * self.size**2 * _UNIT)
        while 3.0 * n * weight > rest:
            keep = weight * (1.0 - margin)
            trial = [
                [a + weight * b for a, b in zip(r, t, strict=True)]
                for r, t in zip(middle, square, strict=True)
            ]
            if _factor(trial, -keep) is None:
                weight *= 0.7
                continue
            exact = self._shifted(multipliers, -keep)
            for p in range(3 * n):
                for q in range(3 * n):
                    total = Interval(0.0)
                    for row in rows:
                        total = total + Interval(row[p]) * row[q]
                    i, j = self.shift + p, self.shift + q
                    exact[i][j] = exact[i][j] + total * weight / n
            if self._holds(exact):
                return self._angle(keep, weight, rest)
            margin *= 10.0
            if margin > 1e-3:
                break
        return math.inf

    @_equation("EQ-POSE-SYNC-002")
    def _angle(self, keep: float, weight: float, rest: float) -> float:
        """Return the largest angle that ``|U V'|^2 >= n (3 n r - d)/w`` allows.

        References:
            [EQ-POSE-SYNC-002]. No other equation is evaluated.

        """
        n = self.count
        # The rows of the point are rotations up to a few units of rounding.
        size = (Interval(3 * n) * keep - rest) / weight / n
        share = 1.0 - size.lo / 3.0 + 1e-14 * n
        if 3.0 * share >= 1.0:
            return math.inf
        distance = 6.0 * n * (1.0 - math.sqrt(1.0 - 3.0 * share)) + 1e-14 * n
        if distance >= 8.0:
            return math.inf
        return 2.0 * math.asin(math.sqrt(distance / 8.0)) * (1.0 + 1e-12)

    @_equation("EQ-POSE-SYNC-001")
    def elements(self, point: Sequence[Rows]) -> tuple[GroupElement, ...]:
        """Return the elements, moved so that the first one is the identity.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        turns = [SO3.from_matrix(b) for b in point]
        back = turns[0].inverse()
        moved = [SO3.identity()] + [back @ t for t in turns[1:]]
        if not self.with_positions:
            return tuple(moved)
        places = self.positions(point)
        found = [SE3.identity()]
        for i, turn in enumerate(moved[1:]):
            place = back.act([self.unit * row[i] for row in places])
            found.append(GroupElement(SE3, (*turn.data, *place)))
        return tuple(found)


@_equation("EQ-POSE-SYNC-003")
@_source("REF-ROSEN-ETAL-2019", where=None, relation="background")
def spectral_guess(measurements: Sequence[RelativePose]) -> list[GroupElement]:
    """Return rotations from the smallest eigenvectors of the sparse matrix.

    The exact solution for measurements without errors. The cost grows like that of a
    sparse factorization.

    Raises:
        ValueError: If the nodes are not connected.

    References:
        [EQ-POSE-SYNC-003], [REF-ROSEN-ETAL-2019].

    """
    count = 1 + max(max(m.first, m.second) for m in measurements)
    if not _connected(count, [(m.first, m.second) for m in measurements]):
        raise ValueError("the measured attitudes do not connect all nodes")
    n = 3 * count
    degrees = [0.0] * count
    entries = []
    for m in measurements:
        weight = 0.5 / m.angle_deviation**2
        degrees[m.first] += weight
        degrees[m.second] += weight
        turn = SO3.rotation(SO3.element(m.measured.data[:4]))
        for a in range(3):
            for b in range(3):
                p, q = 3 * m.first + a, 3 * m.second + b
                v = -weight * float(turn[a][b])
                entries += [(p, q, v), (q, p, v)]
    shift = 1e-7 * max(degrees)
    entries += [(i, i, degrees[i // 3] + shift) for i in range(n)]
    factor = sparse_cholesky(from_triplets((n, n), entries), "min_degree")
    basis = [[1.0 if i % 3 == k else 0.0 for i in range(n)] for k in range(3)] + [
        [math.sin(1.0 + 7.0 * i * (k + 1)) for i in range(n)] for k in range(2)
    ]
    for _ in range(30):
        images = [factor.solve(v) for v in basis]
        basis = images
        _orthonormalize(basis)
    images = [factor.solve(v) for v in basis]
    small = tuple(tuple(_dot(v, w) for w in images) for v in basis)
    values, vectors = symmetric_eigen(_even(small))
    order = sorted(range(len(basis)), key=lambda i: -values[i])[:3]
    rows = [
        [math.fsum(vectors[k][c] * v[i] for k, v in enumerate(basis)) for i in range(n)]
        for c in order
    ]
    return _nearest_rotations(rows)


@_equation("EQ-POSE-SYNC-003")
def _nearest_rotations(rows: Rows) -> list[GroupElement]:
    """Return the nearest rotations of the blocks of a matrix with three rows.

    References:
        [EQ-POSE-SYNC-003]. No other equation is evaluated.

    """
    count = len(rows[0]) // 3
    blocks = [[row[3 * i : 3 * i + 3] for row in rows] for i in range(count)]
    sign = math.fsum(math.copysign(1.0, _determinant(b)) for b in blocks)
    if sign < 0.0:
        blocks = [[[-v for v in row] for row in b] for b in blocks]
    found = []
    for b in blocks:
        size = math.sqrt(math.fsum(v * v for row in b for v in row)) or 1.0
        law = MatrixFisher(tuple(tuple(v / size for v in row) for row in b))
        found.append(law.mode)
    return found


@_equation("EQ-POSE-SYNC-001")
def _connected(count: int, pairs: Sequence[tuple[int, int]]) -> bool:
    """Return whether pairs of nodes connect all nodes.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    parent = list(range(count))

    @_equation("EQ-POSE-SYNC-001")
    def root(i: int) -> int:
        """Return the representative of the part of a node.

        References:
            [EQ-POSE-SYNC-001]. No other equation is evaluated.

        """
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    return len({root(i) for i in range(count)}) == 1


@_equation("EQ-POSE-SYNC-002")
def _exact_rotation(x: GroupElement) -> list[list[Interval]]:
    """Return the matrix of the quaternion after an exact normalization.

    References:
        [EQ-POSE-SYNC-002]. No other equation is evaluated.

    """
    w, a, b, c = (Interval(v) for v in x.data[:4])
    size = w * w + a * a + b * b + c * c
    aa, bb, cc = a * a, b * b, c * c
    ab, ac, bc = a * b, a * c, b * c
    wa, wb, wc = w * a, w * b, w * c
    one = Interval(1.0)
    return [
        [one - 2.0 * (bb + cc) / size, 2.0 * (ab - wc) / size, 2.0 * (ac + wb) / size],
        [2.0 * (ab + wc) / size, one - 2.0 * (aa + cc) / size, 2.0 * (bc - wa) / size],
        [2.0 * (ac - wb) / size, 2.0 * (bc + wa) / size, one - 2.0 * (aa + bb) / size],
    ]


@_equation("EQ-POSE-SYNC-001")
def _rows_of(x: GroupElement) -> Rows:
    """Return the rotation matrix as lists.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    return [list(map(float, row)) for row in SO3.rotation(x)]


@_equation("EQ-POSE-SYNC-001")
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the sum of the products.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    total: float = sum(map(mul, a, b))
    return total


@_equation("EQ-POSE-SYNC-001")
def _solution(lower: Matrix, force: Vector) -> Vector:
    """Return the solution of ``L L' x = b``.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    return solve_upper(transpose(lower), solve_lower(lower, force))


@_equation("EQ-POSE-SYNC-001")
def _joined_rows(point: Sequence[Rows]) -> Rows:
    """Return the three long rows of all nodes.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    return [[v for b in point for v in b[k]] for k in range(3)]


@_equation("EQ-POSE-SYNC-001")
def _columns(point: Sequence[Rows]) -> list[Rows]:
    """Return the columns of the matrix of each node.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    return [[[row[k] for row in b] for k in range(3)] for b in point]


@_equation("EQ-POSE-SYNC-001")
def _turned(rows: Rows, motion: Sequence[float]) -> Rows:
    """Return ``R exp(w)`` as lists.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    turn = SO3.rotation(SO3.exp(tuple(motion)))
    product = [
        [math.fsum(row[k] * turn[k][j] for k in range(3)) for j in range(3)]
        for row in rows
    ]
    return _rows_of(SO3.from_matrix(product))


@_equation("EQ-POSE-SYNC-001")
def _determinant(b: Rows) -> float:
    """Return the determinant of a matrix with three rows.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    return (
        b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0])
    )


@_equation("EQ-POSE-SYNC-003")
def _orthonormalize(vectors: Rows) -> None:
    """Make vectors orthonormal, in place.

    References:
        [EQ-POSE-SYNC-003]. No other equation is evaluated.

    """
    for i, v in enumerate(vectors):
        for _ in range(2):
            for w in vectors[:i]:
                share = _dot(v, w)
                for k, x in enumerate(w):
                    v[k] -= share * x
        size = math.sqrt(_dot(v, v))
        for k in range(len(v)):
            v[k] /= size


@_equation("EQ-POSE-SYNC-003")
def _orthonormal_columns(block: Rows) -> Rows:
    """Return three orthonormal columns near the given ones.

    References:
        [EQ-POSE-SYNC-003]. No other equation is evaluated.

    """
    copy = [list(c) for c in block]
    _orthonormalize(copy)
    return copy


@_equation("EQ-POSE-SYNC-003")
def _polar_columns(pull: Rows) -> tuple[Rows, float]:
    """Return the orthonormal columns ``Y`` with the largest ``<Y, G>`` and its value.

    References:
        [EQ-POSE-SYNC-003]. No other equation is evaluated.

    """
    square = tuple(tuple(_dot(a, b) for b in pull) for a in pull)
    values, vectors = symmetric_eigen(_even(square))
    roots = [math.sqrt(max(v, 0.0)) for v in values]
    least = 1e-12 * max(roots)
    inverse = [1.0 / max(r, least or 1.0) for r in roots]
    mixed = [
        [
            math.fsum(vectors[a][k] * inverse[k] * vectors[b][k] for k in range(3))
            for b in range(3)
        ]
        for a in range(3)
    ]
    rank = len(pull[0])
    columns = [
        [math.fsum(mixed[a][b] * pull[b][r] for b in range(3)) for r in range(rank)]
        for a in range(3)
    ]
    _orthonormalize(columns)
    return columns, 2.0 * math.fsum(roots)


@_equation("EQ-POSE-SYNC-001")
def _even(matrix: Matrix) -> Matrix:
    """Return the symmetric part.

    References:
        [EQ-POSE-SYNC-001]. No other equation is evaluated.

    """
    n = len(matrix)
    return tuple(
        tuple(0.5 * (matrix[i][j] + matrix[j][i]) for j in range(n)) for i in range(n)
    )


@_equation("EQ-POSE-SYNC-002")
def _factor(rows: Rows, shift: float) -> Matrix | None:
    """Return the factor of Cholesky of a shifted matrix, or ``None``.

    References:
        [EQ-POSE-SYNC-002]. No other equation is evaluated.

    """
    try:
        return cholesky(
            tuple(
                tuple(v + shift if i == j else v for j, v in enumerate(row))
                for i, row in enumerate(rows)
            )
        )
    except ValueError:
        return None


@_equation("EQ-POSE-SYNC-003")
def _solved(rows: Rows, force: Sequence[float]) -> list[float] | None:
    """Return the solution of a system with a positive definite matrix, or ``None``.

    References:
        [EQ-POSE-SYNC-003]. No other equation is evaluated.

    """
    n = len(rows)
    even = [[0.5 * (rows[i][j] + rows[j][i]) for j in range(n)] for i in range(n)]
    lower = _factor(even, 0.0)
    if lower is None:
        return None
    return list(_solution(lower, tuple(force)))
