"""Equations of Lyapunov and Riccati for large sparse systems.

The solution of both equations is a covariance or a cost. For systems with few inputs or
outputs it is close to a matrix of low rank, and only a factor of it is computed. The
approximation lies below the solution, and the residual is known in every step.

References:
    [REF-PENZL-1999], [REF-LI-WHITE-2002], [REF-BENNER-KURSCHNER-SAAK-2013],
    [REF-BENNER-ETAL-2018].

"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.numerics.linalg import cholesky, symmetric_eigen
from uncertis.numerics.matrix_equations.coercivity import decay_rate
from uncertis.numerics.matrix_equations.columns import (
    UNIT,
    Columns,
    combined,
    gram,
    inner,
    orthonormal,
    size,
    small_solution,
    square_norm,
)
from uncertis.numerics.matrix_equations.dense import triangle
from uncertis.numerics.matrix_equations.shifted import (
    Rows,
    ShiftedSystem,
    Sparse,
    reused_cycle,
    shift_cycle,
)


@dataclass(frozen=True)
class LowRankSolution:
    """A factor ``Z`` with ``Z Z'`` below the solution ``X`` of the equation.

    Args:
        factor: The columns of ``Z``.
        residual: Bound of the norm of the residual, divided by that of ``B B'``.
        error: Bound of the largest eigenvalue of ``X - Z Z'``; with a mass matrix ``M``
            of ``M^(1/2) (X - Z Z') M^(1/2)``. Nothing if no rate of decay was proved.
        gain: For the equation of Riccati the columns of ``K = M X B``, so that
            ``u = -K' x`` is the feedback. Otherwise empty.
        shifts: The shifts that were used. A complex one stands for a pair.
        converged: Whether the residual is below the tolerance.

    References:
        [EQ-MATEQ-ADI-001], [EQ-MATEQ-ADI-003]. No other equation is evaluated.

    """

    factor: tuple[tuple[float, ...], ...]
    residual: float
    error: float | None
    gain: tuple[tuple[float, ...], ...]
    shifts: tuple[complex, ...]
    converged: bool
    _system: ShiftedSystem = field(repr=False, compare=False)
    _doubt: float = field(repr=False, compare=False)

    @property
    @_equation("EQ-MATEQ-ADI-001")
    def rank(self) -> int:
        """Return the number of columns of the factor.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        return len(self.factor)

    @_equation("EQ-MATEQ-ADI-001")
    def image(self, vector: Sequence[float]) -> list[float]:
        """Return ``Z Z' v``.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        if len(vector) != self._system.size:
            raise ValueError("the vector does not fit")
        total = [0.0] * len(vector)
        for z in self.factor:
            share = inner(z, vector)
            total = [x + share * y for x, y in zip(total, z, strict=True)]
        return total

    @_equation("EQ-MATEQ-ADI-003")
    def quadratic(self, vector: Sequence[float]) -> tuple[float, float]:
        """Return a lower and an upper bound of ``c' X c``.

        For a covariance ``X`` this is the variance of ``c' x``.

        Raises:
            ValueError: If no rate of decay is known, so that there is no upper bound.

        References:
            [EQ-MATEQ-ADI-003]. No other equation is evaluated.

        """
        if self.error is None:
            raise ValueError(
                "there is no upper bound: the energy of the system need not fall"
            )
        if len(vector) != self._system.size:
            raise ValueError("the vector does not fit")
        value = math.fsum(inner(z, vector) ** 2 for z in self.factor)
        weight = inner(vector, self._system.lightened([list(vector)])[0])
        room = self.error * weight * (1.0 + 1e-9)
        # The small part of the residual that is not semidefinite has either sign.
        noise = 4.0 * (len(vector) + self.rank + 2) * UNIT * value
        return max(value - noise - self._doubt * weight, 0.0), value + noise + room

    @_equation("EQ-MATEQ-ADI-001")
    def diagonal(self) -> tuple[float, ...]:
        """Return the diagonal of ``Z Z'``.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        total = [0.0] * self._system.size
        for z in self.factor:
            total = [x + y * y for x, y in zip(total, z, strict=True)]
        return tuple(total)


@_equation("EQ-MATEQ-ADI-001")
@_equation("EQ-MATEQ-ADI-002")
@_equation("EQ-MATEQ-ADI-003")
@_source("REF-LI-WHITE-2002", where=None, relation="background")
@_source("REF-BENNER-KURSCHNER-SAAK-2013", where=None, relation="background")
def low_rank_lyapunov(
    state: Rows | Sparse | ShiftedSystem,
    inputs: Rows,
    *,
    mass: Rows | Sparse | None = None,
    turned: bool = False,
    decay: float | None = None,
    tolerance: float = 1e-10,
    shifts: int | Sequence[complex] = 8,
    max_steps: int = 200,
) -> LowRankSolution:
    """Solve ``A X M + M X A' + B B' = 0`` for a stable system with few inputs.

    ``X`` is the stationary covariance of ``M dx = A x dt + B dW`` and the
    controllability Gramian of ``M x' = A x + B u``.

    Args:
        state: The stable matrix ``A``, sparse or as rows. A ``ShiftedSystem`` keeps its
            factorizations for the next equation.
        inputs: The matrix ``B``, one row per state.
        mass: The symmetric positive definite matrix ``M``; one if it is left out.
        turned: Solve ``A' X M + M X A + B B' = 0`` instead. With ``C'`` for ``B`` its
            solution is the observability Gramian.
        decay: A proved rate of decay, as from ``decay_rate``. If it is left out, it is
            computed.
        tolerance: Largest norm of the residual relative to that of ``B B'``.
        shifts: Number of shifts, each of which needs one factorization, or the shifts.
        max_steps: Largest number of steps.

    Raises:
        ValueError: If shapes do not fit or the matrix is not stable.
        ArithmeticError: If the iteration grows.

    References:
        [EQ-MATEQ-ADI-001], [EQ-MATEQ-ADI-002], [EQ-MATEQ-ADI-003], [REF-LI-WHITE-2002],
        [REF-BENNER-KURSCHNER-SAAK-2013]. No other equation is evaluated.

    """
    system = _shifted(state, mass)
    return _solved(
        system,
        _tall(inputs, system.size),
        [],
        turned=turned,
        rate=_rate(system, decay),
        tolerance=tolerance,
        shifts=shifts,
        max_steps=max_steps,
    )


@_equation("EQ-MATEQ-ADI-001")
@_equation("EQ-MATEQ-ADI-002")
@_equation("EQ-MATEQ-ADI-003")
@_source("REF-BENNER-ETAL-2018", where=None, relation="background")
@_source("REF-BENNER-LI-PENZL-2008", where=None, relation="background")
def low_rank_riccati(
    state: Rows | Sparse | ShiftedSystem,
    inputs: Rows,
    outputs: Rows,
    *,
    mass: Rows | Sparse | None = None,
    decay: float | None = None,
    tolerance: float = 1e-10,
    shifts: int | Sequence[complex] = 8,
    max_steps: int = 200,
) -> LowRankSolution:
    """Solve ``A' X M + M X A - M X B B' X M + C' C = 0`` for a stable system.

    ``u = -B' X M x`` is the feedback for ``M x' = A x + B u`` with the smallest cost
    ``int |C x|^2 + |u|^2 dt``, which is ``x' M X M x`` for the start ``x``.

    Args:
        state: The stable matrix ``A``, sparse or as rows. A ``ShiftedSystem`` keeps its
            factorizations for the next equation.
        inputs: The matrix ``B``, one row per state.
        outputs: The matrix ``C``, one column per state.
        mass: The symmetric positive definite matrix ``M``; one if it is left out.
        decay: A proved rate of decay of the system without control. If it is left out,
            it is computed.
        tolerance: Largest norm of the residual relative to that of ``C' C``.
        shifts: Number of shifts, each of which needs one factorization, or the shifts.
        max_steps: Largest number of steps.

    Raises:
        ValueError: If shapes do not fit or the matrix is not stable.
        ArithmeticError: If the iteration grows.

    References:
        [EQ-MATEQ-ADI-001], [EQ-MATEQ-ADI-002], [EQ-MATEQ-ADI-003],
        [REF-BENNER-ETAL-2018], [REF-BENNER-LI-PENZL-2008]. No other equation is
        evaluated.

    """
    system = _shifted(state, mass)
    columns = [list(map(float, row)) for row in outputs]
    if not columns or any(len(c) != system.size for c in columns):
        raise ValueError("the outputs do not fit to the state")
    return _solved(
        system,
        columns,
        _tall(inputs, system.size),
        turned=True,
        rate=_rate(system, decay),
        tolerance=tolerance,
        shifts=shifts,
        max_steps=max_steps,
    )


@_equation("EQ-MATEQ-ADI-001")
def _shifted(
    state: Rows | Sparse | ShiftedSystem, mass: Rows | Sparse | None
) -> ShiftedSystem:
    """Return the matrices with their factorizations.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    if not isinstance(state, ShiftedSystem):
        return ShiftedSystem(state, mass)
    if mass is not None:
        raise ValueError("the shifted system already has a mass matrix")
    return state


@_equation("EQ-MATEQ-ADI-001")
def _tall(rows: Rows, count: int) -> Columns:
    """Return the columns of a matrix that is given by its rows.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    if len(rows) != count or len({len(row) for row in rows}) != 1 or not len(rows[0]):
        raise ValueError("the inputs do not fit to the state")
    return [list(map(float, c)) for c in zip(*rows, strict=True)]


@_equation("EQ-MATEQ-DECAY-001")
def _rate(system: ShiftedSystem, given: float | None) -> float | None:
    """Return a proved rate of decay, or nothing if the energy need not fall.

    References:
        [EQ-MATEQ-DECAY-001]. No other equation is evaluated.

    """
    if given is not None:
        return positive_real(given, "decay")
    try:
        return decay_rate(system)
    except ValueError:
        return None


@_equation("EQ-MATEQ-ADI-001")
def _solved(
    system: ShiftedSystem,
    start: Columns,
    control: Columns,
    *,
    turned: bool = False,
    rate: float | None = None,
    tolerance: float = 1e-10,
    shifts: int | Sequence[complex] = 8,
    max_steps: int = 200,
) -> LowRankSolution:
    """Solve ``F X M + M X F' - M X G G' X M + R R' = 0`` with ``F = A`` or ``A'``.

    ``start`` holds the columns of ``R`` and ``control`` those of ``G``.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    positive_real(tolerance, "tolerance")
    limit = integer_at_least(max_steps, "max_steps", minimum=1)
    if any(not math.isfinite(v) for c in (*start, *control) for v in c):
        raise ValueError("the matrices must be finite")
    scale = square_norm(start)
    if scale == 0.0:
        raise ValueError("the right-hand side is zero")
    if isinstance(shifts, int):
        count = integer_at_least(shifts, "shifts", minimum=1)
        cycle = reused_cycle(
            system, system.poles(start, turned), count, math.sqrt(tolerance)
        )
    else:
        cycle = [complex(p) for p in shifts]
        if not cycle or not all(cmath.isfinite(p) and p.real < 0.0 for p in cycle):
            raise ValueError("shifts must be finite with negative real parts")
    work = _Descent(system, start, control, turned)
    before = work.residual()
    used: list[complex] = []
    place = 0
    while len(used) < limit and work.residual() > tolerance * scale:
        work.step(cycle[place])
        used.append(cycle[place])
        place = (place + 1) % len(cycle)
        if place:
            continue
        now = work.residual()
        if not now <= 1e12 * scale:
            raise ArithmeticError("the iteration grows; the system is not stable")
        if work.doubt > 0.5 * now:
            break
        if now > 0.05 * before and isinstance(shifts, int):
            recent = orthonormal(work.factor[-2 * len(cycle) * len(start) :])
            cycle = shift_cycle(work.projected(recent), count, math.sqrt(tolerance))
        before = now
    residual = work.residual()
    error, doubt = None, 0.0
    if rate is not None:
        remainder, rest = work.weighted_residual()
        share = work.reach_of_error(rate, remainder + rest)
        if share is not None:
            error, doubt = (remainder + rest) * share, rest * share
    factor = work.factor
    if len(factor) > system.size:
        # A triangular factor has no more columns than rows.
        factor = [list(c) for c in zip(*triangle(factor), strict=True)]
    return LowRankSolution(
        tuple(tuple(z) for z in factor),
        residual / scale,
        error,
        tuple(tuple(k) for k in work.gain),
        tuple(used),
        residual <= tolerance * scale,
        system,
        doubt,
    )


class _Descent:
    """The state of the iteration: the factor, the remainder and the gain.

    After every step ``Z Z'`` solves the equation up to ``W W'`` and a rest that comes
    from inexact linear solutions and from rounding. ``doubt`` bounds the norm of the
    rest.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """

    @_equation("EQ-MATEQ-ADI-001")
    def __init__(
        self, system: ShiftedSystem, start: Columns, control: Columns, turned: bool
    ) -> None:
        """Store the problem.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        self.system, self.control, self.turned = system, control, turned
        self.remainder = [list(c) for c in start]
        self.factor: Columns = []
        self.gain: Columns = [[0.0] * system.size for _ in control]
        self.doubt = 0.0
        self.slack = 0.0

    @_equation("EQ-MATEQ-ADI-001")
    def residual(self) -> float:
        """Return a bound of the norm of the residual.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        return square_norm(self.remainder) * (1.0 + 1e-12) + self.doubt

    @_equation("EQ-MATEQ-ADI-003")
    def weighted_residual(self) -> tuple[float, float]:
        """Return the norms of the two parts of ``M^(-1/2) (W W' + rest) M^(-1/2)``.

        References:
            [EQ-MATEQ-ADI-003]. No other equation is evaluated.

        """
        top = _paired(self.remainder, self.system.lightened(self.remainder))
        return top, self.doubt / self.system.lightest()

    @_equation("EQ-MATEQ-ADI-003")
    def reach_of_error(self, rate: float, residual: float) -> float | None:
        """Return ``c`` such that a residual of norm ``r`` changes ``X`` by ``c r``.

        Without control ``c = 1/(2 a)`` for the rate ``a``. With it the energy
        ``|x|^2 + (|G|^2/a) x' X x`` falls along the controlled motion.

        References:
            [EQ-MATEQ-ADI-003]. No other equation is evaluated.

        """
        if not self.control:
            return (1.0 + 1e-9) / (2.0 * rate)
        strength = _paired(self.control, self.system.lightened(self.control))
        height = _paired(self.factor, self.system.weighted(self.factor))
        left = rate - strength * residual / rate
        if left <= 0.0:
            return None
        return (1.0 + strength * height / rate) / left * (1.0 + 1e-9)

    @_equation("EQ-MATEQ-ADI-001")
    def projected(self, basis: Columns) -> list[complex]:
        """Return the eigenvalues of the closed loop in a small space.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        return self.system.projected(
            basis, self.closed(basis, self.system.image(basis, self.turned))
        )

    @_equation("EQ-MATEQ-ADI-001")
    def closed(self, basis: Columns, moved: Columns) -> Columns:
        """Return ``(F - K G') N`` for ``F N``.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        if not self.control:
            return moved
        minus = [[-v for v in row] for row in gram(self.control, basis)]
        return combined(moved, self.gain, minus)

    @_equation("EQ-MATEQ-ADI-001")
    def step(self, shift: complex) -> None:
        """Add the columns for one shift, or for a shift and its conjugate.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        count = len(self.remainder)
        real, imaginary = self._advanced(shift)
        a, b = shift.real, shift.imag
        # The imaginary part is small for a small ``b``; it gets a similar size.
        lift = max(1.0, abs(a / b)) if b else 1.0
        basis = [*real, *([lift * v for v in c] for c in imaginary)]
        # ``(F - K G') N = R E' - M N Gamma`` with a matrix ``Gamma`` of the shift.
        turn = [[a, b * lift], [-b / lift, a]] if imaginary else [[a]]
        width = len(basis)
        gamma = [
            [
                turn[i // count][j // count] if i % count == j % count else 0.0
                for j in range(width)
            ]
            for i in range(width)
        ]
        heavy = self.system.weighted(basis)
        through = gram(self.control, basis)
        moved = self.closed(basis, self.system.image(basis, self.turned))
        gaps = combined(moved, heavy, gamma)
        for k in range(count):
            gaps[k] = [x - y for x, y in zip(gaps[k], self.remainder[k], strict=True)]
        # ``Gamma' T + T Gamma + E E' + (G' N)' (G' N) = 0`` and ``S = T^(-1) = Y Y'``.
        source = [
            [math.fsum(row[i] * row[j] for row in through) for j in range(width)]
            for i in range(width)
        ]
        for k in range(count):
            source[k][k] += 1.0
        half = _inverse_root(_small_weight(turn, source, count))
        weight = gram(half, half)
        fresh = combined(None, basis, half)
        carried = combined(None, heavy, weight)
        # Bounds of what is lost, in the order of the terms in the derivation.
        system, unit = self.system, 2.0 * (self.system.terms + width + 4) * UNIT
        long, added, old = size(basis), size(carried), size(self.remainder)
        seen, gain, tall_ = size(through), size(self.gain), size(heavy)
        reach = system.reach + 2.0 * lift * abs(shift) * system.weight
        lost = size(gaps) + unit * (reach * long + 2.0 * old + gain * seen)
        lost += self.slack * seen
        self.doubt += 2.0 * lost * added
        self.doubt += tall_**2 * _defect(gamma, source, weight)
        blurred = unit * long * size(half)
        self.doubt += (
            2.0 * system.reach * system.weight * (size(fresh) + blurred) * blurred
        )
        blurred = unit * (tall_ * size(weight) + old + added)
        self.doubt += 2.0 * (old + added + blurred) * blurred
        self.slack += (unit * tall_ * size(weight) + unit * added) * seen + unit * gain
        self.factor += fresh
        self.remainder = [
            [x + y for x, y in zip(old, new, strict=True)]
            for old, new in zip(self.remainder, carried, strict=False)
        ]
        if self.control:
            rows = [[row[j] for row in through] for j in range(width)]
            self.gain = combined(self.gain, carried, rows)

    @_equation("EQ-MATEQ-ADI-001")
    def _advanced(self, shift: complex) -> tuple[Columns, Columns]:
        """Return real and imaginary parts of ``(F - K G' + p M)^(-1) R``.

        With ``S = F + p M`` and ``Y = S^(-1) K`` the solution is ``S^(-1) R`` plus
        ``Y (1 - G' Y)^(-1) G' S^(-1) R``.

        References:
            [EQ-MATEQ-ADI-001]. No other equation is evaluated.

        """
        count = len(self.remainder)
        active = [k for k, c in enumerate(self.gain) if any(c)]
        sources = [*self.remainder, *(self.gain[k] for k in active)]
        real, imaginary = self.system.solve(shift, sources, self.turned)
        if not active:
            return real[:count], imaginary[:count]
        controls, m = [self.control[k] for k in active], len(active)
        up = gram(controls, real)
        down = gram(controls, imaginary) if imaginary else [[0.0] * (count + m)] * m
        # Real and imaginary parts of the small system.
        system = [
            [float(i == j) - up[i][count + j] for j in range(m)]
            + [down[i][count + j] for j in range(m)]
            for i in range(m)
        ] + [
            [-down[i][count + j] for j in range(m)]
            + [float(i == j) - up[i][count + j] for j in range(m)]
            for i in range(m)
        ]
        shares = [
            small_solution(
                system, [seen[i][j] for seen in (up, down) for i in range(m)]
            )
            for j in range(count)
        ]
        first = [[share[i] for share in shares] for i in range(m)]
        if not imaginary:
            return combined(real[:count], real[count:], first), []
        second = [[share[m + i] for share in shares] for i in range(m)]
        minus = [[-v for v in row] for row in second]
        parts = [*real[count:], *imaginary[count:]]
        return (
            combined(real[:count], parts, [*first, *minus]),
            combined(imaginary[:count], parts, [*second, *first]),
        )


@_equation("EQ-MATEQ-ADI-003")
def _paired(columns: Columns, images: Columns) -> float:
    """Return a bound of the eigenvalues of ``W' H W`` for the images ``H W``.

    References:
        [EQ-MATEQ-ADI-003]. No other equation is evaluated.

    """
    small = gram(columns, images)
    n = len(small)
    if n > 24:
        # The sum of a row is a bound that costs nothing.
        return max(math.fsum(map(abs, row)) for row in small) * (1.0 + 1e-9)
    even = tuple(
        tuple(0.5 * (small[i][j] + small[j][i]) for j in range(n)) for i in range(n)
    )
    return max(symmetric_eigen(even)[0]) * (1.0 + 1e-9)


@_equation("EQ-MATEQ-ADI-001")
def _small_weight(turn: Columns, source: Columns, count: int) -> Columns:
    """Return ``T`` with ``Gamma' T + T Gamma + Q = 0``.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    width = len(source)
    if len(turn) == 1:
        rate = -2.0 * turn[0][0]
        return [[v / rate for v in row] for row in source]
    # ``(p, q)`` counts the four blocks of ``T``.
    pairs = [(p, q) for p in range(2) for q in range(2)]
    system = [
        [turn[r][p] * (s == q) + turn[s][q] * (r == p) for r, s in pairs]
        for p, q in pairs
    ]
    found = [[0.0] * width for _ in range(width)]
    for i in range(count):
        for j in range(count):
            places = [(i + count * p, j + count * q) for p, q in pairs]
            block = small_solution(system, [-source[x][y] for x, y in places])
            for (x, y), v in zip(places, block, strict=True):
                found[x][y] = v
    return [
        [0.5 * (found[i][j] + found[j][i]) for j in range(width)] for i in range(width)
    ]


@_equation("EQ-MATEQ-ADI-001")
def _inverse_root(matrix: Columns) -> Columns:
    """Return the rows of ``Y`` with ``Y Y' = T^(-1)``, upper triangular.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    root = cholesky(tuple(map(tuple, matrix)))
    n = len(root)
    # ``T = L L'`` gives ``Y = L^(-T)``.
    found = [[0.0] * n for _ in range(n)]
    for j in range(n):
        found[j][j] = 1.0 / root[j][j]
        for i in range(j + 1, n):
            total = math.fsum(root[i][k] * found[j][k] for k in range(j, i))
            found[j][i] = -total / root[i][i]
    return found


@_equation("EQ-MATEQ-ADI-001")
def _defect(gamma: Columns, source: Columns, weight: Columns) -> float:
    """Return the norm of ``Gamma S + S Gamma' + S Q S``, zero without rounding.

    References:
        [EQ-MATEQ-ADI-001]. No other equation is evaluated.

    """
    n = len(weight)
    first = [
        [inner(gamma[i], [row[j] for row in weight]) for j in range(n)]
        for i in range(n)
    ]
    second = [
        [inner(weight[i], [row[j] for row in source]) for j in range(n)]
        for i in range(n)
    ]
    third = [
        [inner(second[i], [row[j] for row in weight]) for j in range(n)]
        for i in range(n)
    ]
    rest = [
        [first[i][j] + first[j][i] + third[i][j] for j in range(n)] for i in range(n)
    ]
    terms = 2.0 * size(first) + size(third)
    return size(rest) + 8.0 * (n + 4) * UNIT * terms
