"""Linear systems whose matrix and right-hand side are trains.

``A x = b`` with ``n^d`` unknowns is solved for the cores of ``x``. With all cores
but one fixed, the system is small; the solvers go through the cores from one end to
the other and back ([EQ-TEN-ALS-001]). They differ in how the ranks are found:

* ``"amen"`` adds a few directions of the present residual to every basis. This is
  the method to start with.
* ``"mals"`` solves for two neighbouring cores at once and splits the result.
* ``"als"`` keeps the ranks of the start. It needs them to be right and can stop at a
  point that is not a solution.

Whatever the iteration believes, the result carries the residual of the returned
train, computed from the matrix and the right-hand side as they were given. Only this
number decides about ``converged``.

Main entry points:
    ``solve_tensor_system``: the solver.
    ``tensor_residual``: ``|b - A x|`` of any train.

Assumptions:
    ``structure`` says what is known about the matrix. ``"definite"``: symmetric and
    positive definite; the small systems then have the same properties and never a
    larger condition number. ``"coercive"``: ``x'A x > 0`` for all ``x``, without
    symmetry; the small systems are regular, but the error is not monotone.
    ``"general"``: any regular matrix. Up to 200 unknowns in plain Python and 4,200 with
    NumPy the system is solved as a whole. For larger ones the normal equations are
    solved, which squares ranks and condition number.

Common pitfalls:
    - A small residual is not a small error. The error can be larger by the condition
      number; ``TensorSolution.error_bound`` needs the smallest singular value.
    - The ranks of the solution can be large although those of ``A`` and ``b`` are
      small. A rank limit then ends the iteration without convergence.

References:
    [EQ-TEN-ALS-001], [EQ-TEN-ALS-003],
    [REF-HOLTZ-ROHWEDDER-SCHNEIDER-2012], [REF-DOLGOV-SAVOSTYANOV-2014].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real, seeded_generator
from uncertis.numerics.tensor._acting import (
    Acting,
    extended,
    extended_side,
    facing,
    local_product,
    local_side,
)
from uncertis.numerics.tensor._kernels import Block, Kernels, active_kernels
from uncertis.numerics.tensor._local import IndefiniteError, LocalSystem
from uncertis.numerics.tensor._sweeps import Working, balanced, split_array
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.train import TensorTrain, Truncation, reduced

__all__ = [
    "IndefiniteError",
    "TensorSolution",
    "solve_tensor_system",
    "tensor_residual",
]

# The product of a matrix with its transpose has the squares of the ranks. A core with
# more numbers than this one is not formed.
_LARGEST_CORE = 200_000_000
# Systems without a structure are solved with all unknowns at once up to these sizes.
_COMPLETE = {"python": 200, "numpy": 4200}

METHODS = ("amen", "mals", "als")
STRUCTURES = ("definite", "coercive", "general")


@dataclass(frozen=True, slots=True)
class TensorSolution:
    """A solution of a linear system in train format, and how good it is.

    Attributes:
        solution: The train.
        residual: ``|b - A x| / |b|`` of this train, computed anew from ``A``,
            ``x`` and ``b``.
        residual_norm: ``|b - A x|``.
        tolerance: The relative residual that was asked for.
        converged: Whether ``residual`` is within the tolerance. This is a statement
            about the residual, not about the error.
        iterations: Sweeps over the cores, or steps of a Krylov method.
        history: The largest relative residual of a small system in every sweep, or
            the relative residual of every step.
        limited: Whether a rank limit cut something off that the tolerance needs.
        products: Number of products with the small matrices, a measure of the work.
        reason: Why the iteration ended.

    References:
        [EQ-TEN-ALS-001], [EQ-TEN-RES-001].

    """

    solution: TensorTrain
    residual: float
    residual_norm: float
    tolerance: float
    converged: bool
    iterations: int
    history: tuple[float, ...] = field(repr=False)
    limited: bool
    products: int
    reason: str

    @_equation("EQ-TEN-RES-001")
    def error_bound(self, smallest: float) -> float:
        """Return a bound of ``|x - A^(-1) b|``.

        Args:
            smallest: A lower bound of the smallest singular value of ``A``. For a
                symmetric positive definite matrix this is the smallest eigenvalue.
                For :meth:`~uncertis.numerics.tensor.TensorMatrix.kronecker_sum` of
                symmetric matrices it is the sum of the smallest eigenvalues of the
                parts.

        Returns:
            ``residual_norm / smallest``. The bound is as good as ``smallest``; the
            rounding errors of the residual itself are not included.

        Raises:
            ValueError: If the value is not positive.

        Equation:
            [EQ-TEN-RES-001].

        References:
            [EQ-TEN-RES-001].

        """
        positive_real(smallest, "smallest")
        if not smallest > 0.0:
            raise ValueError("the smallest singular value must be positive")
        return self.residual_norm / smallest


@_equation("EQ-TEN-RES-001")
@_equation("EQ-TEN-TT-002")
def tensor_residual(
    matrix: TensorMatrix, solution: TensorTrain, right: TensorTrain
) -> float:
    """Return ``|b - A x|`` in the Frobenius norm.

    The difference is formed as a train and made orthogonal, so that the result keeps
    its digits also when it is very small. Rounding errors of about ``1e-15 |A| |x|``
    remain.

    Args:
        matrix: ``A``.
        solution: ``x``.
        right: ``b``.

    Returns:
        The norm of the residual.

    Raises:
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-TEN-RES-001].

    References:
        [EQ-TEN-RES-001], [EQ-TEN-TT-002].

    """
    if solution.shape != matrix.column_shape or right.shape != matrix.row_shape:
        raise ValueError("the shapes of matrix, solution and right side do not fit")
    return _difference(matrix, solution, right).norm()


@_equation("EQ-TEN-RES-001")
def _difference(
    matrix: TensorMatrix, solution: TensorTrain, right: TensorTrain
) -> Working:
    """Return ``b - A x`` in blocks.

    References:
        [EQ-TEN-RES-001].

    """
    acting = matrix.acting()
    x, b = (Working.of(acting.kernels, t.cores) for t in (solution, right))
    return b.minus(acting.applied(x))


@_equation("EQ-TEN-RES-001")
@_equation("EQ-TEN-TT-002")
def residual_train(
    matrix: TensorMatrix,
    solution: TensorTrain,
    right: TensorTrain,
    tolerance: float,
    max_rank: int | None = None,
) -> Truncation:
    """Return the truncated difference ``b - A x`` with its error.

    Args:
        matrix: ``A``.
        solution: ``x``.
        right: ``b``.
        tolerance: Largest error relative to the norm of the difference.
        max_rank: Largest rank, or ``None``.

    References:
        [EQ-TEN-RES-001], [EQ-TEN-TT-002].

    """
    return reduced(_difference(matrix, solution, right), tolerance, max_rank)


@_equation("EQ-TEN-ALS-001")
@_equation("EQ-TEN-ALS-002")
@_equation("EQ-TEN-ALS-003")
@_source("REF-HOLTZ-ROHWEDDER-SCHNEIDER-2012", where=None, relation="background")
@_source("REF-DOLGOV-SAVOSTYANOV-2014", where=None, relation="background")
def solve_tensor_system(
    matrix: TensorMatrix,
    right: TensorTrain,
    *,
    tolerance: float = 1e-8,
    structure: str = "definite",
    method: str = "amen",
    start: TensorTrain | None = None,
    max_rank: int | None = None,
    max_sweeps: int = 40,
    enrichment: int = 4,
    seed: int = 0,
) -> TensorSolution:
    """Solve ``A x = b`` in train format.

    Args:
        matrix: ``A`` with square cores.
        right: ``b``.
        tolerance: Relative residual ``|b - A x| / |b|`` to reach.
        structure: ``"definite"``, ``"coercive"`` or ``"general"``, see above. For a
            definite matrix the symmetry is checked, and a direction of negative
            curvature raises an error when one is met.
        method: ``"amen"``, ``"mals"`` or ``"als"``.
        start: First guess. For ``"als"`` it fixes the ranks.
        max_rank: Largest rank, or ``None``.
        max_sweeps: Largest number of passes over the cores.
        enrichment: Number of directions of the residual that ``"amen"`` adds to every
            basis. It is doubled when the iteration becomes slow.
        seed: Seed of the first guess of the residual.

    Returns:
        The solution with its residual.

    Raises:
        ValueError: If the shapes or options do not fit, or if a matrix that is
            called definite is not symmetric.
        IndefiniteError: If a matrix that is called definite is not positive.

    Equation:
        [EQ-TEN-ALS-001].

    References:
        [EQ-TEN-ALS-001], [EQ-TEN-ALS-002], [EQ-TEN-ALS-003],
        [REF-HOLTZ-ROHWEDDER-SCHNEIDER-2012], [REF-DOLGOV-SAVOSTYANOV-2014].

    """
    integer_at_least(enrichment, "enrichment", 0)
    if matrix.row_shape != matrix.column_shape or right.shape != matrix.row_shape:
        raise ValueError("the shapes of matrix and right side do not fit")
    if method not in METHODS or structure not in STRUCTURES:
        raise ValueError(f"method must be in {METHODS}, structure in {STRUCTURES}")
    if not tolerance > 0.0 or max_sweeps < 1 or enrichment < 1:
        raise ValueError("tolerance, max_sweeps and enrichment must be positive")
    if max_rank is not None:
        integer_at_least(max_rank, "max_rank")
    if start is not None and start.shape != right.shape:
        raise ValueError("the start has another shape than the right side")
    if method == "als" and start is None:
        raise ValueError('method "als" needs a start with the ranks of the solution')
    if structure == "definite" and not matrix.is_symmetric(1e-10):
        raise ValueError(
            'the matrix is not symmetric; use structure="coercive" or "general"'
        )
    size = right.norm
    if not size:
        zero = right.scaled(0.0).round(0.0)
        return TensorSolution(
            zero, 0.0, 0.0, tolerance, True, 0, (), False, 0, "the right side is zero"
        )
    system, side = matrix, right.scaled(1.0 / size)
    kernels = active_kernels()
    if structure == "general":
        if math.prod(right.shape) <= _COMPLETE[kernels.name]:
            solution = _completely(kernels, matrix, side, tolerance, max_rank)
            if solution is not None:
                solution = solution.scaled(size)
                absolute = tensor_residual(matrix, solution, right)
                if absolute <= tolerance * size:
                    return TensorSolution(
                        solution=solution,
                        residual=absolute / size,
                        residual_norm=absolute,
                        tolerance=tolerance,
                        converged=True,
                        iterations=0,
                        history=(),
                        limited=False,
                        products=0,
                        reason="the system was solved as a whole",
                    )
                start = solution if start is None else start
        ranks = (1, *matrix.ranks, 1)
        numbers = max(
            n * m * (a * b) ** 2
            for n, m, a, b in zip(
                matrix.row_shape, matrix.column_shape, ranks, ranks[1:], strict=False
            )
        )
        if numbers > _LARGEST_CORE:
            raise ValueError(
                "the ranks of the matrix are too large for the normal equations; use "
                'structure="coercive" or round the matrix'
            )
        adjoint = matrix.transposed()
        side = (adjoint @ side).round(1e-14)
        system = (adjoint @ matrix).round(1e-14)
    if start is None:
        first = side.round(None, 2)
    else:
        first = start.scaled(1.0 / size)
    work = _Alternating(
        system.acting(),
        Working.of(kernels, side.cores),
        Working.of(kernels, first.cores),
        method=method,
        definite=structure != "coercive",
        enrichment=enrichment,
        max_rank=max_rank,
        seed=seed,
    )
    target = Working.of(kernels, right.scaled(1.0 / size).cores)
    acting = matrix.acting()

    @_equation("EQ-TEN-RES-001")
    def residual(x: Working) -> float:
        """Return the relative residual of the system as it was given.

        References:
            [EQ-TEN-RES-001].

        """
        return target.minus(acting.applied(x)).norm()

    found, history, reason = _iterate(work, residual, tolerance, max_sweeps)
    found, rest = _shortened(found, residual, tolerance)
    solution = TensorTrain(found.nested()).scaled(size)
    absolute = tensor_residual(matrix, solution, right)
    rest = absolute / size
    limited = work.limited and rest > tolerance
    if limited:
        reason += "; the rank limit was active"
    return TensorSolution(
        solution=solution,
        residual=rest,
        residual_norm=absolute,
        tolerance=tolerance,
        converged=rest <= tolerance,
        iterations=len(history),
        history=tuple(history),
        limited=limited,
        products=work.products,
        reason=reason,
    )


@_equation("EQ-TEN-ALS-001")
@_equation("EQ-TEN-TT-002")
def _completely(
    kernels: Kernels,
    matrix: TensorMatrix,
    side: TensorTrain,
    tolerance: float,
    max_rank: int | None,
) -> TensorTrain | None:
    """Solve a small system with all unknowns at once.

    Args:
        kernels: The kernels in use.
        matrix: The matrix, with square cores.
        side: The right side.
        tolerance: The relative residual that is wanted.
        max_rank: Largest rank, or ``None``.

    Returns:
        The solution as a train, or ``None`` if the matrix is singular in floating-point
        arithmetic.

    References:
        [EQ-TEN-ALS-001], [EQ-TEN-TT-002]. The complete matrix and the complete right
        side are formed, one core after the other.

    """
    # Both halves of the matrix first, so that no step is larger than the result.
    half, blocks, shift = (len(matrix.cores) + 1) // 2, [], 0
    for core in matrix.cores:
        rank = len(core[0][0])
        numbers = [v for a in range(rank) for row in core for m in row for v in m[a]]
        block, own = balanced(kernels, kernels.matrix(numbers, rank))
        blocks.append(block)
        shift += own
    left, size = kernels.matrix([1.0], 1), 1
    for block, n in zip(blocks[:half], side.shape[:half], strict=True):
        left = kernels.product(kernels.folded(left, size * size), block)
        # (rows, columns, own row, own column, after): the middle ones change places.
        after = kernels.size(block)[1] // n
        left = kernels.exchanged(left, size, size, n, after)
        size *= n
    right, width = kernels.matrix([1.0], 1), 1
    for block, n in zip(
        reversed(blocks[half:]), reversed(side.shape[half:]), strict=True
    ):
        rank = kernels.size(block)[0]
        right = kernels.product(kernels.folded(block, rank * n * n), right)
        right = kernels.exchanged(right, rank * n, n, width, width)
        right = kernels.folded(right, rank)
        width *= n
    full = kernels.product(kernels.folded(left, size * size), right)
    full = kernels.exchanged(full, size, size, width, width)
    full, own = balanced(kernels, kernels.folded(full, size * width))
    shift, size = shift + own, size * width
    known, vector = Working.of(kernels, side.cores), kernels.matrix([1.0], 1)
    for block, n in zip(known.cores, known.shape, strict=True):
        vector = kernels.product(vector, block)
        vector = kernels.folded(vector, kernels.size(vector)[0] * n)
    vector = kernels.folded(vector, 1)
    try:
        solve = kernels.solver(kernels.folded(full, 1))
    except ZeroDivisionError:
        return None
    found = solve(vector)
    # One step against the rounding errors of the factorization.
    table = kernels.turned(kernels.folded(full, size))
    rest = kernels.combined(vector, -1.0, kernels.product(found, table))
    found = kernels.combined(found, 1.0, solve(rest))
    numbers = kernels.numbers(found)
    if not all(map(math.isfinite, numbers)):
        return None
    aim = tolerance
    while True:
        work, *_ = split_array(kernels, numbers, side.shape, aim, max_rank)
        work.exponent += known.exponent - shift
        solution = TensorTrain(work.nested())
        if (
            aim <= 1e-15
            or max(work.ranks) == max_rank
            or tensor_residual(matrix, solution, side) <= tolerance
        ):
            return solution
        # A small error of the solution can be a large one of the residual.
        aim = max(1e-15, 0.03 * aim)


@_equation("EQ-TEN-ALS-003")
def _iterate(
    work: _Alternating, residual: Any, tolerance: float, max_sweeps: int
) -> tuple[Working, list[float], str]:
    """Sweep until the residual of the whole system is small.

    References:
        [EQ-TEN-ALS-003]. The small systems are solved more accurately as the
        iteration goes on.

    """
    history: list[float] = []
    checked: list[float] = []
    sizes: list[int] = []
    best: tuple[float, Working] | None = None
    aim, level = tolerance, 0.1
    reason = "the largest number of sweeps was reached"
    for sweep in range(max_sweeps):
        work.limited = False
        level = max(level, 0.3 * aim)
        largest = work.sweep(level)
        history.append(largest)
        # A sweep without progress needs smaller truncations than its result says.
        slow = sweep > 1 and largest > 0.5 * min(history[:-1])
        finest = level <= 0.3 * aim or work.limited
        level = min(0.1 * level if slow else level, 0.1 * largest)
        if (
            len(history) > 3
            and largest > 0.15 * history[-3]
            and work.rank_sum() > sizes[-2]
        ):
            work.widen()
        sizes.append(work.rank_sum())
        recent = history[-6:]
        # New directions can need several sweeps before they pay.
        stuck = (
            len(recent) == 6
            and min(recent[3:]) > 0.7 * min(recent[:3])
            and sizes[-1] <= sizes[-4]
            and finest
        )
        if largest > 3.0 * aim and not stuck and sweep < max_sweeps - 1:
            continue
        x = work.solution()
        rest = residual(x)
        if best is None or rest < best[0]:
            best = (rest, work.solution())
        if rest <= tolerance:
            reason = "the residual is within the tolerance"
            break
        checked.append(rest)
        if stuck or (
            len(checked) > 4
            and min(checked[-3:]) > 0.7 * min(checked[:-3])
            and sizes[-1] <= sizes[-4]
        ):
            reason = "the residual does not fall any more"
            break
        # Good for the present bases, not yet for the whole system.
        aim = max(1e-15, 0.1 * aim)
    if best is None:  # pragma: no cover - the last sweep always checks
        raise RuntimeError("no sweep was made")
    return best[1], history, reason


@_equation("EQ-TEN-TT-002")
def _shortened(x: Working, residual: Any, tolerance: float) -> tuple[Working, float]:
    """Return the solution without the directions that it does not need.

    References:
        [EQ-TEN-TT-002]. A truncation is accepted if the residual allows it.

    """
    before = residual(x.copy())
    for part in (0.3, 0.003):
        shorter = x.copy()
        shorter.orthogonal_rows()
        shorter.truncate(part * max(tolerance, before), None)
        rest = residual(shorter.copy())
        if rest <= max(tolerance, 1.05 * before) and (
            rest <= tolerance or before > tolerance
        ):
            return shorter, rest
    return x, before


class _Bond:
    """The interfaces at one bond, each with a power of two.

    Attributes:
        matrix: ``x'A x``. The next ones are ``x'b``, ``z'A x`` and ``z'b``.
        side: See above.
        matrix_z: See above.
        side_z: See above.

    References:
        [EQ-TEN-ALS-001], [EQ-TEN-ALS-003].

    """

    __slots__ = ("matrix", "matrix_z", "side", "side_z")

    @_equation("EQ-TEN-ALS-001")
    def __init__(self, unit: Block) -> None:
        """Store the interfaces at the end of a train.

        References:
            [EQ-TEN-ALS-001]. All of them are one.

        """
        self.matrix: tuple[Block, int] = (unit, 0)
        self.side: tuple[Block, int] = (unit, 0)
        self.matrix_z: tuple[Block, int] = (unit, 0)
        self.side_z: tuple[Block, int] = (unit, 0)


class _Alternating:
    """The state of an alternating solver.

    The trains are held in the order of the present sweep. After a sweep they are
    mirrored, so that there is only one direction in the code.

    References:
        [EQ-TEN-ALS-001], [EQ-TEN-ALS-003], [REF-HOLTZ-ROHWEDDER-SCHNEIDER-2012],
        [REF-DOLGOV-SAVOSTYANOV-2014].

    """

    @_equation("EQ-TEN-ALS-001")
    def __init__(
        self,
        acting: Acting,
        side: Working,
        start: Working,
        *,
        method: str,
        definite: bool,
        enrichment: int,
        max_rank: int | None,
        seed: int,
    ) -> None:
        """Prepare the interfaces for the first sweep.

        References:
            [EQ-TEN-ALS-001].

        """
        self.acting = acting
        self.kernels: Kernels = acting.kernels
        self.method = method
        self.definite = definite
        self.max_rank = max_rank
        self.limited = False
        self.products = 0
        self.mirrored = False
        # A x = b with the powers of two of A and b taken out.
        self.exponent = side.exponent - acting.exponent
        kernels, d = self.kernels, len(start.cores)
        self.d = d
        start.orthogonal_rows()
        start.cores[0] = kernels.scaled(
            start.cores[0], math.ldexp(1.0, start.exponent - self.exponent)
        )
        self.x: list[Block] = list(start.cores)
        backward = [
            kernels.mirrored(core, side.ranks[k], side.ranks[k + 1])
            for k, core in enumerate(side.cores)
        ]
        self.sides = (list(side.cores), backward[::-1])
        self.enriched = method == "amen" and d > 1
        self.enrichment = enrichment
        self.rng = seeded_generator(seed)
        self.z: list[Block] = self._directions(enrichment) if self.enriched else []
        self.bases: dict[Any, Any] = {}
        unit = kernels.matrix((1.0,), 1)
        self.left = [_Bond(unit) for _ in range(d + 1)]
        self.right = [_Bond(unit) for _ in range(d + 1)]
        self._prepare()

    @_equation("EQ-TEN-ALS-003")
    def _directions(self, rank: int) -> list[Block]:
        """Return a random train with orthonormal rows for the residual.

        References:
            [EQ-TEN-ALS-003]. Products with random directions show the range of a
            matrix.

        """
        kernels, d = self.kernels, self.d
        shape = [self.acting.columns[self._core(p)] for p in range(d)]
        ranks = [1]
        for p in range(d - 1):
            ranks.append(
                min(rank, math.prod(shape[: p + 1]), math.prod(shape[p + 1 :]))
            )
        ranks.append(1)
        cores = [
            kernels.matrix(
                [
                    self.rng.gauss(0.0, 1.0)
                    for _ in range(ranks[p] * shape[p] * ranks[p + 1])
                ],
                ranks[p],
            )
            for p in range(d)
        ]
        z = Working(kernels, cores, shape, ranks)
        z.orthogonal_rows()
        return z.cores

    @_equation("EQ-TEN-ALS-001")
    def _prepare(self) -> None:
        """Compute the interfaces behind all positions.

        References:
            [EQ-TEN-ALS-001].

        """
        for p in range(self.d - 1, 0, -1):
            z = self.z[p] if self.enriched else None
            self._extend(self.right, p + 1, p, p, self.x[p], z, False)

    @_equation("EQ-TEN-ALS-003")
    def widen(self) -> None:
        """Add twice as many directions of the residual from now on.

        References:
            [EQ-TEN-ALS-003]. A solution with large ranks needs many directions.

        """
        if self.enriched and self.enrichment < 64:
            self.enrichment *= 2
            self.z = self._directions(self.enrichment)
            self._prepare()

    @_equation("EQ-TEN-ALS-001")
    def _extend(
        self,
        bonds: list[_Bond],
        source: int,
        target: int,
        p: int,
        x: Block,
        z: Block | None,
        turned: bool,
    ) -> None:
        """Compute the interfaces at a bond from those at its neighbour.

        References:
            [EQ-TEN-ALS-001].

        """
        kernels, acting = self.kernels, self.acting
        k = self._core(p)
        mirrored = self.mirrored != turned
        b = self.sides[mirrored][self.d - 1 - p if turned else p]
        old, new = bonds[source], bonds[target]
        block, shift = extended(acting, k, old.matrix[0], x, x, mirrored)
        new.matrix = (block, old.matrix[1] + shift)
        block, shift = extended_side(kernels, old.side[0], b, x)
        new.side = (block, old.side[1] + shift)
        if z is not None:
            block, shift = extended(acting, k, old.matrix_z[0], x, z, mirrored)
            new.matrix_z = (block, old.matrix_z[1] + shift)
            block, shift = extended_side(kernels, old.side_z[0], b, z)
            new.side_z = (block, old.side_z[1] + shift)

    @_equation("EQ-TEN-ALS-001")
    def _core(self, p: int) -> int:
        """Return the core of the matrix at a position of the present sweep.

        References:
            [EQ-TEN-ALS-001]. No equation is evaluated.

        """
        return self.d - 1 - p if self.mirrored else p

    @_equation("EQ-TEN-ALS-001")
    def rank_sum(self) -> int:
        """Return the sum of the present ranks.

        References:
            [EQ-TEN-ALS-001]. No equation is evaluated.

        """
        return sum(self.kernels.size(core)[0] for core in self.x)

    @_equation("EQ-TEN-ALS-001")
    def solution(self) -> Working:
        """Return a copy of the present solution.

        References:
            [EQ-TEN-ALS-001]. No equation is evaluated.

        """
        kernels = self.kernels
        cores = self.x
        if self.mirrored:
            cores = self._mirrored(cores)
        ranks = [kernels.size(core)[0] for core in cores]
        return Working(
            kernels, list(cores), self.acting.columns, [*ranks, 1], self.exponent
        )

    @_equation("EQ-TEN-ALS-001")
    def _mirrored(self, cores: Sequence[Block]) -> list[Block]:
        """Return a train from the right to the left.

        References:
            [EQ-TEN-ALS-001]. No equation is evaluated.

        """
        kernels = self.kernels
        ranks = [*(kernels.size(core)[0] for core in cores), 1]
        return [
            kernels.mirrored(core, ranks[k], ranks[k + 1])
            for k, core in enumerate(cores)
        ][::-1]

    @_equation("EQ-TEN-ALS-003")
    def sweep(self, level: float) -> float:
        """Improve all cores once and turn around.

        Args:
            level: Relative residual to which the small systems are solved and to
                which their solutions are truncated.

        Returns:
            The largest relative residual of a small system before its solution.

        References:
            [EQ-TEN-ALS-003].

        """
        sites = 2 if self.method == "mals" and self.d > 1 else 1
        largest = 0.0
        for p in range(self.d + 1 - sites):
            largest = max(largest, self._improve(p, sites, level))
        # The next sweep starts at the other end.
        self.x = self._mirrored(self.x)
        if self.enriched:
            self.z = self._mirrored(self.z)
        self.left, self.right = self.right[::-1], self.left[::-1]
        unit = self.kernels.matrix((1.0,), 1)
        self.left[0], self.right[self.d] = _Bond(unit), _Bond(unit)
        self.mirrored = not self.mirrored
        return largest

    @_equation("EQ-TEN-ALS-001")
    @_equation("EQ-TEN-ALS-003")
    def _improve(self, p: int, sites: int, level: float) -> float:
        """Solve the system of one position and pass on.

        References:
            [EQ-TEN-ALS-001], [EQ-TEN-ALS-003].

        """
        kernels = self.kernels
        left, right = self.left[p], self.right[p + sites]
        x = self.x[p]
        before, _ = kernels.size(x)
        positions = [self._core(p + m) for m in range(sites)]
        sides = self.sides[self.mirrored][p : p + sites]
        if sites == 2:
            behind, _ = kernels.size(self.x[p + 1])
            columns = before * self.acting.columns[positions[0]]
            x = kernels.product(kernels.folded(x, columns), self.x[p + 1])
            x = kernels.folded(x, before)
        side = local_side(
            kernels, facing(kernels, left.side[0], before), sides, right.side[0]
        )
        # The unknowns are 2^shift times those of the scaled system.
        shift = left.side[1] + right.side[1] - left.matrix[1] - right.matrix[1]
        system = LocalSystem(
            self.acting,
            positions,
            facing(kernels, left.matrix[0], before),
            right.matrix[0],
            side,
            mirrored=self.mirrored,
            definite=self.definite,
            bases=self.bases,
        )
        x = kernels.scaled(x, math.ldexp(1.0, -shift))
        first = system.residual(x)
        rest = first
        if first > level:
            target = max(0.3 * level, 1e-3 * min(first, 1.0))
            y, rest = system.solve(x, min(target, 0.5 * first), 200)
            if rest <= first:
                x = y
            else:
                rest = first
        if p + sites == self.d and sites == 1:
            self.x[p] = kernels.scaled(x, math.ldexp(1.0, shift))
            self.products += system.steps
            return first
        n = self.acting.columns[positions[0]]
        table = kernels.folded(x, before * n)
        if self.method == "als":
            u, carry = kernels.qr(table)
        else:
            u, carry = self._cut(system, table, before, max(level, 1.1 * rest))
        self.products += system.steps
        if self.enriched:
            u, carry = self._enriched(p, u, carry, before, n, shift)
        carry = kernels.scaled(carry, math.ldexp(1.0, shift))
        self.x[p] = kernels.folded(u, before)
        if sites == 1:
            self.x[p + 1] = kernels.product(carry, self.x[p + 1])
        else:
            self.x[p + 1] = carry
        after = kernels.size(carry)[0]
        z = None
        if self.enriched:
            rows, columns = kernels.size(self.z[p])
            z = kernels.mirrored(self.z[p], rows, columns // n)
        self._extend(
            self.left, p, p + 1, p, kernels.mirrored(u, before, after), z, True
        )
        return first

    @_equation("EQ-TEN-ALS-003")
    def _cut(
        self, system: LocalSystem, table: Block, before: int, goal: float
    ) -> tuple[Block, Block]:
        """Split a core with the smallest rank that keeps the residual small.

        References:
            [EQ-TEN-ALS-003]. The rank is found by bisection.

        """
        kernels = self.kernels
        u, values, v = kernels.svd(table)
        turned = kernels.turned(u)

        @_equation("EQ-TEN-TT-002")
        def parts(rank: int) -> tuple[Block, Block]:
            """Return both factors for a rank.

            References:
                [EQ-TEN-TT-002].

            """
            rows = kernels.turned(kernels.first_rows(v, rank))
            carry = kernels.turned(kernels.times_columns(rows, values[:rank]))
            return kernels.turned(kernels.first_rows(turned, rank)), carry

        low, high = 0, len(values)
        whole = math.hypot(*values)
        guess = next(
            (r for r in range(1, high) if math.hypot(*values[r:]) <= goal * whole), high
        )
        while high - low > 1:
            guess = min(max(guess, low + 1), high - 1)
            trial = kernels.folded(kernels.product(*parts(guess)), before)
            if system.residual(trial) <= goal:
                high = guess
            else:
                low = guess
            guess = (low + high) // 2
        if self.max_rank is not None and high > self.max_rank:
            self.limited = True
            high = self.max_rank
        return parts(high)

    @_equation("EQ-TEN-ALS-003")
    @_source("REF-DOLGOV-SAVOSTYANOV-2014", where=None, relation="background")
    def _enriched(
        self, p: int, u: Block, carry: Block, before: int, n: int, shift: int
    ) -> tuple[Block, Block]:
        """Add directions of the residual to a basis and update their train.

        References:
            [EQ-TEN-ALS-003], [REF-DOLGOV-SAVOSTYANOV-2014].

        """
        kernels = self.kernels
        left, right = self.left[p], self.right[p + 1]
        k = self._core(p)
        b = self.sides[self.mirrored][p]
        x = kernels.folded(kernels.product(u, carry), before)

        @_equation("EQ-TEN-ALS-003")
        def projected(
            matrix: tuple[Block, int], side: tuple[Block, int], rows: int
        ) -> Block:
            """Return the residual in the basis of ``z`` on the right.

            References:
                [EQ-TEN-ALS-003].

            """
            known = local_side(
                kernels, facing(kernels, side[0], rows), [b], right.side_z[0]
            )
            image = local_product(
                self.acting,
                [k],
                facing(kernels, matrix[0], rows),
                right.matrix_z[0],
                x,
                self.mirrored,
            )
            more = matrix[1] + right.matrix_z[1] + shift - side[1] - right.side_z[1]
            if more > 0:
                known = kernels.scaled(known, math.ldexp(1.0, -more))
                more = 0
            return kernels.combined(known, -math.ldexp(1.0, more), image)

        rows, _ = kernels.size(self.z[p])
        fresh = projected(left.matrix_z, left.side_z, rows)
        q, _ = kernels.qr(kernels.folded(fresh, rows * n))
        added = projected(left.matrix, left.side, before)
        added = kernels.folded(added, before * n)
        self.z[p] = kernels.folded(q, rows)
        rank = kernels.size(carry)[0]
        room = kernels.size(added)[1]
        if self.max_rank is not None:
            room = min(room, self.max_rank - rank)
        size = kernels.norm(added)
        if not size:
            return u, carry
        if room < 1:
            self.limited = True
            return u, carry
        added = kernels.scaled(added, 1.0 / size)
        if room < kernels.size(added)[1]:
            added = kernels.turned(kernels.first_rows(kernels.turned(added), room))
        q, r = kernels.qr(kernels.beside(u, added))
        first = kernels.turned(kernels.first_rows(kernels.turned(r), rank))
        return q, kernels.product(first, carry)
