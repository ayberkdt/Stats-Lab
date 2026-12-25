"""Derivatives of functions of trains and of solutions of linear systems.

A gradient with respect to all entries of a table is a table of the same shape, and it
is kept as a train. From it follow the derivatives with respect to the cores
([EQ-TEN-DIFF-001]) and, by projection, directions that keep the ranks
(``TangentSpace.project``). For a linear system one more system with the transposed
matrix gives the derivative of a quantity of interest with respect to any number of
parameters, and it removes the leading part of the error of the quantity
([EQ-TEN-DIFF-002]).

Main entry points:
    ``contract_numbers``: a contraction for dual numbers, recorded variables or
        intervals instead of floats.
    ``core_gradients``, ``core_direction``: from a table to its cores and back.
    ``adjoint_solution``: derivatives of a quantity of the solution of ``A x = b``.
    ``solution_jacobian``: derivatives of the whole solution.
    ``truncation_derivative``: the derivative of the best approximation of a matrix.

Common pitfalls:
    - Cores are not unique. Their derivatives depend on the way the train is written;
      the derivative with respect to the entries does not.
    - The best approximation of a matrix has no derivative where the last singular
      value that is kept equals the first one that is dropped. ``gap`` shows how near
      this case is.

References:
    [EQ-TEN-DIFF-001], [EQ-TEN-DIFF-002], [EQ-TEN-DIFF-003], [EQ-TEN-DIFF-004],
    [REF-PIERCE-GILES-2000].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number, positive_real
from uncertis.numerics.autodiff.reverse import NonDifferentiableError
from uncertis.numerics.implicit.tangent_adjoint import PrimalNotConvergedError
from uncertis.numerics.tensor._kernels import Block, active_kernels
from uncertis.numerics.tensor._sweeps import Core, Working
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.systems import (
    TensorSolution,
    residual_train,
    solve_tensor_system,
)
from uncertis.numerics.tensor.train import TensorTrain

__all__ = [
    "AdjointSolution",
    "Perturbation",
    "TruncationDerivative",
    "adjoint_solution",
    "contract_numbers",
    "core_direction",
    "core_gradients",
    "solution_jacobian",
    "truncation_derivative",
]


@_equation("EQ-TEN-DIFF-001")
@_equation("EQ-TEN-TT-001")
def contract_numbers(table: TensorTrain, vectors: Sequence[Sequence[Any]]) -> Any:
    """Return ``sum T[i_1, ..., i_d] v_1[i_1] ... v_d[i_d]`` for any kind of number.

    Args:
        table: The train.
        vectors: One vector per index with numbers that can be added and multiplied by
            floats and by each other: floats, dual numbers, recorded variables,
            intervals, series or Taylor models.

    Returns:
        The sum in the same kind of number.

    Raises:
        ValueError: If a vector has the wrong length.

    Equation:
        [EQ-TEN-DIFF-001].

    References:
        [EQ-TEN-TT-001], [EQ-TEN-DIFF-001]. No comparison of numbers is made, so that
        the operations do not depend on the values.

    """
    if tuple(map(len, vectors)) != table.shape:
        raise ValueError("one vector per index with its length is needed")
    row: list[Any] = [1.0]
    for core, weights in zip(table.cores, vectors, strict=True):
        after = len(core[0][0])
        fresh: list[Any] = []
        for b in range(after):
            total: Any = 0.0
            for a, own in enumerate(row):
                # The sum over the index first; it needs only products with floats.
                part: Any = 0.0
                for block, weight in zip(core, weights, strict=True):
                    if block[a][b] != 0.0:
                        part = part + weight * block[a][b]
                total = total + own * part
            fresh.append(total)
        row = fresh
    return row[0]


@_equation("EQ-TEN-DIFF-001")
def core_gradients(table: TensorTrain, gradient: TensorTrain) -> tuple[Core, ...]:
    """Return the derivatives with respect to the entries of the cores.

    Args:
        table: The train ``T`` with the cores ``G_k``.
        gradient: The derivatives of a function with respect to the entries of ``T``.

    Returns:
        Tables with the shapes of the cores.

    Raises:
        ValueError: If the shapes differ.

    Equation:
        [EQ-TEN-DIFF-001].

    References:
        [EQ-TEN-DIFF-001]. The contraction with all cores but one.

    """
    if gradient.shape != table.shape:
        raise ValueError("the gradient has another shape than the table")
    kernels = active_kernels()
    own, slope = (Working.of(kernels, t.cores) for t in (table, gradient))
    d = len(own.cores)
    behind: list[Block] = [kernels.matrix((1.0,), 1)] * (d + 1)
    for k in range(d - 1, 0, -1):
        rows = kernels.product(
            kernels.folded(slope.cores[k], slope.ranks[k] * slope.shape[k]),
            behind[k + 1],
        )
        behind[k] = kernels.product(
            kernels.folded(rows, slope.ranks[k]), kernels.turned(own.cores[k])
        )
    front = kernels.matrix((math.ldexp(1.0, slope.exponent + own.exponent),), 1)
    found = []
    for k in range(d):
        rows = kernels.folded(
            kernels.product(front, slope.cores[k]), own.ranks[k] * own.shape[k]
        )
        part = kernels.product(rows, behind[k + 1])
        found.append(kernels.folded(part, own.ranks[k]))
        same = kernels.folded(own.cores[k], own.ranks[k] * own.shape[k])
        front = kernels.product(kernels.turned(same), rows)
    # ``own`` holds the first core divided by a power of two.
    first = kernels.scaled(found[0], math.ldexp(1.0, -own.exponent))
    return tuple(Working(kernels, [first, *found[1:]], own.shape, own.ranks).nested())


@_equation("EQ-TEN-DIFF-001")
def core_direction(table: TensorTrain, changes: Sequence[Core]) -> TensorTrain:
    """Return the change of a table for small changes of its cores.

    Args:
        table: The train.
        changes: One table for every core with its shape.

    Returns:
        ``sum_k G_1 ... dG_k ... G_d`` as a train with twice the ranks.

    Raises:
        ValueError: If a shape differs.

    Equation:
        [EQ-TEN-DIFF-001].

    References:
        [EQ-TEN-DIFF-001]. The cores ``[[G_k, 0], [dG_k, G_k]]``.

    """
    cores, d = table.cores, len(table.cores)
    if len(changes) != d or any(
        len(a) != len(b) or len(a[0]) != len(b[0]) or len(a[0][0]) != len(b[0][0])
        for a, b in zip(cores, changes, strict=False)
    ):
        raise ValueError("the changes need the shapes of the cores")
    if d == 1:
        return TensorTrain([changes[0]])
    joined = []
    for k, (core, change) in enumerate(zip(cores, changes, strict=True)):
        blocks = []
        for own, more in zip(core, change, strict=True):
            lower = [[*m, *g] for m, g in zip(more, own, strict=True)]
            upper = [[*g, *([0.0] * len(g))] for g in own]
            if k == 0:
                blocks.append(lower)
            elif k == d - 1:
                blocks.append([list(g) for g in own] + [list(m) for m in more])
            else:
                blocks.append(upper + lower)
        joined.append(blocks)
    return TensorTrain(joined)


@dataclass(frozen=True, slots=True)
class Perturbation:
    """The derivative of a linear system with respect to one parameter.

    Attributes:
        matrix: The derivative of ``A``, or ``None`` for zero.
        right: The derivative of ``b``, or ``None`` for zero.

    References:
        [EQ-TEN-DIFF-002].

    """

    matrix: TensorMatrix | None = None
    right: TensorTrain | None = None

    @_equation("EQ-TEN-DIFF-002")
    def drive(self, solution: TensorTrain) -> TensorTrain:
        """Return ``db - dA x``.

        References:
            [EQ-TEN-DIFF-002].

        """
        zero = TensorTrain.from_vectors([[0.0] * n for n in solution.shape])
        right = self.right if self.right is not None else zero
        if self.matrix is None:
            return right
        return residual_train(self.matrix, solution, right, 1e-15).train


@dataclass(frozen=True, slots=True)
class AdjointSolution:
    """A quantity ``<c, x>`` of the solution of ``A x = b`` and its derivatives.

    Attributes:
        value: The quantity for the computed ``x`` with the correction ``<y, b - A x>``.
        correction: This correction. It is the leading part of the error of ``<c, x>``.
        adjoint: ``y``, the solution of ``A' y = c``.
        primal: ``x``.
        residual: Norm of ``b - A x``.
        adjoint_residual: Norm of ``c - A' y``.
        converged: Whether the residual of ``y`` meets the tolerance.

    References:
        [EQ-TEN-DIFF-002], [REF-PIERCE-GILES-2000].

    """

    value: float
    correction: float
    adjoint: TensorTrain = field(repr=False)
    primal: TensorTrain = field(repr=False)
    residual: float
    adjoint_residual: float
    converged: bool

    @_equation("EQ-TEN-DIFF-002")
    def derivative(self, change: Perturbation) -> float:
        """Return the derivative of the quantity with respect to a parameter.

        Args:
            change: The derivatives of ``A`` and ``b`` with respect to the parameter.

        Returns:
            ``<y, db - dA x>``.

        Equation:
            [EQ-TEN-DIFF-002].

        References:
            [EQ-TEN-DIFF-002].

        """
        found = 0.0
        if change.right is not None:
            found += self.adjoint.inner(change.right)
        if change.matrix is not None:
            found -= change.matrix.bilinear(self.adjoint, self.primal)
        return found

    @_equation("EQ-TEN-DIFF-002")
    def value_error(self, smallest: float) -> float:
        """Return an upper bound of the error of ``value``.

        Args:
            smallest: A positive lower bound of the singular values of ``A``.

        Raises:
            ValueError: If ``smallest`` is not positive.

        References:
            [EQ-TEN-DIFF-002]. ``|c - A'y| |b - A x| / smallest``.

        """
        positive_real(smallest, "smallest")
        if not smallest > 0.0:
            raise ValueError("smallest must be positive")
        return self.adjoint_residual * self.residual / smallest

    @_equation("EQ-TEN-DIFF-002")
    def derivative_error(self, change: Perturbation, smallest: float) -> float:
        """Return an upper bound of the error of a derivative.

        Args:
            change: The derivatives of ``A`` and ``b``.
            smallest: A positive lower bound of the singular values of ``A``.

        Raises:
            ValueError: If ``smallest`` is not positive.

        Equation:
            [EQ-TEN-DIFF-002].

        References:
            [EQ-TEN-DIFF-002]. The errors of both solutions are at most their
            residuals divided by ``smallest``.

        """
        positive_real(smallest, "smallest")
        if not smallest > 0.0:
            raise ValueError("smallest must be positive")
        first = self.residual / smallest
        second = self.adjoint_residual / smallest
        found = second * change.drive(self.primal).norm
        if change.matrix is not None:
            turned = change.matrix.transposed().apply(self.adjoint, 1e-3)
            found += (1.0 + 1e-3) * turned.norm * first
            found += change.matrix.norm_bounds()[1] * first * second
        return found


@_equation("EQ-TEN-DIFF-002")
@_source("REF-PIERCE-GILES-2000", where=None, relation="background")
def adjoint_solution(
    matrix: TensorMatrix,
    right: TensorTrain,
    solution: TensorTrain | TensorSolution,
    functional: TensorTrain,
    *,
    tolerance: float = 1e-8,
    structure: str = "definite",
    max_rank: int | None = None,
) -> AdjointSolution:
    """Prepare the derivatives of ``<c, x>`` for the solution of ``A x = b``.

    Args:
        matrix: ``A``.
        right: ``b``.
        solution: ``x`` as a train or as the result of ``solve_tensor_system``.
        functional: ``c``.
        tolerance: Tolerance of the system with the transposed matrix.
        structure: As for ``solve_tensor_system``.
        max_rank: Largest rank of ``y``, or ``None``.

    Returns:
        The quantity, the adjoint solution and what the derivatives need.

    Raises:
        PrimalNotConvergedError: If ``solution`` is a result that has not converged.
        ValueError: If the shapes do not fit.

    Equation:
        [EQ-TEN-DIFF-002].

    References:
        [EQ-TEN-DIFF-002], [REF-PIERCE-GILES-2000].

    """
    if isinstance(solution, TensorSolution):
        if not solution.converged:
            raise PrimalNotConvergedError(
                f"the solution has not converged: {solution.reason}"
            )
        solution = solution.solution
    if functional.shape != solution.shape or right.shape != solution.shape:
        raise ValueError("the shapes of the trains differ")
    turned = matrix.transposed()
    found = solve_tensor_system(
        turned, functional, tolerance=tolerance, structure=structure, max_rank=max_rank
    )
    left = residual_train(matrix, solution, right, 1e-13)
    correction = found.solution.inner(left.train)
    return AdjointSolution(
        value=functional.inner(solution) + correction,
        correction=correction,
        adjoint=found.solution,
        primal=solution,
        residual=left.norm,
        adjoint_residual=found.residual_norm,
        converged=found.converged,
    )


@_equation("EQ-TEN-DIFF-003")
def solution_jacobian(
    matrix: TensorMatrix,
    solution: TensorTrain,
    changes: Sequence[Perturbation],
    *,
    tolerance: float = 1e-8,
    structure: str = "definite",
    max_rank: int | None = None,
) -> TensorSolution:
    """Return the derivatives of the solution of ``A x = b`` for all parameters.

    Args:
        matrix: ``A``.
        solution: ``x``.
        changes: The derivatives of the system, one for every parameter.
        tolerance: Tolerance of the residual, relative to the right side.
        structure: As for ``solve_tensor_system``.
        max_rank: Largest rank, or ``None``.

    Returns:
        A train whose first index numbers the parameters. All of them are found from
        one system.

    Raises:
        ValueError: If there is no parameter or a shape does not fit.

    Equation:
        [EQ-TEN-DIFF-003].

    References:
        [EQ-TEN-DIFF-003].

    """
    if not changes:
        raise ValueError("at least one parameter is needed")
    count = len(changes)
    drives = [change.drive(solution) for change in changes]
    right = None
    for j, drive in enumerate(drives):
        unit = TensorTrain.from_vectors([[float(i == j) for i in range(count)]])
        part = unit.outer(drive)
        right = part if right is None else right + part
    if right is None:
        raise ValueError("at least one parameter is needed")
    return solve_tensor_system(
        TensorMatrix.identity((count,)).kronecker(matrix),
        right.round(1e-14),
        tolerance=tolerance,
        structure=structure,
        max_rank=max_rank,
    )


@dataclass(frozen=True, slots=True)
class TruncationDerivative:
    """The derivative of the best approximation of a matrix with a given rank.

    Attributes:
        change: The derivative in the given direction.
        gap: Difference of the last singular value that is kept and the first one that
            is dropped, relative to the largest one.
        amplification: Largest factor by which the derivative can be longer than the
            direction.

    References:
        [EQ-TEN-DIFF-004].

    """

    change: TensorTrain
    gap: float
    amplification: float


@_equation("EQ-TEN-DIFF-004")
def truncation_derivative(
    table: TensorTrain, direction: TensorTrain, rank: int, *, smallest_gap: float = 1e-8
) -> TruncationDerivative:
    """Return the derivative of the best approximation of a matrix.

    Args:
        table: The matrix as a train with two indices.
        direction: The direction as a train of the same shape.
        rank: The rank of the approximation.
        smallest_gap: Smallest gap for which a derivative is given, relative to the
            largest singular value.

    Returns:
        The derivative with the size of the gap.

    Raises:
        NonDifferentiableError: If the gap is too small. At a gap of zero the best
            approximation is not unique.
        ValueError: If the shapes do not fit or the matrix has a smaller rank.

    Equation:
        [EQ-TEN-DIFF-004].

    References:
        [EQ-TEN-DIFF-004]. The derivative of the projector on the leading singular
        vectors.

    """
    known_number(smallest_gap, "smallest_gap")
    if len(table.shape) != 2 or direction.shape != table.shape:
        raise ValueError("two trains with the same two indices are needed")
    kernels = active_kernels()
    work, other = (Working.of(kernels, t.cores) for t in (table, direction))
    work.orthogonal_rows()
    m = work.shape[0]
    u, values, v = kernels.svd(kernels.folded(work.cores[0], m))
    kept = [s for s in values if s > 1e-15 * values[0]]
    if rank < 1 or rank > len(kept):
        raise ValueError("the matrix has a smaller rank")
    first_dropped = kept[rank] if rank < len(kept) else 0.0
    gap = (kept[rank - 1] - first_dropped) / kept[0]
    if gap < smallest_gap:
        raise NonDifferentiableError(
            f"the singular values {rank} and {rank + 1} are too close "
            f"(gap {gap:.1e}): the best approximation has no reliable derivative"
        )
    count = len(kept)
    u = kernels.turned(kernels.first_rows(kernels.turned(u), count))
    rows = kernels.product(kernels.first_rows(v, count), work.cores[1])
    # The direction E = a b with a of the size (m, s) and b of the size (s, n).
    a = kernels.folded(other.cores[0], m)
    a = kernels.scaled(a, math.ldexp(1.0, other.exponent))
    b = other.cores[1]
    own = kernels.product(kernels.turned(u), a)
    across = kernels.turned(kernels.product(b, kernels.turned(rows)))
    middle = kernels.numbers(kernels.product(own, kernels.turned(across)))
    # The rotation of the leading vectors into the others, times singular values.
    turn = [0.0] * (count * rank)
    for j in range(rank, count):
        for i in range(rank):
            pair = kept[i] * middle[j * count + i] + kept[j] * middle[i * count + j]
            turn[j * rank + i] = pair / ((kept[i] - kept[j]) * (kept[i] + kept[j]))
    rotation = kernels.matrix(turn, count)
    lead = kernels.turned(kernels.first_rows(kernels.turned(u), rank))
    # Outside of the columns of the matrix the singular values are zero.
    beyond = kernels.product(a, kernels.turned(kernels.first_rows(across, rank)))
    beyond = kernels.combined(
        beyond, -1.0, kernels.product(u, kernels.product(kernels.turned(u), beyond))
    )
    first = kernels.combined(
        kernels.product(u, kernels.times_columns(rotation, kept[:rank])), 1.0, beyond
    )
    second = kernels.combined(
        kernels.product(kernels.first_rows(own, rank), b),
        1.0,
        kernels.product(kernels.times_columns(kernels.turned(rotation), kept), rows),
    )
    lead_rows = kernels.first_rows(rows, rank)
    cores = [
        kernels.folded(kernels.beside(lead, first), 1),
        kernels.above(second, lead_rows),
    ]
    change = TensorTrain(Working(kernels, cores, work.shape, [1, 2 * rank, 1]).nested())
    last = kept[rank - 1]
    return TruncationDerivative(
        change=change,
        gap=gap,
        amplification=last / (last - first_dropped),
    )
