"""Krylov methods whose vectors are trains.

Conjugate gradients and GMRES need products with the matrix, sums and scalar products.
All of them exist for trains, but every step raises the ranks, so that the vectors are
truncated again and again. The methods remain useful if the number of steps is small,
which means: with a good preconditioner. They are independent of the alternating
solvers of :mod:`uncertis.numerics.tensor.systems` and check them.

Main entry points:
    ``tensor_conjugate_gradient``: symmetric positive definite matrices.
    ``tensor_gmres``: any regular matrix.

Assumptions:
    The preconditioner is a matrix in train form that approximates the inverse, for
    example from :func:`~uncertis.numerics.tensor.invert_kronecker_sum`.

Common pitfalls:
    - Without a preconditioner the ranks of the vectors grow with every step while the
      residual hardly falls.
    - The residual that a Krylov method carries along loses its meaning through the
      truncations. The one in the result is computed anew.

References:
    [EQ-TEN-KRY-001], [REF-KRESSNER-TOBLER-2011], [REF-DOLGOV-2013].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.tensor.matrix import TensorMatrix
from uncertis.numerics.tensor.systems import (
    IndefiniteError,
    TensorSolution,
    residual_train,
    tensor_residual,
)
from uncertis.numerics.tensor.train import TensorTrain, Truncation

__all__ = ["tensor_conjugate_gradient", "tensor_gmres"]


class _Rounding:
    """Truncations that remember whether a rank limit was too small.

    References:
        [EQ-TEN-TT-002].

    """

    @_equation("EQ-TEN-TT-002")
    def __init__(self, max_rank: int | None) -> None:
        """Store the limit.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        self.max_rank = max_rank
        self.limited = False

    @_equation("EQ-TEN-TT-002")
    def __call__(self, x: TensorTrain, tolerance: float) -> TensorTrain:
        """Return the truncated train.

        References:
            [EQ-TEN-TT-002].

        """
        return self._noted(x.truncated(tolerance, self.max_rank))

    @_equation("EQ-TEN-MPO-001")
    @_equation("EQ-TEN-TT-002")
    def product(
        self, matrix: TensorMatrix, x: TensorTrain, tolerance: float
    ) -> TensorTrain:
        """Return the truncated product.

        References:
            [EQ-TEN-MPO-001], [EQ-TEN-TT-002].

        """
        return self._noted(matrix.apply(x, tolerance, self.max_rank))

    @_equation("EQ-TEN-RES-001")
    @_equation("EQ-TEN-TT-002")
    def residual(
        self, matrix: TensorMatrix, x: TensorTrain, b: TensorTrain, tolerance: float
    ) -> TensorTrain:
        """Return the truncated residual.

        References:
            [EQ-TEN-RES-001], [EQ-TEN-TT-002].

        """
        return self._noted(residual_train(matrix, x, b, tolerance, self.max_rank))

    @_equation("EQ-TEN-TT-002")
    def _noted(self, report: Truncation) -> TensorTrain:
        """Return the train and keep in mind whether its rank was limited.

        References:
            [EQ-TEN-TT-002]. No equation is evaluated.

        """
        self.limited = self.limited or not report.met
        return report.train


@_equation("EQ-TEN-KRY-001")
def _prepared(
    matrix: TensorMatrix,
    right: TensorTrain,
    start: TensorTrain | None,
    preconditioner: TensorMatrix | None,
    tolerance: float,
    max_iterations: int,
) -> float:
    """Check the arguments and return the norm of the right-hand side.

    Raises:
        ValueError: If shapes or options do not fit.

    References:
        [EQ-TEN-KRY-001]. No equation is evaluated.

    """
    shape = right.shape
    parts = (matrix,) if preconditioner is None else (matrix, preconditioner)
    if any(m.row_shape != shape or m.column_shape != shape for m in parts):
        raise ValueError("the shapes of the matrices and the right side do not fit")
    if start is not None and start.shape != shape:
        raise ValueError("the start has another shape than the right side")
    if not tolerance > 0.0 or max_iterations < 1:
        raise ValueError("tolerance and max_iterations must be positive")
    return right.norm


@_equation("EQ-TEN-RES-001")
def _result(
    matrix: TensorMatrix,
    right: TensorTrain,
    x: TensorTrain,
    size: float,
    tolerance: float,
    history: Sequence[float],
    rounding: _Rounding,
    reason: str,
) -> TensorSolution:
    """Return the result with a residual that is computed anew.

    References:
        [EQ-TEN-RES-001].

    """
    absolute = tensor_residual(matrix, x, right) if size else 0.0
    rest = absolute / size if size else 0.0
    return TensorSolution(
        solution=x,
        residual=rest,
        residual_norm=absolute,
        tolerance=tolerance,
        converged=rest <= tolerance,
        iterations=max(0, len(history) - 1),
        history=tuple(history),
        limited=rounding.limited,
        products=len(history),
        reason=reason,
    )


@_equation("EQ-TEN-KRY-001")
@_source("REF-KRESSNER-TOBLER-2011", where=None, relation="background")
def tensor_conjugate_gradient(
    matrix: TensorMatrix,
    right: TensorTrain,
    *,
    preconditioner: TensorMatrix | None = None,
    tolerance: float = 1e-8,
    start: TensorTrain | None = None,
    max_rank: int | None = None,
    max_iterations: int = 100,
) -> TensorSolution:
    """Solve ``A x = b`` by conjugate gradients with truncated vectors.

    The residual is formed from the present solution in every step, not carried
    along, so that truncations do not accumulate in it.

    Args:
        matrix: ``A``, symmetric and positive definite.
        right: ``b``.
        preconditioner: A symmetric positive definite approximation of the inverse.
        tolerance: Relative residual to reach.
        start: First guess; zero if ``None``.
        max_rank: Largest rank of the vectors, or ``None``.
        max_iterations: Largest number of steps.

    Returns:
        The solution with its residual. ``history`` holds the relative residual of
        every step.

    Raises:
        ValueError: If shapes or options do not fit, or the matrix is not symmetric.
        IndefiniteError: If a direction of negative curvature is met.

    Equation:
        [EQ-TEN-KRY-001].

    References:
        [EQ-TEN-KRY-001], [REF-KRESSNER-TOBLER-2011].

    """
    size = _prepared(matrix, right, start, preconditioner, tolerance, max_iterations)
    if not matrix.is_symmetric(1e-10):
        raise ValueError("conjugate gradients need a symmetric matrix")
    rounding = _Rounding(max_rank)
    if not size:
        zero = right.scaled(0.0).round(0.0)
        return _result(
            matrix, right, zero, size, tolerance, (), rounding, "the right side is zero"
        )
    # The directions may be inaccurate, the solution must not.
    rough, fine = 0.01, 0.1 * tolerance

    @_equation("EQ-TEN-KRY-001")
    def approximate(r: TensorTrain) -> TensorTrain:
        """Return the preconditioned residual.

        References:
            [EQ-TEN-KRY-001].

        """
        return (
            r if preconditioner is None else rounding.product(preconditioner, r, rough)
        )

    x = right.scaled(0.0).round(0.0) if start is None else start
    r = rounding.residual(matrix, x, right, rough)
    history = [r.norm / size]
    direction = approximate(r)
    reason = "the largest number of steps was reached"
    for _ in range(max_iterations):
        if history[-1] <= tolerance:
            reason = "the residual is within the tolerance"
            break
        image = matrix @ direction
        curvature = direction.inner(image)
        if curvature <= 0.0:
            raise IndefiniteError("the matrix is not positive definite")
        x = rounding(x + direction.scaled(r.inner(direction) / curvature), fine)
        r = rounding.residual(matrix, x, right, rough)
        history.append(r.norm / size)
        if history[-1] > 0.5 * history[-2]:
            # A truncation of the solution can be the reason: its error enters the
            # residual with the norm of the matrix.
            fine = max(1e-15, 0.1 * fine)
        if len(history) > 12 and history[-1] > 0.9 * min(history[:-10]):
            reason = "the residual does not fall any more"
            break
        z = approximate(r)
        turn = -z.inner(image) / curvature
        direction = rounding(z + direction.scaled(turn), rough)
    return _result(matrix, right, x, size, tolerance, history, rounding, reason)


@_equation("EQ-TEN-KRY-001")
@_source("REF-DOLGOV-2013", where=None, relation="background")
def tensor_gmres(
    matrix: TensorMatrix,
    right: TensorTrain,
    *,
    preconditioner: TensorMatrix | None = None,
    tolerance: float = 1e-8,
    start: TensorTrain | None = None,
    max_rank: int | None = None,
    max_iterations: int = 60,
    restart: int = 15,
) -> TensorSolution:
    """Solve ``A x = b`` by GMRES with truncated vectors.

    A vector that enters late may be less accurate, because its weight in the solution
    is small. The truncation of step ``j`` is relaxed by the factor by which the
    residual has fallen.

    Args:
        matrix: ``A``, any regular matrix.
        right: ``b``.
        preconditioner: An approximation of the inverse, applied from the right.
        tolerance: Relative residual to reach.
        start: First guess; zero if ``None``.
        max_rank: Largest rank of the vectors, or ``None``.
        max_iterations: Largest number of steps over all cycles.
        restart: Number of steps of one cycle.

    Returns:
        The solution with its residual. ``history`` holds the relative residual at the
        start of every cycle, computed from the matrix.

    Raises:
        ValueError: If shapes or options do not fit.

    Equation:
        [EQ-TEN-KRY-001].

    References:
        [EQ-TEN-KRY-001], [REF-DOLGOV-2013].

    """
    integer_at_least(max_iterations, "max_iterations", 0)
    size = _prepared(matrix, right, start, preconditioner, tolerance, max_iterations)
    if restart < 1:
        raise ValueError("restart must be positive")
    rounding = _Rounding(max_rank)
    x = right.scaled(0.0).round(0.0) if start is None else start
    if not size:
        zero = right.scaled(0.0).round(0.0)
        return _result(
            matrix, right, zero, size, tolerance, (), rounding, "the right side is zero"
        )

    @_equation("EQ-TEN-KRY-001")
    def approximate(v: TensorTrain, accuracy: float) -> TensorTrain:
        """Return the preconditioned vector.

        References:
            [EQ-TEN-KRY-001].

        """
        if preconditioner is None:
            return v
        return rounding.product(preconditioner, v, accuracy)

    history: list[float] = []
    used, fine = 0, 0.1 * tolerance
    reason = "the largest number of steps was reached"
    while True:
        r = rounding.residual(matrix, x, right, 0.01)
        history.append(r.norm / size)
        if history[-1] <= tolerance:
            reason = "the residual is within the tolerance"
            break
        if len(history) > 1 and history[-1] > 0.1 * history[-2]:
            # A truncation of the solution can be the reason: its error enters the
            # residual with the norm of the matrix.
            fine = max(1e-15, 0.1 * fine)
        if len(history) > 4 and history[-1] > 0.5 * history[-5]:
            reason = "the residual does not fall any more"
            break
        if used >= max_iterations:
            break
        length = min(restart, max_iterations - used)
        steps, update = _cycle(
            matrix, approximate, r, tolerance * size, length, rounding
        )
        used += steps
        if update is None:
            reason = "the matrix is singular on the Krylov space"
            break
        x = rounding(x + update, fine)
    return _result(matrix, right, x, size, tolerance, history, rounding, reason)


@_equation("EQ-TEN-KRY-001")
@_source("REF-DOLGOV-2013", where=None, relation="background")
def _cycle(
    matrix: TensorMatrix,
    approximate: Callable[[TensorTrain, float], TensorTrain],
    r: TensorTrain,
    target: float,
    length: int,
    rounding: _Rounding,
) -> tuple[int, TensorTrain | None]:
    """Return the number of steps and the correction of one cycle of GMRES.

    References:
        [EQ-TEN-KRY-001], [REF-DOLGOV-2013]. The small least-squares problem is kept
        triangular by plane rotations.

    """
    size = r.norm
    basis = [r.scaled(1.0 / size)]
    images: list[TensorTrain] = []
    columns: list[list[float]] = []
    turns: list[tuple[float, float]] = []
    side = [size]
    # Accuracy of the first vector; the later ones may be as much worse as the
    # residual has become smaller.
    fine = 0.1 * min(1.0, target / size)
    for _ in range(length):
        z = approximate(basis[-1], max(1e-13, 0.1 * fine))
        relaxed = min(0.1, fine * size / max(abs(side[-1]), target))
        w = rounding.product(matrix, z, max(1e-13, relaxed))
        whole = w.norm
        images.append(z)
        column = []
        for v in basis:
            part = v.inner(w)
            column.append(part)
            w = w - v.scaled(part)
        w = rounding(w, max(1e-13, relaxed))
        height = w.norm
        for i, (c, s) in enumerate(turns):
            column[i], column[i + 1] = (
                c * column[i] + s * column[i + 1],
                c * column[i + 1] - s * column[i],
            )
        radius = math.hypot(column[-1], height)
        if radius <= 1e-14 * whole:
            images.pop()
            break
        c, s = column[-1] / radius, height / radius
        column[-1] = radius
        turns.append((c, s))
        columns.append(column)
        side.append(-s * side[-1])
        side[-2] *= c
        if abs(side[-1]) <= 0.5 * target or height <= 1e-12 * whole:
            break
        basis.append(w.scaled(1.0 / height))
    if not columns:
        return 1, None
    weights: list[float] = []
    for i in range(len(columns) - 1, -1, -1):
        known = math.fsum(
            columns[j][i] * weights[len(columns) - 1 - j]
            for j in range(i + 1, len(columns))
        )
        weights.append((side[i] - known) / columns[i][i])
    weights.reverse()
    total = images[0].scaled(weights[0])
    for weight, z in zip(weights[1:], images[1:], strict=True):
        total = rounding(total + z.scaled(weight), max(1e-13, 0.1 * fine))
    return len(columns), total
