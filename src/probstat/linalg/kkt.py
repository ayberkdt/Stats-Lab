"""Linear algebra of saddle-point (KKT) systems.

The first-order conditions of an equality-constrained quadratic program
``min 1/2 x'Hx + q'x`` subject to ``A x = b`` are the symmetric indefinite
system ``[H A'; A 0] [x; lambda] = [-q; b]`` with the sign convention
``L = f + lambda'(A x - b)`` [EQ-LINALG-KKT-002]. This module holds the dense
and the matrix-free tools for it:

- :func:`symmetric_indefinite_factorization`: ``P A P' = L D L'`` with a
  symmetric pivoting rule of the Bunch-Kaufman type (1x1 and 2x2 diagonal
  blocks), reporting the inertia ``(positive, negative, zero)`` of ``A``
  [EQ-LINALG-KKT-001], and :func:`solve_symmetric_indefinite` with iterative
  refinement and the normwise backward error;
- :class:`SaddlePointOperator`: the operator ``[H + delta I, A'; A, -gamma I]``
  with ``matvec`` and ``rmatvec`` (the matrix is symmetric, so the two
  agree), built from operators and never materialised;
- :class:`SchurComplementOperator`: ``S = A H^-1 A'`` applied by one solve
  with ``H`` per product, never by an explicit inverse [EQ-LINALG-KKT-002];
- :func:`analyze_equality_constraints`: the rank of ``A`` on a small dense
  problem, the distinction between redundant but consistent rows and
  inconsistent rows, and for the latter a checked certificate ``y`` with
  ``A'y = 0`` and ``b'y != 0`` [EQ-LINALG-KKT-004];
- :func:`solve_saddle_point_minres`: MINRES on the saddle-point operator
  through the existing :func:`probstat.linalg.minres`, with an optional
  symmetric split preconditioner ``T`` (``T'T`` is the inverse of an SPD
  preconditioner, for example block diagonal), reporting the UNSCALED residual
  of the original system [EQ-LINALG-KKT-005].

Common pitfalls:
    - The inertia of a KKT matrix with ``m`` independent constraints is
      ``(n, m, 0)`` exactly when the Hessian is positive definite on the null
      space of ``A`` [EQ-LINALG-KKT-003]; a matrix with ``m > 0`` is never
      positive definite, so conjugate gradients does not apply to it as a
      whole.
    - A zero or negligible pivot is reported, not repaired: the factorization
      drops a column whose entries are all below ``singular_tolerance`` times
      the largest entry (and records the size dropped) and counts a zero in
      the inertia; :meth:`SymmetricIndefiniteFactorization.solve` then refuses.
      No diagonal shift is ever added silently; shifts are explicit arguments
      of the operators and are reported.
    - The rank decisions are tolerance based: a nearly dependent row is
      called dependent when its pivot falls below ``rank_tolerance`` times the
      first pivot after the rows were scaled to unit maximum entry.

Experimental: the module is a new one and is meant to be registered as
experimental in ``probstat.foundations.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-KKT-001], [EQ-LINALG-KKT-002], [EQ-LINALG-KKT-003],
    [EQ-LINALG-KKT-004], [EQ-LINALG-KKT-005], [REF-GOLUB-VANLOAN-2013],
    [REF-NOCEDAL-WRIGHT-2006].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from .dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    check_symmetric,
    scaled_residual,
)
from .krylov import KrylovResult
from .minres import minres
from .operators import (
    ComposedOperator,
    CountingOperator,
    DenseOperator,
    LinearOperator,
    OperatorBase,
    OperatorCounts,
    TransposedOperator,
    materialize,
    require_operator,
)
from .qr import householder_qr

__all__ = [
    "ConstraintAnalysis",
    "IndefiniteSolve",
    "SaddlePointOperator",
    "SaddleSolveResult",
    "SchurComplementOperator",
    "SymmetricIndefiniteFactorization",
    "analyze_equality_constraints",
    "assemble_kkt_matrix",
    "dense_schur_complement",
    "solve_saddle_point_minres",
    "solve_symmetric_indefinite",
    "symmetric_indefinite_factorization",
]

_EPS = 2.0**-52
"""Machine epsilon of binary64."""

_PIVOT_ALPHA = (1.0 + math.sqrt(17.0)) / 8.0
"""The classical Bunch-Kaufman threshold ``(1 + sqrt 17) / 8`` (about 0.640)."""


def _fsum_dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the exactly rounded sum of the rounded products.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    return math.fsum(a * b for a, b in zip(left, right, strict=True))


def _norm_inf(values: Sequence[float]) -> float:
    """Return the maximum norm (zero for an empty vector).

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    return max((abs(value) for value in values), default=0.0)


# ---------------------------------------------------------------------------
# Symmetric indefinite factorization
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SymmetricIndefiniteFactorization:
    """Factorization ``P A P' = L D L'`` of a symmetric matrix.

    ``D`` is block diagonal with 1x1 and symmetric 2x2 blocks and ``L`` is
    unit lower triangular (its diagonal is one and the sub-diagonal entry
    inside every 2x2 block is zero) [EQ-LINALG-KKT-001].

    Attributes:
        size: ``n``.
        permutation: ``p`` with ``(P A P')_(ij) = A_(p_i p_j)``.
        lower: The unit lower triangular factor ``L`` as rows.
        blocks: The diagonal blocks of ``D`` in order, each a tuple of rows
            (1x1 or 2x2).
        inertia: ``(positive, negative, zero)`` eigenvalue counts of ``A``
            (Sylvester's law of inertia applied to the congruence; a zero is
            a dropped column, see ``dropped``).
        two_by_two: Number of 2x2 pivots.
        zero_pivots: Number of columns dropped as numerically zero.
        dropped: The largest magnitude set to zero by those drops (``0.0``
            when nothing was dropped); the reconstruction error is at most of
            this order.
        growth: Largest magnitude met in the reduced matrices divided by the
            largest entry of ``A``.
        singular_tolerance: The absolute drop threshold used (on the scaled
            matrix).
        scaling: The positive powers of two ``s`` of the symmetric
            equilibration: the factored matrix is ``S A S`` with
            ``S = diag(s)`` (all ones if it was switched off). The scaling
            is exact in binary64 and a congruence, so the inertia is that of
            ``A``.

    References:
        [EQ-LINALG-KKT-001].

    """

    size: int
    permutation: tuple[int, ...]
    lower: Matrix
    blocks: tuple[Matrix, ...]
    inertia: tuple[int, int, int]
    two_by_two: int
    zero_pivots: int
    dropped: float
    growth: float
    singular_tolerance: float
    scaling: tuple[float, ...]

    def solve(self, right_hand_side: Sequence[float]) -> Vector:
        """Solve ``A x = b`` from the stored factors.

        Args:
            right_hand_side: ``b`` of length ``n``.

        Returns:
            The solution ``x``.

        Raises:
            ValueError: If the length differs or the factorization has a
                zero pivot (the matrix is numerically singular).

        References:
            [EQ-LINALG-KKT-001].

        """
        b = as_vector(right_hand_side, name="right_hand_side")
        n = self.size
        if len(b) != n:
            raise ValueError("right_hand_side must match the factored matrix")
        if self.zero_pivots:
            raise ValueError(
                "the matrix is numerically singular: "
                f"{self.zero_pivots} zero pivot(s) in the factorization"
            )
        lower = self.lower
        y = [
            b[self.permutation[i]] * self.scaling[self.permutation[i]] for i in range(n)
        ]
        for i in range(n):
            row = lower[i]
            y[i] = math.fsum([y[i], *(-row[j] * y[j] for j in range(i))])
        z = list(y)
        position = 0
        for block in self.blocks:
            if len(block) == 1:
                z[position] = y[position] / block[0][0]
                position += 1
            else:
                (p, q), (_, r) = block
                det = p * r - q * q
                u, v = y[position], y[position + 1]
                z[position] = (r * u - q * v) / det
                z[position + 1] = (-q * u + p * v) / det
                position += 2
        for i in range(n - 1, -1, -1):
            z[i] = math.fsum([z[i], *(-lower[j][i] * z[j] for j in range(i + 1, n))])
        x = [0.0] * n
        for i in range(n):
            x[self.permutation[i]] = z[i] * self.scaling[self.permutation[i]]
        return tuple(x)


def symmetric_indefinite_factorization(
    matrix: Sequence[Sequence[float]],
    *,
    singular_tolerance: float | None = None,
    symmetry_tolerance: float = 1e-12,
    equilibrate: bool = True,
) -> SymmetricIndefiniteFactorization:
    """Factor a symmetric matrix as ``P A P' = L D L'`` with 1x1 and 2x2 pivots.

    At step ``k`` with the largest off-diagonal magnitude ``lambda`` of column
    ``k`` of the reduced matrix at row ``r``: if ``|a_kk| >= alpha lambda`` a
    1x1 pivot ``a_kk`` is used; otherwise with ``sigma`` the largest
    off-diagonal magnitude of column ``r``, a 1x1 pivot ``a_kk`` if
    ``|a_kk| sigma >= alpha lambda^2``, a 1x1 pivot ``a_rr`` (after the
    symmetric swap of ``k`` and ``r``) if ``|a_rr| >= alpha sigma``, and a 2x2
    pivot on ``{k, r}`` otherwise, with ``alpha = (1 + sqrt 17) / 8``
    [EQ-LINALG-KKT-001]. A 2x2 pivot chosen by this rule is always indefinite
    (its determinant is negative, derived in EQ-LINALG-KKT-001), so it counts
    one positive and one negative eigenvalue.

    The rule and the constant are the classical Bunch-Kaufman ones, taken
    from the literature without having been read here; the block elimination
    and the inertia count are derived here. The work is ``O(n^3)`` and the
    storage ``O(n^2)``: a dense reference, not a sparse solver.

    Args:
        matrix: Finite square symmetric matrix.
        singular_tolerance: Absolute threshold below which a whole reduced
            column is treated as zero (dropped, counted and reported); the
            default is ``n 2^-52 max|a_ij|``.
        symmetry_tolerance: Allowed asymmetry relative to ``max|a_ij|``.
        equilibrate: Factor ``S A S`` for a diagonal ``S`` of powers of two
            found by a few symmetric Ruiz passes (exact in binary64), so that
            the drop threshold is meaningful for rows of very different
            size, for example constraint rows scaled by ``1e-6``; the
            congruence keeps the inertia.

    Returns:
        A :class:`SymmetricIndefiniteFactorization`.

    Raises:
        TypeError: If an entry is not real.
        ValueError: If the matrix is empty, not square, not finite, not
            symmetric to the tolerance, or the tolerance is negative.

    Equation:
        [EQ-LINALG-KKT-001].

    References:
        [EQ-LINALG-KKT-001], [REF-GOLUB-VANLOAN-2013].

    """
    checked = as_matrix(matrix, name="matrix", square=True)
    check_symmetric(checked, symmetry_tolerance)
    n = len(checked)
    scaling = _equilibration(checked) if equilibrate else (1.0,) * n
    work = [
        [scaling[i] * value * scaling[j] for j, value in enumerate(row)]
        for i, row in enumerate(checked)
    ]
    scale = max(abs(value) for row in work for value in row)
    if singular_tolerance is None:
        tolerance = n * _EPS * scale
    else:
        tolerance = float(singular_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("singular_tolerance must be finite and non-negative")
    permutation = list(range(n))
    lower = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    blocks: list[Matrix] = []
    positive = negative = zero = two = 0
    dropped = 0.0
    largest = scale

    def swap(i: int, j: int, step: int) -> None:
        """Swap rows and columns ``i`` and ``j`` of the reduced matrix.

        References:
            [EQ-LINALG-KKT-001]. No further equation is evaluated.

        """
        if i == j:
            return
        work[i], work[j] = work[j], work[i]
        for row in work:
            row[i], row[j] = row[j], row[i]
        permutation[i], permutation[j] = permutation[j], permutation[i]
        for column in range(step):
            lower[i][column], lower[j][column] = lower[j][column], lower[i][column]

    k = 0
    while k < n:
        absakk = abs(work[k][k])
        lam = 0.0
        row_of_lam = k
        for i in range(k + 1, n):
            value = abs(work[i][k])
            if value > lam:
                lam, row_of_lam = value, i
        if max(absakk, lam) <= tolerance:
            dropped = max(dropped, absakk, lam)
            for i in range(k, n):
                work[i][k] = 0.0
                work[k][i] = 0.0
            blocks.append(((0.0,),))
            zero += 1
            k += 1
            continue
        size = 1
        if absakk < _PIVOT_ALPHA * lam:
            r = row_of_lam
            sigma = max(abs(work[i][r]) for i in range(k, n) if i != r)
            if absakk * sigma >= _PIVOT_ALPHA * lam * lam:
                pass
            elif abs(work[r][r]) >= _PIVOT_ALPHA * sigma:
                swap(k, r, k)
            else:
                swap(k + 1, r, k)
                size = 2
        if size == 1:
            d = work[k][k]
            column = [work[i][k] for i in range(n)]
            for i in range(k + 1, n):
                lower[i][k] = column[i] / d
            for i in range(k + 1, n):
                multiplier = lower[i][k]
                for j in range(k + 1, n):
                    work[i][j] -= multiplier * column[j]
                    largest = max(largest, abs(work[i][j]))
            blocks.append(((d,),))
            if d > 0.0:
                positive += 1
            else:
                negative += 1
            k += 1
        else:
            p, q, r_ = work[k][k], work[k + 1][k], work[k + 1][k + 1]
            det = p * r_ - q * q
            col_a = [work[i][k] for i in range(n)]
            col_b = [work[i][k + 1] for i in range(n)]
            for i in range(k + 2, n):
                lower[i][k] = (col_a[i] * r_ - col_b[i] * q) / det
                lower[i][k + 1] = (-col_a[i] * q + col_b[i] * p) / det
            for i in range(k + 2, n):
                for j in range(k + 2, n):
                    work[i][j] -= lower[i][k] * col_a[j] + lower[i][k + 1] * col_b[j]
                    largest = max(largest, abs(work[i][j]))
            blocks.append(((p, q), (q, r_)))
            if det < 0.0:
                positive += 1
                negative += 1
            elif det > 0.0:
                if p + r_ > 0.0:
                    positive += 2
                else:
                    negative += 2
            else:
                zero += 1
                if p + r_ > 0.0:
                    positive += 1
                else:
                    negative += 1
            two += 1
            k += 2
    return SymmetricIndefiniteFactorization(
        size=n,
        permutation=tuple(permutation),
        lower=tuple(tuple(row) for row in lower),
        blocks=tuple(blocks),
        inertia=(positive, negative, zero),
        two_by_two=two,
        zero_pivots=zero,
        dropped=dropped,
        growth=largest / scale if scale > 0.0 else 0.0,
        singular_tolerance=tolerance,
        scaling=scaling,
    )


def _equilibration(matrix: Matrix) -> tuple[float, ...]:
    """Return powers of two ``s`` that balance the rows of ``S A S`` (Ruiz passes).

    References:
        [EQ-LINALG-KKT-001]. No further equation is evaluated.

    """
    n = len(matrix)
    s = [1.0] * n
    for _ in range(6):
        for i in range(n):
            big = max(abs(matrix[i][j]) * s[i] * s[j] for j in range(n))
            if big > 0.0:
                s[i] /= math.sqrt(big)
    return tuple(2.0 ** round(math.log2(v)) for v in s)


@dataclass(frozen=True, slots=True)
class IndefiniteSolve:
    """Solution of a symmetric indefinite system with its diagnostics.

    Attributes:
        solution: ``x``.
        inertia: ``(positive, negative, zero)`` eigenvalue counts of the
            matrix.
        residual_norm: ``||b - A x||_inf`` (compensated products).
        backward_error: ``||b - A x|| / (||A|| ||x|| + ||b||)`` in the
            infinity norm [EQ-LINALG-FACT-001].
        refinement_steps: Refinement steps taken (each one solve with the
            retained factors).
        factorization: The retained factorization.

    References:
        [EQ-LINALG-KKT-001], [EQ-LINALG-FACT-001].

    """

    solution: Vector
    inertia: tuple[int, int, int]
    residual_norm: float
    backward_error: float
    refinement_steps: int
    factorization: SymmetricIndefiniteFactorization


def _residual(matrix: Matrix, x: Vector, b: Vector) -> Vector:
    """Return ``b - A x`` with compensated sums.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    return tuple(
        math.fsum([target, *(-a * c for a, c in zip(row, x, strict=True))])
        for target, row in zip(b, matrix, strict=True)
    )


def solve_symmetric_indefinite(
    matrix: Sequence[Sequence[float]],
    right_hand_side: Sequence[float],
    *,
    refinement_steps: int = 2,
    singular_tolerance: float | None = None,
    symmetry_tolerance: float = 1e-12,
    equilibrate: bool = True,
) -> IndefiniteSolve:
    """Solve a symmetric (possibly indefinite) system with refinement.

    The matrix is factored once by
    :func:`symmetric_indefinite_factorization`; up to ``refinement_steps``
    corrections ``x += A^-1 (b - A x)`` are taken while the residual in the
    infinity norm decreases. The residual and the normwise backward error are
    always computed from the ORIGINAL matrix.

    Args:
        matrix: Finite symmetric square matrix.
        right_hand_side: ``b``.
        refinement_steps: Maximum number of refinement steps (``0`` for none).
        singular_tolerance: As in the factorization.
        symmetry_tolerance: As in the factorization.
        equilibrate: As in the factorization.

    Returns:
        An :class:`IndefiniteSolve`.

    Raises:
        TypeError: If ``refinement_steps`` is not an ``int``.
        ValueError: If the matrix is invalid or numerically singular, the
            right-hand side has the wrong length, or ``refinement_steps`` is
            negative.

    Equation:
        [EQ-LINALG-KKT-001], [EQ-LINALG-FACT-001].

    References:
        [EQ-LINALG-KKT-001], [EQ-LINALG-FACT-001], [REF-GOLUB-VANLOAN-2013].

    """
    if isinstance(refinement_steps, bool) or not isinstance(refinement_steps, int):
        raise TypeError("refinement_steps must be an integer")
    if refinement_steps < 0:
        raise ValueError("refinement_steps must be non-negative")
    checked = as_matrix(matrix, name="matrix", square=True)
    b = as_vector(right_hand_side, name="right_hand_side")
    factorization = symmetric_indefinite_factorization(
        checked,
        singular_tolerance=singular_tolerance,
        symmetry_tolerance=symmetry_tolerance,
        equilibrate=equilibrate,
    )
    x = factorization.solve(b)
    residual = _residual(checked, x, b)
    taken = 0
    while taken < refinement_steps and _norm_inf(residual) > 0.0:
        step = factorization.solve(residual)
        candidate = tuple(xi + si for xi, si in zip(x, step, strict=True))
        new_residual = _residual(checked, candidate, b)
        if _norm_inf(new_residual) >= _norm_inf(residual):
            break
        x, residual = candidate, new_residual
        taken += 1
    measured = scaled_residual(checked, x, b, norm="inf")
    return IndefiniteSolve(
        solution=x,
        inertia=factorization.inertia,
        residual_norm=_norm_inf(residual),
        backward_error=measured.backward_error,
        refinement_steps=taken,
        factorization=factorization,
    )


def assemble_kkt_matrix(
    hessian: Sequence[Sequence[float]],
    jacobian: Sequence[Sequence[float]] | None,
    *,
    primal_shift: float = 0.0,
    dual_shift: float = 0.0,
) -> Matrix:
    """Return the dense matrix ``[H + delta I, A'; A, -gamma I]``.

    Args:
        hessian: Square ``n x n`` matrix ``H``.
        jacobian: ``m x n`` matrix ``A`` or ``None`` (then only ``H + delta I``).
        primal_shift: ``delta >= 0``, an explicit regularization of ``H``.
        dual_shift: ``gamma >= 0``, an explicit regularization of the
            constraint block.

    Returns:
        The ``(n + m)`` square matrix as rows.

    Raises:
        ValueError: If the shapes disagree or a shift is negative or
            non-finite.

    Equation:
        [EQ-LINALG-KKT-002].

    References:
        [EQ-LINALG-KKT-002].

    """
    h = as_matrix(hessian, name="hessian", square=True)
    n = len(h)
    delta = _shift(primal_shift, "primal_shift")
    gamma = _shift(dual_shift, "dual_shift")
    rows = [
        [value + (delta if i == j else 0.0) for j, value in enumerate(row)]
        for i, row in enumerate(h)
    ]
    if jacobian is None:
        return tuple(tuple(row) for row in rows)
    a = as_matrix(jacobian, name="jacobian")
    if len(a[0]) != n:
        raise ValueError("jacobian must have as many columns as the hessian rows")
    m = len(a)
    for i in range(n):
        rows[i].extend(a[k][i] for k in range(m))
    for k in range(m):
        rows.append([*a[k], *((-gamma if k == j else 0.0) for j in range(m))])
    return tuple(tuple(row) for row in rows)


def _shift(value: object, name: str) -> float:
    """Validate a non-negative finite shift.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    shift = float(value)
    if not math.isfinite(shift) or shift < 0.0:
        raise ValueError(f"{name} must be finite and non-negative")
    return shift


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def _as_operator(value: object, name: str) -> LinearOperator:
    """Return an operator from an operator or a dense matrix.

    References:
        Project validation policy [REF-PROBSTAT-VALIDATION]. No equation is
        evaluated.

    """
    if hasattr(value, "matvec") and hasattr(value, "rmatvec"):
        return require_operator(value, name=name)
    return DenseOperator(as_matrix(value, name=name), name=name)  # type: ignore[arg-type]


class SaddlePointOperator(OperatorBase):
    """The symmetric operator ``K = [H + delta I, A'; A, -gamma I]``.

    ``H`` is an ``n x n`` operator that must be symmetric (not checked here;
    :func:`probstat.linalg.minres` probes it) and ``A`` an ``m x n`` operator.
    ``K`` acts on vectors ``(x, y)`` of length ``n + m`` as
    ``((H + delta I) x + A'y, A x - gamma y)``; it is symmetric, so ``rmatvec``
    equals ``matvec``. Nothing is materialised: a product costs one ``H``
    application, one ``A`` application and one ``A'`` application
    [EQ-LINALG-KKT-002]. The shifts are explicit and exposed as attributes.

    References:
        [EQ-LINALG-KKT-002].

    """

    __slots__ = ("_a", "_dual_shift", "_h", "_primal_shift")

    def __init__(
        self,
        hessian: object,
        jacobian: object,
        *,
        primal_shift: float = 0.0,
        dual_shift: float = 0.0,
    ) -> None:
        """Store the blocks and the shifts.

        Args:
            hessian: Square operator (or dense matrix) ``H``.
            jacobian: Operator (or dense matrix) ``A`` with ``n`` columns.
            primal_shift: ``delta >= 0``.
            dual_shift: ``gamma >= 0``.

        Raises:
            ValueError: If ``H`` is not square, the column counts disagree or
                a shift is negative or non-finite.

        References:
            [EQ-LINALG-KKT-002].

        """
        h = _as_operator(hessian, "hessian")
        a = _as_operator(jacobian, "jacobian")
        n = h.shape[0]
        if h.shape[1] != n:
            raise ValueError("hessian must be square")
        if a.shape[1] != n:
            raise ValueError("jacobian must have as many columns as the hessian rows")
        super().__init__(n + a.shape[0], n + a.shape[0], name="saddle point")
        self._h = h
        self._a = a
        self._primal_shift = _shift(primal_shift, "primal_shift")
        self._dual_shift = _shift(dual_shift, "dual_shift")

    @property
    def primal_dimension(self) -> int:
        """Return ``n``, the number of primal unknowns.

        References:
            [EQ-LINALG-KKT-002]. No equation is evaluated.

        """
        return self._h.shape[0]

    @property
    def constraint_count(self) -> int:
        """Return ``m``, the number of constraint rows.

        References:
            [EQ-LINALG-KKT-002]. No equation is evaluated.

        """
        return self._a.shape[0]

    @property
    def primal_shift(self) -> float:
        """Return the explicit shift ``delta`` added to ``H``.

        References:
            [EQ-LINALG-KKT-002]. No equation is evaluated.

        """
        return self._primal_shift

    @property
    def dual_shift(self) -> float:
        """Return the explicit shift ``gamma`` of the constraint block.

        References:
            [EQ-LINALG-KKT-002]. No equation is evaluated.

        """
        return self._dual_shift

    def split(self, vector: Sequence[float]) -> tuple[Vector, Vector]:
        """Split a vector of length ``n + m`` into ``(x, y)``.

        Args:
            vector: Vector of length ``n + m``.

        Returns:
            The primal part and the multiplier part.

        Raises:
            ValueError: If the length is wrong.

        References:
            [EQ-LINALG-KKT-002]. No equation is evaluated.

        """
        values = as_vector(vector, name="vector")
        n = self.primal_dimension
        if len(values) != self.shape[0]:
            raise ValueError(f"vector must have length {self.shape[0]}")
        return values[:n], values[n:]

    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``K (x, y)``.

        References:
            [EQ-LINALG-KKT-002].

        """
        n = self.primal_dimension
        x, y = vector[:n], vector[n:]
        hx = self._h.matvec(x)
        aty = self._a.rmatvec(y) if y else (0.0,) * n
        ax = self._a.matvec(x) if y else ()
        delta, gamma = self._primal_shift, self._dual_shift
        top = [h + delta * xi + t for h, xi, t in zip(hx, x, aty, strict=True)]
        bottom = [a - gamma * yi for a, yi in zip(ax, y, strict=True)]
        return [*top, *bottom]

    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``K' (x, y) = K (x, y)`` (the matrix is symmetric).

        References:
            [EQ-LINALG-KKT-002].

        """
        return self._forward(vector)


class SchurComplementOperator(OperatorBase):
    """The operator ``S = A H^-1 A' + gamma I`` applied through solves with ``H``.

    ``h_solve(v)`` must return ``H^-1 v`` for the symmetric positive definite
    ``H`` (a Cholesky solve, a Krylov solve, ...); each product with ``S``
    costs one ``A'`` application, one ``h_solve`` and one ``A`` application,
    and no inverse is formed [EQ-LINALG-KKT-002]. ``S`` is symmetric, so
    ``rmatvec`` equals ``matvec``. The number of ``h_solve`` calls is kept in
    :attr:`solve_count`.

    References:
        [EQ-LINALG-KKT-002].

    """

    __slots__ = ("_a", "_dual_shift", "_h_solve", "solve_count")

    def __init__(
        self,
        h_solve: Callable[[Vector], Sequence[float]],
        jacobian: object,
        *,
        dual_shift: float = 0.0,
    ) -> None:
        """Store the solve callback and the constraint operator.

        Args:
            h_solve: Callable returning ``H^-1 v`` for a length-``n`` vector.
            jacobian: Operator (or dense matrix) ``A``, ``m x n``.
            dual_shift: ``gamma >= 0`` added to the diagonal of ``S``.

        Raises:
            TypeError: If ``h_solve`` is not callable.
            ValueError: If the shift is negative or non-finite.

        References:
            [EQ-LINALG-KKT-002].

        """
        if not callable(h_solve):
            raise TypeError("h_solve must be callable")
        a = _as_operator(jacobian, "jacobian")
        super().__init__(a.shape[0], a.shape[0], name="schur complement")
        self._h_solve = h_solve
        self._a = a
        self._dual_shift = _shift(dual_shift, "dual_shift")
        self.solve_count = 0

    def _forward(self, vector: Vector) -> Sequence[float]:
        """Return ``S y`` by one solve with ``H``.

        References:
            [EQ-LINALG-KKT-002].

        """
        w = self._h_solve(self._a.rmatvec(vector))
        self.solve_count += 1
        aw = self._a.matvec(w)
        gamma = self._dual_shift
        return [a + gamma * y for a, y in zip(aw, vector, strict=True)]

    def _transpose(self, vector: Vector) -> Sequence[float]:
        """Return ``S' y = S y`` (the operator is symmetric).

        References:
            [EQ-LINALG-KKT-002].

        """
        return self._forward(vector)


def dense_schur_complement(
    h_solve: Callable[[Vector], Sequence[float]],
    jacobian: object,
    *,
    dual_shift: float = 0.0,
    max_entries: int = 1_000_000,
) -> tuple[Matrix, int]:
    """Return the small dense matrix ``S`` of a Schur complement and its solve count.

    The matrix is obtained by applying :class:`SchurComplementOperator` to the
    ``m`` unit vectors (one solve with ``H`` each) and is symmetrized by
    averaging the two triangles; it is meant for a small dense reference, and
    :func:`probstat.linalg.operators.materialize` refuses a matrix larger than
    ``max_entries``.

    Args:
        h_solve: Callable returning ``H^-1 v``.
        jacobian: Operator or dense matrix ``A``.
        dual_shift: ``gamma >= 0``.
        max_entries: Size limit ``m^2`` of the dense result.

    Returns:
        The dense symmetric ``S`` and the number of solves with ``H``.

    References:
        [EQ-LINALG-KKT-002].

    """
    operator = SchurComplementOperator(h_solve, jacobian, dual_shift=dual_shift)
    raw = materialize(operator, max_entries=max_entries)
    m = len(raw)
    symmetric = tuple(
        tuple(0.5 * (raw[i][j] + raw[j][i]) for j in range(m)) for i in range(m)
    )
    return symmetric, operator.solve_count


# ---------------------------------------------------------------------------
# Constraint rank, consistency and certificate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Echelon:
    """Gaussian elimination with complete pivoting of a row-scaled matrix.

    ``transform @ (matrix / divisor) @ P_c = upper`` with ``P_c`` the column
    permutation ``column_order`` and ``upper`` upper trapezoidal in its first
    ``rank`` rows.

    References:
        [EQ-LINALG-KKT-004].

    """

    rank: int
    divisor: tuple[float, ...]
    row_order: tuple[int, ...]
    column_order: tuple[int, ...]
    upper: tuple[tuple[float, ...], ...]
    transform: tuple[tuple[float, ...], ...]


def _echelon(
    matrix: Matrix, *, rank_tolerance: float, equilibrate: bool = True
) -> _Echelon:
    """Eliminate with complete pivoting; rows first divided by their maximum entry.

    References:
        [EQ-LINALG-KKT-004].

    """
    m, n = len(matrix), len(matrix[0])
    divisor = [1.0] * m
    work = [list(row) for row in matrix]
    if equilibrate:
        for i, row in enumerate(work):
            big = max(abs(v) for v in row)
            if big > 0.0:
                divisor[i] = big
                work[i] = [v / big for v in row]
    transform = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    row_order = list(range(m))
    column_order = list(range(n))
    rank = 0
    threshold = 0.0
    for k in range(min(m, n)):
        best, bi, bj = 0.0, k, k
        for i in range(k, m):
            for j in range(k, n):
                value = abs(work[i][j])
                if value > best:
                    best, bi, bj = value, i, j
        if k == 0:
            threshold = rank_tolerance * best
        if best == 0.0 or best <= threshold:
            break
        if bi != k:
            work[k], work[bi] = work[bi], work[k]
            transform[k], transform[bi] = transform[bi], transform[k]
            row_order[k], row_order[bi] = row_order[bi], row_order[k]
        if bj != k:
            for row in work:
                row[k], row[bj] = row[bj], row[k]
            column_order[k], column_order[bj] = column_order[bj], column_order[k]
        pivot = work[k][k]
        for i in range(k + 1, m):
            factor = work[i][k] / pivot
            if factor != 0.0:
                for j in range(k, n):
                    work[i][j] -= factor * work[k][j]
                for c in range(m):
                    transform[i][c] -= factor * transform[k][c]
            work[i][k] = 0.0
        rank = k + 1
    return _Echelon(
        rank=rank,
        divisor=tuple(divisor),
        row_order=tuple(row_order),
        column_order=tuple(column_order),
        upper=tuple(tuple(row) for row in work),
        transform=tuple(tuple(row) for row in transform),
    )


def _back_substitute(
    echelon: _Echelon, rhs: Sequence[float], free: int | None
) -> Vector:
    """Solve the leading triangle for a transformed right-hand side.

    ``free`` is the index (among the free positions) set to one, or ``None``
    for the basic solution; for a null vector the right-hand side is the
    negated column of the free position.

    References:
        [EQ-LINALG-KKT-004].

    """
    r = echelon.rank
    upper = echelon.upper
    n = len(upper[0])
    x = [0.0] * r
    for k in range(r - 1, -1, -1):
        tail = math.fsum(upper[k][j] * x[j] for j in range(k + 1, r))
        x[k] = (rhs[k] - tail) / upper[k][k]
    result = [0.0] * n
    for k in range(r):
        result[echelon.column_order[k]] = x[k]
    if free is not None:
        result[echelon.column_order[free]] = 1.0
    return tuple(result)


def _basic_solution(echelon: _Echelon, rhs: Sequence[float]) -> tuple[Vector, float]:
    """Return the basic solution (free unknowns zero) and the inconsistency gap.

    The gap is the largest ``|t'b| / ||t||`` over the rows ``t`` of the
    transform that annihilate the matrix, in row-scaled units.

    References:
        [EQ-LINALG-KKT-004].

    """
    m = len(echelon.transform)
    scaled = [rhs[i] / echelon.divisor[i] for i in range(m)]
    c = [_fsum_dot(echelon.transform[i], scaled) for i in range(m)]
    gap = 0.0
    for k in range(echelon.rank, m):
        length = math.hypot(*echelon.transform[k])
        gap = max(gap, abs(c[k]) / length)
    return _back_substitute(echelon, c, None), gap


def _null_basis(echelon: _Echelon) -> tuple[Vector, ...]:
    """Return a (not orthonormal) basis of the null space of the matrix.

    References:
        [EQ-LINALG-KKT-004].

    """
    n = len(echelon.upper[0])
    vectors = []
    for free in range(echelon.rank, n):
        rhs = [-echelon.upper[k][free] for k in range(echelon.rank)]
        vector = list(_back_substitute(echelon, rhs, free))
        vectors.append(tuple(vector))
    return tuple(vectors)


def _orthonormal_null_space(
    matrix: Matrix, *, rank_tolerance: float
) -> tuple[Vector, ...]:
    """Return an orthonormal basis (as vectors) of the null space of ``A``.

    References:
        [EQ-LINALG-KKT-004], [REF-GOLUB-VANLOAN-2013].

    """
    echelon = _echelon(matrix, rank_tolerance=rank_tolerance)
    basis = _null_basis(echelon)
    if not basis:
        return ()
    columns = tuple(zip(*basis, strict=True))
    factor = householder_qr(columns)
    return tuple(zip(*factor.q, strict=True))


@dataclass(frozen=True, slots=True)
class ConstraintAnalysis:
    """Rank and consistency of ``A x = b``.

    Attributes:
        rows: ``m``.
        columns: ``n``.
        rank: Numerical rank of ``A`` (after scaling every row to unit maximum
            entry).
        status: ``"full_row_rank"``, ``"redundant_consistent"`` (the rank is
            below ``m`` and ``b`` is compatible), ``"inconsistent"`` (a
            verified certificate exists) or ``"ambiguous"`` (an inconsistency
            was suspected but the certificate failed its check).
        pivot_rows: Indices of rows that span the row space (a subset of
            size ``rank``, in increasing order).
        redundant_rows: The other indices.
        left_null_space: Unit vectors ``y`` with ``A'y ~ 0`` (``m - rank`` of
            them); ``lambda + y`` is a second multiplier whenever ``lambda``
            is one.
        certificate: The unit vector ``y`` of inconsistency with ``b'y > 0``
            (``None`` when consistent).
        certificate_gap: ``b'y`` of the certificate.
        certificate_stationarity: ``||A'y||_inf`` of the certificate.
        certificate_verified: Whether the checked relations ``A'y ~ 0`` and
            ``b'y > 0`` hold to the stated tolerances.
        rank_tolerance: The relative pivot tolerance used.
        consistency_tolerance: The tolerance used for the inconsistency test.

    References:
        [EQ-LINALG-KKT-004].

    """

    rows: int
    columns: int
    rank: int
    status: Literal[
        "full_row_rank", "redundant_consistent", "inconsistent", "ambiguous"
    ]
    pivot_rows: tuple[int, ...]
    redundant_rows: tuple[int, ...]
    left_null_space: tuple[Vector, ...]
    certificate: Vector | None
    certificate_gap: float
    certificate_stationarity: float
    certificate_verified: bool
    rank_tolerance: float
    consistency_tolerance: float

    @property
    def consistent(self) -> bool:
        """Return whether ``A x = b`` is solvable (no inconsistency found).

        References:
            [EQ-LINALG-KKT-004]. No equation is evaluated.

        """
        return self.status in ("full_row_rank", "redundant_consistent")


def analyze_equality_constraints(
    jacobian: Sequence[Sequence[float]],
    rhs: Sequence[float],
    *,
    rank_tolerance: float | None = None,
    consistency_tolerance: float = 1e-9,
) -> ConstraintAnalysis:
    """Rank, redundancy and inconsistency of ``A x = b`` on a small dense problem.

    Gaussian elimination with complete pivoting is run on ``A`` after every
    row is divided by its largest entry. The number of pivots above
    ``rank_tolerance`` times the first pivot is the rank. The rows of the
    accumulated row transform below the rank annihilate ``A``: a left null
    vector ``t`` has ``t'A ~ 0``. If ``t'b`` is larger than
    ``consistency_tolerance max(1, ||b||_inf)`` in the scaled units for one of
    them, the system is inconsistent and the certificate ``y = sum_i (t_i'b)
    t_i`` (normalised, mapped back to the original row units, ``b'y > 0``)
    satisfies ``A'y ~ 0`` and ``b'y != 0``: any ``x`` with ``A x = b`` would
    give ``0 = x'A'y = b'y`` [EQ-LINALG-KKT-004]. The certificate is checked
    against the original ``A`` and ``b``; if the check fails the status is
    ``"ambiguous"``, never ``"inconsistent"``. A rank below ``m`` with a
    compatible ``b`` is ``"redundant_consistent"``: the multipliers of a
    problem with such rows are not unique.

    Args:
        jacobian: Finite ``m x n`` matrix ``A``.
        rhs: ``b`` of length ``m``.
        rank_tolerance: Relative pivot tolerance; default
            ``max(m, n) 2^-52``.
        consistency_tolerance: Tolerance of the inconsistency test.

    Returns:
        A :class:`ConstraintAnalysis`.

    Raises:
        ValueError: If the shapes disagree or a tolerance is invalid.

    Equation:
        [EQ-LINALG-KKT-004].

    References:
        [EQ-LINALG-KKT-004], [REF-GOLUB-VANLOAN-2013].

    """
    a = as_matrix(jacobian, name="jacobian")
    b = as_vector(rhs, name="rhs")
    m, n = len(a), len(a[0])
    if len(b) != m:
        raise ValueError("rhs must have one entry per constraint row")
    tol = max(m, n) * _EPS if rank_tolerance is None else float(rank_tolerance)
    if not (math.isfinite(tol) and 0.0 <= tol < 1.0):
        raise ValueError("rank_tolerance must lie in [0, 1)")
    ctol = float(consistency_tolerance)
    if not (math.isfinite(ctol) and ctol >= 0.0):
        raise ValueError("consistency_tolerance must be finite and non-negative")
    echelon = _echelon(a, rank_tolerance=tol)
    rank = echelon.rank
    divisor = echelon.divisor
    scaled_b = [b[i] / divisor[i] for i in range(m)]
    null_rows = echelon.transform[rank:]
    left_null: list[Vector] = []
    certificate_parts: list[tuple[float, Vector]] = []
    worst = 0.0
    for t in null_rows:
        length = math.hypot(*t)
        original = tuple(t[i] / divisor[i] for i in range(m))
        norm = math.hypot(*original)
        left_null.append(tuple(v / norm for v in original))
        coefficient = _fsum_dot(t, scaled_b)
        worst = max(worst, abs(coefficient) / length)
        certificate_parts.append((coefficient, original))
    limit = ctol * max(1.0, _norm_inf(scaled_b))
    pivot_rows = tuple(sorted(echelon.row_order[:rank]))
    redundant = tuple(sorted(echelon.row_order[rank:]))
    certificate: Vector | None = None
    gap = 0.0
    stationarity = 0.0
    verified = False
    status: Literal[
        "full_row_rank", "redundant_consistent", "inconsistent", "ambiguous"
    ]
    if worst > limit:
        combined = [0.0] * m
        for coefficient, original in certificate_parts:
            for i in range(m):
                combined[i] += coefficient * original[i]
        norm = math.hypot(*combined)
        y = tuple(v / norm for v in combined)
        gap = _fsum_dot(b, y)
        columns_of_a = tuple(zip(*a, strict=True))
        stationarity = max(abs(_fsum_dot(col, y)) for col in columns_of_a)
        # Scale-free checks: cancellation in A'y against the size of its terms,
        # and b'y against the size of its terms (invariant under row scaling).
        stationarity_relative = max(
            abs(_fsum_dot(col, y))
            / max(math.fsum(abs(c * v) for c, v in zip(col, y, strict=True)), 1e-300)
            for col in columns_of_a
        )
        terms = math.fsum(abs(u * v) for u, v in zip(b, y, strict=True))
        verified = stationarity_relative <= 1e-9 and gap > 0.0 and gap >= 1e-9 * terms
        certificate = y
        status = "inconsistent" if verified else "ambiguous"
    elif rank < m:
        status = "redundant_consistent"
    else:
        status = "full_row_rank"
    return ConstraintAnalysis(
        rows=m,
        columns=n,
        rank=rank,
        status=status,
        pivot_rows=pivot_rows,
        redundant_rows=redundant,
        left_null_space=tuple(left_null),
        certificate=certificate,
        certificate_gap=gap,
        certificate_stationarity=stationarity,
        certificate_verified=verified,
        rank_tolerance=tol,
        consistency_tolerance=ctol,
    )


# ---------------------------------------------------------------------------
# Matrix-free saddle-point solve
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SaddleSolveResult:
    """Result of :func:`solve_saddle_point_minres`.

    Attributes:
        solution: ``x`` (primal part).
        multipliers: ``y`` (constraint part).
        status: ``"converged"``, ``"max_iterations"``, ``"breakdown"`` or
            ``"stagnation"``.
        converged: ``True`` only for ``"converged"``: MINRES stopped on its
            test AND the unscaled residual of the original system is within
            ``residual_tolerance``.
        stop_reason: The MINRES stop reason, or ``"unscaled_residual"`` when
            MINRES stopped but the original residual is too large.
        residual_norm: ``||rhs - K (x, y)||_2`` of the ORIGINAL system
            (compensated sums, one extra product).
        relative_residual: ``residual_norm / ||rhs||_2`` (zero for a zero
            right-hand side).
        preconditioned: Whether a split preconditioner was used.
        krylov: The :class:`KrylovResult` of the MINRES run (its residuals
            are those of the TRANSFORMED system when preconditioned).
        saddle_counts: Applications of ``K`` itself (including the final
            residual).

    References:
        [EQ-LINALG-KKT-005].

    """

    solution: Vector
    multipliers: Vector
    status: str
    converged: bool
    stop_reason: str
    residual_norm: float
    relative_residual: float
    preconditioned: bool
    krylov: KrylovResult
    saddle_counts: OperatorCounts


def solve_saddle_point_minres(
    saddle: SaddlePointOperator,
    rhs_primal: Sequence[float],
    rhs_dual: Sequence[float],
    *,
    half_preconditioner: object | None = None,
    tolerance: float = 1e-10,
    residual_tolerance: float = 1e-8,
    max_iterations: int | None = None,
) -> SaddleSolveResult:
    """Solve ``K z = rhs`` by MINRES, optionally with a symmetric split preconditioner.

    With ``T`` the ``half_preconditioner`` (square, size ``n + m``; ``T'T`` is
    the inverse of the SPD preconditioner ``M``, for instance block diagonal
    with one SPD block for the primal part and one for the Schur complement)
    the system ``(T K T') w = T rhs`` is symmetric and is solved by
    :func:`probstat.linalg.minres`; then ``z = T'w`` [EQ-LINALG-KKT-005].
    Without ``T`` the system is solved as it stands. The residual that decides
    ``converged`` is the UNSCALED one of the original system, so a
    preconditioner cannot hide a large residual in the original norm.

    Args:
        saddle: The operator ``K``.
        rhs_primal: The first block of the right-hand side (length ``n``).
        rhs_dual: The second block (length ``m``).
        half_preconditioner: Optional operator ``T`` (or dense matrix).
        tolerance: MINRES relative tolerance on the (transformed) residual.
        residual_tolerance: Acceptance bound for the original relative
            residual.
        max_iterations: MINRES iteration cap (default ``2 (n + m)``).

    Returns:
        A :class:`SaddleSolveResult`.

    Raises:
        TypeError: If ``saddle`` is not a :class:`SaddlePointOperator`.
        ValueError: If a length or a tolerance is invalid, or ``T`` has the
            wrong shape.

    Equation:
        [EQ-LINALG-KKT-005].

    References:
        [EQ-LINALG-KKT-005], [REF-LANCZOS-1950].

    """
    if not isinstance(saddle, SaddlePointOperator):
        raise TypeError("saddle must be a SaddlePointOperator")
    n, size = saddle.primal_dimension, saddle.shape[0]
    f = as_vector(rhs_primal, name="rhs_primal")
    g = as_vector(rhs_dual, name="rhs_dual")
    if len(f) != n or len(g) != size - n:
        raise ValueError("right-hand side blocks do not match the operator")
    accept = float(residual_tolerance)
    if not (math.isfinite(accept) and accept >= 0.0):
        raise ValueError("residual_tolerance must be finite and non-negative")
    rhs = (*f, *g)
    counted = CountingOperator(saddle)
    if half_preconditioner is None:
        result = minres(
            counted, rhs, tolerance=tolerance, max_iterations=max_iterations
        )
        solution = result.solution
    else:
        half = _as_operator(half_preconditioner, "half_preconditioner")
        if half.shape != (size, size):
            raise ValueError("half_preconditioner must be square of size n + m")
        transposed = TransposedOperator(half)
        system = ComposedOperator([half, counted, transposed])
        result = minres(
            system,
            half.matvec(rhs),
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        solution = half.rmatvec(result.solution)
    applied = counted.matvec(solution)
    residual = tuple(t - a for t, a in zip(rhs, applied, strict=True))
    residual_norm = math.hypot(*residual)
    rhs_norm = math.hypot(*rhs)
    relative = residual_norm / rhs_norm if rhs_norm > 0.0 else 0.0
    if result.converged and relative <= accept:
        status, reason = "converged", result.stop_reason
    elif result.converged:
        status, reason = "stagnation", "unscaled_residual"
    elif result.stop_reason == "max_iterations":
        status, reason = "max_iterations", result.stop_reason
    elif result.stop_reason == "breakdown":
        status, reason = "breakdown", result.stop_reason
    else:
        status, reason = "stagnation", result.stop_reason
    return SaddleSolveResult(
        solution=tuple(solution[:n]),
        multipliers=tuple(solution[n:]),
        status=status,
        converged=status == "converged",
        stop_reason=reason,
        residual_norm=residual_norm,
        relative_residual=relative,
        preconditioned=half_preconditioner is not None,
        krylov=result,
        saddle_counts=counted.counts,
    )
