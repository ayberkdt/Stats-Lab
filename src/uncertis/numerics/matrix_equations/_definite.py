"""Proved lower bounds of the eigenvalues of sparse symmetric matrices.

References:
    [REF-RUMP-2006].

"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import (
    CSRMatrix,
    SparseCholeskyFactorization,
    sparse_add,
    sparse_cholesky,
    sparse_identity,
    symmetric_eigen,
)
from uncertis.numerics.matrix_equations.columns import UNIT, Column, Columns, inner


@_equation("EQ-MATEQ-DECAY-001")
@_source("REF-RUMP-2006", where=None, relation="background")
def smallest_ratio(matrix: CSRMatrix, mass: CSRMatrix | None = None) -> float:
    """Return a lower bound of ``x' H x / x' M x`` for a positive definite ``H``.

    An estimate comes from the inverse iteration of Lanczos. The bound is then proved:
    the factorization of ``H - a M - c`` runs to its end, where ``c`` covers all
    rounding errors.

    References:
        [EQ-MATEQ-DECAY-001], [REF-RUMP-2006]. No other equation is evaluated.

    """
    n = matrix.shape[0]
    weights = sparse_identity(n) if mass is None else mass
    # The sum with ``0 M`` has the pattern of all matrices below.
    whole = sparse_add(matrix, weights, alpha=1.0, beta=0.0)
    factor = sparse_cholesky(whole, "min_degree", pivot_tolerance=0.0)
    if not factor.converged:
        raise ValueError("the matrix is not positive definite")
    estimate = 1.0 / _largest_inverse(factor, weights)
    for loss in (1e-9, 1e-7, 1e-5, 1e-3, 0.03, 0.2, 0.6, 0.9):
        bound = estimate * (1.0 - loss)
        if _positive(matrix, weights, bound, factor):
            return bound
    raise ArithmeticError("rounding errors hide the smallest eigenvalue")


@_equation("EQ-MATEQ-DECAY-001")
@_source("REF-RUMP-2006", where=None, relation="background")
def _positive(
    matrix: CSRMatrix,
    weights: CSRMatrix,
    share: float,
    earlier: SparseCholeskyFactorization,
) -> bool:
    """Return whether a factorization proves ``H >= a M``.

    If the elimination for a symmetric matrix ``S`` ends with positive pivots, the
    eigenvalues of ``S`` are at least ``-c`` with ``c = (k + 1) u tr(S)`` up to terms of
    second order, where ``k`` is the largest number of entries in a row of the factor.

    References:
        [EQ-MATEQ-DECAY-001], [REF-RUMP-2006]. No other equation is evaluated.

    """
    moved = sparse_add(matrix, weights, alpha=1.0, beta=-share)
    diagonal = moved.diagonal()
    if min(diagonal) <= 0.0:
        return False
    terms = max(Counter(earlier.factor_indices).values(), default=0) + 1
    rows = max(matrix.row_norms(1)) + share * max(weights.row_norms(1))
    guard = 1.01 * (terms + 3) * UNIT * math.fsum(diagonal) + 4.0 * UNIT * rows
    moved = moved.shift_diagonal(-guard)
    try:
        found = sparse_cholesky(moved, pivot_tolerance=0.0, symbolic=earlier.symbolic)
    except ValueError:
        # An entry that became zero has left the pattern.
        found = sparse_cholesky(moved, "min_degree", pivot_tolerance=0.0)
    return found.converged


@_equation("EQ-MATEQ-DECAY-001")
@_source("REF-RUMP-2006", where=None, relation="background")
def _largest_inverse(factor: SparseCholeskyFactorization, mass: CSRMatrix) -> float:
    """Return the largest eigenvalue of ``H^(-1) M`` with the method of Lanczos.

    References:
        [EQ-MATEQ-DECAY-001], [REF-RUMP-2006]. No other equation is evaluated.

    """
    rng = random.Random(1)
    v = [1.0 + 0.1 * rng.random() for _ in range(mass.shape[0])]
    heavy: Sequence[float] = mass.matvec(v)
    length = math.sqrt(inner(v, heavy))
    v = [x / length for x in v]
    basis: Columns = [v]
    weighted: Columns = [[x / length for x in heavy]]
    diagonal: list[float] = []
    off: list[float] = []
    best = 0.0
    for _ in range(min(60, len(v))):
        w: Column = list(factor.solve(weighted[-1]))
        diagonal.append(inner(w, weighted[-1]))
        for _ in range(2):
            for q, p in zip(basis, weighted, strict=True):
                share = inner(p, w)
                w = [x - share * y for x, y in zip(w, q, strict=True)]
        heavy = mass.matvec(w)
        length = math.sqrt(max(inner(w, heavy), 0.0))
        k = len(diagonal)
        small = [
            [
                diagonal[i] if i == j else off[min(i, j)] if abs(i - j) == 1 else 0.0
                for j in range(k)
            ]
            for i in range(k)
        ]
        top = max(symmetric_eigen(tuple(map(tuple, small)))[0])
        if top - best <= 1e-12 * top or length <= 1e-14 * top:
            return top
        best = top
        off.append(length)
        basis.append([x / length for x in w])
        weighted.append([x / length for x in heavy])
    return best
