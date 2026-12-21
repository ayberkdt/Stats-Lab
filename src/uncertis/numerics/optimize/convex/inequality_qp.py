"""Convex quadratic programs with inequality constraints: a primal active-set method.

:func:`solve_convex_qp` solves

    ``min 1/2 x'Hx + q'x``  subject to  ``A_eq x = b_eq``,  ``A_in x <= b_in``

for a symmetric positive SEMIdefinite ``H`` and small dense data, with the
sign convention ``L = f + lambda'(A_eq x - b_eq) + nu'(A_in x - b_in)`` and
``nu >= 0`` [EQ-OPT-QP-001], [EQ-OPT-QP-002]. Bounds are ordinary rows
(:func:`box_constraint_rows` builds them).

Method (a primal active-set method, [REF-NOCEDAL-WRIGHT-2006, Section 16.5]):

1. Equality rows are analyzed by
   :func:`uncertis.numerics.linalg.analyze_equality_constraints`
   (redundant consistent rows are dropped, their multipliers are zero and not
   unique; an inconsistent system is reported with a checked certificate).
   Every row is divided by its largest entry (``row_scaling``) so that
   feasibility and blocking tests do not depend on the row units; the
   multipliers are mapped back (``nu_i = nu_hat_i / s_i``).
2. Phase I (skipped when the start is feasible): the same method solves the
   linear program ``min t`` subject to ``A_in x - t <= b_in``, ``t >= -1``,
   ``A_eq x = b_eq`` from the start ``t = max(A_in x_0 - b_in)`` and stops as
   soon as ``t <= 0``. If its optimum has ``t`` above
   ``feasibility_tolerance max(length, ||x||)`` the problem is infeasible and the
   optimal multipliers of the linear program give a Farkas vector (a smaller
   positive optimum is also tried for an exact certificate; when none verifies
   the status is ``"suspected_infeasible"`` or the point is accepted as
   feasible within the tolerance).
3. Working set ``W`` of inequality rows with linearly independent rows
   (together with the equality rows). It starts from the rows whose slack at
   the start is zero to the rounding of the row's own terms, and the rows
   violated within the feasibility tolerance; a row with a small positive
   slack is not assumed active, because a row keeps the slack it entered
   ``W`` with, and it is reached by a step instead. Each iteration solves the
   equality subproblem ``min 1/2 p'Hp + g'p`` subject to ``A_W p = 0``
   (``g = H x + q``)
   by :func:`uncertis.numerics.optimize.solve_equality_qp` when the reduced Hessian
   ``Z'HZ`` is positive definite, and otherwise by an eigen-decomposition of
   ``Z'HZ``: a zero-curvature direction with a nonzero reduced gradient gives a
   ray, the rest a minimum-norm step.
4. A step ``p`` is cut at the blocking constraint with the smallest step
   length ``alpha`` (ties: lowest index), which joins ``W``. At a stationary
   point the multipliers of ``W`` are inspected: all ``nu >= -tol`` ends the
   run, otherwise the most negative one leaves ``W`` (ties: lowest index).
5. Degeneracy: when the working set of a stalled run repeats (a state
   ``(x, W)`` that returns without progress is a cycle), the method switches to
   Bland's rule [REF-BLAND-1977] (release the lowest index with a negative
   multiplier, block at the lowest index). Its finiteness is a classical
   result for the SIMPLEX method on linear programs, cited and not read here,
   and it is not derived for this active-set method even when ``H = 0``; the
   rule is used as a documented heuristic: a
   second repeat is reported as ``"stagnation"`` with ``stop_reason =
   "cycling"`` instead of being hidden, and ``anti_cycling="none"`` reports the
   first repeat. No finiteness statement is claimed for either kind of problem.
   [REF-NOCEDAL-WRIGHT-2006] is cited from the literature and was NOT read in
   this work; every statement is checked by the exact oracles of the tests.

Certificates are exact: ``"infeasible_certified"`` carries ``y = (y_eq, y_in)``
with ``y_in >= 0``, ``A_eq'y_eq + A_in'y_in = 0`` and ``b'y < 0`` verified in
``fractions.Fraction`` arithmetic on the stored data (a computed float vector is
first projected on the exact solution set of the linear relations; the check
runs on the projected rational vector, which is returned);
``"unbounded_certified"`` carries a direction ``d`` with ``H d = 0``,
``A_eq d = 0``, ``A_in d <= 0`` and ``q'd < 0``, verified the same way (for a
positive semidefinite ``H`` and ``H d = 0`` the objective is ``f(x) + t q'd``
along ``d`` from any feasible ``x``). A candidate whose exact check fails is
returned as ``"suspected_infeasible"`` or ``"stagnation"`` with the unverified
vector, never as a certificate. :func:`verify_infeasibility_certificate` and
:func:`verify_recession_direction` are the checks, usable on any data.

Common pitfalls:
    - The inequality multipliers follow ``L = f + nu'(A_in x - b_in)`` with
      ``nu >= 0``: for ``min 1/2||x - (2, 0)||^2`` with ``x1 + x2 <= 1`` the
      solution is ``x = (3/2, -1/2)`` and ``nu = 1/2``.
    - ``converged`` needs the scaled KKT residuals within ``tolerance``; a
      positive semidefinite ``H`` may give a whole face of solutions
      (``solution_unique`` is ``False``), and then ``x`` is one point of it.
    - At a degenerate vertex (more active rows than unknowns) the multipliers
      are not unique (``multipliers_unique`` is ``False``); the ones returned
      come from an independent working set.
    - ``dual_lower_bound`` is a bound only under the stated condition (see
      :class:`ConvexQPResult`); otherwise it is ``nan``.
    - ``H`` must be positive semidefinite within a tolerance; a nonconvex ``H``
      is refused as ``"unsupported"`` (this is not a nonconvex QP solver).

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-OPT-QP-001], [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006],
    [REF-BLAND-1977].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._dense import dot as _dot
from uncertis.core._dense import infinity_norm as _inf
from uncertis.numerics._shared import matrix_norm_inf as _row_norm
from uncertis.numerics.linalg.dense import (
    Matrix,
    Vector,
    as_matrix,
    as_vector,
    check_symmetric,
    solve_spd,
    symmetric_eigen,
    transpose,
)
from uncertis.numerics.linalg.kkt import analyze_equality_constraints
from uncertis.numerics.linalg.qr import householder_qr
from uncertis.numerics.optimize.convex.equality_qp import solve_equality_qp

__all__ = [
    "ConvexQPResult",
    "InequalityKKTResidual",
    "QPInfeasibilityCertificate",
    "RecessionCertificate",
    "box_constraint_rows",
    "solve_convex_qp",
    "verify_infeasibility_certificate",
    "verify_recession_direction",
]

_EPS = 2.0**-52
_TIE = 1e-12


# ---------------------------------------------------------------------------
# small dense helpers (compensated sums)
# ---------------------------------------------------------------------------


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _matvec(matrix: Sequence[Sequence[float]], vector: Sequence[float]) -> Vector:
    """Return ``A x`` with compensated sums.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    return tuple(_dot(row, vector) for row in matrix)


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _rmatvec(
    rows: Sequence[Sequence[float]], weights: Sequence[float], size: int
) -> Vector:
    """Return ``A'w`` for the row list ``A`` with compensated sums.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    return tuple(
        math.fsum(w * row[j] for w, row in zip(weights, rows, strict=True))
        for j in range(size)
    )


# ---------------------------------------------------------------------------
# exact (Fraction) checks
# ---------------------------------------------------------------------------


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _frac_rows(rows: Sequence[Sequence[float | Fraction]]) -> list[list[Fraction]]:
    """Return the exact rational copy of a float (or rational) matrix.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

    """
    return [[Fraction(v) for v in row] for row in rows]


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _frac_independent(rows: list[list[Fraction]]) -> list[int]:
    """Return the indices of a maximal linearly independent subset of rows.

    Exact Gaussian elimination in rational arithmetic, rows taken in order.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    basis: list[tuple[int, list[Fraction]]] = []  # (pivot column, reduced row)
    chosen: list[int] = []
    for index, row in enumerate(rows):
        work = list(row)
        for pivot, base in basis:
            if work[pivot] != 0:
                factor = work[pivot] / base[pivot]
                work = [w - factor * b for w, b in zip(work, base, strict=True)]
        pivot_col = next((j for j, w in enumerate(work) if w != 0), None)
        if pivot_col is not None:
            basis.append((pivot_col, work))
            chosen.append(index)
    return chosen


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _frac_solve(a: list[list[Fraction]], b: list[Fraction]) -> list[Fraction]:
    """Solve the nonsingular rational system ``a x = b`` exactly.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    size = len(a)
    aug = [list(a[i]) + [b[i]] for i in range(size)]
    for col in range(size):
        pivot = next(r for r in range(col, size) if aug[r][col] != 0)
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for r in range(size):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col] / aug[col][col]
                aug[r] = [u - factor * w for u, w in zip(aug[r], aug[col], strict=True)]
    return [aug[i][size] / aug[i][i] for i in range(size)]


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _project_on_null_space(
    rows: list[list[Fraction]], vector: list[Fraction]
) -> list[Fraction]:
    """Return the exact orthogonal projection of ``v`` on ``{y : rows y = 0}``.

    The projection is ``v - M'(M M')^-1 M v`` for an independent subset ``M``
    of the rows, evaluated in rational arithmetic, so ``M y = 0`` holds
    exactly for the result.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    keep = _frac_independent(rows)
    if not keep:
        return list(vector)
    m = [rows[i] for i in keep]
    gram = [
        [sum((u * w for u, w in zip(ri, rj, strict=True)), Fraction(0)) for rj in m]
        for ri in m
    ]
    rhs = [
        sum((u * w for u, w in zip(ri, vector, strict=True)), Fraction(0)) for ri in m
    ]
    coefficients = _frac_solve(gram, rhs)
    return [
        vector[j]
        - sum((c * ri[j] for c, ri in zip(coefficients, m, strict=True)), Fraction(0))
        for j in range(len(vector))
    ]


@dataclass(frozen=True, slots=True)
class QPInfeasibilityCertificate:
    """A Farkas certificate of ``A_eq x = b_eq``, ``A_in x <= b_in`` being empty.

    Exact rational vectors with ``A_eq'y_eq + A_in'y_in = 0``, ``y_in >= 0``
    and ``b_eq'y_eq + b_in'y_in < 0``: a feasible ``x`` would give ``0 = x'(A'y)
    = y_eq'(A_eq x) + y_in'(A_in x) <= y_eq'b_eq + y_in'b_in < 0`` [EQ-OPT-QP-002].

    Attributes:
        equality: ``y_eq`` (``Fraction`` entries; free sign).
        inequality: ``y_in`` (``Fraction`` entries; non-negative).
        stationarity: Largest ``|(A'y)_j|`` in exact arithmetic (zero).
        gap: ``b'y`` in exact arithmetic (negative).
        source: ``"phase_one"``, ``"equality"`` or ``"row"``.

    References:
        [EQ-OPT-QP-002].

    """

    equality: tuple[Fraction, ...]
    inequality: tuple[Fraction, ...]
    stationarity: Fraction
    gap: Fraction
    source: str


@dataclass(frozen=True, slots=True)
class RecessionCertificate:
    """A checked recession direction of an unbounded convex QP.

    Exact rational direction ``d`` with ``H d = 0``, ``A_eq d = 0``,
    ``A_in d <= 0`` and ``q'd < 0``: for every feasible ``x`` and ``t >= 0``,
    ``x + t d`` is feasible and ``f(x + t d) = f(x) + t q'd`` tends to minus
    infinity [EQ-OPT-QP-002].

    Attributes:
        direction: ``d`` (``Fraction`` entries).
        slope: ``q'd`` in exact arithmetic (negative).
        curvature_residual: Largest ``|(H d)_j|`` in exact arithmetic (zero).
        equality_residual: Largest ``|(A_eq d)_i|`` in exact arithmetic (zero).
        inequality_excess: Largest ``(A_in d)_i`` (not positive).
        base_point: A point that satisfies ``A_eq x = b_eq`` and ``A_in x <=
            b_in`` EXACTLY (``Fraction`` entries), so the ray starts inside the
            feasible set; ``None`` only for a ray checked without a point.

    References:
        [EQ-OPT-QP-002].

    """

    direction: tuple[Fraction, ...]
    slope: Fraction
    curvature_residual: Fraction
    equality_residual: Fraction
    inequality_excess: Fraction
    base_point: tuple[Fraction, ...] | None = None


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _exact_rows(
    matrix: Sequence[Sequence[float]] | None, width: int
) -> list[list[Fraction]]:
    """Return the exact rational rows (empty list for ``None``).

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

    """
    if matrix is None:
        return []
    return [[Fraction(v) for v in row] for row in matrix]


@_equation("EQ-OPT-QP-002")
@_scientific_method(
    "uncertis.verify_infeasibility_certificate",
    operation="numerics.optimize.farkas_certificate_check",
)
def verify_infeasibility_certificate(
    equality_jacobian: Sequence[Sequence[float]] | None,
    equality_rhs: Sequence[float] | None,
    inequality_jacobian: Sequence[Sequence[float]] | None,
    inequality_rhs: Sequence[float] | None,
    equality_y: Sequence[float | Fraction],
    inequality_y: Sequence[float | Fraction],
) -> bool:
    """Check a Farkas vector in exact rational arithmetic.

    ``True`` exactly when ``A_eq'y_eq + A_in'y_in = 0``, every ``y_in >= 0`` and
    ``b_eq'y_eq + b_in'y_in < 0`` hold for the data as stored (floats are
    converted exactly). No tolerance is used.

    Args:
        equality_jacobian: ``A_eq`` or ``None``.
        equality_rhs: ``b_eq`` or ``None``.
        inequality_jacobian: ``A_in`` or ``None``.
        inequality_rhs: ``b_in`` or ``None``.
        equality_y: ``y_eq`` (floats or ``Fraction``).
        inequality_y: ``y_in``.

    Returns:
        Whether ``y`` certifies that no ``x`` is feasible.

    Raises:
        ValueError: If a length disagrees.

    Equation:
        [EQ-OPT-QP-002].

    References:
        [EQ-OPT-QP-002].

    """
    ae = _exact_rows(equality_jacobian, 0)
    ai = _exact_rows(inequality_jacobian, 0)
    be = [Fraction(v) for v in (equality_rhs or ())]
    bi = [Fraction(v) for v in (inequality_rhs or ())]
    ye = [Fraction(v) for v in equality_y]
    yi = [Fraction(v) for v in inequality_y]
    if len(ae) != len(be) or len(ai) != len(bi) or len(ye) != len(ae):
        raise ValueError("equality data and certificate lengths disagree")
    if len(yi) != len(ai):
        raise ValueError("inequality data and certificate lengths disagree")
    widths = {len(row) for row in ae} | {len(row) for row in ai}
    if len(widths) > 1:
        raise ValueError("all constraint rows must have the same width")
    if any(v < 0 for v in yi):
        return False
    width = len(ae[0]) if ae else (len(ai[0]) if ai else 0)
    for j in range(width):
        total = sum((y * row[j] for y, row in zip(ye, ae, strict=True)), Fraction(0))
        total += sum((y * row[j] for y, row in zip(yi, ai, strict=True)), Fraction(0))
        if total != 0:
            return False
    gap = sum((y * b for y, b in zip(ye, be, strict=True)), Fraction(0))
    gap += sum((y * b for y, b in zip(yi, bi, strict=True)), Fraction(0))
    return gap < 0


@_equation("EQ-OPT-QP-002")
@_scientific_method(
    "uncertis.verify_recession_direction",
    operation="numerics.optimize.recession_direction_check",
)
def verify_recession_direction(
    hessian: Sequence[Sequence[float]],
    linear: Sequence[float],
    equality_jacobian: Sequence[Sequence[float]] | None,
    inequality_jacobian: Sequence[Sequence[float]] | None,
    direction: Sequence[float | Fraction],
) -> bool:
    """Check a recession direction of a convex QP in exact rational arithmetic.

    ``True`` exactly when ``H d = 0``, ``A_eq d = 0``, ``A_in d <= 0`` and
    ``q'd < 0`` hold for the data as stored (floats are converted exactly). For
    a positive semidefinite ``H`` such a ``d`` makes the QP unbounded below
    whenever it is feasible. No tolerance is used; the semidefiniteness of
    ``H`` is the caller's assumption.

    Args:
        hessian: ``H``.
        linear: ``q``.
        equality_jacobian: ``A_eq`` or ``None``.
        inequality_jacobian: ``A_in`` or ``None``.
        direction: ``d`` (floats or ``Fraction``).

    Returns:
        Whether ``d`` is a descent recession direction.

    Equation:
        [EQ-OPT-QP-002].

    References:
        [EQ-OPT-QP-002].

    """
    d = [Fraction(v) for v in direction]
    h = _exact_rows(hessian, len(d))
    q = [Fraction(v) for v in linear]
    ae = _exact_rows(equality_jacobian, len(d))
    ai = _exact_rows(inequality_jacobian, len(d))
    if (
        len(q) != len(d)
        or any(len(row) != len(d) for row in h)
        or any(len(row) != len(d) for row in ae)
        or any(len(row) != len(d) for row in ai)
    ):
        raise ValueError("hessian, linear, rows and direction must have one width")

    def times(row: list[Fraction]) -> Fraction:
        """Return the exact product of one row with ``d``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return sum((u * w for u, w in zip(row, d, strict=True)), Fraction(0))

    if any(times(row) != 0 for row in h) or any(times(row) != 0 for row in ae):
        return False
    if any(times(row) > 0 for row in ai):
        return False
    return sum((u * w for u, w in zip(q, d, strict=True)), Fraction(0)) < 0


@_equation("EQ-OPT-QP-002")
def _farkas_exact(
    ae: Matrix,
    be: Vector,
    ai: Matrix,
    bi: Vector,
    y_eq: Sequence[float],
    y_in: Sequence[float],
    source: str,
) -> QPInfeasibilityCertificate | None:
    """Turn a computed Farkas vector into an exactly verified one, or ``None``.

    The float vector is projected on the exact null space of the stacked rows of
    its support (then of all rows), then the sign and the gap are verified
    exactly by :func:`verify_infeasibility_certificate`. A vector that fails
    both attempts is not a certificate (rows that are parallel only up to
    rounding of the stored data can make an exact certificate need components
    far outside the support).

    References:
        [EQ-OPT-QP-002].

    """
    n = len(ae[0]) if ae else (len(ai[0]) if ai else 0)
    support_e = [i for i, v in enumerate(y_eq) if v != 0.0]
    support_i = [i for i, v in enumerate(y_in) if v > 0.0]
    wide_e = list(range(len(ae)))
    wide_i = list(range(len(ai)))
    # First the support of the computed vector; then every row, which allows
    # tiny exact corrections on rows that are nearly (not exactly) parallel.
    for sup_e, sup_i in ((support_e, support_i), (wide_e, wide_i)):
        stacked = [ae[i] for i in sup_e] + [ai[i] for i in sup_i]
        if not stacked:
            continue
        values = [Fraction(y_eq[i]) for i in sup_e] + [Fraction(y_in[i]) for i in sup_i]
        columns = [[Fraction(row[j]) for row in stacked] for j in range(n)]
        projected = _project_on_null_space(columns, values)
        full_e = [Fraction(0)] * len(ae)
        full_i = [Fraction(0)] * len(ai)
        for k, i in enumerate(sup_e):
            full_e[i] = projected[k]
        for k, i in enumerate(sup_i):
            full_i[i] = projected[len(sup_e) + k]
        if not support_i:
            gap_try = sum(
                (y * Fraction(b) for y, b in zip(full_e, be, strict=True)),
                Fraction(0),
            ) + sum(
                (y * Fraction(b) for y, b in zip(full_i, bi, strict=True)),
                Fraction(0),
            )
            if gap_try > 0:
                full_e = [-v for v in full_e]
                full_i = [-v for v in full_i]
        # A positive multiple of a certificate is a certificate: scale the
        # largest entry to one, then prefer short rationals when they pass
        # the same exact check.
        peak = max((abs(v) for v in (*full_e, *full_i)), default=Fraction(0))
        if peak > 0:
            full_e = [v / peak for v in full_e]
            full_i = [v / peak for v in full_i]
        short_e = [v.limit_denominator(10**9) for v in full_e]
        short_i = [v.limit_denominator(10**9) for v in full_i]
        if verify_infeasibility_certificate(
            ae or None, be or None, ai or None, bi or None, short_e, short_i
        ):
            full_e, full_i = short_e, short_i
        if not verify_infeasibility_certificate(
            ae or None, be or None, ai or None, bi or None, full_e, full_i
        ):
            continue
        gap = sum(
            (y * Fraction(b) for y, b in zip(full_e, be, strict=True)), Fraction(0)
        )
        gap += sum(
            (y * Fraction(b) for y, b in zip(full_i, bi, strict=True)), Fraction(0)
        )
        return QPInfeasibilityCertificate(
            equality=tuple(full_e),
            inequality=tuple(full_i),
            stationarity=Fraction(0),
            gap=gap,
            source=source,
        )
    return None


@_equation("EQ-OPT-QP-002")
def _recession_exact(
    h: Matrix,
    q: Vector,
    ae: Matrix,
    ai: Matrix,
    direction: Sequence[float],
) -> RecessionCertificate | None:
    """Turn a computed descent ray into an exactly verified one, or ``None``.

    The direction is projected on the exact null space of ``H``, ``A_eq`` and
    the inequality rows that are (numerically) zero along it; the exact check
    of :func:`verify_recession_direction` then decides.

    References:
        [EQ-OPT-QP-002].

    """
    scale = _inf(direction)
    if scale == 0.0:
        return None
    unit = tuple(v / scale for v in direction)
    tight = [
        row
        for row in ai
        if abs(_dot(row, unit)) <= 1e-9 * max(_inf(row), 1e-300) * len(unit)
    ]
    rows = _frac_rows(h) + _frac_rows(ae) + _frac_rows(tight)
    projected = _project_on_null_space(rows, [Fraction(v) for v in unit])
    if not verify_recession_direction(h, q, ae or None, ai or None, projected):
        return None
    he = _frac_rows(h)
    ae_x = _frac_rows(ae)
    ai_x = _frac_rows(ai)

    def times(row: list[Fraction]) -> Fraction:
        """Return the exact product of one row with the projected direction.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return sum((u * w for u, w in zip(row, projected, strict=True)), Fraction(0))

    return RecessionCertificate(
        direction=tuple(projected),
        slope=sum(
            (Fraction(u) * w for u, w in zip(q, projected, strict=True)), Fraction(0)
        ),
        curvature_residual=max((abs(times(r)) for r in he), default=Fraction(0)),
        equality_residual=max((abs(times(r)) for r in ae_x), default=Fraction(0)),
        inequality_excess=max((times(r) for r in ai_x), default=Fraction(0)),
    )


# ---------------------------------------------------------------------------
# KKT residual record
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InequalityKKTResidual:
    """KKT residuals of a QP with equality and inequality rows (max norms).

    The scales are ``max`` of the natural magnitudes of the terms (at least
    one when all vanish), so a tolerance is meaningful across units
    [EQ-OPT-QP-002]. The three scaled residuals of the stationarity and of
    the two kinds of rows are taken row by row: each row is divided by the
    size of its own terms, after a rounding allowance of eight ulps of the
    largest scale of the problem, so that a variable or a row of small
    numbers is not judged against a large one. An error in a component of
    ``x`` below that allowance (about ``8 eps max(||x||, ||q|| / ||H||)``)
    is not resolved.

    Attributes:
        stationarity: ``||H x + q + A_eq'lambda + A_in'nu||``.
        equality_violation: ``||A_eq x - b_eq||``.
        inequality_violation: ``max(0, max_i (A_in x - b_in)_i)``.
        dual_sign_violation: ``max(0, max_i (-nu_i))``.
        complementarity: ``max_i |nu_i (A_in x - b_in)_i|``.
        stationarity_scale: ``max(||H|| ||x||, ||q||, ||A_eq|| ||lambda||,
            ||A_in|| ||nu||, ...)``.
        equality_scale: ``max(||A_eq|| ||x||, ||b_eq||)``.
        inequality_scale: ``max(||A_in|| ||x||, ||b_in||)``.
        dual_scale: ``||nu||``.
        complementarity_scale: ``max_i |nu_i| max(|g_i| |x|, |g_i x|,
            |b_i|)`` (``||nu|| * inequality_scale`` when that vanishes).
            The complementarity products subtract ``|nu_i|`` times the
            rounding floor ``8 eps max(||x||, length)`` before dividing.
        scaled_stationarity: Largest row value of ``max(0, |r_i| - 8 eps
            stationarity_scale) / t_i``, where ``r_i`` is row ``i`` of the
            stationarity vector and ``t_i = max(sum_j |H_ij x_j|, |q_i|,
            sum_k |A_eq,ki lambda_k|, sum_k |A_in,ki nu_k|)`` is the size of
            its own terms (``stationarity_scale`` when they vanish).
        scaled_equality: Largest row value of ``max(0, |A_eq x - b_eq|_i -
            8 eps (max(||x||, length) + equality_scale)) / max(sum_j
            |A_eq,ij x_j|, |b_eq,i|)``.
        scaled_inequality: Largest row value of ``max(0, (A_in x - b_in)_i -
            8 eps (max(||x||, length) + inequality_scale)) / max(sum_j
            |A_in,ij x_j|, |b_in,i|)``.
        scaled_dual_sign: ``dual_sign_violation / dual_scale``.
        scaled_complementarity: ``complementarity / complementarity_scale``.
        objective: ``1/2 x'Hx + q'x``.
        lagrangian: ``objective + lambda'(A_eq x - b_eq) + nu'(A_in x - b_in)``.

    References:
        [EQ-OPT-QP-002].

    """

    stationarity: float
    equality_violation: float
    inequality_violation: float
    dual_sign_violation: float
    complementarity: float
    stationarity_scale: float
    equality_scale: float
    inequality_scale: float
    dual_scale: float
    complementarity_scale: float
    scaled_stationarity: float
    scaled_equality: float
    scaled_inequality: float
    scaled_dual_sign: float
    scaled_complementarity: float
    objective: float
    lagrangian: float

    @property
    @_equation("EQ-OPT-QP-002")
    def max_scaled(self) -> float:
        """Return the largest of the five scaled residuals.

        References:
            [EQ-OPT-QP-002]. No further equation is evaluated.

        """
        return max(
            self.scaled_stationarity,
            self.scaled_equality,
            self.scaled_inequality,
            self.scaled_dual_sign,
            self.scaled_complementarity,
        )


@_equation("EQ-OPT-QP-002")
def _kkt(
    h: Matrix,
    q: Vector,
    e: Matrix,
    be: Vector,
    g: Matrix,
    bg: Vector,
    x: Vector,
    lam: Vector,
    nu: Vector,
    length: float = 0.0,
) -> InequalityKKTResidual:
    """Return the residuals of ``(x, lambda, nu)`` for the given row data.

    ``length`` is a reference length of the problem (unit of ``x``); it enters
    the primal scales so that a correct ``x`` at rounding level with zero
    right-hand sides is not judged against noise.

    References:
        [EQ-OPT-QP-002].

    """
    n = len(q)
    hx = _matvec(h, x)
    at_lam = _rmatvec(e, lam, n) if e else (0.0,) * n
    at_nu = _rmatvec(g, nu, n) if g else (0.0,) * n
    stationarity_vector = tuple(
        math.fsum([a, b, c, d]) for a, b, c, d in zip(hx, q, at_lam, at_nu, strict=True)
    )
    ex = _matvec(e, x)
    gx = _matvec(g, x)
    eq_residual = tuple(u - v for u, v in zip(ex, be, strict=True))
    slack = tuple(u - v for u, v in zip(gx, bg, strict=True))
    stationarity = _inf(stationarity_vector)
    equality = _inf(eq_residual)
    inequality = max(0.0, max(slack, default=0.0))
    dual_sign = max(0.0, max((-v for v in nu), default=0.0))
    complementarity = max(
        (abs(v * s) for v, s in zip(nu, slack, strict=True)), default=0.0
    )
    h_norm = _row_norm(h)
    e_norm = _row_norm(e)
    g_norm = _row_norm(g)
    x_norm = _inf(x)
    nu_norm = _inf(nu)
    s_scale = (
        max(
            h_norm * max(x_norm, length),
            _inf(q),
            e_norm * _inf(lam),
            g_norm * nu_norm,
            _inf(hx),
            _inf(at_lam),
            _inf(at_nu),
        )
        or 1.0
    )
    # The primal scales are those of the row data alone. The reference length
    # (which contains ``||q|| / ||H||`` and so grows with the linear term)
    # enters only as the rounding floor of the primal residuals: a point
    # reached by steps of that length carries an absolute error of a few
    # ulps of it, and a residual below that floor is rounding, not violation.
    floor = 8.0 * _EPS * max(x_norm, length)
    e_scale = max(e_norm * x_norm, _inf(ex), _inf(be)) or e_norm * length or 1.0
    g_scale = max(g_norm * x_norm, _inf(gx), _inf(bg)) or g_norm * length or 1.0
    d_scale = nu_norm or 1.0
    # Each product ``nu_i * slack_i`` is compared with ``nu_i`` times the size
    # of its own row terms, so a large multiplier cannot hide behind a scale
    # that is inflated by the reference length.
    row_terms = tuple(
        max(
            sum(abs(a * b) for a, b in zip(row, x, strict=True)),
            abs(gv),
            abs(bv),
        )
        for row, gv, bv in zip(g, gx, bg, strict=True)
    )
    c_scale = max((abs(v) * t for v, t in zip(nu, row_terms, strict=True)), default=0.0)
    c_scale = c_scale or (nu_norm * g_scale) or 1.0
    comp_excess = max(
        (max(0.0, abs(v * s) - abs(v) * floor) for v, s in zip(nu, slack, strict=True)),
        default=0.0,
    )
    # Each row is judged against the size of its own terms, after the
    # rounding of the whole problem (a few ulps of the largest scale) is
    # taken off: a row of small numbers cannot hide behind a large one.
    s_floor = 8.0 * _EPS * s_scale
    row_stationarity = 0.0
    for i, value in enumerate(stationarity_vector):
        terms = (
            max(
                sum(abs(a * b) for a, b in zip(h[i], x, strict=True)),
                abs(q[i]),
                sum(abs(row[i] * v) for row, v in zip(e, lam, strict=True)),
                sum(abs(row[i] * v) for row, v in zip(g, nu, strict=True)),
            )
            or s_scale
        )
        row_stationarity = max(row_stationarity, max(0.0, abs(value) - s_floor) / terms)
    e_floor = floor + 8.0 * _EPS * e_scale
    row_equality = 0.0
    for row, value, bv in zip(e, eq_residual, be, strict=True):
        terms = max(sum(abs(a * b) for a, b in zip(row, x, strict=True)), abs(bv))
        row_equality = max(
            row_equality, max(0.0, abs(value) - e_floor) / (terms or e_scale)
        )
    g_floor = floor + 8.0 * _EPS * g_scale
    row_inequality = max(
        (
            max(0.0, s - g_floor) / (terms or g_scale)
            for s, terms in zip(slack, row_terms, strict=True)
        ),
        default=0.0,
    )
    objective = 0.5 * _dot(x, hx) + _dot(q, x)
    lagrangian = objective + _dot(lam, eq_residual) + _dot(nu, slack)
    return InequalityKKTResidual(
        stationarity=stationarity,
        equality_violation=equality,
        inequality_violation=inequality,
        dual_sign_violation=dual_sign,
        complementarity=complementarity,
        stationarity_scale=s_scale,
        equality_scale=e_scale,
        inequality_scale=g_scale,
        dual_scale=d_scale,
        complementarity_scale=c_scale,
        scaled_stationarity=row_stationarity,
        scaled_equality=row_equality,
        scaled_inequality=row_inequality,
        scaled_dual_sign=dual_sign / d_scale,
        scaled_complementarity=comp_excess / c_scale,
        objective=objective,
        lagrangian=lagrangian,
    )


# ---------------------------------------------------------------------------
# the working-set subproblem
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Config:
    """Numerical settings shared by the two phases.

    References:
        No mathematical equation is evaluated.

    """

    max_iterations: int
    tolerance: float
    feasibility_tolerance: float
    anti_cycling: str
    step_tolerance: float = 1e-11
    curvature_tolerance: float = 1e-10
    gradient_tolerance: float = 1e-10
    h_norm: float = 0.0
    q_norm: float = 0.0
    length: float = 0.0


@dataclass(frozen=True, slots=True)
class _Face:
    """Result of the equality subproblem on the current face.

    References:
        No mathematical equation is evaluated.

    """

    kind: str  # "step", "ray" or "breakdown"
    vector: Vector = ()
    multipliers: Vector = ()
    reason: str = ""


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _null_basis(rows: Sequence[Vector], n: int) -> tuple[Vector, ...] | None:
    """Return an orthonormal basis of ``null(rows)`` or ``None`` if rank-deficient.

    The thin Householder QR of ``rows'`` gives an orthonormal basis of the row
    space; the null space is completed by repeatedly adding the unit vector
    with the largest residual after projection (twice, for orthogonality).

    References:
        [REF-GOLUB-VANLOAN-2013].

    """
    if not rows:
        return tuple(tuple(1.0 if i == j else 0.0 for i in range(n)) for j in range(n))
    factor = householder_qr(transpose(tuple(rows)))
    if factor.rank_deficient:
        return None
    ortho: list[Vector] = [tuple(col) for col in zip(*factor.q, strict=True)]
    out: list[Vector] = []
    while len(ortho) < n:
        best_vec: Vector = ()
        best_norm = -1.0
        for j in range(n):
            v = [1.0 if i == j else 0.0 for i in range(n)]
            for _ in range(2):
                for u in ortho:
                    c = _dot(u, v)
                    v = [vi - c * ui for vi, ui in zip(v, u, strict=True)]
            norm = math.sqrt(math.fsum(vi * vi for vi in v))
            if norm > best_norm:
                best_vec, best_norm = tuple(v), norm
        unit = tuple(c / best_norm for c in best_vec)
        ortho.append(unit)
        out.append(unit)
    return tuple(out)


@_equation("EQ-OPT-QP-001")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.5", relation="background")
def _face_step(
    h: Matrix, g: Vector, rows: Sequence[Vector], cfg: _Config, gscale: float
) -> _Face:
    """Solve ``min 1/2 p'Hp + g'p`` subject to ``rows p = 0``.

    Positive definite reduced Hessian: :func:`solve_equality_qp` (it also
    returns the multipliers of the rows). Singular reduced Hessian: eigen
    decomposition of ``Z'HZ`` -- a zero-curvature direction with a nonzero
    reduced gradient is returned as a ray, otherwise the minimum-norm step and
    least-squares multipliers. All tolerances are relative to ``||H||`` and
    to ``gscale``, the size of the gradient terms (no absolute floor), so the
    result does not depend on the units of the problem.

    References:
        [EQ-OPT-QP-001], [REF-NOCEDAL-WRIGHT-2006, Section 16.5].

    """
    n = len(g)
    basis = _null_basis(rows, n)
    if basis is None:
        return _Face("breakdown", reason="dependent_working_rows")
    k = len(basis)
    ctol = cfg.curvature_tolerance * cfg.h_norm
    min_eig = math.inf
    reduced_values: Vector = ()
    reduced_vectors: Matrix = ()
    if k:
        hz = [_matvec(h, z) for z in basis]
        reduced = tuple(
            tuple(
                0.5 * (_dot(basis[i], hz[j]) + _dot(basis[j], hz[i])) for j in range(k)
            )
            for i in range(k)
        )
        reduced_values, reduced_vectors = symmetric_eigen(reduced)
        min_eig = reduced_values[0]
    if k == 0:
        # no freedom left: p = 0 and the multipliers solve A'mu = -g
        if not rows:
            return _Face("step", (0.0,) * n, ())
        gram0 = tuple(tuple(_dot(ri, rj) for rj in rows) for ri in rows)
        try:
            mu0 = solve_spd(gram0, tuple(-_dot(r, g) for r in rows))
        except ValueError:
            return _Face("breakdown", reason="multiplier_solve_failed")
        return _Face("step", (0.0,) * n, tuple(mu0))
    if min_eig > ctol:
        zero = (0.0,) * len(rows)
        result = solve_equality_qp(
            h, g, tuple(rows) if rows else None, zero if rows else None
        )
        if result.status == "nonfinite":
            return _Face("breakdown", reason="solution_not_finite")
        if (
            result.status in ("converged", "stagnation")
            and result.x is not None
            and result.multipliers is not None
        ):
            # The routine measures its residual relative to ``||A|| ||x||``,
            # which is rounding noise at ``p = 0``; the check is repeated here
            # against the size of the gradient.
            p, mu = result.x, result.multipliers
            reference = max(gscale, _inf(g), _inf(mu), cfg.h_norm * _inf(p))
            stationary = tuple(
                math.fsum(v)
                for v in zip(
                    _matvec(h, p),
                    g,
                    _rmatvec(rows, mu, n) if rows else (0.0,) * n,
                    strict=True,
                )
            )
            on_face = _matvec(rows, p) if rows else ()
            if _inf(stationary) <= 1e-8 * reference and _inf(on_face) <= (
                1e-8 * _inf(p) + 1e-12 * reference
            ):
                return _Face("step", p, mu)
    # singular reduced Hessian: eigen route
    gz = tuple(_dot(z, g) for z in basis)
    coeff = [
        math.fsum(reduced_vectors[i][j] * gz[i] for i in range(k)) for j in range(k)
    ]
    gtol = cfg.gradient_tolerance * gscale
    zero_set = [j for j in range(k) if reduced_values[j] <= ctol]
    if any(abs(coeff[j]) > gtol for j in zero_set):
        weights = [0.0] * k
        for j in zero_set:
            if abs(coeff[j]) > gtol:
                for i in range(k):
                    weights[i] -= coeff[j] * reduced_vectors[i][j]
        d = tuple(
            math.fsum(weights[i] * basis[i][t] for i in range(k)) for t in range(n)
        )
        return _Face("ray", d)
    w = [0.0] * k
    for j in range(k):
        if j not in zero_set:
            for i in range(k):
                w[i] -= coeff[j] / reduced_values[j] * reduced_vectors[i][j]
    p = tuple(math.fsum(w[i] * basis[i][t] for i in range(k)) for t in range(n))
    if not rows:
        return _Face("step", p, ())
    hp = _matvec(h, p)
    resid = tuple(math.fsum([a, b]) for a, b in zip(hp, g, strict=True))
    gram = tuple(tuple(_dot(ri, rj) for rj in rows) for ri in rows)
    right = tuple(-_dot(r, resid) for r in rows)
    try:
        mu = solve_spd(gram, right)
    except ValueError:
        return _Face("breakdown", reason="multiplier_solve_failed")
    return _Face("step", p, tuple(mu))


# ---------------------------------------------------------------------------
# the active-set loop
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _Outcome:
    """Raw outcome of one active-set run (internal).

    References:
        No mathematical equation is evaluated.

    """

    status: str
    reason: str
    x: Vector
    lam: Vector
    nu: Vector
    working: tuple[int, ...]
    direction: Vector = ()
    iterations: int = 0
    solves: int = 0
    additions: int = 0
    releases: int = 0
    degenerate: int = 0
    bland_steps: int = 0
    events: list[tuple[str, int]] = field(default_factory=list)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _independent_of(rows: Sequence[Vector], new: Vector) -> bool:
    """Return whether ``new`` is linearly independent of ``rows`` (numerically).

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    if not rows:
        return _inf(new) > 0.0
    v = list(new)
    norm0 = math.sqrt(math.fsum(a * a for a in v))
    if norm0 == 0.0:
        return False
    ortho: list[Vector] = []
    for r in rows:
        u = list(r)
        for o in ortho:
            c = _dot(o, u)
            u = [a - c * b for a, b in zip(u, o, strict=True)]
        length = math.sqrt(math.fsum(a * a for a in u))
        if length > 1e-12:
            ortho.append(tuple(a / length for a in u))
    for _ in range(2):
        for o in ortho:
            c = _dot(o, v)
            v = [a - c * b for a, b in zip(v, o, strict=True)]
    return math.sqrt(math.fsum(a * a for a in v)) / norm0 > 1e-8


@_equation("EQ-OPT-QP-002")
@_source("REF-BLAND-1977", where=None, relation="background")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.5", relation="background")
def _run(
    h: Matrix,
    q: Vector,
    e: Matrix,
    g: Matrix,
    bg: Vector,
    x_start: Vector,
    work_start: Sequence[int],
    cfg: _Config,
    early_stop: Callable[[Vector], bool] | None = None,
) -> _Outcome:
    """Run the primal active-set loop from a feasible point.

    ``e`` are independent equality rows (always in the working set), ``g x <=
    bg`` the inequality rows. The returned multipliers belong to the last
    stationary face (``nu`` is zero outside the working set).

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.5], [REF-BLAND-1977],
        [EQ-OPT-QP-002].

    """
    m_e = len(e)
    x = tuple(x_start)
    work = list(work_start)
    out = _Outcome(
        "max_iterations", "iteration_limit", x, (0.0,) * m_e, (0.0,) * len(g), ()
    )
    visited: set[tuple[int, ...]] = set()
    bland = cfg.anti_cycling == "bland_always"
    for iteration in range(cfg.max_iterations):
        out.x = x
        out.working = tuple(work)
        if early_stop is not None and early_stop(x):
            out.status, out.reason = "early_stop", "target_reached"
            return out
        out.iterations = iteration + 1
        key = tuple(sorted(work))
        if key in visited:
            if cfg.anti_cycling != "none" and not bland:
                bland = True
                visited.clear()
            else:
                out.status, out.reason = "stagnation", "cycling"
                return out
        visited.add(key)
        hx = _matvec(h, x)
        grad = tuple(math.fsum([a, b]) for a, b in zip(hx, q, strict=True))
        rows = tuple(e) + tuple(g[i] for i in work)
        gscale = max(_inf(grad), cfg.q_norm, cfg.h_norm * _inf(x))
        face = _face_step(h, grad, rows, cfg, gscale)
        out.solves += 1
        if face.kind == "breakdown":
            out.status, out.reason = "breakdown", face.reason
            return out
        if bland:
            out.bland_steps += 1
        length = max(_inf(x), cfg.length)
        if face.kind == "step" and _inf(face.vector) <= cfg.step_tolerance * length:
            mu = face.multipliers
            lam = tuple(mu[:m_e])
            nu_w = tuple(mu[m_e:])
            dual_tol = cfg.tolerance * gscale
            negative = [
                (nu_w[k], work[k]) for k in range(len(work)) if nu_w[k] < -dual_tol
            ]
            if not negative:
                nu = [0.0] * len(g)
                for k, idx in enumerate(work):
                    nu[idx] = max(nu_w[k], 0.0)
                out.status, out.reason = "optimal", "kkt"
                out.lam, out.nu = lam, tuple(nu)
                return out
            if bland:
                release = min(idx for _, idx in negative)
            else:
                lowest = min(v for v, _ in negative)
                release = min(
                    idx for v, idx in negative if v - lowest <= _TIE * abs(lowest)
                )
            work.remove(release)
            out.releases += 1
            out.events.append(("release", release))
            continue
        direction = face.vector
        threshold = cfg.step_tolerance * _inf(direction)
        ratios: list[tuple[float, int]] = []
        for i, row in enumerate(g):
            if i in work:
                continue
            rate = _dot(row, direction)
            if rate > threshold:
                ratios.append((max(0.0, bg[i] - _dot(row, x)) / rate, i))
        best = min((a for a, _ in ratios), default=math.inf)
        blocker = min((i for a, i in ratios if a <= best * (1.0 + _TIE)), default=-1)
        if face.kind == "ray":
            if blocker < 0:
                out.status, out.reason = "unbounded", "ray_without_blocking_constraint"
                out.direction = direction
                return out
            alpha = best
            take_block = True
            # A direction whose curvature is tiny but not zero has a finite
            # line minimizer; overshooting it to a distant blocker would not
            # decrease the objective.
            curvature = _dot(direction, _matvec(h, direction))
            if curvature > 1e-14 * cfg.h_norm * _dot(direction, direction):
                line = -_dot(grad, direction) / curvature
                if line <= best:
                    alpha, take_block = line, False
        else:
            alpha = min(1.0, best)
            take_block = blocker >= 0 and best < 1.0
        if alpha * _inf(direction) <= _TIE * length:
            out.degenerate += 1
        else:
            visited.clear()
            bland = cfg.anti_cycling == "bland_always"
        x = tuple(
            math.fsum([xi, alpha * di]) for xi, di in zip(x, direction, strict=True)
        )
        if take_block:
            current = tuple(e) + tuple(g[i] for i in work)
            if not _independent_of(current, g[blocker]):
                out.x = x
                out.status, out.reason = "breakdown", "dependent_blocking_row"
                return out
            work.append(blocker)
            out.additions += 1
            out.events.append(("add", blocker))
        else:
            out.events.append(("full_step", -1))
    out.x = x
    out.working = tuple(work)
    return out


# ---------------------------------------------------------------------------
# public problem helpers and the result record
# ---------------------------------------------------------------------------


@_equation("EQ-OPT-QP-002")
@_scientific_method(
    "uncertis.box_constraint_rows", operation="numerics.optimize.bound_constraint_rows"
)
def box_constraint_rows(
    lower: Sequence[float | None] | None,
    upper: Sequence[float | None] | None,
    size: int,
) -> tuple[Matrix, Vector]:
    """Return the rows ``(A, b)`` of ``lower <= x <= upper`` as ``A x <= b``.

    A finite lower bound ``l_i`` gives the row ``-e_i`` with right-hand side
    ``-l_i``; a finite upper bound ``u_i`` gives ``e_i`` with ``u_i``. Entries
    that are ``None`` or infinite give no row. The rows are ordered lower
    bounds first (by index), then upper bounds. With no finite bound the result
    is empty (``()``, ``()``).

    Args:
        lower: Lower bounds (length ``size``) or ``None``.
        upper: Upper bounds or ``None``.
        size: Number of variables.

    Returns:
        ``(rows, rhs)``.

    Raises:
        ValueError: If a length is wrong or a bound is NaN.

    Equation:
        [EQ-OPT-QP-002].

    References:
        [EQ-OPT-QP-002].

    """
    rows: list[Vector] = []
    rhs: list[float] = []
    for bounds, sign in ((lower, -1.0), (upper, 1.0)):
        if bounds is None:
            continue
        if len(bounds) != size:
            raise ValueError("bounds must have one entry per variable")
        for i, b in enumerate(bounds):
            if b is None or (isinstance(b, float) and math.isinf(b)):
                continue
            if isinstance(b, float) and math.isnan(b):
                raise ValueError("bounds must not be NaN")
            rows.append(tuple(sign if j == i else 0.0 for j in range(size)))
            rhs.append(sign * float(b))
    return tuple(rows), tuple(rhs)


@dataclass(frozen=True, slots=True)
class ConvexQPResult:
    """Outcome of :func:`solve_convex_qp`.

    Attributes:
        x: The point (``None`` when none was computed; for an infeasible
            problem the last phase-I point is not returned).
        equality_multipliers: ``lambda`` for all given equality rows (zero on
            dropped redundant rows), sign of ``L = f + lambda'(A_eq x - b_eq)
            + nu'(A_in x - b_in)``.
        inequality_multipliers: ``nu >= 0`` for all given inequality rows (zero
            off the active set).
        objective: ``1/2 x'Hx + q'x`` (``nan`` without ``x``).
        status: ``"converged"``, ``"max_iterations"``, ``"stagnation"``
            (cycling, or an unverified unbounded ray), ``"breakdown"`` (a
            numerical failure of the subproblem; ``stop_reason`` is
            ``"solution_not_finite"`` when the data are finite but a step or
            multiplier of a subproblem is not representable in double
            precision), ``"infeasible_certified"``
            (checked Farkas certificate), ``"suspected_infeasible"``
            (infeasible by the phase I optimum but no exact certificate),
            ``"unbounded_certified"`` (checked recession direction) or
            ``"unsupported"`` (``H`` not positive semidefinite).
        converged: ``True`` only for ``"converged"``.
        stop_reason: Short reason string.
        iterations: Main-phase iterations.
        phase_one_iterations: Phase-I iterations (zero for a feasible start).
        phase_one_value: Phase-I optimum ``t`` (``nan`` when phase I did not
            run); positive means infeasible.
        active_set: The independent working set at the end.
        active_rows: All inequality rows active at ``x`` within the
            feasibility tolerance (a superset of the working set).
        multipliers_unique: ``True`` when the active rows (equality rows kept
            and ``active_rows``) are linearly independent; ``False`` at a
            degenerate vertex or with dependent equality rows.
        degenerate: ``True`` when more rows are active than there are unknowns
            or the active rows are dependent.
        solution_unique: ``True`` when ``H``, the equality rows and the active
            rows leave no direction (the solution is unique), ``False`` when
            a direction ``d != 0`` with ``H d = 0`` and zero along all active
            rows exists (then ``x + t d`` solves the QP for small ``|t|``: a
            nonunique solution), ``None`` when undecided.
        kkt: Residuals of the ORIGINAL data at ``(x, lambda, nu)``.
        scaled_kkt: Residuals of the row-scaled system actually solved.
        dual_objective: ``L(x, lambda, nu)``. It equals the value of the dual
            function ``min_y L(y, lambda, nu)`` when the stationarity residual
            vanishes.
        dual_lower_bound: A lower bound on the optimal value, or ``nan``. It
            is given only when ``nu >= 0`` and the status is ``"converged"``:
            for ``H`` positive definite with smallest eigenvalue ``mu`` it is
            ``L - ||r||^2 / (2 mu)`` (``r`` the stationarity residual; exact in
            exact arithmetic, evaluated in floating point), for a singular
            ``H`` it is ``L`` when ``||r||`` is at rounding level: an
            approximation of a bound, not a guaranteed one.
        dual_gap: ``objective - dual_lower_bound`` (``nan`` without a bound).
        infeasibility_certificate: The checked Farkas certificate.
        recession_certificate: The checked recession direction.
        unverified_direction: A computed descent ray whose exact check failed.
        dropped_equality_rows: Redundant equality rows that were dropped.
        equality_scale: Row factors ``s`` of the equality rows (the scaled row
            is ``row / s``); ``None`` without scaling.
        inequality_scale: Row factors of the inequality rows (zero rows: 1).
        events: ``("add" | "release" | "full_step", row)`` of the main phase.
        subproblem_solves: Equality subproblems solved (both phases).
        additions: Rows added to the working set.
        releases: Rows released.
        degenerate_steps: Steps of length zero.
        bland_steps: Iterations run under Bland's rule.

    References:
        [EQ-OPT-QP-002].

    """

    x: Vector | None
    equality_multipliers: Vector | None
    inequality_multipliers: Vector | None
    objective: float
    status: str
    converged: bool
    stop_reason: str
    iterations: int
    phase_one_iterations: int
    phase_one_value: float
    active_set: tuple[int, ...]
    active_rows: tuple[int, ...]
    multipliers_unique: bool
    degenerate: bool
    solution_unique: bool | None
    kkt: InequalityKKTResidual | None
    scaled_kkt: InequalityKKTResidual | None
    dual_objective: float
    dual_lower_bound: float
    dual_gap: float
    infeasibility_certificate: QPInfeasibilityCertificate | None
    recession_certificate: RecessionCertificate | None
    unverified_direction: Vector | None
    dropped_equality_rows: tuple[int, ...]
    equality_scale: Vector | None
    inequality_scale: Vector | None
    events: tuple[tuple[str, int], ...]
    subproblem_solves: int
    additions: int
    releases: int
    degenerate_steps: int
    bland_steps: int


@_source("REF-GOLUB-VANLOAN-2013", where="Sections 5.1-5.2", relation="background")
def _independent_rows(rows: Sequence[Vector]) -> bool:
    """Return whether the (unit-scaled) rows are linearly independent.

    Uses the rank decision of the thin Householder QR of ``rows'`` (a rank
    test on singular values, not on their squares); more rows than columns are
    dependent.

    References:
        [REF-GOLUB-VANLOAN-2013, Sections 5.1-5.2]. No named equation is
        evaluated.

    """
    if not rows:
        return True
    if len(rows) > len(rows[0]):
        return False
    return not householder_qr(transpose(tuple(rows))).rank_deficient


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _exact_feasible_point(
    ae: Matrix,
    be: Vector,
    ai: Matrix,
    bi: Vector,
    x: Vector,
    near: Sequence[int],
) -> tuple[Fraction, ...] | None:
    """Return a point that satisfies all constraints EXACTLY, near ``x``.

    ``x`` is converted exactly and projected (in rational arithmetic) on the
    affine set of the equality rows together with the inequality rows in
    ``near`` (those active within the tolerance), then on the equality rows
    alone; the first projection that satisfies every row of the stored data
    exactly is returned, otherwise ``None``.

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

    """
    point = [Fraction(v) for v in x]
    eq_rows = _frac_rows(ae)
    eq_rhs = [Fraction(v) for v in be]
    in_rows = _frac_rows(ai)
    in_rhs = [Fraction(v) for v in bi]

    def product(row: list[Fraction], vector: list[Fraction]) -> Fraction:
        """Return the exact inner product.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No named equation is evaluated.

        """
        return sum((u * w for u, w in zip(row, vector, strict=True)), Fraction(0))

    for chosen in (list(near), []):
        rows = eq_rows + [in_rows[i] for i in chosen]
        rhs = eq_rhs + [in_rhs[i] for i in chosen]
        keep = _frac_independent(rows) if rows else []
        candidate = point
        if keep:
            m = [rows[i] for i in keep]
            gram = [[product(a, b) for b in m] for a in m]
            residual = [product(m[k], point) - rhs[i] for k, i in enumerate(keep)]
            weights = _frac_solve(gram, residual)
            candidate = [
                point[j]
                - sum((w * m[k][j] for k, w in enumerate(weights)), Fraction(0))
                for j in range(len(point))
            ]
        if all(
            product(r, candidate) == b for r, b in zip(rows, rhs, strict=True)
        ) and all(
            product(r, candidate) <= b for r, b in zip(in_rows, in_rhs, strict=True)
        ):
            return tuple(candidate)
    return None


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def _least_norm_correction(rows: Matrix, rhs: Vector, x: Vector) -> Vector | None:
    """Return the point nearest to ``x`` with ``rows z = rhs``, or ``None``.

    Three correction passes ``z <- z - R'(R R')^-1 (R z - rhs)`` (the later ones
    refine the first); the residual is then checked against the size of the
    data, so a correct point at rounding level is accepted.

    References:
        [REF-GOLUB-VANLOAN-2013]. No named equation is evaluated.

    """
    gram = tuple(tuple(_dot(a, b) for b in rows) for a in rows)
    z = tuple(x)
    n = len(z)
    for _ in range(3):
        residual = tuple(_dot(r, z) - b for r, b in zip(rows, rhs, strict=True))
        try:
            w = solve_spd(gram, residual)
        except ValueError:
            return None
        z = tuple(
            math.fsum([z[j], *(-wi * r[j] for wi, r in zip(w, rows, strict=True))])
            for j in range(n)
        )
    final = max(abs(_dot(r, z) - b) for r, b in zip(rows, rhs, strict=True))
    scale = max(_row_norm(rows) * max(_inf(z), _inf(x)), _inf(rhs))
    return z if final <= 1e-12 * scale else None


@_equation("EQ-OPT-QP-001")
def _reduced_spectrum(
    h: Matrix, rows: Sequence[Vector], n: int
) -> tuple[tuple[Vector, ...], Vector, Matrix] | None:
    """Return a null basis of ``rows`` with the spectrum of ``Z'HZ`` (or ``None``).

    References:
        [EQ-OPT-QP-001]. No further equation is evaluated.

    """
    if len(rows) > n:
        return None
    basis = _null_basis(rows, n)
    if basis is None:
        return None
    k = len(basis)
    if k == 0:
        return basis, (), ()
    hz = [_matvec(h, z) for z in basis]
    reduced = tuple(
        tuple(0.5 * (_dot(basis[i], hz[j]) + _dot(basis[j], hz[i])) for j in range(k))
        for i in range(k)
    )
    values, vectors = symmetric_eigen(reduced)
    return basis, values, vectors


@_equation("EQ-OPT-QP-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.4", relation="background")
def _solution_unique(
    h: Matrix,
    e_rows: Matrix,
    ai_s: Matrix,
    nu: Vector,
    s_in: Vector,
    actives: tuple[int, ...],
    n: int,
    cfg: _Config,
) -> bool | None:
    """Decide whether the solution is unique from the active structure.

    Let ``Z`` span the null space of the equality rows and the STRICTLY active
    rows (``nu > 0``). If ``Z'HZ`` is positive definite (the solver's relative
    curvature test) the solution is unique. A direction ``d`` in the null space
    of ``H``, the equality rows and ALL active rows keeps every optimality
    condition, so ``x + t d`` is also a solution (nonunique); a single
    zero-curvature direction of ``Z'HZ`` that stays feasible for the weakly
    active rows (``nu = 0``) in one of its two signs also gives nonunique
    solutions; otherwise the answer is undecided (``None``).

    References:
        [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006, Section 16.4].

    """
    strict = [ai_s[i] for i in actives if nu[i] * s_in[i] > cfg.tolerance]
    weak = [ai_s[i] for i in actives if nu[i] * s_in[i] <= cfg.tolerance]
    ctol = cfg.curvature_tolerance * cfg.h_norm
    first = _reduced_spectrum(h, [*e_rows, *strict], n)
    if first is None:
        return None
    basis, values, vectors = first
    if not basis or values[0] > ctol:
        return True
    every = _reduced_spectrum(h, [*e_rows, *strict, *weak], n)
    if every is not None and every[0] and every[1][0] <= ctol:
        return False
    zero = [j for j, v in enumerate(values) if v <= ctol]
    if len(zero) == 1 and weak:
        direction = [
            math.fsum(vectors[i][zero[0]] * basis[i][t] for i in range(len(basis)))
            for t in range(n)
        ]
        signs = [_dot(w, direction) for w in weak]
        if all(v <= 1e-9 for v in signs) or all(v >= -1e-9 for v in signs):
            return False
    return None


@_equation("EQ-OPT-QP-001")
@_equation("EQ-OPT-QP-002")
@_source("REF-BLAND-1977", where=None, relation="background")
@_source(
    "REF-NOCEDAL-WRIGHT-2006",
    where="Section 16.1 and Section 16.5, Algorithm 16.3",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the convex quadratic-program formulation and an inequality "
        "active-set solution framework. The library has its own solver and "
        "feasibility handling."
    ),
)
@_scientific_method(
    "uncertis.solve_convex_qp", operation="numerics.optimize.inequality_constrained_qp"
)
def solve_convex_qp(
    hessian: Sequence[Sequence[float]],
    linear: Sequence[float],
    equality_jacobian: Sequence[Sequence[float]] | None = None,
    equality_rhs: Sequence[float] | None = None,
    inequality_jacobian: Sequence[Sequence[float]] | None = None,
    inequality_rhs: Sequence[float] | None = None,
    *,
    x0: Sequence[float] | None = None,
    max_iterations: int | None = None,
    tolerance: float = 1e-9,
    feasibility_tolerance: float = 1e-9,
    row_scaling: bool = True,
    anti_cycling: Literal["bland", "bland_always", "none"] = "bland",
    symmetry_tolerance: float = 1e-10,
    psd_tolerance: float = 1e-10,
) -> ConvexQPResult:
    """Solve ``min 1/2 x'Hx + q'x`` with ``A_eq x = b_eq`` and ``A_in x <= b_in``.

    The method, the certificates and the failure statuses are described in the
    module docstring. ``H`` must be symmetric and positive semidefinite
    (smallest eigenvalue at least ``-psd_tolerance ||H||``); otherwise
    the status is ``"unsupported"``. A given ``x0`` whose inequality rows hold
    EXACTLY (checked in rational arithmetic) and whose equality rows hold within
    ``feasibility_tolerance`` (relative) is used as the start; any
    other ``x0`` (and the default zero start) is projected on the equality
    rows and phase I looks for a feasible point.

    Args:
        hessian: Symmetric ``n x n`` matrix ``H``.
        linear: ``q`` (length ``n``).
        equality_jacobian: ``A_eq`` (``m_e x n``) or ``None``.
        equality_rhs: ``b_eq``.
        inequality_jacobian: ``A_in`` (``m_i x n``) or ``None``.
        inequality_rhs: ``b_in``.
        x0: Optional start.
        max_iterations: Positive ``int`` (not ``bool``); limit of each phase (default
            ``50 (n + m_e + m_i) + 100``).
        tolerance: Bound on the scaled KKT residuals and on the multiplier
            test ``nu >= -tolerance`` times the gradient scale.
        feasibility_tolerance: Allowed constraint violation of a start and of
            a phase-I point, relative to ``max(length, ||x||)`` where ``length``
            is the larger of ``||q|| / ||H||``, ``||b||`` and ``||x0||``.
        row_scaling: Divide each constraint row by its largest entry (the
            multipliers are mapped back).
        anti_cycling: ``"bland"`` (switch to Bland's rule on a repeated
            working set), ``"bland_always"`` (Bland's rule from the first
            iteration) or ``"none"`` (report the first repeat).
        symmetry_tolerance: Allowed asymmetry of ``H``.
        psd_tolerance: Tolerance of the semidefiniteness test.

    Returns:
        A :class:`ConvexQPResult`.

    Raises:
        TypeError: If an option has the wrong type.
        ValueError: If a shape or option is invalid or ``H`` is not symmetric.

    Equation:
        [EQ-OPT-QP-002].

    References:
        [EQ-OPT-QP-001], [EQ-OPT-QP-002], [REF-NOCEDAL-WRIGHT-2006],
        [REF-BLAND-1977].

    """
    if anti_cycling not in ("bland", "bland_always", "none"):
        raise ValueError("anti_cycling must be 'bland', 'bland_always' or 'none'")
    if not isinstance(row_scaling, bool):
        raise TypeError("row_scaling must be bool")
    for name, value in (
        ("tolerance", tolerance),
        ("feasibility_tolerance", feasibility_tolerance),
        ("symmetry_tolerance", symmetry_tolerance),
        ("psd_tolerance", psd_tolerance),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    h0 = as_matrix(hessian, name="hessian", square=True)
    check_symmetric(h0, symmetry_tolerance)
    n = len(h0)
    h: Matrix = tuple(
        tuple(0.5 * (h0[i][j] + h0[j][i]) for j in range(n)) for i in range(n)
    )
    q = as_vector(linear, name="linear")
    if len(q) != n:
        raise ValueError("linear must match the hessian")
    ae0: Matrix = ()
    be0: Vector = ()
    if equality_jacobian is not None:
        ae0 = as_matrix(equality_jacobian, name="equality_jacobian")
        if equality_rhs is None:
            raise ValueError("equality_rhs is required with equality_jacobian")
        be0 = as_vector(equality_rhs, name="equality_rhs")
        if len(ae0[0]) != n or len(be0) != len(ae0):
            raise ValueError("equality data must match the hessian")
    elif equality_rhs is not None:
        raise ValueError("equality_rhs given without equality_jacobian")
    ai0: Matrix = ()
    bi0: Vector = ()
    if inequality_jacobian is not None:
        ai0 = as_matrix(inequality_jacobian, name="inequality_jacobian")
        if inequality_rhs is None:
            raise ValueError("inequality_rhs is required with inequality_jacobian")
        bi0 = as_vector(inequality_rhs, name="inequality_rhs")
        if len(ai0[0]) != n or len(bi0) != len(ai0):
            raise ValueError("inequality data must match the hessian")
    elif inequality_rhs is not None:
        raise ValueError("inequality_rhs given without inequality_jacobian")
    start: Vector = (0.0,) * n
    if x0 is not None:
        start = as_vector(x0, name="x0")
        if len(start) != n:
            raise ValueError("x0 must match the hessian")
    m_e, m_i = len(ae0), len(ai0)
    if max_iterations is not None and (
        isinstance(max_iterations, bool) or not isinstance(max_iterations, int)
    ):
        raise TypeError("max_iterations must be an integer")
    limit = 50 * (n + m_e + m_i) + 100 if max_iterations is None else max_iterations
    if limit < 1:
        raise ValueError("max_iterations must be at least 1")
    h_norm = _row_norm(h)
    cfg = _Config(
        limit,
        float(tolerance),
        float(feasibility_tolerance),
        anti_cycling,
        h_norm=h_norm,
        q_norm=_inf(q),
    )

    def empty(
        status: str,
        reason: str,
        *,
        x: Vector | None = None,
        certificate: QPInfeasibilityCertificate | None = None,
        recession: RecessionCertificate | None = None,
        unverified: Vector | None = None,
        phase_one: int = 0,
        phase_value: float = math.nan,
        solves: int = 0,
    ) -> ConvexQPResult:
        """Return a result without a solution.

        References:
            [EQ-OPT-QP-002]. No further equation is evaluated.

        """
        return ConvexQPResult(
            x=x,
            equality_multipliers=None,
            inequality_multipliers=None,
            objective=math.nan,
            status=status,
            converged=False,
            stop_reason=reason,
            iterations=0,
            phase_one_iterations=phase_one,
            phase_one_value=phase_value,
            active_set=(),
            active_rows=(),
            multipliers_unique=False,
            degenerate=False,
            solution_unique=None,
            kkt=None,
            scaled_kkt=None,
            dual_objective=math.nan,
            dual_lower_bound=math.nan,
            dual_gap=math.nan,
            infeasibility_certificate=certificate,
            recession_certificate=recession,
            unverified_direction=unverified,
            dropped_equality_rows=(),
            equality_scale=None,
            inequality_scale=None,
            events=(),
            subproblem_solves=solves,
            additions=0,
            releases=0,
            degenerate_steps=0,
            bland_steps=0,
        )

    # semidefiniteness of H
    h_values, _ = symmetric_eigen(h)
    if h_values[0] < -psd_tolerance * h_norm:
        return empty("unsupported", "hessian_not_positive_semidefinite")
    lam_min = h_values[0]

    # row scaling; zero rows are decided immediately
    def factor(row: Sequence[float]) -> float:
        """Return the largest entry in magnitude (1 without scaling).

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return max(abs(v) for v in row) if row_scaling else 1.0

    zero_eq = [i for i, r in enumerate(ae0) if all(v == 0.0 for v in r)]
    zero_in = [i for i, r in enumerate(ai0) if all(v == 0.0 for v in r)]
    for i in zero_eq:
        if be0[i] != 0.0:
            y_e = [0.0] * m_e
            y_e[i] = -1.0 if be0[i] > 0 else 1.0
            cert = _farkas_exact(ae0, be0, ai0, bi0, y_e, [0.0] * m_i, "row")
            return empty(
                "infeasible_certified" if cert else "suspected_infeasible",
                "zero_equality_row_with_nonzero_rhs",
                certificate=cert,
            )
    for i in zero_in:
        if bi0[i] < 0.0:
            y_i = [0.0] * m_i
            y_i[i] = 1.0
            cert = _farkas_exact(ae0, be0, ai0, bi0, [0.0] * m_e, y_i, "row")
            return empty(
                "infeasible_certified" if cert else "suspected_infeasible",
                "zero_inequality_row_with_negative_rhs",
                certificate=cert,
            )
    s_eq = tuple(1.0 if i in zero_eq else factor(ae0[i]) for i in range(m_e))
    s_in = tuple(1.0 if i in zero_in else factor(ai0[i]) for i in range(m_i))
    ae_s: Matrix = tuple(
        tuple(v / s for v in row) for row, s in zip(ae0, s_eq, strict=True)
    )
    be_s: Vector = tuple(v / s for v, s in zip(be0, s_eq, strict=True))
    ai_s: Matrix = tuple(
        tuple(v / s for v in row) for row, s in zip(ai0, s_in, strict=True)
    )
    bi_s: Vector = tuple(v / s for v, s in zip(bi0, s_in, strict=True))

    # equality analysis (nonzero rows only)
    live_eq = [i for i in range(m_e) if i not in zero_eq]
    kept_eq: list[int] = list(live_eq)
    dropped_eq: list[int] = list(zero_eq)
    if live_eq:
        analysis = analyze_equality_constraints(
            tuple(ae_s[i] for i in live_eq), tuple(be_s[i] for i in live_eq)
        )
        if analysis.status in ("inconsistent", "ambiguous"):
            y_e = [0.0] * m_e
            if analysis.certificate is not None:
                for k, i in enumerate(live_eq):
                    # the analysis certificate lives in the scaled rows; map to
                    # the original rows (y_orig = y_scaled / s)
                    y_e[i] = -analysis.certificate[k] / s_eq[i]
            cert = _farkas_exact(ae0, be0, ai0, bi0, y_e, [0.0] * m_i, "equality")
            return empty(
                "infeasible_certified" if cert else "suspected_infeasible",
                "inconsistent_equality_constraints"
                if cert
                else "equality_certificate_not_verified",
                certificate=cert,
            )
        if analysis.rank < len(live_eq):
            kept_eq = [live_eq[k] for k in analysis.pivot_rows]
            dropped_eq = sorted(
                set(dropped_eq) | {i for i in live_eq if i not in kept_eq}
            )
    e_rows: Matrix = tuple(ae_s[i] for i in kept_eq)
    e_rhs: Vector = tuple(be_s[i] for i in kept_eq)
    live_in = [i for i in range(m_i) if i not in zero_in]
    g_rows: Matrix = tuple(ai_s[i] for i in live_in)
    g_rhs: Vector = tuple(bi_s[i] for i in live_in)
    # Length scale of the problem (no absolute floor): the size of the
    # unconstrained minimizer ``||q|| / ||H||``, of the right-hand sides and
    # of the start. All feasibility and step tests are relative to it.
    # ``constraint_length`` leaves out the minimizer: it decides which rows
    # contain the start, and a large linear term must not widen that band.
    constraint_length = max(_inf(g_rhs), _inf(e_rhs), _inf(start))
    cfg = replace(
        cfg,
        length=max(
            cfg.q_norm / h_norm if h_norm > 0.0 else 0.0,
            constraint_length,
        ),
    )

    def ftol(i: int, x: Vector) -> float:
        """Return the feasibility tolerance of inequality row ``i`` at ``x``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return cfg.feasibility_tolerance * max(cfg.length, _inf(x))

    # start: feasible as given, otherwise projected on the equality rows
    def equality_violation(x: Vector) -> float:
        """Return the largest equality residual of the scaled rows at ``x``.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return max(
            (abs(_dot(r, x) - b) for r, b in zip(e_rows, e_rhs, strict=True)),
            default=0.0,
        )

    def max_violation(x: Vector) -> float:
        """Return ``max_i (g_i x - bg_i - tol_i)`` (positive means infeasible).

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return max(
            (
                _dot(r, x) - b - ftol(i, x)
                for i, (r, b) in enumerate(zip(g_rows, g_rhs, strict=True))
            ),
            default=-1.0,
        )

    ai_exact = _frac_rows(ai0)
    bi_exact = [Fraction(v) for v in bi0]

    def exactly_inside(x: Vector) -> bool:
        """Return whether ``x`` satisfies every stored inequality row EXACTLY.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        point = [Fraction(v) for v in x]
        return all(
            sum((Fraction(c) * v for c, v in zip(row, point, strict=True)), Fraction(0))
            <= b
            for row, b in zip(ai_exact, bi_exact, strict=True)
        )

    x_start = start
    start_ok = (
        x0 is not None
        and equality_violation(start)
        <= cfg.feasibility_tolerance * max(cfg.length, _inf(start))
        and exactly_inside(start)
    )
    if not start_ok and e_rows:
        corrected = _least_norm_correction(e_rows, e_rhs, start)
        if corrected is None:
            return empty("breakdown", "equality_projection_failed")
        x_start = corrected
    phase_iterations = 0
    phase_value = math.nan
    solves = 0
    if not start_ok and not exactly_inside(x_start):
        outcome, certificate_data = _phase_one(
            n, e_rows, e_rhs, g_rows, g_rhs, x_start, cfg
        )
        phase_iterations = outcome.iterations
        solves = outcome.solves
        phase_value = outcome.x[-1] if outcome.x else math.nan
        if outcome.status == "early_stop":
            x_start = outcome.x[:-1]
        elif outcome.status == "optimal":
            # Farkas vector from the linear program multipliers; tried also for
            # a small positive optimum, so exactly infeasible data are reported
            # as such and not accepted by the tolerance.
            y_e = [0.0] * m_e
            y_i = [0.0] * m_i
            lam_p, nu_p = certificate_data
            for k, i in enumerate(kept_eq):
                y_e[i] = lam_p[k] / s_eq[i]
            for k, i in enumerate(live_in):
                y_i[i] = nu_p[k] / s_in[i]
            cert = _farkas_exact(ae0, be0, ai0, bi0, y_e, y_i, "phase_one")
            accepted = phase_value <= cfg.feasibility_tolerance * max(
                cfg.length, _inf(outcome.x[:-1])
            )
            if cert is not None:
                return empty(
                    "infeasible_certified",
                    "phase_one_optimum_positive",
                    certificate=cert,
                    phase_one=phase_iterations,
                    phase_value=phase_value,
                    solves=solves,
                )
            if not accepted:
                return empty(
                    "suspected_infeasible",
                    "phase_one_certificate_not_verified",
                    phase_one=phase_iterations,
                    phase_value=phase_value,
                    solves=solves,
                )
            x_start = outcome.x[:-1]
        else:
            return empty(
                outcome.status
                if outcome.status in ("max_iterations", "stagnation")
                else "breakdown",
                f"phase_one_{outcome.reason}",
                phase_one=phase_iterations,
                phase_value=phase_value,
                solves=solves,
            )

    # initial working set: active rows in index order, kept independent
    work0: list[int] = []
    current: list[Vector] = list(e_rows)
    for k in range(len(g_rows)):
        slack = g_rhs[k] - _dot(g_rows[k], x_start)
        band = cfg.feasibility_tolerance * max(
            constraint_length or cfg.length, _inf(x_start)
        )
        # A violation inside the band is the one the feasibility tolerance
        # accepted, and the row is held where it is. A positive slack is
        # different: a row that starts in the working set keeps its slack to
        # the end, so only a slack at the rounding of the row's own terms
        # counts as zero. Any other row is reached by a step, which stops on
        # it exactly.
        terms = max(
            abs(g_rhs[k]),
            sum(abs(a * b) for a, b in zip(g_rows[k], x_start, strict=True)),
        )
        active = -band <= slack <= 8.0 * _EPS * terms
        if active and _independent_of(current, g_rows[k]):
            work0.append(k)
            current.append(g_rows[k])
    outcome = _run(h, q, e_rows, g_rows, g_rhs, x_start, work0, cfg)
    solves += outcome.solves

    def original_index(k: int) -> int:
        """Map a live inequality position to the original row index.

        References:
            [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

        """
        return live_in[k]

    counters = {
        "iterations": outcome.iterations,
        "additions": outcome.additions,
        "releases": outcome.releases,
        "degenerate": outcome.degenerate,
        "bland": outcome.bland_steps,
    }
    events = tuple(
        (kind, original_index(i) if i >= 0 else -1) for kind, i in outcome.events
    )

    def finish(
        status: str,
        reason: str,
        *,
        x: Vector | None,
        lam: Vector | None,
        nu: Vector | None,
        certificate: QPInfeasibilityCertificate | None = None,
        recession: RecessionCertificate | None = None,
        unverified: Vector | None = None,
    ) -> ConvexQPResult:
        """Assemble the result and its diagnostics from scaled-system values.

        References:
            [EQ-OPT-QP-002].

        """
        lam_full = [0.0] * m_e
        nu_full = [0.0] * m_i
        if lam is not None and nu is not None and x is not None:
            for k, i in enumerate(kept_eq):
                lam_full[i] = lam[k] / s_eq[i]
            for k, i in enumerate(live_in):
                nu_full[i] = nu[k] / s_in[i]
        if x is None or lam is None or nu is None:
            return ConvexQPResult(
                x=x,
                equality_multipliers=None,
                inequality_multipliers=None,
                objective=math.nan,
                status=status,
                converged=False,
                stop_reason=reason,
                iterations=counters["iterations"],
                phase_one_iterations=phase_iterations,
                phase_one_value=phase_value,
                active_set=tuple(original_index(k) for k in outcome.working),
                active_rows=(),
                multipliers_unique=False,
                degenerate=False,
                solution_unique=None,
                kkt=None,
                scaled_kkt=None,
                dual_objective=math.nan,
                dual_lower_bound=math.nan,
                dual_gap=math.nan,
                infeasibility_certificate=certificate,
                recession_certificate=recession,
                unverified_direction=unverified,
                dropped_equality_rows=tuple(dropped_eq),
                equality_scale=s_eq if row_scaling else None,
                inequality_scale=s_in if row_scaling else None,
                events=events,
                subproblem_solves=solves,
                additions=counters["additions"],
                releases=counters["releases"],
                degenerate_steps=counters["degenerate"],
                bland_steps=counters["bland"],
            )
        lam_t = tuple(lam_full)
        nu_t = tuple(nu_full)
        original = _kkt(h, q, ae0, be0, ai0, bi0, x, lam_t, nu_t, cfg.length)
        scaled = _kkt(
            h,
            q,
            e_rows,
            e_rhs,
            g_rows,
            g_rhs,
            x,
            tuple(lam),
            tuple(nu),
            cfg.length,
        )
        actives = tuple(
            original_index(k)
            for k in range(len(g_rows))
            if abs(g_rhs[k] - _dot(g_rows[k], x)) <= ftol(k, x)
        )
        active_scaled = [ai_s[i] for i in actives]
        independent = _independent_rows(list(e_rows) + active_scaled)
        degenerate = len(e_rows) + len(active_scaled) > n or not independent
        multipliers_unique = independent and len(dropped_eq) == 0
        unique = _solution_unique(h, e_rows, ai_s, nu_t, s_in, actives, n, cfg)
        converged = status == "converged"
        dual_objective = original.lagrangian
        bound = math.nan
        if converged and all(v >= 0.0 for v in nu_t):
            r_norm = math.sqrt(
                math.fsum(
                    v * v for v in _stationarity_vector(h, q, ae0, ai0, x, lam_t, nu_t)
                )
            )
            if lam_min > 0.0:
                bound = dual_objective - r_norm**2 / (2.0 * lam_min)
            elif r_norm <= 8.0 * _EPS * original.stationarity_scale:
                bound = dual_objective
        return ConvexQPResult(
            x=x,
            equality_multipliers=lam_t,
            inequality_multipliers=nu_t,
            objective=original.objective,
            status=status,
            converged=converged,
            stop_reason=reason,
            iterations=counters["iterations"],
            phase_one_iterations=phase_iterations,
            phase_one_value=phase_value,
            active_set=tuple(sorted(original_index(k) for k in outcome.working)),
            active_rows=actives,
            multipliers_unique=multipliers_unique,
            degenerate=degenerate,
            solution_unique=unique,
            kkt=original,
            scaled_kkt=scaled,
            dual_objective=dual_objective,
            dual_lower_bound=bound,
            dual_gap=original.objective - bound if not math.isnan(bound) else math.nan,
            infeasibility_certificate=certificate,
            recession_certificate=recession,
            unverified_direction=unverified,
            dropped_equality_rows=tuple(dropped_eq),
            equality_scale=s_eq if row_scaling else None,
            inequality_scale=s_in if row_scaling else None,
            events=events,
            subproblem_solves=solves,
            additions=counters["additions"],
            releases=counters["releases"],
            degenerate_steps=counters["degenerate"],
            bland_steps=counters["bland"],
        )

    if outcome.status == "optimal":
        scaled_check = _kkt(
            h,
            q,
            e_rows,
            e_rhs,
            g_rows,
            g_rhs,
            outcome.x,
            outcome.lam,
            outcome.nu,
            cfg.length,
        )
        ok = scaled_check.max_scaled <= cfg.tolerance
        return finish(
            "converged" if ok else "stagnation",
            "kkt_residual" if ok else "residual_above_tolerance",
            x=outcome.x,
            lam=outcome.lam,
            nu=outcome.nu,
        )
    if outcome.status == "unbounded":
        certificate_r = _recession_exact(
            h, q, tuple(ae0), tuple(ai0), _unscale_direction(outcome.direction)
        )
        base: tuple[Fraction, ...] | None = None
        if certificate_r is not None:
            near = [
                live_in[k]
                for k in range(len(g_rows))
                if abs(g_rhs[k] - _dot(g_rows[k], outcome.x)) <= ftol(k, outcome.x)
            ]
            base = _exact_feasible_point(ae0, be0, ai0, bi0, outcome.x, near)
        if certificate_r is not None and base is not None:
            return finish(
                "unbounded_certified",
                "recession_direction_verified",
                x=tuple(float(v) for v in base),
                lam=None,
                nu=None,
                recession=replace(certificate_r, base_point=base),
            )
        return finish(
            "stagnation",
            "suspected_unbounded"
            if certificate_r is None
            else "feasible_point_not_verified",
            x=None,
            lam=None,
            nu=None,
            unverified=outcome.direction,
        )
    if outcome.status == "stagnation":
        return finish("stagnation", outcome.reason, x=None, lam=None, nu=None)
    if outcome.status == "max_iterations":
        return finish("max_iterations", "iteration_limit", x=None, lam=None, nu=None)
    return finish("breakdown", outcome.reason, x=None, lam=None, nu=None)


@_source("REF-NOCEDAL-WRIGHT-2006", where=None, relation="background")
def _unscale_direction(direction: Vector) -> Vector:
    """Return the ray unchanged (variables are not scaled; rows only).

    References:
        [REF-NOCEDAL-WRIGHT-2006]. No mathematical equation is evaluated.

    """
    return direction


@_equation("EQ-OPT-QP-002")
def _stationarity_vector(
    h: Matrix,
    q: Vector,
    ae: Matrix,
    ai: Matrix,
    x: Vector,
    lam: Vector,
    nu: Vector,
) -> Vector:
    """Return ``H x + q + A_eq'lambda + A_in'nu`` on the original data.

    References:
        [EQ-OPT-QP-002].

    """
    n = len(q)
    hx = _matvec(h, x)
    at_lam = _rmatvec(ae, lam, n) if ae else (0.0,) * n
    at_nu = _rmatvec(ai, nu, n) if ai else (0.0,) * n
    return tuple(
        math.fsum([a, b, c, d]) for a, b, c, d in zip(hx, q, at_lam, at_nu, strict=True)
    )


@_equation("EQ-OPT-QP-002")
@_source("REF-NOCEDAL-WRIGHT-2006", where="Section 16.5", relation="background")
def _phase_one(
    n: int,
    e_rows: Matrix,
    e_rhs: Vector,
    g_rows: Matrix,
    g_rhs: Vector,
    x_start: Vector,
    cfg: _Config,
) -> tuple[_Outcome, tuple[Vector, Vector]]:
    """Run phase I: ``min t`` with ``g x - t <= b``, ``t >= -1``, ``e x = b``.

    Stops as soon as ``t <= 0``. The returned pair holds the multipliers of the
    equality rows and of the (live) inequality rows of the linear program at an
    optimum, the Farkas vector when the optimum is positive.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Section 16.5], [EQ-OPT-QP-002].

    """
    size = n + 1
    h = tuple((0.0,) * size for _ in range(size))
    q = (0.0,) * n + (1.0,)
    e = tuple((*row, 0.0) for row in e_rows)
    g = tuple((*row, -1.0) for row in g_rows) + (((0.0,) * n + (-1.0,)),)
    bg = (*g_rhs, 1.0)
    t0 = max(_dot(r, x_start) - b for r, b in zip(g_rows, g_rhs, strict=True))
    z0 = (*x_start, t0)
    work0: list[int] = []
    current: list[Vector] = list(e)
    for k, (row, b) in enumerate(zip(g, bg, strict=True)):
        slack = b - _dot(row, z0)
        near = 1e-12 * max(abs(b), abs(t0), _inf(x_start))
        if abs(slack) <= near and _independent_of(current, row):
            work0.append(k)
            current.append(row)
    phase_cfg = replace(cfg, h_norm=0.0, q_norm=1.0, length=max(cfg.length, abs(t0)))
    outcome = _run(
        h, q, e, g, bg, z0, work0, phase_cfg, early_stop=lambda z: z[-1] <= 0.0
    )
    if outcome.status == "optimal":
        lam = outcome.lam
        nu = outcome.nu[:-1]
        return outcome, (tuple(lam), tuple(nu))
    return outcome, ((), ())
