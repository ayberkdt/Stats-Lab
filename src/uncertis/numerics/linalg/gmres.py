"""Restarted GMRES with right or flexible preconditioning.

:func:`gmres` solves a general square system ``A x = b`` (no symmetry is
assumed) by the generalized minimal residual idea: ``x_k = x_0 + V_k y`` with
``V_k`` an orthonormal basis of the Krylov space of ``A`` and the residual
``r_0 = b - A x_0``, and ``y`` the minimizer of the residual norm
[EQ-LINALG-GMRES-001]. The basis comes from the Arnoldi process with modified
Gram-Schmidt (optionally one second orthogonalization pass), and the small
least-squares problem on the Hessenberg matrix is solved by Givens rotations,
never through normal equations. After ``restart`` steps the iterate is kept and
a new cycle starts from the TRUE residual ``b - A x`` (GMRES(m)).

Contract (what the result may claim):

- Success means the TRUE residual ``||b - A x||`` was recomputed from the
  returned iterate and satisfies ``||r|| <= max(atol, tolerance ||b||)``. The
  recurrence estimate of the Givens algebra only decides when a cycle may end;
  it is never reported as success.
- A happy breakdown (the Arnoldi vector has norm zero to rounding, so the
  Krylov space is invariant) is a success only when the true residual meets
  the criterion; otherwise it ends the cycle and the next cycle restarts from
  the true residual. The stop reason is ``"breakdown"`` only when a cycle
  accepts no step at all (a genuinely singular direction).
- Restart cycles and inner (Arnoldi) steps are counted separately, and the
  operator products are counted exactly (``counts``).
- A user callback that returns ``True`` ends the run with ``converged =
  False`` and status ``"cancelled"``: the caller's rule is not a residual
  certificate, unlike the older ``"callback"`` reason of the other solvers.

Preconditioning is on the right: the preconditioner is an operator applying
``P ~ A^-1`` (a solve with ``M``, not a product with ``M``), the Krylov space
is that of ``A P`` and ``x = x_0 + P V y``, so the minimized quantity is the
unpreconditioned residual. With ``flexible=True`` the preconditioned vectors
``z_j = P_j v_j`` are stored and ``x = x_0 + Z y`` (FGMRES), which stays valid
when the preconditioner changes from one application to the next; memory grows
by ``m`` vectors.

Provenance: the recurrences and the residual identity were derived here from
the Arnoldi relation and the Givens algebra (the derivation is in ADR-0384),
not copied from a listing, and no published code is reproduced. The name
follows the property computed, the minimum-residual iterate over the Krylov
space. The published papers of the method (Saad and Schultz; the flexible
variant of Saad) were NOT read, so no equivalence of numerical behaviour with
a published implementation is claimed.

Memory is ``O(n m)`` for the basis (``O(2 n m)`` when ``flexible``) plus
``O(m^2)`` for the rotated Hessenberg columns. Each inner step costs one
product with ``A`` (and one with ``P`` when a preconditioner is given), ``j``
inner products and ``j`` vector updates.

Common pitfalls:
    - Small restart lengths can stall on non-normal operators: GMRES(1) on a
      plane rotation makes no progress at all (reason ``"stagnation"``), even
      though GMRES(2) solves it in two steps. The stagnation test compares
      the true residuals of successive cycles; it is a heuristic signal, not a
      proof that the budget was too small.
    - A small residual is not a small error: the forward error can be as
      large as the condition number times the relative residual.
    - ``preconditioner`` applies ``P ~ A^-1``. A singular or zero
      preconditioner stops the run with ``"breakdown"`` (no progress), not
      with a crash; a non-finite output is refused with ``ValueError``.
    - ``normal_residual_norm`` is ``nan`` and its history empty: GMRES does
      not use the transpose, so ``A'r`` is not available without an extra
      product.

Experimental: the module is a new one and is registered as experimental in
``uncertis.core.stability.MODULE_STABILITY``.

References:
    [EQ-LINALG-GMRES-001], [REF-GOLUB-VANLOAN-2013, Chapter 10] (Arnoldi and
    Givens rotations: classical, not read).

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core._dense import hypot_norm as _norm
from uncertis.numerics.linalg.krylov import (
    IterationCallback,
    KrylovResult,
    _axpy,
    _dot,
    _require_tolerance,
    _setup,
)
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    require_operator,
)

_BREAKDOWN = 16.0 * 2.220446049250313e-16
"""Relative size of the new Arnoldi vector that counts as a happy breakdown."""

_SINGULAR = 8.0 * 2.220446049250313e-16
"""Relative size of the rotated pivot of a Hessenberg column that counts as zero."""

_CONVERGED_REASONS = frozenset({"zero_rhs", "exact", "residual_tolerance"})

__all__ = ["GMRESResult", "gmres"]


@dataclass(frozen=True, slots=True)
class GMRESResult(KrylovResult):
    """A :class:`~uncertis.numerics.linalg.KrylovResult` of a restarted GMRES run.

    The inherited fields keep their meaning with these specializations:
    ``iterations`` is the number of inner Arnoldi steps; ``residual_norm``,
    ``augmented_residual_norm`` and ``true_residual_norm`` are all the TRUE
    residual ``||b - A x||`` of the returned iterate (recomputed, never a
    recurrence value); ``normal_residual_norm`` is ``nan`` and
    ``normal_residual_history`` empty; ``residual_history`` starts with the
    initial true residual and then holds the recurrence estimate of every
    inner step; ``converged`` is true only for ``"zero_rhs"``, ``"exact"``
    and ``"residual_tolerance"``; ``method`` is ``"gmres"`` or ``"fgmres"``.

    Attributes:
        restart_length: Length ``m`` of a restart cycle actually used.
        restart_cycles: Number of Arnoldi cycles that were started.
        inner_steps: Total inner steps (equal to ``iterations``).
        rejected_steps: Arnoldi products that were applied but whose step was
            rejected (a singular pivot or a non-finite entry); they are not
            inner steps.
        preconditioner_applications: Products with the preconditioner: one per
            applied Arnoldi product (accepted or rejected) plus, without
            ``flexible``, one per cycle that accepted at least one step, to
            map the correction back.
        flexible: Whether the flexible variant was used.
        happy_breakdown: ``True`` if a cycle ended by a happy breakdown and
            the true residual then met the criterion.
        status: One of ``"converged"``, ``"max_iterations"``,
            ``"stagnation"``, ``"breakdown"``, ``"singular"``,
            ``"nonfinite"`` or ``"cancelled"``. Only ``"converged"`` is
            success.
        restart_residuals: True residual norms at the start of every cycle
            and at termination (``restart_cycles + 1`` values); the products
            with ``A`` equal ``inner_steps + rejected_steps +
            len(restart_residuals)``.

    References:
        [EQ-LINALG-GMRES-001].

    """

    restart_length: int = 0
    restart_cycles: int = 0
    inner_steps: int = 0
    rejected_steps: int = 0
    preconditioner_applications: int = 0
    flexible: bool = False
    happy_breakdown: bool = False
    status: str = ""
    restart_residuals: tuple[float, ...] = ()


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _combine(
    basis: Sequence[Sequence[float]], y: Sequence[float], n: int
) -> list[float]:
    """Return ``sum_k y_k basis_k`` with a compensated sum per entry.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return [
        math.fsum(yk * vk[i] for yk, vk in zip(y, basis, strict=True)) for i in range(n)
    ]


@_equation("EQ-LINALG-GMRES-001")
def _true_residual(
    counted: CountingOperator, b: Sequence[float], x: Sequence[float]
) -> tuple[list[float], float]:
    """Return ``b - A x`` and its norm (one counted product).

    References:
        [EQ-LINALG-GMRES-001].

    """
    ax = counted.matvec(x)
    residual = [bi - ai for bi, ai in zip(b, ax, strict=True)]
    return residual, _norm(residual)


@dataclass(slots=True)
class _Cycle:
    """Outcome of one Arnoldi cycle (internal).

    References:
        [EQ-LINALG-GMRES-001].

    """

    update: list[float]
    steps: int
    flag: str
    estimates: list[float]
    applied: int = 0


@_equation("EQ-LINALG-GMRES-001")
def _arnoldi_cycle(
    counted: CountingOperator,
    pre: CountingOperator | None,
    *,
    flexible: bool,
    reorthogonalize: bool,
    residual: Sequence[float],
    beta: float,
    length: int,
    target: float,
) -> _Cycle:
    """Run up to ``length`` Arnoldi steps and return the correction ``x - x_0``.

    The flag is ``"estimate"`` (the recurrence estimate met ``target`` or the
    cycle is complete), ``"breakdown"`` (happy breakdown), ``"singular"`` (the
    rotated Hessenberg column has a pivot of at most ``8 eps`` times its norm, so
    the step is rejected) or
    ``"nonfinite"`` (a Hessenberg entry overflowed, so the step is rejected).
    The returned update uses only the accepted steps.

    References:
        [EQ-LINALG-GMRES-001].

    """
    n = len(residual)
    basis: list[list[float]] = [[ri / beta for ri in residual]]
    stored: list[Sequence[float]] = []
    rotations: list[tuple[float, float]] = []
    columns: list[list[float]] = []
    g = [beta]
    estimates: list[float] = []
    flag = "estimate"
    applied = 0
    for j in range(length):
        vj = basis[j]
        zj: Sequence[float] = vj if pre is None else pre.matvec(vj)
        w: Sequence[float] = counted.matvec(zj)
        applied += 1
        scale = _norm(w)
        h = [0.0] * (j + 2)
        for i in range(j + 1):
            h[i] = _dot(w, basis[i])
            w = _axpy(-h[i], basis[i], w)
        if reorthogonalize:
            for i in range(j + 1):
                correction = _dot(w, basis[i])
                h[i] += correction
                w = _axpy(-correction, basis[i], w)
        next_norm = _norm(w)
        h[j + 1] = next_norm
        if not all(math.isfinite(value) for value in h):
            flag = "nonfinite"
            break
        column_norm = math.hypot(*h)
        for i, (c, s) in enumerate(rotations):
            upper, lower = h[i], h[i + 1]
            h[i] = c * upper + s * lower
            h[i + 1] = -s * upper + c * lower
        radius = math.hypot(h[j], h[j + 1])
        if radius <= _SINGULAR * column_norm:
            flag = "singular"
            break
        c, s = h[j] / radius, h[j + 1] / radius
        rotations.append((c, s))
        columns.append(h[:j])
        columns[-1].append(radius)
        g.append(-s * g[j])
        g[j] = c * g[j]
        if pre is not None and flexible:
            stored.append(zj)
        estimates.append(abs(g[j + 1]))
        if next_norm <= _BREAKDOWN * scale:
            flag = "breakdown"
            break
        if estimates[-1] <= target:
            break
        basis.append([wi / next_norm for wi in w])
    steps = len(columns)
    y = [0.0] * steps
    for i in range(steps - 1, -1, -1):
        tail = math.fsum(columns[k][i] * y[k] for k in range(i + 1, steps))
        y[i] = (g[i] - tail) / columns[i][i]
    if not all(math.isfinite(value) for value in y):
        return _Cycle([0.0] * n, 0, "nonfinite", [], applied)
    if steps == 0:
        return _Cycle([0.0] * n, 0, flag, estimates, applied)
    if pre is not None and flexible:
        update = _combine(stored[:steps], y, n)
    else:
        update = _combine(basis[:steps], y, n)
        if pre is not None:
            update = list(pre.matvec(update))
    return _Cycle(update, steps, flag, estimates, applied)


@_equation("EQ-LINALG-GMRES-001")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 11.4.3, pp. 642-646",
    review="equation_read",
    relation="background",
    note=(
        "Gives Arnoldi residual minimization for general systems and the "
        "restarted GMRES variant."
    ),
)
@_scientific_method(
    "uncertis.gmres", operation="numerics.linalg.nonsymmetric_linear_solve"
)
def gmres(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-8,
    atol: float = 0.0,
    restart: int | None = None,
    max_iterations: int | None = None,
    preconditioner: LinearOperator | None = None,
    flexible: bool = False,
    reorthogonalize: bool = False,
    stagnation_tolerance: float = 1e-12,
    callback: IterationCallback | None = None,
) -> GMRESResult:
    """Solve a general square system ``A x = b`` by restarted GMRES.

    Each cycle runs Arnoldi steps with modified Gram-Schmidt from the true
    residual ``r = b - A x``: ``A P V_j = V_(j+1) H_j``, then
    ``x <- x + P V_j y`` with ``y = argmin ||beta e_1 - H_j y||`` by Givens
    rotations [EQ-LINALG-GMRES-001] (``P`` is the identity without a
    preconditioner). A cycle ends when the recurrence estimate
    ``|g_(j+1)|`` meets the target, when a happy breakdown occurs, or after
    ``restart`` steps; the true residual of the new iterate is then
    recomputed (one counted product). The run succeeds only when that true
    residual satisfies ``||r|| <= max(atol, tolerance ||b||)``.

    Stop reasons (``stop_reason``; ``status`` in parentheses): ``"zero_rhs"``
    (``b = 0`` and ``x_0`` solves it) and ``"exact"`` (``b = A x_0``) and
    ``"residual_tolerance"`` (``"converged"``); ``"max_iterations"``
    (``"max_iterations"``: the inner-step budget is spent); ``"stagnation"``
    (the true residual of a cycle did not drop below ``(1 -
    stagnation_tolerance)`` times the previous one; the best iterate is
    returned); ``"breakdown"`` (a cycle that accepted no step because the
    Arnoldi vector vanished; status ``"breakdown"``, or ``"singular"`` when the
    rotated Hessenberg column has a pivot at most ``8 eps`` times its norm, as
    for ``A v = 0``); ``"nonfinite"`` (a Hessenberg entry overflowed);
    ``"callback"`` (``"cancelled"``).

    A happy breakdown or a rejected singular pivot ends only the CYCLE: the
    iterate of the accepted steps is kept and the next cycle restarts from the
    true residual (an iterative refinement). The run stops with
    ``"breakdown"``/``"singular"`` only when a cycle accepts no step, and with
    ``"stagnation"`` when cycles accept steps but the true residual stops
    falling. A target of zero (``tolerance = 0`` and ``atol = 0``, or ``b = 0``
    with a nonzero start and ``atol = 0``) is met only by an exactly zero
    residual; a solve that reaches rounding level is then reported as
    ``"stagnation"`` or ``"max_iterations"``, never as success or
    breakdown. Give ``atol > 0`` in these cases.

    Args:
        operator: Square operator ``A`` (only ``matvec`` is used).
        data: ``b``.
        initial: Start ``x_0`` (default zeros).
        tolerance: Relative tolerance on the true residual, ``>= 0``.
        atol: Absolute tolerance on the true residual, ``>= 0``.
        restart: Cycle length ``m`` (default ``min(n, 30)``; values above
            ``n`` are reduced to ``n``).
        max_iterations: Budget of inner steps over all cycles (default
            ``10 n``). A cycle is shortened to the remaining budget.
        preconditioner: ``None`` or a square operator of the same size
            applying ``P ~ A^-1`` to a vector (right preconditioning).
        flexible: Store the preconditioned vectors (FGMRES) so that a
            preconditioner that changes between calls is valid. Without a
            preconditioner it has no effect except for the method label.
        reorthogonalize: Do a second modified Gram-Schmidt pass in every
            step (twice the inner products) to keep the basis orthonormal on
            ill-conditioned problems.
        stagnation_tolerance: Required relative drop of the true residual per
            cycle, in ``[0, 1)``; ``0`` stops only when a cycle brings no
            decrease at all.
        callback: Optional ``callback(k, x, residual_norm)`` called after every
            cycle with the total inner steps, the iterate and its true
            residual; returning ``True`` ends the run as cancelled (unless
            the criterion is already met).

    Returns:
        :class:`GMRESResult`.

    Raises:
        TypeError: If a flag is not a bool or a count is not an integer.
        ValueError: If the operator is not square or empty, the
            preconditioner has another shape, an argument is invalid, an
            input or an operator output is not finite.

    References:
        [EQ-LINALG-GMRES-001], [REF-GOLUB-VANLOAN-2013, Section 11.4.3, pp. 642-646].

    """
    if not isinstance(flexible, bool) or not isinstance(reorthogonalize, bool):
        raise TypeError("flexible and reorthogonalize must be bool")
    counted, b, x = _setup(operator, data, initial)
    n = counted.shape[1]
    if counted.shape[0] != n:
        raise ValueError("gmres needs a square operator")
    tol = _require_tolerance(tolerance, "tolerance")
    absolute = _require_tolerance(atol, "atol")
    stag = _require_tolerance(stagnation_tolerance, "stagnation_tolerance")
    if stag >= 1.0:
        raise ValueError("stagnation_tolerance must be below 1")
    length = (
        min(n, 30)
        if restart is None
        else min(n, _require_positive_int(restart, "restart"))
    )
    budget = (
        10 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    pre: CountingOperator | None = None
    if preconditioner is not None:
        pre = CountingOperator(require_operator(preconditioner, name="preconditioner"))
        if pre.shape != (n, n):
            raise ValueError("preconditioner must be square of the operator's size")
    bnorm = _norm(b)
    target = max(absolute, tol * bnorm)
    residual, rnorm = _true_residual(counted, b, x)
    history = [rnorm]
    checks = [rnorm]
    best_x, best_norm = list(x), rnorm
    steps_total = 0
    rejected = 0
    last_steps = 1
    cycles = 0
    previous = math.inf
    happy = False
    flag = "estimate"
    reason = "max_iterations"
    status = "max_iterations"
    while True:
        if rnorm <= target:
            if cycles == 0 and rnorm == 0.0:
                reason = "zero_rhs" if bnorm == 0.0 else "exact"
            else:
                reason = "residual_tolerance"
            status = "converged"
            happy = flag == "breakdown"
            break
        if flag == "nonfinite" or (
            flag in ("breakdown", "singular") and not last_steps
        ):
            reason, status = (
                ("nonfinite", "nonfinite")
                if flag == "nonfinite"
                else ("breakdown", "singular" if flag == "singular" else "breakdown")
            )
            break
        if cycles > 0 and rnorm >= (1.0 - stag) * previous:
            reason = status = "stagnation"
            x, rnorm = list(best_x), best_norm
            break
        if steps_total >= budget:
            reason = status = "max_iterations"
            break
        previous = rnorm
        cycle = _arnoldi_cycle(
            counted,
            pre,
            flexible=flexible,
            reorthogonalize=reorthogonalize,
            residual=residual,
            beta=rnorm,
            length=min(length, budget - steps_total),
            target=target,
        )
        cycles += 1
        steps_total += cycle.steps
        rejected += cycle.applied - cycle.steps
        last_steps = cycle.steps
        history.extend(cycle.estimates)
        flag = cycle.flag
        x = _axpy(1.0, cycle.update, x)
        residual, rnorm = _true_residual(counted, b, x)
        checks.append(rnorm)
        if rnorm < best_norm:
            best_x, best_norm = list(x), rnorm
        if (
            callback is not None
            and rnorm > target
            and callback(steps_total, tuple(x), rnorm)
        ):
            reason, status = "callback", "cancelled"
            break
    return GMRESResult(
        solution=tuple(x),
        iterations=steps_total,
        stop_reason=reason,
        converged=reason in _CONVERGED_REASONS,
        residual_norm=rnorm,
        augmented_residual_norm=rnorm,
        normal_residual_norm=math.nan,
        solution_norm=_norm(x),
        true_residual_norm=rnorm,
        operator_norm_estimate=math.nan,
        condition_estimate=math.nan,
        residual_history=tuple(history),
        normal_residual_history=(),
        counts=counted.counts,
        damping=0.0,
        method="fgmres" if flexible else "gmres",
        restart_length=length,
        restart_cycles=cycles,
        inner_steps=steps_total,
        rejected_steps=rejected,
        preconditioner_applications=0 if pre is None else pre.counts.forward,
        flexible=flexible,
        happy_breakdown=happy,
        status=status,
        restart_residuals=tuple(checks),
    )
