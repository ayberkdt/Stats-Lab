"""Matrix-free Krylov solvers and randomized spectral estimators.

Least squares ``min ||b - A x||^2 + damp^2 ||x||^2`` is solved by three
methods that only apply ``A`` and ``A'``:

- :func:`cgls`: conjugate gradients on the normal equations without forming
  ``A'A`` [EQ-LINALG-KRY-005];
- :func:`lsqr`: Golub-Kahan bidiagonalization with plane rotations
  [EQ-LINALG-KRY-006], [EQ-LINALG-KRY-007];
- :func:`lsmr`: MINRES on the normal equations from the same
  bidiagonalization, whose ``||A'r||`` decreases monotonically
  [EQ-LINALG-KRY-008].

:func:`conjugate_gradient` solves an SPD system, optionally with a
preconditioner (see :mod:`uncertis.numerics.linalg.preconditioners`); the symmetric
indefinite case is :func:`uncertis.numerics.linalg.minres`. The spectral helpers are
:func:`power_iteration` (a LOWER estimate of ``||A||_2``, not a certified
bound), :func:`lanczos_eigenpairs` (Ritz pairs of a symmetric operator with
residual norms), :func:`hutchinson_trace` (Rademacher trace estimate with a
standard error) and :func:`randomized_svd` (randomized range finder with
oversampling and power passes, reporting singular-triplet residuals). The
log-determinant by stochastic Lanczos quadrature is in
:mod:`uncertis.numerics.linalg.stochastic_quadrature`.

Every solver wraps its operator in a :class:`CountingOperator` and reports
the exact numbers of forward and transpose applications. Stopping reasons
are explicit strings; a breakdown or an exhausted budget is never reported as
convergence. Random probes come from :class:`~uncertis.core.RandomStream`
children, so results are reproducible for an integer seed.

Numeric scope (the dtype rule): every routine works in IEEE binary64 (Python
``float``). Vectors and matrices given as sequences of any real type that
``float()`` converts exactly or by rounding to nearest (``int``, ``bool``,
``Fraction``, NumPy integer and floating scalars and arrays, including
``float32`` and ``float16``, which widen exactly) are converted entry by entry
to ``float``. Text entries and complex numbers raise ``TypeError``; a length
mismatch or a non-finite entry (also in an operator output) raises
``ValueError``; a value outside the binary64 range raises ``OverflowError`` or
becomes infinite and is then refused as non-finite. Nothing is computed in
``float32`` or any wider type, results are Python floats, and a lower-precision
operator is the caller's choice that the true-residual checks below expose.

Success is a recomputed fact. A run reports ``converged=True`` for a residual
criterion only when the residual recomputed from the returned iterate
satisfies it (within the slack ``_TRUE_SLACK = 10``, the rule of
:func:`uncertis.numerics.linalg.minres`, and a rounding floor so that a zero threshold
does not demote rounding noise); otherwise the stop reason is
``"true_residual_check"``. The default ``"normal_tolerance"`` stops of
:func:`cgls`, :func:`lsqr` and :func:`lsmr` stay recursive (a recomputation
adds two products to every such run and the reference counts are frozen);
``verify_normal_residual=True`` recomputes them. The recursive stop is not a
true stop for an operator that is not linear in floating point (a
single-precision operator) and, in :func:`lsqr` and :func:`lsmr`, for a nonzero
start with damping, where the recursion damps ``x - x_0`` and the recomputed
normal residual is ``-damp^2 x_0``. ``converged`` stays ``True`` for
``"condition_limit"`` (status ``"singular"``); ``KrylovResult.succeeded`` is
the flag that is ``False`` there. A ``ZeroDivisionError`` or ``OverflowError`` of the
recurrence's own scalar arithmetic ends a run of the four solvers with
``"breakdown"`` (``conjugate_gradient`` raises ``ValueError`` instead when
``raise_on_breakdown`` is set); the same errors raised by a callback, an
operator or a preconditioner propagate. Supported range: ``b`` scaled alone
between about ``1e-150`` and ``1e150`` for an operator of moderate scale, and
``lanczos_eigenpairs`` and ``randomized_svd`` for operator entries across the
normal range (``hutchinson_trace`` overflows at operator scale of about 1e155,
as before). Beyond it
a non-finite value met inside a dot product or an operator input can still
raise ``ValueError`` (the finiteness checks of the dtype rule) and entries in
the subnormal range lose digits silently. An operator scaled far from one is
not guaranteed: ``cgls`` squares ``||A p||`` and ends with ``"breakdown"``
beyond roughly ``1e+-30``, and the condition estimate of ``lsmr`` is not
scale-free (a tiny operator can stop on ``"condition_limit"``, status
``"singular"``; known and open).

Stable (added in 0.28): the module carries the label of the ``linalg``
package in :data:`uncertis.core.stability.PACKAGE_STABILITY`.

References:
    [REF-HESTENES-STIEFEL-1952], [REF-PAIGE-SAUNDERS-1982],
    [REF-FONG-SAUNDERS-2011], [REF-GOLUB-KAHAN-1965], [REF-LANCZOS-1950],
    [REF-HUTCHINSON-1989], [REF-HALKO-MARTINSSON-TROPP-2011],
    [REF-GOLUB-VANLOAN-2013, Chapters 10-11].

"""

from __future__ import annotations

import dataclasses
import math
import numbers
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import mul

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, known_number
from uncertis.core._checks import positive_int as _require_positive_int
from uncertis.core._dense import hypot_norm as _norm
from uncertis.core.random_streams import RandomStream, check_seed, resolve_stream
from uncertis.numerics.linalg.dense import Matrix, Vector, symmetric_eigen
from uncertis.numerics.linalg.operators import (
    CountingOperator,
    LinearOperator,
    OperatorCounts,
    _vector,
    require_operator,
)
from uncertis.numerics.linalg.qr import householder_qr
from uncertis.numerics.linalg.svd import singular_value_decomposition

IterationCallback = Callable[[int, Vector, float], bool]
"""Called as ``callback(k, x_k, residual_norm_k)``; return ``True`` to stop."""

_TRUE_SLACK = 10.0
"""Allowed ratio of the recomputed residual to the stopping threshold."""

_EPS = sys.float_info.epsilon
"""Unit roundoff scale of the rounding floor of the true-residual gate."""


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    """Return the compensated inner product.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(left) != len(right):
        # Raise the exact error of the strict zip this check replaces.
        list(zip(left, right, strict=True))
    return math.fsum(map(mul, left, right))


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _axpy(alpha: float, x: Sequence[float], y: Sequence[float]) -> list[float]:
    """Return ``alpha x + y``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    if len(x) != len(y):
        # Raise the exact error of the strict zip this check replaces.
        list(zip(x, y, strict=True))
    return [alpha * a + b for a, b in zip(x, y, strict=False)]


@_source("REF-GOLUB-VANLOAN-2013", where="Section 1.1", relation="background")
def _scale(alpha: float, x: Sequence[float]) -> list[float]:
    """Return ``alpha x``.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 1.1]. No named equation is needed.

    """
    return [alpha * a for a in x]


@_equation("EQ-LINALG-KRY-007")
@_source("REF-PAIGE-SAUNDERS-1982", where="Section 4", relation="background")
def _sym_ortho(a: float, b: float) -> tuple[float, float, float]:
    """Return a stable plane rotation ``(c, s, r)`` with ``[c s; -s c][a; b] = [r; 0]``.

    References:
        [REF-PAIGE-SAUNDERS-1982, Section 4], [EQ-LINALG-KRY-007].

    """
    if b == 0.0:
        return (1.0 if a >= 0.0 else -1.0), 0.0, abs(a)
    if a == 0.0:
        return 0.0, (1.0 if b >= 0.0 else -1.0), abs(b)
    r = math.hypot(a, b)
    return a / r, b / r, r


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_own_arithmetic(error: BaseException) -> None:
    """Re-raise ``error`` unless it came from this module's own arithmetic.

    The recurrences are guarded against ``ZeroDivisionError`` and
    ``OverflowError`` of their scalar arithmetic. The same exceptions raised by
    a callback, an operator or a preconditioner are not a breakdown of the
    method and must reach the caller: every frame of the traceback below the
    handler must belong to this module (a C routine such as ``math.fsum`` has
    no frame of its own, so the calling frame of this module is the innermost
    one). A frame of any other module, for instance a user operator that in
    turn runs code of this module, makes the error foreign. A C callback
    without a Python frame cannot be told from own arithmetic.

    Raises:
        BaseException: ``error`` itself, when any traceback frame is outside
            this module.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    tb = error.__traceback__
    if tb is None:
        raise error
    while tb is not None:
        if tb.tb_frame.f_globals.get("__name__") != __name__:
            raise error
        tb = tb.tb_next


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _require_tolerance(value: object, name: str, *, allow_zero: bool = True) -> float:
    """Validate a finite non-negative tolerance.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION].

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result < 0.0 or (result == 0.0 and not allow_zero):
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


@dataclass(frozen=True, slots=True)
class KrylovResult:
    """Result of a matrix-free least-squares or SPD solve.

    Attributes:
        solution: Final iterate ``x_k``.
        iterations: Number of completed iterations ``k``.
        stop_reason: ``"zero_rhs"``, ``"exact"`` (``b = A x_0`` or ``A'r_0 = 0``
            at the start), ``"residual_tolerance"``, ``"normal_tolerance"``,
            ``"condition_limit"``, ``"callback"``, ``"breakdown"``,
            ``"preconditioner_breakdown"`` (conjugate gradients and MINRES
            with a preconditioner only), ``"true_residual_check"`` (the recursive
            residual met the tolerance but the residual recomputed from the
            returned iterate exceeds ``10`` times the threshold; with
            ``verify_normal_residual`` the same for the normal residual),
            ``"stagnation"`` (conjugate gradients with ``verify_residual``
            only) or ``"max_iterations"``.
        converged: ``True`` for the reasons ``"zero_rhs"``, ``"exact"``,
            ``"residual_tolerance"``, ``"normal_tolerance"`` and
            ``"condition_limit"``; ``False`` for ``"breakdown"``,
            ``"preconditioner_breakdown"``, ``"true_residual_check"``,
            ``"stagnation"``, ``"max_iterations"`` and ``"callback"`` (the
            caller's rule is not a residual certificate; ``status`` is then
            ``"cancelled"``).
        residual_norm: Data residual ``||b - A x_k||`` (recursive estimate,
            except where ``true_residual_norm`` is reported).
        augmented_residual_norm: ``sqrt(||b - A x||^2 + damp^2 ||x||^2)``.
        normal_residual_norm: ``||A'(b - A x) - damp^2 x||`` (recursive
            estimate for LSQR/LSMR).
        solution_norm: ``||x_k||``.
        true_residual_norm: ``||b - A x_k||`` recomputed once at the end
            (one extra forward application, counted).
        operator_norm_estimate: Frobenius-type estimate of ``||[A; damp I]||``
            from the bidiagonalization (``nan`` for CG/CGLS).
        condition_estimate: Estimate of the condition number (``nan`` when
            not available); a lower bound, not a certificate.
        residual_history: Recursive data residual norms, starting at
            ``k = 0``.
        normal_residual_history: Recursive normal residual norms, starting at
            ``k = 0``.
        counts: Forward and transpose applications, including the final
            residual check.
        damping: The damping ``damp`` (``0`` for CG/CGLS without damping).
        method: ``"cg"``, ``"cgls"``, ``"lsqr"``, ``"lsmr"`` or ``"minres"``.

    References:
        [REF-PAIGE-SAUNDERS-1982], [REF-FONG-SAUNDERS-2011],
        [REF-HESTENES-STIEFEL-1952].

    """

    solution: Vector
    iterations: int
    stop_reason: str
    converged: bool
    residual_norm: float
    augmented_residual_norm: float
    normal_residual_norm: float
    solution_norm: float
    true_residual_norm: float
    operator_norm_estimate: float
    condition_estimate: float
    residual_history: Vector
    normal_residual_history: Vector
    counts: OperatorCounts
    damping: float
    method: str

    @property
    @_equation("EQ-LINALG-PMR-002")
    def stopped_by_callback(self) -> bool:
        """Whether the caller's callback ended the run.

        ``converged`` is ``False`` for ``"callback"``; this flag tells that
        the caller's rule, not a residual criterion of the solver, ended the
        run.

        References:
            [EQ-LINALG-PMR-002]. No mathematical equation is evaluated.

        """
        return self.stop_reason == "callback"

    @property
    @_source("REF-PAIGE-SAUNDERS-1982", where="Section 6", relation="background")
    def relative_residual_norm(self) -> float:
        """Return the recomputed residual scaled by the initial residual.

        ``true_residual_norm / residual_history[0]``: the factor by which the
        residual ``||b - A x||`` recomputed from the returned iterate fell
        below the residual of the start ``x_0``. For the default start
        ``x_0 = 0`` the initial residual is ``||b||`` and this is the
        relative residual ``||b - A x|| / ||b||`` that ``residual_tolerance``
        refers to; for another start it is a different scale. ``nan`` when
        the initial residual is zero (nothing to scale by) or when the result
        carries no residual history. A derived value: it is not a field, so
        the stored result and the frozen reference digests do not change.

        References:
            [REF-PAIGE-SAUNDERS-1982, Section 6] (scaled stopping quantities). The
            quotient is the definition above; nothing else is evaluated.

        """
        if not self.residual_history:
            return math.nan
        initial = self.residual_history[0]
        if not initial > 0.0:
            return math.nan
        return self.true_residual_norm / initial

    @property
    @_source("REF-PAIGE-SAUNDERS-1982", where="Section 6", relation="background")
    def relative_normal_residual_norm(self) -> float:
        """Return the final normal residual scaled by the initial one.

        ``normal_residual_norm / normal_residual_history[0]``, the quantity
        that ``normal_tolerance`` of :func:`cgls` is compared with. The final
        value is the recursive estimate unless ``verify_normal_residual``
        replaced it by the recomputed one. ``nan`` when the initial normal
        residual is zero or when the result records no normal residual history
        (``GMRESResult`` inherits this property with an empty history).

        References:
            [REF-PAIGE-SAUNDERS-1982, Section 6]. The quotient is the
            definition above; no other equation is evaluated.

        """
        if not self.normal_residual_history:
            return math.nan
        initial = self.normal_residual_history[0]
        if not initial > 0.0:
            return math.nan
        return self.normal_residual_norm / initial

    @property
    @_source(
        "REF-UNCERTIS-API",
        where="docs/references.md#ref-uncertis-api",
        relation="background",
    )
    def operator_products(self) -> int:
        """Return the total number of operator applications of the run.

        ``counts.forward + counts.transpose``, the final residual check and
        any ``verify_normal_residual`` recomputation included. The
        applications of a preconditioner are counted separately in
        :attr:`PreconditionedKrylovResult.preconditioner_applications`.

        References:
            Project work-accounting policy [REF-UNCERTIS-API]. No
            mathematical equation is evaluated.

        """
        return self.counts.forward + self.counts.transpose

    @property
    @_equation("EQ-LINALG-PMR-002")
    def succeeded(self) -> bool:
        """Return whether the run is a success: ``status == "converged"``.

        ``converged`` also stays ``True`` for ``"condition_limit"`` (status
        ``"singular"``), because that value is pinned by the frozen reference
        results; ``succeeded`` is ``False`` there, and ``False`` for every
        failed or unknown state. Use it where a failed state must never read
        as success.

        References:
            [EQ-LINALG-PMR-002]. No mathematical equation is evaluated.

        """
        return self.status == "converged"

    @property
    @_equation("EQ-LINALG-PMR-002")
    def status(self) -> str:
        """Return the specification status of the run.

        ``"converged"`` for the criterion-based reasons (``"zero_rhs"``,
        ``"exact"``, ``"residual_tolerance"``, ``"normal_tolerance"``);
        ``"singular"`` for ``"condition_limit"`` (the estimated condition
        number exceeded the limit; ``converged`` stays ``True`` for it as
        before, but no residual criterion was met); ``"cancelled"`` for
        ``"callback"``; ``"max_iterations"``; ``"stagnation"`` for
        ``"stagnation"``; ``"breakdown"`` for ``"breakdown"``,
        ``"preconditioner_breakdown"`` and ``"true_residual_check"`` (the
        recurrence broke down as a source of the solution: the recursive
        residual met the tolerance but the true one did not). Any other reason
        maps to
        ``"unsupported"``, never to success.

        References:
            [EQ-LINALG-PMR-002]. No mathematical equation is evaluated.

        """
        reason = self.stop_reason
        if reason in _CONVERGED_REASONS and reason != "condition_limit":
            return "converged"
        return _STATUS_OF_REASON.get(reason, "unsupported")


@dataclass(frozen=True, slots=True)
class PreconditionedKrylovResult(KrylovResult):
    """A :class:`KrylovResult` of a preconditioned conjugate-gradient or MINRES run.

    :func:`conjugate_gradient` and :func:`uncertis.numerics.linalg.minres` return this
    subclass only when a ``preconditioner`` is given; the default call still
    returns the plain :class:`KrylovResult`, so no existing result changes.

    Attributes:
        preconditioner_applications: Number of applications of the
            preconditioner ``P``: one before the loop, then one at the end of
            every iteration that is not stopped by the tolerance, the callback
            or a non-positive curvature. The application whose product
            ``r'P r`` is not positive counts (a run that ends with
            ``"preconditioner_breakdown"`` in iteration ``k`` has applied
            ``P`` ``k + 1`` times).

    References:
        [EQ-LINALG-KRY-011], [REF-HESTENES-STIEFEL-1952].

    """

    preconditioner_applications: int = 0


_CONVERGED_REASONS = frozenset(
    {
        "zero_rhs",
        "exact",
        "residual_tolerance",
        "normal_tolerance",
        "condition_limit",
    }
)

_STATUS_OF_REASON = {
    "callback": "cancelled",
    "max_iterations": "max_iterations",
    "stagnation": "stagnation",
    "true_residual_check": "breakdown",
    "condition_limit": "singular",
    "breakdown": "breakdown",
    "preconditioner_breakdown": "breakdown",
}
"""Specification status of the non-converged stop reasons."""


@_equation("EQ-LINALG-OP-001")
def _setup(
    operator: LinearOperator,
    data: Sequence[float],
    initial: Sequence[float] | None,
) -> tuple[CountingOperator, Vector, list[float]]:
    """Wrap the operator, validate ``b`` and the start ``x_0``.

    References:
        [EQ-LINALG-OP-001].

    """
    counted = CountingOperator(require_operator(operator))
    rows, columns = counted.shape
    if rows == 0 or columns == 0:
        raise ValueError("operator must have non-empty dimensions")
    _reject_text(data, "data")
    b = _vector(data, rows, "data")
    if initial is not None:
        _reject_text(initial, "initial")
    x0 = (
        [0.0] * columns
        if initial is None
        else list(_vector(initial, columns, "initial"))
    )
    return counted, b, x0


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _reject_text(values: object, name: str) -> None:
    """Refuse text and complex numbers where a real vector is required.

    ``float("1.5")`` succeeds and ``float`` of a NumPy complex scalar drops the
    imaginary part with a warning, so a vector of strings, a bare string or a
    complex array would otherwise be read as real numbers (the dtype rule).
    Only sized containers are scanned, so a one-shot iterable is not consumed.

    Raises:
        TypeError: If ``values`` is text, complex or holds such an entry.

    References:
        Project validation policy [REF-UNCERTIS-VALIDATION]. No equation is
        evaluated.

    """
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of real numbers")
    if not (hasattr(values, "__len__") and hasattr(values, "__iter__")):
        return
    for entry in values:
        if isinstance(entry, (str, bytes)) or (
            isinstance(entry, numbers.Complex) and not isinstance(entry, numbers.Real)
        ):
            raise TypeError(f"{name} must be a sequence of real numbers")


@_equation("EQ-LINALG-KRY-005")
@_source("REF-PAIGE-SAUNDERS-1982", where="Section 6", relation="background")
def _recomputed_normal(
    counted: CountingOperator,
    b: Vector,
    x: Sequence[float],
    damp2: float,
) -> tuple[float, float]:
    """Return ``(||b - A x||, ||A'(b - A x) - damp^2 x||)`` recomputed from ``x``.

    Two counted applications (one forward, one transpose).

    References:
        [EQ-LINALG-KRY-005], [REF-PAIGE-SAUNDERS-1982, Section 6].

    """
    ax = counted.matvec(tuple(x))
    r = [bi - ai for bi, ai in zip(b, ax, strict=True)]
    s = _axpy(-damp2, x, counted.rmatvec(r))
    return _norm(r), _norm(s)


@_source("REF-PAIGE-SAUNDERS-1982", where="Section 6", relation="background")
def _normal_stop_kept(
    normal: float,
    threshold: float,
    operator_norm: float,
    data_norm: float,
    x_norm: float,
) -> bool:
    """Return whether a recomputed normal residual confirms a normal stop.

    The recomputed ``||s||`` is kept when it is at most ``_TRUE_SLACK *
    max(threshold, 4 eps ||A|| (||b|| + ||A|| ||x||))``. The second term is a
    rounding floor, the counterpart of the one of the residual gate in
    :func:`_finish`: with a zero or rounding-level threshold a recursive
    normal residual of exactly zero would otherwise be refused because the
    recomputed one is rounding noise. ``operator_norm`` is an estimate (a
    lower bound for :func:`cgls`), so the floor is a heuristic, not a bound.

    References:
        [REF-PAIGE-SAUNDERS-1982, Section 6].

    """
    floor = 4.0 * _EPS * operator_norm * (data_norm + operator_norm * x_norm)
    return normal <= _TRUE_SLACK * max(threshold, floor)


@_source("REF-PAIGE-SAUNDERS-1982", where="Section 6", relation="background")
def _finish(
    counted: CountingOperator,
    b: Vector,
    x: Sequence[float],
    *,
    iterations: int,
    reason: str,
    residual: float,
    normal: float,
    damping: float,
    norm_estimate: float,
    condition: float,
    residuals: list[float],
    normals: list[float],
    method: str,
    preconditioner_applications: int | None = None,
    true_limit: float | None = None,
) -> KrylovResult:
    """Assemble a :class:`KrylovResult` with one counted true-residual check.

    With ``true_limit`` a ``"residual_tolerance"`` stop is kept only when the
    recomputed ``||b - A x||`` is at most ``_TRUE_SLACK * max(true_limit,
    4 eps (||b|| + ||A x||))``: the second term is a rounding floor, so a zero
    or rounding-level threshold does not demote a residual that is only
    rounding noise. Otherwise the reason becomes ``"true_residual_check"``.

    References:
        [REF-PAIGE-SAUNDERS-1982, Section 6].

    """
    solution = tuple(x)
    ax = counted.matvec(solution)
    true_residual = _norm([bi - ai for bi, ai in zip(b, ax, strict=True)])
    xnorm = _norm(solution)
    if (
        true_limit is not None
        and reason == "residual_tolerance"
        and not true_residual
        <= _TRUE_SLACK * max(true_limit, 4.0 * _EPS * (_norm(b) + _norm(ax)))
    ):
        # The recursion met the tolerance, the returned iterate does not.
        reason = "true_residual_check"
    result = KrylovResult(
        solution=solution,
        iterations=iterations,
        stop_reason=reason,
        converged=reason in _CONVERGED_REASONS,
        residual_norm=residual,
        augmented_residual_norm=math.hypot(residual, damping * xnorm),
        normal_residual_norm=normal,
        solution_norm=xnorm,
        true_residual_norm=true_residual,
        operator_norm_estimate=norm_estimate,
        condition_estimate=condition,
        residual_history=tuple(residuals),
        normal_residual_history=tuple(normals),
        counts=counted.counts,
        damping=damping,
        method=method,
    )
    if preconditioner_applications is None:
        return result
    return PreconditionedKrylovResult(
        **{f.name: getattr(result, f.name) for f in dataclasses.fields(KrylovResult)},
        preconditioner_applications=preconditioner_applications,
    )


@_equation("EQ-LINALG-KRY-005")
@_source(
    "REF-HANSEN-2008",
    where="Section 2.8.1, Eqs. (2.54)-(2.57)",
    review="equation_read",
    relation="background",
    note=(
        "Gives conjugate-gradient iteration for linear least squares. Damping "
        "in the library uses the standard augmented least-squares "
        "representation."
    ),
)
@_source("REF-HESTENES-STIEFEL-1952", where=None, relation="background")
@_scientific_method("uncertis.cgls", operation="numerics.linalg.least_squares_solve")
def cgls(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    damping: float = 0.0,
    initial: Sequence[float] | None = None,
    residual_tolerance: float = 1e-10,
    normal_tolerance: float = 1e-10,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    verify_normal_residual: bool = False,
) -> KrylovResult:
    """Solve ``min ||b - A x||^2 + damp^2 ||x||^2`` by CGLS.

    With ``r = b - A x``, ``s = A'r - damp^2 x`` and ``p = s`` initially, each
    step sets ``q = A p``, ``alpha = ||s||^2 / (||q||^2 + damp^2 ||p||^2)``,
    ``x += alpha p``, ``r -= alpha q``, ``s' = A'r - damp^2 x``,
    ``beta = ||s'||^2 / ||s||^2`` and ``p = s' + beta p`` [EQ-LINALG-KRY-005].
    Stops when ``||r|| <= residual_tolerance ||b||`` or
    ``||s|| <= normal_tolerance ||s_0||``. From ``x_0 = 0`` the iterates stay
    in ``range(A')`` and converge to the minimum-norm solution of a
    rank-deficient problem. Every 50 iterations the residual is recomputed
    from ``x`` to control recursive drift (counted).

    Args:
        operator: ``A`` (``m x n``) or a dense matrix.
        data: ``b`` of length ``m``.
        damping: Non-negative ``damp``.
        initial: Start ``x_0``; zero by default.
        residual_tolerance: Relative tolerance on ``||r||``.
        normal_tolerance: Relative tolerance on the normal residual.
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)`` returning ``True`` to
            stop with reason ``"callback"``.
        verify_normal_residual: Recompute ``s = A'(b - A x) - damp^2 x`` from
            the final iterate (one forward and one transpose application,
            counted) when the run stops on ``"normal_tolerance"``; the stop is
            kept only if ``||s|| <= 10 max(normal_tolerance ||s_0||, floor)``
            with a rounding floor ``4 eps ||A|| (||b|| + ||A|| ||x||)`` (``||A||``
            a lower bound from the products ``||A p|| / ||p||``), otherwise
            the reason is ``"true_residual_check"``. The reported
            ``normal_residual_norm`` is then the recomputed one. Off by
            default (the counts of the default run are unchanged).

    Returns:
        :class:`KrylovResult`. A ``"residual_tolerance"`` stop is kept only
        when the recomputed ``||b - A x||`` is at most ``10 residual_tolerance
        ||b||`` (the recomputation is the one already made for
        ``true_residual_norm``); otherwise the reason is
        ``"true_residual_check"``. A zero or non-finite denominator ends the
        run with ``"breakdown"``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a dimension or tolerance is invalid.

    References:
        [EQ-LINALG-KRY-005], [REF-HESTENES-STIEFEL-1952],
        [REF-HANSEN-2008, Section 2.8].

    """
    counted, b, x = _setup(operator, data, initial)
    damp = _require_tolerance(damping, "damping")
    rtol = _require_tolerance(residual_tolerance, "residual_tolerance")
    ntol = _require_tolerance(normal_tolerance, "normal_tolerance")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    damp2 = damp * damp
    bnorm = _norm(b)
    ax = counted.matvec(x)
    r = [bi - ai for bi, ai in zip(b, ax, strict=True)]
    s = _axpy(-damp2, x, counted.rmatvec(r))
    rnorm, snorm = _norm(r), _norm(s)
    residuals, normals = [rnorm], [snorm]
    nan = math.nan
    if bnorm == 0.0 and _norm(x) == 0.0:
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason="zero_rhs",
            residual=0.0,
            normal=0.0,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=residuals,
            normals=normals,
            method="cgls",
        )
    start_reason = "exact"
    if snorm == 0.0 and rnorm > 0.0:
        # ``A'r`` may have underflowed to zero: test it on the unit residual
        # (one counted transpose product, only when ``A'r`` is exactly zero).
        unit_s = _axpy(-damp2 / rnorm, x, counted.rmatvec(_scale(1.0 / rnorm, r)))
        if _norm(unit_s) > 0.0:
            start_reason = "breakdown"
    if rnorm == 0.0 or snorm == 0.0:
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason=start_reason,
            residual=rnorm,
            normal=snorm,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=residuals,
            normals=normals,
            method="cgls",
        )
    s0 = snorm
    p = list(s)
    gamma = snorm * snorm
    reason = "max_iterations"
    iterations = 0
    amax = 0.0  # lower bound of ||A||_2 from ||A p|| / ||p||, for the floor below
    try:
        for k in range(1, limit + 1):
            q = counted.matvec(p)
            qq = _dot(q, q)
            pp = _dot(p, p)
            denominator = qq + damp2 * pp
            if pp > 0.0:
                amax = max(amax, math.sqrt(qq / pp))
            if denominator <= 0.0 or not math.isfinite(denominator):
                reason = "breakdown"
                break
            alpha = gamma / denominator
            x = _axpy(alpha, p, x)
            if k % 50 == 0:
                ax = counted.matvec(x)
                r = [bi - ai for bi, ai in zip(b, ax, strict=True)]
            else:
                r = _axpy(-alpha, q, r)
            s = _axpy(-damp2, x, counted.rmatvec(r))
            rnorm, snorm = _norm(r), _norm(s)
            residuals.append(rnorm)
            normals.append(snorm)
            iterations = k
            if callback is not None and callback(k, tuple(x), rnorm):
                reason = "callback"
                break
            if rnorm <= rtol * bnorm:
                reason = "residual_tolerance"
                break
            if snorm <= ntol * s0:
                reason = "normal_tolerance"
                break
            gamma_new = snorm * snorm
            beta = gamma_new / gamma
            gamma = gamma_new
            p = _axpy(beta, p, s)
    except (ZeroDivisionError, OverflowError) as error:
        # Arithmetic breakdown of the recurrence itself (underflow or
        # overflow of one of its scalars); an error raised by user code
        # (callback, operator, preconditioner) propagates.
        _require_own_arithmetic(error)
        reason = "breakdown"
    if verify_normal_residual and reason == "normal_tolerance":
        _, snorm = _recomputed_normal(counted, b, x, damp2)
        if not _normal_stop_kept(snorm, ntol * s0, amax, bnorm, _norm(x)):
            reason = "true_residual_check"
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=rnorm,
        normal=snorm,
        damping=damp,
        norm_estimate=nan,
        condition=nan,
        residuals=residuals,
        normals=normals,
        method="cgls",
        true_limit=rtol * bnorm if reason == "residual_tolerance" else None,
    )


@_equation("EQ-LINALG-KRY-006")
@_equation("EQ-LINALG-KRY-007")
@_source("REF-GOLUB-KAHAN-1965", where=None, relation="background")
@_source("REF-PAIGE-SAUNDERS-1982", where="Section 4", relation="background")
@_scientific_method("uncertis.lsqr", operation="numerics.linalg.least_squares_solve")
def lsqr(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    damping: float = 0.0,
    initial: Sequence[float] | None = None,
    atol: float = 1e-10,
    btol: float = 1e-10,
    condition_limit: float = 1e8,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    verify_normal_residual: bool = False,
) -> KrylovResult:
    """Solve ``min ||b - A x||^2 + damp^2 ||x||^2`` by LSQR.

    Golub-Kahan bidiagonalization ``beta_1 u_1 = b - A x_0``,
    ``alpha_1 v_1 = A'u_1``, ``beta_(k+1) u_(k+1) = A v_k - alpha_k u_k``,
    ``alpha_(k+1) v_(k+1) = A'u_(k+1) - beta_(k+1) v_k``
    [EQ-LINALG-KRY-006] is combined with plane rotations that eliminate the
    damping and the subdiagonal [EQ-LINALG-KRY-007]. The stopping tests of
    Paige and Saunders are used: ``||r|| <= btol ||b|| + atol ||A|| ||x||``
    (compatible system), ``||A'r|| <= atol ||A|| ||r||`` (least squares) and
    ``cond(A) >= condition_limit``. Workspace is ``O(m + n)``; no basis is
    stored.

    Args:
        operator: ``A`` or a dense matrix.
        data: ``b``.
        damping: Non-negative ``damp``.
        initial: Start ``x_0`` (the method solves for ``x - x_0``; with
            ``damping > 0`` and ``x_0 != 0`` the damping therefore acts on
            ``x - x_0``, not on ``x``; see ``verify_normal_residual``).
        atol: Relative tolerance on ``A`` (see above).
        btol: Relative tolerance on ``b``.
        condition_limit: Stop when the condition estimate exceeds this
            (``> 1``).
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)``.
        verify_normal_residual: Recompute ``s = A'(b - A x) - damp^2 x`` from
            the final iterate (one forward and one transpose application,
            counted) when the run stops on ``"normal_tolerance"``; the stop is
            kept only if ``||s|| <= 10 max(atol ||A|| ||r_aug||, floor)`` with
            the recomputed augmented residual and the rounding floor ``4 eps
            ||A|| (||b|| + ||A|| ||x||)``, otherwise the reason is
            ``"true_residual_check"``, and ``normal_residual_norm`` is the
            recomputed value. Off by default (counts unchanged). With a
            nonzero ``initial`` and ``damping > 0`` the recursion damps
            ``x - x_0``, not ``x``; this check then fails honestly.

    Returns:
        :class:`KrylovResult`. A ``"residual_tolerance"`` stop is kept only
        when the recomputed ``||b - A x||`` is at most ``10 (btol ||b|| + atol
        ||A|| ||x - x_0||)``; otherwise the reason is ``"true_residual_check"``.
        A zero or non-finite recurrence value ends the run with
        ``"breakdown"``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a dimension or tolerance is invalid.

    References:
        [EQ-LINALG-KRY-006], [EQ-LINALG-KRY-007], [REF-PAIGE-SAUNDERS-1982],
        [REF-GOLUB-KAHAN-1965].

    """
    counted, b, x0 = _setup(operator, data, initial)
    damp = _require_tolerance(damping, "damping")
    a_tol = _require_tolerance(atol, "atol")
    b_tol = _require_tolerance(btol, "btol")
    conlim = _require_tolerance(condition_limit, "condition_limit")
    if conlim <= 1.0:
        raise ValueError("condition_limit must exceed one")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    nan = math.nan
    ax0 = counted.matvec(x0)
    u = [bi - ai for bi, ai in zip(b, ax0, strict=True)]
    beta = _norm(u)
    bnorm = _norm(b)
    x = list(x0)
    if beta == 0.0:
        reason = "zero_rhs" if bnorm == 0.0 and _norm(x0) == 0.0 else "exact"
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason=reason,
            residual=0.0,
            normal=0.0,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=[0.0],
            normals=[0.0],
            method="lsqr",
        )
    u = _scale(1.0 / beta, u)
    v = list(counted.rmatvec(u))
    alpha = _norm(v)
    if alpha == 0.0:
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason="exact",
            residual=beta,
            normal=0.0,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=[beta],
            normals=[0.0],
            method="lsqr",
        )
    v = _scale(1.0 / alpha, v)
    w = list(v)
    z = [0.0] * n
    phibar, rhobar = beta, alpha
    anorm2 = 0.0
    ddnorm = 0.0
    res2 = 0.0
    residuals, normals = [beta], [alpha * beta]
    reason = "max_iterations"
    iterations = 0
    rnorm = beta
    arnorm = alpha * beta
    anorm = acond = nan
    damp2 = damp * damp
    # ``x = x0 + z`` is only needed by the callback and at exit, so it is
    # formed lazily; the values are those of the eager update.
    x_stale = False
    try:
        for k in range(1, limit + 1):
            av = counted.matvec(v)
            u = _axpy(-alpha, u, av)
            beta = _norm(u)
            if beta > 0.0:
                u = _scale(1.0 / beta, u)
            anorm2 += alpha * alpha + beta * beta + damp2
            anorm = math.sqrt(anorm2)
            if beta > 0.0:
                atu = counted.rmatvec(u)
                v = _axpy(-beta, v, atu)
                alpha = _norm(v)
                if alpha > 0.0:
                    v = _scale(1.0 / alpha, v)
            else:
                alpha = 0.0
            # Eliminate the damping parameter (rotation of [rhobar; damp]).
            cs1, sn1, rhobar1 = _sym_ortho(rhobar, damp)
            psi = sn1 * phibar
            phibar = cs1 * phibar
            # Eliminate the subdiagonal beta_(k+1).
            cs, sn, rho = _sym_ortho(rhobar1, beta)
            if rho == 0.0:
                reason = "breakdown"
                break
            theta = sn * alpha
            rhobar = -cs * alpha
            phi = cs * phibar
            phibar = sn * phibar
            tau = sn * phi
            t1 = phi / rho
            t2 = -theta / rho
            dk = _scale(1.0 / rho, w)
            z = _axpy(t1, w, z)
            w = _axpy(t2, w, v)
            ddnorm += _dot(dk, dk)
            x_stale = True
            res2 += psi * psi
            augmented = math.sqrt(phibar * phibar + res2)
            znorm = _norm(z)
            rnorm = math.sqrt(max(augmented * augmented - damp2 * znorm * znorm, 0.0))
            arnorm = alpha * abs(tau)
            acond = anorm * math.sqrt(ddnorm)
            residuals.append(rnorm)
            normals.append(arnorm)
            iterations = k
            if not (
                math.isfinite(augmented)
                and math.isfinite(arnorm)
                and math.isfinite(anorm)
            ):
                reason = "breakdown"
                break
            if callback is not None:
                x = [a + c for a, c in zip(x0, z, strict=True)]
                x_stale = False
                if callback(k, tuple(x), rnorm):
                    reason = "callback"
                    break
            if augmented <= b_tol * bnorm + a_tol * anorm * znorm:
                reason = "residual_tolerance"
                break
            if augmented > 0.0 and arnorm <= a_tol * anorm * augmented:
                reason = "normal_tolerance"
                break
            if augmented == 0.0 or arnorm == 0.0:
                reason = "normal_tolerance"
                break
            if acond >= conlim:
                reason = "condition_limit"
                break
            if alpha == 0.0:
                reason = "normal_tolerance"
                break
    except (ZeroDivisionError, OverflowError) as error:
        # Arithmetic breakdown of the recurrence itself (underflow or
        # overflow of one of its scalars); an error raised by user code
        # (callback, operator, preconditioner) propagates.
        _require_own_arithmetic(error)
        reason = "breakdown"
    if x_stale:
        x = [a + c for a, c in zip(x0, z, strict=True)]
    limit_true = None
    if reason == "residual_tolerance":
        limit_true = b_tol * bnorm + a_tol * anorm * znorm
    elif verify_normal_residual and reason == "normal_tolerance":
        data_true, arnorm = _recomputed_normal(counted, b, x, damp2)
        augmented_true = math.hypot(data_true, damp * _norm(x))
        if not _normal_stop_kept(
            arnorm, a_tol * anorm * augmented_true, anorm, bnorm, _norm(x)
        ):
            reason = "true_residual_check"
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=rnorm,
        normal=arnorm,
        damping=damp,
        norm_estimate=anorm,
        condition=acond,
        residuals=residuals,
        normals=normals,
        method="lsqr",
        true_limit=limit_true,
    )


@_equation("EQ-LINALG-KRY-006")
@_equation("EQ-LINALG-KRY-008")
@_source("REF-FONG-SAUNDERS-2011", where=None, relation="background")
@_scientific_method("uncertis.lsmr", operation="numerics.linalg.least_squares_solve")
def lsmr(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    damping: float = 0.0,
    initial: Sequence[float] | None = None,
    atol: float = 1e-10,
    btol: float = 1e-10,
    condition_limit: float = 1e8,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    verify_normal_residual: bool = False,
) -> KrylovResult:
    """Solve ``min ||b - A x||^2 + damp^2 ||x||^2`` by LSMR.

    LSMR applies MINRES to the normal equations
    ``(A'A + damp^2 I) x = A'b`` through the bidiagonalization of
    [EQ-LINALG-KRY-006], so that ``||A'r_k - damp^2 x_k||`` is monotone
    [EQ-LINALG-KRY-008]. The residual norm is estimated by the recurrences of
    Fong and Saunders; stopping tests mirror :func:`lsqr`.

    Args:
        operator: ``A`` or a dense matrix.
        data: ``b``.
        damping: Non-negative ``damp``.
        initial: Start ``x_0`` (the method solves for ``x - x_0``; with
            ``damping > 0`` and ``x_0 != 0`` the damping acts on
            ``x - x_0``, not on ``x``; see ``verify_normal_residual``).
        atol: Relative tolerance on ``A``.
        btol: Relative tolerance on ``b``.
        condition_limit: Stop when the condition estimate exceeds this.
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)``.
        verify_normal_residual: Recompute ``s = A'(b - A x) - damp^2 x`` from
            the final iterate (one forward and one transpose application,
            counted) when the run stops on ``"normal_tolerance"``; the stop is
            kept only if ``||s|| <= 10 max(atol ||A|| ||r_aug||, floor)`` with
            the recomputed augmented residual and the rounding floor ``4 eps
            ||A|| (||b|| + ||A|| ||x||)``, otherwise the reason is
            ``"true_residual_check"``, and ``normal_residual_norm`` is the
            recomputed value. Off by default (counts unchanged). With a
            nonzero ``initial`` and ``damping > 0`` the recursion damps
            ``x - x_0``, not ``x``; this check then fails honestly.

    Returns:
        :class:`KrylovResult`. A ``"residual_tolerance"`` stop is kept only
        when the recomputed ``||b - A x||`` is at most ``10 (btol ||b|| + atol
        ||A|| ||x - x_0||)``; otherwise the reason is ``"true_residual_check"``.
        A zero or non-finite recurrence value ends the run with
        ``"breakdown"``.

    Raises:
        TypeError: If an argument has the wrong type.
        ValueError: If a dimension or tolerance is invalid.

    References:
        [EQ-LINALG-KRY-008], [REF-FONG-SAUNDERS-2011].

    """
    counted, b, x0 = _setup(operator, data, initial)
    damp = _require_tolerance(damping, "damping")
    a_tol = _require_tolerance(atol, "atol")
    b_tol = _require_tolerance(btol, "btol")
    conlim = _require_tolerance(condition_limit, "condition_limit")
    if conlim <= 1.0:
        raise ValueError("condition_limit must exceed one")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    nan = math.nan
    ax0 = counted.matvec(x0)
    u = [bi - ai for bi, ai in zip(b, ax0, strict=True)]
    beta = _norm(u)
    bnorm = _norm(b)
    if beta == 0.0:
        reason = "zero_rhs" if bnorm == 0.0 and _norm(x0) == 0.0 else "exact"
        return _finish(
            counted,
            b,
            list(x0),
            iterations=0,
            reason=reason,
            residual=0.0,
            normal=0.0,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=[0.0],
            normals=[0.0],
            method="lsmr",
        )
    u = _scale(1.0 / beta, u)
    v = list(counted.rmatvec(u))
    alpha = _norm(v)
    if alpha == 0.0:
        return _finish(
            counted,
            b,
            list(x0),
            iterations=0,
            reason="exact",
            residual=beta,
            normal=0.0,
            damping=damp,
            norm_estimate=nan,
            condition=nan,
            residuals=[beta],
            normals=[0.0],
            method="lsmr",
        )
    v = _scale(1.0 / alpha, v)
    zetabar = alpha * beta
    alphabar = alpha
    rho = rhobar = cbar = 1.0
    sbar = 0.0
    h = list(v)
    hbar = [0.0] * n
    z = [0.0] * n
    betadd = beta
    betad = 0.0
    rhodold = 1.0
    tautildeold = 0.0
    thetatilde = 0.0
    zeta = 0.0
    d = 0.0
    norm_a2 = alpha * alpha
    maxrbar = 0.0
    minrbar = math.inf
    residuals, normals = [beta], [alpha * beta]
    reason = "max_iterations"
    iterations = 0
    normr = beta
    normar = alpha * beta
    norm_a = cond_a = nan
    x = list(x0)
    # ``x = x0 + z`` is only needed by the callback and at exit, so it is
    # formed lazily; the values are those of the eager update.
    x_stale = False
    try:
        for k in range(1, limit + 1):
            u = _axpy(-alpha, u, counted.matvec(v))
            beta = _norm(u)
            if beta > 0.0:
                u = _scale(1.0 / beta, u)
                v = _axpy(-beta, v, counted.rmatvec(u))
                alpha = _norm(v)
                if alpha > 0.0:
                    v = _scale(1.0 / alpha, v)
            else:
                alpha = 0.0
            chat, shat, alphahat = _sym_ortho(alphabar, damp)
            rhoold = rho
            c, s, rho = _sym_ortho(alphahat, beta)
            if rho == 0.0:
                reason = "breakdown"
                break
            thetanew = s * alpha
            alphabar = c * alpha
            rhobarold = rhobar
            zetaold = zeta
            thetabar = sbar * rho
            rhotemp = cbar * rho
            cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
            if rhobar == 0.0:
                reason = "breakdown"
                break
            zeta = cbar * zetabar
            zetabar = -sbar * zetabar
            factor = thetabar * rho / (rhoold * rhobarold)
            hbar = _axpy(-factor, hbar, h)
            z = _axpy(zeta / (rho * rhobar), hbar, z)
            h = _axpy(-thetanew / rho, h, v)
            # Residual-norm recurrences.
            betaacute = chat * betadd
            betacheck = -shat * betadd
            betahat = c * betaacute
            betadd = -s * betaacute
            thetatildeold = thetatilde
            ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
            thetatilde = stildeold * rhobar
            rhodold = ctildeold * rhobar
            betad = -stildeold * betad + ctildeold * betahat
            tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
            taud = (zeta - thetatilde * tautildeold) / rhodold
            d += betacheck * betacheck
            augmented = math.sqrt(d + (betad - taud) ** 2 + betadd * betadd)
            norm_a2 += beta * beta
            norm_a = math.sqrt(norm_a2)
            norm_a2 += alpha * alpha
            maxrbar = max(maxrbar, rhobarold)
            if k > 1:
                minrbar = min(minrbar, rhobarold)
            cond_a = max(maxrbar, rhotemp) / min(minrbar, rhotemp)
            normar = abs(zetabar)
            x_stale = True
            znorm = _norm(z)
            normr = math.sqrt(
                max(augmented * augmented - damp * damp * znorm * znorm, 0.0)
            )
            residuals.append(normr)
            normals.append(normar)
            iterations = k
            if not (
                math.isfinite(augmented)
                and math.isfinite(normar)
                and math.isfinite(norm_a)
            ):
                reason = "breakdown"
                break
            if callback is not None:
                x = [a + c2 for a, c2 in zip(x0, z, strict=True)]
                x_stale = False
                if callback(k, tuple(x), normr):
                    reason = "callback"
                    break
            if augmented <= b_tol * bnorm + a_tol * norm_a * znorm:
                reason = "residual_tolerance"
                break
            if augmented == 0.0 or normar <= a_tol * norm_a * augmented:
                reason = "normal_tolerance"
                break
            if cond_a >= conlim:
                reason = "condition_limit"
                break
            if alpha == 0.0:
                reason = "normal_tolerance"
                break
    except (ZeroDivisionError, OverflowError) as error:
        # Arithmetic breakdown of the recurrence itself (underflow or
        # overflow of one of its scalars); an error raised by user code
        # (callback, operator, preconditioner) propagates.
        _require_own_arithmetic(error)
        reason = "breakdown"
    if x_stale:
        x = [a + c2 for a, c2 in zip(x0, z, strict=True)]
    limit_true = None
    if reason == "residual_tolerance":
        limit_true = b_tol * bnorm + a_tol * norm_a * znorm
    elif verify_normal_residual and reason == "normal_tolerance":
        data_true, normar = _recomputed_normal(counted, b, x, damp * damp)
        augmented_true = math.hypot(data_true, damp * _norm(x))
        if not _normal_stop_kept(
            normar, a_tol * norm_a * augmented_true, norm_a, bnorm, _norm(x)
        ):
            reason = "true_residual_check"
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=normr,
        normal=normar,
        damping=damp,
        norm_estimate=norm_a,
        condition=cond_a,
        residuals=residuals,
        normals=normals,
        method="lsmr",
        true_limit=limit_true,
    )


@_equation("EQ-LINALG-KRY-011")
def _preconditioner_breakdown(value: float, iteration: int, raises: bool) -> None:
    """Raise for a non-positive ``r'P r`` when requested.

    Args:
        value: The offending ``r'P r``.
        iteration: Iteration at which it was met (``0`` before the first).
        raises: Raise instead of returning.

    Raises:
        ValueError: If ``raises`` is true.

    References:
        [EQ-LINALG-KRY-011].

    """
    if raises:
        raise ValueError(
            "preconditioner is not positive definite: residual product "
            f"r'Pr = {value!r} at iteration {iteration}"
        )


@_equation("EQ-LINALG-KRY-004")
@_equation("EQ-LINALG-KRY-011")
@_source(
    "REF-HESTENES-STIEFEL-1952",
    where="Section 3, Eq. (3:2a)",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived open-access copy (doi.org).",
)
@_scientific_method(
    "uncertis.conjugate_gradient", operation="numerics.linalg.spd_linear_solve"
)
def conjugate_gradient(
    operator: LinearOperator,
    data: Sequence[float],
    *,
    initial: Sequence[float] | None = None,
    tolerance: float = 1e-10,
    max_iterations: int | None = None,
    callback: IterationCallback | None = None,
    verify_residual: bool = False,
    raise_on_breakdown: bool = False,
    preconditioner: LinearOperator | None = None,
) -> KrylovResult:
    """Solve ``M x = b`` for a symmetric positive-definite operator ``M`` by CG.

    ``r = b - M x``, ``p = r``; ``alpha = r'r / p'M p``, ``x += alpha p``,
    ``r -= alpha M p``, ``beta = r_new'r_new / r'r``, ``p = r + beta p``
    [EQ-LINALG-KRY-004]. Only ``matvec`` is used; symmetry is assumed and
    not checked. A non-positive curvature ``p'M p <= 0`` stops with reason
    ``"breakdown"`` (the operator is not positive definite on the Krylov
    space); with ``raise_on_breakdown`` it raises instead.

    The stopping test uses the recursive residual ``r_k``, which can fall far
    below the true residual ``b - M x_k`` in rounding arithmetic when ``M`` is
    ill-conditioned. With ``verify_residual`` the test is confirmed against
    ``b - M x_k`` (one extra counted product) before convergence is declared;
    if it fails, ``r`` is replaced by the true residual, the search direction
    restarts from it and the iteration continues. If two successive checks
    show no decrease of the true residual, the run stops with reason
    ``"stagnation"`` and returns the iterate of the check with the smallest
    true residual. Stagnation is a heuristic signal: usually the tolerance is
    below the attainable accuracy, but it is not proof of that (a plain run
    restarted with a longer budget can reach a tolerance at which this rule
    stopped).

    With a ``preconditioner`` ``P ~ M^-1`` (a symmetric positive-definite
    operator applied to a residual) the iteration is preconditioned CG
    [EQ-LINALG-KRY-011]: ``z = P r``, ``p = z``, ``alpha = r'z / p'M p``,
    ``beta = r_new'z_new / r'z``, ``p = z + beta p``. The stopping test stays
    on the recursive UNPRECONDITIONED residual ``||r_k|| <= tol ||b||`` with
    ``r_k`` the recursion for ``b - M x_k``, so the tolerance has the same
    meaning with and without a preconditioner; ``verify_residual`` confirms
    it against ``b - M x_k`` as before (a restart also applies ``P`` to the
    true residual). A non-positive or non-finite ``r'P r`` means that ``P``
    is not positive definite on the residual: the run stops with reason
    ``"preconditioner_breakdown"`` (``converged = False``) or raises with
    ``raise_on_breakdown``. The applications of ``P`` are counted in
    ``preconditioner_applications``. Defaults reproduce the earlier results
    bit for bit (``preconditioner=None`` runs the unchanged code path).

    Args:
        operator: Square SPD operator ``M``.
        data: ``b``.
        initial: Start ``x_0``.
        tolerance: Relative tolerance ``||r|| <= tol ||b||``.
        max_iterations: Iteration cap (default ``2 n``).
        callback: Optional ``callback(k, x_k, ||r_k||)``.
        verify_residual: Confirm convergence against the true residual and
            replace the recursive one when it has drifted (default off).
        raise_on_breakdown: Raise instead of returning ``"breakdown"`` or
            ``"preconditioner_breakdown"``.
        preconditioner: ``None`` (default, plain CG) or a square operator of
            the same size applying ``P ~ M^-1``; only ``matvec`` is used and
            symmetry is assumed, not checked.

    Returns:
        :class:`KrylovResult` (a :class:`PreconditionedKrylovResult` with the
        count ``preconditioner_applications`` when a preconditioner is given);
        ``normal_residual_norm`` equals the residual
        norm. With ``verify_residual`` the reported residual norm after a
        successful or failed check is the true one, and a history entry at a
        replacement is overwritten by the true residual norm.

    Raises:
        TypeError: If ``verify_residual`` or ``raise_on_breakdown`` is not a
            bool.
        ValueError: If the operator is not square, the preconditioner has a
            different shape, an argument is invalid, or
            ``raise_on_breakdown`` is set and a non-positive curvature or a
            non-positive ``r'P r`` is met.

    References:
        [EQ-LINALG-KRY-004], [EQ-LINALG-KRY-011],
        [REF-HESTENES-STIEFEL-1952, Section 3, Eq. (3:2a)].

    """
    if not isinstance(verify_residual, bool) or not isinstance(
        raise_on_breakdown, bool
    ):
        raise TypeError("verify_residual and raise_on_breakdown must be bool")
    counted, b, x = _setup(operator, data, initial)
    if counted.shape[0] != counted.shape[1]:
        raise ValueError("conjugate_gradient needs a square operator")
    tol = _require_tolerance(tolerance, "tolerance")
    n = counted.shape[1]
    limit = (
        2 * n
        if max_iterations is None
        else _require_positive_int(max_iterations, "max_iterations")
    )
    pre: CountingOperator | None = None
    if preconditioner is not None:
        pre = CountingOperator(require_operator(preconditioner, name="preconditioner"))
        if pre.shape != (n, n):
            raise ValueError("preconditioner must be square of the operator's size")
    nan = math.nan
    bnorm = _norm(b)
    r = [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
    rnorm = _norm(r)
    residuals = [rnorm]
    if rnorm == 0.0:
        reason = "zero_rhs" if bnorm == 0.0 else "exact"
        return _finish(
            counted,
            b,
            x,
            iterations=0,
            reason=reason,
            residual=0.0,
            normal=0.0,
            damping=0.0,
            norm_estimate=nan,
            condition=nan,
            residuals=residuals,
            normals=residuals,
            method="cg",
            preconditioner_applications=None if pre is None else 0,
        )
    p = list(r)
    gamma = rnorm * rnorm
    reason = "max_iterations"
    iterations = 0
    previous_true = math.inf
    best_x: list[float] = list(x)
    if pre is not None:
        z = pre.matvec(r)
        gamma = _dot(r, z)
        p = list(z)
        if not (gamma > 0.0 and math.isfinite(gamma)):
            _preconditioner_breakdown(gamma, 0, raise_on_breakdown)
            reason = "preconditioner_breakdown"
            limit = 0
    try:
        for k in range(1, limit + 1):
            q = counted.matvec(p)
            curvature = _dot(p, q)
            if curvature <= 0.0 or not math.isfinite(curvature):
                if raise_on_breakdown:
                    raise ValueError(
                        "operator is not positive definite: curvature "
                        f"p'Mp = {curvature!r} at iteration {k}"
                    )
                reason = "breakdown"
                break
            alpha = gamma / curvature
            x = _axpy(alpha, p, x)
            r = _axpy(-alpha, q, r)
            rnorm = _norm(r)
            residuals.append(rnorm)
            iterations = k
            if callback is not None and callback(k, tuple(x), rnorm):
                reason = "callback"
                break
            if rnorm <= tol * bnorm:
                if not verify_residual:
                    reason = "residual_tolerance"
                    break
                true_r = [bi - ai for bi, ai in zip(b, counted.matvec(x), strict=True)]
                true_norm = _norm(true_r)
                rnorm = true_norm
                residuals[-1] = true_norm
                if true_norm <= tol * bnorm:
                    reason = "residual_tolerance"
                    break
                if true_norm >= previous_true:
                    reason = "stagnation"
                    x = best_x
                    rnorm = previous_true
                    residuals[-1] = previous_true
                    break
                previous_true = true_norm
                best_x = list(x)
                r = true_r
                if pre is None:
                    p = list(r)
                    gamma = true_norm * true_norm
                    continue
                z = pre.matvec(r)
                gamma = _dot(r, z)
                p = list(z)
                if not (gamma > 0.0 and math.isfinite(gamma)):
                    _preconditioner_breakdown(gamma, k, raise_on_breakdown)
                    reason = "preconditioner_breakdown"
                    break
                continue
            if pre is None:
                gamma_new = rnorm * rnorm
                p = _axpy(gamma_new / gamma, p, r)
            else:
                z = pre.matvec(r)
                gamma_new = _dot(r, z)
                if not (gamma_new > 0.0 and math.isfinite(gamma_new)):
                    _preconditioner_breakdown(gamma_new, k, raise_on_breakdown)
                    reason = "preconditioner_breakdown"
                    break
                p = _axpy(gamma_new / gamma, p, z)
            gamma = gamma_new
    except (ZeroDivisionError, OverflowError) as error:
        # Arithmetic breakdown of the recurrence itself (underflow or
        # overflow of one of its scalars); an error raised by user code
        # (callback, operator, preconditioner) propagates.
        _require_own_arithmetic(error)
        reason = "breakdown"
        if raise_on_breakdown:
            raise ValueError(
                f"arithmetic breakdown in the recurrence ({error!r})"
            ) from error
    return _finish(
        counted,
        b,
        x,
        iterations=iterations,
        reason=reason,
        residual=rnorm,
        normal=rnorm,
        damping=0.0,
        norm_estimate=nan,
        condition=nan,
        residuals=residuals,
        normals=residuals,
        method="cg",
        preconditioner_applications=None if pre is None else pre.counts.forward,
        true_limit=tol * bnorm if reason == "residual_tolerance" else None,
    )


@dataclass(frozen=True, slots=True)
class SpectralNormEstimate:
    """Power-iteration estimate of ``||A||_2``.

    Attributes:
        estimate: ``sqrt(v'A'A v)`` at the final unit vector ``v``; a LOWER
            bound on ``||A||_2`` up to rounding, never a certified upper
            bound.
        iterations: Iterations performed.
        converged: Whether the relative change fell below the tolerance.
        relative_change: Last relative change of the estimate.
        vector: Final unit right vector ``v``.
        counts: Forward and transpose applications.

    References:
        [EQ-LINALG-KRY-001], [REF-GOLUB-VANLOAN-2013, Section 8.2].

    """

    estimate: float
    iterations: int
    converged: bool
    relative_change: float
    vector: Vector
    counts: OperatorCounts


@_source(
    "REF-UNCERTIS-API",
    where="docs/references.md#ref-uncertis-api",
    relation="background",
)
def _gaussian_vector(stream: RandomStream, size: int) -> list[float]:
    """Return ``size`` standard normal draws from a stream.

    References:
        [REF-UNCERTIS-API]. No equation is evaluated.

    """
    generator = stream.generator()
    return [generator.gauss(0.0, 1.0) for _ in range(size)]


@_equation("EQ-LINALG-KRY-001")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 8.2, pp. 450-457; Section 2.4",
    review="locator_checked",
    relation="background",
    note=(
        "Gives symmetric power iteration. Applying it to the transpose product "
        "and taking the square root estimates the largest singular value."
    ),
)
@_scientific_method(
    "uncertis.power_iteration", operation="numerics.linalg.spectral_norm_estimation"
)
def power_iteration(
    operator: LinearOperator,
    *,
    max_iterations: int = 100,
    tolerance: float = 1e-8,
    seed: int | RandomStream | None = 0,
) -> SpectralNormEstimate:
    """Estimate ``||A||_2`` by power iteration on ``A'A``.

    ``v_(k+1) = A'A v_k / ||A'A v_k||`` from a Gaussian start, with estimate
    ``||A v_k||`` [EQ-LINALG-KRY-001]. The estimate increases towards
    ``sigma_1`` but is a lower bound: a step size ``omega < 2 / ||A||^2`` set
    from it is NOT guaranteed safe. Repeated leading singular values do not
    slow convergence of the value; a gap ``sigma_2 / sigma_1`` near one does.

    Args:
        operator: ``A``.
        max_iterations: Positive iteration cap.
        tolerance: Relative change threshold.
        seed: Seed or stream for the start vector.

    Returns:
        :class:`SpectralNormEstimate`; ``0`` for the zero operator.

    References:
        [EQ-LINALG-KRY-001], [REF-GOLUB-VANLOAN-2013, Section 8.2].

    """
    counted = CountingOperator(require_operator(operator))
    limit = _require_positive_int(max_iterations, "max_iterations")
    tol = _require_tolerance(tolerance, "tolerance")
    n = counted.shape[1]
    v = _gaussian_vector(resolve_stream(seed).child("power_iteration"), n)
    vnorm = _norm(v)
    v = _scale(1.0 / vnorm, v)
    estimate = 0.0
    change = math.inf
    converged = False
    iterations = 0
    for k in range(1, limit + 1):
        av = counted.matvec(v)
        new_estimate = _norm(av)
        iterations = k
        if new_estimate == 0.0:
            return SpectralNormEstimate(0.0, k, True, 0.0, tuple(v), counted.counts)
        change = abs(new_estimate - estimate) / new_estimate
        estimate = new_estimate
        if change <= tol and k > 1:
            converged = True
            break
        w = counted.rmatvec(av)
        wnorm = _norm(w)
        if wnorm == 0.0:
            break
        v = _scale(1.0 / wnorm, w)
    return SpectralNormEstimate(
        estimate, iterations, converged, change, tuple(v), counted.counts
    )


@dataclass(frozen=True, slots=True)
class BackwardErrorEstimate:
    """Normwise backward error of a computed solution, with its provenance.

    Attributes:
        eta: ``||b - A x|| / (||A|| ||x|| + ||b||)`` with the operator norm
            of ``operator_norm``. When the denominator is zero, ``0`` if the
            residual is also zero and ``inf`` otherwise (possible only with a
            given ``operator_norm`` that is smaller than the true norm).
        residual_norm: The Euclidean residual ``||b - A x||`` (computed).
        operator_norm: The ``||A||_2`` that entered the denominator.
        operator_norm_source: ``"given"`` (the caller supplied it) or
            ``"estimate"`` (power iteration, a lower bound on ``||A||_2``, so
            ``eta`` is then an upper-leaning estimate, not a certified bound).
        solution_norm: ``||x||``.
        data_norm: ``||b||``.
        counts: Forward and transpose applications made by the call.

    References:
        [EQ-LINALG-PMR-002].

    """

    eta: float
    residual_norm: float
    operator_norm: float
    operator_norm_source: str
    solution_norm: float
    data_norm: float
    counts: OperatorCounts


@_equation("EQ-LINALG-PMR-002")
@_scientific_method(
    "uncertis.normwise_backward_error",
    operation="numerics.linalg.solution_backward_error",
)
def normwise_backward_error(
    operator: LinearOperator,
    data: Sequence[float],
    solution: Sequence[float],
    *,
    operator_norm: float | None = None,
    norm_iterations: int = 100,
    norm_tolerance: float = 1e-8,
    seed: int | RandomStream | None = 0,
) -> BackwardErrorEstimate:
    """Return ``eta = ||b - A x|| / (||A|| ||x|| + ||b||)`` for a computed ``x``.

    The residual is computed from the operator (one counted forward
    product), not taken from a solver recurrence. ``||A||_2`` is either given
    or ESTIMATED by :func:`power_iteration`; the estimate is a lower bound, so
    the returned ``eta`` is an estimate that leans high, never a certified
    bound, and ``operator_norm_source`` says which case applies. A small
    ``eta`` says that ``x`` solves a nearby system exactly; it does not say
    that ``x`` is close to the solution of an ill-conditioned system.

    Args:
        operator: ``A``.
        data: ``b``.
        solution: The computed ``x``.
        operator_norm: Finite ``||A||_2 >= 0`` if known (skips the estimate).
        norm_iterations: Iteration cap of the power iteration.
        norm_tolerance: Relative-change tolerance of the power iteration.
        seed: Seed or stream of the power-iteration start.

    Returns:
        :class:`BackwardErrorEstimate`.

    Raises:
        ValueError: If the operator is empty, a vector has the wrong length
            or is non-finite, or ``operator_norm`` is invalid.

    Equation:
        [EQ-LINALG-PMR-002].

    References:
        [EQ-LINALG-PMR-002].

    """
    integer_at_least(norm_iterations, "norm_iterations", 0)
    known_number(norm_tolerance, "norm_tolerance")
    check_seed(seed)
    counted, b, x = _setup(operator, data, solution)
    x_norm = _norm(x)
    b_norm = _norm(b)
    ax = counted.matvec(x)
    residual = _norm([bi - ai for bi, ai in zip(b, ax, strict=True)])
    if operator_norm is None:
        estimate = power_iteration(
            counted,
            max_iterations=norm_iterations,
            tolerance=norm_tolerance,
            seed=seed,
        )
        a_norm = estimate.estimate
        source = "estimate"
    else:
        a_norm = _require_tolerance(operator_norm, "operator_norm")
        source = "given"
    denominator = a_norm * x_norm + b_norm
    if denominator == 0.0:
        eta = 0.0 if residual == 0.0 else math.inf
    else:
        eta = residual / denominator
    return BackwardErrorEstimate(
        eta=eta,
        residual_norm=residual,
        operator_norm=a_norm,
        operator_norm_source=source,
        solution_norm=x_norm,
        data_norm=b_norm,
        counts=counted.counts,
    )


@dataclass(frozen=True, slots=True)
class LanczosResult:
    """Ritz pairs of a symmetric operator from ``k`` Lanczos steps.

    Attributes:
        eigenvalues: Ritz values in DESCENDING order.
        eigenvectors: Ritz vectors as rows (one per Ritz value), unit norm.
        residual_norms: ``||M y - theta y|| = beta_k |e_k's|`` for each pair.
        steps: Lanczos steps performed.
        breakdown: Whether an invariant subspace was found early
            (``beta_j`` below tolerance); the Ritz values are then exact
            eigenvalues of ``M`` restricted to that subspace.
        counts: Operator applications.

    References:
        [EQ-LINALG-KRY-002], [REF-LANCZOS-1950].

    """

    eigenvalues: Vector
    eigenvectors: Matrix
    residual_norms: Vector
    steps: int
    breakdown: bool
    counts: OperatorCounts


@_equation("EQ-LINALG-KRY-002")
@_source("REF-LANCZOS-1950", where=None, relation="background")
def _lanczos_recurrence(
    counted: CountingOperator,
    start: list[float],
    steps: int,
    reorthogonalize: bool,
    tolerance: float,
) -> tuple[list[list[float]], list[float], list[float], bool]:
    """Run the Lanczos three-term recurrence from a unit start vector.

    This is the loop of :func:`lanczos_eigenpairs`, shared with
    :func:`stochastic_lanczos_logdet`; it adds no arithmetic of its own.

    Args:
        counted: Counting wrapper of a square symmetric operator.
        start: Unit start vector ``q_1``.
        steps: Number of steps ``k`` (already validated).
        reorthogonalize: Whether to reorthogonalize twice against the basis.
        tolerance: Relative threshold on ``beta`` for an invariant subspace.

    Returns:
        The basis vectors, the diagonal ``alpha_1..alpha_k``, the
        off-diagonal ``beta_1..beta_k`` (the last one is the residual
        coefficient, not part of ``T_k``) and the breakdown flag.

    References:
        [EQ-LINALG-KRY-002], [REF-LANCZOS-1950].

    """
    n = counted.shape[0]
    basis: list[list[float]] = [start]
    alphas: list[float] = []
    betas: list[float] = []
    previous = [0.0] * n
    beta = 0.0
    breakdown = False
    scale = 0.0
    for j in range(steps):
        w = list(counted.matvec(basis[j]))
        alpha = _dot(w, basis[j])
        alphas.append(alpha)
        w = _axpy(-alpha, basis[j], w)
        w = _axpy(-beta, previous, w)
        if reorthogonalize:
            for _ in range(2):
                for vector in basis:
                    w = _axpy(-_dot(w, vector), vector, w)
        beta = _norm(w)
        scale = max(scale, abs(alpha), beta)
        if j == steps - 1:
            betas.append(beta)
            break
        if beta <= tolerance * max(scale, 1e-300):
            breakdown = True
            betas.append(beta)
            break
        betas.append(beta)
        previous = basis[j]
        basis.append(_scale(1.0 / beta, w))
    return basis, alphas, betas, breakdown


@_equation("EQ-LINALG-KRY-002")
@_source(
    "REF-GOLUB-VANLOAN-2013",
    where="Section 10.1, Algorithm 10.1.1, pp. 546-555",
    review="equation_read",
    relation="background",
    note=(
        "Gives the symmetric Lanczos tridiagonalization and Ritz extraction "
        "from the projected matrix."
    ),
)
@_source("REF-LANCZOS-1950", where=None, relation="background")
@_scientific_method(
    "uncertis.lanczos_eigenpairs",
    operation="numerics.linalg.symmetric_eigenpair_estimate",
)
def lanczos_eigenpairs(
    operator: LinearOperator,
    steps: int,
    *,
    reorthogonalize: bool = True,
    seed: int | RandomStream | None = 0,
    breakdown_tolerance: float = 1e-12,
) -> LanczosResult:
    """Return Ritz pairs of a symmetric operator after ``steps`` Lanczos steps.

    ``beta_(j+1) q_(j+1) = M q_j - alpha_j q_j - beta_j q_(j-1)`` builds the
    tridiagonal ``T_k = Q_k'M Q_k`` [EQ-LINALG-KRY-002]; its eigenpairs
    ``(theta_i, s_i)`` give Ritz vectors ``y_i = Q_k s_i`` with residual
    ``beta_(k+1) |e_k's_i|``. Full reorthogonalization (default) stores the
    ``k`` basis vectors (``O(k n)`` memory) and removes the loss of
    orthogonality that otherwise produces spurious copies of converged
    eigenvalues. Symmetry of ``M`` is assumed, not checked.

    Args:
        operator: Square symmetric operator.
        steps: Number of steps ``k`` (at most ``n``).
        reorthogonalize: Whether to reorthogonalize against all previous
            vectors (twice, classical Gram-Schmidt).
        seed: Seed or stream for the start vector.
        breakdown_tolerance: Relative threshold on ``beta`` for an
            invariant subspace.

    Returns:
        :class:`LanczosResult`.

    Raises:
        ValueError: If the operator is not square or ``steps`` is invalid.

    References:
        [EQ-LINALG-KRY-002], [REF-LANCZOS-1950],
        [REF-GOLUB-VANLOAN-2013, Section 10.1].

    """
    counted = CountingOperator(require_operator(operator))
    n = counted.shape[0]
    if counted.shape[1] != n:
        raise ValueError("lanczos_eigenpairs needs a square operator")
    k_max = _require_positive_int(steps, "steps")
    if k_max > n:
        raise ValueError("steps must not exceed the dimension")
    tol = _require_tolerance(breakdown_tolerance, "breakdown_tolerance")
    q = _gaussian_vector(resolve_stream(seed).child("lanczos"), n)
    q = _scale(1.0 / _norm(q), q)
    basis, alphas, betas, breakdown = _lanczos_recurrence(
        counted, q, k_max, reorthogonalize, tol
    )
    k = len(alphas)
    tridiagonal = tuple(
        tuple(
            alphas[i] if i == j else (betas[min(i, j)] if abs(i - j) == 1 else 0.0)
            for j in range(k)
        )
        for i in range(k)
    )
    # The dense eigensolver squares its entries: an operator with entries
    # near the ends of the binary64 range is rescaled by a power of two (exact)
    # and the values are scaled back. Inside [1e-100, 1e100] nothing changes.
    peak = max(map(abs, (*alphas, *betas[: k - 1])))
    unit = _binade_unit(peak)
    if unit != 1.0:
        tridiagonal = tuple(tuple(e / unit for e in row) for row in tridiagonal)
    values, vectors = symmetric_eigen(tridiagonal)
    if unit != 1.0:
        values = tuple(v * unit for v in values)
    order = sorted(range(k), key=lambda index: values[index], reverse=True)
    last_beta = betas[k - 1]
    ritz_values = tuple(values[i] for i in order)
    ritz_vectors = []
    residual_norms = []
    for i in order:
        coefficients = [vectors[row][i] for row in range(k)]
        y = [0.0] * n
        for c, vector in zip(coefficients, basis, strict=False):
            y = _axpy(c, vector, y)
        ynorm = _norm(y)
        ritz_vectors.append(tuple(_scale(1.0 / ynorm, y)) if ynorm > 0.0 else tuple(y))
        residual_norms.append(abs(last_beta * coefficients[-1]))
    return LanczosResult(
        eigenvalues=ritz_values,
        eigenvectors=tuple(ritz_vectors),
        residual_norms=tuple(residual_norms),
        steps=k,
        breakdown=breakdown,
        counts=counted.counts,
    )


@dataclass(frozen=True, slots=True)
class TraceEstimate:
    """Hutchinson estimate of ``tr(M)``.

    Attributes:
        estimate: Mean of ``z_k'M z_k`` over the probes.
        standard_error: Sample standard deviation over the probes divided by
            ``sqrt(s)`` (``nan`` for one probe).
        probes: Number ``s`` of independent Rademacher probes.
        samples: The individual ``z_k'M z_k``.
        counts: Operator applications (``s`` forward).

    References:
        [EQ-LINALG-KRY-003], [REF-HUTCHINSON-1989].

    """

    estimate: float
    standard_error: float
    probes: int
    samples: Vector
    counts: OperatorCounts


@_equation("EQ-LINALG-KRY-003")
@_source("REF-HUTCHINSON-1989", where=None, relation="background")
@_scientific_method(
    "uncertis.hutchinson_trace", operation="numerics.linalg.trace_estimation"
)
def hutchinson_trace(
    operator: LinearOperator,
    *,
    probes: int = 30,
    seed: int | RandomStream | None = 0,
) -> TraceEstimate:
    """Estimate ``tr(M)`` with independent Rademacher probes.

    ``tr(M) ~= (1/s) sum_k z_k'M z_k`` with ``z_k`` uniform on ``{-1, 1}^n``
    is unbiased with variance ``2 (||M||_F^2 - sum_i M_ii^2) / s`` for a
    symmetric ``M`` [EQ-LINALG-KRY-003]; it is exact for a diagonal ``M``.
    Probe ``k`` is drawn from the stream child ``("hutchinson", k)``, so the
    same seed gives the same probes for every operator (common random numbers
    across a parameter path).

    Args:
        operator: Square operator.
        probes: Positive number of probes ``s``.
        seed: Seed or stream.

    Returns:
        :class:`TraceEstimate`.

    Raises:
        ValueError: If the operator is not square.

    References:
        [EQ-LINALG-KRY-003], [REF-HUTCHINSON-1989].

    """
    counted = CountingOperator(require_operator(operator))
    n = counted.shape[0]
    if counted.shape[1] != n:
        raise ValueError("hutchinson_trace needs a square operator")
    count = _require_positive_int(probes, "probes")
    stream = resolve_stream(seed)
    samples = []
    for k in range(count):
        generator = stream.child("hutchinson", k).generator()
        z = [1.0 if generator.random() < 0.5 else -1.0 for _ in range(n)]
        samples.append(_dot(z, counted.matvec(z)))
    mean = math.fsum(samples) / count
    if count > 1:
        variance = math.fsum((value - mean) ** 2 for value in samples) / (count - 1)
        error = math.sqrt(variance / count)
    else:
        error = math.nan
    return TraceEstimate(mean, error, count, tuple(samples), counted.counts)


@dataclass(frozen=True, slots=True)
class RandomizedSVD:
    """Approximate truncated SVD ``A ~= U diag(sigma) V'`` from a random range.

    Attributes:
        u: ``m x k`` left vectors as rows of length ``k``.
        singular_values: ``k`` approximate singular values, descending.
        v: ``n x k`` right vectors as rows of length ``k``.
        right_residuals: ``||A v_i - sigma_i u_i||``.
        left_residuals: ``||A'u_i - sigma_i v_i||``.
        sample_size: Range sample size ``l = k + oversampling`` (capped).
        power_iterations: Power passes ``q``.
        counts: Operator applications.

    References:
        [EQ-LINALG-KRY-009], [REF-HALKO-MARTINSSON-TROPP-2011].

    """

    u: Matrix
    singular_values: Vector
    v: Matrix
    right_residuals: Vector
    left_residuals: Vector
    sample_size: int
    power_iterations: int
    counts: OperatorCounts


@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
def _binade_unit(peak: float) -> float:
    """Return a power of two bringing ``peak`` to at most two, or ``1.0``.

    The factor differs from one only when ``peak`` lies outside
    ``[1e-100, 1e100]``; dividing by a power of two is exact, so the dense
    factorizations below never see entries whose squares under- or overflow.

    References:
        [REF-GOLUB-VANLOAN-2013, Section 5.2]. No named equation is needed.

    """
    if peak > 1e100 or 0.0 < peak < 1e-100:
        # The exponent is capped: ``2^1024`` is not representable and a peak
        # in the top binade is brought to ``[1, 2)`` instead.
        return math.ldexp(1.0, min(math.frexp(peak)[1], 1023))
    return 1.0


@_equation("EQ-LINALG-009")
@_source("REF-GOLUB-VANLOAN-2013", where="Section 5.2", relation="background")
def _orthonormal_columns(columns: list[list[float]]) -> list[list[float]]:
    """Return an orthonormal basis (as columns) of the span of ``columns``.

    Uses Householder QR of the tall matrix whose columns are given.

    References:
        [EQ-LINALG-009], [REF-GOLUB-VANLOAN-2013, Section 5.2].

    """
    rows = len(columns[0])
    unit = _binade_unit(max(max(map(abs, column)) for column in columns))
    matrix = tuple(tuple(column[i] / unit for column in columns) for i in range(rows))
    factor = householder_qr(matrix)
    return [[factor.q[i][j] for i in range(rows)] for j in range(len(columns))]


@_equation("EQ-LINALG-KRY-009")
@_source(
    "REF-HALKO-MARTINSSON-TROPP-2011",
    where="Algorithms 4.4 and 5.1",
    review="locator_checked",
    relation="background",
    note="Locator read in the archived arXiv copy.",
)
@_scientific_method(
    "uncertis.randomized_svd", operation="numerics.linalg.truncated_svd_approximation"
)
def randomized_svd(
    operator: LinearOperator,
    rank: int,
    *,
    oversampling: int = 10,
    power_iterations: int = 2,
    seed: int | RandomStream | None = 0,
) -> RandomizedSVD:
    """Return a rank-``k`` approximate SVD by the randomized range finder.

    ``Y = A Omega`` with a Gaussian ``n x l`` test matrix, ``l = k + p``;
    ``q`` power passes ``Y <- A (A'Q)`` with re-orthonormalization by QR after
    every application; then ``B = Q'A`` (computed as ``A'Q``), the small SVD
    ``B = U_B S V'`` and ``U = Q U_B`` [EQ-LINALG-KRY-009]. The reported
    residuals are a posteriori checks; the rank is not certified, and
    singular values below the noise of the sample are not accurate.

    Args:
        operator: ``A``.
        rank: Target rank ``k`` (positive).
        oversampling: Extra samples ``p >= 0``.
        power_iterations: Power passes ``q >= 0``.
        seed: Seed or stream for ``Omega``.

    Returns:
        :class:`RandomizedSVD`; ``l`` is capped at ``min(m, n)``.

    Raises:
        ValueError: If ``rank`` exceeds ``min(m, n)`` or an argument is invalid.

    References:
        [EQ-LINALG-KRY-009], [REF-HALKO-MARTINSSON-TROPP-2011, Algorithms 4.4
        and 5.1].

    """
    counted = CountingOperator(require_operator(operator))
    m, n = counted.shape
    k = _require_positive_int(rank, "rank")
    if k > min(m, n):
        raise ValueError("rank must not exceed min(m, n)")
    if (
        isinstance(oversampling, bool)
        or not isinstance(oversampling, int)
        or oversampling < 0
    ):
        raise ValueError("oversampling must be a non-negative integer")
    if (
        isinstance(power_iterations, bool)
        or not isinstance(power_iterations, int)
        or power_iterations < 0
    ):
        raise ValueError("power_iterations must be a non-negative integer")
    sample = min(k + oversampling, m, n)
    stream = resolve_stream(seed)
    omega = [
        _gaussian_vector(stream.child("randomized_svd", j), n) for j in range(sample)
    ]
    q_columns = _orthonormal_columns([list(counted.matvec(column)) for column in omega])
    for _ in range(power_iterations):
        z_columns = _orthonormal_columns(
            [list(counted.rmatvec(column)) for column in q_columns]
        )
        q_columns = _orthonormal_columns(
            [list(counted.matvec(column)) for column in z_columns]
        )
    bt_columns = [
        counted.rmatvec(column) for column in q_columns
    ]  # columns of B' (n x l)
    unit = _binade_unit(max(max(map(abs, column)) for column in bt_columns))
    bt = tuple(tuple(column[i] / unit for column in bt_columns) for i in range(n))
    small = singular_value_decomposition(bt)  # B' = U_s S V_s'  =>  B = V_s S U_s'
    sigma = tuple(value * unit for value in small.singular_values[:k])
    v_rows = tuple(tuple(small.u[i][j] for j in range(k)) for i in range(n))
    u_rows = tuple(
        tuple(
            math.fsum(q_columns[c][i] * small.v[c][j] for c in range(sample))
            for j in range(k)
        )
        for i in range(m)
    )
    right, left = [], []
    for j in range(k):
        vj = [v_rows[i][j] for i in range(n)]
        uj = [u_rows[i][j] for i in range(m)]
        av = counted.matvec(vj)
        atu = counted.rmatvec(uj)
        right.append(_norm([a - sigma[j] * b for a, b in zip(av, uj, strict=True)]))
        left.append(_norm([a - sigma[j] * b for a, b in zip(atu, vj, strict=True)]))
    return RandomizedSVD(
        u=u_rows,
        singular_values=tuple(sigma),
        v=v_rows,
        right_residuals=tuple(right),
        left_residuals=tuple(left),
        sample_size=sample,
        power_iterations=power_iterations,
        counts=counted.counts,
    )
