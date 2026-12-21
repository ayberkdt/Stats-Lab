"""Embedded Runge-Kutta pairs, a step-size controller and the frozen-mesh adjoint.

This module adds an adaptive-step route next to the fixed-step RK4 routes of
:mod:`uncertis.numerics.ode.adjoint` (which it does not change). It has four
parts.

Embedded pairs
    :class:`ButcherTableau` holds the exact rational coefficients of an
    explicit Runge-Kutta pair ``(c, A, b, b_hat)``. Two pairs are provided:
    :data:`BOGACKI_SHAMPINE_32` (orders 3 and 2) and
    :data:`DORMAND_PRINCE_54` (orders 5 and 4). Their coefficients are
    classical and were not read for this module; instead
    :func:`order_condition_residuals` evaluates the rooted-tree order
    conditions up to order 5 in exact ``Fraction`` arithmetic and
    :func:`verified_order` reports the order that the stored coefficients
    actually reach, so a mistyped coefficient is detected, not trusted.

Adaptive integration
    :func:`adaptive_integrate` advances ``x' = f(t, x, theta)`` with the
    higher-order solution (local extrapolation), accepts a step when the
    weighted RMS norm of the embedded error estimate is at most one, and
    proposes the next step by the classical controller
    ``h_new = h * clip(safety * err^(-1/(q+1)))`` with ``q`` the lower order of
    the pair. Rejected steps are counted and their sizes recorded. Observation
    times are landed on exactly (the step is shortened to hit them), so an
    observation is a mesh node. Events and resets are out of scope: this
    module does not detect, locate or differentiate them, and none of its
    results should be read as covering them.

Frozen-mesh discrete adjoint
    Given the accepted mesh ``t_0 < t_1 < ... < t_N`` (a fixed list of times),
    the map ``theta -> Q(theta)`` that applies one step of the tableau's
    higher-order solution on every interval is a smooth function of
    ``theta`` and of ``x_0``. :func:`frozen_mesh_adjoint` returns ``Q`` and
    its exact gradient by one forward and one backward sweep, with every stage
    of every step differentiated (no continuous adjoint equation is
    integrated), and with uniform checkpointing whose counts are reported.

What the gradient means
    **The gradient returned is the derivative of the discrete map on the
    frozen accepted mesh. It is not the derivative of the adaptive
    algorithm.** The adaptive algorithm chooses the mesh from ``theta``
    (through the error estimate), and the mesh enters the result; this
    dependence of the controller on ``theta`` is ignored. Where the controller's
    decisions are locally constant (same number of steps, same accepted and
    rejected pattern) the adaptive map is, up to the dependence of the step
    sizes on ``theta``, close to the frozen map but still not identical to it:
    the step sizes are themselves smooth functions of ``theta``, so the
    derivative of the adaptive map carries extra terms from them (not derived
    here; in the measured examples of ADR-0443 the gap shrinks roughly in
    proportion to the relative tolerance). Across a change of the step
    count the adaptive map is discontinuous in ``theta`` and no derivative
    exists. :func:`frozen_vs_adaptive_gap` measures the difference to a
    central difference of the full adaptive map and reports it; it is not
    hidden and not bounded here.

Gradient provider
    :class:`AdaptiveAdjointProvider` follows the protocol of
    :mod:`uncertis.numerics.gradient_provider` (``route`` and
    ``value_and_grad``). Its result has ``exact=False`` and an ``exact_note``
    stating that the gradient is the frozen-mesh derivative, so a consumer that
    demands an exact derivative of the program that ran (for example through
    :class:`~uncertis.numerics.ExactOnlyProvider`) refuses it.

Status and limits (ADR-0443, experimental)
    * Explicit pairs only; parameter vector constant in time; objective is a
      terminal cost plus weighted least squares at observation nodes.
    * The mesh search (the adaptive pass) and the frozen forward sweep are
      two separate passes; only the mesh is passed from the first to the
      second, and the work of both is reported.
    * Checkpoints are uniform; no optimal schedule is implemented.
    * The adaptive algorithm itself is not differentiated (see above).

Guide: docs/foundations/mathematical-infrastructure.md

References:
    [EQ-NUM-ODE-001], [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
    [EQ-AD-REVERSE-001], [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]
    (explicit Runge-Kutta methods and embedded pairs; classical, not read for
    this module), [REF-GRIEWANK-WALTHER-2008, Chapter 3] (derivatives of a
    fixed program; classical, not read). The stage-wise adjoint recursion and
    the controller are derived here (ADR-0443).

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.numerics.autodiff.forward import AutodiffUnsupportedError
from uncertis.numerics.autodiff.reverse import (
    reverse_value_and_gradient,
    vector_jacobian_product,
)
from uncertis.numerics.gradient_provider import GradientResult

ParametricRhs = Callable[[float, Sequence[Any], Sequence[Any]], Sequence[Any]]
"""``f(t, x, theta)`` returning a sequence of length ``n``."""

StateCost = Callable[[Sequence[Any], Sequence[Any]], Any]
"""``psi(x, theta)`` returning a real number (a variable on the tape)."""

ObservationMap = Callable[[float, Sequence[Any], Sequence[Any]], Sequence[Any]]
"""``h(t, x, theta)`` returning the predicted observation vector."""

StateVjp = Callable[
    [float, Sequence[float], Sequence[float], Sequence[float]], Sequence[float]
]
"""``(t, x, theta, w) -> w' f_x`` (length ``n``) or ``w' f_theta`` (``p``)."""

GRADIENT_MEANING = (
    "derivative of the discrete map on the frozen accepted mesh; the dependence "
    "of the step-size controller on the parameters is ignored"
)
"""The statement attached to every gradient of this module."""


class AdaptiveStepError(ValueError):
    """The controller cannot continue (step underflow or step budget spent).

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.4]. No mathematical
        equation is evaluated.

    """


# ---------------------------------------------------------------------------
# Tableaus and exact order conditions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ButcherTableau:
    """Coefficients of an explicit Runge-Kutta pair, as exact rationals.

    Args:
        name: Label of the pair.
        c: Nodes ``c_i`` (length ``s``).
        a: Strictly lower triangular matrix ``a_ij`` (``s`` rows of length
            ``s``).
        b: Weights of the propagated (higher-order) solution.
        b_hat: Weights of the embedded solution used for the error estimate.
        order: Declared order of ``b``.
        embedded_order: Declared order of ``b_hat``.

    Raises:
        ValueError: If the shapes are inconsistent, ``a`` is not strictly
            lower triangular, or an order is not a positive integer. The
            declared orders are *checked*, not trusted, by
            :func:`verified_order` (and by the tests); they are not verified
            at construction.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated.

    """

    name: str
    c: tuple[Fraction, ...]
    a: tuple[tuple[Fraction, ...], ...]
    b: tuple[Fraction, ...]
    b_hat: tuple[Fraction, ...]
    order: int
    embedded_order: int

    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993",
        where="Section II.1",
        relation="background",
    )
    def __post_init__(self) -> None:
        """Validate shapes and the explicit (strictly lower) structure.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
            equation is evaluated.

        """
        s = len(self.c)
        if s < 1 or len(self.a) != s or len(self.b) != s or len(self.b_hat) != s:
            raise ValueError("tableau arrays must all have the length of c")
        for i, row in enumerate(self.a):
            if len(row) != s:
                raise ValueError("a must be square")
            if any(row[j] != 0 for j in range(i, s)):
                raise ValueError("an explicit tableau needs a strictly lower a")
        for value in (self.order, self.embedded_order):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("orders must be positive integers")

    @property
    @_source(
        "REF-HAIRER-NORSETT-WANNER-1993",
        where="Section II.1",
        relation="background",
    )
    def stages(self) -> int:
        """Return the number of stages ``s``.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
            equation is evaluated.

        """
        return len(self.c)


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _fr(values: Sequence[str]) -> tuple[Fraction, ...]:
    """Return rationals from decimal-free fraction strings.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated.

    """
    return tuple(Fraction(v) for v in values)


BOGACKI_SHAMPINE_32 = ButcherTableau(
    name="bogacki-shampine-3(2)",
    c=_fr(["0", "1/2", "3/4", "1"]),
    a=(
        _fr(["0", "0", "0", "0"]),
        _fr(["1/2", "0", "0", "0"]),
        _fr(["0", "3/4", "0", "0"]),
        _fr(["2/9", "1/3", "4/9", "0"]),
    ),
    b=_fr(["2/9", "1/3", "4/9", "0"]),
    b_hat=_fr(["7/24", "1/4", "1/3", "1/8"]),
    order=3,
    embedded_order=2,
)
"""Bogacki-Shampine pair, orders 3 and 2 (classical coefficients, checked)."""

DORMAND_PRINCE_54 = ButcherTableau(
    name="dormand-prince-5(4)",
    c=_fr(["0", "1/5", "3/10", "4/5", "8/9", "1", "1"]),
    a=(
        _fr(["0", "0", "0", "0", "0", "0", "0"]),
        _fr(["1/5", "0", "0", "0", "0", "0", "0"]),
        _fr(["3/40", "9/40", "0", "0", "0", "0", "0"]),
        _fr(["44/45", "-56/15", "32/9", "0", "0", "0", "0"]),
        _fr(["19372/6561", "-25360/2187", "64448/6561", "-212/729", "0", "0", "0"]),
        _fr(
            [
                "9017/3168",
                "-355/33",
                "46732/5247",
                "49/176",
                "-5103/18656",
                "0",
                "0",
            ]
        ),
        _fr(["35/384", "0", "500/1113", "125/192", "-2187/6784", "11/84", "0"]),
    ),
    b=_fr(["35/384", "0", "500/1113", "125/192", "-2187/6784", "11/84", "0"]),
    b_hat=_fr(
        [
            "5179/57600",
            "0",
            "7571/16695",
            "393/640",
            "-92097/339200",
            "187/2100",
            "1/40",
        ]
    ),
    order=5,
    embedded_order=4,
)
"""Dormand-Prince pair, orders 5 and 4 (classical coefficients, checked)."""


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _matvec(a: Sequence[Sequence[Fraction]], v: Sequence[Fraction]) -> list[Fraction]:
    """Return ``A v`` in exact arithmetic.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated beyond a matrix-vector product.

    """
    return [sum((x * y for x, y in zip(row, v, strict=True)), Fraction(0)) for row in a]


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _hadamard(u: Sequence[Fraction], v: Sequence[Fraction]) -> list[Fraction]:
    """Return the entrywise product.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated beyond an entrywise product.

    """
    return [x * y for x, y in zip(u, v, strict=True)]


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    """Return the exact inner product.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated beyond an inner product.

    """
    return sum((x * y for x, y in zip(u, v, strict=True)), Fraction(0))


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.2", relation="background")
@_scientific_method(
    "uncertis.order_condition_residuals", operation="numerics.ode.verify_order"
)
def order_condition_residuals(
    tableau: ButcherTableau, which: str = "b"
) -> list[tuple[int, str, Fraction]]:
    """Return the residuals of the order conditions up to order 5, exactly.

    Each entry is ``(order, label, residual)`` where ``residual`` is the
    left side minus the right side of one rooted-tree condition
    ``sum_i b_i Phi_i = 1/gamma``, computed in ``Fraction`` arithmetic. There
    are 1, 1, 2, 4 and 9 conditions at orders 1 to 5 (17 in all), listed in
    that order. The row-sum condition ``c = A 1`` is reported with order 0.

    Args:
        tableau: The pair.
        which: ``"b"`` for the propagated weights, ``"b_hat"`` for the
            embedded weights.

    Returns:
        The residual list; an order ``p`` is reached when every entry of order
        ``1..p`` (and the row-sum entries) is zero.

    Raises:
        ValueError: If ``which`` is not ``"b"`` or ``"b_hat"``.

    Equation:
        Rooted-tree order conditions: classical, not read in this work.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.2] (classical, not read).

    """
    if which not in ("b", "b_hat"):
        raise ValueError("which must be 'b' or 'b_hat'")
    w = tableau.b if which == "b" else tableau.b_hat
    c, a = list(tableau.c), tableau.a
    one = [Fraction(1)] * len(c)
    c2 = _hadamard(c, c)
    c3 = _hadamard(c2, c)
    c4 = _hadamard(c3, c)
    ac = _matvec(a, c)
    ac2 = _matvec(a, c2)
    ac3 = _matvec(a, c3)
    aac = _matvec(a, ac)
    aac2 = _matvec(a, ac2)
    aaac = _matvec(a, aac)
    a_c_ac = _matvec(a, _hadamard(c, ac))
    out: list[tuple[int, str, Fraction]] = []
    for i, (ci, ri) in enumerate(zip(c, _matvec(a, one), strict=True)):
        out.append((0, f"row sum {i}", ci - ri))

    def add(order: int, label: str, value: Fraction, target: Fraction) -> None:
        """Append one residual.

        References:
            [REF-HAIRER-NORSETT-WANNER-1993, Section II.2]. No equation is
            evaluated.

        """
        out.append((order, label, value - target))

    add(1, "b.1", _dot(w, one), Fraction(1))
    add(2, "b.c", _dot(w, c), Fraction(1, 2))
    add(3, "b.c^2", _dot(w, c2), Fraction(1, 3))
    add(3, "b.Ac", _dot(w, ac), Fraction(1, 6))
    add(4, "b.c^3", _dot(w, c3), Fraction(1, 4))
    add(4, "b.(c*Ac)", _dot(w, _hadamard(c, ac)), Fraction(1, 8))
    add(4, "b.Ac^2", _dot(w, ac2), Fraction(1, 12))
    add(4, "b.AAc", _dot(w, aac), Fraction(1, 24))
    add(5, "b.c^4", _dot(w, c4), Fraction(1, 5))
    add(5, "b.(c^2*Ac)", _dot(w, _hadamard(c2, ac)), Fraction(1, 10))
    add(5, "b.(Ac)^2", _dot(w, _hadamard(ac, ac)), Fraction(1, 20))
    add(5, "b.(c*Ac^2)", _dot(w, _hadamard(c, ac2)), Fraction(1, 15))
    add(5, "b.(c*AAc)", _dot(w, _hadamard(c, aac)), Fraction(1, 30))
    add(5, "b.Ac^3", _dot(w, ac3), Fraction(1, 20))
    add(5, "b.A(c*Ac)", _dot(w, a_c_ac), Fraction(1, 40))
    add(5, "b.AAc^2", _dot(w, aac2), Fraction(1, 60))
    add(5, "b.AAAc", _dot(w, aaac), Fraction(1, 120))
    return out


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.2", relation="background")
@_scientific_method("uncertis.verified_order", operation="numerics.ode.verify_order")
def verified_order(tableau: ButcherTableau, which: str = "b") -> int:
    """Return the largest order ``p <= 5`` whose conditions all hold exactly.

    Returns 0 when the row-sum or first-order condition fails. An order of 5
    means "at least 5" because conditions beyond order 5 are not evaluated.

    Args:
        tableau: The pair.
        which: ``"b"`` or ``"b_hat"``.

    Returns:
        The verified order, ``0 <= p <= 5``.

    Equation:
        Rooted-tree order conditions: classical, not read in this work.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.2] (classical, not read).

    """
    rows = order_condition_residuals(tableau, which)
    if any(r != 0 for o, _, r in rows if o == 0):
        return 0
    reached = 0
    for order in range(1, 6):
        if any(r != 0 for o, _, r in rows if o == order):
            break
        reached = order
    return reached


@cache
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _floats(
    tableau: ButcherTableau,
) -> tuple[
    tuple[float, ...],
    tuple[tuple[float, ...], ...],
    tuple[float, ...],
    tuple[float, ...],
]:
    """Return the tableau as floats ``(c, a, b, b_hat)``.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated.

    """
    return (
        tuple(float(v) for v in tableau.c),
        tuple(tuple(float(v) for v in row) for row in tableau.a),
        tuple(float(v) for v in tableau.b),
        tuple(float(v) for v in tableau.b_hat),
    )


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _needed(tableau: ButcherTableau, weights: Sequence[Fraction]) -> tuple[bool, ...]:
    """Return which stages the solution with ``weights`` depends on.

    A stage is needed when its weight is nonzero or a needed later stage has a
    nonzero coefficient on it.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated.

    """
    s = tableau.stages
    need = [w != 0 for w in weights]
    for i in range(s - 1, -1, -1):
        if need[i]:
            for j in range(i):
                if tableau.a[i][j] != 0:
                    need[j] = True
    return tuple(need)


# ---------------------------------------------------------------------------
# Validation and the single step map
# ---------------------------------------------------------------------------


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _finite_vector(values: object, size: int | None, name: str) -> list[float]:
    """Return a non-empty list of finite floats.

    Raises:
        TypeError: If an entry is not a real number.
        ValueError: If the length is wrong, zero, or an entry is not finite.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of real numbers")
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"{name} entries must be real numbers, got {v!r}")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"{name} must be finite")
        out.append(f)
    if not out or (size is not None and len(out) != size):
        raise ValueError(f"{name} must have {size or 'at least 1'} entries")
    return out


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_float(value: object, name: str) -> float:
    """Return a finite positive float or raise.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    f = float(value)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return f


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _positive_int(value: object, name: str) -> int:
    """Return an integer ``>= 1`` or raise.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


class _Work:
    """Counter of plain right-hand-side evaluations.

    References:
        [EQ-NUM-ODE-008]. No mathematical equation is evaluated.

    """

    @_equation("EQ-NUM-ODE-008")
    def __init__(self) -> None:
        """Start at zero.

        References:
            [EQ-NUM-ODE-008]. No mathematical equation is evaluated.

        """
        self.rhs = 0
        self.nonfinite = False


class _RhsRaised(Exception):
    """An exception of the right-hand side inside a trial step (a signal).

    Attributes:
        stage: Index of the stage whose evaluation raised.
        error: The exception raised by the user's right-hand side.

    References:
        [EQ-NUM-ODE-001]. No mathematical equation is evaluated.

    """

    @_equation("EQ-NUM-ODE-001")
    def __init__(self, stage: int, error: Exception) -> None:
        """Store the stage index and the original exception.

        References:
            [EQ-NUM-ODE-001]. No mathematical equation is evaluated.

        """
        super().__init__(stage, error)
        self.stage = stage
        self.error = error


@_equation("EQ-NUM-ODE-001")
def _check_rhs_length(raw: object, size: int) -> None:
    """Raise if the right-hand side returned a sequence of the wrong length.

    Raises:
        ValueError: If ``raw`` is a sequence whose length differs from ``size``.

    References:
        [EQ-NUM-ODE-001]. No mathematical equation is evaluated.

    """
    if (
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes))
        and len(raw) != size
    ):
        raise ValueError(
            f"the right-hand side returned {len(raw)} values for a state of {size}"
        )


@_equation("EQ-NUM-ODE-001")
def _slope(
    rhs: ParametricRhs, work: _Work, t: float, y: list[float], theta: list[float]
) -> list[float]:
    """Return ``f(t, y, theta)`` as floats, counting the call.

    Raises:
        ValueError: If the result has the wrong length or a non-finite entry.

    References:
        [EQ-NUM-ODE-001]. The right-hand side of the ODE is evaluated.

    """
    work.rhs += 1
    raw = rhs(t, tuple(y), tuple(theta))
    _check_rhs_length(raw, len(y))
    return _finite_vector(raw, len(y), "rhs result")


@_equation("EQ-NUM-ODE-001")
def _stage_values(
    rhs: ParametricRhs,
    work: _Work,
    tableau: ButcherTableau,
    need: Sequence[bool],
    t: float,
    h: float,
    x: list[float],
    theta: list[float],
    *,
    check: bool = True,
    slope_mask: Sequence[bool] | None = None,
) -> tuple[list[list[float] | None], list[list[float] | None]]:
    """Return the stage states ``Y_i`` and slopes ``k_i`` of one step.

    Only the stages flagged in ``need`` are evaluated (the others are
    ``None``); the slope of a stage is evaluated only if ``slope_mask`` (by
    default ``need``) flags it. The expressions are the same for the adaptive
    pass and the frozen sweep, so the two produce bitwise equal states.

    Args:
        rhs: Right-hand side.
        work: Evaluation counter.
        tableau: The pair.
        need: Stages to evaluate.
        t: Step start.
        h: Step size.
        x: State at ``t``.
        theta: Parameters.
        check: Whether a non-finite slope raises (the controller turns it
            into a rejection and passes ``False``; it then also converts an
            ``ArithmeticError`` or ``ValueError`` of the right-hand side
            into :class:`_RhsRaised`).
        slope_mask: Stages whose slope is evaluated (default ``need``); the
            backward sweep needs a slope only where a later stage uses it.

    Returns:
        ``(Y, k)`` lists of length ``s``.

    Raises:
        ValueError: If the right-hand side returns the wrong number of values.
        _RhsRaised: With ``check=False``, if the right-hand side raises an
            ``ArithmeticError`` or a ``ValueError``.

    References:
        [EQ-NUM-ODE-001]. The stage equations of an explicit Runge-Kutta step
        are evaluated.

    """
    c, a, _, _ = _floats(tableau)
    s = tableau.stages
    ys: list[list[float] | None] = [None] * s
    ks: list[list[float] | None] = [None] * s
    for i in range(s):
        if not need[i]:
            continue
        y = list(x)
        for j in range(i):
            aij = a[i][j]
            if aij != 0.0:
                kj = ks[j]
                assert kj is not None
                y = [yy + (h * aij) * kk for yy, kk in zip(y, kj, strict=True)]
        ys[i] = y
        if slope_mask is not None and not slope_mask[i]:
            continue
        if check:
            ks[i] = _slope(rhs, work, t + c[i] * h, y, theta)
        else:
            work.rhs += 1
            try:
                raw = rhs(t + c[i] * h, tuple(y), tuple(theta))
            except (ArithmeticError, ValueError) as error:
                raise _RhsRaised(i, error) from error
            _check_rhs_length(raw, len(x))
            try:
                ks[i] = _finite_vector(raw, len(x), "rhs result")
            except ValueError:
                work.nonfinite = True
                ks[i] = [math.nan] * len(x)
    return ys, ks


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.1", relation="background")
def _slopes_used(tableau: ButcherTableau, need: Sequence[bool]) -> tuple[bool, ...]:
    """Return which stage slopes a later needed stage state depends on.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.1]. No mathematical
        equation is evaluated.

    """
    s = tableau.stages
    return tuple(
        any(need[i] and tableau.a[i][j] != 0 for i in range(j + 1, s)) for j in range(s)
    )


@_equation("EQ-NUM-ODE-001")
def _combine(
    x: list[float],
    h: float,
    weights: Sequence[float],
    ks: Sequence[list[float] | None],
) -> list[float]:
    """Return ``x + h sum_i w_i k_i`` over the stages with a nonzero weight.

    References:
        [EQ-NUM-ODE-001]. The weighted sum of an explicit Runge-Kutta step is
        evaluated.

    """
    out = list(x)
    for w, k in zip(weights, ks, strict=True):
        if w != 0.0:
            assert k is not None
            out = [o + (h * w) * kk for o, kk in zip(out, k, strict=True)]
    return out


@_equation("EQ-NUM-ODE-001")
def _frozen_step(
    rhs: ParametricRhs,
    work: _Work,
    tableau: ButcherTableau,
    need_b: Sequence[bool],
    t: float,
    h: float,
    x: list[float],
    theta: list[float],
) -> list[float]:
    """Return ``x_(k+1)`` of one step of the propagated solution.

    References:
        [EQ-NUM-ODE-001]. One explicit Runge-Kutta step is evaluated.

    """
    _, ks = _stage_values(rhs, work, tableau, need_b, t, h, x, theta)
    new = _combine(x, h, _floats(tableau)[2], ks)
    if not all(math.isfinite(v) for v in new):
        raise ValueError("state is not finite")
    return new


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrajectoryObjective:
    """Objective of a trajectory: a terminal cost and observation misfits.

    ``Q = psi(x_N, theta) + (1/2) sum_(times) sum_i w_i (h_i(t, x, theta) -
    y_i)^2`` with ``x_N`` the state at the end time and one misfit term at
    every observation time (the adaptive pass lands on those times exactly,
    so each is a mesh node).

    Args:
        terminal_cost: ``psi(x, theta)``, differentiated on the reverse tape.
        observations: Mapping from observation times to data vectors.
        observation_map: ``h(t, x, theta)`` (the state itself when ``None``).
        observation_weights: Positive weights ``w_i`` (ones when ``None``).

    Raises:
        ValueError: If no term is given, a time is not finite, the data are
            empty, or the weights are not positive or do not match the data.

    References:
        [EQ-NUM-ODE-007]. No mathematical equation is evaluated at
        construction.

    """

    terminal_cost: StateCost | None = None
    observations: Mapping[float, Sequence[float]] | None = None
    observation_map: ObservationMap | None = None
    observation_weights: Sequence[float] | None = None

    @_equation("EQ-NUM-ODE-007")
    def __post_init__(self) -> None:
        """Validate the observation data and weights.

        References:
            [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

        """
        data = self.observations or {}
        if self.terminal_cost is None and not data:
            raise ValueError("give a terminal_cost or at least one observation")
        for time, vector in data.items():
            if isinstance(time, bool) or not isinstance(time, (int, float)):
                raise TypeError("observation times must be real numbers")
            if not math.isfinite(float(time)):
                raise ValueError("observation times must be finite")
            _finite_vector(vector, None, f"observations[{time}]")
        if self.observation_weights is not None:
            if not data:
                raise ValueError("observation_weights given without observations")
            weights = _finite_vector(self.observation_weights, None, "weights")
            if any(w <= 0.0 for w in weights):
                raise ValueError("observation_weights must be positive")
            if any(len(v) != len(weights) for v in data.values()):
                raise ValueError("weights must match the length of the data")

    @_equation("EQ-NUM-ODE-007")
    def times(self) -> list[float]:
        """Return the sorted observation times as floats.

        References:
            [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

        """
        return sorted(float(t) for t in (self.observations or {}))

    @_equation("EQ-NUM-ODE-007")
    def misfit(self, time: float, x: Sequence[Any], theta: Sequence[Any]) -> Any:
        """Return the weighted misfit at an observation time.

        Args:
            time: An observation time (a key of ``observations``).
            x: State (floats or tape variables).
            theta: Parameters (floats or tape variables).

        Returns:
            The scalar ``(1/2) sum_i w_i (h_i - y_i)^2``.

        Raises:
            ValueError: If the prediction and the data differ in length.

        References:
            [EQ-NUM-ODE-007]. The least-squares misfit is evaluated.

        """
        observations = self.observations or {}
        data = next(v for k, v in observations.items() if float(k) == time)
        predicted = (
            list(x)
            if self.observation_map is None
            else list(self.observation_map(time, x, theta))
        )
        if len(predicted) != len(data):
            raise ValueError(
                f"observation at {time} has length {len(data)}, the observation "
                f"map returned {len(predicted)}"
            )
        weights = self.observation_weights
        total: Any = 0.0
        for position, (p, d) in enumerate(zip(predicted, data, strict=True)):
            w = 1.0 if weights is None else weights[position]
            r = p - d
            total = total + 0.5 * w * r * r
        return total


# ---------------------------------------------------------------------------
# Adaptive integration
# ---------------------------------------------------------------------------


@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.4", relation="background")
def _weighted_norm(
    err_vec: Sequence[float],
    old: Sequence[float],
    new: Sequence[float],
    atol: float,
    rtol: float,
) -> float:
    """Return ``sqrt(mean_i (e_i / (atol + rtol max(|x_i|, |x+_i|)))^2)``.

    The plain sum of squares is used whenever it is finite, so the value is
    the one a direct evaluation gives. If a square or the sum overflows (a
    tolerance far below the error estimate), the ratios are scaled by their
    largest magnitude before squaring, which keeps the norm finite whenever
    it is representable and ``inf`` otherwise.

    References:
        [REF-HAIRER-NORSETT-WANNER-1993, Section II.4] (classical, not
        read). The weighted root-mean-square error norm is evaluated.

    """
    ratios = [
        e / (atol + rtol * max(abs(a), abs(b)))
        for e, a, b in zip(err_vec, old, new, strict=True)
    ]
    size = len(ratios)
    try:
        total = 0.0
        for ratio in ratios:
            total += ratio**2
    except OverflowError:
        total = math.inf
    if math.isfinite(total):
        return math.sqrt(total / size)
    top = max(abs(ratio) for ratio in ratios)
    if not math.isfinite(top):
        return math.inf
    return top * math.sqrt(sum((ratio / top) ** 2 for ratio in ratios) / size)


@dataclass(frozen=True, slots=True)
class AdaptiveSolution:
    """Result of one adaptive pass: the accepted mesh and the controller's work.

    Attributes:
        times: Accepted mesh ``t_0 < ... < t_N`` (length ``N + 1``); the step
            of interval ``k`` is ``times[k+1] - times[k]``.
        states: States at the mesh nodes (same length).
        final_state: ``x_N``.
        tableau_name: Label of the pair used.
        accepted_steps: ``N``.
        rejected_steps: Steps tried and rejected (error estimate above one, or
            a non-finite stage).
        rejected_sizes: The step sizes of the rejected tries, in order.
        rhs_evaluations: Plain right-hand-side evaluations of the pass
            (accepted and rejected tries; no first-same-as-last reuse).
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        max_error_estimate: Largest accepted weighted error norm. This
            bounds the *local* error of a step relative to the tolerance; the
            global error of the trajectory can be orders of magnitude larger
            for long horizons or near close approaches, so repeat the run
            with a tighter tolerance and compare the results.
        unresolved_components: Indices ``i`` whose largest magnitude over all
            accepted states (the initial one included) is positive and not
            larger than ``atol``. For these components the error scale is
            dominated by ``atol`` at every step, so no relative accuracy was
            requested or obtained and the returned values may have no
            significant digit. A component that is exactly zero throughout is
            not listed. Choose ``atol`` relative to the magnitude of the state
            to resolve them.

    References:
        [EQ-NUM-ODE-001]. No mathematical equation is evaluated.

    """

    times: tuple[float, ...]
    states: tuple[tuple[float, ...], ...]
    final_state: tuple[float, ...]
    tableau_name: str
    accepted_steps: int
    rejected_steps: int
    rejected_sizes: tuple[float, ...]
    rhs_evaluations: int
    rtol: float
    atol: float
    max_error_estimate: float
    unresolved_components: tuple[int, ...] = ()


@_equation("EQ-NUM-ODE-001")
@_source("REF-HAIRER-NORSETT-WANNER-1993", where="Section II.4", relation="background")
@_scientific_method(
    "uncertis.adaptive_integrate", operation="numerics.ode.integrate_initial_value"
)
def adaptive_integrate(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    t_end: float,
    *,
    t0: float = 0.0,
    tableau: ButcherTableau = DORMAND_PRINCE_54,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    initial_step: float | None = None,
    max_step: float | None = None,
    min_step: float | None = None,
    max_steps: int = 100000,
    land_on: Sequence[float] = (),
    safety: float = 0.9,
    min_factor: float = 0.2,
    max_factor: float = 5.0,
) -> AdaptiveSolution:
    """Integrate ``x' = f(t, x, theta)`` with step-size control.

    One step uses the propagated solution ``x_(k+1) = x_k + h sum b_i k_i``
    (local extrapolation) and the error estimate ``e = h sum (b_i - b_hat_i)
    k_i``. The weighted norm is ``err = sqrt(mean_i (e_i / (atol + rtol *
    max(|x_i|, |x_(k+1),i|)))^2)``. A step is accepted when ``err <= 1`` and
    the next size is ``h * clip(safety * err^(-1/(q+1)), min_factor,
    max_factor)`` with ``q`` the lower order of the pair (the factor is capped
    at one right after a rejection, and a step is never larger than
    ``max_step``). A non-finite stage or error counts as a rejection. Times in
    ``land_on`` and ``t_end`` are met exactly by shortening the step (or
    stretching it by at most ``min_step``, so that a rounding sliver of
    distance is never left as a step of its own); after an accepted landing
    step the proposal of the controller before the landing is kept. An
    ``ArithmeticError`` or ``ValueError`` raised by the right-hand side
    inside a trial step (an overflow, a division by zero, a square root or
    logarithm outside its domain) is treated like a non-finite stage: the
    trial is rejected and retried with a smaller step. If the step then
    falls below the minimum, the :class:`AdaptiveStepError` names the
    exception and is chained to it. Other exception types propagate
    unchanged.

    The controller bounds the *local* error of each step. The global error of
    the trajectory can be orders of magnitude larger for long horizons or near
    close approaches; repeat the integration with a tighter tolerance and
    compare the results before trusting the digits.

    Args:
        rhs: ``f(t, x, theta)``.
        theta: Parameter vector.
        y0: Initial state.
        t_end: End time (``> t0``; only forward integration).
        t0: Initial time.
        tableau: Embedded pair (default Dormand-Prince 5(4)).
        rtol: Relative tolerance (``0 < rtol < 1``; a tolerance of 100 % or
            more controls nothing).
        atol: Absolute tolerance (``> 0``). It must be chosen relative to
            the magnitude of the state: the default suits states of order
            one, and a component not larger than ``atol`` is dominated by it
            and reported in ``unresolved_components``.
        initial_step: First proposal (default ``(t_end - t0) / 100``).
        max_step: Largest step (default ``t_end - t0``).
        min_step: Smallest step before the controller gives up (default
            ``64 * eps * max(|t0|, |t_end|, 1)``).
        max_steps: Budget on accepted plus rejected tries.
        land_on: Further times in ``(t0, t_end)`` to be mesh nodes.
        safety: Safety factor in ``(0, 1]``.
        min_factor: Smallest step ratio in ``(0, 1]``.
        max_factor: Largest step ratio (``>= 1``).

    Returns:
        The accepted mesh, states and the work of the pass.

    Raises:
        ValueError: If an input is invalid (``rtol >= 1`` included), the
            right-hand side returns the wrong number of values, or it raises
            an arithmetic exception at the initial point.
        AdaptiveStepError: If a step would fall below ``min_step`` (the
            message names a right-hand side that raised or returned
            non-finite values when that was the cause), the default minimum
            step is not smaller than the whole interval (the interval spans
            fewer than 64 representable times), or the budget ``max_steps``
            is spent before ``t_end``.

    Equation:
        [EQ-NUM-ODE-001] (the step map). The controller is the classical
        proportional one; its formula is classical, not read here.

    References:
        [EQ-NUM-ODE-001], [REF-HAIRER-NORSETT-WANNER-1993, Section II.4]
        (classical, not read).

    """
    th = _finite_vector(theta, None, "theta")
    x = _finite_vector(y0, None, "y0")
    start = float(t0)
    end = float(t_end)
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        raise ValueError("need finite t0 < t_end")
    tol_r = _positive_float(rtol, "rtol")
    tol_a = _positive_float(atol, "atol")
    if tol_r >= 1.0:
        raise ValueError(
            f"rtol must be below 1 (a relative tolerance of 100 % or more "
            f"controls nothing), got {rtol!r}"
        )
    span = end - start
    h = _positive_float(
        span / 100.0 if initial_step is None else initial_step, "initial_step"
    )
    hmax = _positive_float(span if max_step is None else max_step, "max_step")
    hmin = _positive_float(
        64.0 * 2.220446049250313e-16 * max(abs(start), abs(end), 1.0)
        if min_step is None
        else min_step,
        "min_step",
    )
    if min_step is None and hmin >= span:
        raise AdaptiveStepError(
            f"the interval of length {span!r} spans fewer than 64 representable "
            f"times at |t| = {max(abs(start), abs(end)):.6g} (the default minimum "
            f"step is {hmin!r}); shift the time origin so that the times are "
            "small, or give min_step"
        )
    budget = _positive_int(max_steps, "max_steps")
    if not (0.0 < safety <= 1.0 and 0.0 < min_factor <= 1.0 and max_factor >= 1.0):
        raise ValueError("need 0 < safety <= 1, 0 < min_factor <= 1, max_factor >= 1")
    targets = sorted({float(v) for v in land_on if start < float(v) < end} | {end})
    for v in land_on:
        if not math.isfinite(float(v)):
            raise ValueError("land_on times must be finite")
    s = tableau.stages
    _, _, b, bh = _floats(tableau)
    need = tuple(True for _ in range(s))
    exponent = 1.0 / (min(tableau.order, tableau.embedded_order) + 1.0)
    diff = tuple(bi - hi for bi, hi in zip(b, bh, strict=True))
    work = _Work()
    times = [start]
    states = [list(x)]
    peak = [abs(v) for v in x]
    rejected_sizes: list[float] = []
    cause: str | None = None
    cause_error: Exception | None = None
    nodes, _, _, _ = _floats(tableau)
    t = start
    index = 0
    tries = 0
    last_rejected = False
    worst = 0.0
    h = min(h, hmax)
    while index < len(targets):
        target = targets[index]
        if tries >= budget:
            raise AdaptiveStepError(f"step budget {budget} spent at t = {t!r}")
        tries += 1
        proposal = h
        landing = t + h >= target or target - (t + h) <= hmin
        nxt = target if landing else t + h
        step = nxt - t
        if step <= hmin or nxt <= t:
            reason = (
                f"; {cause} in a trial since the last accepted step"
                if (last_rejected and cause)
                else ""
            )
            raise AdaptiveStepError(
                f"step {step!r} fell below the minimum {hmin!r} at t = {t!r}{reason}"
            ) from (cause_error if reason else None)
        work.nonfinite = False
        raised: _RhsRaised | None = None
        try:
            _, ks = _stage_values(rhs, work, tableau, need, t, step, x, th, check=False)
        except _RhsRaised as signal:
            raised = signal
        if raised is not None:
            name = type(raised.error).__name__
            if len(times) == 1 and raised.stage == 0:
                raise ValueError(
                    f"the right-hand side raised {name} at the initial point "
                    f"(t0, y0): {raised.error}"
                ) from raised.error
            cause = (
                f"the right-hand side raised {name} ({raised.error}) near "
                f"t = {t + nodes[raised.stage] * step!r}"
            )
            cause_error = raised.error
            finite = False
        else:
            new = _combine(x, step, b, ks)
            err_vec = _combine([0.0] * len(x), step, diff, ks)
            finite = all(math.isfinite(v) for v in (*new, *err_vec))
            if work.nonfinite:
                cause = f"non-finite right-hand side near t = {t!r}"
                cause_error = None
        if finite:
            err = _weighted_norm(err_vec, x, new, tol_a, tol_r)
        else:
            err = math.inf
        if err <= 1.0:
            factor = (
                max_factor
                if err == 0.0
                else min(max_factor, max(min_factor, safety * err**-exponent))
            )
            if last_rejected:
                factor = min(factor, 1.0)
            worst = max(worst, err)
            t = nxt
            x = new
            times.append(t)
            states.append(list(x))
            peak = [max(p, abs(v)) for p, v in zip(peak, x, strict=True)]
            cause = None
            last_rejected = False
            h = proposal if landing else step * factor
            if landing:
                index += 1
        else:
            rejected_sizes.append(step)
            if finite:
                factor = max(min_factor, min(1.0, safety * err**-exponent))
            else:
                factor = min_factor
            h = step * factor
            last_rejected = True
        h = min(h, hmax)
    return AdaptiveSolution(
        times=tuple(times),
        states=tuple(tuple(v) for v in states),
        final_state=tuple(x),
        tableau_name=tableau.name,
        accepted_steps=len(times) - 1,
        rejected_steps=len(rejected_sizes),
        rejected_sizes=tuple(rejected_sizes),
        rhs_evaluations=work.rhs,
        rtol=tol_r,
        atol=tol_a,
        max_error_estimate=worst,
        unresolved_components=tuple(
            i for i, size in enumerate(peak) if 0.0 < size <= tol_a
        ),
    )


# ---------------------------------------------------------------------------
# The frozen-mesh map and its adjoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FrozenMeshGradient:
    """Objective and exact gradient of the discrete map on a frozen mesh.

    Attributes:
        objective: ``Q(theta)`` of the frozen-mesh map.
        gradient: ``dQ/dtheta`` of that map (length ``p``).
        initial_adjoint: ``lambda_0 = dQ/dx_0``.
        final_state: ``x_N`` of the frozen-mesh map.
        times: The frozen mesh.
        steps: ``N``.
        checkpoint_interval: ``c``.
        forward_steps: Steps of the first forward sweep (``N``).
        recomputed_steps: Forward steps repeated in the backward sweep.
        checkpoints_stored: States kept by the forward sweep (``ceil(N/c)``).
        peak_states_stored: Largest number of states held at once.
        rhs_evaluations: Plain right-hand-side evaluations of both sweeps.
        vjp_evaluations: Vector-Jacobian product pairs (one per needed stage
            of every step).
        cost_evaluations: Plain evaluations of cost terms.
        cost_gradient_evaluations: Tape gradients of cost terms.
        tableau_name: Label of the pair.
        meaning: Always :data:`GRADIENT_MEANING`.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

    """

    objective: float
    gradient: tuple[float, ...]
    initial_adjoint: tuple[float, ...]
    final_state: tuple[float, ...]
    times: tuple[float, ...]
    steps: int
    checkpoint_interval: int
    forward_steps: int
    recomputed_steps: int
    checkpoints_stored: int
    peak_states_stored: int
    rhs_evaluations: int
    vjp_evaluations: int
    cost_evaluations: int
    cost_gradient_evaluations: int
    tableau_name: str
    meaning: str = GRADIENT_MEANING


class _Vjp:
    """Vector-Jacobian products of the right-hand side, by tape or by callables.

    References:
        [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

    """

    @_equation("EQ-NUM-ODE-007")
    def __init__(
        self,
        rhs: ParametricRhs,
        theta: list[float],
        vjp_y: StateVjp | None,
        vjp_theta: StateVjp | None,
    ) -> None:
        """Store the sources and reset the counter.

        Raises:
            ValueError: If only one of ``vjp_y`` and ``vjp_theta`` is given.

        References:
            [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

        """
        if (vjp_y is None) != (vjp_theta is None):
            raise ValueError("supply both vjp_y and vjp_theta, or neither")
        self.rhs = rhs
        self.theta = theta
        self.vjp_y = vjp_y
        self.vjp_theta = vjp_theta
        self.calls = 0

    @_equation("EQ-AD-REVERSE-001")
    @_equation("EQ-NUM-ODE-007")
    def apply(
        self, t: float, y: list[float], w: list[float]
    ) -> tuple[list[float], list[float]]:
        """Return ``(w' f_x, w' f_theta)`` at ``(t, y)``.

        Raises:
            AutodiffUnsupportedError: If the right-hand side cannot be traced.
            ValueError: If a returned vector has the wrong length.

        References:
            [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

        """
        n, p = len(y), len(self.theta)
        self.calls += 1
        if self.vjp_y is not None and self.vjp_theta is not None:
            gy = _finite_vector(self.vjp_y(t, y, self.theta, w), n, "vjp_y")
            gt = _finite_vector(self.vjp_theta(t, y, self.theta, w), p, "vjp_theta")
            return gy, gt
        rhs = self.rhs

        def slope(v: Sequence[Any]) -> Sequence[Any]:
            """Return ``f(t, x, theta)`` on the concatenated inputs.

            References:
                [EQ-NUM-ODE-007]. The right-hand side is evaluated.

            """
            return rhs(t, tuple(v[:n]), tuple(v[n:]))

        try:
            both = vector_jacobian_product(slope, [*y, *self.theta], w)
        except AutodiffUnsupportedError as error:
            raise AutodiffUnsupportedError(
                "the right-hand side cannot be traced by reverse mode (write "
                f"it with operators and admath, or pass vjp_y and vjp_theta): {error}"
            ) from error
        vector = _finite_vector(both, n + p, "vector-Jacobian product")
        return vector[:n], vector[n:]


@_equation("EQ-NUM-ODE-007")
def _backward_step(
    vjp: _Vjp,
    rhs: ParametricRhs,
    work: _Work,
    tableau: ButcherTableau,
    need_b: Sequence[bool],
    t: float,
    h: float,
    x: list[float],
    w: list[float],
) -> tuple[list[float], list[float]]:
    """Return ``Phi_x' w`` and ``Phi_theta' w`` of one step on a frozen interval.

    With stages ``Y_i = x + h sum_j a_ij k_j`` and ``k_i = f(t + c_i h, Y_i,
    theta)`` and ``x+ = x + h sum_i b_i k_i``, the reverse sweep sets
    ``kbar_i = h b_i w`` and runs ``i = s..1``: ``(g_y, g_theta) = vjp(t_i,
    Y_i, kbar_i)``, ``xbar += g_y``, ``thbar += g_theta`` and ``kbar_j +=
    h a_ij g_y`` for ``j < i``. The step size and the stage times are frozen,
    so no derivative with respect to ``h`` or ``t`` enters.

    Args:
        vjp: Source of the products.
        rhs: Right-hand side.
        work: Counter (the stage states are recomputed from ``x``).
        tableau: The pair.
        need_b: Stages the propagated solution depends on.
        t: Interval start.
        h: Interval length.
        x: State ``x_k``.
        w: Cotangent ``lambda_(k+1)``.

    Returns:
        ``(Phi_x' w, Phi_theta' w)``.

    Equation:
        [EQ-NUM-ODE-007] extended to a general explicit tableau (derived
        here, ADR-0443).

    References:
        [EQ-NUM-ODE-007].

    """
    c, a, b, _ = _floats(tableau)
    s = tableau.stages
    ys, _ = _stage_values(
        rhs,
        work,
        tableau,
        need_b,
        t,
        h,
        x,
        vjp.theta,
        slope_mask=_slopes_used(tableau, need_b),
    )
    kbar: list[list[float]] = [[h * b[i] * wi for wi in w] for i in range(s)]
    xbar = list(w)
    thbar = [0.0] * len(vjp.theta)
    for i in range(s - 1, -1, -1):
        if not need_b[i]:
            continue
        y = ys[i]
        assert y is not None
        gy, gt = vjp.apply(t + c[i] * h, y, kbar[i])
        xbar = [u + v for u, v in zip(xbar, gy, strict=True)]
        thbar = [u + v for u, v in zip(thbar, gt, strict=True)]
        for j in range(i):
            if a[i][j] != 0.0:
                kbar[j] = [
                    u + (h * a[i][j]) * v for u, v in zip(kbar[j], gy, strict=True)
                ]
    return xbar, thbar


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _check_mesh(times: Sequence[float]) -> list[float]:
    """Return the mesh as floats after checking it is strictly increasing.

    Raises:
        ValueError: If it has fewer than two nodes, a non-finite node or is
            not strictly increasing.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    mesh = _finite_vector(times, None, "times")
    if len(mesh) < 2 or any(b <= a for a, b in zip(mesh, mesh[1:], strict=False)):
        raise ValueError("mesh must have >= 2 nodes and be strictly increasing")
    return mesh


@_equation("EQ-NUM-ODE-007")
def _node_index(mesh: list[float], objective: TrajectoryObjective) -> dict[int, float]:
    """Return the mesh index of every observation time.

    Raises:
        ValueError: If an observation time is not a node of the mesh.

    References:
        [EQ-NUM-ODE-007]. No mathematical equation is evaluated.

    """
    out: dict[int, float] = {}
    position = {t: i for i, t in enumerate(mesh)}
    for time in objective.times():
        if time not in position:
            raise ValueError(f"observation time {time!r} is not a node of the mesh")
        out[position[time]] = time
    return out


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-007")
def _cost_gradient(
    function: Callable[[Sequence[Any]], Any], point: list[float]
) -> tuple[float, ...]:
    """Return the gradient of a cost on the reverse tape.

    Raises:
        AutodiffUnsupportedError: If the cost cannot be traced.

    References:
        [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

    """
    try:
        return reverse_value_and_gradient(function, point)[1]
    except AutodiffUnsupportedError as error:
        raise AutodiffUnsupportedError(
            "a cost function cannot be traced by reverse mode (write it with "
            f"arithmetic operators and admath): {error}"
        ) from error


@_source(
    "REF-UNCERTIS-VALIDATION",
    where="docs/references.md#ref-uncertis-validation",
    relation="background",
)
def _real(value: object, name: str) -> float:
    """Return a finite real or raise.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    return _finite_vector([value], 1, name)[0]


@_equation("EQ-AD-REVERSE-001")
@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-008")
@_source(
    "REF-GRIEWANK-WALTHER-2008",
    where="Section 3.2, Eqs. (3.3), (3.12), pp. 38-41",
    review="locator_checked",
    relation="background",
    note=(
        "Gives reverse differentiation of the fixed executed computation. The "
        "ODE mesh-freezing rule and its validity are outside these equations."
    ),
)
@_scientific_method(
    "uncertis.frozen_mesh_adjoint",
    operation="inverse.sensitivity.ode_objective_gradient",
)
def frozen_mesh_adjoint(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    times: Sequence[float],
    objective: TrajectoryObjective,
    *,
    tableau: ButcherTableau = DORMAND_PRINCE_54,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    vjp_y: StateVjp | None = None,
    vjp_theta: StateVjp | None = None,
    checkpoint_interval: int = 1,
) -> FrozenMeshGradient:
    """Return ``Q`` and ``dQ/dtheta`` of the frozen-mesh map by an adjoint sweep.

    The map applies one step of the propagated solution of ``tableau`` on
    every interval of ``times``. The forward sweep stores every
    ``checkpoint_interval``-th state; the backward sweep recomputes each
    segment from its checkpoint with the same arithmetic, so the result is
    bitwise independent of the interval. The returned gradient is the exact
    derivative of this discrete map with the mesh held fixed; see the module
    text for what that does and does not mean for an adaptive run.

    Args:
        rhs: ``f(t, x, theta)``, written with operators and ``admath``
            functions unless both ``vjp_y`` and ``vjp_theta`` are given.
        theta: Parameters.
        y0: Initial state.
        times: The frozen mesh (strictly increasing, at least two nodes).
        objective: Terminal cost and observation misfits; observation times
            must be nodes of the mesh.
        tableau: The pair whose propagated solution is used.
        initial_sensitivity: ``dx_0/dtheta`` as an ``n x p`` matrix (default
            zeros).
        vjp_y: Optional ``(t, x, theta, w) -> w' f_x``.
        vjp_theta: Optional ``(t, x, theta, w) -> w' f_theta``.
        checkpoint_interval: ``c >= 1``.

    Returns:
        The objective, gradient and counts.

    Raises:
        ValueError: If an input is invalid or a state or gradient is not
            finite.
        TypeError: If an entry is not a real number.
        AutodiffUnsupportedError: If the right-hand side or a cost cannot be
            traced.

    Equation:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008] (derived here for a general
        explicit tableau and variable steps, ADR-0443).

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
        [EQ-AD-REVERSE-001], [REF-GRIEWANK-WALTHER-2008, Chapter 3]
        (classical, not read).

    """
    mesh = _check_mesh(times)
    interval = _positive_int(checkpoint_interval, "checkpoint_interval")
    th = _finite_vector(theta, None, "theta")
    x0 = _finite_vector(y0, None, "y0")
    n, p = len(x0), len(th)
    s0: list[list[float]] | None = None
    if initial_sensitivity is not None:
        s0 = [
            _finite_vector(row, p, "initial_sensitivity") for row in initial_sensitivity
        ]
        if len(s0) != n:
            raise ValueError("initial_sensitivity must be n x p")
    count = len(mesh) - 1
    obs_nodes = _node_index(mesh, objective)
    need_b = _needed(tableau, tableau.b)
    work = _Work()
    vjp = _Vjp(rhs, th, vjp_y, vjp_theta)
    counters = {"cost": 0, "cost_gradient": 0}
    psi = objective.terminal_cost

    def node_value(index: int, x: list[float]) -> float:
        """Return the observation misfit at a node (zero if none).

        References:
            [EQ-NUM-ODE-007]. The least-squares misfit is evaluated.

        """
        if index not in obs_nodes:
            return 0.0
        counters["cost"] += 1
        return _real(objective.misfit(obs_nodes[index], x, th), "misfit")

    def node_gradient(index: int, x: list[float]) -> tuple[list[float], list[float]]:
        """Return ``(l_x, l_theta)`` of the misfit at a node.

        References:
            [EQ-NUM-ODE-007], [EQ-AD-REVERSE-001].

        """
        if index not in obs_nodes:
            return [0.0] * n, [0.0] * p
        counters["cost_gradient"] += 1
        time = obs_nodes[index]
        raw = _cost_gradient(
            lambda v: objective.misfit(time, tuple(v[:n]), tuple(v[n:])), [*x, *th]
        )
        vec = _finite_vector(raw, n + p, "gradient of a misfit")
        return vec[:n], vec[n:]

    checkpoints: dict[int, list[float]] = {}
    pieces = [node_value(0, x0)]
    x = x0
    for k in range(count):
        if k % interval == 0:
            checkpoints[k] = list(x)
        x = _frozen_step(
            rhs, work, tableau, need_b, mesh[k], mesh[k + 1] - mesh[k], x, th
        )
        pieces.append(node_value(k + 1, x))
    final = list(x)
    if psi is not None:
        counters["cost"] += 1
        pieces.append(_real(psi(final, th), "psi"))
    value = math.fsum(pieces)

    lam = [0.0] * n
    grad = [0.0] * p
    if psi is not None:
        counters["cost_gradient"] += 1
        raw = _cost_gradient(lambda v: psi(tuple(v[:n]), tuple(v[n:])), [*final, *th])
        g = _finite_vector(raw, n + p, "gradient of the terminal cost")
        lam, grad = g[:n], g[n:]
    lx, lt = node_gradient(count, final)
    lam = [u + v for u, v in zip(lam, lx, strict=True)]
    grad = [u + v for u, v in zip(grad, lt, strict=True)]

    recomputed = 0
    peak = 0
    for first in sorted(checkpoints, reverse=True):
        end = min(first + interval, count)
        buffer = [checkpoints[first]]
        for k in range(first, end - 1):
            buffer.append(
                _frozen_step(
                    rhs,
                    work,
                    tableau,
                    need_b,
                    mesh[k],
                    mesh[k + 1] - mesh[k],
                    buffer[-1],
                    th,
                )
            )
            recomputed += 1
        peak = max(peak, len(buffer) - 1)
        for k in range(end - 1, first - 1, -1):
            xk = buffer[k - first]
            xbar, thbar = _backward_step(
                vjp, rhs, work, tableau, need_b, mesh[k], mesh[k + 1] - mesh[k], xk, lam
            )
            lx, lt = node_gradient(k, xk)
            lam = [u + v for u, v in zip(xbar, lx, strict=True)]
            grad = [u + v + q for u, v, q in zip(grad, thbar, lt, strict=True)]
    if s0 is not None:
        grad = [
            u + sum(s0[i][j] * lam[i] for i in range(n)) for j, u in enumerate(grad)
        ]
    if not all(math.isfinite(v) for v in (*grad, *lam)):
        raise ValueError("the gradient or the initial adjoint is not finite")
    return FrozenMeshGradient(
        objective=value,
        gradient=tuple(grad),
        initial_adjoint=tuple(lam),
        final_state=tuple(final),
        times=tuple(mesh),
        steps=count,
        checkpoint_interval=interval,
        forward_steps=count,
        recomputed_steps=recomputed,
        checkpoints_stored=len(checkpoints),
        peak_states_stored=len(checkpoints) + peak,
        rhs_evaluations=work.rhs,
        vjp_evaluations=vjp.calls,
        cost_evaluations=counters["cost"],
        cost_gradient_evaluations=counters["cost_gradient"],
        tableau_name=tableau.name,
    )


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-007")
def frozen_mesh_objective(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    times: Sequence[float],
    objective: TrajectoryObjective,
    *,
    tableau: ButcherTableau = DORMAND_PRINCE_54,
) -> float:
    """Return ``Q(theta)`` of the frozen-mesh map (no derivative).

    This is the function whose derivative :func:`frozen_mesh_adjoint` returns;
    a central difference of it is an independent check of that gradient.

    Args:
        rhs: ``f(t, x, theta)``.
        theta: Parameters.
        y0: Initial state.
        times: The frozen mesh.
        objective: Terminal cost and observation misfits.
        tableau: The pair.

    Returns:
        The objective of the discrete map.

    Raises:
        ValueError: If an input is invalid or a state is not finite.

    Equation:
        [EQ-NUM-ODE-001] (the step map) and the objective of
        :class:`TrajectoryObjective`.

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-007].

    """
    mesh = _check_mesh(times)
    th = _finite_vector(theta, None, "theta")
    x = _finite_vector(y0, None, "y0")
    nodes = _node_index(mesh, objective)
    need_b = _needed(tableau, tableau.b)
    work = _Work()
    pieces = [_real(objective.misfit(nodes[0], x, th), "misfit") if 0 in nodes else 0.0]
    for k in range(len(mesh) - 1):
        x = _frozen_step(
            rhs, work, tableau, need_b, mesh[k], mesh[k + 1] - mesh[k], x, th
        )
        if k + 1 in nodes:
            pieces.append(_real(objective.misfit(nodes[k + 1], x, th), "misfit"))
    if objective.terminal_cost is not None:
        pieces.append(_real(objective.terminal_cost(x, th), "psi"))
    return math.fsum(pieces)


# ---------------------------------------------------------------------------
# Adaptive pass followed by the frozen-mesh adjoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdaptiveAdjointResult:
    """Objective and frozen-mesh gradient of one adaptive run.

    Attributes:
        objective: ``Q`` of the run (equal to the frozen-mesh value).
        gradient: ``dQ/dtheta`` of the frozen-mesh map.
        meaning: Always :data:`GRADIENT_MEANING`.
        adaptive: The adaptive pass (mesh, rejected steps, its work).
        frozen: The frozen-mesh sweep record (checkpoint counts, work).
        total_rhs_evaluations: Plain evaluations of the adaptive pass plus the
            frozen sweeps.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

    """

    objective: float
    gradient: tuple[float, ...]
    meaning: str
    adaptive: AdaptiveSolution
    frozen: FrozenMeshGradient
    total_rhs_evaluations: int


@_equation("EQ-NUM-ODE-001")
@_equation("EQ-NUM-ODE-007")
@_equation("EQ-NUM-ODE-008")
@_scientific_method(
    "uncertis.adaptive_adjoint_gradient",
    operation="inverse.sensitivity.ode_objective_gradient",
)
def adaptive_adjoint_gradient(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    t_end: float,
    objective: TrajectoryObjective,
    *,
    t0: float = 0.0,
    tableau: ButcherTableau = DORMAND_PRINCE_54,
    rtol: float = 1e-6,
    atol: float = 1e-9,
    initial_step: float | None = None,
    max_step: float | None = None,
    min_step: float | None = None,
    max_steps: int = 100000,
    initial_sensitivity: Sequence[Sequence[float]] | None = None,
    vjp_y: StateVjp | None = None,
    vjp_theta: StateVjp | None = None,
    checkpoint_interval: int = 1,
) -> AdaptiveAdjointResult:
    """Run the adaptive pass, then the adjoint of the accepted mesh, frozen.

    The mesh is chosen by :func:`adaptive_integrate` (with the observation
    times as landing points) and passed to :func:`frozen_mesh_adjoint`. The
    gradient is that of the frozen-mesh map; the dependence of the mesh on
    ``theta`` is ignored (see the module text and :data:`GRADIENT_MEANING`).

    Args:
        rhs: ``f(t, x, theta)``.
        theta: Parameters.
        y0: Initial state.
        t_end: End time.
        objective: Terminal cost and observation misfits.
        t0: Initial time.
        tableau: The pair.
        rtol: Relative tolerance.
        atol: Absolute tolerance.
        initial_step: First step proposal.
        max_step: Largest step.
        min_step: Smallest step.
        max_steps: Budget of tries.
        initial_sensitivity: ``dx_0/dtheta`` (``n x p``).
        vjp_y: Optional state vector-Jacobian product.
        vjp_theta: Optional parameter vector-Jacobian product.
        checkpoint_interval: ``c >= 1``.

    Returns:
        The objective, the frozen-mesh gradient and both records.

    Raises:
        ValueError, TypeError, AutodiffUnsupportedError, AdaptiveStepError: As
            for :func:`adaptive_integrate` and :func:`frozen_mesh_adjoint`.

    Equation:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008] (derived here, ADR-0443).

    References:
        [EQ-NUM-ODE-001], [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

    """
    solution = adaptive_integrate(
        rhs,
        theta,
        y0,
        t_end,
        t0=t0,
        tableau=tableau,
        rtol=rtol,
        atol=atol,
        initial_step=initial_step,
        max_step=max_step,
        min_step=min_step,
        max_steps=max_steps,
        land_on=[t for t in objective.times() if float(t0) < t < float(t_end)],
    )
    frozen = frozen_mesh_adjoint(
        rhs,
        theta,
        y0,
        solution.times,
        objective,
        tableau=tableau,
        initial_sensitivity=initial_sensitivity,
        vjp_y=vjp_y,
        vjp_theta=vjp_theta,
        checkpoint_interval=checkpoint_interval,
    )
    return AdaptiveAdjointResult(
        objective=frozen.objective,
        gradient=frozen.gradient,
        meaning=GRADIENT_MEANING,
        adaptive=solution,
        frozen=frozen,
        total_rhs_evaluations=solution.rhs_evaluations + frozen.rhs_evaluations,
    )


@dataclass(frozen=True, slots=True)
class FrozenAdaptiveGap:
    """Measured gap between the frozen-mesh gradient and the adaptive map.

    All derivatives are at the same ``theta``. The finite differences are
    central with step ``fd_step * max(1, |theta_j|)`` per coordinate.

    Attributes:
        adjoint_gradient: The frozen-mesh adjoint gradient.
        frozen_fd_gradient: Central difference of the frozen-mesh map (the
            mesh of the run at ``theta`` held fixed). Agreement with the
            adjoint checks the adjoint.
        adaptive_fd_gradient: Central difference of the full adaptive map (the
            controller re-run at ``theta +- eps``); always returned, and
            ``mesh_sizes`` shows whether the step count changed.
        frozen_error: ``max_j |adjoint_j - frozen_fd_j| / max(|adjoint_j|,
            |frozen_fd_j|, floor)``.
        adaptive_gap: Same relative measure between the adjoint gradient and
            the adaptive finite difference.
        mesh_sizes: ``(N at theta - eps_j, N at theta, N at theta + eps_j)``
            for every coordinate ``j``.
        mesh_changed: Whether any stencil mesh has a different step count.

    References:
        [EQ-NUM-ODE-007].

    """

    adjoint_gradient: tuple[float, ...]
    frozen_fd_gradient: tuple[float, ...]
    adaptive_fd_gradient: tuple[float, ...]
    frozen_error: float
    adaptive_gap: float
    mesh_sizes: tuple[tuple[int, int, int], ...]
    mesh_changed: bool


@_equation("EQ-NUM-ODE-007")
@_scientific_method(
    "uncertis.frozen_vs_adaptive_gap", operation="inverse.sensitivity.gradient_check"
)
def frozen_vs_adaptive_gap(
    rhs: ParametricRhs,
    theta: Sequence[float],
    y0: Sequence[float],
    t_end: float,
    objective: TrajectoryObjective,
    *,
    fd_step: float = 1e-6,
    floor: float = 1e-12,
    **options: Any,
) -> FrozenAdaptiveGap:
    """Report the frozen-mesh adjoint against finite differences, both kinds.

    Computes the adjoint gradient on the mesh found at ``theta``; a central
    difference of the frozen-mesh map on that same mesh (a check of the
    adjoint); and a central difference of the full adaptive map, re-running
    the controller at ``theta +- eps_j`` (the gap that the frozen-mesh
    interpretation hides). The gap is reported, not bounded, and is not
    expected to vanish: it measures the derivative of the controller's
    dependence on ``theta``, plus the jumps when the step count changes.

    Args:
        rhs: ``f(t, x, theta)``.
        theta: Parameters.
        y0: Initial state.
        t_end: End time.
        objective: Terminal cost and observation misfits.
        fd_step: Relative central-difference step.
        floor: Floor in the relative measure.
        **options: Keyword arguments of :func:`adaptive_adjoint_gradient`
            (``tableau``, ``rtol``, ``atol``, ``initial_step``, ``t0``, ...;
            not ``checkpoint_interval``-sensitive).

    Returns:
        The gap record.

    Raises:
        ValueError: If ``fd_step`` or ``floor`` is not positive and finite, or
            ``initial_sensitivity`` is given.

    Equation:
        Central difference ``(Q(theta + e) - Q(theta - e)) / (2 e)``;
        classical, not read in this work.

    References:
        [EQ-NUM-ODE-007].

    """
    if options.get("initial_sensitivity") is not None:
        raise ValueError(
            "frozen_vs_adaptive_gap does not support initial_sensitivity: the "
            "finite differences would keep y0 fixed and disagree with the adjoint"
        )
    step = _positive_float(fd_step, "fd_step")
    small = _positive_float(floor, "floor")
    th = _finite_vector(theta, None, "theta")
    base = adaptive_adjoint_gradient(rhs, th, y0, t_end, objective, **options)
    tableau = options.get("tableau", DORMAND_PRINCE_54)
    mesh = base.adaptive.times
    frozen_fd: list[float] = []
    adaptive_fd: list[float] = []
    sizes: list[tuple[int, int, int]] = []
    adaptive_options = {
        k: v
        for k, v in options.items()
        if k
        in (
            "t0",
            "tableau",
            "rtol",
            "atol",
            "initial_step",
            "max_step",
            "min_step",
            "max_steps",
        )
    }
    for j, value in enumerate(th):
        eps = step * max(1.0, abs(value))
        plus = list(th)
        minus = list(th)
        plus[j] = value + eps
        minus[j] = value - eps
        frozen_fd.append(
            (
                frozen_mesh_objective(rhs, plus, y0, mesh, objective, tableau=tableau)
                - frozen_mesh_objective(
                    rhs, minus, y0, mesh, objective, tableau=tableau
                )
            )
            / (plus[j] - minus[j])
        )
        run_plus = adaptive_adjoint_gradient(
            rhs, plus, y0, t_end, objective, **adaptive_options
        )
        run_minus = adaptive_adjoint_gradient(
            rhs, minus, y0, t_end, objective, **adaptive_options
        )
        adaptive_fd.append(
            (run_plus.objective - run_minus.objective) / (plus[j] - minus[j])
        )
        sizes.append(
            (
                run_minus.adaptive.accepted_steps,
                base.adaptive.accepted_steps,
                run_plus.adaptive.accepted_steps,
            )
        )

    def relative(u: Sequence[float], v: Sequence[float]) -> float:
        """Return the largest ``|u - v| / max(|u|, |v|, floor)``.

        References:
            [EQ-NUM-ODE-007]. A relative difference is evaluated.

        """
        return max(
            abs(a - b) / max(abs(a), abs(b), small) for a, b in zip(u, v, strict=True)
        )

    return FrozenAdaptiveGap(
        adjoint_gradient=base.gradient,
        frozen_fd_gradient=tuple(frozen_fd),
        adaptive_fd_gradient=tuple(adaptive_fd),
        frozen_error=relative(base.gradient, frozen_fd),
        adaptive_gap=relative(base.gradient, adaptive_fd),
        mesh_sizes=tuple(sizes),
        mesh_changed=any(len(set(row)) > 1 for row in sizes),
    )


# ---------------------------------------------------------------------------
# Gradient provider
# ---------------------------------------------------------------------------


class AdaptiveAdjointProvider:
    """Objective and frozen-mesh gradient of an adaptive run, as a provider.

    The point ``x`` of :meth:`value_and_grad` is the parameter vector. Every
    call runs the adaptive pass at ``x`` and then the adjoint of its mesh.
    The result is ``exact=False`` with an ``exact_note``: the gradient is the
    derivative of the frozen-mesh map, not of the adaptive program that ran,
    so :class:`~uncertis.numerics.ExactOnlyProvider` refuses this provider by
    design.

    Args:
        rhs: ``f(t, x, theta)``.
        y0: Initial state.
        t_end: End time.
        objective: Terminal cost and observation misfits.
        **options: Keyword arguments of :func:`adaptive_adjoint_gradient`.

    Attributes:
        route: ``"adaptive_adjoint_gradient"``.

    References:
        [EQ-NUM-ODE-007], [EQ-NUM-ODE-008],
        [REF-GRIEWANK-WALTHER-2008, Chapter 3].

    """

    __slots__ = ("_objective", "_options", "_rhs", "_t_end", "_y0", "route")

    @_source(
        "REF-UNCERTIS-VALIDATION",
        where="docs/references.md#ref-uncertis-validation",
        relation="background",
    )
    def __init__(
        self,
        rhs: ParametricRhs,
        y0: Sequence[float],
        t_end: float,
        objective: TrajectoryObjective,
        **options: Any,
    ) -> None:
        """Store the fixed arguments; every call validates them.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self._rhs = rhs
        self._y0 = y0
        self._t_end = t_end
        self._objective = objective
        self._options = dict(options)
        self.route = "adaptive_adjoint_gradient"

    @_equation("EQ-NUM-ODE-007")
    @_equation("EQ-NUM-ODE-008")
    @_source(
        "REF-GRIEWANK-WALTHER-2008",
        where="Section 3.2",
        review="locator_checked",
        relation="background",
        note=(
            "Locator read in the archived copy saved by hand. Earlier locator: "
            "Chapter 3."
        ),
    )
    def value_and_grad(self, x: Sequence[float]) -> GradientResult:
        """Return ``Q(theta)`` and the frozen-mesh ``dQ/dtheta`` for ``theta = x``.

        Args:
            x: Parameter vector.

        Returns:
            A :class:`~uncertis.numerics.GradientResult` with
            ``method="adjoint"``, ``exact=False`` and the note naming the
            frozen-mesh meaning; one backward sweep; ``function_evaluations``
            the plain right-hand-side and cost evaluations of the adaptive
            pass and the frozen sweeps; ``counts`` with accepted and rejected
            steps, vector-Jacobian products, recomputed steps and stored
            checkpoints.

        Raises:
            ValueError, TypeError, AutodiffUnsupportedError, AdaptiveStepError:
                As for :func:`adaptive_adjoint_gradient`.

        Equation:
            [EQ-NUM-ODE-007], [EQ-NUM-ODE-008].

        References:
            [REF-GRIEWANK-WALTHER-2008, Section 3.2].

        """
        note = GRADIENT_MEANING
        given = [n for n in ("vjp_y", "vjp_theta") if self._options.get(n) is not None]
        if given:
            note += (
                "; the vector-Jacobian products "
                + " and ".join(given)
                + " are caller-supplied and are not checked by the library"
            )
        record = adaptive_adjoint_gradient(
            self._rhs, x, self._y0, self._t_end, self._objective, **self._options
        )
        frozen = record.frozen
        return GradientResult(
            value=record.objective,
            gradient=record.gradient,
            method="adjoint",
            exact=False,
            step=None,
            function_evaluations=record.total_rhs_evaluations + frozen.cost_evaluations,
            backward_sweeps=1,
            requested="adjoint",
            exact_note=note,
            counts=(
                ("accepted_steps", record.adaptive.accepted_steps),
                ("rejected_steps", record.adaptive.rejected_steps),
                ("adaptive_rhs_evaluations", record.adaptive.rhs_evaluations),
                ("frozen_rhs_evaluations", frozen.rhs_evaluations),
                ("vjp_evaluations", frozen.vjp_evaluations),
                ("cost_gradient_evaluations", frozen.cost_gradient_evaluations),
                ("recomputed_steps", frozen.recomputed_steps),
                ("checkpoints_stored", frozen.checkpoints_stored),
            ),
        )


__all__ = [
    "BOGACKI_SHAMPINE_32",
    "DORMAND_PRINCE_54",
    "GRADIENT_MEANING",
    "AdaptiveAdjointProvider",
    "AdaptiveAdjointResult",
    "AdaptiveSolution",
    "AdaptiveStepError",
    "ButcherTableau",
    "FrozenAdaptiveGap",
    "FrozenMeshGradient",
    "TrajectoryObjective",
    "adaptive_adjoint_gradient",
    "adaptive_integrate",
    "frozen_mesh_adjoint",
    "frozen_mesh_objective",
    "frozen_vs_adaptive_gap",
    "order_condition_residuals",
    "verified_order",
]
